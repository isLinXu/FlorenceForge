"""训练循环核心逻辑

由 ``trainer.MultiTaskTrainer`` 组合使用。
"""
import logging
import math
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Dict, Any, Optional, Tuple, List, Callable
from collections import Counter, defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..core.config import TrainingConfig
from ..utils.training_logging import (
    format_training_step,
    resolve_total_steps,
    should_log_step,
)

if TYPE_CHECKING:  # pragma: no cover - typing-only imports
    from ._accelerator_compat import Accelerator
    from ..core.callbacks import CallbackManager

logger = logging.getLogger(__name__)


def supervised_label_count(labels: torch.Tensor) -> int:
    """Count label tokens that participate in the loss."""
    if not isinstance(labels, torch.Tensor):
        return 0
    return int((labels != -100).sum().item())


class TrainingLoop:
    """训练循环管理器
    
    封装训练和验证的核心循环逻辑
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        accelerator: Optional["Accelerator"] = None,
        callback_manager: Optional["CallbackManager"] = None,
    ):
        """初始化训练循环
        
        Args:
            model: 训练模型
            config: 训练配置
            accelerator: Accelerate 加速器
            callback_manager: 回调管理器
        """
        self.model = model
        self.config = config
        self.accelerator = accelerator
        self.callback_manager = callback_manager
        
        # 训练状态
        self.global_step = 0
        self.best_metric = float('inf')
        self.patience_counter = 0
        self._train_start_time: Optional[float] = None
        
        # NaN/Inf loss tracking
        self._nan_loss_count = 0
        self._inf_loss_count = 0
        
        # Log hooks
        self._log_hooks: List = []
        
        # MoE adapter (optional)
        self._moe_adapter: Optional[Any] = None
        if getattr(config, "use_moe", False):
            try:
                from ..training.moe import MoETrainingAdapter
                from ..training.moe.moe_config import MoEConfig
                moe_cfg = MoEConfig(
                    num_experts=config.moe_num_experts,
                    top_k=config.moe_top_k,
                    aux_loss_weight=config.moe_aux_loss_weight,
                    z_loss_weight=config.moe_z_loss_weight,
                    capacity_factor=config.moe_capacity_factor,
                )
                self._moe_adapter = MoETrainingAdapter(moe_cfg)
                target_pattern = config.moe_target_layers or r"encoder\.layer\.([0-9]+)"
                self._moe_adapter.inject_moe_into_model(model, target_layer_pattern=target_pattern)
                logger.info(f"MoE 已注入模型：{config.moe_num_experts} experts, top_k={config.moe_top_k}")
            except Exception as exc:
                logger.warning(f"MoE 注入失败，将继续不使用 MoE 训练: {exc}")
                self._moe_adapter = None
    
    def train_epoch(
        self,
        train_dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        lr_scheduler,
        epoch: int,
        gradient_validator=None,
        memory_monitor=None
    ) -> Dict[str, float]:
        """训练一个 epoch
        
        Args:
            train_dataloader: 训练数据加载器
            optimizer: 优化器
            lr_scheduler: 学习率调度器
            epoch: 当前 epoch 编号
            gradient_validator: 梯度验证器（可选）
            memory_monitor: 内存监控器（可选）
        
        Returns:
            训练指标字典
        """
        self.model.train()
        start_step = self.global_step
        uses_ddp = isinstance(self.model, nn.parallel.DistributedDataParallel)
        if self._train_start_time is None:
            self._train_start_time = time.perf_counter()
        
        # 指标统计
        epoch_loss = 0.0
        task_losses = defaultdict(float)
        task_samples = defaultdict(int)
        batch_count = 0
        sampled_tasks = Counter()
        total_steps = resolve_total_steps(
            train_dataloader,
            self.config.num_epochs,
            getattr(self.config, "max_steps", None),
            self.config.gradient_accumulation_steps,
        )
        
        # 进度条
        progress_bar = tqdm(
            train_dataloader,
            desc=f"Epoch {epoch + 1}/{self.config.num_epochs}",
            disable=not self.accelerator.is_local_main_process if self.accelerator else False
        )
        
        # 触发 epoch 开始回调
        if self.callback_manager:
            self.callback_manager.on_epoch_begin(epoch, mode='train')
        
        device = next(self.model.parameters()).device
        self._synchronize_device(device)
        if uses_ddp:
            torch.distributed.barrier(group=self.model.process_group)
        epoch_start = time.perf_counter()
        processed_rows = 0
        for batch_idx, batch in enumerate(progress_bar):
            if self._max_steps_reached():
                break
            empty_batch = batch is None or (isinstance(batch, dict) and batch.get("is_empty", False))
            if uses_ddp:
                local_labels = batch.get("labels") if not empty_batch else None
                valid = isinstance(local_labels, torch.Tensor) and local_labels.ne(-100).any()
                self._require_all_ddp_ranks(valid, "DDP batch has no supervised labels on at least one rank")
            if empty_batch:
                continue
            step_start_time = time.perf_counter()

            # 触发 batch 开始回调
            if self.callback_manager:
                self.callback_manager.on_batch_begin(batch_idx, batch)
            
            # 前向传播
            batch = self._move_batch_to_device(batch)
            model_inputs = self._prepare_model_inputs(batch)
            labels = model_inputs.get("labels")
            if labels is None:
                logger.warning("Batch %s has no labels; skipping training step", batch_idx)
                optimizer.zero_grad()
                continue
            if not uses_ddp and supervised_label_count(labels) == 0:
                logger.warning(
                    "Batch %s 无有效监督 token（labels 全为 -100）；"
                    "请检查 caption/suffix 是否为空或过短",
                    batch_idx,
                )
                optimizer.zero_grad()
                continue

            accelerator_handles_accumulation = self._accelerator_handles_accumulation()
            skip_optimizer_step = False
            
            with self.accelerator.accumulate(self.model) if self.accelerator else torch.enable_grad():
                outputs = self.model(**model_inputs)
                loss = outputs.loss if hasattr(outputs, 'loss') else outputs['loss']
                
                # 叠加 MoE 辅助损失（如果启用）
                if self._moe_adapter is not None:
                    loss = self._moe_adapter.loss_hook(loss)
                
                finite_loss = torch.isfinite(loss).all()
                if uses_ddp:
                    self._require_all_ddp_ranks(finite_loss, "Non-finite DDP loss on at least one rank")
                if not uses_ddp and not finite_loss:
                    if torch.isnan(loss).any():
                        self._nan_loss_count += 1
                    if torch.isinf(loss).any():
                        self._inf_loss_count += 1
                    logger.warning(
                        "Batch %s loss 非有限值 (%s)；已跳过反传。"
                        "MPS 上可关闭 use_fp16；单样本训练请使用更长的 caption suffix",
                        batch_idx,
                        loss.detach().float().mean().item(),
                    )
                    skip_optimizer_step = True
                else:
                    # 原生 PyTorch 路径需要手动缩放；Accelerate 会在 backward 中处理。
                    backward_loss = loss
                    if self.config.gradient_accumulation_steps > 1:
                        accumulation = self.config.gradient_accumulation_steps
                        window_start = batch_idx - batch_idx % accumulation
                        window_size = min(accumulation, len(train_dataloader) - window_start)
                        if not accelerator_handles_accumulation:
                            backward_loss = loss / window_size
                        elif window_size < accumulation and getattr(self.accelerator, "distributed_type", None) != "DEEPSPEED":
                            backward_loss = loss * accumulation / window_size
                    
                    # 反向传播
                    if self.accelerator:
                        self.accelerator.backward(backward_loss)
                    else:
                        backward_loss.backward()
                
                # 梯度验证（调试用）
                gradient_valid = True
                if not skip_optimizer_step and gradient_validator and batch_idx % 10 == 0:
                    try:
                        if hasattr(gradient_validator, "validate_gradients"):
                            gradient_valid, _ = gradient_validator.validate_gradients(self.global_step)
                        elif hasattr(gradient_validator, "check_gradients"):
                            result = gradient_validator.check_gradients(self.model, self.global_step)
                            if isinstance(result, bool):
                                gradient_valid = result
                        if not gradient_valid:
                            logger.warning("Step %s gradient validation failed; skipping optimizer step", self.global_step)
                    except Exception as exc:
                        logger.error("Gradient validation failed at step %s: %s", self.global_step, exc)
                
                if uses_ddp and gradient_validator and batch_idx % 10 == 0:
                    self._require_all_ddp_ranks(gradient_valid, "Invalid DDP gradients on at least one rank")

                # 梯度裁剪和优化器步进
                should_step = (
                    self.accelerator.sync_gradients
                    if accelerator_handles_accumulation
                    else ((batch_idx + 1) % self.config.gradient_accumulation_steps == 0
                          or batch_idx + 1 == len(train_dataloader))
                )
                if skip_optimizer_step or not gradient_valid:
                    if should_step:
                        optimizer.zero_grad()
                elif should_step:
                    if self.config.max_grad_norm > 0:
                        if self.accelerator:
                            self.accelerator.clip_grad_norm_(
                                self.model.parameters(),
                                self.config.max_grad_norm
                            )
                        else:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(),
                                self.config.max_grad_norm
                            )
                    
                    optimizer.step()
                    if getattr(optimizer, "step_was_skipped", False) is True:
                        should_step = False
                    elif lr_scheduler is not None:
                        lr_scheduler.step()
                    optimizer.zero_grad()
            
            if skip_optimizer_step:
                continue
            
            # 统计指标
            actual_loss = loss.item()
            epoch_loss += actual_loss
            batch_count += 1
            processed_rows += labels.shape[0]
            
            # 任务级别统计
            task_type, sample_count = self._get_task_type_and_count(batch)
            names = batch.get("task_types", batch.get("task_type"))
            if isinstance(names, (list, tuple)):
                sampled_tasks.update(names)
            elif task_type is not None:
                sampled_tasks[task_type] += sample_count
            if task_type is not None:
                task_losses[task_type] += actual_loss * sample_count
                task_samples[task_type] += sample_count

            # MoE 损失统计（供日志和指标使用）
            moe_aux = 0.0
            moe_z = 0.0
            if self._moe_adapter is not None:
                try:
                    moe_aux = self._moe_adapter.get_auxiliary_loss().item()
                    moe_z = self._moe_adapter.get_router_z_loss().item()
                except Exception:
                    pass

            current_lr = self._get_current_lr(lr_scheduler)
            step_time = time.perf_counter() - step_start_time
            completed_step = self.global_step + 1
            can_log = self.accelerator is None or self.accelerator.is_local_main_process
            if should_step and gradient_valid and can_log and should_log_step(
                completed_step,
                self.config.logging_steps,
                total_steps,
            ):
                log_metrics = {
                    "loss": actual_loss,
                    "learning_rate": current_lr,
                    "time_per_step": step_time,
                }
                if self._moe_adapter is not None:
                    log_metrics["moe_aux_loss"] = moe_aux
                    log_metrics["moe_z_loss"] = moe_z
                    log_metrics["moe_gini"] = self._moe_adapter.get_routing_gini()
                logger.info(
                    format_training_step(
                        completed_step=completed_step,
                        total_steps=total_steps,
                        epoch=epoch + 1,
                        total_epochs=self.config.num_epochs,
                        metrics=log_metrics,
                        task_type=task_type,
                        elapsed_seconds=time.perf_counter() - self._train_start_time,
                    )
                )
            
            # 更新进度条
            progress_bar_postfix = {
                'loss': f"{actual_loss:.4f}",
                'lr': f"{current_lr:.2e}",
                'step_s': f"{step_time:.2f}",
            }
            if self._moe_adapter is not None:
                progress_bar_postfix['aux'] = f"{moe_aux:.4f}"
            progress_bar.set_postfix(progress_bar_postfix)
            
            # 触发 batch 结束回调
            if self.callback_manager:
                step_metrics = {
                    'loss': actual_loss,
                    'learning_rate': current_lr,
                    'global_step': self.global_step
                }
                self.callback_manager.on_batch_end(batch_idx, step_metrics)
            
            if should_step and gradient_valid:
                self.global_step += 1
            
            # 内存监控
            if memory_monitor and batch_idx % 100 == 0:
                memory_monitor.check_memory(self.global_step)

            # max_steps 硬上限：达到后立即终止当前 epoch
            # （与 v1 trainer.py 行为对齐，max_steps 优先于 num_epochs）
            if self._max_steps_reached():
                logger.info(
                    "🏁 已达到 max_steps=%s，提前结束当前 epoch",
                    self.config.max_steps,
                )
                break
        
        self._synchronize_device(device)
        elapsed = time.perf_counter() - epoch_start
        world_size = 1
        if uses_ddp:
            group = self.model.process_group
            world_size = torch.distributed.get_world_size(group)
            timings = [None] * world_size
            torch.distributed.all_gather_object(timings, (processed_rows, elapsed), group=group)
            processed_rows = sum(rows for rows, _ in timings)
            elapsed = max(seconds for _, seconds in timings)

        # 计算平均指标
        epoch_loss, batch_count, task_losses, task_samples, sampled_tasks = self._sum_epoch_stats(
            epoch_loss, batch_count, task_losses, task_samples, sampled_tasks
        )
        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0.0
        
        # 任务级别平均损失
        task_avg_losses = {
            task: task_losses[task] / task_samples[task]
            for task in task_losses if task_samples[task] > 0
        }
        
        metrics = {
            'loss': avg_loss,
            'optimizer_updates': self.global_step - start_step,
            'train_samples': processed_rows,
            'train_seconds': elapsed,
            'train_samples_per_second': processed_rows / elapsed if elapsed > 0 else 0.0,
            'train_world_size': world_size,
            **{f'train_samples_{task}': count for task, count in sampled_tasks.items()},
            'learning_rate': self._get_current_lr(lr_scheduler),
            **{f'task_{task}_loss': loss for task, loss in task_avg_losses.items()}
        }
        
        # MoE 路由统计（如果启用）
        if self._moe_adapter is not None:
            try:
                metrics['moe_gini'] = self._moe_adapter.get_routing_gini()
                metrics['moe_overflow_tokens'] = self._moe_adapter.get_total_overflow_tokens()
            except Exception:
                pass
        
        # 触发 epoch 结束回调
        if self.callback_manager:
            self.callback_manager.on_epoch_end(epoch, metrics, mode='train')
        
        return metrics
    
    def validate_epoch(
        self,
        val_dataloader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """验证一个 epoch
        
        Args:
            val_dataloader: 验证数据加载器
            epoch: 当前 epoch 编号
        
        Returns:
            验证指标字典
        """
        self.model.eval()
        eval_model = self.model
        ddp = isinstance(self.model, nn.parallel.DistributedDataParallel)
        if ddp:
            # Uneven validation shards must not enter collective DDP forwards.
            group = self.model.process_group
            eval_model = self.model.module
            if self.model.broadcast_buffers:
                source = torch.distributed.get_global_rank(group, 0)
                with torch.no_grad():
                    for buffer in eval_model.buffers():
                        torch.distributed.broadcast(buffer, src=source, group=group)
        
        # 指标统计
        epoch_loss = 0.0
        task_losses = defaultdict(float)
        task_samples = defaultdict(int)
        sample_total = 0
        
        # 进度条
        progress_bar = tqdm(
            val_dataloader,
            desc=f"Validation Epoch {epoch}",
            disable=not self.accelerator.is_local_main_process if self.accelerator else False
        )
        
        # 触发验证开始回调
        if self.callback_manager:
            self.callback_manager.on_epoch_begin(epoch, mode='eval')
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(progress_bar):
                if batch is None or (isinstance(batch, dict) and batch.get("is_empty", False)):
                    continue

                batch = self._move_batch_to_device(batch)
                model_inputs = self._prepare_model_inputs(batch)
                labels = model_inputs.get("labels")
                if labels is None:
                    continue
                valid_rows = labels.ne(-100).reshape(labels.size(0), -1).any(dim=1)
                names = batch.get("task_types", batch.get("task_type"))
                if not isinstance(names, (list, tuple)):
                    names = [names] * labels.size(0)
                by_task = defaultdict(list)
                for row, valid in enumerate(valid_rows.tolist()):
                    if valid:
                        by_task[names[row]].append(row)

                # A mixed batch's scalar loss cannot be assigned to its first task.
                for task, rows in by_task.items():
                    inputs = model_inputs if len(rows) == labels.size(0) else {
                        key: tensor[rows] for key, tensor in model_inputs.items()
                    }
                    autocast = getattr(self.accelerator, "autocast", nullcontext)
                    with autocast():
                        outputs = eval_model(**inputs)
                    loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
                    value = loss.item()
                    sample_total += len(rows)
                    epoch_loss += value * len(rows)
                    if task is not None:
                        task_losses[task] += value * len(rows)
                        task_samples[task] += len(rows)
                    progress_bar.set_postfix({"val_loss": f"{value:.4f}"})

        # 计算平均指标
        epoch_loss, sample_total, task_losses, task_samples, _ = self._sum_epoch_stats(
            epoch_loss, sample_total, task_losses, task_samples, {}
        )
        if not sample_total:
            raise ValueError("Validation produced no supervised samples")
        if not math.isfinite(epoch_loss):
            raise ValueError("Non-finite validation loss")
        avg_loss = epoch_loss / sample_total
        
        # 任务级别平均损失
        task_avg_losses = {
            task: task_losses[task] / task_samples[task]
            for task in task_losses if task_samples[task] > 0
        }
        
        metrics = {
            'val_loss': avg_loss,
            'val_samples': sample_total,
            **{f'val_samples_{task}': count for task, count in task_samples.items()},
            **{f'val_task_{task}_loss': loss for task, loss in task_avg_losses.items()}
        }
        
        # 触发验证结束回调
        if self.callback_manager:
            self.callback_manager.on_epoch_end(epoch, metrics, mode='eval')
        
        return metrics
    
    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """将 batch 移动到目标设备
        
        Args:
            batch: 输入 batch
        
        Returns:
            移动后的 batch
        """
        if self.accelerator is not None:
            device = getattr(self.accelerator, "device", None)
            if isinstance(device, torch.device):
                return {key: val.to(device) if isinstance(val, torch.Tensor) else val
                        for key, val in batch.items()}
            return batch
        
        device = next(self.model.parameters()).device
        moved_batch = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                moved_batch[k] = v.to(device)
            else:
                moved_batch[k] = v
        return moved_batch

    @staticmethod
    def _synchronize_device(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def _sum_epoch_stats(self, loss, count, task_losses, task_samples, sampled_tasks):
        local = (loss, count, task_losses, task_samples, sampled_tasks)
        if not isinstance(self.model, nn.parallel.DistributedDataParallel):
            return local
        group = self.model.process_group
        gathered = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(gathered, local, group=group)
        losses, samples, sampled = Counter(), Counter(), Counter()
        total_loss, total_count = 0.0, 0
        for rank_loss, rank_count, by_task_loss, by_task_count, by_task_sampled in gathered:
            total_loss += rank_loss
            total_count += rank_count
            losses.update(by_task_loss)
            samples.update(by_task_count)
            sampled.update(by_task_sampled)
        return total_loss, total_count, losses, samples, sampled

    def _require_all_ddp_ranks(self, valid, message: str) -> None:
        flag = torch.as_tensor(valid, dtype=torch.int32, device=next(self.model.parameters()).device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=self.model.process_group)
        if not flag.item():
            raise ValueError(message)

    def _max_steps_reached(self) -> bool:
        """Return True when a positive ``max_steps`` budget has been consumed."""
        max_steps = getattr(self.config, "max_steps", None)
        return bool(max_steps) and max_steps > 0 and self.global_step >= max_steps

    def _accelerator_handles_accumulation(self) -> bool:
        """Return True when using the real Accelerate implementation."""
        if self.accelerator is None:
            return False
        return self.accelerator.__class__.__module__.startswith("accelerate")

    def _prepare_model_inputs(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Strip dataloader metadata before calling the model."""
        allowed_keys = {
            "input_ids",
            "pixel_values",
            "attention_mask",
            "labels",
            "decoder_input_ids",
            "decoder_attention_mask",
            "position_ids",
            "bbox",
            "inputs_embeds",
        }
        return {
            key: value
            for key, value in batch.items()
            if key in allowed_keys and value is not None
        }

    def _get_task_type_and_count(self, batch: Dict[str, Any]) -> Tuple[Optional[str], int]:
        """Return representative task type and batch sample count."""
        task_types = batch.get("task_types")
        if task_types is None:
            task_types = batch.get("task_type")

        if isinstance(task_types, (list, tuple)):
            task_type = task_types[0] if task_types and len(set(task_types)) == 1 else None
            return task_type, len(task_types)

        batch_size = 1
        input_ids = batch.get("input_ids")
        if isinstance(input_ids, torch.Tensor) and input_ids.dim() > 0:
            batch_size = input_ids.shape[0]

        if isinstance(task_types, str):
            return task_types, batch_size
        return None, batch_size

    def _get_current_lr(self, lr_scheduler) -> float:
        """Read the current learning rate from a scheduler if present."""
        if lr_scheduler is None:
            return 0.0
        if hasattr(lr_scheduler, "get_last_lr"):
            values = lr_scheduler.get_last_lr()
            return float(values[0]) if values else 0.0
        return 0.0
    
    def should_early_stop(
        self,
        current_metric: float,
        patience: int
    ) -> bool:
        """判断是否应该早停
        
        Args:
            current_metric: 当前监控指标
            patience: 耐心值
        
        Returns:
            是否应该早停
        """
        if current_metric < self.best_metric:
            self.best_metric = current_metric
            self.patience_counter = 0
            return False
        else:
            self.patience_counter += 1
            if self.patience_counter >= patience:
                logger.info(f"🛑 早停触发：{patience} 个 epoch 无改善")
                return True
            return False

    # ------------------------------------------------------------------
    # Log hooks (v3 enhancement)
    # ------------------------------------------------------------------

    def add_log_hook(self, hook: Callable[[str, Dict], None]) -> None:
        """Register a log hook callable(event_name, data_dict)."""
        if not callable(hook):
            raise TypeError("hook must be callable")
        self._log_hooks.append(hook)

    def _emit_log(self, event: str, data: Dict[str, Any]) -> None:
        """Emit an event to all registered log hooks, swallowing errors."""
        for hook in self._log_hooks:
            try:
                hook(event, data)
            except Exception as e:
                logger.debug("Log hook raised, suppressed: %s", e)
