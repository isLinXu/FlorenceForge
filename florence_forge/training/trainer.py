#!/usr/bin/env python3
"""
Florence Forge — 多任务训练器（模块化训练栈）

组合 ``TrainingLoop``、``CheckpointManager``、``DeviceConfigurator`` 等子模块，
提供 FSDP/DeepSpeed、激活重计算、异步 checkpoint、LoRA 与多任务训练能力。
"""

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_scheduler

from ._accelerator_compat import Accelerator
from ..core.callbacks import create_default_callbacks
from ..core.config import TrainingConfig
from ..data.dataset import MultiTaskDataset
from ..data.loader import TaskDataLoader
from ..utils.training_logging import (
    format_epoch_summary,
    format_training_complete,
    format_training_start,
)
from .async_checkpoint import AsyncCheckpointSaver
from .checkpoint_manager import CheckpointManager
from .deepspeed_plugin import DeepSpeedPlugin
from .device_config import DeviceConfigurator
from .fsdp_plugin import FSDPPlugin
from .gradient_checkpoint_optimizer import (
    ActivationRecomputePolicy,
    GradientCheckpointOptimizer,
)
from .gradient_validator import GradientValidationConfig, GradientValidator
from .lora_manager import LoRAManager
from .memory_monitor import MemoryMonitor, MemoryMonitorConfig
from .model_merger import ModelMerger
from .scheduler import TaskScheduler
from .training_loop import TrainingLoop

logger = logging.getLogger(__name__)


class MultiTaskTrainer:
    """多任务训练器

    职责分离到独立组件：
    - DeviceConfigurator: 设备与混合精度
    - CheckpointManager: 检查点管理
    - TrainingLoop: 训练/验证循环
    - GradientCheckpointOptimizer: 梯度检查点（4 档策略）
    - AsyncCheckpointSaver: 异步检查点保存
    - FSDPPlugin / DeepSpeedPlugin: 分布式训练
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataset: MultiTaskDataset,
        val_dataset: Optional[MultiTaskDataset] = None,
        config: Optional[TrainingConfig] = None,
        accelerator: Optional[Accelerator] = None,
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config or TrainingConfig()

        self.device_config = DeviceConfigurator(self.config)
        self.fsdp_plugin = FSDPPlugin()
        self.deepspeed_plugin = DeepSpeedPlugin()

        if accelerator is None:
            self.accelerator = self._create_accelerator()
        else:
            self.accelerator = accelerator

        self.checkpoint_manager = CheckpointManager(
            model=self.model,
            config=self.config,
            accelerator=self.accelerator,
        )
        self.training_loop = TrainingLoop(
            model=self.model,
            config=self.config,
            accelerator=self.accelerator,
        )

        recompute_policy = self._resolve_recompute_policy()
        self.gradient_optimizer = GradientCheckpointOptimizer(
            model=self.model,
            config=self.config,
            policy=recompute_policy,
        )
        self.async_checkpoint_saver = AsyncCheckpointSaver(
            checkpoint_dir=str(Path(self.config.output_dir) / "checkpoints"),
            max_checkpoints=getattr(self.config, "max_checkpoints", 5),
            async_save=getattr(self.config, "async_checkpoint", True),
        )

        self.optimizer = None
        self.lr_scheduler = None
        self.train_dataloader = None
        self.val_dataloader = None

        self.task_scheduler = None
        self.lora_manager = None
        self.model_merger = None
        self.callback_manager = None
        self.gradient_validator = None
        self.memory_monitor = None

        self.csv_file = None
        self.csv_writer = None

        self.current_epoch = 0
        self.completed_epochs = 0
        self.global_step = 0
        self.best_metric = float("inf")
        self._resume_checkpoint_path: Optional[Path] = None

    @property
    def output_dir(self) -> Path:
        return Path(self.config.output_dir)

    def _resolve_recompute_policy(self) -> ActivationRecomputePolicy:
        policy_name = getattr(self.config, "activation_recompute_policy", None)
        if policy_name:
            try:
                return ActivationRecomputePolicy[policy_name]
            except KeyError:
                logger.warning("未知的激活重计算策略: %s，使用 off", policy_name)

        model_settings = getattr(self.config, "model_settings", None)
        if model_settings is None:
            return ActivationRecomputePolicy.off

        strategy = getattr(model_settings, "activation_checkpointing_strategy", "none")
        strategy_map = {
            "none": ActivationRecomputePolicy.off,
            "selective": ActivationRecomputePolicy.low,
            "auto": ActivationRecomputePolicy.medium,
            "full": ActivationRecomputePolicy.high,
        }
        if strategy in strategy_map:
            return strategy_map[strategy]
        if getattr(model_settings, "gradient_checkpointing", False):
            return ActivationRecomputePolicy.high
        return ActivationRecomputePolicy.off

    def _should_emit_console_log(self) -> bool:
        return self.accelerator is None or getattr(
            self.accelerator, "is_local_main_process", True
        )

    def _create_accelerator(self) -> Accelerator:
        self.device_config.setup_device()
        mixed_precision = self.device_config.determine_mixed_precision()

        accel_kwargs = {
            "mixed_precision": mixed_precision,
            "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            "log_with": "tensorboard" if self.config.logging_dir else None,
            "project_dir": self.config.logging_dir,
        }

        dist_config = self.config.distributed_settings
        if dist_config.enabled or dist_config.strategy != "none":
            plugin = self.device_config.build_distributed_plugin(dist_config)
            if plugin is not None:
                if dist_config.strategy == "fsdp":
                    accel_kwargs["fsdp_plugin"] = plugin
                elif dist_config.strategy == "deepspeed":
                    accel_kwargs["deepspeed_plugin"] = plugin
            elif dist_config.strategy == "fsdp" and not self.fsdp_plugin.is_available:
                logger.warning("FSDP 不可用，回退到单卡训练")
            elif dist_config.strategy == "deepspeed" and not self.deepspeed_plugin.is_available:
                logger.warning("DeepSpeed 不可用，回退到单卡训练")

        return Accelerator(**accel_kwargs)

    def setup_training(self) -> None:
        """Build the training graph in a deterministic lifecycle order.

        Adapters must exist before the optimizer is created, and every component
        must be rebound after ``accelerator.prepare`` because prepare may return
        a wrapped model rather than mutating the original object.
        """
        if self.optimizer is not None:
            return

        logger.info("Setting up training environment...")
        self._setup_dataloaders()
        self._setup_lora()

        self.gradient_optimizer.model = self.model
        self.gradient_optimizer.enable_gradient_checkpointing()
        self.gradient_optimizer.disable_kv_cache_for_training()
        self._setup_optimizer()
        if getattr(self.accelerator, "distributed_type", None) in ("FSDP", "DEEPSPEED", "MEGATRON_LM"):
            self._setup_lr_scheduler()

        if getattr(self.config, "use_task_scheduler", False):
            task_types = list(getattr(self.train_dataset, "task_indices", {}).keys())
            self.task_scheduler = TaskScheduler(
                task_types=task_types,
                config=getattr(self.config, "task_scheduling_settings", None),
            )

        if getattr(self.config, "use_callbacks", False):
            self.callback_manager = create_default_callbacks(self.config)
            self.training_loop.callback_manager = self.callback_manager

        if getattr(self.config, "enable_memory_monitoring", False):
            self.memory_monitor = MemoryMonitor(MemoryMonitorConfig())

        self.model, self.optimizer, self.train_dataloader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_dataloader
        )
        if isinstance(self.model, torch.nn.parallel.DistributedDataParallel) and self.val_dataset is not None:
            # Keep each original validation batch intact. Ranks can receive zero batches.
            world = self.accelerator.num_processes
            rank = self.accelerator.process_index
            batch_size = self.config.data_settings.batch_size
            batches = len(self.val_dataloader)
            start = (batches * rank // world) * batch_size
            end = min(len(self.val_dataset), (batches * (rank + 1) // world) * batch_size)
            self.val_dataloader = self._validation_loader(sampler=range(start, end))
        elif self.val_dataloader is not None and getattr(self.accelerator, "num_processes", 1) == 1:
            self.val_dataloader = self.accelerator.prepare(self.val_dataloader)
        # Budget from per-rank batches. DDP shares one optimizer-update clock
        # across ranks, so its scheduler must advance exactly once per update.
        if self.lr_scheduler is None:
            self._setup_lr_scheduler()
        if not isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
            self.lr_scheduler = self.accelerator.prepare(self.lr_scheduler)

        # LoRA and Accelerate may both replace the model object. Never leave the
        # training loop, checkpoint manager or validators holding a stale model.
        self.training_loop.model = self.model
        self.checkpoint_manager.model = self.model
        self.gradient_optimizer.model = self.model
        if getattr(self.config, "enable_gradient_validation", False):
            self.gradient_validator = GradientValidator(
                self.model, GradientValidationConfig()
            )

        if self._resume_checkpoint_path is not None:
            self._restore_training_state(self._resume_checkpoint_path)
            self._resume_checkpoint_path = None

        self._init_csv_logger()
        logger.info("Training environment setup complete")

    def _setup_lora(self) -> None:
        """Inject adapters before collecting optimizer parameters."""
        if not self.config.use_lora:
            return

        lora_config = self.config.model_settings.lora_config

        self.lora_manager = LoRAManager(lora_config)
        self.model_merger = ModelMerger(self.lora_manager)
        if getattr(self.model, "is_peft_model", False):
            logger.info("检测到模型已在加载阶段注入 LoRA，复用现有 PEFT 模型")
            return

        task_types = list(getattr(self.train_dataset, "task_indices", {}).keys())
        if task_types:
            first_task = task_types[0]
            self.model = self.lora_manager.apply_lora_to_model(self.model, first_task)
            for task_type in task_types[1:]:
                self.lora_manager.add_adapter_to_model(self.model, task_type)
            if hasattr(self.lora_manager, "print_trainable_parameters"):
                self.lora_manager.print_trainable_parameters(self.model)

    def _setup_dataloaders(self) -> None:
        data = self.config.data_settings
        device_type = self.device_config.device_type or self.device_config.setup_device()
        pin_memory = bool(data.pin_memory and device_type == "cuda")
        self.train_dataloader = TaskDataLoader(
            dataset=self.train_dataset,
            config=data, shard_sampler=False,
            batch_size=data.batch_size,
            shuffle=data.shuffle,
            num_workers=data.num_workers,
            pin_memory=pin_memory,
            drop_last=data.drop_last,
        ).get_dataloader()
        if self.val_dataset is not None:
            self.val_dataloader = self._validation_loader()

    def _validation_loader(self, sampler=None):
        data = self.config.data_settings
        return TaskDataLoader(
            dataset=self.val_dataset, config=data, sampling_strategy="sequential",
            batch_size=data.batch_size, num_workers=data.num_workers, drop_last=False,
            pin_memory=bool(data.pin_memory and self.device_config.device_type == "cuda"),
            sampler=sampler,
        ).get_dataloader()

    def _setup_optimizer(self) -> None:
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": self.config.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        self.optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=self.config.learning_rate,
            betas=(self.config.adam_beta1, self.config.adam_beta2),
            eps=self.config.adam_epsilon,
        )

    def _setup_lr_scheduler(self) -> None:
        # Schedulers advance once per optimizer update, not once per micro-batch.
        batches_per_epoch = len(self.train_dataloader)
        accumulation = max(1, self.config.gradient_accumulation_steps)
        updates_per_epoch = (
            batches_per_epoch + accumulation - 1
        ) // accumulation
        num_training_steps = updates_per_epoch * self.config.num_epochs
        if self.config.max_steps is not None:
            num_training_steps = min(num_training_steps, self.config.max_steps)
        num_training_steps = max(1, num_training_steps)
        num_warmup_steps = int(num_training_steps * self.config.warmup_ratio)
        self.lr_scheduler = get_scheduler(
            name=self.config.lr_scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )

    def _init_csv_logger(self) -> None:
        if not self.config.logging_dir or not getattr(self.accelerator, "is_main_process", True):
            return
        log_dir = Path(self.config.logging_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        csv_path = log_dir / "training_metrics.csv"
        append = self.completed_epochs > 0 and csv_path.is_file() and csv_path.stat().st_size > 0
        self.csv_file = open(csv_path, "a" if append else "w", newline="", encoding="utf-8")
        fieldnames = ["epoch", "step", "loss", "learning_rate", "val_loss"]
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames)
        if not append:
            self.csv_writer.writeheader()

    def train(self) -> Dict[str, Any]:
        training_start_time = time.perf_counter()
        if self._should_emit_console_log():
            logger.info(
                format_training_start(
                    epochs=self.config.num_epochs,
                    batch_size=self.config.data_settings.batch_size,
                    gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                    logging_steps=self.config.logging_steps,
                )
            )

        if self.optimizer is None:
            self.setup_training()

        if self.callback_manager:
            self.callback_manager.on_train_begin()

        try:
            for epoch in range(self.current_epoch, self.config.num_epochs):
                if self.training_loop._max_steps_reached():
                    break
                self.current_epoch = epoch
                if hasattr(self.train_dataloader, "set_epoch"):
                    self.train_dataloader.set_epoch(epoch)
                train_metrics = self.training_loop.train_epoch(
                    train_dataloader=self.train_dataloader,
                    optimizer=self.optimizer,
                    lr_scheduler=self.lr_scheduler,
                    epoch=epoch,
                    gradient_validator=self.gradient_validator,
                    memory_monitor=self.memory_monitor,
                )

                if train_metrics.get("optimizer_updates") == 0:
                    raise ValueError("Training epoch completed without an optimizer update; check batch size, labels and gradients")

                val_metrics = None
                if self.val_dataloader is not None:
                    val_metrics = self.training_loop.validate_epoch(
                        val_dataloader=self.val_dataloader,
                        epoch=epoch,
                    )

                self._record_epoch_metrics(epoch, train_metrics, val_metrics)

                # MoE 路由统计（epoch 级别诊断）
                if self.training_loop._moe_adapter is not None:
                    try:
                        routing_summary = self.training_loop._moe_adapter.summarize_routing()
                        gini = self.training_loop._moe_adapter.get_routing_gini()
                        overflow_tokens = self.training_loop._moe_adapter.get_total_overflow_tokens()
                        if self._should_emit_console_log():
                            logger.info(
                                "[MoE] Epoch %d 路由统计: layers=%d, experts=%d, "
                                "gini=%.4f, overflow_tokens=%d",
                                epoch + 1,
                                routing_summary.get("num_moe_layers", 0),
                                routing_summary.get("num_experts", 0),
                                gini,
                                overflow_tokens,
                            )
                        # 将 MoE 指标注入训练指标，供 CSV 和回调使用
                        train_metrics["moe_gini"] = gini
                        train_metrics["moe_overflow_tokens"] = overflow_tokens
                        train_metrics["moe_routing_summary"] = routing_summary
                    except Exception as exc:
                        logger.warning("MoE 路由统计收集失败: %s", exc)

                is_best = False
                if val_metrics and "val_loss" in val_metrics:
                    is_best = val_metrics["val_loss"] < self.best_metric
                    if is_best:
                        self.best_metric = val_metrics["val_loss"]

                stop_early = bool(val_metrics and self.config.early_stopping_patience > 0
                                  and self.training_loop.should_early_stop(
                                      val_metrics["val_loss"], self.config.early_stopping_patience))
                self.global_step = self.training_loop.global_step
                self.completed_epochs = epoch + 1
                self.checkpoint_manager.save_checkpoint(
                    epoch=epoch,
                    optimizer=self.optimizer,
                    lr_scheduler=self.lr_scheduler,
                    metrics={**train_metrics, **(val_metrics or {})},
                    is_best=is_best,
                    async_save=self.config.async_checkpoint,
                    lora_manager=self.lora_manager,
                    global_step=self.training_loop.global_step,
                    patience_counter=self.training_loop.patience_counter,
                )

                if stop_early:
                    logger.info("触发早停")
                    break

                if self.training_loop._max_steps_reached():
                    logger.info("已达到 max_steps=%s，停止训练", self.config.max_steps)
                    break
            # The best marker is written by the save worker; wait before looking
            # it up or restoring the best checkpoint.
            self.checkpoint_manager._wait_for_pending_save()
            if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
                self.accelerator.wait_for_everyone()
            self._maybe_restore_best_model()
            self.checkpoint_manager.save_final_model(
                merge_lora=self.config.use_lora,
                lora_manager=self.lora_manager,
            )
            if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
                self.accelerator.wait_for_everyone()
        finally:
            if self.callback_manager:
                self.callback_manager.on_train_end()
            self._cleanup()

        if self._should_emit_console_log():
            logger.info(
                format_training_complete(
                    completed_steps=self.training_loop.global_step,
                    elapsed_seconds=time.perf_counter() - training_start_time,
                    best_metric=self.best_metric,
                )
            )
        return self._get_training_summary()

    def _record_epoch_metrics(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Optional[Dict[str, float]],
    ) -> None:
        if self._should_emit_console_log():
            logger.info(
                format_epoch_summary(
                    epoch=epoch + 1,
                    total_epochs=self.config.num_epochs,
                    train_metrics=train_metrics,
                    val_metrics=val_metrics,
                )
            )
        if self.csv_writer:
            self.csv_writer.writerow(
                {
                    "epoch": epoch,
                    "step": self.training_loop.global_step,
                    "loss": train_metrics.get("loss", 0.0),
                    "learning_rate": train_metrics.get("learning_rate", 0.0),
                    "val_loss": val_metrics.get("val_loss", "") if val_metrics else "",
                }
            )
            self.csv_file.flush()

    def _save_config(self) -> None:
        """保存训练配置与数据集统计到 output_dir。"""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_to_file(output_dir / "training_config.json")
        dataset_stats = {
            "train_dataset": self.train_dataset.get_task_statistics(),
            "val_dataset": (
                self.val_dataset.get_task_statistics() if self.val_dataset else None
            ),
        }
        with open(output_dir / "dataset_statistics.json", "w", encoding="utf-8") as f:
            json.dump(dataset_stats, f, indent=2, ensure_ascii=False)

    def _get_training_summary(self) -> Dict[str, Any]:
        summary = {
            "total_epochs": self.completed_epochs,
            "global_steps": self.training_loop.global_step,
            "best_metric": self.best_metric,
            "best_checkpoint": (
                str(self.checkpoint_manager.get_best_checkpoint_path())
                if self.checkpoint_manager.get_best_checkpoint_path()
                else None
            ),
        }
        try:
            summary["final_learning_rate"] = self.training_loop._get_current_lr(
                self.lr_scheduler
            )
        except Exception:
            summary["final_learning_rate"] = None
        summary["use_lora"] = getattr(self.config, "use_lora", False)
        summary["tasks"] = getattr(self.config, "tasks", [])
        return summary

    def _maybe_restore_best_model(self) -> None:
        if not getattr(self.config, "load_best_model_at_end", False):
            return
        best_path = self.checkpoint_manager.get_best_checkpoint_path()
        if best_path is None:
            return
        self.checkpoint_manager.load_checkpoint(
            checkpoint_path=best_path, optimizer=None, lr_scheduler=None,
        )

    def _cleanup(self) -> None:
        if self.csv_file:
            self.csv_file.close()
        self.async_checkpoint_saver.shutdown(wait=True)
        self.checkpoint_manager.cleanup()

    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Resume after model, optimizer and scheduler initialization.

        CLI calls this before ``train()``. Deferring the restore until the end of
        ``setup_training()`` prevents a freshly created optimizer from
        overwriting the state that was just loaded.
        """
        path = Path(checkpoint_path)
        if self.optimizer is None:
            self._resume_checkpoint_path = path
            return
        self._restore_training_state(path)

    def _restore_training_state(self, checkpoint_path: Path) -> None:
        metadata = self.checkpoint_manager.resume_training_state(
            checkpoint_path=checkpoint_path,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            training_loop=self.training_loop,
            lora_manager=self.lora_manager,
        )
        # Checkpoints are written after an epoch completes, so resume at the
        # following epoch rather than repeating the saved one.
        self.current_epoch = int(metadata.get("epoch", -1)) + 1
        self.completed_epochs = self.current_epoch
        self.global_step = int(metadata.get("global_step", 0))
        self.training_loop.global_step = self.global_step
        self.best_metric = metadata.get("selection_state", {}).get(
            "best_metric", metadata.get("metrics", {}).get("val_loss", float("inf"))
        )
        self.training_loop.best_metric = self.best_metric

    def save_merged_model(self, output_dir: Union[str, Path]) -> None:
        if self.model_merger is None:
            logger.warning("模型合并器未初始化")
            return
        if self.accelerator is not None and not self.accelerator.is_main_process:
            return
        model_to_merge = (
            self.accelerator.unwrap_model(self.model)
            if self.accelerator is not None
            else self.model
        )
        merged_model = self.model_merger.merge_all_adapters(model_to_merge)
        merged_model.save_pretrained(output_dir)
