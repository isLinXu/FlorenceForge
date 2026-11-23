"""训练器检查点管理模块

提供训练检查点保存、加载、清理，以及 ``save_model_only`` / ``load_model_only`` 工具函数。
"""
import json
import logging
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn

from ..core.config import TrainingConfig
from ..utils.torch_serialization import safe_torch_load
from ._checkpoint_io import atomic_torch_save, load_checkpoint_file, prune_checkpoints

logger = logging.getLogger(__name__)


class CheckpointManager:
    """检查点管理器
    
    负责模型检查点的保存、加载、清理和合并
    支持异步保存和多检查点管理
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        accelerator=None
    ):
        """初始化检查点管理器
        
        Args:
            model: 训练模型
            config: 训练配置
            accelerator: Accelerate 加速器（可选）
        """
        self.model = model
        self.config = config
        self.accelerator = accelerator
        
        # 检查点保存配置
        self.output_dir = Path(config.output_dir)
        self.keep_checkpoints = getattr(config, "keep_checkpoints", getattr(config, "save_total_limit", 3))
        self.save_best_only = getattr(config, "save_best_only", False)
        
        # 异步保存相关
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._saving_lock = threading.Lock()
        self._current_save_future = None
        
        # 最佳模型跟踪
        self.best_metric_value = float('inf')
        self.best_checkpoint_path = None
    
    def save_checkpoint(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        lr_scheduler,
        metrics: Optional[Dict[str, float]] = None,
        is_best: bool = False,
        async_save: bool = True,
        lora_manager=None,
        global_step: Optional[int] = None,
        patience_counter: int = 0,
    ) -> None:
        """Save a consistent checkpoint snapshot, optionally on a worker thread."""
        if self.save_best_only and not is_best:
            return

        self._wait_for_pending_save()
        checkpoint_dir = self.output_dir / f"checkpoint-epoch-{epoch}"
        if is_best:
            self.best_checkpoint_path = checkpoint_dir
            self.best_metric_value = (metrics or {}).get("val_loss", self.best_metric_value)
        # DDP has a full replica on every rank. Sharded backends may require
        # collective state-dict operations and follow their existing save path.
        if self._is_ddp_replica():
            return

        # Snapshot live tensors on the training thread. Passing model/optimizer
        # objects to the worker would let the next training step mutate them
        # while they are being serialized.
        checkpoint = self._build_checkpoint_snapshot(
            epoch=epoch,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            metrics=metrics,
            lora_manager=lora_manager,
            global_step=global_step,
        )
        checkpoint["selection_state"] = {
            "best_metric": self.best_metric_value,
            "best_checkpoint": os.path.relpath(self.best_checkpoint_path, checkpoint_dir)
                               if self.best_checkpoint_path is not None else None,
            "patience_counter": patience_counter,
        }

        if async_save:
            self._current_save_future = self._executor.submit(
                self._do_save_checkpoint,
                checkpoint_dir,
                checkpoint,
                is_best,
            )
            logger.info(f"📦 检查点保存任务已提交（异步）：{checkpoint_dir}")
        else:
            self._do_save_checkpoint(checkpoint_dir, checkpoint, is_best)

    def _is_ddp_replica(self) -> bool:
        return (isinstance(self.model, torch.nn.parallel.DistributedDataParallel)
                and self.accelerator is not None and not self.accelerator.is_main_process)

    def _build_checkpoint_snapshot(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        lr_scheduler,
        metrics: Optional[Dict[str, float]],
        lora_manager=None,
        global_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self._snapshot_to_cpu(
                self._get_model_state_dict()
            ),
            "optimizer_state_dict": self._snapshot_to_cpu(
                optimizer.state_dict()
            ),
            "lr_scheduler_state_dict": self._snapshot_to_cpu(
                lr_scheduler.state_dict() if lr_scheduler is not None else None
            ),
            "metrics": self._snapshot_to_cpu(metrics or {}),
            "config": self._snapshot_to_cpu(self._config_to_dict()),
        }
        if global_step is not None:
            checkpoint["global_step"] = global_step
            checkpoint["step_unit"] = "optimizer_update"
        if lora_manager is not None:
            lora_state = self._snapshot_to_cpu(
                self._collect_lora_state(lora_manager)
            )
            if lora_state:
                checkpoint["lora_state"] = lora_state
        return checkpoint

    @classmethod
    def _snapshot_to_cpu(cls, value):
        """Recursively detach tensors and copy mutable checkpoint metadata."""
        if isinstance(value, torch.Tensor):
            return value.detach().to(device="cpu", copy=True)
        if isinstance(value, dict):
            return {
                cls._snapshot_to_cpu(key): cls._snapshot_to_cpu(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._snapshot_to_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._snapshot_to_cpu(item) for item in value)
        import copy

        return copy.deepcopy(value)

    def _do_save_checkpoint(
        self,
        checkpoint_dir: Path,
        checkpoint: Dict[str, Any],
        is_best: bool,
    ) -> None:
        """Serialize an immutable snapshot without touching live training state."""
        with self._saving_lock:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = checkpoint_dir / "checkpoint.pt"
            atomic_torch_save(checkpoint, checkpoint_path)

            config_path = checkpoint_dir / "config.json"
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(checkpoint["config"], f, indent=2, ensure_ascii=False)

            lora_state = checkpoint.get("lora_state")
            if lora_state:
                lora_path = checkpoint_dir / "lora_state.json"
                with open(lora_path, "w", encoding="utf-8") as f:
                    json.dump(lora_state, f, indent=2, ensure_ascii=False)

            if is_best:
                (checkpoint_dir / "BEST_MODEL").touch()

            logger.info(f"✅ 检查点已保存：{checkpoint_dir}")
            self._cleanup_old_checkpoints()

    def _config_to_dict(self) -> Dict[str, Any]:
        """返回可 JSON 序列化的配置字典。"""
        if hasattr(self.config, "to_dict"):
            return self.config.to_dict()
        if hasattr(self.config, "model_dump"):
            return self.config.model_dump()
        return dict(getattr(self.config, "__dict__", {}))
    
    def _get_model_state_dict(self) -> Dict[str, Any]:
        """获取模型状态字典（兼容 accelerate 和原生 PyTorch）
        
        Returns:
            模型状态字典
        """
        if self.accelerator is not None:
            # 使用 accelerate 的保存方法
            return self.accelerator.get_state_dict(self.model)
        else:
            # 处理 DataParallel / DistributedDataParallel
            if hasattr(self.model, 'module'):
                return self.model.module.state_dict()
            else:
                return self.model.state_dict()
    
    def _cleanup_old_checkpoints(self) -> None:
        """清理旧检查点（保留最近 N 个，保护最佳模型）"""
        import shutil

        checkpoint_dirs = [
            d for d in self.output_dir.glob("checkpoint-epoch-*") if d.is_dir()
        ]

        def _remove(d: Path) -> None:
            shutil.rmtree(d)
            logger.info(f"🗑️  已删除旧检查点：{d}")

        prune_checkpoints(
            checkpoint_dirs,
            self.keep_checkpoints,
            sort_key=lambda d: d.stat().st_mtime,
            is_protected=lambda d: (d / "BEST_MODEL").exists(),
            remove=_remove,
        )
    
    def _wait_for_pending_save(self) -> None:
        """等待待处理的异步保存任务完成"""
        if self._current_save_future is not None:
            logger.debug("等待上一次异步保存完成...")
            self._current_save_future.result()
            self._current_save_future = None
    
    def load_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[Any] = None,
        strict: bool = True,
        lora_manager=None,
    ) -> Dict[str, Any]:
        """加载检查点
        
        Args:
            checkpoint_path: 检查点路径（目录或 .pt 文件）
            optimizer: 优化器（可选，用于恢复优化器状态）
            lr_scheduler: 学习率调度器（可选）
            strict: 是否严格匹配模型参数
            lora_manager: LoRA 管理器（可选，用于恢复 LoRA 状态）
        
        Returns:
            检查点元数据（epoch, metrics 等）
        """
        checkpoint_path = Path(checkpoint_path)
        
        # 处理目录路径
        if checkpoint_path.is_dir():
            checkpoint_file = checkpoint_path / "checkpoint.pt"
        else:
            checkpoint_file = checkpoint_path
        
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"检查点文件不存在：{checkpoint_file}")
        
        logger.info(f"📂 加载检查点：{checkpoint_file}")
        
        # 加载检查点（统一 fail-closed 安全加载）
        checkpoint = load_checkpoint_file(
            checkpoint_file, map_location="cpu", context="Training checkpoint"
        )
        
        # 恢复模型状态
        if self.accelerator is not None:
            # 使用 accelerate 的加载方法
            self.accelerator.unwrap_model(self.model).load_state_dict(
                checkpoint['model_state_dict'],
                strict=strict
            )
        else:
            # 处理 DataParallel / DistributedDataParallel
            if hasattr(self.model, 'module'):
                self.model.module.load_state_dict(
                    checkpoint['model_state_dict'],
                    strict=strict
                )
            else:
                self.model.load_state_dict(
                    checkpoint['model_state_dict'],
                    strict=strict
                )
        
        # 恢复优化器状态
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 恢复学习率调度器状态
        if lr_scheduler is not None and checkpoint.get('lr_scheduler_state_dict') is not None:
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        
        # 恢复 LoRA 状态（如果提供了 lora_manager）
        if lora_manager is not None and checkpoint_path.is_dir():
            self.restore_lora_state(lora_manager, checkpoint_path)
        
        logger.info(f"✅ 检查点加载完成（Epoch {checkpoint.get('epoch', 'unknown')}）")

        global_step = checkpoint.get("global_step", 0)
        accumulation = (checkpoint.get("config") or {}).get("gradient_accumulation_steps", 1)
        if "step_unit" not in checkpoint and accumulation > 1:
            # AdamW records actual updates per parameter, including skipped AMP steps.
            state = (checkpoint.get("optimizer_state_dict") or {}).get("state", {})
            steps = [int(param["step"]) for param in state.values() if "step" in param]
            if steps:
                global_step = max(steps)
            else:
                global_step //= accumulation
                logger.warning("Estimated optimizer updates from a legacy microbatch counter")

        metadata = {
            'epoch': checkpoint.get('epoch', 0),
            'metrics': checkpoint.get('metrics', {}),
            'config': checkpoint.get('config', {}),
            'global_step': global_step,
        }

        if 'selection_state' in checkpoint:
            metadata['selection_state'] = checkpoint['selection_state']

        # Include LoRA state if present in checkpoint
        if 'lora_state' in checkpoint:
            metadata['lora_state'] = checkpoint['lora_state']

        # Also check for standalone lora_state.json file
        if checkpoint_path.is_dir():
            lora_json = checkpoint_path / "lora_state.json"
            if lora_json.exists() and 'lora_state' not in metadata:
                with open(lora_json, "r", encoding="utf-8") as f:
                    metadata['lora_state'] = json.load(f)

        return metadata

    def resume_training_state(
        self,
        checkpoint_path: Union[str, Path],
        optimizer: torch.optim.Optimizer,
        lr_scheduler,
        training_loop=None,
        lora_manager=None,
    ) -> Dict[str, Any]:
        """Resume training state from a checkpoint.

        Restores optimizer, scheduler, global_step, best_metric, and
        optionally LoRA state, then returns metadata.

        Args:
            checkpoint_path: Path to checkpoint directory or .pt file
            optimizer: Optimizer to restore
            lr_scheduler: LR scheduler to restore
            training_loop: TrainingLoop to restore global_step / best_metric
            lora_manager: LoRA manager to restore adapter state

        Returns:
            Checkpoint metadata dict
        """
        metadata = self.load_checkpoint(
            checkpoint_path=checkpoint_path,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            lora_manager=lora_manager,
        )

        directory = Path(checkpoint_path)
        if directory.is_file():
            directory = directory.parent
        state = metadata.get("selection_state")
        if state is None:
            # Older runs kept a marker on each improvement. Ignore markers
            # after the restored epoch (resuming from an earlier checkpoint).
            best_path = None
            best_epoch = -1
            if directory.name.startswith("checkpoint-epoch-"):
                for marker in directory.parent.glob("checkpoint-epoch-*/BEST_MODEL"):
                    suffix = marker.parent.name.removeprefix("checkpoint-epoch-")
                    if suffix.isdecimal() and best_epoch < int(suffix) <= metadata["epoch"]:
                        best_epoch, best_path = int(suffix), marker.parent
            best = metadata["metrics"].get("val_loss", float("inf"))
            if best_path is not None and best_path != directory:
                prior = load_checkpoint_file(best_path / "checkpoint.pt", map_location="cpu",
                                             context="Legacy best checkpoint")
                best = prior.get("metrics", {}).get("val_loss", best)
            state = {
                "best_metric": best,
                "best_checkpoint": os.path.relpath(best_path, directory) if best_path else None,
                "patience_counter": 0,
            }
            metadata["selection_state"] = state

        reference = state.get("best_checkpoint")
        self.best_checkpoint_path = (directory / reference).resolve() if reference else None
        self.best_metric_value = state["best_metric"]
        if training_loop is not None:
            training_loop.global_step = metadata["global_step"]
            training_loop.best_metric = self.best_metric_value
            training_loop.patience_counter = state["patience_counter"]

        return metadata
    
    def save_final_model(
        self,
        merge_lora: bool = False,
        lora_manager=None
    ) -> None:
        """保存最终模型
        
        Args:
            merge_lora: 是否合并 LoRA 权重
            lora_manager: LoRA 管理器（当 merge_lora=True 时需要）
        """
        if self._is_ddp_replica():
            return
        final_dir = self.output_dir / "final_model"
        final_dir.mkdir(parents=True, exist_ok=True)
        
        # 合并 LoRA 权重（如果需要）
        if merge_lora:
            logger.info("合并 LoRA 权重...")
            from .model_merger import ModelMerger

            merger = ModelMerger(lora_manager)
            model_to_merge = self.model
            if self.accelerator is not None:
                model_to_merge = self.accelerator.unwrap_model(self.model)
            model_to_save = merger.merge_all_adapters(model_to_merge)
        else:
            model_to_save = self.model
        
        # 保存模型。对 accelerate 包装场景，必须优先 unwrap 后调用 save_pretrained，
        # 否则会把外层包装器的 state_dict 前缀一并写进 safetensors。
        if self.accelerator is not None:
            model_to_save = self.accelerator.unwrap_model(model_to_save)

        if hasattr(model_to_save, 'module'):
            model_to_save = model_to_save.module

        if hasattr(model_to_save, 'save_pretrained'):
            model_to_save.save_pretrained(final_dir)
        elif self.accelerator is not None:
            self.accelerator.save_model(model_to_save, final_dir)
        else:
            raise RuntimeError("最终模型对象不支持 save_pretrained，且没有可用 accelerator.save_model 回退路径")
        
        logger.info(f"💾 最终模型已保存：{final_dir}")
    
    def get_best_checkpoint_path(self) -> Optional[Path]:
        """获取最佳检查点路径
        
        Returns:
            最佳检查点路径，如果不存在则返回 None
        """
        return self.best_checkpoint_path
    
    def cleanup(self) -> None:
        """清理资源"""
        # 等待所有异步保存完成
        self._wait_for_pending_save()
        self._executor.shutdown(wait=True)

    # ------------------------------------------------------------------
    # LoRA state helpers
    # ------------------------------------------------------------------

    def _collect_lora_state(self, lora_manager) -> Dict[str, Any]:
        """Collect serialisable LoRA state from a LoRAManager instance.

        Prefers ``lora_manager.export_state()`` when available (returns a
        plain dict suitable for JSON); falls back to extracting known
        attributes.
        """
        if lora_manager is None:
            return {}

        # Preferred path: manager knows how to export itself
        if hasattr(lora_manager, "export_state"):
            try:
                state = lora_manager.export_state()
                if isinstance(state, dict):
                    return state
            except Exception:
                pass

        # Fallback: scrape known attributes
        state: Dict[str, Any] = {}
        for attr in ("active_adapters", "frozen_adapters", "shared_adapters",
                      "task_configs", "base_config"):
            val = getattr(lora_manager, attr, None)
            if val is not None:
                try:
                    import json
                    json.dumps(val)  # test serializability
                    state[attr] = val
                except (TypeError, ValueError):
                    state[attr] = str(val)
        return state

    def save_lora_state(self, lora_manager, checkpoint_dir: Path) -> None:
        """Persist LoRA manager state alongside a checkpoint."""
        state = self._collect_lora_state(lora_manager)
        if not state:
            return
        lora_path = checkpoint_dir / "lora_state.json"
        with open(lora_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        logger.info("LoRA state saved to %s", lora_path)

    def restore_lora_state(self, lora_manager, checkpoint_dir: Path) -> None:
        """Restore LoRA manager state from a checkpoint directory."""
        lora_path = checkpoint_dir / "lora_state.json"
        if not lora_path.exists():
            logger.debug("No LoRA state file at %s, skipping restore", lora_path)
            return
        with open(lora_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        if hasattr(lora_manager, "import_state"):
            lora_manager.import_state(state)
        elif hasattr(lora_manager, "load_state"):
            lora_manager.load_state(state)
        else:
            logger.warning("LoRA manager has no import_state/load_state method; "
                           "cannot restore LoRA state from checkpoint")
        logger.info("LoRA state restored from %s", lora_path)


def save_model_only(
    model: nn.Module,
    save_path: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """仅保存模型 state_dict（原子写）。"""
    save_data = {
        "model_state_dict": model.state_dict(),
        "metadata": metadata or {},
        "timestamp": datetime.now().isoformat(),
    }
    atomic_torch_save(save_data, save_path)


def load_model_only(
    model: nn.Module,
    load_path: Union[str, Path],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """仅加载模型 state_dict。"""
    load_kwargs: Dict[str, Any] = {}
    if device is not None:
        load_kwargs["map_location"] = device
    save_data = safe_torch_load(load_path, context="Model checkpoint", **load_kwargs)
    model.load_state_dict(save_data["model_state_dict"])
    return save_data.get("metadata", {})
