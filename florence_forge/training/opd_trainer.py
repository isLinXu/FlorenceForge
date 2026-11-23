"""On-Policy Distillation (OPD) trainer for Visual Primitive reasoning.

Distills expert models (e.g., ETwG and ETwP) into a single unified
student model. Uses forward KL divergence with temperature scaling
for stable offline distillation.

Loss: L_OPD = Σ w_i * D_KL(π_Ei || π_θ) + ce_coeff * L_CE

Adapted from Thinking-with-Visual-Primitives-pytorch and integrated
into the FlorenceForge training infrastructure.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..core.backends.seq2seq import is_encoder_decoder

logger = logging.getLogger(__name__)

# Default task-to-teacher routing
TASK_TO_TEACHER: Dict[str, int] = {
    "counting": 0,
    "count_vp": 0,
    "count_vp_cot": 0,
    "spatial": 0,
    "spatial_vp": 0,
    "grounding": 0,
    "od_vp": 0,
    "od": 0,
    "phrase_grounding_vp": 0,
    "maze": 1,
    "maze_vp": 1,
    "path": 1,
    "path_vp": 1,
}


def resolve_opd_task_type(metadata: Optional[Dict[str, Any]]) -> str:
    """Normalize task metadata to OPD routing keys."""
    metadata = metadata or {}
    aliases = {
        "count_vp_cot": "counting",
        "count_vp": "counting",
        "spatial_vp": "spatial",
        "phrase_grounding_vp": "grounding",
        "maze_vp": "maze",
        "path_vp": "path",
    }
    for key in ("task_type", "base_task", "vp_task_type"):
        value = str(metadata.get(key, "")).strip().lower()
        if not value:
            continue
        return aliases.get(value, value)
    return ""


def compute_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 2.0,
    *, encoder_decoder: bool = False, row_weights: Optional[torch.Tensor] = None,
    token_count: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Forward KL: D_KL(teacher || student) with temperature scaling.

    Only computed on assistant tokens (where labels != -100).
    """
    if not encoder_decoder:
        student_logits = student_logits[:, :-1]
        teacher_logits = teacher_logits[:, :-1]
        labels = labels[:, 1:]
    teacher_log_probs = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    per_token_loss = F.kl_div(student_log_probs, teacher_log_probs,
                              reduction="none", log_target=True).sum(dim=-1)
    mask = labels.ne(-100)
    if row_weights is not None:
        per_token_loss = per_token_loss * row_weights[:, None]
    count = mask.sum() if token_count is None else token_count
    loss = per_token_loss.masked_fill(~mask, 0).sum() / count.clamp(min=1)

    return loss * (temperature ** 2)


class OPDTrainer:
    """On-Policy Distillation trainer.

    Distills multiple expert teachers into a single student model.
    Teachers are routed by task type, with fallback to weighted
    averaging for unknown tasks.
    """

    def __init__(
        self,
        student: nn.Module,
        teachers: List[Optional[nn.Module]],
        teacher_weights: Optional[List[float]] = None,
        task_routing: Optional[Dict[str, int]] = None,
        temperature: float = 2.0,
        ce_coeff: float = 0.3,
        lr: float = 5e-7,
        weight_decay: float = 0.01,
        gradient_accumulation_steps: int = 8,
        max_grad_norm: float = 1.0,
        warmup_ratio: float = 0.03,
        device: str = "cuda",
    ):
        self.encoder_decoder = is_encoder_decoder(student)
        self.student = student
        self.teachers = teachers
        if all(teacher is None for teacher in teachers):
            raise ValueError("OPD requires an available teacher")
        weights = [1.0] * len(teachers) if teacher_weights is None else teacher_weights
        if len(weights) != len(teachers) or any(w < 0 or not math.isfinite(w) for w in weights):
            raise ValueError("Expected one finite nonnegative weight for each configured teacher")
        active_weights = [w if teacher is not None else 0.0 for teacher, w in zip(teachers, weights)]
        total = sum(active_weights)
        if total <= 0 or not math.isfinite(total):
            raise ValueError("Available teacher weights must have a finite positive sum")
        self.teacher_weights = [w / total for w in active_weights]
        self.task_routing = TASK_TO_TEACHER if task_routing is None else task_routing
        if gradient_accumulation_steps < 1 or temperature <= 0 or not math.isfinite(temperature):
            raise ValueError("OPD accumulation steps and temperature must be positive")
        if not 0 <= warmup_ratio <= 1 or max_grad_norm < 0:
            raise ValueError("Expected warmup_ratio in [0, 1] and nonnegative max_grad_norm")
        self.max_grad_norm = max_grad_norm
        self.warmup_ratio = warmup_ratio
        self.temperature = temperature
        self.ce_coeff = ce_coeff
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.device = device

        # Freeze all teachers
        for t in self.teachers:
            if t is None:
                continue
            t.eval()
            for p in t.parameters():
                p.requires_grad = False

        self.optimizer = AdamW(
            [p for p in self.student.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )

    def _teacher_routes(self, batch: Dict[str, Any], size: int) -> list[Optional[int]]:
        task_types = batch.get("task_types", batch.get("task_type"))
        if isinstance(task_types, str) or task_types is None:
            task_types = [task_types] * size
        metadata = batch.get("metadata") or [{} for _ in range(size)]
        if len(task_types) != size or len(metadata) != size:
            raise ValueError("OPD task types and metadata must align with the batch")
        routes = []
        for task, info in zip(task_types, metadata):
            key = resolve_opd_task_type({"task_type": task}) if task else ""
            index = self.task_routing.get(key)
            if index is None and isinstance(info, dict):
                index = self.task_routing.get(resolve_opd_task_type(info))
            if index is not None and 0 <= index < len(self.teachers) and self.teachers[index] is not None:
                routes.append(index)
            else:
                routes.append(None)
        return routes

    def train_step(
        self,
        batch: Dict[str, Any],
        *, accumulation_size: Optional[int] = None,
    ) -> Dict[str, float]:
        """Single OPD training step.

        Args:
            batch: Dictionary with model inputs including 'labels',
                   'metadata', and any extra tensors.

        Returns:
            Dictionary with loss, kl_loss, ce_loss statistics.
        """
        model_inputs = {
            k: v.to(self.device) for k, v in batch.items()
            if isinstance(v, torch.Tensor) and k not in {
                "reference_ids", "prompt_input_ids", "prompt_attention_mask", "loss_weights"
            }
        }

        labels = model_inputs["labels"]
        token_count = (labels if self.encoder_decoder else labels[:, 1:]).ne(-100).sum()
        if token_count.item() == 0:
            raise ValueError("OPD batch has no supervised target tokens")
        routes = self._teacher_routes(batch, labels.shape[0])
        student_outputs = self.student(**model_inputs)
        student_logits = student_outputs.logits
        ce_loss = student_outputs.loss
        teacher_inputs = {k: v for k, v in model_inputs.items() if self.encoder_decoder or k != "labels"}
        kl_loss = student_logits.new_zeros((), dtype=torch.float32)
        for index, teacher in enumerate(self.teachers):
            if teacher is None:
                continue
            weights = [self.teacher_weights[index] if route is None else float(route == index)
                       for route in routes]
            rows = [row for row, weight in enumerate(weights) if weight > 0]
            if not rows:
                continue
            inputs = {
                key: value[rows] if value.ndim and value.shape[0] == labels.shape[0] else value
                for key, value in teacher_inputs.items()
            }
            with torch.no_grad():
                teacher_logits = teacher(**inputs).logits
            kl_loss = kl_loss + compute_distill_loss(
                student_logits[rows], teacher_logits, labels[rows], self.temperature,
                encoder_decoder=self.encoder_decoder,
                row_weights=kl_loss.new_tensor([weights[row] for row in rows]),
                token_count=token_count,
            )

        loss = self.ce_coeff * ce_loss + kl_loss
        (loss / (accumulation_size or self.gradient_accumulation_steps)).backward()
        return {
            "loss": loss.item(),
            "kl_loss": kl_loss.item(),
            "ce_loss": ce_loss.item(),
        }

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int = 0,
        save_dir: Optional[Path] = None,
        save_every: int = 1,
        scheduler=None,
    ) -> Dict[str, float]:
        """Run one epoch of OPD training."""

        self.student.train()
        total_loss = 0.0
        total_kl = 0.0
        total_ce = 0.0
        num_batches = 0

        batches = len(dataloader)
        if batches == 0:
            raise ValueError("OPD training loader is empty")
        pbar = tqdm(dataloader, desc=f"OPD Epoch {epoch}")
        for step, batch in enumerate(pbar):
            window_start = step - step % self.gradient_accumulation_steps
            window_size = min(self.gradient_accumulation_steps, batches - window_start)
            step_stats = self.train_step(batch, accumulation_size=window_size)

            if (step + 1) % self.gradient_accumulation_steps == 0 or \
               (step + 1) == len(dataloader):
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                self.optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                self.optimizer.zero_grad()

            total_loss += step_stats["loss"]
            total_kl += step_stats["kl_loss"]
            total_ce += step_stats["ce_loss"]
            num_batches += 1

            pbar.set_postfix({
                "loss": f"{step_stats['loss']:.3f}",
                "kl": f"{step_stats['kl_loss']:.3f}",
                "ce": f"{step_stats['ce_loss']:.3f}",
            })

        avg_loss = total_loss / max(num_batches, 1)
        avg_kl = total_kl / max(num_batches, 1)
        avg_ce = total_ce / max(num_batches, 1)

        logger.info(
            f"OPD Epoch {epoch} avg loss: {avg_loss:.4f} "
            f"(kl={avg_kl:.4f}, ce={avg_ce:.4f})"
        )

        if save_dir and (epoch + 1) % save_every == 0:
            epoch_dir = save_dir / f"epoch_{epoch}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            if hasattr(self.student, 'save_pretrained'):
                self.student.save_pretrained(str(epoch_dir))
            else:
                torch.save(self.student.state_dict(), epoch_dir / "model.pt")

        return {"loss": avg_loss, "kl_loss": avg_kl, "ce_loss": avg_ce}

    def train(
        self,
        dataloader: DataLoader,
        num_epochs: int = 1,
        save_dir: Optional[Path] = None,
        save_every: int = 1,
    ) -> Dict[str, Any]:
        """Run the full multi-epoch OPD training (unified entrypoint).

        Mirrors :meth:`SFTTrainer.train` and :meth:`GRPOTrainer.train` so all
        three TVP stages expose a consistent ``train()`` interface; per-epoch
        work is delegated to :meth:`train_epoch`.

        Returns:
            ``{"train_loss", "epochs": {epoch_i: stats}, "total_epochs"}``.
        """
        epoch_results: Dict[str, Any] = {}
        losses: List[float] = []
        updates = math.ceil(len(dataloader) / self.gradient_accumulation_steps) * num_epochs
        warmup = int(updates * self.warmup_ratio)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: min((step + 1) / warmup, 1.0)
        ) if warmup else None
        for epoch in range(num_epochs):
            stats = self.train_epoch(
                dataloader=dataloader,
                epoch=epoch,
                save_dir=save_dir,
                save_every=save_every,
                scheduler=scheduler,
            )
            epoch_results[f"epoch_{epoch}"] = stats
            losses.append(float(stats.get("loss", 0.0)))
        return {
            "train_loss": sum(losses) / max(len(losses), 1),
            "epochs": epoch_results,
            "total_epochs": num_epochs,
        }
