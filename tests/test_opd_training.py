"""Numerical and routing contracts for mixed-task distillation."""

from types import SimpleNamespace

import pytest
import torch

from florence_forge.training.opd_trainer import OPDTrainer, compute_distill_loss
from florence_forge.training.tvp_training import _resolve_teacher_paths


class TinyModel(torch.nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.config = SimpleNamespace(is_encoder_decoder=True)
        self.bias = torch.nn.Parameter(torch.tensor(bias, dtype=torch.float32))
        self.rows = []

    def forward(self, input_ids, labels, num_logits_to_keep=None):
        if num_logits_to_keep is not None:
            assert num_logits_to_keep.ndim == 0
        self.rows.append(input_ids[:, 0].tolist())
        logits = self.bias.expand(*labels.shape, -1)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
        return SimpleNamespace(logits=logits, loss=loss)


def test_mixed_routing_and_unknown_task_match_token_weighted_kl():
    student = TinyModel([0.0, 0.0])
    teachers = [TinyModel([3.0, 0.0]), TinyModel([0.0, 1.0])]
    trainer = OPDTrainer(student, teachers, teacher_weights=[3, 1], device="cpu", ce_coeff=0)
    labels = torch.tensor([[1, -100], [1, 0], [0, -100]])
    batch = {"input_ids": torch.arange(3)[:, None], "labels": labels,
             "num_logits_to_keep": torch.tensor(0),
             "task_types": ["MAZE_VP", "OD", "CAPTION"], "metadata": [{}, {}, {}]}
    stats = trainer.train_step(batch)
    assert teachers[0].rows == [[1, 2]]
    assert teachers[1].rows == [[0, 2]]
    per_token = [compute_distill_loss(student.bias[None, None], t.bias[None, None],
                                     torch.tensor([[1]]), encoder_decoder=True).item()
                 for t in teachers]
    assert stats["kl_loss"] == pytest.approx((2.75 * per_token[0] + 1.25 * per_token[1]) / 4)


def test_optional_missing_teacher_keeps_original_slot_and_weights(tmp_path):
    config = {"teacher_models": [str(tmp_path / "missing"), str(tmp_path)],
              "allow_missing_teachers": True}
    assert _resolve_teacher_paths(config) == [None, str(tmp_path)]
    trainer = OPDTrainer(TinyModel([0, 1]), [None, TinyModel([1, 0])],
                         teacher_weights=[0.8, 0.2], device="cpu")
    assert trainer.teacher_weights == [0.0, 1.0]
    assert trainer._teacher_routes({"task_types": ["MAZE_VP", "OD"]}, 2) == [1, None]
    config["teacher_models"].pop()
    with pytest.raises(ValueError, match="available teacher"):
        _resolve_teacher_paths(config)
    with pytest.raises(FileNotFoundError):
        _resolve_teacher_paths({**config, "allow_missing_teachers": False})


def test_opd_tail_update_matches_unaccumulated_gradient():
    batch = {"input_ids": torch.tensor([[2]]), "labels": torch.tensor([[1]])}
    def one_update(accumulation):
        model = TinyModel([0, 0])
        trainer = OPDTrainer(model, [TinyModel([1, 0])], gradient_accumulation_steps=accumulation,
                             max_grad_norm=0.0, device="cpu")
        trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        trainer.train_epoch([batch])
        return model.bias.detach()
    torch.testing.assert_close(one_update(8), one_update(1))


def test_opd_warmup_counts_updates_for_incomplete_accumulation():
    trainer = OPDTrainer(TinyModel([0, 1]), [TinyModel([1, 0])], lr=0.01,
                         warmup_ratio=0.75, gradient_accumulation_steps=2, device="cpu")
    rates = []
    trainer.optimizer.register_step_pre_hook(
        lambda optimizer, args, kwargs: rates.append(optimizer.param_groups[0]["lr"])
    )
    batch = {"input_ids": torch.tensor([[1]]), "labels": torch.tensor([[0]])}
    trainer.train([batch] * 3, num_epochs=2)
    assert rates == pytest.approx([0.01 / 3, 0.02 / 3, 0.01, 0.01])


def test_missing_teachers_stop_stage_before_model_load(tmp_path, monkeypatch):
    import yaml
    from florence_forge.training import tvp_training

    path = tmp_path / "opd.yaml"
    cfg = {"datasets": [{"path": "train.jsonl"}], "student_model": "student",
           "teacher_models": [str(tmp_path / "missing")], "allow_missing_teachers": True}
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(tvp_training, "load_tvp_checkpoint",
                        lambda *args, **kwargs: pytest.fail("unnecessary model load"))
    with pytest.raises(ValueError, match="available teacher"):
        tvp_training.run_tvp_opd(path)
