"""Run the public trainer under two independent Accelerate/Gloo CPU workers."""

import csv
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


def _worker(directory):
    from accelerate import Accelerator
    from torch.utils.data import default_collate
    from florence_forge.core.config import TrainingConfig
    from florence_forge.training.trainer import MultiTaskTrainer

    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2, mixed_precision="no")
    rank = accelerator.process_index
    assert accelerator.num_processes == 2

    class Dataset(list):
        task_weights = {"OCR": 1.0}
        collate_fn = staticmethod(default_collate)

        def __init__(self, size):
            super().__init__([{"input_ids": torch.tensor([float(i + 1)]),
                               "labels": torch.tensor([1]), "task_type": "OCR"}
                              for i in range(size)])
            self.task_indices = {"OCR": list(range(size))}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))
            self.seen = []
            self.evaluated = []

        def forward(self, input_ids, labels):
            if self.training:
                self.seen.extend(input_ids.flatten().tolist())
            else:
                self.evaluated.extend(input_ids.flatten().tolist())
            return {"loss": (self.weight * input_ids - labels).square().mean()}

        def save_pretrained(self, path):
            assert rank == 0, "Only the main DDP process writes the shared final model"
            torch.save(self.state_dict(), Path(path) / "weights.pt")

    cfg = TrainingConfig(device="cpu", num_epochs=1, gradient_accumulation_steps=2,
                         output_dir=str(directory), async_checkpoint=True, mixed_precision="no")
    cfg.data_settings.batch_size = 1
    cfg.data_settings.num_workers = 0
    cfg.use_lora = False
    cfg.use_callbacks = False
    cfg.use_bf16 = False
    model = Model()
    trainer = MultiTaskTrainer(model, Dataset(10), Dataset(3), cfg, accelerator=accelerator)
    result = trainer.train()
    assert result["global_steps"] == 3
    assert trainer.lr_scheduler.last_epoch == 3
    assert len(model.seen) == 5
    streams = [None, None]
    torch.distributed.all_gather_object(streams, model.seen)
    assert sorted(streams[0] + streams[1]) == list(range(1, 11))
    torch.distributed.all_gather_object(streams, model.evaluated)
    assert sorted(streams[0] + streams[1]) == [1, 2, 3]
    accelerator.wait_for_everyone()
    checkpoint = torch.load(directory / "checkpoint-epoch-0" / "checkpoint.pt", weights_only=True)
    metrics = checkpoint["metrics"]
    assert metrics["train_samples_OCR"] == metrics["train_samples"] == 10
    assert metrics["train_world_size"] == 2 and metrics["train_seconds"] > 0
    assert metrics["train_samples_per_second"] == pytest.approx(10 / metrics["train_seconds"])
    assert checkpoint["metrics"]["val_samples"] == 3
    torch.testing.assert_close(model.weight, torch.load(directory / "final_model" / "weights.pt",
                                                        weights_only=True)["weight"])
    # A one-row validation set leaves one rank empty but both see the global result.
    trainer.val_dataset = Dataset(1)
    tiny_val = trainer._validation_loader(sampler=range(rank, 1, 2))
    assert trainer.training_loop.validate_epoch(tiny_val, epoch=1)["val_samples"] == 1
    # A single bad rank must not leave its peer blocked in backward.
    signal = {"input_ids": torch.ones(1, 1), "labels": torch.tensor([[-100 if rank else 1]])}
    with pytest.raises(ValueError, match="no supervised labels"):
        trainer.training_loop.train_epoch([signal], trainer.optimizer, trainer.lr_scheduler, epoch=1)
    # A resumed run with an exhausted update budget preserves logs and weights.
    cfg.num_epochs = 2
    cfg.max_steps = 3
    resumed = MultiTaskTrainer(Model(), Dataset(10), Dataset(3), cfg, accelerator=accelerator)
    resumed.load_checkpoint(directory / "checkpoint-epoch-0")
    summary = resumed.train()
    assert summary["total_epochs"] == 1 and summary["global_steps"] == 3
    assert not (directory / "checkpoint-epoch-1").exists()
    accelerator.end_training()


@pytest.mark.integration
def test_two_process_cpu_training(tmp_path):
    pytest.importorskip("accelerate")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch Gloo unavailable")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", ACCELERATE_USE_CPU="true")
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         str(Path(__file__).resolve()), str(tmp_path)],
        env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
    )
    assert proc.returncode == 0, proc.stdout
    with (tmp_path / "logs/training_metrics.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 1


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
