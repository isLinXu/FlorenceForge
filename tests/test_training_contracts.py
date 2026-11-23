"""Regression tests for the public training, evaluation and serving contracts."""

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from florence_forge.cli.commands_train import _apply_config_overrides, _prepare_datasets
from florence_forge.core.config import DataConfig, ModelConfig, TrainingConfig
from florence_forge.data.dataset_encoding import encode_training_sample
from florence_forge.data.dataset_types import TaskSample
from florence_forge.training.training_loop import TrainingLoop


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 1

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[ord(c) for c in text]], dtype=torch.long)}


class FlorenceProcessor:
    tokenizer = Tokenizer()

    def __call__(self, images, text, return_tensors):
        ids = self.tokenizer(text[0])["input_ids"]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                "pixel_values": torch.zeros(1, 3, 8, 8)}


def test_florence_source_and_target_are_independent():
    processor = FlorenceProcessor()
    backend = SimpleNamespace(ARCHITECTURE_TYPE="encoder_decoder",
                              get_task_prompt=lambda name: f"<{name}>")

    def encode(region, answer, backend):
        sample = TaskSample(task_type="REGION_TO_DESCRIPTION", image_path="image.png",
                            prefix="<REGION_TO_DESCRIPTION>" + region, suffix=answer)
        return encode_training_sample(sample=sample, image=Image.new("RGB", (8, 8)),
                                      processor=processor, backend=backend)

    for source in (backend, None):
        a = encode("<loc_3>", "bird", source)
        b = encode("<loc_3>", "car", source)
        c = encode("<loc_8>", "bird", source)
        assert torch.equal(a["input_ids"], b["input_ids"])
        assert not torch.equal(a["input_ids"], c["input_ids"])
        assert torch.equal(a["input_ids"], a["prompt_input_ids"])
        assert a["labels"].tolist() == [98, 105, 114, 100, 2]
        assert torch.equal(a["labels"], a["reference_ids"])
        assert encode("<loc_3>", "", source)["labels"].tolist() == [-100]


def test_cli_mixed_data_and_optimizer_share_effective_config(tmp_path):
    from florence_forge.training.trainer import MultiTaskTrainer

    records = [{"image": "a.png", "prefix": "<CAPTION>", "suffix": "bird"},
               {"image": "b.png", "prefix": "<OD>", "suffix": "car"}]
    directory = tmp_path / "images"
    directory.mkdir()
    for name in ("a.png", "b.png", "c.png", "d.png"):
        Image.new("RGB", (8, 8)).save(directory / name)
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    train_path.write_text("\n".join(map(json.dumps, records)))
    val_path.write_text("\n".join(json.dumps(dict(r, image=n))
                                  for r, n in zip(records, ("c.png", "d.png"))))
    cfg = TrainingConfig(output_dir=str(tmp_path / "out"), train_data_path=str(train_path), val_data_path=str(val_path),
                         tasks=["CAPTION", "OD"], task_weights={"CAPTION": 9, "OD": 1},
                         data_settings=DataConfig(batch_size=8, num_workers=0, use_cache=False),
                         model_settings=ModelConfig(use_lora=False))
    train, val = _prepare_datasets(cfg, model=SimpleNamespace(processor=FlorenceProcessor()))
    assert [(s.task_type, s.prefix) for s in train.samples] == [("CAPTION", "<CAPTION>"), ("OD", "<OD>")]
    assert [s.weight for s in train.samples] == [9, 1]
    _apply_config_overrides(cfg, {"lr": 0.0003})
    trainer = MultiTaskTrainer(torch.nn.Linear(2, 2), train_dataset=train,
                               val_dataset=val, config=cfg, accelerator=SimpleNamespace())
    trainer._setup_dataloaders()
    trainer._setup_optimizer()
    assert trainer.train_dataloader.sampler.task_weights == {"CAPTION": 9, "OD": 1}
    assert [batch["task_types"] for batch in trainer.val_dataloader] == [["CAPTION", "OD"]]
    assert all(g["lr"] == 0.0003 for g in trainer.optimizer.param_groups)
    assert TrainingConfig.from_dict(cfg.to_dict()).learning_rate == 0.0003
    assert TrainingConfig(learning_rate=0.0004).optimization_settings.learning_rate == 0.0004
    trainer.checkpoint_manager.cleanup()


def test_empty_validation_cannot_select_a_checkpoint():
    loop = TrainingLoop(model=torch.nn.Linear(2, 2), config=TrainingConfig())
    with pytest.raises(ValueError, match="no supervised samples"):
        loop.validate_epoch([], epoch=0)


def test_grounding_uses_geometry_and_reports_only_applicable_samples():
    from florence_forge.evaluation.task_metrics.registry import get_metric_calculator
    from florence_forge.evaluation.evaluator_reporting import compute_overall_metrics

    metric = get_metric_calculator("CAPTION_TO_PHRASE_GROUNDING")
    metric.add_batch(["bird<loc_10><loc_10><loc_30><loc_30>"],
                     ["bird<loc_60><loc_60><loc_80><loc_80>"])
    assert metric.compute()["true_positives"] == 0
    result = compute_overall_metrics({
        "OD": {"metrics": {"mAP": 1.0}, "sample_count": 1},
        "OCR": {"metrics": {"word_accuracy": 1.0}, "sample_count": 9},
    })
    assert result["avg_mAP"] == result["avg_word_accuracy"] == 1


def test_tvp_split_and_checkpoint_contract(tmp_path):
    from florence_forge.training.tvp_pipeline import TVPPipeline, PipelineStageConfig
    from florence_forge.training.tvp_training import (
        build_tvp_data_configs, build_training_config_from_tvp, prepare_grpo_prompt_batch,
    )

    cfg = {"enable_visual_primitives": True, "datasets": [{"path": "train.jsonl"}]}
    assert build_tvp_data_configs(cfg, split="val") == []
    assert build_training_config_from_tvp(cfg).model_settings.enable_visual_primitives
    cfg["datasets"][0]["val_path"] = "heldout.jsonl"
    assert build_tvp_data_configs(cfg, split="val")[0]["data_path"] == "heldout.jsonl"
    output = tmp_path / "final_model"
    output.mkdir()
    (output / "config.json").write_text("{}")
    stage = PipelineStageConfig(name="sft", checkpoint_dir=str(tmp_path))
    assert not TVPPipeline._stage_checkpoint_exists(stage)
    (output / "model.safetensors").write_bytes(b"weight fixture")
    assert TVPPipeline._stage_checkpoint_exists(stage)
    assert TVPPipeline._stage_checkpoint_path(stage) == output
    source = torch.tensor([[3, 4]])
    batch = prepare_grpo_prompt_batch({"input_ids": source, "prompt_input_ids": source,
                                      "prompt_attention_mask": torch.ones_like(source),
                                      "labels": torch.tensor([[9, 2]])})
    assert torch.equal(batch["input_ids"], source)
    assert "labels" not in batch


def test_benchmark_requires_versioned_inputs(tmp_path):
    from florence_forge.evaluation.benchmark_cache import BenchmarkCache

    config = {"model_revision": "one", "dataset_revisions": {"eval": "one"}}
    cache = BenchmarkCache(tmp_path, config=config)
    old = cache.evaluation_key("eval", "model")
    cache.save_results(old, {"score": 1})
    assert cache.load_results(old) == {"score": 1}
    config["model_revision"] = "two"
    assert cache.load_results(cache.evaluation_key("eval", "model")) is None
    config["model_revision"] = "one"
    config["dataset_revisions"]["eval"] = "two"
    assert cache.load_results(cache.evaluation_key("eval", "model")) is None
    assert cache.evaluation_key("unknown", "model") is None


def test_mixed_manifest_train_and_prompt_only_generation(tmp_path):
    from transformers import BartConfig, BartForConditionalGeneration
    from florence_forge.cli.commands_eval import _build_eval_dataset_from_jsonl
    from florence_forge.evaluation.evaluator import MultiTaskEvaluator

    class TinyModel(torch.nn.Module):
        processor = FlorenceProcessor()

        def __init__(self):
            super().__init__()
            self.bart = BartForConditionalGeneration(BartConfig(
                vocab_size=128, d_model=16, encoder_layers=1, decoder_layers=1,
                encoder_attention_heads=2, decoder_attention_heads=2,
                encoder_ffn_dim=32, decoder_ffn_dim=32,
            ))
            self.generated_sources = []

        def forward(self, input_ids, attention_mask, pixel_values, labels):
            return self.bart(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        def generate(self, input_ids, attention_mask, pixel_values, **kwargs):
            self.generated_sources.extend(self.decode(input_ids))
            return self.bart.generate(input_ids=input_ids, attention_mask=attention_mask,
                                      max_new_tokens=3)

        def decode(self, ids, **kwargs):
            return ["".join(chr(i) for i in row.tolist() if i > 2) for row in ids]

    images = tmp_path / "images"
    images.mkdir()
    for split in ("train", "val"):
        records = []
        for task, answer in (("OCR", "hello"), ("CAPTION", "bird")):
            filename = f"{split}_{task}.png"
            Image.new("RGB", (8, 8)).save(images / filename)
            records.append({"image": filename, "prefix": f"<{task}>", "suffix": answer})
        (tmp_path / f"{split}.jsonl").write_text("\n".join(map(json.dumps, records)))

    config = TrainingConfig(train_data_path=str(tmp_path / "train.jsonl"),
                            val_data_path=str(tmp_path / "val.jsonl"), tasks=["OCR", "CAPTION"],
                            gradient_accumulation_steps=3)
    model = TinyModel()
    train, val = _prepare_datasets(config, model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loop = TrainingLoop(model=model, config=config)
    train_loader = torch.utils.data.DataLoader(train, collate_fn=train.collate_fn)
    val_loader = torch.utils.data.DataLoader(val, batch_size=8, collate_fn=val.collate_fn)
    before = model.bart.model.shared.weight.detach().clone()
    loop.train_epoch(train_loader, optimizer=optimizer, lr_scheduler=None, epoch=0)
    assert loop.global_step == 1
    assert not torch.equal(before, model.bart.model.shared.weight)
    metrics = loop.validate_epoch(val_loader, epoch=0)
    assert metrics["val_samples"] == 2
    assert metrics["val_samples_OCR"] == metrics["val_samples_CAPTION"] == 1
    assert metrics["val_loss"] > 0
    heldout = _build_eval_dataset_from_jsonl(config.val_data_path, model)
    report = MultiTaskEvaluator(model, device="cpu").evaluate_dataset(heldout, num_workers=0)
    assert model.generated_sources == ["<OCR>", "<CAPTION>"]
    assert {task: result["sample_count"] for task, result in report["task_metrics"].items()} == {
        "OCR": 1, "CAPTION": 1,
    }


def test_cli_template_outside_checkout(tmp_path, monkeypatch):
    from florence_forge.cli._helpers import TASK_CONFIG_MAPPING, resolve_task_config
    monkeypatch.chdir(tmp_path)
    assert all(resolve_task_config(path).is_file() for path in TASK_CONFIG_MAPPING.values())


def test_florence_native_template_keeps_extra_condition():
    from florence_forge.core.backends.seq2seq import encode_sources

    proc = FlorenceProcessor()
    proc.task_prompts_without_inputs = {"<REGION_PROPOSAL>": "Find regions."}
    encoded = encode_sources(proc, [Image.new("RGB", (8, 8))], "<REGION_PROPOSAL>find exit")
    assert encoded["input_ids"].tolist()[0] == list(map(ord, "Find regions. find exit"))


def test_sft_checkpoint_opens_at_opd_handoff(tmp_path, monkeypatch):
    from transformers import BartConfig, BartForConditionalGeneration
    from florence_forge.training.checkpoint_manager import CheckpointManager
    from florence_forge.training.tvp_pipeline import TVPPipeline, TVPPipelineConfig, PipelineStageConfig

    model = BartForConditionalGeneration(BartConfig(
        vocab_size=16, d_model=8, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=1, decoder_attention_heads=1,
        encoder_ffn_dim=16, decoder_ffn_dim=16,
    ))
    sft = PipelineStageConfig(name="sft", checkpoint_dir=str(tmp_path / "sft"))
    opd = PipelineStageConfig(name="opd", checkpoint_dir=str(tmp_path / "opd"))
    manager = CheckpointManager(model, TrainingConfig(output_dir=sft.checkpoint_dir))
    try:
        manager.save_final_model()
    finally:
        manager.cleanup()

    def open_student(config_path, checkpoint_dir, student_checkpoint):
        loaded = BartForConditionalGeneration.from_pretrained(student_checkpoint, local_files_only=True)
        assert torch.equal(loaded.model.shared.weight, model.model.shared.weight)
        return {"status": "loaded"}

    monkeypatch.setattr("florence_forge.training.tvp_training.run_tvp_opd", open_student)
    pipeline = TVPPipeline(TVPPipelineConfig(stages=[sft, opd]))
    assert pipeline._run_opd(opd) == {"status": "loaded"}


def test_tvp_validation_rejects_shared_images(tmp_path):
    from florence_forge.training.tvp_training import build_training_config_from_tvp, build_tvp_datasets

    image = tmp_path / "same.png"
    Image.new("RGB", (8, 8)).save(image)
    record = json.dumps({"image": image.name, "prefix": "<OD>", "suffix": "bird"})
    paths = [tmp_path / name for name in ("train.jsonl", "val.jsonl")]
    for path in paths:
        path.write_text(record)
    cfg = build_training_config_from_tvp({"datasets": [{
        "path": str(paths[0]), "val_path": str(paths[1]), "image_root": str(tmp_path),
    }]})
    with pytest.raises(ValueError, match="also appears in training"):
        build_tvp_datasets(cfg, model=SimpleNamespace(processor=FlorenceProcessor()))


def test_opd_seq2seq_distillation_aligns_first_target_and_ignores_padding():
    from florence_forge.training.opd_trainer import compute_distill_loss

    student = torch.zeros(1, 2, 2)
    teacher = torch.tensor([[[5.0, 0.0], [0.0, 5.0]]])
    labels = torch.tensor([[0, -100]])
    loss = compute_distill_loss(student, teacher, labels, encoder_decoder=True)
    assert loss > 0
    teacher[:, 1] = 0
    torch.testing.assert_close(loss, compute_distill_loss(student, teacher, labels, encoder_decoder=True))
    torch.testing.assert_close(compute_distill_loss(teacher, teacher, labels, encoder_decoder=True),
                               torch.tensor(0.0), atol=1e-6, rtol=0.0)


def test_legacy_microbatch_counter_restores_optimizer_updates(tmp_path):
    from florence_forge.training.checkpoint_manager import CheckpointManager

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "config": {"gradient_accumulation_steps": 3}, "global_step": 3}, checkpoint)
    manager = CheckpointManager(model, TrainingConfig(output_dir=str(tmp_path)))
    try:
        assert manager.load_checkpoint(checkpoint)["global_step"] == 1
    finally:
        manager.cleanup()


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_selection_from_nonbest_epoch(tmp_path, legacy):
    from florence_forge.training.checkpoint_manager import CheckpointManager

    model = torch.nn.Linear(1, 1)
    cfg = TrainingConfig(output_dir=str(tmp_path))
    manager = CheckpointManager(model, cfg)
    optimizer = torch.optim.AdamW(model.parameters())
    try:
        for epoch, score in enumerate([0.2, 0.7]):
            manager.save_checkpoint(epoch, optimizer, None, {"val_loss": score},
                                    is_best=epoch == 0, patience_counter=epoch)
        manager._wait_for_pending_save()
    finally:
        manager.cleanup()
    latest = tmp_path / "checkpoint-epoch-1"
    if legacy:
        path = latest / "checkpoint.pt"
        payload = torch.load(path, weights_only=True)
        del payload["selection_state"]
        torch.save(payload, path)
    manager = CheckpointManager(model, cfg)
    try:
        loop = TrainingLoop(model, cfg)
        manager.resume_training_state(latest, optimizer, None, training_loop=loop)
        assert manager.best_checkpoint_path == tmp_path / "checkpoint-epoch-0"
        assert loop.best_metric == 0.2
        assert loop.patience_counter == (0 if legacy else 1)
    finally:
        manager.cleanup()
