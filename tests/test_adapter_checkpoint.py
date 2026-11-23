"""Offline round trips with actual Transformers vision-language weights and PEFT."""

import json

import pytest
import torch
from PIL import Image

from florence_forge.core.config import LoRAConfig, ModelConfig
from florence_forge.core.model import Florence2MultiTaskModel
from florence_forge.deployment.inference import InferenceEngine
from florence_forge.training.lora_manager import LoRAManager
from florence_forge.training.tvp_training import load_tvp_checkpoint


@pytest.fixture
def tiny_base(tmp_path):
    from transformers import BertTokenizerFast, CLIPImageProcessor, GitConfig, GitForCausalLM, GitProcessor

    base = tmp_path / "base"
    base.mkdir()
    (base / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ncat\ndog\nbird\n")
    tokenizer = BertTokenizerFast(vocab_file=str(base / "vocab.txt"))
    image_processor = CLIPImageProcessor(size={"shortest_edge": 8}, crop_size={"height": 8, "width": 8})
    GitProcessor(image_processor, tokenizer).save_pretrained(base)
    config = GitConfig(vocab_size=len(tokenizer), hidden_size=16, num_attention_heads=2,
                       num_hidden_layers=1, intermediate_size=24, max_position_embeddings=540,
                       bos_token_id=2, eos_token_id=3, pad_token_id=0,
                       vision_config=dict(image_size=8, patch_size=4, hidden_size=16,
                                          num_attention_heads=2, num_hidden_layers=1, intermediate_size=24))
    GitForCausalLM(config).save_pretrained(base)
    return base


@pytest.mark.parametrize(
    "named,device", [(False, "cpu"), (True, "cpu")] + ([(False, "cuda:0")] if torch.cuda.is_available() else [])
)
def test_adapter_round_trip(tiny_base, tmp_path, named, device, monkeypatch):
    from peft import PeftModel
    from florence_forge.cli.commands_eval import evaluate_jsonl_model

    lora = LoRAConfig(r=2, target_modules=["query", "value"], modules_to_save=[], lora_dropout=0.0)
    monkeypatch.chdir(tmp_path)
    config = ModelConfig(model_name=tiny_base.name, use_lora=not named, lora_config=lora,
                         device=device, device_map="none", revision="recorded-base-revision")
    source = Florence2MultiTaskModel(config).load()
    if named:
        LoRAManager(lora).apply_lora_to_model(source, "OCR")
    assert source.is_peft_model and source._backend.is_peft_model

    tokenizer = source.processor.tokenizer
    tokenizer.add_tokens(["<new_label>"])
    source.model.resize_token_embeddings(len(tokenizer))
    # Change the adapter with an optimizer update so a base-only reload cannot pass.
    ids = torch.tensor([[2, 5, tokenizer.convert_tokens_to_ids("<new_label>")]])
    pixels = torch.rand(1, 3, 8, 8)
    inputs = dict(input_ids=ids, pixel_values=pixels)
    optimizer = torch.optim.SGD([p for p in source.parameters() if p.requires_grad], lr=1.0)
    source.train()
    source(**inputs, labels=ids).loss.backward()
    optimizer.step()
    source.eval()
    with torch.no_grad(), source.model.disable_adapter():
        base_logits = source(**inputs).logits.clone()
    with torch.no_grad():
        expected = source(**inputs).logits
        tokens = source.generate(**inputs, max_new_tokens=2, num_beams=1)
    assert not torch.equal(base_logits, expected)
    export = tmp_path / "final_model"
    # Save a tokenizer change that has no representation in the base processor.
    source.processor.tokenizer.padding_side = "left"
    source.processor.tokenizer.init_kwargs["padding_side"] = "left"
    source.save_pretrained(str(export))
    adapter = export / "lora_OCR" if named else export
    metadata = json.loads((adapter / "adapter_config.json").read_text())
    assert metadata["revision"] == config.revision and metadata["base_model_name_or_path"] == str(tiny_base)
    monkeypatch.chdir(export)

    frozen = InferenceEngine(str(export), device=device).model
    assert isinstance(frozen.model, PeftModel) and not any(p.requires_grad for p in frozen.parameters())
    assert frozen._backend.config.revision == config.revision
    assert len(frozen.processor.tokenizer) == len(tokenizer)
    assert frozen.processor.tokenizer.padding_side == "left"
    assert frozen.model.active_adapter == ("lora_OCR" if named else "default")
    assert "model" not in frozen._modules  # device move must not register a second copy
    with torch.no_grad():
        torch.testing.assert_close(frozen(**inputs).logits, expected, rtol=0, atol=0)
        assert torch.equal(frozen.generate(**inputs, max_new_tokens=2, num_beams=1), tokens)

    resumed = load_tvp_checkpoint(adapter, {"device": device}, trainable=True)
    resumed(**inputs, labels=ids).loss.backward()
    assert any("lora_" in name and p.grad is not None for name, p in resumed.named_parameters())
    assert resumed.processor.tokenizer.padding_side == "left"
    assert resumed.model.active_adapter == frozen.model.active_adapter
    trained_adapter = resumed.model
    assert resumed.load().model is trained_adapter

    image = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), "red").save(image)
    manifest = tmp_path / "eval.jsonl"
    manifest.write_text(json.dumps({"image": image.name, "prefix": "<OCR>", "suffix": "cat"}))
    result = evaluate_jsonl_model(str(export), str(manifest), device, batch_size=1)
    assert result["evaluation_info"]["task_sample_counts"] == {"OCR": 1}


def test_tokenizer_only_export_and_ambiguous_adapter_selection(tiny_base, tmp_path):
    from shutil import copytree
    from florence_forge.core.adapter_checkpoint import local_adapter_dir

    config = ModelConfig(model_name=str(tiny_base), device="cpu",
                         lora_config=LoRAConfig(target_modules=["query"], modules_to_save=[]))
    source = Florence2MultiTaskModel(config).load()
    root = tmp_path / "adapters"
    source.model.save_pretrained(root / "first")
    source.processor.tokenizer.model_max_length = 17
    source.processor.tokenizer.save_pretrained(root)
    copytree(root / "first", root / "second")
    with pytest.raises(ValueError, match="first, second"):
        local_adapter_dir(root)
    loaded = Florence2MultiTaskModel.load_pretrained(
        str(root / "second"), config=config.model_copy(update={"revision": "explicit-revision"}))
    assert loaded._backend.config.revision == "explicit-revision"
    assert loaded.model.peft_config["second"].revision == "explicit-revision"
    assert loaded.model.active_adapter == "second"
    assert loaded.processor.image_processor.crop_size == {"height": 8, "width": 8}
    assert loaded.processor.tokenizer.model_max_length == 17


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_trainer_merged_export_can_reload_without_base(tiny_base, tmp_path, device, monkeypatch):
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState, GradientState, PartialState
    from florence_forge.core.config import TrainingConfig
    from florence_forge.training.trainer import MultiTaskTrainer

    cfg = ModelConfig(model_name=str(tiny_base), use_lora=True, device=device, device_map="none",
                      lora_config=LoRAConfig(r=2, target_modules=["query"], modules_to_save=[]))
    model = Florence2MultiTaskModel(cfg).load()
    model.processor.tokenizer.add_tokens(["<new_label>"])
    model.model.resize_token_embeddings(len(model.processor.tokenizer))
    inputs = dict(input_ids=torch.tensor([[2, 8, 6]]), pixel_values=torch.rand(1, 3, 8, 8))
    class Dataset(list):
        task_weights = {"OCR": 1.0}
        task_indices = {"OCR": [0]}
        collate_fn = staticmethod(torch.utils.data.default_collate)

    dataset = Dataset([{key: value[0] for key, value in inputs.items()}])
    dataset[0].update(labels=inputs["input_ids"][0], task_type="OCR")
    adapter_parameters = [p for p in model.parameters() if p.requires_grad]
    for state in (AcceleratorState, GradientState, PartialState):
        monkeypatch.setattr(state, "_shared_state", {})
    training = TrainingConfig(output_dir=str(tmp_path / "training"), num_epochs=1,
                              device=device, async_checkpoint=False, mixed_precision="no")
    training.data_settings.batch_size = 1
    training.data_settings.num_workers = 0
    training.use_callbacks = False
    accelerator = Accelerator(cpu=device == "cpu", mixed_precision="no")
    trainer = MultiTaskTrainer(model, dataset, config=training, accelerator=accelerator)
    assert trainer.train()["global_steps"] == 1
    model.eval()
    with torch.no_grad():
        expected = model(**inputs).logits
        tokens = model.generate(**inputs, max_new_tokens=2, num_beams=1)
    output = tmp_path / "merged"
    trainer.save_merged_model(output)
    tiny_base.rename(tmp_path / "unavailable-base")
    for path in (output, tmp_path / "training" / "final_model"):
        assert not (path / "adapter_config.json").exists()
        restored = InferenceEngine(str(path), device=device).model
        with torch.no_grad():
            torch.testing.assert_close(restored(**inputs).logits, expected)
            assert torch.equal(restored.generate(**inputs, max_new_tokens=2, num_beams=1), tokens)
        assert restored.processor.tokenizer.convert_tokens_to_ids("<new_label>") == 8
    assert [id(p) for p in model.parameters() if p.requires_grad] == [id(p) for p in adapter_parameters]


def test_weighted_merges_match_independent_deltas(tiny_base, tmp_path):
    from peft import LoraConfig as PeftLoraConfig
    from peft.tuners.lora import LoraLayer
    from peft.utils.other import ModulesToSaveWrapper
    from florence_forge.training.model_merger import ModelMerger

    cfg = ModelConfig(model_name=str(tiny_base), use_lora=True, device="cpu",
                      lora_config=LoRAConfig(r=1, lora_alpha=2, target_modules=["query"],
                                             modules_to_save=["git.visual_projection"]))
    source = Florence2MultiTaskModel(cfg).load()
    source.model.add_adapter("second", PeftLoraConfig(r=3, lora_alpha=9, target_modules=["query"],
                                                     modules_to_save=["git.visual_projection"]))
    source.model.set_adapter("second")
    base = Florence2MultiTaskModel(cfg.model_copy(update={"use_lora": False})).load()
    weights = {"default": 0.5, "second": -0.25}
    expected = {k: v.clone() for k, v in base.model.state_dict().items()}
    with torch.no_grad():
        for path, layer in source.model.get_base_model().named_modules():
            if isinstance(layer, LoraLayer):
                for idx, (name, weight) in enumerate(weights.items(), 1):
                    a, b = layer.lora_A[name].weight, layer.lora_B[name].weight
                    a.fill_(0.1 * idx)
                    b.fill_(0.2 / idx)
                    expected[path + ".weight"].add_(b @ a, alpha=weight * layer.scaling[name])
            if isinstance(layer, ModulesToSaveWrapper):
                for idx, (name, weight) in enumerate(weights.items(), 1):
                    for subkey, param in layer.modules_to_save[name].named_parameters():
                        param.add_(idx * 0.1)
                        expected[f"{path}.{subkey}"].add_(idx * 0.1 * weight)
    export = tmp_path / "adapters"
    source.save_pretrained(export)
    merger = ModelMerger()
    with pytest.raises(ValueError, match="adapter checkpoint"):
        merger.merge_and_unload(source, output_dir=export)
    memory_result = merger.merge_all_adapters(source, weights)
    disk_result = merger.merge_multiple_adapters(
        base, {"default": export, "second": export / "second"}, weights, tmp_path / "weighted")
    reloaded = InferenceEngine(tmp_path / "weighted", device="cpu").model
    for model in (memory_result, disk_result, reloaded):
        torch.testing.assert_close(model.model.state_dict(), expected)
    assert source.model.active_adapter == "second"
    zero = merger.merge_all_adapters(source, dict.fromkeys(weights, 0))
    torch.testing.assert_close(zero.model.state_dict(), base.model.state_dict())
    with pytest.raises(ValueError, match="Unknown adapter"):
        merger.merge_all_adapters(source, {"typo": 1})
    with pytest.raises(ValueError, match="finite"):
        merger.merge_all_adapters(source, {"second": float("nan")})
    source.processor.tokenizer.add_tokens(["<extra_label>"])
    source.processor.save_pretrained(export / "second")
    with pytest.raises(ValueError, match="different tokenizers"):
        merger.merge_multiple_adapters(base, {"default": export, "second": export / "second"},
                                      weights, tmp_path / "mismatched")
    assert not (tmp_path / "mismatched").exists()


def test_export_adapter_on_tied_embedding_keeps_head_independent(tiny_base, tmp_path):
    from transformers import GitForCausalLM
    from florence_forge.training.model_merger import ModelMerger

    base = GitForCausalLM.from_pretrained(tiny_base)
    base.config.tie_word_embeddings = True
    base.tie_weights()
    base.save_pretrained(tiny_base)
    cfg = ModelConfig(model_name=str(tiny_base), use_lora=True, device="cpu",
                      lora_config=LoRAConfig(r=2, target_modules=["word_embeddings"], modules_to_save=[]))
    source = Florence2MultiTaskModel(cfg).load().eval()
    embedding = source.model.get_input_embeddings()
    with torch.no_grad():
        embedding.lora_embedding_A["default"].normal_()
        embedding.lora_embedding_B["default"].normal_()
        inputs = dict(input_ids=torch.tensor([[2, 5, 6]]), pixel_values=torch.rand(1, 3, 8, 8))
        expected = source(**inputs).logits
    output = tmp_path / "standalone"
    ModelMerger().merge_and_unload(source, output_dir=output)
    loaded = InferenceEngine(output, device="cpu").model
    assert loaded.model.config.tie_word_embeddings is False
    with torch.no_grad():
        torch.testing.assert_close(loaded(**inputs).logits, expected)
