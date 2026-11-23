"""推理引擎安全加载测试。"""

import pytest
import torch

from florence_forge.deployment.inference import InferenceEngine


def test_local_state_dict_is_rejected_with_clear_error(tmp_path):
    model_path = tmp_path / "state_dict.pt"
    torch.save({"weight": torch.ones(1)}, model_path)

    with pytest.raises(TypeError, match="不是 nn.Module"):
        InferenceEngine(model_path, device="cpu")


def test_auto_device_handles_missing_mps_backend(monkeypatch):
    engine = InferenceEngine.__new__(InferenceEngine)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delattr(torch.backends, "mps", raising=False)

    assert engine._setup_device("auto").type == "cpu"


def test_hf_directory_inference_load_disables_lora(monkeypatch, tmp_path):
    model_dir = tmp_path / "hf_model"
    model_dir.mkdir()
    created_configs = []

    class DummyModelConfig:
        def __init__(self, **kwargs):
            created_configs.append(kwargs)

    class DummyFlorence2MultiTaskModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.loaded = False

        def load(self):
            self.loaded = True
            return self

    monkeypatch.setattr("florence_forge.core.model.ModelConfig", DummyModelConfig)
    monkeypatch.setattr(
        "florence_forge.core.model.Florence2MultiTaskModel",
        DummyFlorence2MultiTaskModel,
    )

    engine = InferenceEngine.__new__(InferenceEngine)
    engine.device = torch.device("cpu")
    engine.compile_model = False
    engine.model_revision = None

    model = engine._load_model(str(model_dir))

    assert isinstance(model, DummyFlorence2MultiTaskModel)
    assert model.loaded is True
    assert created_configs == [
        {
            "model_name": str(model_dir),
            "device": "cpu",
            "use_lora": False,
        }
    ]


def test_hf_directory_inference_load_pins_model_revision(monkeypatch, tmp_path):
    model_dir = tmp_path / "hf_model"
    model_dir.mkdir()
    created_configs = []

    class DummyModelConfig:
        def __init__(self, **kwargs):
            created_configs.append(kwargs)

    class DummyFlorence2MultiTaskModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.loaded = False

        def load(self):
            self.loaded = True
            return self

    monkeypatch.setattr("florence_forge.core.model.ModelConfig", DummyModelConfig)
    monkeypatch.setattr(
        "florence_forge.core.model.Florence2MultiTaskModel",
        DummyFlorence2MultiTaskModel,
    )

    engine = InferenceEngine.__new__(InferenceEngine)
    engine.device = torch.device("cpu")
    engine.compile_model = False
    engine.model_revision = "abc123"

    model = engine._load_model(str(model_dir))

    assert isinstance(model, DummyFlorence2MultiTaskModel)
    assert model.loaded is True
    assert created_configs == [
        {
            "model_name": str(model_dir),
            "device": "cpu",
            "use_lora": False,
            "revision": "abc123",
        }
    ]


def test_inference_loader_respects_dispatch_hooks():
    from florence_forge.deployment.inference_loading import InferenceModelLoader

    class Dispatched(torch.nn.Linear):
        hf_device_map = {"": "cpu"}

        def to(self, *args, **kwargs):
            raise AssertionError("A dispatched model must stay on its assigned devices")

    model = Dispatched(2, 2)
    assert InferenceModelLoader(device=torch.device("cpu")).load(model) is model
