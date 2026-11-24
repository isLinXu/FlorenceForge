"""测试 Florence2MultiTaskModel 的 VLM 后端集成

验证 model.py 在后端可用和不可用两种路径下的行为一致性。
"""

import pytest
import torch
from unittest.mock import MagicMock, patch

from florence_forge.core.config import ModelConfig


class TestModelBackendIntegration:
    def test_model_uses_backend_when_available(self):
        """当后端系统可用时，model 应委托给后端"""
        config = ModelConfig(model_name="dummy", backend_name="florence-2")

        mock_backend = MagicMock(spec=["model", "processor", "forward", "load", "get_model_info"])
        mock_backend.model = MagicMock()
        mock_backend.processor = MagicMock()
        mock_backend.forward.return_value = MagicMock(loss=torch.tensor(1.0))
        mock_backend.get_model_info.return_value = {
            "total_parameters": 1000,
            "trainable_parameters": 100,
            "trainable_ratio": 0.1,
        }

        with patch("florence_forge.core.model.VLMBackendRegistry") as MockRegistry:
            MockRegistry.is_registered.return_value = True
            MockRegistry.create.return_value = mock_backend

            from florence_forge.core.model import Florence2MultiTaskModel

            model = Florence2MultiTaskModel(config)
            assert model._backend is mock_backend
            model.forward(
                input_ids=torch.tensor([[1, 2]]),
                pixel_values=torch.randn(1, 3, 224, 224),
            )
            mock_backend.forward.assert_called_once()

    def test_model_fallback_when_backend_unavailable(self):
        """当后端系统不可用时，model 初始化应抛出 ValueError"""
        config = ModelConfig(model_name="dummy", backend_name="unknown")
        with patch("florence_forge.core.model.VLMBackendRegistry") as MockRegistry:
            MockRegistry.is_registered.return_value = False
            MockRegistry.list_backends.return_value = ["florence-2"]

            from florence_forge.core.model import Florence2MultiTaskModel

            with pytest.raises(ValueError, match="未注册"):
                Florence2MultiTaskModel(config)

    def test_to_method(self):
        config = ModelConfig()
        from florence_forge.core.model import Florence2MultiTaskModel

        model = Florence2MultiTaskModel.__new__(Florence2MultiTaskModel)
        model.config = config
        model._backend = MagicMock()
        model._backend._model = MagicMock()
        model._backend._device = "cpu"
        result = model.to("cpu")
        assert result is model

    def test_train_eval_modes(self):
        config = ModelConfig()
        from florence_forge.core.model import Florence2MultiTaskModel

        model = Florence2MultiTaskModel(config)
        model._backend._model = torch.nn.Dropout()
        model.eval()
        assert not any(module.training for module in model.modules())
        model.train()
        assert all(module.training for module in model.modules())

    def test_get_model_info_delegation(self):
        config = ModelConfig()
        from florence_forge.core.model import Florence2MultiTaskModel

        model = Florence2MultiTaskModel.__new__(Florence2MultiTaskModel)
        model.config = config
        model.is_peft_model = False
        model._backend = MagicMock()
        model._backend.get_model_info.return_value = {
            "backend": "test",
            "is_peft_model": False,
            "total_parameters": 1000,
            "trainable_parameters": 100,
            "trainable_ratio": 0.1,
        }
        info = model.get_model_info()
        assert info["backend"] == "test"

    def test_decoder_only_image_generation_returns_only_clean_continuation(self):
        from PIL import Image

        from florence_forge.core.model import Florence2MultiTaskModel

        model = Florence2MultiTaskModel.__new__(Florence2MultiTaskModel)
        model._backend = MagicMock()
        model._backend._architecture_type = "causal_lm"
        model._backend.encode.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "pixel_values": torch.randn(1, 3, 224, 224),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
        }
        model._backend.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])
        model._backend.decode.return_value = ["train tracks<eos>"]

        output = model.generate(
            images=Image.new("RGB", (4, 4)),
            task_prompt="answer",
            text_input="What is there?",
        )

        assert output == "train tracks"
        decoded_ids = model._backend.decode.call_args.args[0]
        assert decoded_ids.tolist() == [[4, 5]]

    def test_paligemma_natural_language_prompt_has_query_separator(self):
        from PIL import Image

        from florence_forge.core.model import Florence2MultiTaskModel

        model = Florence2MultiTaskModel.__new__(Florence2MultiTaskModel)
        model._backend = MagicMock()
        model._backend.BACKEND_NAME = "paligemma"
        model._backend.encode.return_value = {
            "input_ids": torch.tensor([[1, 2]]),
            "pixel_values": torch.randn(1, 3, 224, 224),
        }
        model._backend.generate.return_value = torch.tensor([[1, 2, 3]])
        model._backend.decode.return_value = ["train"]

        model.generate(
            images=Image.new("RGB", (4, 4)),
            task_prompt="detect",
            text_input="train",
        )

        assert model._backend.encode.call_args.kwargs["text"] == ["detect train"]
