"""Rex-Omni's Qwen2.5-VL backend."""

from .base_vlm import VLMBackendRegistry
from .groundingpi_backend import GroundingPIBackend


class RexOmniBackend(GroundingPIBackend):
    BACKEND_NAME = "rex-omni"
    resize_checkpoint_embeddings = False

    def load_model(self):
        from transformers import Qwen2_5_VLForConditionalGeneration

        device = self._get_optimal_device()
        self._load_with_cpu_fallback(
            Qwen2_5_VLForConditionalGeneration.from_pretrained,
            self.config.model_name,
            self._build_model_kwargs(device, self._get_optimal_dtype(device)),
        )

    def load_processor(self):
        from transformers import AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            trust_remote_code=self.config.trust_remote_code,
            use_fast=False,
        )

    def get_task_prompt(self, task_name):
        return {"OD": "Detect "}.get(task_name, task_name)


VLMBackendRegistry.register("rex-omni", RexOmniBackend)
