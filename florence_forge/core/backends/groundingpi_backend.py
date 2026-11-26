"""Native Transformers backend for GroundingPI-compatible autoregressive models."""

from pathlib import Path
import shutil

from .base_vlm import BackendCapabilities, BaseVLMBackend, VLMBackendRegistry


class GroundingPIBackend(BaseVLMBackend):
    BACKEND_NAME = "groundingpi"
    ARCHITECTURE_TYPE = "decoder_only"
    CAPABILITIES = BackendCapabilities(
        architecture_type="decoder_only",
        supports_lora=True,
        supports_batch_generation=True,
        supports_grounding=True,
        supports_segmentation=False,
        supports_ocr=False,
        coordinate_format="normalized_1000",
    )

    def load_model(self):
        from transformers import AutoModelForImageTextToText

        device = self._get_optimal_device()
        dtype = self._get_optimal_dtype(device)
        self._load_with_cpu_fallback(
            AutoModelForImageTextToText.from_pretrained,
            self.config.model_name,
            self._build_model_kwargs(device, dtype),
        )

    def load_processor(self):
        from transformers import AutoProcessor

        self._load_processor_base(AutoProcessor, self.config.model_name)

    def save_pretrained(self, save_directory):
        super().save_pretrained(save_directory)
        destination = Path(save_directory) / "preprocessor_config.json"
        source = Path(self.config.model_name) / "preprocessor_config.json"
        if not destination.exists() and source.is_file():
            shutil.copy2(source, destination)

    def encode(self, images, text, return_tensors="pt", **kwargs):
        self.load()
        prompts = [text] if isinstance(text, str) else list(text)
        formatted = []
        for prompt in prompts:
            if self.processor.image_token in prompt:
                formatted.append(prompt)
            else:
                message = {"role": "user", "content": [
                    {"type": "image"}, {"type": "text", "text": prompt},
                ]}
                formatted.append(self.processor.apply_chat_template(
                    [message], tokenize=False, add_generation_prompt=True
                ))
        return super().encode(images, formatted, return_tensors, **kwargs)

    def get_task_prompt(self, task_name):
        return {"OD": "Locate all the instances that match the following categories: "}.get(task_name, task_name)

    def supports_task(self, task_name):
        return task_name == "OD"


VLMBackendRegistry.register("groundingpi", GroundingPIBackend)
