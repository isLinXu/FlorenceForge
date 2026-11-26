"""LocateAnything native PyTorch inference backend."""

from .base_vlm import BackendCapabilities, BaseVLMBackend, VLMBackendRegistry


class LocateAnythingBackend(BaseVLMBackend):
    BACKEND_NAME = "locateanything"
    ARCHITECTURE_TYPE = "decoder_only"
    CAPABILITIES = BackendCapabilities(
        architecture_type="decoder_only",
        supports_lora=True,
        supports_batch_generation=False,
        supports_grounding=True,
        supports_segmentation=False,
        supports_ocr=False,
        coordinate_format="normalized_1000",
    )

    def load_model(self):
        from transformers import AutoModel

        device = self._get_optimal_device()
        kwargs = self._build_model_kwargs(device, self._get_optimal_dtype(device))
        kwargs.setdefault("attn_implementation", "sdpa")
        self._load_with_cpu_fallback(AutoModel.from_pretrained, self.config.model_name, kwargs)

    def load_processor(self):
        from transformers import AutoProcessor, AutoTokenizer

        self._load_processor_base(AutoProcessor, self.config.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name, trust_remote_code=self.config.trust_remote_code
        )

    def encode(self, images, text, return_tensors="pt", **kwargs):
        self.load()
        prompts = [text] if isinstance(text, str) else list(text)
        if len(images) != 1:
            raise ValueError("LocateAnything native generation supports one image per call")
        if len(prompts) != len(images):
            raise ValueError("images and prompts must have equal length")
        messages = [[{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt},
        ]}] for image, prompt in zip(images, prompts)]
        texts = [self.processor.py_apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in messages]
        inputs = self.processor(text=texts, images=images, return_tensors=return_tensors, **kwargs)
        return self._move_tensors_to_device(dict(inputs))

    def generate(self, input_ids, pixel_values, attention_mask=None, **kwargs):
        kwargs.setdefault("generation_mode", "slow")
        kwargs.setdefault("tokenizer", self._tokenizer)
        kwargs.setdefault("verbose", False)
        kwargs.setdefault("use_cache", True)
        kwargs.pop("num_beams", None)
        return super().generate(input_ids, pixel_values.to(dtype=self.dtype), attention_mask, **kwargs)

    def get_task_prompt(self, task_name):
        return {"OD": "Locate all the instances that matches the following description: "}.get(task_name, task_name)

    def supports_task(self, task_name):
        return task_name == "OD"


VLMBackendRegistry.register("locateanything", LocateAnythingBackend)
