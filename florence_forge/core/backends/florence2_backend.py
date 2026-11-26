"""Florence-2 VLM 后端实现

将原有的 Florence-2 模型加载、编码、生成逻辑封装为 BaseVLMBackend 的实现，
实现框架与 Florence-2 的解耦。

注意：公共逻辑（encode, generate, decode, forward, save_pretrained, load_pretrained,
get_model_info, _compile_model）已在 BaseVLMBackend 中实现，此文件仅保留
Florence-2 特有的模型加载和任务映射逻辑。
"""

import torch
import logging
from typing import Optional, Dict, Any, List

try:
    from transformers import AutoProcessor, AutoModelForCausalLM
except ImportError:
    AutoProcessor = None
    AutoModelForCausalLM = None

from .base_vlm import (
    BackendCapabilities,
    BaseVLMBackend,
    VLMBackendRegistry,
    _check_flash_attn_availability,
    _patch_transformers_config_defaults,
    _patch_transformers_import_check,
)

# 核心任务注册表为必需依赖；缺失则属于安装包损坏，直接抛错而非静默回退。
from .seq2seq import encode_sources, encode_target
from ..tasks import FLORENCE2_TASKS, get_task_config

logger = logging.getLogger(__name__)


def _ensure_language_model_generation_mixin(model: torch.nn.Module) -> bool:
    """Restore generation support for older Florence-2 remote code.

    Transformers 4.50+ removed GenerationMixin from PreTrainedModel. Some
    Florence-2 remote-code checkpoints still define generate() on the wrapper
    model but delegate to ``language_model.generate()``, while the nested
    language model only implements ``prepare_inputs_for_generation``. Patch the
    nested instance at runtime so local checkpoints remain usable.
    """
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return False

    if callable(getattr(language_model, "generate", None)):
        _ensure_generation_config(language_model)
        return False

    if not callable(getattr(language_model, "prepare_inputs_for_generation", None)):
        return False

    try:
        from transformers.generation import GenerationConfig, GenerationMixin
    except Exception as exc:
        logger.warning("无法导入 GenerationMixin，Florence-2 推理生成可能不可用: %s", exc)
        return False

    original_cls = language_model.__class__
    if not issubclass(original_cls, GenerationMixin):
        patched_cls = type(
            f"{original_cls.__name__}WithGenerationMixin",
            (original_cls, GenerationMixin),
            {
                "__module__": original_cls.__module__,
                "__doc__": original_cls.__doc__,
            },
        )
        language_model.__class__ = patched_cls

    if getattr(language_model, "generation_config", None) is None:
        language_model.generation_config = GenerationConfig.from_model_config(language_model.config)

    logger.info(
        "已为旧版 Florence-2 language_model 动态补齐 GenerationMixin，"
        "以兼容 transformers>=4.50 的 generate() 行为"
    )
    return True


def _ensure_generation_config(language_model: torch.nn.Module) -> None:
    if getattr(language_model, "generation_config", None) is not None:
        return
    config = getattr(language_model, "config", None)
    if config is None:
        return
    try:
        from transformers.generation import GenerationConfig
    except Exception:
        return
    language_model.generation_config = GenerationConfig.from_model_config(config)


class Florence2Backend(BaseVLMBackend):
    """Florence-2 模型后端

    封装 Florence-2 的模型加载、processor 调用、生成与前向传播逻辑。
    公共接口（encode, generate, decode, forward, save, load, get_model_info）
    继承自 BaseVLMBackend。
    """

    ARCHITECTURE_TYPE = "encoder_decoder"
    BACKEND_NAME = "florence-2"
    GENERATE_DEFAULTS: dict = {"use_cache": False}
    CAPABILITIES = BackendCapabilities(
        architecture_type="encoder_decoder",
        supports_lora=True,
        supports_batch_generation=True,
        supports_grounding=True,
        supports_segmentation=True,
        supports_ocr=True,
        coordinate_format="florence_loc_1000",
    )

    def generate(self, input_ids, pixel_values, attention_mask=None, **kwargs):
        """Match floating image tensors to Florence's model precision."""
        self.load()
        dtype = getattr(self.model, "dtype", None)
        if isinstance(dtype, torch.dtype) and dtype.is_floating_point and pixel_values.is_floating_point():
            pixel_values = pixel_values.to(dtype=dtype)
        return super().generate(input_ids, pixel_values, attention_mask=attention_mask, **kwargs)

    def __init__(self, config: Any):
        """初始化

        Args:
            config: ModelConfig 配置对象，需包含 model_name, trust_remote_code 等字段
        """
        super().__init__(config)

        # 如果配置中启用 LoRA，在 model.py 层处理，backend 保持透明
        if getattr(config, 'use_lora', False):
            logger.info("Florence2Backend 初始化完成，LoRA 将在上层注入")
        else:
            logger.info("Florence2Backend 已初始化（模型未加载，请调用 backend.load()）")

    # ------------------------------------------------------------------
    # 1. 模型加载（Florence-2 特有逻辑）
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """加载 Florence-2 基础模型"""
        if AutoModelForCausalLM is None:
            raise RuntimeError("transformers 库未安装，无法加载 Florence-2 模型")

        _patch_transformers_config_defaults()

        device = self._get_optimal_device()
        torch_dtype = self._get_optimal_dtype(device)

        # flash_attn 检测
        flash_attn_available = _check_flash_attn_availability()
        attn_impl = "flash_attention_2" if (flash_attn_available and device != "cpu") else "eager"
        if attn_impl == "eager" and device != "cpu":
            _patch_transformers_import_check()

        model_kwargs = self._build_model_kwargs(device, torch_dtype, {
            "attn_implementation": attn_impl,
        })

        self._load_with_cpu_fallback(
            load_fn=AutoModelForCausalLM.from_pretrained,
            model_name=self.config.model_name,
            model_kwargs=model_kwargs
        )
        if self._model is not None:
            _ensure_language_model_generation_mixin(self._model)

    def load_processor(self) -> None:
        """加载 Florence-2 Processor"""
        self._load_processor_base(AutoProcessor, self.config.model_name)

    def _post_load_setup(self) -> None:
        """Register special tokens after both model and processor are loaded."""
        self._maybe_add_visual_primitive_tokens()
        self._maybe_add_agentic_tokens()

    # ------------------------------------------------------------------
    # 2. 任务相关（Florence-2 特有映射）
    # ------------------------------------------------------------------

    def get_task_prompt(self, task_name: str) -> str:
        """获取任务 prompt"""
        try:
            config = get_task_config(task_name)
            return config.get("prompt", f"<{task_name}>")
        except KeyError:
            return f"<{task_name}>"

    def supports_task(self, task_name: str) -> bool:
        """检查是否支持任务"""
        return task_name in FLORENCE2_TASKS

    def _maybe_add_visual_primitive_tokens(self) -> None:
        """如果启用了视觉原语，将 VP 特殊 token 添加到 tokenizer 并调整模型嵌入。"""
        if not getattr(self.config, 'enable_visual_primitives', False):
            return
        if self._processor is None or self._model is None:
            return

        from ..visual_primitives import VISUAL_PRIMITIVE_SPECIAL_TOKENS

        tokenizer = getattr(self._processor, 'tokenizer', None)
        if tokenizer is None:
            return

        added = tokenizer.add_tokens(list(VISUAL_PRIMITIVE_SPECIAL_TOKENS), special_tokens=True)
        if added > 0:
            self._model.resize_token_embeddings(len(tokenizer))

    def _maybe_add_agentic_tokens(self) -> None:
        """Register meta-cognitive agentic tokens and resize embeddings."""
        if not getattr(self.config, 'enable_agentic_tokens', False):
            return
        if self._processor is None or self._model is None:
            return

        from ..agentic_tokens import register_agentic_tokens

        tokenizer = getattr(self._processor, 'tokenizer', None)
        if tokenizer is None:
            return

        added = register_agentic_tokens(tokenizer)
        if added > 0:
            self._model.resize_token_embeddings(len(tokenizer))
            logger.info("Resized embeddings for %d agentic tokens", added)

    def _get_extra_model_info(self) -> Dict[str, Any]:
        """添加 Florence-2 特有的模型信息"""
        return {"is_peft_model": self.is_peft_model}

    # ------------------------------------------------------------------
    # 3. Encoder-decoder training
    # ------------------------------------------------------------------

    def encode(self, images, text, return_tensors="pt", **kwargs):
        self.load()
        inputs = encode_sources(self.processor, images, text, return_tensors, **kwargs)
        return self._move_tensors_to_device(dict(inputs))

    def encode_with_task(
        self, images: List[Any], task_name: str, text_input: Optional[str] = None,
        return_tensors: str = "pt", *, prompt: Optional[str] = None, **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Encode the source once. The optional training answer is decoder-only."""
        images = images if isinstance(images, list) else [images]
        if not images:
            raise ValueError("At least one image is required")
        source = self.get_task_prompt(task_name) if prompt is None else prompt
        encoded = self.encode(images=images, text=[source] * len(images),
                              return_tensors=return_tensors, **kwargs)
        if text_input is not None:
            labels = encode_target(self.processor.tokenizer, text_input)
            encoded["labels"] = labels.to(encoded["input_ids"].device).expand(len(images), -1)
        return encoded

    def prepare_labels(self, encoded_prompt, encoded_full):
        """Targets must be supplied independently of the encoder tokens."""
        return encoded_full["labels"]


# 注册后端
VLMBackendRegistry.register("florence-2", Florence2Backend)
VLMBackendRegistry.register("florence2", Florence2Backend)
