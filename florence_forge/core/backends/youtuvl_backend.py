"""腾讯优图 YouTu-VL VLM 后端实现

支持腾讯优图实验室开源的 Youtu-VL / Youtu-VL-4B-Instruct 系列模型。

公共逻辑（encode, generate, decode, forward, save, load, get_model_info,
_compile_model）已在 BaseVLMBackend 中实现，此文件仅保留 YouTu-VL 特有的
模型加载、任务映射和输出解析逻辑。
"""

import re
import logging
import torch.nn.functional as F
from typing import Optional, Dict, Any, List
from pathlib import Path

try:
    from transformers import AutoModelForCausalLM, AutoProcessor
except ImportError:
    AutoModelForCausalLM = None
    AutoProcessor = None

from .base_vlm import BackendCapabilities, BaseVLMBackend, VLMBackendRegistry

logger = logging.getLogger(__name__)


# YouTu-VL 任务 prompt 映射
YOUTUVL_TASK_PROMPTS = {
    "CAPTION": "Describe the image in detail.",
    "DETAILED_CAPTION": "Provide a comprehensive description of the image.",
    "OD": "Detect all objects in the image and provide their locations.",
    "DENSE_REGION_CAPTION": "Detect all objects and describe each region in detail.",
    "REGION_PROPOSAL": "Propose all interesting regions in the image.",
    "VISUAL_GROUNDING": "Locate the object described by the text in the image.",
    "VQA": "Answer the question based on the image.",
    "OCR": "Read all text present in the image.",
    "OCR_WITH_REGION": "Read all text in the image and provide their locations.",
    "REGION_TO_SEGMENTATION": "Segment the specified region in the image.",
    "REFERRING_EXPRESSION_SEGMENTATION": "Segment the object referred to in the expression.",
    "SEGMENTATION": "Segment all objects in the image.",
    "POSE_ESTIMATION": "Estimate the pose of all persons in the image.",
    "GUI": "Understand the GUI interface and answer the question.",
    "DOCUMENT": "Extract information from the document image.",
}


class YouTuVLBackend(BaseVLMBackend):
    """腾讯优图 YouTu-VL 模型后端

    封装 YouTu-VL 的模型加载、processor 调用、生成与前向传播逻辑。
    公共接口继承自 BaseVLMBackend。
    """

    ARCHITECTURE_TYPE = "decoder_only"
    BACKEND_NAME = "youtuvl"
    CAPABILITIES = BackendCapabilities(
        architecture_type="decoder_only",
        supports_lora=True,
        supports_batch_generation=True,
        supports_grounding=True,
        supports_segmentation=False,
        supports_ocr=True,
        coordinate_format="normalized_1000",
    )

    def __init__(self, config: Any):
        """初始化"""
        super().__init__(config)

        # 加载自定义任务 prompt
        custom_prompts = getattr(config, "task_prompts", None)
        self._task_prompts = {**YOUTUVL_TASK_PROMPTS, **(custom_prompts or {})}
        custom_tasks = getattr(config, "supported_tasks", None)
        self._supports_tasks = list(custom_tasks or self._task_prompts.keys())

        logger.info("YouTuVLBackend 已初始化（模型未加载，请调用 backend.load()）")

    # ------------------------------------------------------------------
    # 1. 模型加载（YouTu-VL 特有逻辑）
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """加载 YouTu-VL 基础模型"""
        device = self._get_optimal_device()
        torch_dtype = self._get_optimal_dtype(device)
        model_kwargs = self._build_model_kwargs(device, torch_dtype)

        if AutoModelForCausalLM is None:
            raise RuntimeError("Youtu-VL requires Transformers with AutoModelForCausalLM")

        self._load_with_cpu_fallback(
            load_fn=AutoModelForCausalLM.from_pretrained,
            model_name=self.config.model_name,
            model_kwargs=model_kwargs
        )

    def load_processor(self) -> None:
        """加载 YouTu-VL Processor"""
        self._load_processor_base(AutoProcessor, self.config.model_name)

    def encode(self, images, text, return_tensors="pt", **kwargs):
        self.load()
        prompts = [text] if isinstance(text, str) else text
        processor = self.processor
        if getattr(processor, "chat_template", None):
            formatted = []
            for prompt in prompts:
                if processor.image_token in prompt:
                    formatted.append(prompt)
                    continue
                message = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
                formatted.append(processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True))
            prompts = formatted
        return super().encode(images, prompts, return_tensors, **kwargs)

    # ------------------------------------------------------------------
    # 2. 任务相关（YouTu-VL 特有映射）
    # ------------------------------------------------------------------

    def forward(self, input_ids, pixel_values, attention_mask=None, labels=None, **kwargs):
        output = super().forward(input_ids, pixel_values, attention_mask, labels, **kwargs)
        # The official 4B checkpoint returns logits with loss=None, including when labels are given.
        if labels is not None and output.loss is None:
            targets = labels[:, 1:].to(output.logits.device)
            supervised = targets != -100
            logits = output.logits[:, :-1][supervised]
            output["loss"] = F.cross_entropy(logits.float(), targets[supervised]) if logits.numel() else logits.sum()
        return output

    def get_task_prompt(self, task_name: str) -> str:
        """获取 YouTu-VL 任务 prompt"""
        return self._task_prompts.get(task_name, task_name)

    def supports_task(self, task_name: str) -> bool:
        """检查是否支持任务"""
        return task_name in self._supports_tasks

    def _get_extra_model_info(self) -> Dict[str, Any]:
        return {
            "architecture_type": self.ARCHITECTURE_TYPE,
            "is_peft_model": self.is_peft_model,
        }

    # ------------------------------------------------------------------
    # 3. YouTu-VL 特有功能
    # ------------------------------------------------------------------

    def generate_with_task(
        self,
        image: Any,
        task_name: str,
        text_input: Optional[str] = None,
        max_new_tokens: int = 1024,
        **kwargs
    ) -> str:
        """使用任务名称进行推理（便捷方法）"""
        from PIL import Image as PILImage

        if isinstance(image, (str, Path)):
            with PILImage.open(image) as img:
                image = img.convert("RGB")

        task_prompt = self.get_task_prompt(task_name)
        prompt = f"{task_prompt} {text_input}" if text_input else task_prompt

        inputs = self.encode(images=[image], text=[prompt])
        generated_ids = self.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            **kwargs
        )
        texts = self.decode(generated_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        return texts[0] if texts else ""

    @staticmethod
    def parse_detection_output(text: str) -> List[Dict[str, Any]]:
        """解析 YouTu-VL 的检测输出文本"""
        tokens = re.compile(r"<(?:ref|label)>(.*?)</(?:ref|label)>|<box>(.*?)</box>", re.DOTALL)
        native = r"\s*<x_(\d+)>\s*<y_(\d+)>\s*<x_(\d+)>\s*<y_(\d+)>\s*"
        legacy = r"\s*<x_min>(\d+)</x_min>\s*<y_min>(\d+)</y_min>\s*<x_max>(\d+)</x_max>\s*<y_max>(\d+)</y_max>\s*"
        results = []
        label = ""
        for token in tokens.finditer(text):
            if token.group(1) is not None:
                label = token.group(1).strip()
                continue
            box = token.group(2)
            coords = re.fullmatch(native, box) or re.fullmatch(legacy, box)
            if coords:
                results.append({"label": label, "bbox": [int(v) for v in coords.groups()]})
        return results


# 注册后端
try:
    VLMBackendRegistry.register("youtuvl", YouTuVLBackend)
    VLMBackendRegistry.register("youtu-vl", YouTuVLBackend)
    VLMBackendRegistry.register("tencent-youtuvl", YouTuVLBackend)
    logger.info("YouTuVLBackend 已注册到 VLMBackendRegistry")
except Exception as e:
    logger.warning(f"YouTuVLBackend 注册失败: {e}")
