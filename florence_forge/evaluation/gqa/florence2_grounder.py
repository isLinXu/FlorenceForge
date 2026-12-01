"""Florence-2 (0.77B) open-vocabulary grounding frontend for cross-frontend evaluation.

Loads local ``microsoft/Florence-2-large`` via ``transformers`` (with safe ``flash_attn``
import bypass for Apple Silicon MPS / CPU), executes ``<OPEN_VOCABULARY_DETECTION>`` (or
``<CAPTION_TO_PHRASE_GROUNDING>``) over target category lists, and converts detections
into standard ``GroundedBox`` instances compatible with ``build_semantic_state_from_boxes``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from PIL import Image

from .rex_omni_grounder import GroundedBox

DEFAULT_FLORENCE2_PATH = Path("/Users/linxu/models/Florence-2-large")


def _norm_label(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def parse_florence2_ovd_result(
    parsed: dict[str, Any],
    task_prompt: str,
    width: int,
    height: int,
) -> list[GroundedBox]:
    """Convert ``processor.post_process_generation`` output into ``GroundedBox`` list."""
    payload = parsed.get(task_prompt)
    if not isinstance(payload, dict):
        return []
    bboxes = payload.get("bboxes") or []
    labels = payload.get("bboxes_labels") or payload.get("labels") or []
    out: list[GroundedBox] = []
    for box, lbl in zip(bboxes, labels):
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        norm_lbl = _norm_label(lbl)
        if not norm_lbl:
            continue
        x0 = max(0, min(width, int(round(float(box[0])))))
        y0 = max(0, min(height, int(round(float(box[1])))))
        x1 = max(0, min(width, int(round(float(box[2])))))
        y1 = max(0, min(height, int(round(float(box[3])))))
        if x1 <= x0:
            x1 = min(width, x0 + 1)
        if y1 <= y0:
            y1 = min(height, y0 + 1)
        out.append(GroundedBox(label=norm_lbl, x0=x0, y0=y0, x1=x1, y1=y1))
    return out


class Florence2Grounder:
    """Native ``transformers`` wrapper for local ``Florence-2-large`` grounding."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_FLORENCE2_PATH,
        *,
        max_new_tokens: int = 256,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
        from transformers.dynamic_module_utils import get_imports

        self.model_path = str(model_path)
        self.max_new_tokens = max_new_tokens
        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        # Florence-2 float16/float32 on MPS: float32 is rock-solid and still ~0.3s/img for 0.77B
        self.dtype = torch.float32 if self.device == "mps" else (
            torch.bfloat16 if self.device == "cuda" else torch.float32
        )

        def _fixed_get_imports(filename: str | Path) -> list[str]:
            imports = get_imports(filename)
            return [imp for imp in imports if imp != "flash_attn"]

        with patch("transformers.dynamic_module_utils.get_imports", _fixed_get_imports):
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                local_files_only=True,
                dtype=self.dtype,
                attn_implementation="eager",
            ).to(self.device)
        self.model.eval()

    def detect_single(
        self,
        image: Image.Image,
        phrase: str,
        task_prompt: str = "<OPEN_VOCABULARY_DETECTION>",
    ) -> tuple[list[GroundedBox], str]:
        """Run Florence-2 OVD/phrase grounding for a single phrase."""
        import torch

        rgb = image.convert("RGB")
        w, h = rgb.size
        prompt = f"{task_prompt}{phrase}"
        inputs = self.processor(text=prompt, images=rgb, return_tensors="pt").to(
            self.device, self.dtype
        )
        # Keep input_ids as long tensor
        inputs["input_ids"] = inputs["input_ids"].long()
        with torch.inference_mode():
            gen_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=self.max_new_tokens,
                num_beams=1,
                do_sample=False,
                use_cache=False,
            )
        raw_text = self.processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            raw_text, task=task_prompt, image_size=(w, h)
        )
        boxes = parse_florence2_ovd_result(parsed, task_prompt, width=w, height=h)
        # Normalize returned label to the queried phrase when Florence-2 returns exact/close match
        target_norm = _norm_label(phrase)
        normalized_boxes = [
            GroundedBox(label=target_norm, x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1)
            for b in boxes
        ]
        return normalized_boxes, raw_text

    def detect(
        self,
        image: Image.Image,
        categories: list[str],
    ) -> tuple[list[GroundedBox], dict[str, str]]:
        """Query each category cleanly with ``<OPEN_VOCABULARY_DETECTION>`` and merge boxes."""
        all_boxes: list[GroundedBox] = []
        raw_map: dict[str, str] = {}
        for cat in categories:
            c = _norm_label(cat)
            if not c:
                continue
            boxes, raw = self.detect_single(image, c, task_prompt="<OPEN_VOCABULARY_DETECTION>")
            all_boxes.extend(boxes)
            raw_map[c] = raw
        return all_boxes, raw_map
