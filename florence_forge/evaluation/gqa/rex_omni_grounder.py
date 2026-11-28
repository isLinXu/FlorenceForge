"""Rex-Omni (CVPR 2026) open-vocabulary grounding frontend & Active-U Zoom-in helper.

Loads the local ``IDEA-Research/Rex-Omni`` checkpoint (Qwen2.5-VL-3B backbone trained for
next-point / bounding-box prediction) via native ``transformers``, parses its
``<|object_ref_start|> ... <|box_start|> <x0> <y0> <x1> <y1> <|box_end|>`` output into
pixel bounding boxes, builds a geometric ``SemanticState`` (including deterministic
``left/right/above/below`` relations and ``hposition/vposition`` geometry), and provides
context-padded region crops for Active-U Zoom-in verification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .semantic_state import SemanticObject, SemanticState

DEFAULT_REX_OMNI_PATH = Path(
    "/Users/linxu/models/models/IDEA-Research--Rex-Omni/snapshots/master"
)

_REF_BOX_PATTERN = re.compile(
    r"<\|object_ref_start\|>\s*(?P<label>.*?)\s*<\|object_ref_end\|>\s*"
    r"<\|box_start\|>\s*(?P<coords>.*?)\s*<\|box_end\|>",
    re.DOTALL,
)
_ANGLE_NUM_PATTERN = re.compile(r"<(\d{1,4})>")
_PLAIN_NUM_PATTERN = re.compile(r"\b(\d{1,4})\b")


@dataclass(frozen=True)
class GroundedBox:
    """Pixel-space bounding box returned by a grounding model."""

    label: str
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def x(self) -> int:
        return self.x0

    @property
    def y(self) -> int:
        return self.y0

    @property
    def w(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def h(self) -> int:
        return max(1, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def area(self) -> int:
        return self.w * self.h

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "bbox": [self.x0, self.y0, self.x1, self.y1],
        }


def _norm_label(text: str) -> str:
    return " ".join(text.strip().lower().split())


def parse_rex_omni_output(
    raw_text: str,
    width: int,
    height: int,
) -> list[GroundedBox]:
    """Parse Rex-Omni raw decoded text (with special tokens) into pixel ``GroundedBox`` list."""
    boxes: list[GroundedBox] = []
    if not raw_text or width <= 0 or height <= 0:
        return boxes

    for match in _REF_BOX_PATTERN.finditer(raw_text):
        label = _norm_label(match.group("label"))
        if not label:
            continue
        coord_chunk = match.group("coords")
        nums = [int(v) for v in _ANGLE_NUM_PATTERN.findall(coord_chunk)]
        if len(nums) < 4:
            nums = [int(v) for v in _PLAIN_NUM_PATTERN.findall(coord_chunk)]
        # A single <|box_start|>...<|box_end|> block can contain multiple 4-tuples
        for idx in range(0, len(nums) - 3, 4):
            q0, q1, q2, q3 = nums[idx : idx + 4]
            x0 = max(0, min(width, int(round(q0 / 1000.0 * width))))
            y0 = max(0, min(height, int(round(q1 / 1000.0 * height))))
            x1 = max(0, min(width, int(round(q2 / 1000.0 * width))))
            y1 = max(0, min(height, int(round(q3 / 1000.0 * height))))
            if x1 <= x0:
                x1 = min(width, x0 + 1)
            if y1 <= y0:
                y1 = min(height, y0 + 1)
            boxes.append(GroundedBox(label=label, x0=x0, y0=y0, x1=x1, y1=y1))
    return boxes


def extract_program_target_categories(program: list[dict[str, Any]]) -> list[str]:
    """Extract open-vocabulary object labels referenced by a semantic program.

    Never reads gold answers; only inspects ``select`` and ``relate`` arguments.
    """
    categories: list[str] = []
    seen: set[str] = set()
    for step in program:
        op = _norm_label(str(step.get("operation", "")))
        arg = str(step.get("argument", "")).strip()
        if op == "select":
            label = arg.split("(")[0].strip().lower()
            if label and label not in {"_", "scene"} and label not in seen:
                seen.add(label)
                categories.append(label)
        elif op == "relate":
            parts = [p.strip() for p in arg.split(",")]
            if parts:
                label = parts[0].split("(")[0].strip().lower()
                if label and label not in {"_", "scene"} and label not in seen:
                    seen.add(label)
                    categories.append(label)
    return categories


def _boxes_overlap_1d(a0: float, a1: float, b0: float, b1: float, margin: float = 0.0) -> bool:
    return min(a1, b1) + margin >= max(a0, b0)


def build_semantic_state_from_boxes(
    boxes: list[GroundedBox],
    width: int,
    height: int,
    *,
    closed_world: bool = False,
    source_kind: str = "rex_omni_grounding",
    spatial_margin_ratio: float = 0.05,
) -> SemanticState:
    """Convert grounded bounding boxes into a ``SemanticState`` with geometric relations."""
    rel_map: dict[int, list[dict[str, str]]] = {i: [] for i in range(len(boxes))}
    mx = max(1.0, spatial_margin_ratio * float(width))
    my = max(1.0, spatial_margin_ratio * float(height))

    for i, bi in enumerate(boxes):
        for j, bj in enumerate(boxes):
            if i == j:
                continue
            target_id = str(j + 1)
            # Clear horizontal ordering with vertical proximity
            if bi.cx + mx < bj.cx and _boxes_overlap_1d(bi.y0, bi.y1, bj.y0, bj.y1, margin=0.25 * height):
                rel_map[i].append({"name": "to the left of", "object": target_id})
            elif bi.cx > bj.cx + mx and _boxes_overlap_1d(bi.y0, bi.y1, bj.y0, bj.y1, margin=0.25 * height):
                rel_map[i].append({"name": "to the right of", "object": target_id})
            # Clear vertical ordering with horizontal proximity
            if bi.cy + my < bj.cy and _boxes_overlap_1d(bi.x0, bi.x1, bj.x0, bj.x1, margin=0.20 * width):
                rel_map[i].append({"name": "above", "object": target_id})
            elif bi.cy > bj.cy + my and _boxes_overlap_1d(bi.x0, bi.x1, bj.x0, bj.x1, margin=0.20 * width):
                rel_map[i].append({"name": "below", "object": target_id})

    objects: dict[str, SemanticObject] = {}
    for idx, box in enumerate(boxes):
        oid = str(idx + 1)
        objects[oid] = SemanticObject(
            object_id=oid,
            name=box.label,
            bbox=(float(box.x), float(box.y), float(box.w), float(box.h)),
            attributes=(),
            relations=tuple(rel_map[idx]),
        )
    return SemanticState(
        objects=objects,
        width=float(width),
        height=float(height),
        closed_world=closed_world,
        source_kind=source_kind,
    )


def crop_box_with_context(
    image: Image.Image,
    box: GroundedBox,
    *,
    pad_ratio: float = 0.25,
    min_size: int = 64,
) -> Image.Image:
    """Crop ``box`` from ``image`` with context padding for Active-U Zoom-in micro-VQA."""
    w, h = image.size
    pad_x = max(int(box.w * pad_ratio), max(0, (min_size - box.w) // 2))
    pad_y = max(int(box.h * pad_ratio), max(0, (min_size - box.h) // 2))
    x0 = max(0, box.x0 - pad_x)
    y0 = max(0, box.y0 - pad_y)
    x1 = min(w, box.x1 + pad_x)
    y1 = min(h, box.y1 + pad_y)
    if x1 <= x0 or y1 <= y0:
        return image
    return image.crop((x0, y0, x1, y1))


def build_rex_omni_detection_prompt(categories: list[str]) -> str:
    """Official Rex-Omni box detection prompt template."""
    cleaned = [c.strip() for c in categories if c and c.strip()]
    cat_str = ", ".join(cleaned) if cleaned else "objects"
    return f"Detect {cat_str}. Output the bounding box coordinates in [x0, y0, x1, y1] format."


class RexOmniGrounder:
    """Native ``transformers`` wrapper for local ``IDEA-Research/Rex-Omni``."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_REX_OMNI_PATH,
        *,
        max_new_tokens: int = 256,
    ) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.model_path = str(model_path)
        self.max_new_tokens = max_new_tokens
        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        dtype = torch.bfloat16 if self.device in {"mps", "cuda"} else torch.float32
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            local_files_only=True,
            use_fast=False,
            max_pixels=512 * 512,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path,
            dtype=dtype,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()

    def detect(
        self,
        image: Image.Image,
        categories: list[str],
    ) -> tuple[list[GroundedBox], str]:
        """Run open-vocabulary detection for ``categories`` and return ``(boxes, raw_text)``."""
        import torch

        rgb = image.convert("RGB")
        width, height = rgb.size
        prompt_text = build_rex_omni_detection_prompt(categories)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[chat_text],
            images=[rgb],
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        # CRITICAL: skip_special_tokens=False preserves <|object_ref_start|> / <|box_start|>
        raw_text = self.processor.batch_decode(gen_ids, skip_special_tokens=False)[0].strip()
        boxes = parse_rex_omni_output(raw_text, width=width, height=height)
        return boxes, raw_text
