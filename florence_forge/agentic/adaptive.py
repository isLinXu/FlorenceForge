"""Bounded adaptive routing over Florence-2's existing native tasks.

This is a deterministic inference-time policy, not an LLM planner or an
in-model agent.  Unsupported or underspecified requests are reported instead
of executing an unrelated task.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from ..core.visual_primitives import parse_vp_boxes, validate_normalized_bbox
from ..evaluation.structured_vp_decoder import FlorenceNativeDetectionParser
from ..deployment.grounding_fusion import gated_box_fusion


@dataclass(frozen=True)
class GroundingEvidencePolicy:
    """Opt in to a fixed, target-specific second-model acquisition rule."""

    target: str
    model: str
    maximum_primary_boxes: int = 1

    def __post_init__(self):
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("policy target must be a nonempty string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("policy model must be a nonempty string")
        if (isinstance(self.maximum_primary_boxes, bool)
                or not isinstance(self.maximum_primary_boxes, int)
                or self.maximum_primary_boxes < 1):
            raise ValueError("maximum_primary_boxes must be a positive integer")


@dataclass
class AdaptiveResult:
    goal: str
    status: str
    observations: dict[str, Any] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(goal=self.goal, status=self.status, observations=self.observations,
                    calls=self.calls, issues=self.issues)


class AdaptiveFlorenceAgent:
    """Route a narrow set of requests to native tasks with auditable fallback.

    A target can be supplied explicitly for grounding/counting. Chinese object
    terms are passed through as given, so model language support still matters.
    No per-box confidence or guaranteed object absence is inferred.
    """

    def __init__(self, backend: Any, *, max_calls: int = 4, backend_kwargs: Optional[dict] = None,
                 grounding_evidence: Optional[GroundingEvidencePolicy] = None):
        if not callable(getattr(backend, "predict_task", None)):
            raise TypeError("backend must expose predict_task")
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1:
            raise ValueError("max_calls must be a positive integer")
        self.backend = backend
        self.max_calls = max_calls
        self.backend_kwargs = dict(backend_kwargs or {})
        if grounding_evidence is not None:
            if not isinstance(grounding_evidence, GroundingEvidencePolicy):
                raise TypeError("grounding_evidence must be a GroundingEvidencePolicy")
            if not callable(getattr(backend, "predict_with_model", None)) or not callable(getattr(backend, "route_for", None)):
                raise TypeError("grounding evidence requires a model router")
            if grounding_evidence.model not in backend.models:
                raise ValueError("evidence model is not registered")
            if backend.route_for("CAPTION_TO_PHRASE_GROUNDING", grounding_evidence.target) == grounding_evidence.model:
                raise ValueError("evidence model must differ from the primary model")
        self.grounding_evidence = grounding_evidence

    def inspect_target(self, image: Any, target: str, *, allow_crop_fallback: bool = False) -> AdaptiveResult:
        """Locate one target, then ask the native model to describe that region.

        The returned box is evidence, not proof that the object or its
        description is correct. Multiple boxes are ambiguous, so none is
        selected automatically. One call is reserved for the region task.
        """
        if not isinstance(target, str) or not target.strip():
            raise ValueError("target must be a nonempty string")
        if not isinstance(allow_crop_fallback, bool):
            raise ValueError("allow_crop_fallback must be a boolean")
        target = target.strip()
        goal = f"Inspect the {target}"
        if self.max_calls < 2:
            return AdaptiveResult(goal=goal, status="incomplete", issues=[
                "Inspecting a target requires at least two model calls."
            ])
        grounding_agent = AdaptiveFlorenceAgent(
            self.backend, max_calls=self.max_calls - 1, backend_kwargs=self.backend_kwargs,
            grounding_evidence=self.grounding_evidence,
        )
        result = grounding_agent.run(image, "locate the target", target=target)
        result.goal = goal
        observation = result.observations.get("grounding")
        if not observation or not observation.get("boxes"):
            result.status = "incomplete"
            return result
        boxes = observation["boxes"]
        if len(boxes) != 1:
            result.issues.append("Multiple target boxes returned; select a region before describing it.")
            result.status = "incomplete"
            return result
        box = boxes[0]
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(isinstance(x, bool) or not isinstance(x, int) for x in box)
                or not validate_normalized_bbox(box) or box[0] == box[2] or box[1] == box[3]):
            result.issues.append("Target box is invalid; region description was not called.")
            result.status = "incomplete"
            return result
        return self._describe_region(image, target, box, result, allow_crop_fallback)

    def inspect_region(self, image: Any, box: list[int], *, allow_crop_fallback: bool = False) -> AdaptiveResult:
        """Inspect an explicitly supplied normalized xyxy region without grounding.

        This is useful when a person has selected a box after an ambiguous
        localization, or when the caller already has a trusted region.
        """
        if not isinstance(allow_crop_fallback, bool):
            raise ValueError("allow_crop_fallback must be a boolean")
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(isinstance(x, bool) or not isinstance(x, int) for x in box)
                or not validate_normalized_bbox(box) or box[0] == box[2] or box[1] == box[3]):
            raise ValueError("box must be a nondegenerate normalized xyxy box with integer coordinates")
        result = AdaptiveResult(goal="Inspect the provided region", status="incomplete",
                                observations={"provided_region": {"box": list(box)}})
        return self._describe_region(image, "provided region", box, result, allow_crop_fallback)

    def _describe_region(self, image: Any, target: str, box: list[int], result: AdaptiveResult,
                         allow_crop_fallback: bool) -> AdaptiveResult:
        region_input = "".join(f"<loc_{coordinate}>" for coordinate in box)
        record = {"task": "REGION_TO_DESCRIPTION", "text_input": region_input}
        result.calls.append(record)
        failure = None
        try:
            if callable(getattr(self.backend, "route_for", None)):
                record["model"] = self.backend.route_for("REGION_TO_DESCRIPTION", region_input)
            raw = self.backend.predict_task(images=image, task_name="REGION_TO_DESCRIPTION",
                                            text_input=region_input, **self.backend_kwargs)
            if isinstance(raw, list):
                if len(raw) != 1:
                    raise ValueError("Expected a single-image response")
                raw = raw[0]
            if not isinstance(raw, str):
                raise TypeError("Expected a text response")
            record.update(raw_output=raw, error=None)
            if not re.sub(r"<[^>]+>|\s+", "", raw):
                failure = "Region description produced no usable text."
            elif re.search(r"<loc_\d+>", raw):
                structured = FlorenceNativeDetectionParser().parse(raw)
                loc_tokens = re.findall(r"<loc_\d+>", raw)
                if (len(structured) == 1 and len(loc_tokens) == 4
                        and structured[0]["bbox"] == list(box) and structured[0]["label"].strip()):
                    result.observations["region_description"] = {
                        "target": target, "box": list(box), "text": structured[0]["label"],
                        "source": "native_structured_region", "raw_output": raw,
                        "note": "Text extracted from the model's structured region output; not independently verified.",
                    }
                else:
                    failure = "Region description returned mismatched or malformed location tokens."
            else:
                result.observations["region_description"] = {
                    "target": target, "box": list(box), "text": raw,
                    "source": "native_region_description",
                    "note": "Description of the predicted region; not independently verified.",
                }
        except Exception as exc:
            record.update(raw_output=None, error=f"{type(exc).__name__}: {exc}")
            failure = "Region description call failed."
        if failure:
            record["validation_error"] = failure
            if allow_crop_fallback and len(result.calls) < self.max_calls:
                try:
                    width, height = image.size
                    if width <= 0 or height <= 0:
                        raise ValueError("Invalid image dimensions")
                    import math
                    rect = [max(0, math.floor(box[0] * width / 999)),
                            max(0, math.floor(box[1] * height / 999)),
                            min(width, math.ceil(box[2] * width / 999)),
                            min(height, math.ceil(box[3] * height / 999))]
                    if rect[0] >= rect[2] or rect[1] >= rect[3]:
                        raise ValueError("Predicted crop is empty")
                    crop = image.crop(tuple(rect))
                except (AttributeError, TypeError, ValueError) as exc:
                    result.issues.append(f"Crop fallback unavailable: {exc}")
                else:
                    fallback = {"task": "DETAILED_CAPTION", "text_input": None, "image_crop": rect}
                    result.calls.append(fallback)
                    try:
                        if callable(getattr(self.backend, "route_for", None)):
                            fallback["model"] = self.backend.route_for("DETAILED_CAPTION", None)
                        text = self.backend.predict_task(images=crop, task_name="DETAILED_CAPTION",
                                                         text_input=None, **self.backend_kwargs)
                        if isinstance(text, list):
                            if len(text) != 1:
                                raise ValueError("Expected a single-image response")
                            text = text[0]
                        if not isinstance(text, str):
                            raise TypeError("Expected a text response")
                        fallback.update(raw_output=text, error=None)
                        if not re.sub(r"<[^>]+>|\s+", "", text) or re.search(r"<loc_\d+>", text):
                            result.issues.append("Crop description produced no usable plain text.")
                        else:
                            result.observations["region_description"] = {
                                "target": target, "box": list(box), "text": text,
                                "source": "crop_caption_fallback", "image_crop": rect,
                                "note": "Caption of the predicted crop; not independently verified.",
                            }
                    except Exception as exc:
                        fallback.update(raw_output=None, error=f"{type(exc).__name__}: {exc}")
                        result.issues.append("Crop description call failed.")
            if "region_description" not in result.observations:
                result.issues.append(failure)
        result.status = "complete" if not result.issues else "incomplete"
        return result

    @staticmethod
    def _plan(goal: str, target: Optional[str]) -> tuple[list[str], Optional[str]]:
        text = goal.lower().strip()
        count = bool(re.search(r"\b(count|how many|number of)\b|多少|几个|数量|计数", text))
        generic_find = bool(re.search(r"\bfind all (?:the )?objects\b", text))
        specific_detect = bool(re.search(r"\bdetect the (?!objects\b)[a-z]", text))
        locate = bool(re.search(r"\b(locate|where|find)\b|定位|在哪里|在哪|位置", text)) and not generic_find
        locate = locate or specific_detect
        ocr = bool(re.search(r"\b(ocr|read text|read the text|transcribe)\b|what does the sign say\b|文字|文本|读字|识字", text))
        describe = bool(re.search(r"\b(describe|caption)\b|what is in the picture\b|描述|介绍.*(?:图|画面)", text))
        detect = bool(re.search(r"\b(detect|objects)\b|检测|识别目标", text))
        operations = []
        if count or locate:
            operations.append("ground")
        elif detect or generic_find:
            operations.append("detect")
        if ocr:
            operations.append("ocr")
        if describe:
            operations.append("describe")
        if target is None and (count or locate):
            patterns = [
                r"(?:how many|count|number of|locate|find|detect|where is|where are)\s+(?:the\s+)?([a-z][a-z -]*?)(?:\s+(?:in|on|are|is|and)\b|[?.,]|$)",
                r"(?:多少(?:个|辆|只|盏|杯)?|几个|定位|找到|找出)([\u4e00-\u9fff]{1,12}?)(?:在|的|并|，|。|？|$)",
                r"(?:^|[，,])([\u4e00-\u9fff]{1,12}?)在哪里",
            ]
            for pattern in patterns:
                match = re.search(pattern, text)
                if match:
                    target = match.group(1).strip()
                    break
        return operations, target.strip() if target else None

    def run(self, image: Any, goal: str, *, target: Optional[str] = None) -> AdaptiveResult:
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("goal must be a nonempty string")
        # These forms ask for semantics or relationships rather than a box.
        # A bare "where" is ambiguous; an explicit target opts into grounding.
        if (re.search(r"\b(compare|why|what color|what colour)\b|比较|为什么", goal, re.I)
                or (target is None and re.match(r"\s*where\b", goal, re.I))):
            return AdaptiveResult(goal=goal, status="incomplete", issues=[
                "Unsupported semantic question; ask for explicit localization or another supported task."
            ])
        operations, target = self._plan(goal, target)
        result = AdaptiveResult(goal=goal, status="incomplete")
        if not operations:
            result.issues.append("Unsupported request; specify description, OCR, localization or counting.")
            return result
        if "ground" in operations and not target:
            result.issues.append("A target phrase is required for localization or counting.")
            operations.remove("ground")

        def call(task: str, text: Optional[str] = None, model: Optional[str] = None) -> Optional[str]:
            if len(result.calls) >= self.max_calls:
                result.issues.append("Call budget exhausted.")
                return None
            record = {"task": task, "text_input": text}
            result.calls.append(record)
            try:
                if model is not None:
                    record["model"] = model
                    raw = self.backend.predict_with_model(model, images=image, task_name=task,
                                                          text_input=text, **self.backend_kwargs)
                else:
                    if callable(getattr(self.backend, "route_for", None)):
                        record["model"] = self.backend.route_for(task, text)
                    raw = self.backend.predict_task(images=image, task_name=task,
                                                    text_input=text, **self.backend_kwargs)
                if isinstance(raw, list):
                    if len(raw) != 1:
                        raise ValueError("Expected a single-image response")
                    raw = raw[0]
                if not isinstance(raw, str):
                    raise TypeError("Expected a text response")
                record.update(raw_output=raw, error=None)
                return raw
            except Exception as exc:
                record.update(raw_output=None, error=f"{type(exc).__name__}: {exc}")
                return None

        for index, operation in enumerate(operations):
            if operation in ("ground", "detect"):
                raw = call("CAPTION_TO_PHRASE_GROUNDING", target) if operation == "ground" else call("OD")
                if raw is None:
                    result.issues.append("Grounding call failed or could not run.")
                    continue
                boxes = parse_vp_boxes(raw)
                if not boxes:
                    boxes = [d["bbox"] for d in FlorenceNativeDetectionParser().parse(raw, default_label=target or "object")]
                loc_tokens = re.findall(r"<loc_\d+>", raw)
                if loc_tokens and len(loc_tokens) != 4 * len(boxes):
                    result.issues.append("Incomplete grounding output; count is unavailable.")
                    continue
                if not boxes:
                    result.issues.append("No valid boxes returned; target absence is not established.")
                    result.observations["grounding" if operation == "ground" else "detection"] = {"target": target, "boxes": [], "count": None}
                    policy = self.grounding_evidence
                    if (operation == "ground" and policy is not None
                            and " ".join(target.casefold().split()) == " ".join(policy.target.casefold().split())):
                        result.observations["grounding"]["evidence"] = {
                            "policy": "selective_grounding", "primary_boxes": 0,
                            "secondary_model": policy.model, "decision": "primary_empty"}
                    continue
                policy = self.grounding_evidence
                evidence = None
                if (operation == "ground" and policy is not None
                        and " ".join(target.casefold().split()) == " ".join(policy.target.casefold().split())):
                    evidence = {"policy": "selective_grounding", "primary_boxes": len(boxes),
                                "secondary_model": policy.model, "decision": "not_needed"}
                    if len(boxes) <= policy.maximum_primary_boxes:
                        if self.max_calls - len(result.calls) <= len(operations) - index - 1:
                            evidence["decision"] = "budget_reserved"
                            result.issues.append("Additional grounding evidence skipped to reserve the remaining call budget.")
                        else:
                            extra = call("CAPTION_TO_PHRASE_GROUNDING", target, model=policy.model)
                            if extra is None:
                                evidence["decision"] = "failed"
                                result.issues.append("Additional grounding evidence failed; primary boxes retained.")
                            else:
                                extra_boxes = parse_vp_boxes(extra)
                                if not extra_boxes:
                                    extra_boxes = [d["bbox"] for d in FlorenceNativeDetectionParser().parse(extra, default_label=target)]
                                locs = re.findall(r"<loc_\d+>", extra)
                                try:
                                    if locs and len(locs) != 4 * len(extra_boxes):
                                        raise ValueError("incomplete output")
                                    fused = gated_box_fusion(
                                        [{"label": target, "bbox": b} for b in extra_boxes],
                                        [{"label": target, "bbox": b} for b in boxes])
                                except ValueError:
                                    evidence["decision"] = "invalid"
                                    result.issues.append("Additional grounding evidence was invalid; primary boxes retained.")
                                else:
                                    boxes = [d["bbox"] for d in fused]
                                    evidence.update(decision="acquired", secondary_boxes=len(extra_boxes))
                result.observations["grounding" if operation == "ground" else "detection"] = {"target": target, "boxes": boxes, "count": len(boxes),
                                                     "count_note": "Number of returned boxes; not a verified object count."}
                if evidence is not None:
                    result.observations["grounding"]["evidence"] = evidence
            elif operation == "ocr":
                raw = call("OCR_WITH_REGION")
                if raw is None or not re.sub(r"<[^>]+>|\s+", "", raw):
                    # Preserve one call for each remaining requested operation.
                    # A recovery attempt is optional evidence acquisition, not
                    # a reason to silently starve an explicit user request.
                    if self.max_calls - len(result.calls) > len(operations) - index - 1:
                        raw = call("OCR")
                    else:
                        result.issues.append("OCR fallback skipped to reserve the remaining call budget.")
                if raw is None or not re.sub(r"<[^>]+>|\s+", "", raw):
                    result.issues.append("OCR produced no usable text.")
                else:
                    result.observations["ocr"] = raw
            else:
                raw = call("DETAILED_CAPTION")
                if raw is None or not re.sub(r"<[^>]+>|\s+", "", raw):
                    result.issues.append("Description produced no usable text.")
                else:
                    result.observations["description"] = raw
        result.status = "complete" if not result.issues else "incomplete"
        return result
