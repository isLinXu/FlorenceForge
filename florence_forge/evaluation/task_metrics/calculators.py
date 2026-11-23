"""Task-specific metric calculators (caption, detection, OCR, segmentation)."""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ...utils.optional_dependencies import missing_dependency_message
from .._detection_scoring import match_boxes, pairwise_iou, sampled_ap
from ..structured_vp_decoder import FlorenceNativeDetectionParser
from ..visual_primitive_parser import VisualPrimitiveParser
from .base import MetricCalculator
from ._deps import CV2_AVAILABLE, ROUGE_AVAILABLE, rouge_scorer

logger = logging.getLogger(__name__)


class CaptionMetrics(MetricCalculator):
    """图像描述任务指标"""

    def __init__(self):
        super().__init__("caption")

    def compute(self) -> Dict[str, float]:
        if not self.predictions or not self.references:
            return {}

        metrics: Dict[str, float] = {}
        metrics.update(self._compute_bleu())
        metrics.update(self._compute_rouge())
        metrics["word_overlap"] = self._compute_word_overlap()
        metrics.update(self._compute_length_stats())
        return metrics

    def _compute_bleu(self) -> Dict[str, float]:
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            from nltk.tokenize import word_tokenize

            warned_tokenizer_fallback = False

            def tokenize(text: str) -> List[str]:
                nonlocal warned_tokenizer_fallback
                try:
                    return list(word_tokenize(text.lower()))
                except LookupError:
                    if not warned_tokenizer_fallback:
                        logger.warning(
                            "NLTK punkt 数据未安装，BLEU 计算降级为正则分词；"
                            "如需标准分词，请安装 evaluation 额外依赖并预先下载 punkt。"
                        )
                        warned_tokenizer_fallback = True
                    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)

            smoothing = SmoothingFunction().method1
            bleu_scores = []
            for pred, ref in zip(self.predictions, self.references):
                pred_tokens = tokenize(pred)
                ref_tokens = [tokenize(ref)]
                score = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothing)
                bleu_scores.append(score)

            return {
                "bleu": float(np.mean(bleu_scores)),
                "bleu_std": float(np.std(bleu_scores)),
            }

        except ImportError:
            logger.warning(missing_dependency_message("BLEU计算", "nltk", "evaluation"))
            return {}

    def _compute_rouge(self) -> Dict[str, float]:
        if not ROUGE_AVAILABLE or rouge_scorer is None:
            return {}
        try:
            scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
            rouge_scores: Dict[str, List[float]] = defaultdict(list)
            for pred, ref in zip(self.predictions, self.references):
                scores = scorer.score(ref, pred)
                for key, score in scores.items():
                    rouge_scores[f"{key}_f1"].append(score.fmeasure)
                    rouge_scores[f"{key}_precision"].append(score.precision)
                    rouge_scores[f"{key}_recall"].append(score.recall)
            return {key: float(np.mean(values)) for key, values in rouge_scores.items()}
        except Exception as e:
            logger.warning(f"ROUGE计算失败: {e}")
            return {}

    def _compute_word_overlap(self) -> float:
        overlaps = []
        for pred, ref in zip(self.predictions, self.references):
            pred_words = set(pred.lower().split())
            ref_words = set(ref.lower().split())
            overlap = len(pred_words & ref_words) / len(ref_words) if ref_words else 0.0
            overlaps.append(overlap)
        return float(np.mean(overlaps))

    def _compute_length_stats(self) -> Dict[str, float]:
        pred_lengths = [len(pred.split()) for pred in self.predictions]
        ref_lengths = [len(ref.split()) for ref in self.references]
        pred_avg = float(np.mean(pred_lengths)) if pred_lengths else 0.0
        ref_avg = float(np.mean(ref_lengths)) if ref_lengths else 0.0
        return {
            "pred_avg_length": pred_avg,
            "ref_avg_length": ref_avg,
            "length_ratio": pred_avg / ref_avg if ref_avg > 0 else 0.0,
        }


class DetectionMetrics(MetricCalculator):
    """Score detections per image and class in descending confidence order.

    mAP averages 11-point interpolated AP across classes with ground truth at
    the configured IoU threshold. Region proposals are class-agnostic.
    """

    def __init__(self, task_type: str = "detection"):
        super().__init__(task_type)
        self.iou_threshold = 0.5
        self._classless = task_type.lower() == "region_proposal"
        self._native_parser = FlorenceNativeDetectionParser()
        self._vp_parser = VisualPrimitiveParser()

    def compute(self) -> Dict[str, float]:
        if not self.predictions or len(self.predictions) != len(self.references):
            return {}
        return self._score_detections(
            [self._parse_detection_result(pred) for pred in self.predictions],
            [self._parse_detection_result(ref) for ref in self.references],
        )

    def _parse_detection_result(self, result: str) -> List[Dict[str, Any]]:
        text = str(result or "").strip()
        if text.startswith(("[", "{")):
            try:
                objects = json.loads(text)
            except ValueError:
                return []
            if isinstance(objects, dict):
                objects = objects.get("objects", [])
            if not isinstance(objects, list):
                return []
            detections = []
            for item in objects:
                if not isinstance(item, dict):
                    continue
                bbox = item.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                try:
                    coords = [float(v) for v in bbox]
                    score = float(item.get("score", item.get("confidence", 1.0)))
                except (TypeError, ValueError, OverflowError):
                    continue
                if not np.isfinite([*coords, score]).all():
                    continue
                if coords[2] < coords[0] or coords[3] < coords[1]:
                    continue
                label = item.get("category")
                if label is None or label == "":
                    label = item.get("label")
                detections.append({"label": label, "bbox": coords, "confidence": score})
            return detections
        vp_boxes = self._vp_parser.parse_detections(text)
        if vp_boxes:
            return vp_boxes
        return self._native_parser.parse(text, default_label="region" if self._classless else "")

    def _score_detections(self, predictions, references, *, ignore_case=False):
        support = defaultdict(int)
        events = defaultdict(list)
        total_targets = total_predictions = total_matches = 0

        def group_by_label(boxes):
            groups = defaultdict(list)
            for box in boxes:
                label = box.get("category", box.get("label"))
                key = "" if self._classless or label is None else str(label)
                groups[key.casefold() if ignore_case else key].append(box)
            return groups

        for preds, refs in zip(predictions, references):
            pred_groups = group_by_label(preds)
            ref_groups = group_by_label(refs)
            total_predictions += len(preds)
            total_targets += len(refs)
            for label, targets in ref_groups.items():
                support[label] += len(targets)
            for label, boxes in pred_groups.items():
                ranked = sorted(
                    ((box.get("score", box.get("confidence", 1.0)), box["bbox"]) for box in boxes),
                    key=lambda entry: entry[0], reverse=True,
                )
                ious = pairwise_iou(
                    [bbox for _, bbox in ranked], [ref["bbox"] for ref in ref_groups[label]]
                )
                hits = match_boxes(ious, self.iou_threshold) >= 0
                total_matches += int(hits.sum())
                events[label].extend((score, hit) for (score, _), hit in zip(ranked, hits))

        aps = []
        for label, count in support.items():
            ranked = sorted(events[label], key=lambda entry: entry[0], reverse=True)
            hits = np.cumsum([hit for _, hit in ranked])
            aps.append(sampled_ap(hits / np.arange(1, len(hits) + 1), hits / count))
        precision = total_matches / total_predictions if total_predictions else 0.0
        recall = total_matches / total_targets if total_targets else 0.0
        total_boxes = total_predictions + total_targets
        return {
            "precision": precision,
            "recall": recall,
            "f1": 2 * total_matches / total_boxes if total_boxes else 0.0,
            "true_positives": total_matches,
            "false_positives": total_predictions - total_matches,
            "false_negatives": total_targets - total_matches,
            "mAP": float(np.mean(aps)) if aps else 0.0,
        }

    def _compute_map(self, predictions, references) -> float:
        return self._score_detections(predictions, references)["mAP"]


class OCRMetrics(MetricCalculator):
    """OCR任务指标"""

    def __init__(self):
        super().__init__("ocr")

    def compute(self) -> Dict[str, float]:
        if not self.predictions or not self.references:
            return {}
        metrics: Dict[str, float] = {}
        metrics.update(self._compute_character_metrics())
        metrics.update(self._compute_word_metrics())
        metrics["edit_distance"] = self._compute_edit_distance()
        return metrics

    def _compute_character_metrics(self) -> Dict[str, float]:
        total_chars = correct_chars = 0
        for pred, ref in zip(self.predictions, self.references):
            pred_clean = self._clean_text(pred)
            ref_clean = self._clean_text(ref)
            total_chars += len(ref_clean)
            for i, char in enumerate(ref_clean):
                if i < len(pred_clean) and pred_clean[i] == char:
                    correct_chars += 1
        char_accuracy = correct_chars / total_chars if total_chars > 0 else 0.0
        return {
            "character_accuracy": char_accuracy,
            "total_characters": total_chars,
            "correct_characters": correct_chars,
        }

    def _compute_word_metrics(self) -> Dict[str, float]:
        total_words = correct_words = 0
        for pred, ref in zip(self.predictions, self.references):
            pred_words = self._clean_text(pred).split()
            ref_words = self._clean_text(ref).split()
            total_words += len(ref_words)
            for i, word in enumerate(ref_words):
                if i < len(pred_words) and pred_words[i] == word:
                    correct_words += 1
        word_accuracy = correct_words / total_words if total_words > 0 else 0.0
        return {
            "word_accuracy": word_accuracy,
            "total_words": total_words,
            "correct_words": correct_words,
        }

    def _compute_edit_distance(self) -> float:
        distances = []
        for pred, ref in zip(self.predictions, self.references):
            distances.append(
                self._levenshtein_distance(self._clean_text(pred), self._clean_text(ref))
            )
        return float(np.mean(distances))

    def _clean_text(self, text: str) -> str:
        return " ".join(text.lower().split())

    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)
        if len(s2) == 0:
            return len(s1)
        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                current_row.append(
                    min(
                        previous_row[j + 1] + 1,
                        current_row[j] + 1,
                        previous_row[j] + (c1 != c2),
                    )
                )
            previous_row = current_row
        return previous_row[-1]


class SegmentationMetrics(MetricCalculator):
    """分割任务指标"""

    def __init__(self):
        super().__init__("segmentation")

    def compute(self) -> Dict[str, float]:
        if not self.predictions or not self.references:
            return {}
        parsed_predictions = [self._parse_segmentation_result(p) for p in self.predictions]
        parsed_references = [self._parse_segmentation_result(r) for r in self.references]
        return self._compute_segmentation_metrics(parsed_predictions, parsed_references)

    def _parse_segmentation_result(self, result: str) -> Optional[np.ndarray]:
        try:
            if "<poly>" in result:
                poly_pattern = r"<poly>(.*?)</poly>"
                matches = re.findall(poly_pattern, result)
                if matches and CV2_AVAILABLE:
                    return self._polygon_to_mask(matches[0], (224, 224))
        except Exception as e:
            logger.warning(f"解析分割结果失败: {e}")
        return None

    def _polygon_to_mask(self, polygon_str: str, image_size: Tuple[int, int]) -> np.ndarray:
        import cv2

        if not CV2_AVAILABLE:
            return np.zeros(image_size, dtype=np.uint8)
        coords = [[int(x), int(y)] for x, y in re.findall(r"(\d+),(\d+)", polygon_str)]
        if not coords:
            return np.zeros(image_size, dtype=np.uint8)
        mask = np.zeros(image_size, dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(coords, dtype=np.int32)], 1)  # type: ignore[call-overload, unused-ignore]
        return mask

    def _compute_segmentation_metrics(
        self,
        predictions: List[Optional[np.ndarray]],
        references: List[Optional[np.ndarray]],
    ) -> Dict[str, float]:
        ious: List[float] = []
        dice_scores: List[float] = []
        for pred_mask, ref_mask in zip(predictions, references):
            if pred_mask is None or ref_mask is None or pred_mask.shape != ref_mask.shape:
                continue
            intersection = np.logical_and(pred_mask, ref_mask).sum()
            union = np.logical_or(pred_mask, ref_mask).sum()
            if union > 0:
                ious.append(intersection / union)
                dice_scores.append(2 * intersection / (pred_mask.sum() + ref_mask.sum()))
        return {
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
            "mean_dice": float(np.mean(dice_scores)) if dice_scores else 0.0,
            "num_valid_samples": float(len(ious)),
        }
