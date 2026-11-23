"""Visual primitive detection metrics."""

from __future__ import annotations

from typing import Dict

from ..structured_vp_decoder import StructuredVisualPrimitiveDecoder
from .calculators import DetectionMetrics


class VisualPrimitiveDetectionMetrics(DetectionMetrics):
    """扩展 DetectionMetrics，增加 VP 格式质量与结构化解码指标。"""

    def __init__(self, task_type: str = "OD_VP"):
        super().__init__(task_type)
        self._decoder = StructuredVisualPrimitiveDecoder()

    def compute(self) -> Dict[str, float]:
        n = len(self.predictions)
        if not n or n != len(self.references):
            return {}
        predictions = [self._decoder.decode(text) for text in self.predictions]
        references = [self._decoder.decode(text) for text in self.references]

        def raw_vp_count(result):
            return len(result.detections) if result.source == "visual_primitive" else 0

        def all_boxes(result):
            if result.source == "unparsed":
                return self._parse_detection_result(result.input_text)
            return result.detections

        pred_counts = [raw_vp_count(result) for result in predictions]
        ref_counts = [raw_vp_count(result) for result in references]
        raw_valid = sum(count > 0 for count in pred_counts) / n
        decoded_native = sum(result.used_structured_decoder for result in predictions) / n
        metrics = self._score_detections(
            [all_boxes(result) for result in predictions], [all_boxes(result) for result in references]
        )
        structured = self._score_detections(
            [result.detections for result in predictions],
            [result.detections for result in references],
            ignore_case=True,
        )
        metrics.update({
            "vp_format_valid_ratio": raw_valid,
            # The VP parser only emits boxes with valid normalized coordinates.
            "vp_coordinate_valid_ratio": raw_valid,
            "vp_ref_coverage_ratio": sum(count > 0 for count in ref_counts) / n,
            "vp_avg_pred_boxes": sum(pred_counts) / n,
            "vp_box_count_exact_match": sum(p == r for p, r in zip(pred_counts, ref_counts)) / n,
            "structured_vp_format_valid_ratio": sum(bool(p.detections) for p in predictions) / n,
            "structured_vp_decoder_ratio": decoded_native,
            "structured_vp_source_florence_native_ratio": decoded_native,
            "structured_vp_box_count_exact_match": sum(
                len(p.detections) == len(r.detections) for p, r in zip(predictions, references)
            ) / n,
            "structured_precision": structured["precision"],
            "structured_recall": structured["recall"],
        })
        return metrics
