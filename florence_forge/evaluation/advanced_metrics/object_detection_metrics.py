"""目标检测高级评估指标

提供完整的目标检测评估功能，包括IoU、AP、mAP等指标计算
"""

import logging
import warnings
from typing import List, Dict, Tuple, Any, Optional, Union
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import numpy as np

from ...utils.optional_dependencies import missing_dependency_message
from .._detection_scoring import match_boxes, pairwise_iou, sampled_ap

try:
    from sklearn.metrics import average_precision_score  # noqa: F401
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    warnings.warn(
        missing_dependency_message("部分目标检测高级指标", "scikit-learn")
    )

logger = logging.getLogger(__name__)

@dataclass
class DetectionResult:
    """检测结果数据类"""
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    image_id: Optional[str] = None

@dataclass
class GroundTruthBox:
    """真实标注框数据类"""
    bbox: List[float]  # [x1, y1, x2, y2]
    class_id: int
    class_name: str
    image_id: Optional[str] = None
    difficult: bool = False  # 是否为困难样本

class ObjectDetectionMetrics:
    """目标检测评估指标
    
    提供完整的目标检测评估功能，包括IoU、AP、mAP等指标计算
    """
    
    def __init__(
        self,
        iou_thresholds: Union[float, List[float]] = 0.5,
        confidence_threshold: float = 0.0,
        max_detections: int = 100,
        area_ranges: Optional[Dict[str, Tuple[float, float]]] = None
    ):
        """初始化目标检测指标计算器
        
        Args:
            iou_thresholds: IoU阈值，可以是单个值或列表
            confidence_threshold: 置信度阈值
            max_detections: 最大检测数量
            area_ranges: 不同尺度的面积范围
        """
        if isinstance(iou_thresholds, (int, float)):
            self.iou_thresholds = [float(iou_thresholds)]
        else:
            self.iou_thresholds = list(iou_thresholds)
        
        self.confidence_threshold = confidence_threshold
        self.max_detections = max_detections
        
        # 默认面积范围（COCO标准）
        self.area_ranges = area_ranges or {
            "all": (0, float('inf')),
            "small": (0, 32**2),
            "medium": (32**2, 96**2),
            "large": (96**2, float('inf'))
        }
        
    def calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """计算两个边界框的IoU
        
        Args:
            box1: 第一个边界框 [x1, y1, x2, y2]
            box2: 第二个边界框 [x1, y1, x2, y2]
            
        Returns:
            IoU值
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def calculate_box_area(self, bbox: List[float]) -> float:
        """计算边界框面积"""
        return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    
    def filter_detections_by_confidence(
        self,
        detections: List[DetectionResult]
    ) -> List[DetectionResult]:
        """根据置信度过滤检测结果"""
        filtered = [
            det for det in detections 
            if det.confidence >= self.confidence_threshold
        ]
        
        filtered.sort(key=lambda det: det.confidence, reverse=True)
        per_image = Counter()
        ranked = []
        for det in filtered:
            if per_image[det.image_id] < self.max_detections:
                ranked.append(det)
                per_image[det.image_id] += 1
        return ranked

    @staticmethod
    def _group_indices(boxes):
        groups = defaultdict(list)
        for index, box in enumerate(boxes):
            groups[box.image_id, box.class_id].append(index)
        return groups

    def _matched_indices(self, detections, ground_truths, iou_threshold):
        matched = np.full(len(detections), -1, dtype=int)
        gt_groups = self._group_indices(ground_truths)
        for key, indices in self._group_indices(detections).items():
            gt_indices = gt_groups[key]
            if not gt_indices:
                continue
            ious = pairwise_iou(
                [detections[i].bbox for i in indices], [ground_truths[i].bbox for i in gt_indices]
            )
            difficult = [ground_truths[i].difficult for i in gt_indices]
            local = match_boxes(ious, iou_threshold, ignored=difficult, reusable=difficult)
            for index, target in zip(indices, local):
                if target >= 0:
                    matched[index] = gt_indices[target]
        return matched

    def match_detections_to_ground_truth(
        self,
        detections: List[DetectionResult],
        ground_truths: List[GroundTruthBox],
        iou_threshold: float
    ) -> Tuple[List[bool], List[bool]]:
        """Match confidence-ranked detections and mark scored matches on both sides."""
        indices = self._matched_indices(detections, ground_truths, iou_threshold)
        tp_flags = [bool(i >= 0 and not ground_truths[i].difficult) for i in indices]
        gt_matched = [False] * len(ground_truths)
        for i, hit in zip(indices, tp_flags):
            if hit:
                gt_matched[i] = True
        return tp_flags, gt_matched

    def calculate_precision_recall_curve(
        self,
        detections: List[DetectionResult],
        ground_truths: List[GroundTruthBox],
        iou_threshold: float,
        class_id: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """计算精确率-召回率曲线
        
        Args:
            detections: 检测结果列表
            ground_truths: 真实标注列表
            iou_threshold: IoU阈值
            class_id: 类别ID（如果指定，只计算该类别）
            
        Returns:
            (precision, recall, confidence): 精确率、召回率、置信度数组
        """
        # 过滤特定类别
        if class_id is not None:
            detections = [det for det in detections if det.class_id == class_id]
            ground_truths = [gt for gt in ground_truths if gt.class_id == class_id]
        
        # 过滤置信度并排序
        detections = self.filter_detections_by_confidence(detections)
        
        # 计算总的GT数量（排除困难样本）
        total_gt = sum(1 for gt in ground_truths if not gt.difficult)
        
        if total_gt == 0:
            return np.array([1.0]), np.array([0.0]), np.array([1.0])
        
        indices = self._matched_indices(detections, ground_truths, iou_threshold)
        scored = [(det, index >= 0) for det, index in zip(detections, indices)
                  if index < 0 or not ground_truths[index].difficult]
        detections = [det for det, _ in scored]
        tp_cumsum = np.cumsum([hit for _, hit in scored])
        precision = tp_cumsum / np.arange(1, len(scored) + 1)
        recall = tp_cumsum / total_gt

        # 添加起始点
        precision = np.concatenate([[1.0], precision])
        recall = np.concatenate([[0.0], recall])
        confidence = np.array([det.confidence for det in detections])
        confidence = np.concatenate([[1.0], confidence])
        
        return precision, recall, confidence
    
    def calculate_ap(
        self,
        detections: List[DetectionResult],
        ground_truths: List[GroundTruthBox],
        iou_threshold: float = 0.5,
        class_id: Optional[int] = None,
        interpolation: str = "11point"
    ) -> Dict[str, float]:
        """计算平均精度(AP)
        
        Args:
            detections: 检测结果列表
            ground_truths: 真实标注列表
            iou_threshold: IoU阈值
            class_id: 类别ID
            interpolation: 插值方法 ('11point', 'all')
            
        Returns:
            AP结果字典
        """
        try:
            precision, recall, confidence = self.calculate_precision_recall_curve(
                detections, ground_truths, iou_threshold, class_id
            )
            
            if interpolation == "11point":
                ap = sampled_ap(precision[1:], recall[1:])
            else:
                # 所有召回率变化点的插值积分
                # 单调递减插值
                for i in range(len(precision) - 2, -1, -1):
                    precision[i] = max(precision[i], precision[i + 1])
                
                # 计算面积
                indices = np.where(recall[1:] != recall[:-1])[0]
                ap = np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])
            
            return {
                "ap": float(ap),
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "confidence": confidence.tolist(),
                "iou_threshold": iou_threshold,
                "interpolation": interpolation
            }
            
        except Exception as e:
            logger.error(f"AP计算失败: {e}")
            return {"ap": 0.0}
    
    def calculate_map(
        self,
        predictions: Dict[str, List[DetectionResult]],
        ground_truths: Dict[str, List[GroundTruthBox]],
        class_names: Optional[List[str]] = None,
        iou_thresholds: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """计算平均AP(mAP)
        
        Args:
            predictions: 预测结果字典 {image_id: [DetectionResult, ...]}
            ground_truths: 真实标注字典 {image_id: [GroundTruthBox, ...]}
            class_names: 类别名称列表
            iou_thresholds: IoU阈值列表
            
        Returns:
            mAP结果字典
        """
        if iou_thresholds is None:
            iou_thresholds = self.iou_thresholds
        
        try:
            all_detections = [replace(det, image_id=image_id)
                              for image_id, boxes in predictions.items() for det in boxes]
            all_ground_truths = [replace(gt, image_id=image_id)
                                 for image_id, boxes in ground_truths.items() for gt in boxes]
            all_classes = sorted({gt.class_id for gt in all_ground_truths if not gt.difficult})

            # 计算每个类别在每个IoU阈值下的AP
            results = {
                "class_ap": {},
                "iou_ap": {},
                "overall_map": 0.0,
                "class_names": class_names or [f"class_{i}" for i in all_classes],
                "iou_thresholds": iou_thresholds
            }
            
            all_aps = []
            
            for iou_threshold in iou_thresholds:
                iou_aps = []
                
                for class_id in all_classes:
                    ap_result = self.calculate_ap(
                        all_detections,
                        all_ground_truths,
                        iou_threshold,
                        class_id
                    )
                    
                    ap_value = ap_result["ap"]
                    iou_aps.append(ap_value)
                    
                    # 存储类别AP
                    if class_id not in results["class_ap"]:
                        results["class_ap"][class_id] = []
                    results["class_ap"][class_id].append(ap_value)
                
                # 存储IoU阈值下的mAP
                iou_map = np.mean(iou_aps) if iou_aps else 0.0
                results["iou_ap"][iou_threshold] = iou_map
                all_aps.extend(iou_aps)
            
            # 计算总体mAP
            results["overall_map"] = np.mean(all_aps) if all_aps else 0.0
            
            # 计算每个类别的平均AP（跨所有IoU阈值）
            for class_id in all_classes:
                class_aps = results["class_ap"][class_id]
                results["class_ap"][class_id] = {
                    "individual_aps": class_aps,
                    "mean_ap": np.mean(class_aps) if class_aps else 0.0
                }
            
            logger.info(f"mAP计算完成，总体mAP: {results['overall_map']:.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"mAP计算失败: {e}")
            return {"overall_map": 0.0}
    
    def calculate_coco_metrics(
        self,
        predictions: Dict[str, List[DetectionResult]],
        ground_truths: Dict[str, List[GroundTruthBox]]
    ) -> Dict[str, float]:
        """Compute box AP with COCO's 10 IoUs, 101 recall levels and area ignores.

        Annotations carry box area and an optional difficult flag. Repeated hits
        on difficult annotations are ignored. Crowd masks are outside this API.
        """
        thresholds = np.linspace(0.5, 0.95, 10)
        ranges = {"all": (0, float("inf")), **self.area_ranges}
        per_class = defaultdict(list)
        for image_id in sorted(predictions.keys() | ground_truths.keys()):
            pred_groups = defaultdict(list)
            gt_groups = defaultdict(list)
            for det in predictions.get(image_id, []):
                if det.confidence >= self.confidence_threshold:
                    pred_groups[det.class_id].append(det)
            for gt in ground_truths.get(image_id, []):
                gt_groups[gt.class_id].append(gt)
            for label in pred_groups.keys() | gt_groups.keys():
                ranked = sorted(pred_groups[label], key=lambda det: det.confidence, reverse=True)
                boxes = ranked[:self.max_detections]
                targets = gt_groups[label]
                per_class[label].append((
                    np.array([det.confidence for det in boxes], dtype=float),
                    np.array([self.calculate_box_area(det.bbox) for det in boxes]),
                    np.array([self.calculate_box_area(gt.bbox) for gt in targets]),
                    np.array([gt.difficult for gt in targets], dtype=bool),
                    pairwise_iou([det.bbox for det in boxes], [gt.bbox for gt in targets]),
                ))

        result = {"map": 0.0, "map_50": 0.0, "map_75": 0.0}
        for name, (minimum, maximum) in ranges.items():
            category_aps = []
            for images in per_class.values():
                scores, hits, evaluated = [], [], []
                support = 0
                for confidence, pred_area, gt_area, difficult, ious in images:
                    ignored = difficult | (gt_area < minimum) | (gt_area > maximum)
                    support += int((~ignored).sum())
                    scores.append(confidence)
                    matches = np.array([
                        match_boxes(ious, t, ignored=ignored, reusable=difficult) for t in thresholds
                    ])
                    # Index -1 selects the final sentinel for an unmatched prediction.
                    scored_hits = np.append(~ignored, False)[matches]
                    in_area = (pred_area >= minimum) & (pred_area <= maximum)
                    hits.append(scored_hits)
                    evaluated.append(scored_hits | ((matches < 0) & in_area))
                if support:
                    order = np.argsort(-np.concatenate(scores), kind="stable")
                    ranked_hits = np.concatenate(hits, axis=1)[:, order]
                    ranked_scored = np.concatenate(evaluated, axis=1)[:, order]
                    aps = []
                    for hit_row, scored_row in zip(ranked_hits, ranked_scored):
                        tp = np.cumsum(hit_row[scored_row])
                        aps.append(sampled_ap(tp / np.arange(1, len(tp) + 1), tp / support, 101))
                    category_aps.append(aps)
            if category_aps:
                mean_ap = np.mean(category_aps, axis=0)
                if name == "all":
                    result.update(map=float(mean_ap.mean()), map_50=float(mean_ap[0]),
                                  map_75=float(mean_ap[5]))
                else:
                    result[f"map_{name}"] = float(mean_ap.mean())
        return result
