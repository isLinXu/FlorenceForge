"""Regression cases for image-local detection matching and published AP values."""

import json

import pytest

from florence_forge.evaluation.advanced_metrics.object_detection_metrics import (
    DetectionResult,
    GroundTruthBox,
    ObjectDetectionMetrics,
)
from florence_forge.evaluation.metrics import get_metric_calculator


BOX = [0, 0, 10, 10]
LOC = "<loc_0><loc_0><loc_10><loc_10>"
VP = f"<ref>cat</ref><box>{LOC}</box>"


def test_category_matching_and_malformed_json_rows():
    calc = get_metric_calculator("OD")
    pred = json.dumps(
        [
            None,
            {"bbox": ["bad"] * 4},
            {"label": "cat", "bbox": BOX},
            {"category": 0, "bbox": BOX},
        ]
    )
    ref = json.dumps(
        {"objects": [{"category": "dog", "bbox": BOX}, {"label": 0, "bbox": BOX}]}
    )
    calc.add_batch([pred, "[]"], [ref, "[]"])
    metrics = calc.compute()
    assert (
        metrics["true_positives"],
        metrics["false_positives"],
        metrics["false_negatives"],
    ) == (1, 1, 1)
    assert metrics["precision"] == metrics["recall"] == metrics["mAP"] == 0.5


@pytest.mark.parametrize(("threshold", "expected"), [(0.5, 0.5), (0.51, 0.0)])
def test_ranked_map_obeys_configured_threshold(threshold, expected):
    calc = get_metric_calculator("OD")
    calc.iou_threshold = threshold
    pred = [
        {"bbox": [20, 20, 30, 30], "score": 0.9},
        {"bbox": [0, 0, 5, 10], "score": 0.4},
    ]
    calc.add_batch([json.dumps(pred)], [json.dumps([{"bbox": BOX}])])
    metrics = calc.compute()
    assert metrics["precision"] == metrics["mAP"] == expected
    assert metrics["recall"] == 2 * expected


def test_region_proposals_accept_unlabelled_locations_without_cross_image_matches():
    calc = get_metric_calculator("REGION_PROPOSAL")
    calc.add_batch(
        [LOC, LOC, ""], [json.dumps([{"category": "cat", "bbox": BOX}]), "", LOC]
    )
    metrics = calc.compute()
    assert metrics["precision"] == metrics["recall"] == 0.5
    assert metrics["mAP"] == pytest.approx(6 / 11)


def test_vp_duplicate_and_source_metrics_reset_together():
    calc = get_metric_calculator("OD_VP")
    calc.add_batch(["cat" + LOC * 2], [VP])
    metrics = calc.compute()
    assert metrics["structured_precision"] == metrics["precision"] == 0.5
    assert metrics["structured_recall"] == metrics["recall"] == 1
    assert metrics["structured_vp_decoder_ratio"] == 1
    calc.reset()
    assert calc.compute() == {}
    calc.add_batch([VP], ["CAT" + LOC])
    metrics = calc.compute()
    assert metrics["structured_precision"] == metrics["structured_recall"] == 1
    assert (
        metrics["structured_vp_decoder_ratio"]
        == metrics["structured_vp_source_florence_native_ratio"]
        == 0
    )
    assert metrics["vp_format_valid_ratio"] == 1


@pytest.mark.parametrize("pred", ["garbage", "", "<box>[[0,0,NaN,4]]</box>"])
def test_vp_unparsed_output_has_zero_format_validity(pred):
    calc = get_metric_calculator("OD_VP")
    calc.add_batch([pred], [VP])
    metrics = calc.compute()
    assert (
        metrics["structured_vp_format_valid_ratio"]
        == metrics["structured_vp_decoder_ratio"]
        == 0
    )
    assert metrics["false_negatives"] == 1


def test_advanced_ap_matches_images_and_excludes_plot_origin():
    metrics = ObjectDetectionMetrics()
    det = DetectionResult(BOX, 1, 0, "cat")
    gt = GroundTruthBox(BOX, 0, "cat")
    result = metrics.calculate_map({"a": [det]}, {"b": [gt]})
    assert result["overall_map"] == 0
    assert det.image_id is None and gt.image_id is None
    assert metrics.calculate_ap([], [gt])["ap"] == 0
    assert (
        metrics.calculate_map({"a": [det], "b": [det]}, {"a": [gt], "b": [gt]})[
            "overall_map"
        ]
        == 1
    )


def test_advanced_pr_applies_image_caps_and_ignores_difficult_hits():
    metric = ObjectDetectionMetrics(max_detections=2)
    far = [90, 90, 100, 100]
    preds = [
        DetectionResult(far, 0.99, 0, "cat", "a"),
        DetectionResult(BOX, 0.8, 0, "cat", "a"),
        DetectionResult(BOX, 0.5, 0, "cat", "b"),
    ]
    refs = [
        GroundTruthBox(BOX, 0, "cat", "a"),
        GroundTruthBox(far, 0, "cat", "a", difficult=True),
        GroundTruthBox(BOX, 0, "cat", "b"),
    ]
    result = metric.calculate_ap(preds, refs)
    assert result["ap"] == 1
    assert result["confidence"] == [1, 0.8, 0.5]
    assert result["recall"] == [0, 0.5, 1]


def test_coco_uses_101_recall_points_for_partial_recall():
    metric = ObjectDetectionMetrics()
    pred = {"a": [DetectionResult(BOX, 1, 0, "cat")]}
    gt = {"a": [GroundTruthBox(BOX, 0, "cat")], "b": [GroundTruthBox(BOX, 0, "cat")]}
    assert metric.calculate_map(pred, gt)["overall_map"] == pytest.approx(6 / 11)
    scores = metric.calculate_coco_metrics(pred, gt)
    assert set(scores) == {"map", "map_50", "map_75", "map_small"}
    assert all(score == pytest.approx(51 / 101) for score in scores.values())


def test_coco_box_metrics_agree_with_pycocotools():
    coco = pytest.importorskip("pycocotools.coco")
    cocoeval = pytest.importorskip("pycocotools.cocoeval")
    images = [{"id": i} for i in (1, 2, 3)]
    # Include an area boundary, a partial match, false positives and equal-score detections.
    targets = {1: [(1, BOX), (1, [0, 0, 32, 32])], 2: [(2, [0, 0, 110, 110])]}
    outputs = {
        1: [(1, BOX, 0.7), (1, BOX, 0.7), (1, [0, 0, 32, 30], 0.6)],
        2: [(2, [0, 0, 105, 100], 0.5)],
        3: [(1, [0, 0, 120, 120], 0.9)],
    }

    def xywh(box):
        x, y, right, bottom = box
        return [x, y, right - x, bottom - y]

    annotations = []
    for image, rows in targets.items():
        for category, box in rows:
            bbox = xywh(box)
            annotations.append(
                dict(
                    id=len(annotations) + 1,
                    image_id=image,
                    category_id=category,
                    bbox=bbox,
                    area=bbox[2] * bbox[3],
                    iscrowd=0,
                )
            )
    gt = coco.COCO()
    gt.dataset = dict(
        info={},
        images=images,
        annotations=annotations,
        categories=[{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
    )
    gt.createIndex()
    dt = gt.loadRes(
        [
            dict(image_id=i, category_id=c, bbox=xywh(b), score=s)
            for i, rows in outputs.items()
            for c, b, s in rows
        ]
    )
    oracle = cocoeval.COCOeval(gt, dt, "bbox")
    oracle.evaluate()
    oracle.accumulate()
    oracle.summarize()

    actual = ObjectDetectionMetrics().calculate_coco_metrics(
        {
            i: [DetectionResult(b, s, c, str(c)) for c, b, s in rows]
            for i, rows in outputs.items()
        },
        {
            i: [GroundTruthBox(b, c, str(c)) for c, b in rows]
            for i, rows in targets.items()
        },
    )
    keys = ["map", "map_50", "map_75", "map_small", "map_medium", "map_large"]
    assert [actual[key] for key in keys] == pytest.approx(oracle.stats[:6])


def test_evaluate_dataset_reports_duplicates_and_unlabelled_region_proposals():
    import torch

    from florence_forge.data.collate import Florence2Collator
    from florence_forge.evaluation.evaluator import MultiTaskEvaluator

    class Dataset:
        processor = backend = None
        collate_fn = Florence2Collator()
        task_indices = {"OD_VP": [0], "REGION_PROPOSAL": [1]}

        def __len__(self):
            return 2

        def __getitem__(self, index):
            return {
                "input_ids": torch.tensor([index + 1]),
                "pixel_values": torch.ones(1),
                "answer": [VP, LOC][index],
                "task_type": ["OD_VP", "REGION_PROPOSAL"][index],
            }

    class Model(torch.nn.Module):
        def generate(self, input_ids, **kwargs):
            return input_ids + 10

        def decode(self, ids, skip_special_tokens=True):
            assert not skip_special_tokens
            return ["cat" + LOC * 2 if row.item() == 11 else LOC for row in ids]

    report = MultiTaskEvaluator(Model(), device="cpu").evaluate_dataset(
        Dataset(), batch_size=2, num_workers=0
    )
    tasks = report["task_metrics"]
    assert tasks["OD_VP"]["metrics"]["structured_precision"] == 0.5
    assert tasks["OD_VP"]["metrics"]["structured_recall"] == 1
    assert tasks["REGION_PROPOSAL"]["metrics"]["mAP"] == 1
