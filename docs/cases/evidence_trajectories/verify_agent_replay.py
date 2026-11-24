"""Check the opt-in agent against the previously fixed k=1 trajectory replay.

This reuses already-inspected test data; it is an integration check, not a new
estimate of policy generalization or online inference performance.
"""
import json
from pathlib import Path

from florence_forge.agentic import (
    AdaptiveFlorenceAgent, GroundingEvidencePolicy, ModelRule, TaskModelRouter,
)
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent


def read_lines(name):
    return [json.loads(line) for line in (HERE / name).read_text().splitlines() if line]


class RecordedModel:
    def __init__(self, action):
        self.action = action

    def predict_task(self, images, task_name, text_input=None, **kwargs):
        assert task_name == "CAPTION_TO_PHRASE_GROUNDING"
        record = images["actions"][self.action]
        if record["error"]:
            raise RuntimeError(record["error"])
        return record["raw"]


def main():
    cohort = {r["id"]: r for r in read_lines("cohort.jsonl") if r["split"] == "test"}
    predictions = {r["id"]: r for r in read_lines("predictions.jsonl") if r["split"] == "test"}
    cases = read_lines("test_cases.jsonl")
    assert len(cohort) == len(predictions) == len(cases)
    assert set(cohort) == set(predictions) == {c["id"] for c in cases}
    router = TaskModelRouter({"base": RecordedModel("base"), "adapter": RecordedModel("adapter")},
                             [ModelRule("CAPTION_TO_PHRASE_GROUNDING", "adapter", "traffic light")])
    agent = AdaptiveFlorenceAgent(router, grounding_evidence=GroundingEvidencePolicy("traffic light", "base"))
    totals = {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
    calls = 0
    for case in cases:
        row, record = cohort[case["id"]], predictions[case["id"]]
        assert row["image_sha256"] == record["image_sha256"] == case["image_sha256"]
        result = agent.run(record, "locate the traffic light")
        boxes = result.observations["grounding"]["boxes"]
        score = DetectionMetrics()
        score.add_batch([json.dumps([{"label": "traffic light", "bbox": box} for box in boxes])],
                        [json.dumps([{"label": "traffic light", "bbox": box} for box in row["target_boxes"]])])
        actual = score.compute()
        for key in totals:
            assert actual[key] == case["metrics"]["fixed_k1"][key], (case["id"], key)
            totals[key] += actual[key]
        assert (len(result.calls) == 2) == case["fixed_base_called"], case["id"]
        calls += len(result.calls)
    print(json.dumps({"images": len(cases), "calls": calls, **totals}, sort_keys=True))


if __name__ == "__main__":
    main()
