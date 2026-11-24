"""Held-out intervention evaluation for the model-free GQA E10 protocol."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .gqa_comparison import load_gqa_prediction_records
from .gqa_dataset import normalize_gqa_answer

_BASELINES = ("full_observation", "crop", "combined")
_SINGLE_CONDITIONS = ("I1", "I2", "I3", "D", "R1", "U", "R2")
_DIAGNOSTIC_CONDITIONS = ("I0", "I1", "I2", "I3", "R1", "U")


def _unit_key(unit: Mapping[str, Any]) -> str:
    return f"{unit['question_id']}|{unit['strategy']}"


def _valid_prediction(row: Mapping[str, Any]) -> bool:
    return not row.get("error") and bool(normalize_gqa_answer(row.get("prediction")))


def _group_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    identities: dict[tuple[str, str], tuple[str, str]] = {}
    seen: set[tuple[str, str, str, int]] = set()
    for row in rows:
        question_id = str(row.get("question_id") or "")
        image_id = str(row.get("image_id") or "")
        strategy = str(row.get("strategy") or "")
        condition = str(row.get("condition") or "")
        repeat = row.get("repeat", 0)
        if not question_id or not image_id or strategy not in {"fixed_retry", "agentic_retry"}:
            raise ValueError("Every E10 row requires question, image, and a supported strategy")
        if type(repeat) is not int:
            raise ValueError("E10 repeat must be an integer")
        key = (question_id, strategy)
        identity = (image_id, str(row.get("semantic_stratum") or ""))
        if key in identities and identities[key] != identity:
            raise ValueError(f"Inconsistent image or semantic stratum for {key}")
        identities[key] = identity
        unique = (question_id, strategy, condition, repeat)
        if unique in seen:
            raise ValueError(f"Duplicate E10 condition: {unique}")
        seen.add(unique)
        grouped.setdefault(key, []).append(row)

    units = []
    for key in sorted(grouped):
        question_id, strategy = key
        unit_rows = list(grouped[key])
        by_condition: dict[str, list[Mapping[str, Any]]] = {}
        for row in unit_rows:
            by_condition.setdefault(str(row.get("condition")), []).append(row)
        if set(by_condition) != {"I0", *_SINGLE_CONDITIONS}:
            raise ValueError(f"Unit {key} does not contain the complete frozen condition set")
        if sorted(row.get("repeat") for row in by_condition["I0"]) != [0, 1, 2]:
            raise ValueError(f"Unit {key} requires exactly three I0 repeats")
        for condition in _SINGLE_CONDITIONS:
            if len(by_condition[condition]) != 1 or by_condition[condition][0].get("repeat", 0) != 0:
                raise ValueError(f"Unit {key} requires one {condition} row with repeat=0")
        metadata_fields = ("original_gold", "r1_gold", "r2_gold")
        for field in metadata_fields:
            values = {normalize_gqa_answer(row.get(field)) for row in unit_rows}
            if len(values) != 1 or not next(iter(values)):
                raise ValueError(f"Unit {key} has inconsistent or empty {field}")
        image_id, semantic_stratum = identities[key]
        if not semantic_stratum:
            raise ValueError(f"Unit {key} has no semantic stratum")
        units.append({
            "question_id": question_id,
            "image_id": image_id,
            "strategy": strategy,
            "semantic_stratum": semantic_stratum,
            "rows": unit_rows,
            "by_condition": by_condition,
        })
    if not units:
        raise ValueError("E10 evaluation requires at least one complete unit")
    return units


def build_diagnostic_payload(
    predictions: str | Path | Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Serialize predictor inputs without R2 content, outcome, or D labels."""
    rows = load_gqa_prediction_records(predictions)
    payload = []
    for unit in _group_rows(rows):
        by_condition = unit["by_condition"]
        record = {
            "question_id": unit["question_id"],
            "image_id": unit["image_id"],
            "strategy": unit["strategy"],
            "semantic_stratum": unit["semantic_stratum"],
            "original_gold": normalize_gqa_answer(unit["rows"][0]["original_gold"]),
            "r1_gold": normalize_gqa_answer(unit["rows"][0]["r1_gold"]),
            "conditions": {},
        }
        for condition in _DIAGNOSTIC_CONDITIONS:
            record["conditions"][condition] = [{
                "repeat": row.get("repeat", 0),
                "prediction": row.get("prediction"),
                "error": row.get("error"),
            } for row in sorted(by_condition[condition], key=lambda item: item.get("repeat", 0))]
        encoded = json.dumps(record, ensure_ascii=False, sort_keys=True)
        if "R2" in encoded or "r2_gold" in encoded:
            raise AssertionError("R2 leaked into the diagnostic payload")
        payload.append(record)
    return payload


def _evaluate_units(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    evaluated = []
    for unit in _group_rows(rows):
        by_condition = unit["by_condition"]
        original_rows = sorted(by_condition["I0"], key=lambda row: row["repeat"])
        original_answers = [normalize_gqa_answer(row.get("prediction")) for row in original_rows]
        stable = all(_valid_prediction(row) for row in original_rows) and len(set(original_answers)) == 1
        original = original_answers[0]

        def answer(condition: str) -> str:
            return normalize_gqa_answer(by_condition[condition][0].get("prediction"))

        def valid(condition: str) -> bool:
            return _valid_prediction(by_condition[condition][0])

        full = bool(stable and valid("I1") and answer("I1") != original)
        crop = bool(
            stable and valid("I2") and valid("I3")
            and answer("I2") == original and answer("I3") == original
        )
        combined = full and crop
        original_gold = normalize_gqa_answer(unit["rows"][0]["original_gold"])
        r1_gold = normalize_gqa_answer(unit["rows"][0]["r1_gold"])
        r2_gold = normalize_gqa_answer(unit["rows"][0]["r2_gold"])
        field = bool(
            stable and valid("R1") and valid("U")
            and answer("R1") == r1_gold and answer("U") == original_gold
        )
        outcome = bool(valid("R2") and answer("R2") == r2_gold)
        predictions = {
            "full_observation": full,
            "crop": crop,
            "combined": combined,
            "field": field,
        }
        rescue = predictions["field"] == outcome and all(
            predictions[name] != outcome for name in _BASELINES
        )
        breakage = predictions["field"] != outcome and all(
            predictions[name] == outcome for name in _BASELINES
        )
        evaluated.append({
            key: value for key, value in unit.items() if key not in {"rows", "by_condition"}
        } | {
            "stable": stable,
            "original_prediction": original,
            "original_correct": bool(stable and original == original_gold),
            "deletion_prediction": answer("D"),
            "deletion_error": by_condition["D"][0].get("error"),
            "predictions": predictions,
            "held_out_compliance": outcome,
            "field_only_rescue": rescue,
            "field_only_breakage": breakage,
        })
    return evaluated


def _accuracies(units: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if not units:
        raise ValueError("Cannot compute accuracy on an empty bootstrap replicate")
    names = (*_BASELINES, "field")
    return {
        name: sum(unit["predictions"][name] == unit["held_out_compliance"] for unit in units) / len(units)
        for name in names
    }


def _strongest_baseline(accuracies: Mapping[str, float]) -> str:
    # tuple ordering provides a deterministic, predeclared tie break.
    return max(_BASELINES, key=lambda name: accuracies[name])


def _delta(units: Sequence[Mapping[str, Any]]) -> tuple[float, str, dict[str, float]]:
    accuracies = _accuracies(units)
    strongest = _strongest_baseline(accuracies)
    return accuracies["field"] - accuracies[strongest], strongest, accuracies


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    rank = min(len(ordered), max(1, math.ceil(probability * len(ordered))))
    return ordered[rank - 1]


def _cluster_bootstrap_delta(
    units: Sequence[Mapping[str, Any]], *, samples: int, seed: int, confidence_level: float
) -> dict[str, Any]:
    if samples < 1 or not 0.0 < confidence_level < 1.0:
        raise ValueError("Invalid bootstrap configuration")
    by_image: dict[str, list[Mapping[str, Any]]] = {}
    for unit in units:
        by_image.setdefault(str(unit["image_id"]), []).append(unit)
    images = sorted(by_image)
    rng = random.Random(seed)
    deltas = []
    for _ in range(samples):
        sampled_images = [images[rng.randrange(len(images))] for _ in images]
        replicate = [unit for image in sampled_images for unit in by_image[image]]
        delta, _, _ = _delta(replicate)
        deltas.append(delta)
    tail = (1.0 - confidence_level) / 2.0
    return {
        "lower": _percentile(deltas, tail),
        "upper": _percentile(deltas, 1.0 - tail),
        "method": "paired_cluster_percentile_recomputing_strongest_baseline",
        "cluster": "image_id",
        "samples": samples,
        "seed": seed,
        "confidence_level": confidence_level,
    }


def label_agreement(left: Sequence[str], right: Sequence[str]) -> dict[str, Any]:
    if not left or len(left) != len(right):
        raise ValueError("Agreement inputs must be non-empty and paired")
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    labels = sorted(set(left) | set(right))
    left_counts, right_counts = Counter(left), Counter(right)
    expected = sum(
        left_counts[label] / len(left) * right_counts[label] / len(right)
        for label in labels
    )
    kappa = 1.0 if expected == 1.0 and observed == 1.0 else (
        (observed - expected) / (1.0 - expected) if expected < 1.0 else 0.0
    )
    return {"count": len(left), "exact_agreement": observed, "cohens_kappa": kappa}


def evaluate_e10_predictions(
    predictions: str | Path | Iterable[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    audit_passed: bool,
    human_confirmed_rescues: set[str] | None = None,
) -> dict[str, Any]:
    """Compute the sole primary endpoint and apply frozen E10 gates."""
    rows = load_gqa_prediction_records(predictions)
    units = _evaluate_units(rows)
    delta, strongest, accuracies = _delta(units)
    statistics = config["statistics"]
    interval = _cluster_bootstrap_delta(
        units,
        samples=int(statistics["bootstrap_samples"]),
        seed=int(statistics["bootstrap_seed"]),
        confidence_level=float(statistics["confidence_level"]),
    )
    gates = config["gates"]
    unstable_rate = sum(not unit["stable"] for unit in units) / len(units)
    rescues = [unit for unit in units if unit["field_only_rescue"]]
    breakages = [unit for unit in units if unit["field_only_breakage"]]
    confirmed = set(human_confirmed_rescues or set())
    rescue_keys = {_unit_key(unit) for unit in rescues}
    unknown_confirmations = confirmed - rescue_keys
    if unknown_confirmations:
        raise ValueError(f"Confirmed rescues are not field-only rescues: {sorted(unknown_confirmations)}")
    confirmed_units = [unit for unit in rescues if _unit_key(unit) in confirmed]
    per_strategy = Counter(unit["strategy"] for unit in confirmed_units)
    strata = {unit["semantic_stratum"] for unit in confirmed_units}
    ci_excludes_zero = interval["lower"] > 0.0 or interval["upper"] < 0.0
    checks = {
        "audit_passed": bool(audit_passed),
        "replay_stable": unstable_rate <= float(gates["maximum_unstable_question_strategy_rate"]),
        "minimum_delta": delta >= float(gates["minimum_primary_accuracy_delta"]),
        "ci_excludes_zero": ci_excludes_zero,
        "minimum_confirmed_rescues": len(confirmed_units) >= int(gates["minimum_human_confirmed_discordant_cases_total"]),
        "rescue_per_strategy": all(
            per_strategy[strategy] >= int(gates["minimum_human_confirmed_discordant_cases_per_strategy"])
            for strategy in ("fixed_retry", "agentic_retry")
        ),
        "rescue_semantic_coverage": len(strata) >= int(gates["minimum_semantic_strata_with_discordant_cases"]),
    }
    result = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "evaluation_scope": "synthetic_or_development_only_not_independent_confirmation",
        "sample_count": len(units),
        "question_count": len({unit["question_id"] for unit in units}),
        "image_count": len({unit["image_id"] for unit in units}),
        "accuracies": accuracies,
        "strongest_baseline": strongest,
        "primary_delta": delta,
        "primary_delta_percentage_points": delta * 100.0,
        "primary_delta_ci": interval,
        "unstable_question_strategy_rate": unstable_rate,
        "field_only_rescues": [_unit_key(unit) for unit in rescues],
        "field_only_breakages": [_unit_key(unit) for unit in breakages],
        "human_confirmed_rescues": sorted(confirmed),
        "confirmed_rescues_per_strategy": dict(sorted(per_strategy.items())),
        "confirmed_rescue_semantic_strata": sorted(strata),
        "gate_checks": checks,
        "decision": "conditional_go" if all(checks.values()) else "no_go",
        "interpretation_note": (
            "Conditional Go permits expanded development only. It is not a publication, "
            "deployment, causal-identification, or independent-confirmation claim."
        ),
        "units": units,
    }
    return result


def render_e10_evaluation_markdown(result: Mapping[str, Any]) -> str:
    interval = result["primary_delta_ci"]
    lines = [
        "# GQA E10 Held-Out Intervention Evaluation",
        "",
        f"Protocol: `{result['protocol_id']}`; units: **{result['sample_count']}**; "
        f"questions: **{result['question_count']}**; images: **{result['image_count']}**.",
        "",
        "> Development/offline evaluation only; not independent confirmation or causal identification.",
        "",
        "| Predictor | Held-out accuracy (%) |",
        "| --- | ---: |",
    ]
    for name, accuracy in result["accuracies"].items():
        lines.append(f"| {name} | {accuracy * 100:.3f} |")
    lines.extend([
        "",
        f"Strongest baseline: **{result['strongest_baseline']}**.",
        f"Primary Δ: **{result['primary_delta_percentage_points']:+.3f} pp**, "
        f"95% CI **[{interval['lower'] * 100:+.3f}, {interval['upper'] * 100:+.3f}] pp**.",
        "",
        f"Unstable units: **{result['unstable_question_strategy_rate'] * 100:.3f}%**; "
        f"field-only rescues: **{len(result['field_only_rescues'])}**; "
        f"field-only breakages: **{len(result['field_only_breakages'])}**.",
        "",
        "## Frozen gates",
        "",
        "| Check | Passed |",
        "| --- | :---: |",
    ])
    for name, passed in result["gate_checks"].items():
        lines.append(f"| {name} | {'yes' if passed else 'no'} |")
    lines.extend(["", f"Decision: **{result['decision']}**.", "", result["interpretation_note"], ""])
    return "\n".join(lines)


def write_e10_evaluation(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "comparison.json"
    markdown_path = output / "comparison.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_e10_evaluation_markdown(result), encoding="utf-8")
    return {"json_path": json_path, "markdown_path": markdown_path}
