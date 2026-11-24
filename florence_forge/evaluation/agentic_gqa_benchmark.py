"""Reproducible GQA runner for direct, fixed-pipeline, and agentic inference.

This is an experiment harness, not a claim of semantic self-verification. The
orchestrator supports same-action and corrective recovery; fixed and agentic
pipelines share an explicit model-call budget including fault recovery.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .gqa_answer_interface import build_gqa_answer_prompt
from .gqa_dataset import GQAExample, load_gqa_examples, normalize_gqa_answer

SUPPORTED_GQA_MODES = ("direct", "fixed_pipeline", "agentic")
SUPPORTED_RECOVERY_STRATEGIES = ("retry", "corrective")
VQAPredictor = Callable[[Any, Any, str, Optional[str]], Any]


@dataclass(frozen=True)
class GQARunConfig:
    """Configuration shared by all modes in one experiment run."""

    modes: Sequence[str] = ("direct",)
    max_samples: Optional[int] = None
    seed: int = 0
    max_model_calls: int = 4
    max_new_tokens: int = 32
    num_beams: int = 3
    bootstrap_samples: int = 2000
    confidence_level: float = 0.95
    bootstrap_seed: int = 0
    max_retries: int = 0
    recovery_strategies: Sequence[str] = ("retry",)
    fault_rate: float = 0.0
    fault_type: str = "error"
    fault_seed: int = 0
    fault_tools: Sequence[str] = ()
    fault_first_attempt_only: bool = True

    def validate(self) -> None:
        unknown = sorted(set(self.modes) - set(SUPPORTED_GQA_MODES))
        if unknown:
            raise ValueError(
                f"Unsupported GQA modes/ablations: {unknown}. "
                f"Implemented modes: {list(SUPPORTED_GQA_MODES)}. "
                "State and semantic-verification ablations are not implemented "
                "and cannot be selected under another name."
            )
        if not self.modes:
            raise ValueError("At least one GQA mode is required")
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("GQA modes must not contain duplicates")
        unknown_recovery = sorted(
            set(self.recovery_strategies) - set(SUPPORTED_RECOVERY_STRATEGIES)
        )
        if unknown_recovery or not self.recovery_strategies:
            raise ValueError(
                f"recovery_strategies must be non-empty and selected from "
                f"{SUPPORTED_RECOVERY_STRATEGIES}; unknown={unknown_recovery}"
            )
        if len(set(self.recovery_strategies)) != len(self.recovery_strategies):
            raise ValueError("recovery_strategies must not contain duplicates")
        if self.max_model_calls < 1:
            raise ValueError("max_model_calls must be at least 1")
        if "fixed_pipeline" in self.modes and self.max_model_calls < 3:
            raise ValueError("fixed_pipeline requires max_model_calls >= 3")
        if "agentic" in self.modes and self.max_model_calls < 2:
            raise ValueError("agentic requires max_model_calls >= 2")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if set(self.modes) & {"fixed_pipeline", "agentic"}:
            if self.max_model_calls < self.max_retries + 2:
                raise ValueError(
                    "Pipeline modes require max_model_calls >= max_retries + 2 "
                    "to preserve one tool step and the final VQA call"
                )
        if self.max_new_tokens < 1 or self.num_beams < 1:
            raise ValueError("max_new_tokens and num_beams must be positive")
        if self.bootstrap_samples < 1:
            raise ValueError("bootstrap_samples must be positive")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be between 0 and 1")
        from .gqa_fault_injection import SUPPORTED_FAULT_TYPES

        if not 0.0 <= self.fault_rate <= 1.0:
            raise ValueError("fault_rate must be between 0 and 1")
        if self.fault_type not in SUPPORTED_FAULT_TYPES:
            raise ValueError(f"fault_type must be one of {SUPPORTED_FAULT_TYPES}")


class ModelTaskAdapter:
    """Route native tools and VQA through backend-specific task prompts.

    ``Florence2MultiTaskModel.predict_task`` only accepts Florence task-registry
    entries. Generic HF/PaliGemma prompts (including VQA) live on the VLM backend,
    so supported tasks use ``model.generate`` directly. Unsupported native tools
    retain the historical Florence fallback; unsupported VQA fails explicitly.
    """

    def __init__(self, model: Any):
        self.model = model

    @property
    def requires_detection_query(self) -> bool:
        backend = getattr(self.model, "_backend", None)
        return getattr(backend, "BACKEND_NAME", "") == "paligemma"

    def supports_task(self, task_name: str) -> bool:
        backend = getattr(self.model, "_backend", None)
        if backend is None or not hasattr(backend, "supports_task"):
            return False
        return bool(backend.supports_task(task_name))

    def predict_task(
        self,
        images: Any,
        task_name: str,
        text_input: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        if self.supports_task(task_name):
            prompt = self.model._backend.get_task_prompt(task_name)
            return self.model.generate(
                images=images,
                task_prompt=prompt,
                text_input=text_input,
                **kwargs,
            )
        if task_name == "VQA":
            raise ValueError(
                f"Backend {type(getattr(self.model, '_backend', None)).__name__} "
                "does not declare VQA support; use a VQA-capable backend/checkpoint"
            )
        return self.model.predict_task(
            images=images,
            task_name=task_name,
            text_input=text_input,
            **kwargs,
        )


def extract_gqa_detection_query(question: str) -> str:
    """Extract a short object query without using GQA semantic annotations.

    This deliberately small heuristic is only an input adapter for query-based
    detection checkpoints. It is not a semantic parser; ``object`` is the safe
    fallback when no supported question pattern applies.
    """
    import re

    text = re.sub(r"\s+", " ", str(question or "").strip().lower())
    if re.search(r"\bwho\b", text):
        return "person"

    count = re.search(
        r"\bhow many\s+([a-z][a-z -]{0,40}?)(?=\s+(?:are|is|do|does|can|in|on|at|under|near|inside)\b|[?.!,]|$)",
        text,
    )
    if count:
        return count.group(1).strip(" -")

    relations = (
        r"in front of|to the left of|to the right of|next to|close to|"
        r"on top of|at the bottom of|at the top of|behind|beneath|below|"
        r"above|under|inside|outside|near|beside|against|between|around|"
        r"within|along|across|through|with|without|from|into|onto|upon|"
        r"off|by|of|on|in|at"
    )
    trailing = re.search(
        rf"\b(?:{relations})\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z -]{{0,40}}?)\s*[?.!]*$",
        text,
    )
    if trailing:
        candidate = trailing.group(1).strip(" -")
        # Do not swallow a second clause when a relation is not sentence-final.
        if not re.search(rf"\b(?:is|are|{relations})\b", candidate):
            return candidate

    copular = re.search(
        rf"\b(?:is|are)\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z -]{{0,40}}?)(?=\s+(?:{relations})\b|[?.!,]|$)",
        text,
    )
    if copular:
        candidate = copular.group(1).strip(" -")
        if candidate not in {"there", "here"}:
            return candidate
    return "object"


def default_gqa_vqa_predict(
    backend: Any,
    image: Any,
    question: str,
    context: Optional[str],
    *,
    max_new_tokens: int = 32,
    num_beams: int = 3,
    answer_interface: str = "current",
    question_metadata: Optional[Mapping[str, Any]] = None,
) -> str:
    """Call VQA with optional answer-only constraints, never gold annotations."""
    prompt, _ = build_gqa_answer_prompt(
        question,
        context,
        answer_interface=answer_interface,
        question_metadata=question_metadata,
    )
    output = backend.predict_task(
        images=image,
        task_name="VQA",
        text_input=prompt,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
    )
    if isinstance(output, list):
        output = output[0] if output else ""
    if isinstance(output, Mapping):
        output = output.get("answer") or output.get("generated_text") or output.get("text") or ""
    return str(output).strip()


def _supports_vqa(backend: Any) -> bool:
    supports = getattr(backend, "supports_task", None)
    if callable(supports):
        return bool(supports("VQA"))
    # Lightweight external backends can expose only predict_task; their custom
    # predictor is the explicit capability declaration.
    return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_version() -> Dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _package_versions() -> Dict[str, Optional[str]]:
    versions = {}
    for package in ("florence-forge", "torch", "transformers", "Pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _percentile(values: Sequence[float], percentile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def _new_orchestrator(backend: Any, config: Any) -> Any:
    from florence_forge.agentic.agentic_orchestrator import AgenticOrchestrator

    return AgenticOrchestrator(backend, config)


def _run_pipeline(
    backend: Any,
    image: Any,
    example: GQAExample,
    mode: str,
    recovery_strategy: str,
    run_config: GQARunConfig,
    orchestrator_factory: Callable[[Any, Any], Any],
) -> Dict[str, Any]:
    from florence_forge.agentic.agentic_orchestrator import (
        OrchestratorConfig,
        SubTask,
    )

    config = OrchestratorConfig(
        # Reserve one final VQA call and cap retries as well as plan length.
        max_steps=(run_config.max_model_calls - 1) // (run_config.max_retries + 1),
        max_retries=run_config.max_retries,
        recovery_strategy=recovery_strategy,
        emit_transcript=True,
    )
    orchestrator = orchestrator_factory(backend, config)
    plan = None
    if mode == "fixed_pipeline":
        plan = [
            SubTask(index=0, goal="Detect all objects", intent="detect"),
            SubTask(index=1, goal="Describe the scene", intent="describe"),
        ]
    if getattr(backend, "requires_detection_query", False):
        # Query-conditioned checkpoints need an object phrase, whereas native
        # Florence OD intentionally keeps its bare task prompt. Apply the same
        # rule to fixed and decomposed plans, without reading oracle annotations.
        if plan is None:
            plan = orchestrator.decompose(example.question).sub_tasks
        detection_query = extract_gqa_detection_query(example.question)
        for sub_task in plan:
            if sub_task.intent in {"detect", "open_detect"} and not sub_task.text_input:
                sub_task.text_input = detection_query
    result = orchestrator.run(image=image, goal=example.question, plan=plan)
    # Final VQA needs observations themselves, not compact bookkeeping such as
    # "2 descriptions" or "1 pending issues".
    context = result.state.evidence_summary()
    return {
        "context": context,
        "result": result.to_dict(),
        "orchestrator_success": result.success,
        "tool_calls": sum(step.attempts for step in result.steps),
        "retries": sum(max(0, step.attempts - 1) for step in result.steps),
    }


def _metrics(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def aggregate(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        completed = [row for row in subset if not row.get("error")]
        correct = sum(bool(row.get("correct")) for row in completed)
        successful = sum(bool(row.get("prediction")) for row in completed)
        latencies = [float(row["latency_seconds"]) for row in subset]
        calls = [int(row["model_calls"]) for row in subset]
        injected = sum(row["fault_recovery"]["fault_injection_count"] for row in subset)
        recovered = sum(row["fault_recovery"]["recovered_fault_count"] for row in subset)
        return {
            "sample_count": len(subset),
            "success_count": successful,
            "failure_count": len(subset) - successful,
            "completed_count": len(completed),
            "execution_error_count": len(subset) - len(completed),
            "correct_count": correct,
            "incorrect_answer_count": len(completed) - correct,
            "empty_prediction_count": sum(not row.get("prediction") for row in completed),
            # Execution errors remain in the primary EM denominator; they are
            # also reported separately instead of silently shrinking the dataset.
            "exact_match": correct / len(subset) if subset else None,
            "exact_match_completed": correct / len(completed) if completed else None,
            "latency_seconds": {
                "mean": sum(latencies) / len(latencies) if latencies else None,
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
            },
            "model_calls_mean": sum(calls) / len(calls) if calls else None,
            "retries_total": sum(int(row["retries"]) for row in subset),
            "fault_recovery": {
                "fault_injection_count": injected,
                "recovered_fault_count": recovered,
                "unrecovered_fault_count": injected - recovered,
                "recovery_rate": recovered / injected if injected else None,
                "recovery_semantics": "verified after a later attempt of the same orchestrator step",
            },
        }

    return {
        "overall": aggregate(records),
        "by_difficulty": {
            label: aggregate([row for row in records if row["difficulty"] == label])
            for label in ("1", "2", "3+", "unknown")
        },
    }


def run_gqa_benchmark(
    backend: Any,
    data_path: str | Path,
    output_dir: str | Path,
    *,
    image_root: str | Path | None = None,
    config: Optional[GQARunConfig] = None,
    vqa_predict_fn: Optional[VQAPredictor] = None,
    orchestrator_factory: Optional[Callable[[Any, Any], Any]] = None,
) -> Dict[str, Any]:
    """Run selected modes and write predictions, metrics, and a run manifest.

    A sample failure is serialized and does not abort later samples/modes. Empty
    predictions are completed but incorrect answers; exceptions are reported
    separately in ``execution_error_count``.
    """
    run_config = config or GQARunConfig()
    run_config.validate()
    if vqa_predict_fn is None:
        vqa_predict_fn = partial(
            default_gqa_vqa_predict,
            max_new_tokens=run_config.max_new_tokens,
            num_beams=run_config.num_beams,
        )
        if not _supports_vqa(backend):
            raise ValueError(
                "The selected backend does not support VQA. Choose a VQA-capable "
                "backend or pass an explicit vqa_predict_fn; captions are not a substitute."
            )
    orchestrator_factory = orchestrator_factory or _new_orchestrator

    source = Path(data_path).expanduser().resolve()
    examples = load_gqa_examples(
        source,
        image_root=image_root,
        max_samples=run_config.max_samples,
        seed=run_config.seed,
    )
    if not examples:
        raise ValueError("GQA dataset contains no questions")

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    predictions_path = output / "predictions.jsonl"
    records: List[Dict[str, Any]] = []
    from .gqa_fault_injection import (
        FaultInjectionBackend,
        annotate_fault_recovery,
        summarize_fault_recovery,
    )

    multiple_strategies = len(run_config.recovery_strategies) > 1
    variants = []
    for mode in run_config.modes:
        strategies = run_config.recovery_strategies if mode != "direct" else ("none",)
        for recovery_strategy in strategies:
            comparison_mode = (
                f"{mode}:{recovery_strategy}"
                if mode != "direct" and multiple_strategies
                else mode
            )
            variants.append((mode, recovery_strategy, comparison_mode))

    with predictions_path.open("w", encoding="utf-8") as prediction_file:
        for mode, recovery_strategy, comparison_mode in variants:
            for example in examples:
                started = time.perf_counter()
                prediction = ""
                error = None
                result: Dict[str, Any] = {}
                context = None
                retries = 0
                orchestrator_success = None
                answer_attempted = False
                fault_events: List[Dict[str, Any]] = []
                sample_backend = FaultInjectionBackend(
                    backend,
                    question_id=example.question_id,
                    fault_rate=run_config.fault_rate if mode != "direct" else 0.0,
                    fault_type=run_config.fault_type,
                    seed=run_config.fault_seed,
                    tools=run_config.fault_tools,
                    first_attempt_only=run_config.fault_first_attempt_only,
                )
                try:
                    from PIL import Image

                    with Image.open(example.image_path) as opened:
                        image = opened.convert("RGB")
                        if mode != "direct":
                            pipeline = _run_pipeline(
                                sample_backend,
                                image,
                                example,
                                mode,
                                recovery_strategy,
                                run_config,
                                orchestrator_factory,
                            )
                            context = pipeline["context"]
                            result = pipeline["result"]
                            orchestrator_success = pipeline["orchestrator_success"]
                            retries = pipeline["retries"]
                            fault_events = annotate_fault_recovery(
                                result["steps"], sample_backend.call_log
                            )
                        answer_attempted = True
                        prediction = str(
                            vqa_predict_fn(sample_backend, image, example.question, context)
                            or ""
                        ).strip()
                except Exception as exc:  # isolate sample failures by design
                    error = f"{type(exc).__name__}: {exc}"

                tool_calls = sum(
                    call["task_name"] != "VQA" for call in sample_backend.call_log
                )
                fault_recovery = summarize_fault_recovery(fault_events)
                model_calls = tool_calls + int(answer_attempted)
                normalized_prediction = normalize_gqa_answer(prediction)
                normalized_gold = normalize_gqa_answer(example.answer)
                row = {
                    "question_id": example.question_id,
                    "image_id": example.image_id,
                    "question": example.question,
                    "gold": example.answer,
                    "prediction": prediction,
                    "normalized_gold": normalized_gold,
                    "normalized_prediction": normalized_prediction,
                    "correct": (
                        error is None
                        and bool(normalized_prediction)
                        and normalized_prediction == normalized_gold
                    ),
                    "mode": mode,
                    "recovery_strategy": recovery_strategy,
                    "comparison_mode": comparison_mode,
                    "difficulty": example.difficulty,
                    "structured_steps": example.structured_steps,
                    "result": result,
                    "trajectory": result.get("steps", []),
                    "transcript": result.get("transcript", ""),
                    "orchestrator_success": orchestrator_success,
                    "fault_injections": fault_events,
                    "fault_recovery": fault_recovery,
                    "error": error,
                    "latency_seconds": time.perf_counter() - started,
                    "tool_calls": tool_calls,
                    "model_calls": model_calls,
                    "retries": retries,
                }
                records.append(row)
                prediction_file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                prediction_file.flush()

    comparison_modes = [variant[2] for variant in variants]
    metrics = {
        "primary_metric": "exact_match_normalized_answer",
        "modes": {
            mode: _metrics(
                [row for row in records if row["comparison_mode"] == mode]
            )
            for mode in comparison_modes
        },
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    from .gqa_comparison import write_gqa_comparison

    comparison_output = write_gqa_comparison(
        records,
        output,
        bootstrap_samples=run_config.bootstrap_samples,
        confidence_level=run_config.confidence_level,
        seed=run_config.bootstrap_seed,
    )
    sample_ids = [example.question_id for example in examples]
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            **asdict(run_config),
            "modes": list(run_config.modes),
            "recovery_strategies": list(run_config.recovery_strategies),
            "fault_tools": list(run_config.fault_tools),
            "vqa_predictor": getattr(vqa_predict_fn, "__qualname__", type(vqa_predict_fn).__name__),
            "orchestrator_factory": getattr(
                orchestrator_factory, "__qualname__", type(orchestrator_factory).__name__
            ),
        },
        "data": {
            "path": str(source),
            "sha256": _sha256_file(source),
            "image_root": str(Path(image_root).expanduser().resolve()) if image_root else None,
            "sample_count": len(examples),
            "sample_ids_sha256": _sha256_json(sample_ids),
        },
        "code": _git_version(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": _package_versions(),
        },
        "artifacts": {
            "predictions": predictions_path.name,
            "metrics": metrics_path.name,
            "comparison_json": comparison_output["json_path"].name,
            "comparison_markdown": comparison_output["markdown_path"].name,
        },
        "budget_note": (
            "direct uses one VQA call; fixed_pipeline and agentic use at most "
            "max_model_calls including the final VQA call; max_steps reserves "
            "budget for max_retries and the final answer"
        ),
        "fault_note": (
            "Faults affect tool calls only, never the final VQA. Recovery means "
            "verification passed after a later attempt of the same step; recovery "
            "does not by itself imply corrective action or semantic correctness"
        ),
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "predictions_path": predictions_path,
        "metrics_path": metrics_path,
        "comparison_json_path": comparison_output["json_path"],
        "comparison_markdown_path": comparison_output["markdown_path"],
        "manifest_path": manifest_path,
        "metrics": metrics,
        "comparison": comparison_output["comparison"],
        "manifest": manifest,
    }
