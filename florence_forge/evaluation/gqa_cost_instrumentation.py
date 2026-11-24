"""Optional runtime cost instrumentation for new GQA diagnostic runs.

This module wraps existing adapters without changing frozen model/backend code.
It supports sequential generation only, matching the current GQA evaluator.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping

from .gqa_comparison import load_gqa_prediction_records


class _ProcessRSSSampler:
    """Sample process RSS during a call; this is not device-specific memory."""

    def __init__(self, interval_seconds: float):
        self.interval_seconds = interval_seconds
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _read(self) -> int:
        import psutil

        return int(psutil.Process().memory_info().rss)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_bytes = max(self.peak_bytes, self._read())
            self._stop.wait(self.interval_seconds)
        self.peak_bytes = max(self.peak_bytes, self._read())

    def __enter__(self):
        self.peak_bytes = self._read()
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        self._thread.join()


def _device_type(device: Any) -> str:
    return str(getattr(device, "type", device or "cpu")).split(":", 1)[0]


def _allocated_memory(device_type: str) -> int | None:
    try:
        import torch

        if device_type == "cuda" and torch.cuda.is_available():
            return int(torch.cuda.memory_allocated())
        if device_type == "mps" and hasattr(torch, "mps"):
            return int(torch.mps.current_allocated_memory())
    except (ImportError, RuntimeError, AttributeError):
        pass
    return None


class GenerationCostTracker:
    """Wrap a ModelTaskAdapter-like object and measure each real generation.

    Generated tokens come from the returned token tensor, not retokenized text.
    CUDA uses device peak-memory statistics. Other devices use sampled process
    RSS, explicitly labelled as a different measurement scope.
    """

    def __init__(
        self,
        backend: Any,
        *,
        measure_memory: bool = True,
        memory_sampling_interval_seconds: float = 0.01,
    ):
        self.backend = backend
        self.measure_memory = measure_memory
        self.memory_sampling_interval_seconds = memory_sampling_interval_seconds
        self.events: List[Dict[str, Any]] = []
        model = getattr(backend, "model", None)
        self._internal_backend = getattr(model, "_backend", None)
        if self._internal_backend is None or not callable(getattr(self._internal_backend, "generate", None)):
            raise ValueError("Cost tracking requires an adapter with model._backend.generate")
        self.device_type = _device_type(getattr(self._internal_backend, "device", "cpu"))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.backend, name)

    def _memory_before(self) -> Dict[str, Any]:
        if not self.measure_memory:
            return {"reset_cuda_peak": False}
        if self.device_type == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats()
            return {"reset_cuda_peak": True}
        return {"reset_cuda_peak": False}

    def _memory_after(self, state: Mapping[str, Any], rss_peak: int | None) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "device_memory_allocated_before_bytes": state.get("allocated_before"),
            "device_memory_allocated_after_bytes": _allocated_memory(self.device_type),
        }
        if state.get("reset_cuda_peak"):
            import torch

            result.update({
                "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_memory_scope": "cuda_device",
                "peak_memory_sampling_interval_seconds": None,
            })
        elif rss_peak is not None:
            result.update({
                "peak_memory_bytes": int(rss_peak),
                "peak_memory_scope": "process_rss_sampled",
                "peak_memory_sampling_interval_seconds": self.memory_sampling_interval_seconds,
            })
        else:
            result.update({
                "peak_memory_bytes": None,
                "peak_memory_scope": "unavailable",
                "peak_memory_sampling_interval_seconds": None,
            })
        return result

    def predict_task(
        self,
        images: Any,
        task_name: str,
        text_input: str | None = None,
        **kwargs: Any,
    ) -> Any:
        original_generate = self._internal_backend.generate
        generated_tokens: List[int] = []

        def capturing_generate(*args: Any, **generate_kwargs: Any) -> Any:
            output = original_generate(*args, **generate_kwargs)
            input_ids = generate_kwargs.get("input_ids")
            if input_ids is None and args:
                input_ids = args[0]
            if not hasattr(output, "shape") or len(output.shape) < 2:
                raise RuntimeError("Cost tracker expected a batched token tensor from generate")
            sequence_tokens = int(output.shape[-1])
            architecture = getattr(
                self._internal_backend,
                "_architecture_type",
                getattr(self._internal_backend, "ARCHITECTURE_TYPE", ""),
            )
            if architecture in {"decoder_only", "causal_lm"}:
                if input_ids is None or not hasattr(input_ids, "shape"):
                    raise RuntimeError("Decoder-only cost tracking requires input_ids")
                sequence_tokens = max(0, sequence_tokens - int(input_ids.shape[-1]))
            generated_tokens.append(sequence_tokens * int(output.shape[0]))
            return output

        memory_state = self._memory_before()
        memory_state["allocated_before"] = _allocated_memory(self.device_type)
        started = time.perf_counter()
        error = None
        self._internal_backend.generate = capturing_generate
        sampler = None
        if self.measure_memory and self.device_type != "cuda":
            sampler = _ProcessRSSSampler(self.memory_sampling_interval_seconds)
            sampler.__enter__()
        try:
            return self.backend.predict_task(
                images=images,
                task_name=task_name,
                text_input=text_input,
                **kwargs,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._internal_backend.generate = original_generate
            rss_peak = None
            if sampler is not None:
                sampler.__exit__(None, None, None)
                rss_peak = sampler.peak_bytes
            event = {
                "sequence": len(self.events),
                "task_name": task_name,
                "text_input": text_input,
                "backend_kwargs": {
                    key: value for key, value in kwargs.items() if isinstance(value, (str, int, float, bool, type(None)))
                },
                "generated_tokens_actual": sum(generated_tokens) if generated_tokens else None,
                "generation_calls_observed": len(generated_tokens),
                "latency_seconds": time.perf_counter() - started,
                "error": error,
                **self._memory_after(memory_state, rss_peak),
            }
            self.events.append(event)

    def write_events(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        return output


def attach_cost_events(
    predictions_path: str | Path,
    events_path: str | Path,
    manifest_path: str | Path,
) -> None:
    """Attach chronological generation events to each prediction atomically."""
    predictions = Path(predictions_path)
    rows = load_gqa_prediction_records(predictions)
    events = load_gqa_prediction_records(events_path)
    cursor = 0
    for row in rows:
        expected = int(row.get("model_calls") or 0) - int(
            row.get("fault_recovery", {}).get("fault_injection_count", 0)
        )
        selected = events[cursor:cursor + expected]
        if len(selected) != expected:
            raise ValueError(f"Insufficient cost events for question {row.get('question_id')!r}")
        cursor += expected
        token_values = [event.get("generated_tokens_actual") for event in selected]
        peak_values = [event.get("peak_memory_bytes") for event in selected if event.get("peak_memory_bytes") is not None]
        row["cost_metrics"] = {
            "actual_model_forward_calls": expected,
            "generated_tokens_actual": sum(int(value) for value in token_values) if all(value is not None for value in token_values) else None,
            "peak_memory_bytes": max(peak_values) if peak_values else None,
            "peak_memory_scopes": sorted({str(event.get("peak_memory_scope")) for event in selected}),
            "generation_latency_seconds": sum(float(event.get("latency_seconds") or 0.0) for event in selected),
            "cost_event_sequences": [int(event["sequence"]) for event in selected],
        }
    if cursor != len(events):
        raise ValueError(f"Unused cost events: consumed {cursor}, available {len(events)}")

    predictions.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    manifest = Path(manifest_path)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    value["cost_measurement"] = {
        "schema_version": 1,
        "events": str(Path(events_path).name),
        "generated_tokens": "returned token sequences, excluding decoder-only prompts",
        "peak_memory": "CUDA device peak or sampled process RSS; scope is recorded per event",
        "events_attached": len(events),
    }
    value.setdefault("artifacts", {})["cost_events"] = Path(events_path).name
    manifest.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
