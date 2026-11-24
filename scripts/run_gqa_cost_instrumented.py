#!/usr/bin/env python3
"""Run one GQA split with actual generation-token and memory measurements."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from florence_forge.core.config import ModelConfig
from florence_forge.core.model import Florence2MultiTaskModel
from florence_forge.evaluation.agentic_gqa_benchmark import (
    GQARunConfig,
    ModelTaskAdapter,
    run_gqa_benchmark,
)
from florence_forge.evaluation.gqa_cost_instrumentation import (
    GenerationCostTracker,
    attach_cost_events,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--backend-name", default="paligemma")
    parser.add_argument("--gqa-mode", choices=("direct", "fixed_pipeline", "agentic"), required=True)
    parser.add_argument("--recovery-strategy", choices=("retry", "corrective"), default="retry")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-model-calls", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gqa-max-retries", type=int, default=1)
    parser.add_argument("--fault-rate", type=float, default=0.0)
    parser.add_argument("--fault-type", default="error")
    parser.add_argument("--fault-seed", type=int, default=42)
    parser.add_argument("--fault-tool", action="append")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--memory-sampling-interval", type=float, default=0.01)
    args = parser.parse_args()
    if args.memory_sampling_interval <= 0:
        raise ValueError("memory-sampling-interval must be positive")

    model = Florence2MultiTaskModel(
        ModelConfig(
            model_name=str(args.model.expanduser().resolve()),
            backend_name=args.backend_name,
            device=args.device,
            use_lora=False,
        )
    )
    model.load()
    tracker = GenerationCostTracker(
        ModelTaskAdapter(model),
        memory_sampling_interval_seconds=args.memory_sampling_interval,
    )
    result = run_gqa_benchmark(
        tracker,
        args.data,
        args.output,
        image_root=args.image_root,
        config=GQARunConfig(
            modes=(args.gqa_mode,),
            max_samples=args.max_samples,
            seed=args.seed,
            max_model_calls=args.max_model_calls,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            bootstrap_samples=args.bootstrap_samples,
            confidence_level=args.confidence_level,
            bootstrap_seed=args.bootstrap_seed,
            max_retries=args.gqa_max_retries,
            recovery_strategies=(args.recovery_strategy,),
            fault_rate=args.fault_rate,
            fault_type=args.fault_type,
            fault_seed=args.fault_seed,
            fault_tools=tuple(args.fault_tool or ()),
            fault_first_attempt_only=True,
        ),
    )
    events_path = tracker.write_events(Path(args.output) / "cost_events.jsonl")
    attach_cost_events(result["predictions_path"], events_path, result["manifest_path"])
    print(f"Completed instrumented GQA run: {result['predictions_path']}")
    print(f"Measured generation events: {len(tracker.events)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
