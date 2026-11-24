#!/usr/bin/env python3
"""Replay final VQA with frozen E6 Oracle or E8 target-order evidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from florence_forge.core.config import ModelConfig
from florence_forge.core.model import Florence2MultiTaskModel
from florence_forge.evaluation.agentic_gqa_benchmark import ModelTaskAdapter
from florence_forge.evaluation.gqa_answer_replay import replay_gqa_final_answers
from florence_forge.evaluation.gqa_cost_instrumentation import GenerationCostTracker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--source-shard", type=Path, required=True, help="Frozen baseline replay shard")
    parser.add_argument("--oracle-evidence", type=Path, required=True)
    parser.add_argument(
        "--evidence-mode", choices=("oracle_full", "oracle_target_order"),
        default="oracle_full",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--backend-name", default="paligemma")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-sampling-interval", type=float, default=0.01)
    args = parser.parse_args()
    if args.memory_sampling_interval <= 0:
        raise ValueError("memory-sampling-interval must be positive")

    model = Florence2MultiTaskModel(ModelConfig(
        model_name=str(args.model.expanduser().resolve()),
        backend_name=args.backend_name,
        device=args.device,
        use_lora=False,
    ))
    model.load()
    tracker = GenerationCostTracker(
        ModelTaskAdapter(model),
        memory_sampling_interval_seconds=args.memory_sampling_interval,
    )
    result = replay_gqa_final_answers(
        tracker,
        args.data,
        args.source_shard,
        args.output,
        image_root=args.image_root,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        seed=args.seed,
        oracle_evidence_path=args.oracle_evidence,
        evidence_mode=args.evidence_mode,
    )
    metrics = result["interface_metrics"]
    candidate = metrics[f"candidate_{args.evidence_mode}"]
    print(
        f"Completed {args.evidence_mode} replay: EM={candidate['exact_match']:.4f}, "
        f"format={candidate['format_valid_count']}/{candidate['sample_count']}, "
        f"changed={metrics['changed_prediction_count']}"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
