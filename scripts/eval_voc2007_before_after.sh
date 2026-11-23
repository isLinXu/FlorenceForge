#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-12}"
MAX_SAMPLES_PER_TASK="${MAX_SAMPLES_PER_TASK:-200}"
MODEL_DEVICE_MAP="${MODEL_DEVICE_MAP:-none}"

DATA_PATH="${DATA_PATH:-${PROJECT_ROOT}/data/voc2007_od_val.jsonl}"
BASE_MODEL="${BASE_MODEL:-microsoft/Florence-2-base}"
FINETUNED_MODEL="${FINETUNED_MODEL:-${PROJECT_ROOT}/outputs/voc2007_od_verify/final_model}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/eval/voc2007_before_after}"

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
"${PYTHON_BIN}" - "${BASE_MODEL}" "${FINETUNED_MODEL}" "${DATA_PATH}" "${DEVICE}" \
    "${EVAL_BATCH_SIZE}" "${MAX_SAMPLES_PER_TASK}" "${MODEL_DEVICE_MAP}" "${OUTPUT_DIR}" <<'PY'
import json
import sys
from pathlib import Path

from florence_forge.cli.commands_eval import evaluate_jsonl_pair

base, candidate, data, device, batch_size, limit, device_map, output = sys.argv[1:]
result = evaluate_jsonl_pair(base, candidate, data, device, batch_size=int(batch_size),
                             max_samples_per_task=int(limit), device_map=device_map)
directory = Path(output)
directory.mkdir(parents=True, exist_ok=True)
summary = result["comparison"]
for role, prefix in [("baseline", "base"), ("candidate", "finetuned"), ("comparison", "compare")]:
    path = directory / f"{prefix}_voc2007_val.json"
    if role != "comparison":
        summary[f"{prefix}_result_file"] = str(path)
    path.write_text(json.dumps(result[role], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved {path}")
print("Candidate minus baseline:", summary["delta_finetuned_minus_base"])
PY
