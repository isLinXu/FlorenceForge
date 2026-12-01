"""GQA controlled evaluation, replay, cost, E10 audit, and R2 faithfulness subpackage."""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = [
    "active_verification",
    "florence2_grounder",
    "rex_omni_grounder",
    "answer_interface",
    "answer_replay",
    "comparison",
    "conditions",
    "cost",
    "cost_instrumentation",
    "dataset",
    "e10_evaluation",
    "e10_raw_evidence",
    "e10_semantics",
    "e9_matrix",
    "faithfulness",
    "fault_injection",
    "oracle_evidence",
    "program_baselines",
    "program_parser",
    "protocol",
    "raw_evidence_v2",
    "semantic_state",
    "target_order",
]


def __getattr__(name: str) -> ModuleType:
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
