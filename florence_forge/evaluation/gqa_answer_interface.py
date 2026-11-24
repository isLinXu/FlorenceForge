"""Question-type answer prompting and format validation for GQA E7.

The constrained interface uses only question text and structural/choice metadata.
It never reads gold answers. Constraints are prompts plus explicit validation,
not hard constrained decoding or post-hoc semantic answer correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

from .gqa_dataset import normalize_gqa_answer

SUPPORTED_GQA_ANSWER_INTERFACES = ("current", "question_type")
_BINARY_STRUCTURAL_TYPES = frozenset({"verify", "logical", "compare"})


@dataclass(frozen=True)
class GQAAnswerSpec:
    """Allowed answer shape derived without accessing answer annotations."""

    kind: str
    allowed_answers: Tuple[str, ...] = ()


def infer_gqa_answer_spec(
    question: str,
    question_metadata: Optional[Mapping[str, Any]] = None,
) -> GQAAnswerSpec:
    """Infer binary, choice, or open output shape without gold-answer access."""
    metadata = question_metadata or {}
    types = metadata.get("types") or {}
    structural = str(types.get("structural") or "").strip().lower() if isinstance(types, Mapping) else ""
    if structural in _BINARY_STRUCTURAL_TYPES:
        return GQAAnswerSpec(kind="binary", allowed_answers=("yes", "no"))
    if structural == "choose":
        choices = []
        semantic = metadata.get("semantic") or []
        if isinstance(semantic, Sequence) and not isinstance(semantic, (str, bytes)):
            for operation in semantic:
                if not isinstance(operation, Mapping):
                    continue
                name = str(operation.get("operation") or "").lower()
                argument = str(operation.get("argument") or "")
                if name.startswith("choose") and "|" in argument:
                    choices = [part.strip() for part in argument.split("|") if part.strip()]
        if len(choices) < 2 or len({normalize_gqa_answer(choice) for choice in choices}) != len(choices):
            raise ValueError(f"Choose question lacks distinct declared choices: {question!r}")
        return GQAAnswerSpec(kind="choice", allowed_answers=tuple(choices))
    return GQAAnswerSpec(kind="open")


def build_gqa_answer_prompt(
    question: str,
    context: Optional[str],
    *,
    answer_interface: str = "current",
    question_metadata: Optional[Mapping[str, Any]] = None,
) -> tuple[str, GQAAnswerSpec]:
    """Build a VQA prompt and its independently validated answer specification."""
    if answer_interface not in SUPPORTED_GQA_ANSWER_INTERFACES:
        raise ValueError(
            f"Unknown GQA answer interface {answer_interface!r}; "
            f"choose from {SUPPORTED_GQA_ANSWER_INTERFACES}"
        )
    spec = infer_gqa_answer_spec(question, question_metadata)
    if answer_interface == "current":
        prompt = str(question)
        if context:
            prompt = (
                "Answer with one short phrase, not a sentence or explanation.\n"
                f"Question: {question}\nVisual observations:\n{context}\nAnswer:"
            )
        return prompt, spec

    if spec.kind == "binary":
        instruction = "Answer with exactly one allowed answer: yes or no."
    elif spec.kind == "choice":
        instruction = (
            "Answer with exactly one choice copied from this list: "
            + " | ".join(spec.allowed_answers)
            + "."
        )
    else:
        instruction = (
            "Answer with one short phrase of at most four words, "
            "not a sentence or explanation."
        )
    prompt = f"{instruction}\nQuestion: {question}\n"
    if context:
        prompt += f"Visual observations:\n{context}\n"
    prompt += "Answer:"
    return prompt, spec


def validate_gqa_answer_format(prediction: Any, spec: GQAAnswerSpec) -> bool:
    """Validate surface format only; this is not semantic correctness scoring."""
    normalized = normalize_gqa_answer(prediction)
    if spec.kind in {"binary", "choice"}:
        allowed = {normalize_gqa_answer(value) for value in spec.allowed_answers}
        return normalized in allowed
    if not normalized or normalized == "via":
        return False
    return len(normalized.split()) <= 4


def answer_spec_record(spec: GQAAnswerSpec) -> dict[str, Any]:
    """Serialize audit metadata without adding answer-annotation information."""
    return {
        "kind": spec.kind,
        "allowed_answers": list(spec.allowed_answers),
        "constraint_mechanism": "prompt_and_surface_validation",
        "hard_constrained_decoding": False,
        "gold_answer_used": False,
    }
