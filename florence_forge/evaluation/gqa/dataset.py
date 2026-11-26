"""Offline GQA question loading, difficulty strata, and answer normalization.

The loader accepts the official question JSON mapping, a JSON list, or JSONL.
It deliberately does not download questions or images. Image paths are resolved
from an explicit root (or from absolute paths already present in the records).
"""

from __future__ import annotations

import json
import random
import re
import string
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

_DIFFICULTY_LABELS = ("1", "2", "3+", "unknown")
_ARTICLES = re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE)
_PUNCTUATION_TABLE = str.maketrans({char: " " for char in string.punctuation})
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class GQAExample:
    """One GQA question with its original annotations and resolved image path."""

    question_id: str
    image_id: str
    question: str
    answer: str
    image_path: Path
    structured_steps: Optional[int]
    difficulty: str
    raw_metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "question_id": self.question_id,
            "image_id": self.image_id,
            "question": self.question,
            "answer": self.answer,
            "image_path": str(self.image_path),
            "structured_steps": self.structured_steps,
            "difficulty": self.difficulty,
            "raw_metadata": self.raw_metadata,
        }


def normalize_gqa_answer(value: Any) -> str:
    """Normalize an answer for Exact Match without modifying the stored gold.

    Normalization is intentionally conservative: lowercase, punctuation to
    spaces, English article removal, and whitespace collapsing. Numeric words
    and synonyms are not rewritten.
    """
    text = str(value if value is not None else "").lower().strip()
    text = text.translate(_PUNCTUATION_TABLE)
    text = _ARTICLES.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def infer_gqa_difficulty(structured_steps: Optional[int]) -> str:
    """Map a grounded program/operation count to a reporting stratum."""
    if structured_steps is None or structured_steps < 1:
        return "unknown"
    if structured_steps == 1:
        return "1"
    if structured_steps == 2:
        return "2"
    return "3+"


def _extract_structured_steps(record: Mapping[str, Any]) -> Optional[int]:
    """Read actual GQA structure annotations, never question word counts."""
    for key in ("operations", "semantic"):
        value = record.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return len(value) if value else None

    program = record.get("program")
    if isinstance(program, str) and program.strip():
        # Functional programs commonly use semicolons or newlines between ops.
        operations = [part for part in re.split(r"[;\n]+", program) if part.strip()]
        return len(operations) if operations else None
    if isinstance(program, Sequence) and not isinstance(program, (str, bytes)):
        return len(program) if program else None
    return None


def _first_value(record: Mapping[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and str(value).strip():
            return value
    return None


def _iter_records(payload: Any) -> Iterable[tuple[Optional[str], Mapping[str, Any]]]:
    if isinstance(payload, Mapping):
        for question_id, record in payload.items():
            if not isinstance(record, Mapping):
                raise ValueError(f"GQA question {question_id!r} must be a JSON object")
            yield str(question_id), record
        return
    if isinstance(payload, list):
        for index, record in enumerate(payload):
            if not isinstance(record, Mapping):
                raise ValueError(f"GQA record at index {index} must be a JSON object")
            yield None, record
        return
    raise ValueError("GQA JSON root must be an object keyed by question ID or a list")


def _load_records(path: Path) -> List[tuple[Optional[str], Mapping[str, Any]]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        records = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid GQA JSONL at line {line_number}: {exc}") from exc
            if not isinstance(record, Mapping):
                raise ValueError(f"GQA JSONL line {line_number} must be an object")
            records.append((None, record))
        return records
    try:
        return list(_iter_records(json.loads(text)))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid GQA JSON in {path}: {exc}") from exc


def _resolve_image_path(image_id: str, record: Mapping[str, Any], image_root: Optional[Path]) -> Path:
    image_value = _first_value(record, ("image_path", "imagePath", "image_file", "imageFile"))
    if image_value is None:
        image_value = _first_value(record, ("image", "imageId", "image_id")) or image_id
    image_path = Path(str(image_value))
    if image_path.suffix == "":
        image_path = image_path.with_suffix(".jpg")
    if not image_path.is_absolute():
        if image_root is None:
            raise ValueError(
                f"Question image {image_path!s} is relative; pass image_root explicitly"
            )
        image_path = image_root / image_path
    return image_path.resolve()


def load_gqa_examples(
    data_path: str | Path,
    *,
    image_root: str | Path | None = None,
    max_samples: Optional[int] = None,
    seed: int = 0,
) -> List[GQAExample]:
    """Load GQA metadata and optionally take a deterministic random subset.

    Sampling uses a local PRNG and never mutates global random state. Selected
    examples retain source order. Missing image files are reported by the runner
    when an example is opened, so metadata inspection remains offline and cheap.
    """
    source = Path(data_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"GQA question file not found: {source}")
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive or None")

    root = Path(image_root).expanduser().resolve() if image_root is not None else None
    records = _load_records(source)
    if max_samples is not None and max_samples < len(records):
        selected = random.Random(seed).sample(range(len(records)), max_samples)
        records = [records[index] for index in sorted(selected)]

    examples: List[GQAExample] = []
    seen_ids = set()
    for position, (mapping_id, record) in enumerate(records):
        question_id = _first_value(record, ("questionId", "question_id", "id")) or mapping_id
        if question_id is None:
            raise ValueError(f"GQA record at position {position} has no question ID")
        question_id = str(question_id)
        if question_id in seen_ids:
            raise ValueError(f"Duplicate GQA question ID: {question_id}")
        seen_ids.add(question_id)

        question = _first_value(record, ("question", "text"))
        # GQA's official short ``answer`` is the EM target; fullAnswer is a
        # fallback for reduced/custom exports that omit the short field.
        answer = _first_value(record, ("answer", "fullAnswer", "full_answer"))
        image_id = _first_value(record, ("imageId", "image_id", "image"))
        if question is None or answer is None or image_id is None:
            raise ValueError(
                f"GQA question {question_id!r} requires question, answer, and image ID"
            )
        steps = _extract_structured_steps(record)
        examples.append(
            GQAExample(
                question_id=question_id,
                image_id=str(image_id),
                question=str(question),
                answer=str(answer),
                image_path=_resolve_image_path(str(image_id), record, root),
                structured_steps=steps,
                difficulty=infer_gqa_difficulty(steps),
                raw_metadata=dict(record),
            )
        )
    return examples


def summarize_gqa_difficulty(examples: Sequence[GQAExample]) -> Dict[str, int]:
    """Return stable counts for all difficulty strata, including empty ones."""
    counts = Counter(example.difficulty for example in examples)
    return {label: counts.get(label, 0) for label in _DIFFICULTY_LABELS}
