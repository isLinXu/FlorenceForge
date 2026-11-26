"""Deterministic, answer-free GQA question-to-program parser for R1 / E9.

Translates high-precision natural-language GQA question patterns into
executable semantic programs without consulting gold answers, scene graphs,
or Oracle ``semantic`` annotations.  Questions outside the supported template
grammar return ``status="unparseable"`` so hybrid arms (E9-D / E9-F) can route
them explicitly to controlled VLM fallback.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .semantic_state import ATTRIBUTE_LEXICONS

_COLOR_WORDS = ATTRIBUTE_LEXICONS["color"]
_SHAPE_WORDS = ATTRIBUTE_LEXICONS["shape"]
_MATERIAL_WORDS = ATTRIBUTE_LEXICONS["material"]
_POSE_WORDS = ATTRIBUTE_LEXICONS["pose"]
_SIZE_WORDS = ATTRIBUTE_LEXICONS["size"]
_PATTERN_WORDS = ATTRIBUTE_LEXICONS["pattern"]

_ALL_MODIFIER_ATTR: dict[str, str] = {}
for _attr_name, _words in (
    ("color", _COLOR_WORDS),
    ("shape", _SHAPE_WORDS),
    ("material", _MATERIAL_WORDS),
    ("pose", _POSE_WORDS),
    ("size", _SIZE_WORDS),
    ("pattern", _PATTERN_WORDS),
):
    for _w in _words:
        _ALL_MODIFIER_ATTR.setdefault(_w, _attr_name)

_LEADING_ARTICLES = re.compile(r"^(?:the|a|an|this|that|these|those|any|some)\s+", re.I)
_TRAILING_PUNCT = re.compile(r"[?.!\s]+$")


@dataclass(frozen=True)
class ParseResult:
    """Result of parsing one GQA question into an executable semantic program."""

    status: str  # "parsed" | "unparseable"
    program: list[dict[str, Any]] = field(default_factory=list)
    template: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "program": list(self.program),
            "template": self.template,
            "reason": self.reason,
        }


def _clean_phrase(text: str) -> str:
    cleaned = " ".join(text.strip().lower().split())
    cleaned = _TRAILING_PUNCT.sub("", cleaned)
    cleaned = _LEADING_ARTICLES.sub("", cleaned)
    return cleaned.strip()


def _singularize_basic(noun: str) -> str:
    if noun.endswith("ies") and len(noun) > 4:
        return noun[:-3] + "y"
    if noun.endswith("s") and not noun.endswith(("ss", "us", "is")) and len(noun) > 3:
        return noun[:-1]
    return noun


def _emit_select_with_modifiers(
    phrase: str,
    ops: list[dict[str, Any]],
) -> int:
    """Emit a ``select`` + optional ``filter <attr>`` chain and return final op index."""
    cleaned = _clean_phrase(phrase)
    tokens = cleaned.split()
    filters: list[tuple[str, str]] = []

    while len(tokens) >= 2 and tokens[0] in _ALL_MODIFIER_ATTR:
        mod = tokens.pop(0)
        filters.append((_ALL_MODIFIER_ATTR[mod], mod))

    noun = _singularize_basic(" ".join(tokens)) if tokens else cleaned
    idx = len(ops)
    ops.append({"operation": "select", "dependencies": [], "argument": noun})
    for attr_type, attr_val in filters:
        next_idx = len(ops)
        ops.append({
            "operation": f"filter {attr_type}",
            "dependencies": [idx],
            "argument": attr_val,
        })
        idx = next_idx
    return idx


def parse_gqa_question(question: str) -> ParseResult:
    """Parse a natural-language GQA question into an executable semantic program."""
    raw = " ".join(str(question or "").strip().split())
    if not raw:
        return ParseResult(status="unparseable", reason="empty_question")
    q = _TRAILING_PUNCT.sub("", raw.lower()).strip()

    # 1. Conjunction / Disjunction existence: "are there both X and Y" / "either X or Y"
    m = re.match(r"^(?:are there|do you see)\s+both\s+(.+?)\s+and\s+(.+?)(?:\s+in the (?:image|picture|photo))?$", q)
    if m:
        ops: list[dict[str, Any]] = []
        i1 = _emit_select_with_modifiers(m.group(1), ops)
        e1 = len(ops)
        ops.append({"operation": "exist", "dependencies": [i1], "argument": "?"})
        i2 = _emit_select_with_modifiers(m.group(2), ops)
        e2 = len(ops)
        ops.append({"operation": "exist", "dependencies": [i2], "argument": "?"})
        ops.append({"operation": "and", "dependencies": [e1, e2], "argument": ""})
        return ParseResult(status="parsed", program=ops, template="exist_and")

    m = re.match(
        r"^(?:are there|do you see)\s+(?:either\s+)?(.+?)\s+or\s+(.+?)(?:\s+in the (?:image|picture|photo))?$",
        q,
    )
    if m and "left" not in q and "right" not in q and "top" not in q and "bottom" not in q:
        ops = []
        i1 = _emit_select_with_modifiers(m.group(1), ops)
        e1 = len(ops)
        ops.append({"operation": "exist", "dependencies": [i1], "argument": "?"})
        i2 = _emit_select_with_modifiers(m.group(2), ops)
        e2 = len(ops)
        ops.append({"operation": "exist", "dependencies": [i2], "argument": "?"})
        ops.append({"operation": "or", "dependencies": [e1, e2], "argument": ""})
        return ParseResult(status="parsed", program=ops, template="exist_or")

    # 2. Horizontal / vertical position choice: "is X on the left or on the right"
    m = re.match(
        r"^(?:is|are)\s+(.+?)\s+(?:on|to)\s+the\s+(left|right)\s+or\s+(?:(?:on|to)\s+the\s+)?(left|right)$",
        q,
    )
    if m:
        ops = []
        idx = _emit_select_with_modifiers(m.group(1), ops)
        ops.append({
            "operation": "choose hposition",
            "dependencies": [idx],
            "argument": f"{m.group(2)}|{m.group(3)}",
        })
        return ParseResult(status="parsed", program=ops, template="choose_hposition")

    m = re.match(
        r"^(?:is|are)\s+(.+?)\s+(?:at|on)\s+the\s+(top|bottom)\s+or\s+(?:(?:at|on)\s+the\s+)?(top|bottom)$",
        q,
    )
    if m:
        ops = []
        idx = _emit_select_with_modifiers(m.group(1), ops)
        ops.append({
            "operation": "choose vposition",
            "dependencies": [idx],
            "argument": f"{m.group(2)}|{m.group(3)}",
        })
        return ParseResult(status="parsed", program=ops, template="choose_vposition")

    # 3. Same / different attribute: "do X and Y have the same color"
    m = re.match(
        r"^(?:do|are)\s+(.+?)\s+and\s+(.+?)\s+(?:have\s+the\s+|of\s+the\s+)?(same|different)\s+(color|shape|material|size)$",
        q,
    )
    if m:
        ops = []
        i1 = _emit_select_with_modifiers(m.group(1), ops)
        i2 = _emit_select_with_modifiers(m.group(2), ops)
        op = "same" if m.group(3) == "same" else "different"
        ops.append({"operation": f"{op} {m.group(4)}", "dependencies": [i1, i2], "argument": ""})
        return ParseResult(status="parsed", program=ops, template=f"{op}_attr")

    # 4. Attribute query: "what color/shape/material/size is X" / "what is X made of"
    m = re.match(r"^what\s+(color|shape|material|size)\s+(?:is|are)\s+(.+)$", q)
    if m:
        ops = []
        idx = _emit_select_with_modifiers(m.group(2), ops)
        ops.append({"operation": "query", "dependencies": [idx], "argument": m.group(1)})
        return ParseResult(status="parsed", program=ops, template="query_attr")

    m = re.match(r"^what\s+(?:is|are)\s+(.+?)\s+made\s+of$", q)
    if m:
        ops = []
        idx = _emit_select_with_modifiers(m.group(1), ops)
        ops.append({"operation": "query", "dependencies": [idx], "argument": "material"})
        return ParseResult(status="parsed", program=ops, template="query_material")

    # 5. Relation + query name: "what is the <subj> <rel>?" (wearing / holding / riding / eating / sitting on)
    m = re.match(
        r"^what\s+(?:is|are)\s+(.+?)\s+(wearing|holding|riding|eating|carrying|using|sitting on|standing on|lying on)$",
        q,
    )
    if m:
        ops = []
        idx = _emit_select_with_modifiers(m.group(1), ops)
        rel_idx = len(ops)
        ops.append({
            "operation": "relate",
            "dependencies": [idx],
            "argument": f"_,{m.group(2)},o",
        })
        ops.append({"operation": "query", "dependencies": [rel_idx], "argument": "name"})
        return ParseResult(status="parsed", program=ops, template="relate_query_obj")

    # "who is <rel> the <obj>?" or "what is on/in/near/behind/next to/under the <obj>?"
    m = re.match(
        r"^(?:who|what)\s+(?:is|are)\s+(wearing|holding|riding|sitting on|standing on|on|in|near|behind|in front of|next to|under|above|to the left of|to the right of)\s+(.+)$",
        q,
    )
    if m:
        ops = []
        idx = _emit_select_with_modifiers(m.group(2), ops)
        rel_idx = len(ops)
        ops.append({
            "operation": "relate",
            "dependencies": [idx],
            "argument": f"_,{m.group(1)},s",
        })
        ops.append({"operation": "query", "dependencies": [rel_idx], "argument": "name"})
        return ParseResult(status="parsed", program=ops, template="relate_query_subj")

    # 6. Attribute verify: "is the <obj> <known_attr>?"
    m = re.match(r"^(?:is|are)\s+(.+?)\s+([a-z]+)$", q)
    if m and m.group(2) in _ALL_MODIFIER_ATTR:
        attr_val = m.group(2)
        attr_type = _ALL_MODIFIER_ATTR[attr_val]
        ops = []
        idx = _emit_select_with_modifiers(m.group(1), ops)
        ops.append({
            "operation": f"verify {attr_type}",
            "dependencies": [idx],
            "argument": attr_val,
        })
        return ParseResult(status="parsed", program=ops, template="verify_attr")

    # 7. Simple existence: "is there a <obj>?" / "are there any <obj>?"
    m = re.match(
        r"^(?:is there|are there|do you see)\s+(.+?)(?:\s+in the (?:image|picture|photo))?$",
        q,
    )
    if m:
        target = m.group(1)
        # Avoid misparsing complex relational existence clauses as flat select
        if not re.search(r"\b(?:on|in|near|behind|next to|under|wearing|holding|to the left|to the right)\b", target):
            ops = []
            idx = _emit_select_with_modifiers(target, ops)
            ops.append({"operation": "exist", "dependencies": [idx], "argument": "?"})
            return ParseResult(status="parsed", program=ops, template="exist_simple")

    return ParseResult(status="unparseable", reason="no_matching_template")


def strip_oracle_ids(program: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Remove explicit GQA scene-graph IDs ``(12345)`` from a program for fair comparison."""
    cleaned: list[dict[str, Any]] = []
    for op in program:
        arg = re.sub(r"\s*\([^()]*\)\s*$", "", str(op.get("argument") or "")).strip()
        cleaned.append({
            "operation": str(op.get("operation") or "").strip().lower(),
            "dependencies": list(op.get("dependencies") or []),
            "argument": arg.lower(),
        })
    return cleaned


def compare_programs(
    predicted: Sequence[Mapping[str, Any]],
    oracle: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare a predicted program against a stripped Oracle GQA semantic program."""
    pred_norm = strip_oracle_ids(predicted)
    oracle_norm = strip_oracle_ids(oracle)
    pred_ops = [op["operation"] for op in pred_norm]
    oracle_ops = [op["operation"] for op in oracle_norm]
    exact_match = pred_norm == oracle_norm
    op_sequence_match = pred_ops == oracle_ops
    terminal_match = bool(pred_ops and oracle_ops and pred_ops[-1] == oracle_ops[-1])
    return {
        "exact_match": exact_match,
        "op_sequence_match": op_sequence_match,
        "terminal_match": terminal_match,
        "predicted_len": len(pred_norm),
        "oracle_len": len(oracle_norm),
    }
