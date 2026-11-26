"""Deterministic, answer-free GQA question-to-program parser for R1 / E9 (v2).

Translates compositional natural-language GQA question patterns into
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

PARSER_VERSION = "gqa_rule_parser_v2"

_ALL_MODIFIER_ATTR: dict[str, str] = {}
for _attr_name in ("color", "shape", "material", "pose", "size", "pattern", "age", "gender"):
    for _w in ATTRIBUTE_LEXICONS[_attr_name]:
        _ALL_MODIFIER_ATTR.setdefault(_w, _attr_name)

_IRREGULAR_SINGULARS: dict[str, str] = {
    "mice": "mouse",
    "men": "man",
    "women": "woman",
    "children": "child",
    "people": "person",
    "feet": "foot",
    "teeth": "tooth",
    "geese": "goose",
    "leaves": "leaf",
    "knives": "knife",
    "shelves": "shelf",
    "benches": "bench",
    "watches": "watch",
    "buses": "bus",
    "glasses": "glasses",
    "pants": "pants",
    "shorts": "shorts",
    "jeans": "jeans",
    "scissors": "scissors",
    "clothes": "clothes",
}

_GENERIC_CATEGORIES = frozenset({
    "animal", "bird", "building", "clothing", "device", "drink", "electronics",
    "food", "fruit", "furniture", "item", "object", "person", "piece of furniture",
    "plant", "thing", "toy", "utensil", "vegetable", "vehicle",
})

# Multi-word relations ordered longest-first so regex matches greedily.
_RELATIONS_LIST = (
    "to the right of",
    "to the left of",
    "in front of",
    "on top of",
    "next to",
    "sitting on top of",
    "standing on top of",
    "sitting on",
    "standing on",
    "lying on",
    "walking on",
    "riding on",
    "hanging on",
    "resting on",
    "parked on",
    "wearing",
    "holding",
    "riding",
    "eating",
    "carrying",
    "using",
    "behind",
    "beside",
    "beneath",
    "underneath",
    "under",
    "above",
    "below",
    "near",
    "around",
    "inside",
    "on",
    "in",
    "at",
    "by",
    "with",
)
_REL_ALT = "|".join(re.escape(r) for r in _RELATIONS_LIST)

_ACTION_RELATIONS = (
    "sitting on top of",
    "standing on top of",
    "sitting on",
    "standing on",
    "lying on",
    "walking on",
    "wearing",
    "holding",
    "riding",
    "eating",
    "carrying",
    "using",
    "driving",
    "playing with",
    "looking at",
)
_ACTION_REL_ALT = "|".join(re.escape(r) for r in _ACTION_RELATIONS)

_LEADING_ARTICLES = re.compile(
    r"^(?:the|a|an|this|that|these|those|any|some|other|another)\s+", re.I
)
_TRAILING_PUNCT = re.compile(r"[?.!\s]+$")
_SCENE_FILLERS = re.compile(
    r"\s+(?:in|of|on)\s+(?:the|this)\s+(?:image|picture|photo|photograph|scene)\s*$",
    re.I,
)
_MID_FILLERS = re.compile(
    r"\b(?:do you think|in the image|in the picture|in the photo|in this photo|in this picture)\b",
    re.I,
)


@dataclass(frozen=True)
class ParseResult:
    """Result of parsing one GQA question into an executable semantic program."""

    status: str  # "parsed" | "unparseable"
    program: list[dict[str, Any]] = field(default_factory=list)
    template: str | None = None
    reason: str | None = None
    parser_version: str = PARSER_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "program": list(self.program),
            "template": self.template,
            "reason": self.reason,
            "parser_version": self.parser_version,
        }


def _normalize_relation(rel: str) -> str:
    r = " ".join(rel.strip().lower().split())
    if r in {"sitting on top of", "standing on top of"}:
        return "on"
    if r == "on top of":
        return "on"
    return r


def _clean_phrase(text: str) -> str:
    cleaned = " ".join(text.strip().lower().split())
    cleaned = _TRAILING_PUNCT.sub("", cleaned)
    cleaned = _SCENE_FILLERS.sub("", cleaned).strip()
    while True:
        updated = _LEADING_ARTICLES.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def _singularize_basic(noun: str) -> str:
    tokens = noun.split()
    if not tokens:
        return noun
    last = tokens[-1]
    if last in _IRREGULAR_SINGULARS:
        tokens[-1] = _IRREGULAR_SINGULARS[last]
        return " ".join(tokens)
    if last.endswith("ies") and len(last) > 4:
        tokens[-1] = last[:-3] + "y"
    elif last.endswith(("ches", "shes", "xes", "zes")) and len(last) > 4:
        tokens[-1] = last[:-2]
    elif last.endswith("s") and not last.endswith(("ss", "us", "is")) and len(last) > 3:
        tokens[-1] = last[:-1]
    return " ".join(tokens)


def _emit_simple_np(phrase: str, ops: list[dict[str, Any]]) -> int:
    """Emit ``select`` + optional ``filter <attr>`` chain for a non-relational NP."""
    cleaned = _clean_phrase(phrase)
    # Handle trailing "on the left / on the right" spatial modifier
    spatial_filter: tuple[str, str] | None = None
    m_pos = re.match(r"^(.+?)\s+(?:on|to)\s+the\s+(left|right)(?:\s+side)?$", cleaned)
    if m_pos:
        cleaned = _clean_phrase(m_pos.group(1))
        spatial_filter = ("hposition", m_pos.group(2))

    # Handle relative attribute clause: "rug that looks black and red" / "shirt that is blue"
    extra_filters: list[tuple[str, str]] = []
    m_attr_clause = re.match(
        r"^(.+?)\s+(?:that|which)\s+(?:is|are|looks|look|appears|appear)(?:\s+to\s+be)?\s+(.+)$",
        cleaned,
    )
    if m_attr_clause:
        head_part = _clean_phrase(m_attr_clause.group(1))
        clause_attrs = [p.strip() for p in re.split(r"\s+and\s+", m_attr_clause.group(2))]
        if all(tok in _ALL_MODIFIER_ATTR for tok in clause_attrs):
            cleaned = head_part
            for tok in clause_attrs:
                extra_filters.append((_ALL_MODIFIER_ATTR[tok], tok))

    tokens = cleaned.split()
    filters: list[tuple[str, str]] = []
    while len(tokens) >= 2 and tokens[0] in _ALL_MODIFIER_ATTR:
        mod = tokens.pop(0)
        filters.append((_ALL_MODIFIER_ATTR[mod], mod))
    filters.extend(extra_filters)
    if spatial_filter is not None:
        filters.append(spatial_filter)

    noun = _singularize_basic(" ".join(tokens)) if tokens else cleaned
    if noun in _GENERIC_CATEGORIES:
        noun = "_"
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


def _emit_noun_phrase(phrase: str, ops: list[dict[str, Any]]) -> int:
    """Emit a compositional NP, supporting ``<NP1> (that is) <rel> <NP2>``."""
    cleaned = _clean_phrase(phrase)
    # Match "<head> (that is / which is)? <relation> <anchor>"
    m_rel = re.match(
        rf"^(.+?)\s+(?:(?:that|which)\s+(?:is|are)\s+)?({_REL_ALT})\s+(.+)$",
        cleaned,
    )
    if m_rel:
        head_raw = _clean_phrase(m_rel.group(1))
        rel_norm = _normalize_relation(m_rel.group(2))
        anchor_raw = _clean_phrase(m_rel.group(3))
        if head_raw and anchor_raw:
            anchor_idx = _emit_simple_np(anchor_raw, ops)
            # Extract leading attribute modifiers on head
            head_tokens = head_raw.split()
            head_filters: list[tuple[str, str]] = []
            while len(head_tokens) >= 2 and head_tokens[0] in _ALL_MODIFIER_ATTR:
                mod = head_tokens.pop(0)
                head_filters.append((_ALL_MODIFIER_ATTR[mod], mod))
            head_noun = _singularize_basic(" ".join(head_tokens)) if head_tokens else "_"
            if head_noun in _GENERIC_CATEGORIES:
                head_noun = "_"
            rel_idx = len(ops)
            ops.append({
                "operation": "relate",
                "dependencies": [anchor_idx],
                "argument": f"{head_noun},{rel_norm},s",
            })
            idx = rel_idx
            for attr_type, attr_val in head_filters:
                next_idx = len(ops)
                ops.append({
                    "operation": f"filter {attr_type}",
                    "dependencies": [idx],
                    "argument": attr_val,
                })
                idx = next_idx
            return idx

    return _emit_simple_np(cleaned, ops)


def _preprocess_question(question: str) -> str:
    q = " ".join(str(question or "").strip().split()).lower()
    q = _TRAILING_PUNCT.sub("", q).strip()
    q = _SCENE_FILLERS.sub("", q).strip()
    q = _MID_FILLERS.sub("", q)
    q = " ".join(q.split())
    return q


def parse_gqa_question(question: str) -> ParseResult:
    """Parse a natural-language GQA question into an executable semantic program."""
    q = _preprocess_question(question)
    if not q:
        return ParseResult(status="unparseable", reason="empty_question")

    # 1. Conjunction / Disjunction existence: "are there both X and Y" / "either X or Y"
    m = re.match(r"^(?:are there|do you see)\s+both\s+(.+?)\s+and\s+(.+)$", q)
    if m:
        ops: list[dict[str, Any]] = []
        i1 = _emit_noun_phrase(m.group(1), ops)
        e1 = len(ops)
        ops.append({"operation": "exist", "dependencies": [i1], "argument": "?"})
        i2 = _emit_noun_phrase(m.group(2), ops)
        e2 = len(ops)
        ops.append({"operation": "exist", "dependencies": [i2], "argument": "?"})
        ops.append({"operation": "and", "dependencies": [e1, e2], "argument": ""})
        return ParseResult(status="parsed", program=ops, template="exist_and")

    m = re.match(r"^(?:are there|do you see)\s+(?:either\s+)?(.+?)\s+or\s+(.+)$", q)
    if m and not re.search(r"\b(?:left|right|top|bottom)\b", q):
        ops = []
        i1 = _emit_noun_phrase(m.group(1), ops)
        e1 = len(ops)
        ops.append({"operation": "exist", "dependencies": [i1], "argument": "?"})
        i2 = _emit_noun_phrase(m.group(2), ops)
        e2 = len(ops)
        ops.append({"operation": "exist", "dependencies": [i2], "argument": "?"})
        ops.append({"operation": "or", "dependencies": [e1, e2], "argument": ""})
        return ParseResult(status="parsed", program=ops, template="exist_or")

    # 2. Horizontal / vertical position choice (supports "right side or on the left", etc.)
    m = re.match(
        r"^(?:is|are)\s+(.+?)\s+(?:on|to)\s+the\s+(left|right)(?:\s+side)?\s+or\s+"
        r"(?:(?:on|to)\s+the\s+)?(left|right)(?:\s+side)?$",
        q,
    )
    if m:
        ops = []
        idx = _emit_noun_phrase(m.group(1), ops)
        ops.append({
            "operation": "choose hposition",
            "dependencies": [idx],
            "argument": f"{m.group(2)}|{m.group(3)}",
        })
        return ParseResult(status="parsed", program=ops, template="choose_hposition")

    m = re.match(
        r"^(?:is|are)\s+(.+?)\s+(?:at|on)\s+the\s+(top|bottom)(?:\s+part)?\s+or\s+"
        r"(?:(?:at|on)\s+the\s+)?(top|bottom)(?:\s+part)?$",
        q,
    )
    if m:
        ops = []
        idx = _emit_noun_phrase(m.group(1), ops)
        ops.append({
            "operation": "choose vposition",
            "dependencies": [idx],
            "argument": f"{m.group(2)}|{m.group(3)}",
        })
        return ParseResult(status="parsed", program=ops, template="choose_vposition")

    # 3. Same / different attribute
    m = re.match(
        r"^(?:do|are)\s+(.+?)\s+and\s+(.+?)\s+(?:have\s+the\s+|of\s+the\s+)?(same|different)\s+(color|shape|material|size)$",
        q,
    )
    if m:
        ops = []
        i1 = _emit_noun_phrase(m.group(1), ops)
        i2 = _emit_noun_phrase(m.group(2), ops)
        op = "same" if m.group(3) == "same" else "different"
        ops.append({"operation": f"{op} {m.group(4)}", "dependencies": [i1, i2], "argument": ""})
        return ParseResult(status="parsed", program=ops, template=f"{op}_attr")

    # 4. Attribute query: "what color/shape/material/size is X" / "what is X made of"
    m = re.match(r"^what\s+(color|shape|material|size)\s+(?:is|are)\s+(.+)$", q)
    if m:
        ops = []
        idx = _emit_noun_phrase(m.group(2), ops)
        ops.append({"operation": "query", "dependencies": [idx], "argument": m.group(1)})
        return ParseResult(status="parsed", program=ops, template="query_attr")

    m = re.match(r"^what\s+(?:is|are)\s+(.+?)\s+made\s+(?:out\s+)?of$", q)
    if m:
        ops = []
        idx = _emit_noun_phrase(m.group(1), ops)
        ops.append({"operation": "query", "dependencies": [idx], "argument": "material"})
        return ParseResult(status="parsed", program=ops, template="query_material")

    # 5. Negated attribute query: "what (kind of) <cat> isn't / is not <attr>?"
    m = re.match(
        r"^(?:what|which)\s+(?:(?:kind|type)\s+of\s+)?([a-z ]+?)\s+(?:isn't|is not|aren't|are not)\s+([a-z]+)$",
        q,
    )
    if m and m.group(2) in _ALL_MODIFIER_ATTR:
        attr_val = m.group(2)
        attr_type = _ALL_MODIFIER_ATTR[attr_val]
        ops = []
        idx = _emit_simple_np(m.group(1), ops)
        flt = len(ops)
        ops.append({
            "operation": f"filter {attr_type}",
            "dependencies": [idx],
            "argument": f"not({attr_val})",
        })
        ops.append({"operation": "query", "dependencies": [flt], "argument": "name"})
        return ParseResult(status="parsed", program=ops, template="query_negated_attr")

    # 6. Action relation + query object: "what is <NP> wearing/holding/riding/..."
    m = re.match(rf"^what\s+(?:is|are)\s+(.+?)\s+({_ACTION_REL_ALT})$", q)
    if m:
        ops = []
        idx = _emit_noun_phrase(m.group(1), ops)
        rel_idx = len(ops)
        ops.append({
            "operation": "relate",
            "dependencies": [idx],
            "argument": f"_,{_normalize_relation(m.group(2))},o",
        })
        ops.append({"operation": "query", "dependencies": [rel_idx], "argument": "name"})
        return ParseResult(status="parsed", program=ops, template="relate_query_obj")

    # 7. Typed / generic relation + query subject:
    #    "what is the <cat> that is <rel> <NP>?"
    m = re.match(
        rf"^what\s+(?:is|are)\s+(?:the\s+)?(?:piece of furniture|object|item|thing|animal|vehicle|clothing|food|device|person)\s+(?:that|which)\s+(?:is|are)\s+({_REL_ALT})\s+(.+)$",
        q,
    )
    if m:
        ops = []
        anchor_idx = _emit_noun_phrase(m.group(2), ops)
        rel_idx = len(ops)
        ops.append({
            "operation": "relate",
            "dependencies": [anchor_idx],
            "argument": f"_,{_normalize_relation(m.group(1))},s",
        })
        ops.append({"operation": "query", "dependencies": [rel_idx], "argument": "name"})
        return ParseResult(status="parsed", program=ops, template="generic_relate_query_subj")

    #    "what/which (kind of / type of) <cat> is <rel> <NP>?"
    m = re.match(
        rf"^(?:what|which)\s+(?:(?:kind|type)\s+of\s+)?([a-z ]+?)\s+(?:is|are)\s+({_REL_ALT})\s+(.+)$",
        q,
    )
    if m:
        cat_clean = _clean_phrase(m.group(1))
        if (
            cat_clean not in {"color", "shape", "material", "size", "place", "room"}
            and not re.search(r"\b(?:is|are|that|which)\b", cat_clean)
        ):
            ops = []
            anchor_idx = _emit_noun_phrase(m.group(3), ops)
            target_label = "_" if cat_clean in _GENERIC_CATEGORIES else _singularize_basic(cat_clean)
            rel_idx = len(ops)
            ops.append({
                "operation": "relate",
                "dependencies": [anchor_idx],
                "argument": f"{target_label},{_normalize_relation(m.group(2))},s",
            })
            ops.append({"operation": "query", "dependencies": [rel_idx], "argument": "name"})
            return ParseResult(status="parsed", program=ops, template="typed_relate_query_subj")

    # "who/what is <rel> <NP>?"
    m = re.match(rf"^(?:who|what)\s+(?:is|are)\s+({_REL_ALT})\s+(.+)$", q)
    if m:
        ops = []
        anchor_idx = _emit_noun_phrase(m.group(2), ops)
        rel_idx = len(ops)
        ops.append({
            "operation": "relate",
            "dependencies": [anchor_idx],
            "argument": f"_,{_normalize_relation(m.group(1))},s",
        })
        ops.append({"operation": "query", "dependencies": [rel_idx], "argument": "name"})
        return ParseResult(status="parsed", program=ops, template="relate_query_subj")

    # 8. Who / What is <pose/attr>? (e.g., "Who is sitting?")
    m = re.match(r"^(?:who|what)\s+(?:is|are)\s+([a-z]+)$", q)
    if m and m.group(1) in _ALL_MODIFIER_ATTR:
        attr_val = m.group(1)
        attr_type = _ALL_MODIFIER_ATTR[attr_val]
        ops = []
        idx = len(ops)
        ops.append({"operation": "select", "dependencies": [], "argument": "_"})
        flt = len(ops)
        ops.append({"operation": f"filter {attr_type}", "dependencies": [idx], "argument": attr_val})
        ops.append({"operation": "query", "dependencies": [flt], "argument": "name"})
        return ParseResult(status="parsed", program=ops, template="query_by_attr")

    # 9. Existential (including relational existence): "is there / are there <NP>"
    m = re.match(r"^(?:is there|are there|do you see)\s+(.+)$", q)
    if m:
        ops = []
        idx = _emit_noun_phrase(m.group(1), ops)
        ops.append({"operation": "exist", "dependencies": [idx], "argument": "?"})
        return ParseResult(status="parsed", program=ops, template="exist_compositional")

    # 10. Attribute verify variants:
    #     "does <NP> have (a) <attr> color/shape/material?"
    m = re.match(
        r"^(?:does|do)\s+(.+?)\s+have\s+(?:a\s+|an\s+)?([a-z]+)\s+(?:color|shape|material|pattern|size)$",
        q,
    )
    if m and m.group(2) in _ALL_MODIFIER_ATTR:
        attr_val = m.group(2)
        attr_type = _ALL_MODIFIER_ATTR[attr_val]
        ops = []
        idx = _emit_noun_phrase(m.group(1), ops)
        ops.append({
            "operation": f"verify {attr_type}",
            "dependencies": [idx],
            "argument": attr_val,
        })
        return ParseResult(status="parsed", program=ops, template="verify_have_attr")

    #     "does <NP> look/appear (to be) <attr>?"
    m = re.match(
        r"^(?:does|do)\s+(.+?)\s+(?:look|looks|appear|appears|seem|seems)(?:\s+to\s+be)?\s+([a-z]+)$",
        q,
    )
    if m and m.group(2) in _ALL_MODIFIER_ATTR:
        attr_val = m.group(2)
        attr_type = _ALL_MODIFIER_ATTR[attr_val]
        ops = []
        idx = _emit_noun_phrase(m.group(1), ops)
        ops.append({
            "operation": f"verify {attr_type}",
            "dependencies": [idx],
            "argument": attr_val,
        })
        return ParseResult(status="parsed", program=ops, template="verify_look_attr")

    #     "is/are <NP> <known_attr>?" (strictly excluding "is there / are there")
    m = re.match(r"^(?:is|are)\s+(.+?)\s+([a-z]+)$", q)
    if m and not q.startswith(("is there ", "are there ")) and m.group(2) in _ALL_MODIFIER_ATTR:
        attr_val = m.group(2)
        attr_type = _ALL_MODIFIER_ATTR[attr_val]
        ops = []
        idx = _emit_noun_phrase(m.group(1), ops)
        ops.append({
            "operation": f"verify {attr_type}",
            "dependencies": [idx],
            "argument": attr_val,
        })
        return ParseResult(status="parsed", program=ops, template="verify_attr")

    # 11. Relation verification: "is/are <NP1> <rel> <NP2>?"
    m = re.match(rf"^(?:is|are)\s+(.+?)\s+({_REL_ALT})\s+(.+)$", q)
    if m and not q.startswith(("is there ", "are there ")):
        ops = []
        anchor_idx = _emit_noun_phrase(m.group(3), ops)
        subj_clean = _clean_phrase(m.group(1))
        subj_noun = _singularize_basic(subj_clean)
        ops.append({
            "operation": "verify rel",
            "dependencies": [anchor_idx],
            "argument": f"{subj_noun},{_normalize_relation(m.group(2))},s",
        })
        return ParseResult(status="parsed", program=ops, template="verify_rel")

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
