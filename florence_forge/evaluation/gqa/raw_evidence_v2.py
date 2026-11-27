"""Version 2 raw-faithful structured evidence extractor for GQA E9-F & E10 v2.

Strictly reads ONLY frozen tool outputs (and optional answer-free question
text / program labels).  Scene graphs and gold answers are NEVER accepted.
Every extracted field carries an exact character span or bounding-box locator,
``raw_output_sha256``, and explicit ``parser_id`` so provenance remains 100%
auditable.

Key upgrades over ``e10_raw_evidence`` (v1):
1. Multi-type attribute extraction (color, shape, material, pose, size,
   pattern, age, gender) instead of color-only.
2. Open-target / open-source relation extraction anchored on captions (so
   queries like ``"What is the man wearing?"`` can extract ``(man, wearing,
   shirt)`` even when ``shirt`` is not mentioned in the question!).
3. Detection-to-position & detection-label pairing preserved cleanly for
   downstream ``SemanticState`` construction.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .e10_raw_evidence import _parse_detection, _program_labels
from .e10_semantics import canonical_hash, validate_observation_provenance
from .semantic_state import ATTRIBUTE_LEXICONS

RAW_EVIDENCE_V2_PARSERS: set[str] = {
    "florence_loc_v1",
    "caption_sentence_v1",
    "caption_exact_mention_v1",
    "caption_typed_attr_v2",
    "caption_open_relation_v2",
    "caption_np_mention_v2",
}

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")
_STOPWORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "its",
    "his", "her", "their", "my", "our", "your", "very", "quite", "slightly",
    "and", "or", "with", "of", "in", "on", "at", "to", "for", "from", "by",
    "is", "are", "was", "were", "be", "being", "been", "has", "have", "had",
    "there", "here", "it", "he", "she", "they", "which", "who", "what",
    "image", "picture", "photo", "scene", "background", "foreground",
})

_ATTR_VALUE_TO_TYPE: dict[str, str] = {}
for _atype in ("color", "shape", "material", "pose", "size", "pattern", "age", "gender"):
    for _val in ATTRIBUTE_LEXICONS[_atype]:
        _ATTR_VALUE_TO_TYPE.setdefault(_val, _atype)

_ALL_ATTR_WORDS_RE = "|".join(
    re.escape(w) for w in sorted(_ATTR_VALUE_TO_TYPE.keys(), key=len, reverse=True)
)

_RELATION_ALIASES_V2: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("to the right of", ("to the right of", "right of")),
    ("to the left of", ("to the left of", "left of")),
    ("in front of", ("in front of",)),
    ("next to", ("next to", "beside")),
    ("on", ("sitting on top of", "standing on top of", "on top of", "sitting on", "standing on", "lying on", "parked on", "resting on", "on")),
    ("under", ("underneath", "beneath", "under")),
    ("behind", ("behind",)),
    ("above", ("above", "over")),
    ("near", ("near", "by", "around")),
    ("wearing", ("wearing", "dressed in")),
    ("holding", ("holding", "carrying")),
    ("riding", ("riding",)),
    ("eating", ("eating",)),
    ("in", ("inside", "in")),
)

_REL_PHRASE_TO_CANON: dict[str, str] = {}
for _canon, _aliases in _RELATION_ALIASES_V2:
    for _al in _aliases:
        _REL_PHRASE_TO_CANON[_al] = _canon

_REL_PATTERN_V2 = "|".join(
    re.escape(p) for p in sorted(_REL_PHRASE_TO_CANON.keys(), key=len, reverse=True)
)

# Matches a short English noun phrase: optional determiner, up to 2 adjectives, 1-2 noun words
_NP_CHUNK = r"(?:(?:the|a|an|this|that|his|her|their)\s+)?(?P<{name}>[a-z]+(?:\s+[a-z]+){{0,2}})"


def _field(
    pointer: str,
    value: Any,
    step_id: int,
    attempt: int,
    raw: str,
    locator: Mapping[str, Any],
    provenance_type: str,
    parser_id: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "field_path": pointer,
        "value": value,
        "source_step_id": str(step_id),
        "source_attempt": attempt,
        "raw_output_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "raw_span_or_box": dict(locator),
        "provenance_type": provenance_type,
    }
    if parser_id is not None:
        rec["parser_id"] = parser_id
    return rec


def _split_np_head_and_attrs(raw_np: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a short caption noun phrase into ``(head_noun, [(attr_type, attr_val), ...])``."""
    tokens = [t.lower() for t in raw_np.strip().split() if t.strip()]
    # Strip leading stopwords / determiners
    while tokens and tokens[0] in _STOPWORDS:
        tokens.pop(0)
    # Strip trailing stopwords
    while tokens and tokens[-1] in _STOPWORDS:
        tokens.pop()
    attrs: list[tuple[str, str]] = []
    while len(tokens) >= 2 and tokens[0] in _ATTR_VALUE_TO_TYPE:
        w = tokens.pop(0)
        attrs.append((_ATTR_VALUE_TO_TYPE[w], w))
    head = " ".join(tokens)
    # Basic singularization for canonical matching
    if head.endswith("ies") and len(head) > 4:
        head = head[:-3] + "y"
    elif head.endswith("s") and not head.endswith(("ss", "us", "is", "es")) and len(head) > 3:
        head = head[:-1]
    elif head.endswith("es") and head[:-2].endswith(("ch", "sh", "x", "z")) and len(head) > 4:
        head = head[:-2]
    return head, attrs


def _parse_caption_v2(
    raw: str,
    step_id: int,
    attempt: int,
    anchor_labels: set[str],
) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int, int]] = set()
    path_counts: Counter[str] = Counter()

    def add(pointer: str, value: Any, start: int, end: int, parser: str) -> None:
        key = (pointer, json.dumps(value, sort_keys=True), start, end)
        if key in seen:
            return
        seen.add(key)
        occ = path_counts[pointer]
        path_counts[pointer] += 1
        fields.append(
            _field(
                f"{pointer}/{occ}",
                value,
                step_id,
                attempt,
                raw,
                {"start": start, "end": end},
                "deterministic_parse",
                parser,
            )
        )

    # Precompiled open-relation regex: "<subj_np> (is/are)? <rel> <obj_np>"
    open_rel_re = re.compile(
        rf"\b{_NP_CHUNK.format(name='subj')}\s+(?:(?:is|are|was|were)\s+)?(?P<rel>{_REL_PATTERN_V2})\s+{_NP_CHUNK.format(name='obj')}\b",
        re.IGNORECASE,
    )
    # Precompiled attribute + noun regex: "<attr_word> <noun>"
    attr_prefix_re = re.compile(
        rf"\b(?P<attr>{_ALL_ATTR_WORDS_RE})\s+(?P<noun>[a-z]{{3,20}})\b",
        re.IGNORECASE,
    )
    # Precompiled predicate attribute regex: "<noun> is/looks/appears <attr_word>"
    attr_pred_re = re.compile(
        rf"\b(?P<noun>[a-z]{{3,20}})\s+(?:is|are|was|were|looks|appears)(?:\s+(?:very|quite|slightly|to|be|and|hazy)){{0,4}}?\s+(?P<attr>{_ALL_ATTR_WORDS_RE})\b",
        re.IGNORECASE,
    )

    for sent_idx, sent_match in enumerate(_SENTENCE_RE.finditer(raw)):
        sentence = sent_match.group(0)
        if not sentence.strip():
            continue
        stripped = sentence.strip()
        start = sent_match.start() + sentence.index(stripped)
        fields.append(
            _field(
                f"/steps/{step_id}/sentences/{sent_idx}/text",
                stripped,
                step_id,
                attempt,
                raw,
                {"start": start, "end": start + len(stripped)},
                "verbatim",
            )
        )
        offset = sent_match.start()

        # 1. Exact anchor label mentions from question/program
        for label in sorted(anchor_labels):
            plural = "" if label.lower().endswith("s") else "(?:s)?"
            m_re = re.compile(rf"\b{re.escape(label)}{plural}\b", re.IGNORECASE)
            for m in m_re.finditer(sentence):
                add(
                    f"/steps/{step_id}/mentions/{label}",
                    label,
                    offset + m.start(),
                    offset + m.end(),
                    "caption_exact_mention_v1",
                )

        # 2. Multi-type typed attribute extraction (prefix & predicate)
        for m in attr_prefix_re.finditer(sentence):
            attr_val = m.group("attr").lower()
            noun_raw = m.group("noun").lower()
            if noun_raw in _STOPWORDS or noun_raw in _ATTR_VALUE_TO_TYPE:
                continue
            head, _ = _split_np_head_and_attrs(noun_raw)
            if not head or head in _STOPWORDS:
                continue
            attr_type = _ATTR_VALUE_TO_TYPE[attr_val]
            add(
                f"/steps/{step_id}/mentions/{head}",
                head,
                offset + m.start("noun"),
                offset + m.end("noun"),
                "caption_np_mention_v2",
            )
            add(
                f"/steps/{step_id}/attributes/{head}/{attr_type}",
                {"object": head, "attribute": attr_type, "value": attr_val},
                offset + m.start(),
                offset + m.end(),
                "caption_typed_attr_v2",
            )

        for m in attr_pred_re.finditer(sentence):
            attr_val = m.group("attr").lower()
            noun_raw = m.group("noun").lower()
            if noun_raw in _STOPWORDS or noun_raw in _ATTR_VALUE_TO_TYPE:
                continue
            head, _ = _split_np_head_and_attrs(noun_raw)
            if not head or head in _STOPWORDS:
                continue
            attr_type = _ATTR_VALUE_TO_TYPE[attr_val]
            add(
                f"/steps/{step_id}/mentions/{head}",
                head,
                offset + m.start("noun"),
                offset + m.end("noun"),
                "caption_np_mention_v2",
            )
            add(
                f"/steps/{step_id}/attributes/{head}/{attr_type}",
                {"object": head, "attribute": attr_type, "value": attr_val},
                offset + m.start(),
                offset + m.end(),
                "caption_typed_attr_v2",
            )

        # 3. Open-class directed relation extraction with full character-span provenance
        for m in open_rel_re.finditer(sentence):
            subj_head, subj_attrs = _split_np_head_and_attrs(m.group("subj"))
            obj_head, obj_attrs = _split_np_head_and_attrs(m.group("obj"))
            if not subj_head or not obj_head or subj_head == obj_head:
                continue
            if subj_head in _STOPWORDS or obj_head in _STOPWORDS:
                continue
            rel_canon = _REL_PHRASE_TO_CANON.get(m.group("rel").lower())
            if not rel_canon:
                continue
            add(
                f"/steps/{step_id}/mentions/{subj_head}",
                subj_head,
                offset + m.start("subj"),
                offset + m.end("subj"),
                "caption_np_mention_v2",
            )
            add(
                f"/steps/{step_id}/mentions/{obj_head}",
                obj_head,
                offset + m.start("obj"),
                offset + m.end("obj"),
                "caption_np_mention_v2",
            )
            for atype, aval in subj_attrs:
                add(
                    f"/steps/{step_id}/attributes/{subj_head}/{atype}",
                    {"object": subj_head, "attribute": atype, "value": aval},
                    offset + m.start("subj"),
                    offset + m.end("subj"),
                    "caption_typed_attr_v2",
                )
            for atype, aval in obj_attrs:
                add(
                    f"/steps/{step_id}/attributes/{obj_head}/{atype}",
                    {"object": obj_head, "attribute": atype, "value": aval},
                    offset + m.start("obj"),
                    offset + m.end("obj"),
                    "caption_typed_attr_v2",
                )
            add(
                f"/steps/{step_id}/relations/{subj_head}/{rel_canon}/{obj_head}",
                {"source": subj_head, "relation": rel_canon, "target": obj_head},
                offset + m.start(),
                offset + m.end(),
                "caption_open_relation_v2",
            )

    return fields


def build_raw_faithful_observation_v2(
    prediction: Mapping[str, Any],
    question: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a schema_version=2 provenance-verified structured observation from frozen tools."""
    program = question.get("semantic") or []
    anchor_labels = _program_labels(program) if isinstance(program, Sequence) else set()
    result = prediction.get("result") or {}
    steps = result.get("steps") or prediction.get("trajectory") or []

    fields: list[dict[str, Any]] = []
    raw_outputs: dict[str, str] = {}
    for step_id, step in enumerate(steps):
        raw = str(step.get("raw_output") or "")
        raw_outputs[str(step_id)] = raw
        attempt = int(step.get("attempts") or 1)
        task_name = str(step.get("tool_call", {}).get("task_name") or step.get("task_name") or "")
        if task_name in {"OD", "GROUNDING", "PHRASE_GROUNDING", "DETECTION"}:
            fields.extend(_parse_detection(raw, step_id, attempt))
        elif "CAPTION" in task_name or step.get("intent") in {"describe", "caption"}:
            fields.extend(_parse_caption_v2(raw, step_id, attempt, anchor_labels))
        elif raw:
            fields.append(
                _field(
                    f"/steps/{step_id}/raw_text",
                    raw,
                    step_id,
                    attempt,
                    raw,
                    {"start": 0, "end": len(raw)},
                    "verbatim",
                )
            )

    comparison_mode = str(prediction.get("comparison_mode") or prediction.get("mode") or "")
    strategy = "agentic_retry" if "agentic" in comparison_mode else "fixed_retry"
    observation = {
        "schema_version": 2,
        "question_id": str(prediction["question_id"]),
        "image_id": str(prediction["image_id"]),
        "strategy": strategy,
        "source_trajectory_sha256": canonical_hash(steps),
        "source_error": prediction.get("error"),
        "fields": fields,
        "raw_outputs": raw_outputs,
        "input_policy": "raw_tool_outputs_only_v2_no_oracle_no_answers",
    }
    validate_observation_provenance(
        observation, raw_outputs, allowed_parsers=RAW_EVIDENCE_V2_PARSERS
    )
    return observation
