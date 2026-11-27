"""Fair VisProg-style and ViperGPT-style program execution baselines for R1 / E9.

Implements two canonical visual-program execution paradigms over the **exact
same** frozen visual state and parsed question program as R1's Open-World
Executable Semantic State, isolating the exact architectural difference
required by ``docs/r1_r2_novelty_review.md`` Section 3.2:

1. **VisProg-style Flat Module Interpreter** (``run_visprog_style``):
   Executes sequential visual modules (``LOC``, ``FILTER``, ``RELATE``,
   ``EXISTS``, ``VERIFY``, ``QUERY``, ``CHOOSE``, ``AND``, ``OR``) using
   standard two-valued Python booleans (empty set -> ``False`` / ``"no"``),
   without ``missing_evidence`` abstention or Kleene 3-valued logic.
2. **ViperGPT-style ``ImagePatch`` Python Sandbox** (``run_vipergpt_style``):
   Compiles the parsed program into a restricted Python snippet invoking an
   ``ImagePatch`` API (``find``, ``filter_attr``, ``relate``, ``exists``,
   ``verify_property``, ``simple_query``, ``choose_property``), validates the
   AST, and executes it deterministically over the frozen state.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .semantic_state import (
    SemanticState,
    _get_attribute_values,
    _has_relation,
    _select_objects,
)


@dataclass(frozen=True)
class BaselineExecResult:
    """Result from a VisProg-style or ViperGPT-style program baseline."""

    paradigm: str  # "visprog_style" | "vipergpt_style"
    status: str  # "executed" | "unexecutable" | "abstained"
    answer: str | None
    generated_code: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "paradigm": self.paradigm,
            "status": self.status,
            "answer": self.answer,
            "generated_code": self.generated_code,
            "reason": self.reason,
        }


def _norm(text: Any) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _flat_attr_match(state: SemanticState, oid: str, attr: str, arg: str) -> bool:
    """Standard two-valued attribute match (missing attribute -> False)."""
    raw_arg = arg.strip()
    negate = raw_arg.startswith("not(") and raw_arg.endswith(")")
    expected = _norm(raw_arg[4:-1] if negate else raw_arg)
    obj = state.objects[oid]
    values = _get_attribute_values(obj, attr, state)
    if not values and obj.attributes and _norm(attr) not in {"hposition", "vposition", "name"}:
        values = set(obj.attributes)
    hit = expected in values
    return (not hit) if negate else hit


# ---------------------------------------------------------------------------
# 1. VisProg-style Flat Module Interpreter (two-valued, no missing_evidence)
# ---------------------------------------------------------------------------


def run_visprog_style(
    state: SemanticState,
    program: Sequence[Mapping[str, Any]],
) -> BaselineExecResult:
    """Execute a program using VisProg-style sequential module state dict."""
    if not program:
        return BaselineExecResult("visprog_style", "unexecutable", None, reason="empty_program")

    module_state: dict[int, Any] = {}
    last_answer: str | None = None

    for idx, op in enumerate(program):
        name = _norm(op.get("operation"))
        arg = str(op.get("argument") or "").strip()
        deps = list(op.get("dependencies") or [])
        cur: list[str] = []
        for d in deps:
            val = module_state.get(d)
            if isinstance(val, list):
                cur.extend(val)
        cur = sorted(set(cur))

        if name == "select":
            selected, err = _select_objects(state, arg)
            if err is not None or selected is None:
                return BaselineExecResult("visprog_style", "unexecutable", None, reason=err or "select_failed")
            module_state[idx] = sorted(selected)
            last_answer = None
        elif name.startswith("filter "):
            attr = name[len("filter "):].strip()
            module_state[idx] = [oid for oid in cur if _flat_attr_match(state, oid, attr, arg)]
            last_answer = None
        elif name in {"relate", "verify rel"}:
            parts = [p.strip() for p in arg.split(",")]
            if len(parts) != 3 or parts[2] not in {"s", "o"}:
                return BaselineExecResult("visprog_style", "unexecutable", None, reason=f"bad_rel:{arg}")
            tgt_label, rel, direction = parts
            related: set[str] = set()
            for anchor in cur:
                for cand, obj in state.objects.items():
                    if cand == anchor:
                        continue
                    if _norm(tgt_label) != "_" and _norm(obj.name) != _norm(tgt_label):
                        continue
                    src, dst = (cand, anchor) if direction == "s" else (anchor, cand)
                    if _has_relation(state, src, rel, dst):
                        related.add(cand)
            if name == "verify rel":
                ans = "yes" if related else "no"
                module_state[idx] = bool(related)
                last_answer = ans
            else:
                module_state[idx] = sorted(related)
                last_answer = None
        elif name == "exist":
            # Classic two-valued EXISTS: empty -> False ("no")
            res = bool(cur)
            module_state[idx] = res
            last_answer = "yes" if res else "no"
        elif name.startswith("verify "):
            attr = name[len("verify "):].strip()
            res = any(_flat_attr_match(state, oid, attr, arg) for oid in cur)
            module_state[idx] = res
            last_answer = "yes" if res else "no"
        elif name == "query":
            vals: list[str] = []
            for oid in cur:
                vals.extend(sorted(_get_attribute_values(state.objects[oid], arg, state)))
            if not vals:
                return BaselineExecResult("visprog_style", "abstained", None, reason="empty_query")
            last_answer = vals[0]
            module_state[idx] = last_answer
        elif name.startswith("choose "):
            attr = name[len("choose "):].strip()
            options = [_norm(o) for o in arg.split("|") if _norm(o)]
            vals_set: set[str] = set()
            for oid in cur:
                vals_set.update(_get_attribute_values(state.objects[oid], attr, state))
                if not vals_set:
                    vals_set.update(state.objects[oid].attributes)
            hits = [o for o in options if o in vals_set]
            if not hits:
                return BaselineExecResult("visprog_style", "abstained", None, reason="empty_choose")
            last_answer = hits[0]
            module_state[idx] = last_answer
        elif name == "and":
            res = all(bool(module_state.get(d, False)) for d in deps)
            module_state[idx] = res
            last_answer = "yes" if res else "no"
        elif name == "or":
            res = any(bool(module_state.get(d, False)) for d in deps)
            module_state[idx] = res
            last_answer = "yes" if res else "no"
        elif name.startswith("same ") or name.startswith("different "):
            is_same = name.startswith("same ")
            attr = name.split(" ", 1)[1].strip()
            left = module_state.get(deps[0], []) if len(deps) >= 2 else cur[:1]
            right = module_state.get(deps[1], []) if len(deps) >= 2 else cur[1:2]
            lvals = set().union(*(_get_attribute_values(state.objects[i], attr, state) for i in left)) if left else set()
            rvals = set().union(*(_get_attribute_values(state.objects[i], attr, state) for i in right)) if right else set()
            if not lvals or not rvals:
                return BaselineExecResult("visprog_style", "abstained", None, reason="empty_compare")
            eq = bool(lvals & rvals)
            res = eq if is_same else (not eq)
            module_state[idx] = res
            last_answer = "yes" if res else "no"
        elif name == "count":
            last_answer = str(len(cur))
            module_state[idx] = len(cur)
        else:
            return BaselineExecResult("visprog_style", "unexecutable", None, reason=f"unsupported:{name}")

    if last_answer is None:
        return BaselineExecResult("visprog_style", "abstained", None, reason="no_terminal_answer")
    return BaselineExecResult("visprog_style", "executed", last_answer)


# ---------------------------------------------------------------------------
# 2. ViperGPT-style ImagePatch Python Code Compiler & Safe AST Executor
# ---------------------------------------------------------------------------


class _FrozenImagePatch:
    """Minimal ViperGPT-style ``ImagePatch`` API backed by a frozen ``SemanticState``."""

    def __init__(self, state: SemanticState, object_ids: Sequence[str] | None = None):
        self._state = state
        self._ids: list[str] = (
            sorted(set(object_ids)) if object_ids is not None else sorted(state.objects.keys())
        )

    def find(self, label: str) -> "_FrozenImagePatch":
        selected, err = _select_objects(self._state, label)
        if err is not None or selected is None:
            raise ValueError(err or "select_failed")
        return _FrozenImagePatch(self._state, sorted(selected))

    def filter_attr(self, attr: str, value: str) -> "_FrozenImagePatch":
        kept = [oid for oid in self._ids if _flat_attr_match(self._state, oid, attr, value)]
        return _FrozenImagePatch(self._state, kept)

    def relate(self, target_label: str, relation: str, direction: str) -> "_FrozenImagePatch":
        related: set[str] = set()
        for anchor in self._ids:
            for cand, obj in self._state.objects.items():
                if cand == anchor:
                    continue
                if _norm(target_label) != "_" and _norm(obj.name) != _norm(target_label):
                    continue
                src, dst = (cand, anchor) if direction == "s" else (anchor, cand)
                if _has_relation(self._state, src, relation, dst):
                    related.add(cand)
        return _FrozenImagePatch(self._state, sorted(related))

    def exists(self) -> bool:
        return bool(self._ids)

    def verify_property(self, attr: str, value: str) -> bool:
        return any(_flat_attr_match(self._state, oid, attr, value) for oid in self._ids)

    def simple_query(self, attr: str) -> str:
        for oid in self._ids:
            vals = sorted(_get_attribute_values(self._state.objects[oid], attr, self._state))
            if vals:
                return vals[0]
        return ""

    def choose_property(self, attr: str, options: list[str]) -> str:
        vals: set[str] = set()
        for oid in self._ids:
            vals.update(_get_attribute_values(self._state.objects[oid], attr, self._state))
            if not vals:
                vals.update(self._state.objects[oid].attributes)
        for opt in options:
            if _norm(opt) in vals:
                return _norm(opt)
        return ""

    def same_property(self, other: "_FrozenImagePatch", attr: str) -> bool:
        lvals = set().union(*(_get_attribute_values(self._state.objects[i], attr, self._state) for i in self._ids)) if self._ids else set()
        rvals = set().union(*(_get_attribute_values(self._state.objects[i], attr, self._state) for i in other._ids)) if other._ids else set()
        if not lvals or not rvals:
            raise LookupError("missing_compare_attr")
        return bool(lvals & rvals)

    def count(self) -> int:
        return len(self._ids)


def compile_program_to_viper_python(program: Sequence[Mapping[str, Any]]) -> str | None:
    """Compile a parsed semantic program into a ViperGPT-style Python function."""
    if not program:
        return None
    lines = ["def execute_command(image_patch):"]
    last_var = None
    for idx, op in enumerate(program):
        name = _norm(op.get("operation"))
        arg = str(op.get("argument") or "").strip()
        deps = list(op.get("dependencies") or [])
        var = f"v{idx}"
        dep_var = f"v{deps[0]}" if deps else "image_patch"

        if name == "select":
            lines.append(f"    {var} = image_patch.find({arg!r})")
        elif name.startswith("filter "):
            attr = name[len("filter "):].strip()
            lines.append(f"    {var} = {dep_var}.filter_attr({attr!r}, {arg!r})")
        elif name == "relate":
            parts = [p.strip() for p in arg.split(",")]
            if len(parts) != 3 or parts[2] not in {"s", "o"}:
                return None
            lines.append(f"    {var} = {dep_var}.relate({parts[0]!r}, {parts[1]!r}, {parts[2]!r})")
        elif name == "verify rel":
            parts = [p.strip() for p in arg.split(",")]
            if len(parts) != 3 or parts[2] not in {"s", "o"}:
                return None
            lines.append(f"    {var} = {dep_var}.relate({parts[0]!r}, {parts[1]!r}, {parts[2]!r}).exists()")
        elif name == "exist":
            lines.append(f"    {var} = {dep_var}.exists()")
        elif name.startswith("verify "):
            attr = name[len("verify "):].strip()
            lines.append(f"    {var} = {dep_var}.verify_property({attr!r}, {arg!r})")
        elif name == "query":
            lines.append(f"    {var} = {dep_var}.simple_query({arg!r})")
        elif name.startswith("choose "):
            attr = name[len("choose "):].strip()
            opts = [_norm(o) for o in arg.split("|") if _norm(o)]
            lines.append(f"    {var} = {dep_var}.choose_property({attr!r}, {opts!r})")
        elif name == "and":
            expr = " and ".join(f"bool(v{d})" for d in deps) or "False"
            lines.append(f"    {var} = ({expr})")
        elif name == "or":
            expr = " or ".join(f"bool(v{d})" for d in deps) or "False"
            lines.append(f"    {var} = ({expr})")
        elif name.startswith("same ") and len(deps) == 2:
            attr = name[len("same "):].strip()
            lines.append(f"    {var} = v{deps[0]}.same_property(v{deps[1]}, {attr!r})")
        elif name.startswith("different ") and len(deps) == 2:
            attr = name[len("different "):].strip()
            lines.append(f"    {var} = not v{deps[0]}.same_property(v{deps[1]}, {attr!r})")
        elif name == "count":
            lines.append(f"    {var} = str({dep_var}.count())")
        else:
            return None
        last_var = var

    if last_var is None:
        return None
    lines.append(f"    return bool_to_yesno({last_var}) if isinstance({last_var}, bool) else {last_var}")
    return "\n".join(lines)


_ALLOWED_AST_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Assign,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Call,
    ast.Attribute,
    ast.Constant,
    ast.List,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.Not,
    ast.IfExp,
    ast.Return,
)


def _validate_viper_ast(code: str) -> None:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed AST node in ViperGPT sandbox: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"Private attribute access disallowed: {node.attr}")


def run_vipergpt_style(
    state: SemanticState,
    program: Sequence[Mapping[str, Any]],
) -> BaselineExecResult:
    """Compile and execute a ViperGPT-style Python program in a restricted AST sandbox."""
    code = compile_program_to_viper_python(program)
    if code is None:
        return BaselineExecResult("vipergpt_style", "unexecutable", None, reason="compile_failed")
    try:
        _validate_viper_ast(code)
    except ValueError as exc:
        return BaselineExecResult("vipergpt_style", "unexecutable", None, generated_code=code, reason=str(exc))

    safe_globals: dict[str, Any] = {
        "__builtins__": {"bool": bool, "str": str, "isinstance": isinstance},
        "bool_to_yesno": lambda b: "yes" if b else "no",
    }
    local_ns: dict[str, Any] = {}
    try:
        exec(compile(code, "<vipergpt_sandbox>", "exec"), safe_globals, local_ns)  # noqa: S102
        fn = local_ns["execute_command"]
        raw_ans = fn(_FrozenImagePatch(state))
    except (ValueError, LookupError, AttributeError, TypeError) as exc:
        return BaselineExecResult("vipergpt_style", "abstained", None, generated_code=code, reason=str(exc))

    if raw_ans is None or str(raw_ans).strip() == "":
        return BaselineExecResult("vipergpt_style", "abstained", None, generated_code=code, reason="empty_result")
    return BaselineExecResult("vipergpt_style", "executed", str(raw_ans), generated_code=code)
