"""
Demo: STEP-level IR extraction for SAS and Python.

- SAS side input: list of Notes (type, body), grouped into Steps (step_id + notes)
- Python side input: python code with __SAS_STEP__("macro1.S01") markers
- Output: StepIR objects as dicts

Run:
  python demo_ir.py
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Tuple, Union


# =========================
# 1) IR SCHEMA
# =========================

OpType = str  # e.g. "READ", "FILTER", "JOIN", "GROUP_AGG", "SORT", "TRANSFORM", "WRITE", "OTHER"

@dataclass
class PredicateIR:
    column: Optional[str] = None
    op: Optional[str] = None
    value: Optional[Any] = None
    raw: Optional[str] = None

@dataclass
class AggIR:
    func: str
    column: Optional[str] = None
    alias: Optional[str] = None

@dataclass
class JoinIR:
    join_type: Optional[str] = None
    left_keys: List[str] = field(default_factory=list)
    right_keys: List[str] = field(default_factory=list)
    right_table: Optional[str] = None
    raw: Optional[str] = None

@dataclass
class StepIR:
    step_id: str
    op_types: List[OpType] = field(default_factory=list)
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    predicates: List[PredicateIR] = field(default_factory=list)
    derived_columns: List[Dict[str, str]] = field(default_factory=list)  # {"name":..., "expression":...}
    group_keys: List[str] = field(default_factory=list)
    aggregates: List[AggIR] = field(default_factory=list)
    sort_keys: List[str] = field(default_factory=list)
    write_target: Optional[str] = None
    signals: Dict[str, Any] = field(default_factory=dict)  # complexity, flags, etc.
    raw_refs: Dict[str, Any] = field(default_factory=dict)  # store raw snippets if needed


def _uniq_keep_order(xs: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


# =========================
# 2) SAS SIDE: NOTE + STEP INPUT TYPES
# =========================

@dataclass
class SasNote:
    note_type: str   # "PROC", "DATA", "STATEMENT", "MACRO", ...
    body: str

@dataclass
class SasStep:
    step_id: str
    notes: List[SasNote]


# =========================
# 3) SAS -> IR (rule + regex demo)
# =========================

_RE_WS = re.compile(r"\s+")
_RE_CREATE_TABLE = re.compile(r"create\s+table\s+(\w+)", re.I)
_RE_FROM = re.compile(r"\bfrom\s+(\w+)", re.I)
_RE_JOIN = re.compile(r"\b(join)\s+(\w+)", re.I)
_RE_LEFT_JOIN = re.compile(r"\bleft\s+join\s+(\w+)", re.I)
_RE_RIGHT_JOIN = re.compile(r"\bright\s+join\s+(\w+)", re.I)
_RE_INNER_JOIN = re.compile(r"\binner\s+join\s+(\w+)", re.I)
_RE_FULL_JOIN = re.compile(r"\bfull\s+join\s+(\w+)", re.I)
_RE_ON_KEYS = re.compile(r"\bon\s+([^\n;]+)", re.I)
_RE_WHERE = re.compile(r"\bwhere\s+([^\n;]+)", re.I)
_RE_GROUP_BY = re.compile(r"\bgroup\s+by\s+([^\n;]+)", re.I)
_RE_ORDER_BY = re.compile(r"\border\s+by\s+([^\n;]+)", re.I)

_RE_DATA_OUT = re.compile(r"^\s*data\s+(\w+)", re.I | re.M)
_RE_SET_IN = re.compile(r"\bset\s+(\w+)", re.I)
_RE_IF = re.compile(r"^\s*if\s+(.+?);", re.I | re.M)
_RE_ASSIGN = re.compile(r"^\s*(\w+)\s*=\s*(.+?);", re.M)

_RE_PROC_SORT = re.compile(r"proc\s+sort\b", re.I)
_RE_SORT_DATA = re.compile(r"\bdata\s*=\s*(\w+)", re.I)
_RE_SORT_OUT = re.compile(r"\bout\s*=\s*(\w+)", re.I)
_RE_BY = re.compile(r"^\s*by\s+(.+?);", re.I | re.M)

_RE_PROC_EXPORT = re.compile(r"proc\s+export\b", re.I)
_RE_OUTFILE = re.compile(r"\boutfile\s*=\s*(['\"]?)(.+?)\1", re.I)

def _norm_text(s: str) -> str:
    return _RE_WS.sub(" ", s.strip())

def _split_cols(expr: str) -> List[str]:
    # very rough: split by comma or space
    expr = expr.strip()
    expr = re.sub(r"[()]", " ", expr)
    parts = re.split(r"[,\s]+", expr)
    return [p for p in (x.strip() for x in parts) if p and p.lower() not in {"", "asc", "desc"}]

def sas_step_to_ir(step: SasStep) -> StepIR:
    ir = StepIR(step_id=step.step_id)
    complexity = 0

    for note in step.notes:
        body = note.body
        text = _norm_text(body)
        complexity += max(1, len(body) // 120)

        # ---- PROC SORT ----
        if note.note_type.upper() == "PROC" and _RE_PROC_SORT.search(body):
            ir.op_types.append("SORT")
            m_in = _RE_SORT_DATA.search(body)
            m_out = _RE_SORT_OUT.search(body)
            if m_in:
                ir.inputs.append(m_in.group(1))
            if m_out:
                ir.outputs.append(m_out.group(1))
            bys = _RE_BY.findall(body)
            if bys:
                # take last BY statement
                ir.sort_keys += _split_cols(bys[-1])

        # ---- PROC SQL (very rough) ----
        if note.note_type.upper() == "PROC" and "proc sql" in text.lower():
            # output table
            m_ct = _RE_CREATE_TABLE.search(body)
            if m_ct:
                out = m_ct.group(1)
                ir.outputs.append(out)
                ir.op_types.append("WRITE")

            # from / join / where / group / order
            m_from = _RE_FROM.search(body)
            if m_from:
                ir.inputs.append(m_from.group(1))
                ir.op_types.append("READ")

            # join type + right table
            join_type = None
            right_table = None
            if _RE_LEFT_JOIN.search(body):
                join_type = "LEFT"
                right_table = _RE_LEFT_JOIN.search(body).group(1)
            elif _RE_RIGHT_JOIN.search(body):
                join_type = "RIGHT"
                right_table = _RE_RIGHT_JOIN.search(body).group(1)
            elif _RE_FULL_JOIN.search(body):
                join_type = "FULL"
                right_table = _RE_FULL_JOIN.search(body).group(1)
            elif _RE_INNER_JOIN.search(body):
                join_type = "INNER"
                right_table = _RE_INNER_JOIN.search(body).group(1)
            else:
                m_j = _RE_JOIN.search(body)
                if m_j:
                    join_type = "INNER"  # default guess
                    right_table = m_j.group(2)

            if right_table:
                ir.op_types.append("JOIN")
                ir.inputs.append(right_table)
                # keys from ON clause (very rough)
                on = _RE_ON_KEYS.search(body)
                join = JoinIR(join_type=join_type, right_table=right_table, raw=on.group(1).strip() if on else None)
                if on:
                    # parse "a.id = b.id and a.k = b.k"
                    pairs = re.split(r"\band\b", on.group(1), flags=re.I)
                    for p in pairs:
                        m = re.search(r"(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)", p.strip())
                        if m:
                            join.left_keys.append(m.group(2))
                            join.right_keys.append(m.group(4))
                ir.raw_refs["join"] = asdict(join)

            w = _RE_WHERE.search(body)
            if w:
                ir.op_types.append("FILTER")
                ir.predicates.append(PredicateIR(raw=w.group(1).strip()))

            g = _RE_GROUP_BY.search(body)
            if g:
                ir.op_types.append("GROUP_AGG")
                ir.group_keys += _split_cols(g.group(1))

            o = _RE_ORDER_BY.search(body)
            if o:
                ir.op_types.append("SORT")
                ir.sort_keys += _split_cols(o.group(1))

        # ---- DATA step ----
        if note.note_type.upper() == "DATA":
            m_out = _RE_DATA_OUT.search(body)
            m_set = _RE_SET_IN.search(body)
            if m_out:
                ir.outputs.append(m_out.group(1))
                ir.op_types.append("WRITE")
            if m_set:
                ir.inputs.append(m_set.group(1))
                ir.op_types.append("READ")

            # IF
            ifs = _RE_IF.findall(body)
            if ifs:
                ir.op_types.append("FILTER")
                for c in ifs:
                    ir.predicates.append(PredicateIR(raw=_norm_text(c)))

            # Assignments (derived cols)
            assigns = _RE_ASSIGN.findall(body)
            if assigns:
                ir.op_types.append("TRANSFORM")
                for col, expr in assigns:
                    ir.derived_columns.append({"name": col.strip(), "expression": _norm_text(expr)})

        # ---- EXPORT ----
        if note.note_type.upper() == "PROC" and _RE_PROC_EXPORT.search(body):
            ir.op_types.append("EXPORT")
            out = _RE_OUTFILE.search(body)
            if out:
                ir.write_target = out.group(2)

    ir.op_types = _uniq_keep_order(ir.op_types)
    ir.inputs = _uniq_keep_order(ir.inputs)
    ir.outputs = _uniq_keep_order(ir.outputs)
    ir.sort_keys = _uniq_keep_order(ir.sort_keys)
    ir.group_keys = _uniq_keep_order(ir.group_keys)
    ir.signals["complexity"] = complexity
    ir.signals["source"] = "sas"
    return ir


# =========================
# 4) PYTHON -> IR (ast + marker)
# =========================

MARKER_FUNC = "__SAS_STEP__"

def _is_marker_expr(stmt: ast.stmt) -> Optional[str]:
    # matches: __SAS_STEP__("macro1.S01")
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        if isinstance(call.func, ast.Name) and call.func.id == MARKER_FUNC:
            if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                return call.args[0].value
    return None

def split_python_blocks_by_marker(py_code: str) -> Dict[str, List[ast.stmt]]:
    tree = ast.parse(py_code)
    blocks: Dict[str, List[ast.stmt]] = {}
    current_id: Optional[str] = None

    for stmt in tree.body:
        mid = _is_marker_expr(stmt)
        if mid is not None:
            current_id = mid
            blocks.setdefault(current_id, [])
            continue

        # allow global statements before first marker: ignore or store under "GLOBAL"
        if current_id is None:
            blocks.setdefault("GLOBAL", []).append(stmt)
        else:
            blocks[current_id].append(stmt)

    return blocks

def _get_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    return None

def _get_subscript_base_name(node: ast.Subscript) -> Optional[str]:
    # e.g. a[a["x"]>0] -> base "a"
    if isinstance(node.value, ast.Name):
        return node.value.id
    return None

def _extract_columns_from_subscript(node: ast.AST) -> List[str]:
    # try to find patterns like df["col"] inside expressions
    cols: List[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript):
            # df["col"]
            if isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
                cols.append(sub.slice.value)
    return cols

def python_block_to_ir(step_id: str, stmts: List[ast.stmt], original_code: str) -> StepIR:
    ir = StepIR(step_id=step_id)
    complexity = 0

    # helper: record op
    def add_op(op: str):
        ir.op_types.append(op)

    # helper: record in/out names for assignments
    def handle_assign_target(t: ast.AST) -> Optional[str]:
        if isinstance(t, ast.Name):
            return t.id
        return None

    for stmt in stmts:
        complexity += 1

        # Assignment: out = ...
        if isinstance(stmt, ast.Assign) and stmt.targets:
            out = handle_assign_target(stmt.targets[0])
            if out:
                ir.outputs.append(out)

            # READ base if value is Name or Subscript base
            val = stmt.value
            if isinstance(val, ast.Name):
                ir.inputs.append(val.id)
            if isinstance(val, ast.Subscript):
                base = _get_subscript_base_name(val)
                if base:
                    ir.inputs.append(base)

            # Detect FILTER via df[condition]
            if isinstance(val, ast.Subscript):
                add_op("FILTER")
                cols = _extract_columns_from_subscript(val.slice)
                for c in _uniq_keep_order(cols):
                    ir.predicates.append(PredicateIR(column=c, raw=f"uses column {c} in filter"))

            # Detect Call patterns: merge/groupby/sort_values/assign/to_*
            if isinstance(val, ast.Call):
                _classify_call_into_ir(val, ir, original_code)

        # Expression statement: could be df.to_csv(...) etc.
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            _classify_call_into_ir(stmt.value, ir, original_code)

    ir.op_types = _uniq_keep_order(ir.op_types)
    ir.inputs = _uniq_keep_order(ir.inputs)
    ir.outputs = _uniq_keep_order(ir.outputs)
    ir.sort_keys = _uniq_keep_order(ir.sort_keys)
    ir.group_keys = _uniq_keep_order(ir.group_keys)
    ir.signals["complexity"] = complexity
    ir.signals["source"] = "python"
    return ir

def _call_func_name(call: ast.Call) -> Tuple[Optional[str], Optional[str]]:
    """
    Return (base_name, attr_name) for calls like:
      df.merge(...) -> ("df", "merge")
      pd.read_csv(...) -> ("pd", "read_csv")
      merge(...) -> (None, "merge") if ast.Name
    """
    if isinstance(call.func, ast.Attribute):
        base = _get_name(call.func.value)
        return base, call.func.attr
    if isinstance(call.func, ast.Name):
        return None, call.func.id
    return None, None

def _kw_value_str(kw: ast.keyword) -> Optional[str]:
    if isinstance(kw.value, ast.Constant):
        return str(kw.value.value)
    if isinstance(kw.value, ast.List):
        vals = []
        for e in kw.value.elts:
            if isinstance(e, ast.Constant):
                vals.append(str(e.value))
        return vals if vals else None
    return None

def _classify_call_into_ir(call: ast.Call, ir: StepIR, original_code: str) -> None:
    base, func = _call_func_name(call)
    if func is None:
        return

    # pandas-like ops
    if func in {"merge", "join"}:
        ir.op_types.append("JOIN")
        if base:
            ir.inputs.append(base)
        # try capture right table from first arg
        if call.args and isinstance(call.args[0], ast.Name):
            ir.inputs.append(call.args[0].id)
            ir.raw_refs.setdefault("join", {})["right_table"] = call.args[0].id

        # keys
        join_type = None
        left_on: List[str] = []
        right_on: List[str] = []
        on: List[str] = []

        for kw in call.keywords:
            if kw.arg == "how" and isinstance(kw.value, ast.Constant):
                join_type = str(kw.value.value).upper()
            if kw.arg == "on":
                v = _kw_value_str(kw)
                if isinstance(v, list):
                    on += v
                elif isinstance(v, str):
                    on += [v]
            if kw.arg == "left_on":
                v = _kw_value_str(kw)
                if isinstance(v, list):
                    left_on += v
                elif isinstance(v, str):
                    left_on += [v]
            if kw.arg == "right_on":
                v = _kw_value_str(kw)
                if isinstance(v, list):
                    right_on += v
                elif isinstance(v, str):
                    right_on += [v]

        if on and not left_on and not right_on:
            left_on = on[:]
            right_on = on[:]

        ir.raw_refs.setdefault("join", {})
        ir.raw_refs["join"]["join_type"] = join_type
        ir.raw_refs["join"]["left_keys"] = _uniq_keep_order(left_on)
        ir.raw_refs["join"]["right_keys"] = _uniq_keep_order(right_on)

    elif func == "groupby":
        ir.op_types.append("GROUP_AGG")
        if base:
            ir.inputs.append(base)
        # group keys from args or by=
        keys: List[str] = []
        if call.args:
            a0 = call.args[0]
            if isinstance(a0, ast.List):
                for e in a0.elts:
                    if isinstance(e, ast.Constant) and isinstance(e.value, str):
                        keys.append(e.value)
            elif isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                keys.append(a0.value)
        for kw in call.keywords:
            if kw.arg in {"by"}:
                v = _kw_value_str(kw)
                if isinstance(v, list):
                    keys += v
                elif isinstance(v, str):
                    keys += [v]
        ir.group_keys += _uniq_keep_order(keys)

    elif func in {"agg", "aggregate"}:
        ir.op_types.append("GROUP_AGG")
        # hard to parse dict/lambda deeply in demo; just mark presence
        ir.raw_refs.setdefault("agg", {})["present"] = True

    elif func in {"sort_values", "sort"}:
        ir.op_types.append("SORT")
        if base:
            ir.inputs.append(base)
        keys: List[str] = []
        if call.args:
            a0 = call.args[0]
            if isinstance(a0, ast.List):
                for e in a0.elts:
                    if isinstance(e, ast.Constant) and isinstance(e.value, str):
                        keys.append(e.value)
            elif isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                keys.append(a0.value)
        ir.sort_keys += _uniq_keep_order(keys)

    elif func in {"assign"}:
        ir.op_types.append("TRANSFORM")
        if base:
            ir.inputs.append(base)
        # derived columns from keywords: df.assign(newcol=...)
        for kw in call.keywords:
            if kw.arg:
                ir.derived_columns.append({"name": kw.arg, "expression": f"<expr:{type(kw.value).__name__}>"})

    elif func in {"to_csv", "to_parquet", "to_sql", "to_excel"}:
        ir.op_types.append("WRITE")
        if base:
            ir.inputs.append(base)
        # write target first arg if constant
        if call.args and isinstance(call.args[0], ast.Constant):
            ir.write_target = str(call.args[0].value)

    elif func.startswith("read_") or func in {"read_csv", "read_parquet", "read_excel"}:
        ir.op_types.append("READ")

    # fallback: detect filters if call includes query()
    elif func == "query":
        ir.op_types.append("FILTER")
        if base:
            ir.inputs.append(base)
        if call.args and isinstance(call.args[0], ast.Constant):
            ir.predicates.append(PredicateIR(raw=str(call.args[0].value)))

    else:
        # other calls: ignore or tag OTHER
        ir.op_types.append("OTHER")


# =========================
# 5) DEMO MAIN
# =========================

def demo():
    # ---- Demo SAS steps (you will replace these with your real AST->Steps output) ----
    sas_steps = [
        SasStep(
            step_id="macro1.S01",
            notes=[
                SasNote("PROC", r"""
proc sql;
  create table t1 as
  select * from a
  where x > 0;
quit;
""")
            ]
        ),
        SasStep(
            step_id="macro1.S02",
            notes=[
                SasNote("DATA", r"""
data t2;
  set t1;
  y = x * 2;
run;
""")
            ]
        ),
        SasStep(
            step_id="macro1.S03",
            notes=[
                SasNote("PROC", r"""
proc sort data=t2 out=out;
  by id;
run;
"""),
                SasNote("PROC", r"""
proc export data=out outfile="out.csv";
run;
""")
            ]
        ),
    ]

    # ---- Demo Python code with markers ----
    py_code = r'''
import pandas as pd

__SAS_STEP__("macro1.S01")
t1 = a[a["x"] > 0].copy()

__SAS_STEP__("macro1.S02")
t2 = t1.assign(y=lambda df: df["x"] * 2)

__SAS_STEP__("macro1.S03")
out = t2.sort_values(["id"])
out.to_csv("out.csv", index=False)
'''

    print("\n=== SAS IR ===")
    sas_irs = [sas_step_to_ir(s) for s in sas_steps]
    for ir in sas_irs:
        print(asdict(ir))

    print("\n=== PY IR ===")
    blocks = split_python_blocks_by_marker(py_code)
    py_irs: List[StepIR] = []
    for sid, stmts in blocks.items():
        if sid == "GLOBAL":
            continue
        py_irs.append(python_block_to_ir(sid, stmts, py_code))
    for ir in py_irs:
        print(asdict(ir))


if __name__ == "__main__":
    demo()
