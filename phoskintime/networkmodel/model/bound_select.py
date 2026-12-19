"""Per-parameter bounds and fixed values on top of the bound rules (owner decision 2026-12-19).

The bound rules of ``[[parameters]]`` (``model.bound_rules``) give one box per parameter group. ``[[bounds]]``
entries of the mechanism file, and an optional table (``[networkmodel] bounds_table``, a CSV), narrow or replace it for
single parameters, or hold them at a value:

```toml
[[bounds]]
symbol = "E"                                   # the group's SBML name or its id (E_i): every E parameter
lower = "1e-4"
upper = "5"
reason = "dephosphorylation faster than 5/min not plausible here"

[[bounds]]
symbol = "Dp"
select = { edge = { kinase = "AKT1" } }        # the sites AKT1 phosphorylates
upper = "0.2"
reason = "..."

[[bounds]]
id = "E_TP53"                                  # one parameter (SBML id or parameter name E_i[TP53])
fix = 0.3                                      # held at this value: not estimated
reason = "..."
```

Selectors (``select``; keys are AND-ed, a list value is OR-ed): ``protein`` (the protein a parameter belongs to; for
a per-kinase group, the kinase), ``site`` (``S15`` or ``TP53_S15``), ``kinase`` (per-kinase groups), ``id`` (a glob
on the SBML id), ``id_regex`` (a regular expression, ``re.search``, on the SBML id), ``tag`` (the group's tags) and
``edge = { kinase = ... }`` (site parameters whose site has an edge from the kinase in the weight matrix).

Values are numbers or expressions in the bound-rule vocabulary (``model.bound_rules.VOCABULARY``) and
``<group>.lower|upper`` (the rule's box of a group). One side may be given alone; the other is inherited.

Levels: an ``id`` entry is level 1 (instance), an entry with ``select`` level 2 (selector), one with only ``symbol``
level 3 (symbol), the rule level 4. The most specific level wins for each side; at equal level a table row wins over
the file. In the table, a row whose ``id`` is exact is level 1, a glob (``*?[``) or ``re:<regex>`` level 2.

A ``fix`` holds the parameter at its value (lower = upper = start; it is not estimated and has no prior term). A bound
at a more specific level than a fix replaces it, and a fix at a more specific level replaces the bounds.

Errors: an entry or table row that matches no parameter; two entries of the same level and source that give a
parameter different values; lower >= upper after resolution; a fix that is not > 0 (θ is log / softplus).

Entry points: ``parse_entries`` (the loader), ``read_table``, ``describe`` (the parameters), ``resolve``.
"""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LEVELS = {1: "instance", 2: "selector", 3: "symbol", 4: "rule"}
_KEYS = {"symbol", "select", "id", "lower", "upper", "fix", "reason"}
_SELECT = {"protein", "site", "kinase", "id", "id_regex", "tag", "edge"}
_TABLE_COLUMNS = ("id", "lower", "upper", "fix", "reason")


class BoundSelectError(ValueError):
    """A ``[[bounds]]`` entry or bounds-table row the library cannot use (the message names it)."""


@dataclass(frozen=True)
class Entry:
    """One ``[[bounds]]`` entry or table row."""

    where: str                      # "<file> [[bounds]] #n" or "<table> row n"
    source: str                     # "file" or "table"
    level: int                      # 1 instance, 2 selector, 3 symbol
    symbol: str | None = None
    select: dict = field(default_factory=dict)
    id: str | None = None
    lower: object = None            # model.expressions.Expression or None
    upper: object = None
    fix: object = None
    reason: str = ""

    def values(self) -> dict:
        return {k: getattr(self, k).text for k in ("lower", "upper", "fix") if getattr(self, k) is not None}


@dataclass(frozen=True)
class Param:
    """One parameter of θ, as the selectors see it."""

    index: int
    name: str                       # E_i[TP53]
    sbml: str                       # E_TP53
    group: object                   # parameter_table.Group
    protein: str | None = None
    site: str | None = None
    kinase: str | None = None
    edge_kinases: frozenset = frozenset()


# ---- parsing --------------------------------------------------------------------------------------------------------
def _value(x, what: str):
    from phoskintime.networkmodel.model import bound_rules as br
    from phoskintime.networkmodel.model.expressions import ExpressionError, parse

    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float, str)):
        raise BoundSelectError(f"{what}: {x!r} is not a number or an expression")
    text = repr(float(x)) if not isinstance(x, str) else x.strip()
    if not text:
        return None
    try:
        e = parse(text)
    except ExpressionError as err:
        raise BoundSelectError(f"{what}: {err}") from None
    for n in e.names:
        if "." in n:
            if n.split(".", 1)[1] not in ("lower", "upper"):
                raise BoundSelectError(f"{what}: {n!r}: a reference is <group>.lower or <group>.upper")
        elif n not in br.VOCABULARY:
            raise BoundSelectError(f"{what}: unknown name {n!r}; the vocabulary is {sorted(br.VOCABULARY)} and "
                                   "<group>.lower|upper")
    return e


def _strings(v, what: str) -> tuple:
    vals = v if isinstance(v, list) else [v]
    if not vals or not all(isinstance(x, str) and x for x in vals):
        raise BoundSelectError(f"{what} must be a name or a non-empty list of names, got {v!r}")
    return tuple(vals)


def _select(sel, what: str) -> dict:
    if not isinstance(sel, dict) or not sel:
        raise BoundSelectError(f"{what}: select must be a non-empty table")
    extra = sorted(set(sel) - _SELECT)
    if extra:
        raise BoundSelectError(f"{what}: unknown selector(s) {extra}; allowed {sorted(_SELECT)}")
    out = {}
    for k, v in sel.items():
        if k == "edge":
            if not isinstance(v, dict) or set(v) != {"kinase"}:
                raise BoundSelectError(f"{what}: edge must be {{ kinase = <name or list> }}, got {v!r}")
            out[k] = {"kinase": _strings(v["kinase"], f"{what}: edge.kinase")}
        else:
            out[k] = _strings(v, f"{what}: select.{k}")
            if k == "id_regex":
                for r in out[k]:
                    try:
                        re.compile(r)
                    except re.error as err:
                        raise BoundSelectError(f"{what}: id_regex {r!r}: {err}") from None
    return out


def _entry(e: dict, where: str, source: str) -> Entry:
    extra = sorted(set(e) - _KEYS)
    if extra:
        raise BoundSelectError(f"{where}: unknown key(s) {extra}; allowed {sorted(_KEYS)}")
    lower, upper, fix = (_value(e.get(k), f"{where}: {k}") for k in ("lower", "upper", "fix"))
    if lower is None and upper is None and fix is None:
        raise BoundSelectError(f"{where}: give lower, upper or fix")
    if fix is not None and (lower is not None or upper is not None):
        raise BoundSelectError(f"{where}: fix holds the parameter; it takes no lower or upper")
    reason = e.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise BoundSelectError(f"{where}: reason is required (why this parameter's bounds differ from the rule)")
    symbol, sel, pid = e.get("symbol"), e.get("select"), e.get("id")
    if pid is not None:
        if not isinstance(pid, str) or not pid or symbol is not None or sel is not None:
            raise BoundSelectError(f"{where}: id names one parameter (SBML id or parameter name), without symbol or "
                                   "select")
        return Entry(where, source, 1, id=pid, lower=lower, upper=upper, fix=fix, reason=reason.strip())
    if symbol is not None and (not isinstance(symbol, str) or not symbol):
        raise BoundSelectError(f"{where}: symbol must be a group's SBML name or id, got {symbol!r}")
    if sel is None and symbol is None:
        raise BoundSelectError(f"{where}: give symbol, select or id")
    return Entry(where, source, 2 if sel is not None else 3, symbol=symbol,
                 select=_select(sel, where) if sel is not None else {}, lower=lower, upper=upper, fix=fix,
                 reason=reason.strip())


def parse_entries(entries, where: str) -> tuple:
    """The ``[[bounds]]`` entries of a mechanism file (raises BoundSelectError naming ``where`` and the entry)."""
    if not isinstance(entries, list):
        raise BoundSelectError(f"{where}: [[bounds]] must be an array of tables")
    out = []
    for n, e in enumerate(entries, start=1):
        if not isinstance(e, dict):
            raise BoundSelectError(f"{where}: [[bounds]] #{n} must be a table")
        out.append(_entry(e, f"{where}: [[bounds]] #{n}", "file"))
    return tuple(out)


def read_table(path) -> tuple[tuple, dict]:
    """The rows of a bounds table (CSV with the columns ``id, lower, upper, fix, reason``; ``fix`` optional), and its
    record (path, sha256)."""
    p = Path(path)
    if not p.is_file():
        raise BoundSelectError(f"bounds_table {str(path)!r} not found")
    raw = p.read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    cols = set(rows[0]) if rows else set()
    missing = {"id", "reason"} - cols
    if missing or not ({"lower", "upper", "fix"} & cols):
        raise BoundSelectError(f"bounds_table {p}: needs the columns id, reason and lower/upper/fix, got "
                               f"{sorted(cols)}")
    extra = sorted(cols - set(_TABLE_COLUMNS))
    if extra:
        raise BoundSelectError(f"bounds_table {p}: unknown column(s) {extra}; allowed {list(_TABLE_COLUMNS)}")
    out = []
    for n, r in enumerate(rows, start=2):  # line numbers of the file (header is line 1)
        where = f"bounds_table {p.name} row {n}"
        rid = (r.get("id") or "").strip()
        if not rid:
            raise BoundSelectError(f"{where}: id is empty")
        e = {k: r[k] for k in ("lower", "upper", "fix", "reason") if k in r and (r[k] or "").strip()}
        if rid.startswith("re:"):
            e["select"] = {"id_regex": rid[3:]}
        elif any(c in rid for c in "*?["):
            e["select"] = {"id": rid}
        else:
            e["id"] = rid
        out.append(_entry(e, where, "table"))
    return tuple(out), {"path": str(p.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "rows": len(out)}


# ---- the parameters -------------------------------------------------------------------------------------------------
def describe(table, slices, idx, W=None, *, threshold: float = 1e-12) -> list[Param]:
    """One Param per element of θ (the groups of ``slices`` in θ order; the prior's hyperparameters left out).

    ``W``: the kinase-site weight matrix (sites x kinases) for ``edge``; an entry counts as an edge if
    |W| > ``threshold`` · max(1, max |W|) (the zero-influence rule, N24).
    """
    tab = table.with_aux(slices)
    site_row = {(p, s): i for i, (p, s) in enumerate((p, s) for p, ss in zip(idx.proteins, idx.sites) for s in ss)}
    edges = {}
    if W is not None:
        M = np.abs(W.toarray() if hasattr(W, "toarray") else np.asarray(W, dtype=float))
        tol = float(threshold) * max(1.0, float(M.max()) if M.size else 0.0)
        kin = list(map(str, idx.kinases))
        edges = {key: frozenset(kin[j] for j in np.nonzero(M[i] > tol)[0]) for key, i in site_row.items()
                 if i < M.shape[0]}
    out = []
    for gid, sl in slices.items():
        if gid not in tab.ids:
            continue  # the prior's hyperparameters (fit.problem.finalize)
        g = tab.group(gid)
        ents, names, ids = tab.entities(g, idx), tab.names_of(g, idx), tab.sbml_ids_of(g, idx)
        start = sl.start
        if len(ents) != sl.stop - sl.start:
            raise BoundSelectError(f"group {gid}: {len(ents)} entities for a θ slice of {sl.stop - sl.start}")
        for j, (e, name, sid_) in enumerate(zip(ents, names, ids)):
            kw = {}
            if g.per == "protein":
                kw["protein"] = str(e)
            elif g.per == "kinase":
                kw["protein"] = kw["kinase"] = str(e)
            elif g.per == "site":
                kw["protein"], kw["site"] = str(e[0]), str(e[1])
                kw["edge_kinases"] = edges.get(e, frozenset())
            out.append(Param(index=start + j, name=name, sbml=sid_, group=g, **kw))
    return out


def _any(want, have) -> bool:
    return have is not None and str(have) in want


def matches(entry: Entry, p: Param) -> bool:
    """Whether an entry selects a parameter."""
    if entry.level == 1:
        return entry.id in (p.sbml, p.name)
    if entry.symbol is not None and entry.symbol not in (p.group.sbml, p.group.id):
        return False
    for k, want in entry.select.items():
        if k == "protein" and not _any(want, p.protein):
            return False
        if k == "kinase" and not _any(want, p.kinase):
            return False
        if k == "site" and not (p.site is not None and (p.site in want or f"{p.protein}_{p.site}" in want)):
            return False
        if k == "id" and not any(fnmatch.fnmatchcase(p.sbml, pat) for pat in want):
            return False
        if k == "id_regex" and not any(re.search(r, p.sbml) for r in want):
            return False
        if k == "tag" and not any(t in p.group.tags for t in want):
            return False
        if k == "edge" and not (p.site is not None and set(want["kinase"]) & p.edge_kinases):
            return False
    return True


# ---- resolution -----------------------------------------------------------------------------------------------------
@dataclass
class Resolved:
    """The resolved bounds of every parameter (physical values)."""

    lower: np.ndarray
    upper: np.ndarray
    fixed: dict                     # θ index -> physical value
    rows: list                      # one per parameter: parameter, sbml_id, lower, upper, fixed, level, source, reason
    entries: list                   # the entries and the parameters each matched
    table: dict | None = None

    @property
    def touched(self) -> list[int]:
        return [r["index"] for r in self.rows if r["level"] != "rule"]


def _eval(e, ctx, what: str) -> float:
    from phoskintime.networkmodel.model.expressions import ExpressionError

    try:
        v = float(e.evaluate(ctx))
    except (ExpressionError, TypeError, ValueError, ArithmeticError) as err:
        raise BoundSelectError(f"{what}: {e.text!r}: {err}") from None
    if not math.isfinite(v):
        raise BoundSelectError(f"{what}: {e.text!r} evaluates to {v}")
    return v


def resolve(entries, params, group_bounds: dict, quantities, *, table: dict | None = None) -> Resolved:
    """Resolve the entries over the parameters.

    Args:
        entries: Entry objects (the file's, then the table's).
        params: ``describe``'s Params.
        group_bounds (dict): group -> (lower, upper), the bound rules' boxes (physical).
        quantities: ``bound_rules.Quantities`` (the vocabulary's values).
        table (dict | None): The table's record (``read_table``).

    Raises:
        BoundSelectError: See the module docstring.
    """
    n = max([p.index for p in params], default=-1) + 1
    lower, upper = np.full(n, np.nan), np.full(n, np.nan)
    ctx = dict(quantities.values) if quantities is not None else {}
    for g, (lo, hi) in group_bounds.items():
        ctx[g] = {"lower": float(lo), "upper": float(hi)}
    hits = {i: [] for i in range(len(entries))}
    for i, e in enumerate(entries):
        hits[i] = [p for p in params if matches(e, p)]
        if not hits[i]:
            raise BoundSelectError(f"{e.where}: matches no parameter of the model")
    evaluated = [{k: _eval(getattr(e, k), ctx, f"{e.where}: {k}") for k in ("lower", "upper", "fix")
                  if getattr(e, k) is not None} for e in entries]
    for i, v in enumerate(evaluated):
        if "fix" in v and not v["fix"] > 0:
            raise BoundSelectError(f"{entries[i].where}: fix = {v['fix']:g}; a fitted parameter is > 0 (θ is log / "
                                   "softplus)")
    rows, fixed = [], {}
    for p in params:
        lo, hi = map(float, group_bounds[p.group.id]) if p.group.id in group_bounds else (np.nan, np.nan)
        state = {"lower": lo, "upper": hi, "fix": None}
        how = {"lower": ("rule", "bound rule"), "upper": ("rule", "bound rule"), "fix": None}
        reason = {"lower": "", "upper": "", "fix": ""}
        for level in (3, 2, 1):
            for source in ("file", "table"):
                mine = [i for i, e in enumerate(entries) if e.level == level and e.source == source and p in hits[i]]
                if not mine:
                    continue
                for side in ("lower", "upper", "fix"):
                    given = [(i, evaluated[i][side]) for i in mine if side in evaluated[i]]
                    if len({v for _, v in given}) > 1:
                        a, b = given[0][0], next(i for i, v in given if v != given[0][1])
                        raise BoundSelectError(f"{p.name}: {entries[a].where} and {entries[b].where} give {side} "
                                               f"{given[0][1]:g} and {evaluated[b][side]:g} at the same level "
                                               f"({LEVELS[level]}, {source})")
                    if given:
                        i, v = given[0]
                        tag = (LEVELS[level], entries[i].where)
                        if side == "fix":
                            state["fix"], how["fix"], reason["fix"] = v, tag, entries[i].reason
                        else:
                            state[side], how[side], reason[side] = v, tag, entries[i].reason
                            state["fix"] = how["fix"] = None  # a more specific bound replaces a fix
                fixes = [i for i in mine if "fix" in evaluated[i]]
                bounds_ = [i for i in mine if "fix" not in evaluated[i]]
                if fixes and bounds_:
                    raise BoundSelectError(f"{p.name}: {entries[fixes[0]].where} fixes it and "
                                           f"{entries[bounds_[0]].where} bounds it at the same level "
                                           f"({LEVELS[level]}, {source})")
        if state["fix"] is not None:
            fixed[p.index] = state["fix"]
            level, src = how["fix"]
            why = reason["fix"]
        else:
            touched = [how[s] for s in ("lower", "upper") if how[s][0] != "rule"]
            if touched and not state["lower"] < state["upper"]:
                raise BoundSelectError(f"{p.name}: lower {state['lower']:g} >= upper {state['upper']:g} after "
                                       f"{', '.join(dict.fromkeys(w for _, w in touched))}")
            best = min(touched, key=lambda t: [k for k, v in LEVELS.items() if v == t[0]][0]) if touched else \
                ("rule", "bound rule")
            level, src = best
            why = "; ".join(dict.fromkeys(r for r in (reason["lower"], reason["upper"]) if r))
        lower[p.index], upper[p.index] = state["lower"], state["upper"]
        rows.append({"index": p.index, "parameter": p.name, "sbml_id": p.sbml, "lower": state["lower"],
                     "upper": state["upper"], "fixed": state["fix"], "level": level, "source": src, "reason": why})
    used = [{"entry": e.where, "level": LEVELS[e.level], "source": e.source, **e.values(), "reason": e.reason,
             "parameters": [p.name for p in hits[i]]} for i, e in enumerate(entries)]
    return Resolved(lower=lower, upper=upper, fixed=fixed, rows=rows, entries=used, table=table)
