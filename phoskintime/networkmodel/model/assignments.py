"""The derived quantities of a model: ``[[assignments]]`` of the mechanism file (KNOWN_ISSUES V50).

An assignment is an SBML assignment rule, one per entity of its scope:

```toml
[[assignments]]
id = "S"                 # the site's kinase inflow: S_<gene>_<site>
per = "site"             # protein | site | kinase | global
formula = "sum(site_kinases, ({w}) * {K})"
```

The formula is SBML L3 infix (as the rate laws) with ``{name}`` placeholders and aggregations over the edges of the
network. It is text: it is expanded into plain SBML, never executed as Python.

Placeholders (``{name}``): the entity (``{gene}``, ``{site}``, ``{kinase}``), the parameter groups of the scope and
above by their id (``{A}`` -> ``A_<gene>``, ``{tf_scale}`` -> ``tf_scale``, ``{E}`` -> ``E_<gene>_<site>``), the
assignments of the scope and above by their id (``{TFinput}`` -> ``TFinput_<gene>``), the protein's species ``{R}``
and ``{P}`` (forms ``singletons``/``prefixes``) or ``{M0}`` (``subsets``), and, per protein, ``{deg}``: the TF degree
normalisation (the sum of abs(w) of the gene's regulators).

Aggregations: ``sum(<set>, <term>)`` (terms joined by ``+``, ``0`` when the set is empty) and ``prod(<set>, <term>)``
(joined by ``*``, ``1`` when empty). The expansion is put in parentheses unless it is the whole formula or already the sole
content of a pair of parentheses. The term reads the edge's own placeholders. An optional sign filter keeps the
edges with a positive or negative weight: ``sum(regulators[w > 0], ...)``, ``sum(site_kinases[w < 0], ...)``.

- ``site_kinases`` (per site): the kinases of the site (W): ``{w}`` (the weight), ``{abs_w}``, ``{K}`` (the
  kinase's drive), ``{kinase}``, and ``{kinase.<id>}``: the per-protein assignment ``<id>`` of the kinase's own
  protein when the kinase is a protein of the model, else ``1``.
- With the weight-smoothing λ fitted, ``site_kinases`` and ``regulators`` run over the edges of both targets and
  add ``{w0}`` and ``{w1}`` (``{w}``: the weight at the fitted λ); ``{lambda_kin}`` / ``{lambda_tf}`` are the λ.
- ``regulators`` (per protein): the TFs of the gene (the TF matrix): ``{w}``, ``{abs_w}``, ``{driver}`` (the TF's
  activity: its protein total, its kinase drive for a TF that is a kinase, or its data drive), ``{source}``.
- ``forms`` (per protein): the protein's forms: ``{state}``.
- ``site_forms`` (per site): the forms that carry the site (model.forms ``forms_with_site``): ``{state}``.
- ``sites`` (per protein): the protein's sites: ``{site}``, ``{x}`` (the site's occupancy: the sum of the forms that
  carry it), ``{x0}`` (its initial amount, a number) and the site's own parameters and assignments (``{Dp}``, ``{S}``).

Per protein, ``{R0}`` and ``{P0}`` are the initial amounts (numbers) of the mRNA and of the first form.

Numbers are written as PhosKinTime writes them (``exchange.sbml.num``). A file without ``[[assignments]]`` gets
``DEFAULT``: v0.7.1's S, Ptotal, TFinput, q and synth; a file that declares one of these ids replaces it, and new ids
add assignments. The reactions read the assignments by id (``{S}``, ``{synth}``).

``K`` (per kinase) is the kinase's activity, read by ``site_kinases`` as ``{K}``; the default is ``{ck} * {drive}``,
``{drive}`` being the ``kinase_drive`` input (its data, or ``[[inputs]]``). A file's K must keep ``{ck}`` as a factor
(inhibit and knockout experiments scale it). Per kinase, ``{protein.<id>}`` is the per-protein assignment ``<id>`` of
the kinase's own protein, and ``if_protein(a, b)`` is ``a`` for a kinase that is a protein of the model and ``b``
otherwise, chosen when the model is compiled (``{protein.<id>}`` exists only in ``a``):
``K = "{ck} * if_protein({protein.act}, {drive})"`` drives a modelled kinase by its own forms and the others by
their data.

Entry points: ``parse_assignments`` (the loader), ``expand`` (make_plan), ``DEFAULT``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PER = ("protein", "site", "kinase", "global")
#: edge set -> (scope it is read in, its placeholders)
SETS = {
    "site_kinases": ("site", ("w", "abs_w", "K", "kinase")),
    "regulators": ("protein", ("w", "abs_w", "driver", "source")),
    "forms": ("protein", ("state",)),
    "site_forms": ("site", ("state",)),
    "sites": ("protein", ("site", "x", "x0")),
}
_KEYS = {"id", "per", "formula", "doc", "export", "unit", "where", "delay"}
#: the most stages a delay chain may have (T2.3): each is one ODE state per entity
MAX_STAGES = 50
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_AGG = re.compile(r"\b(sum|prod)\(")
_FILTER = re.compile(r"^\s*([A-Za-z_]+)\s*(?:\[\s*w\s*([<>])\s*0\s*\])?\s*$")
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)\}")


class AssignmentError(ValueError):
    """An ``[[assignments]]`` entry the library cannot use."""


@dataclass(frozen=True)
class Assignment:
    """One ``[[assignments]]`` entry."""

    id: str
    per: str
    formula: str
    doc: str = field(default="", compare=False)
    export: bool = field(default=False, compare=False)
    unit: str = field(default="", compare=False)
    #: "kinase": only for the proteins that are kinases of the network (and their sites)
    where: str = ""
    #: T2.3 (#83): (mean, stages) when the assignment is its formula delayed by a chain of ``stages`` first-order
    #: stages with mean delay ``mean`` (a formula, in min; the linear chain trick); () for a plain assignment
    delay: tuple = ()


#: v0.7.1's derived quantities, written as assignments (exchange.sbml.make_plan expands them to its strings)
DEFAULT = (
    Assignment("K", "kinase", "{ck} * {drive}",
               "the kinase's activity: its gain times its drive (the kinase_drive input)", unit="per_min"),
    Assignment("S", "site", "sum(site_kinases, ({w}) * {K})",
               "the site's kinase inflow: the W-weighted sum of its kinases' drives", export=True, unit="per_min"),
    Assignment("Ptotal", "protein", "sum(forms, {state})", "the protein's total: the sum of its forms"),
    Assignment("TFinput", "protein", "(sum(regulators, ({w}) * {driver})) / ({deg})",
               "the TF input: the degree-normalised signed sum of the regulators' activities"),
    Assignment("q", "protein", "{TFinput} / (1 + abs({TFinput}))", "the bounded TF input"),
    Assignment("synth", "protein",
               "piecewise({A} * (1 + {tf_scale} * {q} / (1 + {q} + 0.000001)), geq({q}, 0), "
               "{A} / (1 + {tf_scale} * abs({q})))",
               "the mRNA synthesis rate: activation for q >= 0, repression below", export=True, unit="per_min"),
)
SHIPPED = {a.id: a for a in DEFAULT}
#: the ids the shipped reactions read
REQUIRED = ("K", "S", "synth")


def _scan(formula: str, known=None):
    """Yield (start, end, op, set_name, filter_sign, term) of each top-level aggregation of ``formula``; ``known``:
    set name -> (scope, placeholders), default ``SETS`` (a file's own edge sets add theirs: model.edges)."""
    known = SETS if known is None else known
    pos = 0
    while True:
        m = _AGG.search(formula, pos)
        if m is None:
            return
        depth, i, comma = 1, m.end(), None
        while i < len(formula) and depth:
            c = formula[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == "," and depth == 1 and comma is None:
                comma = i
            i += 1
        if depth or comma is None:
            raise AssignmentError(f"{formula!r}: {m.group(1)}( needs a set and a term: {m.group(1)}(<set>, <term>)")
        head = _FILTER.match(formula[m.end():comma])
        if head is None or head.group(1) not in known:
            raise AssignmentError(f"{formula!r}: {m.group(1)}( reads one of the sets {sorted(known)} with an optional "
                                  f"[w > 0] or [w < 0], got {formula[m.end():comma].strip()!r}")
        yield m.start(), i, m.group(1), head.group(1), head.group(2), formula[comma + 1: i - 1].strip()
        pos = i


def _if_protein(formula: str, is_protein: bool) -> str:
    """``if_protein(a, b)``, chosen when the model is compiled: ``a`` for a kinase that is a protein of the model,
    else ``b``."""
    out, pos = [], 0
    while True:
        i = formula.find("if_protein(", pos)
        if i < 0:
            return "".join(out) + formula[pos:]
        if i and (formula[i - 1].isalnum() or formula[i - 1] == "_"):
            out.append(formula[pos: i + 11])
            pos = i + 11
            continue
        depth, j, comma = 1, i + 11, None
        while j < len(formula) and depth:
            c = formula[j]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == "," and depth == 1 and comma is None:
                comma = j
            j += 1
        if depth or comma is None:
            raise AssignmentError(f"{formula!r}: if_protein needs two arguments: if_protein(<a>, <b>)")
        a, b = formula[i + 11: comma].strip(), formula[comma + 1: j - 1].strip()
        out.append(formula[pos:i])
        out.append(f"({_if_protein(a if is_protein else b, is_protein)})")
        pos = j


def expand(formula: str, env: dict, sets: dict, *, num=str) -> str:
    """The plain SBML text of ``formula`` for one entity.

    Args:
        formula: The assignment's formula.
        env: Placeholder -> SBML text of the entity's scope.
        sets: Set name -> list of edges (dicts: ``w`` (a number), and the set's other placeholders as text).
        num: How a weight is written (``exchange.sbml.num``).
    """
    if "if_protein(" in formula:
        formula = _if_protein(formula, bool(env.get("__protein__")))
    out, last = [], 0
    known = {**SETS, **{k: ("", ()) for k in sets if k not in SETS}}
    for start, end, op, name, sign, term in _scan(formula, known):
        if name not in sets:
            raise AssignmentError(f"{formula!r}: the set {name!r} is read per {known[name][0] or 'its target'}, "
                                  "not here")
        items = [e for e in sets[name]
                 if sign is None or (sign == ">" and float(e.get("w", 0)) > 0) or (sign == "<" and float(e.get("w", 0)) < 0)]
        parts = []
        for e in items:
            local = {k: v for k, v in e.items() if k not in _NUMBERS and k != "w_sym"}
            if "w_sym" in e:  # a fitted weight (λ option 4, model.edges): its SBML symbol, not a number
                local["w"], local["abs_w"] = e["w_sym"], f"abs({e['w_sym']})"
            elif "w" in e:
                local["w"], local["abs_w"] = num(float(e["w"])), num(abs(float(e["w"])))
            for k in ("w0", "w1"):  # the smoothing targets of a fitted λ (exchange.sbml.make_plan)
                if k in e:
                    local[k] = num(float(e[k]))
            parts.append(_fill(term, {**env, **local}, formula))
        out.append(formula[last:start])
        text = (" + " if op == "sum" else " * ").join(parts) if parts else ("0" if op == "sum" else "1")
        alone = (start == 0 and end == len(formula)) or (formula[:start].rstrip().endswith("(")
                                                          and formula[end:].lstrip().startswith(")"))
        out.append(text if alone or len(parts) < 2 else f"({text})")  # a sum inside a formula keeps its precedence
        last = end
    out.append(formula[last:])
    return _fill("".join(out), env, formula)


_NUMBERS = ("w", "w0", "w1")


def _fill(text: str, env: dict, formula: str) -> str:
    def sub(m):
        key = m.group(1)
        if key not in env or key.startswith("__"):
            raise AssignmentError(f"{formula!r}: unknown placeholder {{{key}}} here; known: {sorted(env)}")
        return str(env[key])

    return _PLACEHOLDER.sub(sub, text)


def defaults_for(gain: str | None = "ck") -> tuple:
    """``DEFAULT`` for a kinase drive with the gain ``gain`` (the SBML name of its group; None: a drive without gain,
    K = {drive}). ``"ck"`` gives ``DEFAULT`` itself."""
    if gain == "ck":
        return DEFAULT
    k = Assignment("K", "kinase", "{drive}" if gain is None else f"{{{gain}}} * {{drive}}",
                   "the kinase's activity: its drive (the kinase_drive input)" if gain is None else
                   "the kinase's activity: its gain times its drive (the kinase_drive input)",
                   unit="per_min")  # Kt is per_min in the SBML model (exchange.sbml_model)
    return (k,) + DEFAULT[1:]


def parse_assignments(entries, where: str, *, parameter_ids=(), functions=None, edge_sets=(),
                      gain: str | None = "ck") -> tuple:
    """The assignments of a file: ``DEFAULT`` with the file's entries replacing those of the same id, then the file's
    new ids in file order. Raises AssignmentError.

    ``edge_sets``: the file's own edge sets (model.edges), readable as sets of their target's scope. ``gain``: the
    SBML name of the kinase drive's gain (``[[inputs]] kinase_drive`` ``gain``; default ``ck``), which a file's K
    must keep as a factor; None: the drive has no gain (K need not read one)."""
    base = defaults_for(gain)
    known = {**SETS, **{s.id: (s.target, s.placeholders()) for s in edge_sets if s.id not in SETS}}
    if not entries:
        return base
    if not isinstance(entries, list):
        raise AssignmentError(f"{where}: [[assignments]] must be an array of tables")
    declared: dict[str, Assignment] = {}
    for n, e in enumerate(entries, start=1):
        what = f"{where}: [[assignments]] #{n} ({e.get('id', '?')})"
        extra = sorted(set(e) - _KEYS)
        if extra:
            raise AssignmentError(f"{what}: unknown key(s) {extra}; allowed {sorted(_KEYS)}")
        aid, per, formula = e.get("id"), e.get("per"), e.get("formula")
        if not isinstance(aid, str) or not _ID.match(aid):
            raise AssignmentError(f"{what}: id must be letters and digits, starting with a letter, got {aid!r}")
        if aid in declared:
            raise AssignmentError(f"{what}: id {aid!r} is declared twice")
        if aid in set(parameter_ids) or aid in ("R", "P", "M0", "gene", "site", "kinase", "deg", "drive"):
            raise AssignmentError(f"{what}: id {aid!r} is already a parameter group or a reserved name")
        if per not in PER:
            raise AssignmentError(f"{what}: per must be one of {list(PER)}, got {per!r}")
        if aid in SHIPPED and per != SHIPPED[aid].per:
            raise AssignmentError(f"{what}: {aid} is per {SHIPPED[aid].per}, got {per!r}")
        if not isinstance(formula, str) or not formula.strip():
            raise AssignmentError(f"{what}: formula must be a non-empty string")
        from phoskintime.networkmodel.model.formula import FormulaError, parse as _parse_formula

        try:  # the formula language (model.formula): syntax and functions, with the position of an error
            _parse_formula(formula, template=True, where=f"{what}: formula", functions=functions)
        except FormulaError as err:
            raise AssignmentError(str(err)) from None
        if aid == "K" and "{K}" in formula:
            raise AssignmentError(f"{what}: K cannot read {{K}} (itself)")
        if aid == "K" and gain is not None and "{" + gain + "}" not in formula:
            raise AssignmentError(f"{what}: K must contain the gain {{{gain}}} as a factor (inhibit and knockout "
                                  "experiments scale it); a drive without gain declares gain = \"none\" in its "
                                  "[[inputs]] kinase_drive")
        where_ = e.get("where", "")
        if where_ and (where_ not in ("kinase", "tf") or per not in ("protein", "site") or aid in SHIPPED):
            raise AssignmentError(f"{what}: where = \"kinase\" or \"tf\" is for a file's own assignment per protein or "
                                  "site, "
                                  f"got where = {where_!r} per {per!r}")
        if "if_protein(" in formula and per != "kinase":
            raise AssignmentError(f"{what}: if_protein(...) is for per = 'kinase' assignments")
        try:
            for *_, name, _sign, _term in _scan(formula, known):
                scope = known[name][0]
                if scope != per and not (scope == "protein" and per == "site"):
                    raise AssignmentError(f"{formula!r}: the set {name!r} is read per {scope}, not per {per}")
        except AssignmentError as err:
            raise AssignmentError(f"{what}: {err}") from None
        delay = _delay(e.get("delay"), what, aid, functions)
        declared[aid] = Assignment(aid, per, formula, str(e.get("doc", "")), bool(e.get("export", False)),
                                   str(e.get("unit", "")), str(where_), delay)
    merged = [declared.pop(a.id, a) for a in base]
    return tuple(merged + list(declared.values()))


def _delay(value, what: str, aid: str, functions) -> tuple:
    """``delay = { mean = "<formula>", stages = <N> }`` of an assignment (T2.3, #83), as (mean, N); () without it.

    The assignment is then its formula u(t) passed through N first-order stages z_1..z_N with rate k = N / mean:
    dz_1/dt = k (u - z_1), dz_i/dt = k (z_(i-1) - z_i), the assignment being z_N (the linear chain trick: u delayed
    by a gamma-distributed lag of mean ``mean`` and variance mean^2 / N). Each stage starts at u(t0), so a signal at
    rest stays at rest. N is fixed by the file; ``mean`` is a formula, usually a parameter group ({tau_tx}) the fit
    estimates or a number."""
    if value is None:
        return ()
    if not isinstance(value, dict) or set(value) - {"mean", "stages", "doc"} or not {"mean", "stages"} <= set(value):
        raise AssignmentError(f"{what}: delay must be {{ mean = \"<formula, min>\", stages = <N> }}, got {value!r}")
    if aid == "K":
        raise AssignmentError(f"{what}: K cannot be delayed (inhibit and knockout experiments scale it); delay an "
                              "assignment that reads it")
    n, mean = value["stages"], value["mean"]
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_STAGES:
        raise AssignmentError(f"{what}: delay stages must be a whole number from 1 to {MAX_STAGES}, got {n!r}")
    if isinstance(mean, (int, float)) and not isinstance(mean, bool):
        if not mean > 0:
            raise AssignmentError(f"{what}: delay mean must be > 0 min, got {mean!r}")
        mean = repr(float(mean))
    if not isinstance(mean, str) or not mean.strip():
        raise AssignmentError(f"{what}: delay mean must be a formula or a number > 0, got {mean!r}")
    from phoskintime.networkmodel.model.formula import FormulaError, parse as _parse_formula

    try:
        _parse_formula(mean, template=True, where=f"{what}: delay mean", functions=functions)
    except FormulaError as err:
        raise AssignmentError(str(err)) from None
    return (mean, n)


def stage_ids(key: str, n: int) -> list[str]:
    """The SBML ids of the N stages of the delayed assignment ``key`` (T2.3): ``<key>_d1`` .. ``<key>_d<N>``."""
    return [f"{key}_d{i}" for i in range(1, n + 1)]


def is_shipped(a: Assignment) -> bool:
    """True when ``a`` is v0.7.1's assignment of its id (the smoothing λ rewrite applies to these only)."""
    return a.id in SHIPPED and SHIPPED[a.id] == a


def records(assignments) -> list[dict]:
    """The assignments as plain dicts (spec.json, the bundle, the docs)."""
    return [{"id": a.id, "per": a.per, "formula": a.formula, "export": a.export, "unit": a.unit,
             **({"delay": {"mean": a.delay[0], "stages": a.delay[1]}} if a.delay else {})} for a in assignments]
