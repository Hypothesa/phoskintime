"""Parameter bounds declared in the mechanism file (``[[parameters]]``; owner decision 2 of the mechanism-v2 brief).

A parameter group's bounds are two expressions of the mechanism expression language
(``phoskintime.networkmodel.model.expressions``), evaluated once when the problem is built:

```toml
[[parameters]]
id = "c_k"
bounds = { lower = "k_min_phospho", upper = "if_else(var(kinase_drive) <= 0, 15, clip(0.1 / var(kinase_drive), 5, 15))" }
bounds_without_data = { lower = "k_min_phospho", upper = "15" }
```

Three kinds of rule, freely mixed: constant (``"1e-3"``), data-derived (a name of the vocabulary below) and coupled
(``B_i.lower``, ``tf_scale.upper``: another group's evaluated bound). The references form a graph that must have no
cycle; groups are evaluated in its order.

The vocabulary is fixed and computed here, by the library's adapters (owner answer to §8 Q4, 2026-12-19) -- a file
can only read it:

Observation design (from the configured observation grids; no data needed), the sampling-design rate bounds of
``utils.design_rate_bounds``: ``k_min_<grid>``, ``k_max_<grid>`` for grid ``protein``, ``rna``, ``phospho``.

Network (from the networks; no data needed): ``tf_edges`` (nonzero TF weights), ``tf_density`` (``tf_edges`` per
protein), ``max_sites`` (the most sites of one protein, at least 1), ``n_proteins``, ``n_kinases``.

Data (need data): ``R_lo``, ``R_hi`` and ``P_lo``, ``P_hi``, the fold-change range of the model's RNA and protein data
widened by 1.5 on each side and always containing 1 ([1/5, 5] for a modality without data, as v0.7.1);
``kinase_drive``, the kinase drive at its knots (an array: ``var(kinase_drive)``).

Without data, a rule that reads a data quantity is an error unless the group has ``bounds_without_data``; nothing
falls back silently.

``evaluate`` returns the bounds and, per group, the record a manifest keeps: the rule texts, the evaluated values and
whether data were used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from phoskintime.networkmodel.model.expressions import Expression, ExpressionError, parse

DESIGN_NAMES = tuple(f"k_{e}_{g}" for g in ("protein", "rna", "phospho") for e in ("min", "max"))
NETWORK_NAMES = ("tf_edges", "tf_density", "max_sites", "n_proteins", "n_kinases")
DATA_NAMES = ("R_lo", "R_hi", "P_lo", "P_hi", "kinase_drive")
VOCABULARY = frozenset(DESIGN_NAMES + NETWORK_NAMES + DATA_NAMES)
#: v0.7.1's widening of the data range and its range for a modality without data (v0.7.1's calculate_bio_bounds; tests/reference_bounds.py).
FC_WIDEN = 1.5
FC_RANGE_WITHOUT_DATA = (1.0 / 5.0, 5.0)


class BoundRuleError(ValueError):
    """A bound rule that cannot be used or evaluated (the message names the group and the rule)."""


@dataclass(frozen=True)
class BoundRule:
    """The bound rules of one parameter group."""

    group: str
    lower: Expression
    upper: Expression
    lower_without_data: Expression | None = None
    upper_without_data: Expression | None = None
    doc: str = ""

    def refs(self, *, with_data: bool) -> set[str]:
        """The groups whose bounds this rule reads (``B_i`` of ``B_i.lower``)."""
        exprs = (self.lower, self.upper) if with_data or self.lower_without_data is None else \
            (self.lower_without_data, self.upper_without_data)
        return {n.split(".", 1)[0] for e in exprs for n in e.names if "." in n}


@dataclass
class Quantities:
    """The vocabulary's values for one problem (see the module docstring)."""

    values: dict = field(default_factory=dict)
    has_data: bool = True


def rule(group: str, lower, upper, *, lower_without_data=None, upper_without_data=None, doc: str = "") -> BoundRule:
    """A checked BoundRule: every name is in the vocabulary or a reference ``<group>.lower|upper``.

    Raises:
        BoundRuleError: On a bad expression or an unknown name.
    """
    def one(text, which):
        try:
            e = parse(text)
        except ExpressionError as err:
            raise BoundRuleError(f"bounds of {group!r} ({which}): {err}") from None
        for n in e.names:
            if "." in n:
                if n.split(".", 1)[1] not in ("lower", "upper"):
                    raise BoundRuleError(f"bounds of {group!r} ({which}): {n!r}: a reference is <group>.lower or "
                                         "<group>.upper")
            elif n not in VOCABULARY:
                raise BoundRuleError(f"bounds of {group!r} ({which}): unknown name {n!r}; the vocabulary is "
                                     f"{sorted(VOCABULARY)} and <group>.lower|upper")
        return e

    if (lower_without_data is None) != (upper_without_data is None):
        raise BoundRuleError(f"bounds_without_data of {group!r} needs both lower and upper")
    return BoundRule(group=group, lower=one(lower, "lower"), upper=one(upper, "upper"),
                     lower_without_data=None if lower_without_data is None else one(lower_without_data,
                                                                                    "lower without data"),
                     upper_without_data=None if upper_without_data is None else one(upper_without_data,
                                                                                    "upper without data"),
                     doc=doc)


def quantities(idx, *, tf_mat, kin_in=None, df_prot=None, df_rna=None, time_points=None, delta=None,
               has_data: bool = True) -> Quantities:
    """The vocabulary's values (the adapters' side of the bound rules).

    Args:
        idx: The network index (``N``, ``kinases``, ``n_sites``).
        tf_mat: The TF weight matrix (sparse or dense).
        kin_in: The kinase drive (``Kmat``); None without data.
        df_prot, df_rna: Protein and RNA data (column ``fc``); None or empty: no data of that modality.
        time_points (dict): The observation grids ``protein``, ``rna``, ``phospho`` (default: the run config).
        delta (float): The design resolution fraction (default: ``utils.DESIGN_DELTA_ASSUMED``).
        has_data (bool): Data exist (False: the data quantities are left out, and reading one is an error).

    Returns:
        Quantities: The values.
    """
    from phoskintime.networkmodel.utils import design_rate_bounds

    v = {}
    grids = design_rate_bounds(time_points, delta)["grids"]
    for g in ("protein", "rna", "phospho"):
        v[f"k_min_{g}"], v[f"k_max_{g}"] = float(grids[g]["k_min"]), float(grids[g]["k_max"])
    nnz = int(tf_mat.nnz) if hasattr(tf_mat, "nnz") else int(np.count_nonzero(np.asarray(tf_mat)))
    v["tf_edges"] = float(nnz)
    v["tf_density"] = nnz / max(1, int(idx.N))
    n_sites = getattr(idx, "n_sites", None)
    if n_sites is not None:
        v["max_sites"] = float(max([int(x) for x in n_sites] + [1]))
    v["n_proteins"] = float(int(idx.N))
    v["n_kinases"] = float(len(getattr(idx, "kinases", ())))
    if has_data:
        def fc_range(df):
            if df is None or df.empty:
                return FC_RANGE_WITHOUT_DATA
            fc = np.asarray(df["fc"], dtype=float)
            fc = fc[np.isfinite(fc) & (fc > 0)]
            if fc.size == 0:
                return FC_RANGE_WITHOUT_DATA
            return min(1.0, float(fc.min())) / FC_WIDEN, max(1.0, float(fc.max())) * FC_WIDEN

        v["R_lo"], v["R_hi"] = fc_range(df_rna)
        v["P_lo"], v["P_hi"] = fc_range(df_prot)
        if kin_in is not None:
            v["kinase_drive"] = np.asarray(kin_in.Kmat, dtype=float)
    return Quantities(values=v, has_data=bool(has_data))


def _order(rules: dict, *, with_data: bool, absent=frozenset()) -> list[str]:
    """The groups in dependency order (a group after every group it reads; a group in ``absent`` has no bounds)."""
    for g, r in rules.items():
        missing = sorted(r.refs(with_data=with_data) - set(rules) - set(absent))
        if missing:
            raise BoundRuleError(f"bounds of {g!r} read the bounds of {missing}, which have no rule")
    done, order, active = set(), [], []

    def visit(g):
        if g in done:
            return
        if g in active:
            cycle = active[active.index(g):] + [g]
            raise BoundRuleError(f"the bound rules read each other in a cycle: {' -> '.join(cycle)}")
        active.append(g)
        for dep in sorted(rules[g].refs(with_data=with_data) - set(absent)):
            visit(dep)
        active.pop()
        done.add(g)
        order.append(g)

    for g in rules:
        visit(g)
    return order


def evaluate(rules: dict, q: Quantities, *, absent=frozenset()) -> tuple[dict, dict]:
    """Evaluate every group's bounds.

    Args:
        rules (dict): group -> BoundRule.
        q (Quantities): The vocabulary's values.
        absent: Groups without a parameter in this network (V73 (1), owner decision 2026-12-22), left out of
            ``rules`` before evaluation. A rule may still name their bounds in a branch it does not take
            (``if_else(tf_edges > 0, 1 + tf_scale.upper, 1)``): they read NaN, so a rule that uses one evaluates to
            NaN and is an error.

    Returns:
        (dict, dict): group -> (lower, upper) as floats, and group -> record (``lower_rule``, ``upper_rule``,
        ``lower``, ``upper``, ``data``: "data" or "no data", ``doc``).

    Raises:
        BoundRuleError: A rule reads a data quantity without data and the group has no bounds_without_data; a rule
            does not evaluate to a finite number; lower > upper.
    """
    out, record, ctx = {}, {}, dict(q.values)
    ctx.update({g: {"lower": np.nan, "upper": np.nan} for g in absent if g not in rules})
    for g in _order(rules, with_data=q.has_data, absent=absent):
        r = rules[g]
        use_free = not q.has_data and r.lower_without_data is not None
        lo_e, hi_e = (r.lower_without_data, r.upper_without_data) if use_free else (r.lower, r.upper)
        if not q.has_data and not use_free:
            needs = sorted({n for e in (lo_e, hi_e) for n in e.names if n in DATA_NAMES})
            if needs:
                raise BoundRuleError(f"bounds of {g!r} read the data quantities {needs}, and there are no data: give "
                                     f"the group bounds_without_data in the mechanism file")
        vals = []
        for which, e in (("lower", lo_e), ("upper", hi_e)):
            try:
                val = e.evaluate(ctx)
            except ExpressionError as err:
                raise BoundRuleError(f"bounds of {g!r} ({which}): {err}") from None
            try:
                val = float(val)
            except (TypeError, ValueError):
                raise BoundRuleError(f"bounds of {g!r} ({which}): {e.text!r} is not a number") from None
            if not np.isfinite(val):
                raise BoundRuleError(f"bounds of {g!r} ({which}): {e.text!r} evaluates to {val}")
            vals.append(val)
        lo, hi = vals
        if lo > hi:
            raise BoundRuleError(f"bounds of {g!r}: lower {lo:g} > upper {hi:g} ({lo_e.text!r}, {hi_e.text!r})")
        out[g] = (lo, hi)
        ctx[g] = {"lower": lo, "upper": hi}
        record[g] = {"lower_rule": lo_e.text, "upper_rule": hi_e.text, "lower": lo, "upper": hi,
                     "data": "data" if q.has_data else "no data", "doc": r.doc}
    return out, record
