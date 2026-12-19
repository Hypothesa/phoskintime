"""Symbolic analysis of a compiled model (owner decision Q3, 2026-12-19): its right-hand side, Jacobian and the sign of
its rate laws, in SymPy, from the plan's formulas (``exchange.sbml.make_plan``) through ``model.formula``.

For analysis only: nothing here is written into the SBML model, whose formulas are never simplified.

- ``rate_laws(plan)``: reaction id -> SymPy rate law, with the assignment rules substituted (S, K, synth, ...); the
  kinase drives and other time inputs stay symbols;
- ``rhs(plan)``: species -> dy/dt (reactants −1, products +1);
- ``jacobian(plan, max_terms=...)``: the Jacobian of ``rhs`` with respect to the species, optionally with common
  subexpressions eliminated; refused above ``max_terms`` rate-law terms (large combinatorial models), which is why it
  is opt-in;
- ``positivity(plan)``: per reaction "proved" (non-negative for positive species and parameters), "negative" or
  "cannot prove" (``piecewise``, ``abs``, signed weights): a report with warnings, never an error.

Entry points: the four functions above.
"""
from __future__ import annotations

from phoskintime.networkmodel.model import formula as F

#: the most rate-law terms ``jacobian`` takes (SymPy's diff and cse slow down beyond about 10⁴)
MAX_TERMS = 10_000


def _symbols(plan, positive: bool) -> dict:
    import sympy as sp

    names = list(plan.species) + list(plan.parameters)
    return {n: sp.Symbol(n, positive=True) if positive else sp.Symbol(n) for n in names}


def rate_laws(plan, *, positive: bool = False) -> dict:
    """Reaction id -> SymPy rate law (assignment rules substituted, unevaluated)."""
    fdefs = {**F.builtins(), **(getattr(plan, "functions", None) or {})}
    syms = _symbols(plan, positive)
    ruled = dict(plan.assignments)
    done: dict = {}

    def value(name, stack=()):
        if name in done:
            return done[name]
        if name in stack:
            raise ValueError(f"the assignment rules read each other in a cycle: {' -> '.join((*stack, name))}")
        tree = F.parse(ruled[name], functions=fdefs, where=f"assignment {name}")
        done[name] = build(tree, (*stack, name))
        return done[name]

    def build(tree, stack=()):
        mapping = dict(syms)
        for n in F.names_of(tree):
            if n in ruled:
                mapping[n] = value(n, stack)
        return F.to_sympy(tree, mapping, positive=positive, functions=fdefs)

    return {r.id: build(F.parse(r.formula, functions=fdefs, where=f"reaction {r.id}")) for r in plan.reactions}


def rhs(plan, *, positive: bool = False) -> dict:
    """Species -> dy/dt as SymPy (the reaction-driven species; rule-set species left out)."""
    import sympy as sp

    laws = rate_laws(plan, positive=positive)
    out = {s: [] for s in plan.species if s not in plan.assignments}
    for r in plan.reactions:
        for s in r.reactants:
            if s in out:
                out[s].append(sp.Mul(sp.Integer(-1), laws[r.id], evaluate=False))
        for s in r.products:
            if s in out:
                out[s].append(laws[r.id])
    return {s: (sp.Add(*terms, evaluate=False) if terms else sp.Integer(0)) for s, terms in out.items()}


def jacobian(plan, *, max_terms: int = MAX_TERMS, cse: bool = False):
    """The Jacobian of ``rhs`` (rows and columns in species order): ``(species, matrix)``, or with ``cse``
    ``(species, replacements, matrix)`` (sympy.cse). Refused (ValueError) above ``max_terms`` rate-law terms."""
    import sympy as sp

    n_terms = sum(len(r.reactants) + len(r.products) for r in plan.reactions)
    if n_terms > max_terms:
        raise ValueError(f"the model has {n_terms} rate-law terms, more than max_terms = {max_terms}: the symbolic "
                         "Jacobian is opt-in for models this size (pass a larger max_terms)")
    f = rhs(plan)
    species = list(f)
    syms = _symbols(plan, False)
    J = sp.Matrix([[sp.diff(f[s], syms[x]) for x in species] for s in species])
    if not cse:
        return species, J
    repl, (Jc,) = sp.cse(J)
    return species, repl, Jc


def positivity(plan) -> list[dict]:
    """Per reaction: ``{"reaction", "result"}`` with result "proved", "negative" or "cannot prove", for positive
    species and parameters (the kinase drives included)."""
    out = []
    for rid, law in rate_laws(plan, positive=True).items():
        try:
            nonneg = law.is_nonnegative
        except (TypeError, ValueError):
            nonneg = None
        out.append({"reaction": rid, "result": "proved" if nonneg else "negative" if nonneg is False
                    else "cannot prove"})
    return out
