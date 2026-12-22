"""The per-layer initial state as SBML initial assignments (initial_condition_policy "per_layer"; KNOWN_ISSUES N18,
owner decision 2026-12-21).

A layer without a measurement at the first time starts at its steady state under the current parameters, the other
states held at their initial values (``model.initial_conditions.rest_layers``). Here that steady state is written as
a formula per species, so every consumer of the SBML model (the sbmlsim and pyPESTO fits, the PEtab export, the
simulator) evaluates the same start at any θ:

- The free species are grouped by dependency: X depends on Y when a reaction that changes X has a rate that reads Y
  (directly, or through assignment rules). Each strongly connected group is solved on its own, in dependency order;
  the species of other groups stay symbols, which SBML evaluates first (initial assignments may read species with
  their own initial assignment).
- Within a group, dX/dt = 0 must be linear in the group's species (sympy ``linear_eq_to_matrix``): the rates of the
  shipped mechanisms are (mRNA synthesis − B·R, translation C·R, mass-action modification and decay). Assignment
  rules that read the group's own species are expanded first; the others stay symbols.
- A protein measured at the first time but without phospho data there keeps its measured total and takes the
  steady-state split over its forms: X_j = total · X_j* / Σ_k X_k*.

A group that is not linear (a nonlinear rate, or a TF that regulates its own unmeasured gene) has no formula here: the
build stops with ``RestStartError`` naming the species and the alternatives.

See Also:
    - [SymPy](https://github.com/sympy/sympy) ([Meurer et al. 2017](https://doi.org/10.7717/peerj-cs.103)):
      [docs](https://docs.sympy.org/)
"""
from __future__ import annotations

import re


_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FUNCTIONS = ("pow", "exp", "ln", "log", "sqrt", "abs", "min", "max")


class RestStartError(ValueError):
    """The per-layer steady state of some species has no closed form here."""


def _ids(text: str) -> set:
    return set(_ID.findall(text)) - set(_FUNCTIONS)


def _rule_species(assignments: dict, species: set) -> dict:
    """target -> the species its formula reads, through other rules (transitively)."""
    memo: dict = {}

    def reads(t, seen=()):
        if t in memo:
            return memo[t]
        out = set()
        for name in _ids(assignments[t]):
            if name in species:
                out.add(name)
            elif name in assignments and name not in seen:
                out |= reads(name, seen + (t,))
        memo[t] = out
        return out

    return {t: reads(t) for t in assignments}


def _sympy_of(text: str, symbols: dict):
    import sympy as sp

    local = {"pow": sp.Pow, "exp": sp.exp, "ln": sp.log, "log": lambda *a: sp.log(a[-1], a[0]) if len(a) == 2
             else sp.log(a[0]), "sqrt": sp.sqrt, "abs": sp.Abs, "min": sp.Min, "max": sp.Max}
    for name in _ids(text):
        local.setdefault(name, symbols.setdefault(name, sp.Symbol(name)))
    return sp.parse_expr(text.replace("^", "**"), local_dict=local, evaluate=True)


def _sbml_of(expr) -> str:
    """SBML L3 infix of a rational expression of symbols (sympy's ``**`` as ``^``)."""
    import sympy as sp

    for node in sp.preorder_traversal(expr):
        if not isinstance(node, (sp.Symbol, sp.Number, sp.Add, sp.Mul, sp.Pow)) and node is not sp.S.NegativeOne:
            raise RestStartError(f"the steady state contains {type(node).__name__}, which this export does not write")
    return sp.sstr(expr, order="none").replace("**", "^")


def rest_assignments(plan, free: list, scaled: dict) -> dict:
    """{species id: SBML formula of its per-layer initial amount}.

    Args:
        plan: The export plan (reactions, assignments, species).
        free (list[str]): Species at the steady state.
        scaled (dict): {protein: (species ids of its forms, the measured total)}: steady-state split, measured total.

    Returns:
        dict: species id -> formula.

    Raises:
        RestStartError: A group of species whose steady state is not linear in them.
    """
    import networkx as nx
    import sympy as sp

    species = set(plan.species)
    rules = dict(plan.assignments)
    rule_reads = _rule_species(rules, species)

    def reads(formula):
        out = set()
        for name in _ids(formula):
            if name in species:
                out.add(name)
            elif name in rule_reads:
                out |= rule_reads[name]
        return out

    targets = list(dict.fromkeys(list(free) + [s for forms, _ in scaled.values() for s in forms]))
    changes: dict = {s: [] for s in targets}  # species -> [(stoichiometry, formula)]
    for r in plan.reactions:
        for s in r.reactants:
            if s in changes:
                changes[s].append((-1, r.formula))
        for s in r.products:
            if s in changes:
                changes[s].append((1, r.formula))
    # a species no reaction changes is at rest at any value: it keeps its initial amount (the placeholder 1.0 for an
    # mRNA without a measurement at the first time, the data-built value otherwise)
    inert = {s for s in free if not changes[s]}
    targets = [s for s in targets if s not in inert]
    changes = {s: v for s, v in changes.items() if s not in inert}
    # dependency graph: a scaled protein's forms form one group (solved as if free, then scaled)
    G = nx.DiGraph()
    G.add_nodes_from(targets)
    for s in targets:
        for _, f in changes[s]:
            for y in reads(f) & set(targets):
                G.add_edge(y, s)
    for forms, _ in scaled.values():
        for a, b in zip(forms, forms[1:] + forms[:1]):
            G.add_edge(a, b)
    out: dict = {}
    cond = nx.condensation(G)
    for c in nx.topological_sort(cond):
        group = sorted(cond.nodes[c]["members"], key=targets.index)
        members = set(group)
        symbols: dict = {}

        def expand(text, depth=0):
            """The formula with the rules that read the group's species written out."""
            if depth > 50:
                raise RestStartError(f"assignment rules nest too deep for {group}")
            expr = _sympy_of(text, symbols)
            subs = {}
            for name in _ids(text):
                if name in rules and rule_reads.get(name, set()) & members:
                    subs[symbols[name]] = expand(rules[name], depth + 1)
            return expr.xreplace(subs) if subs else expr

        eqs = [sum((n * expand(f) for n, f in changes[s]), sp.Integer(0)) for s in group]
        xs = [symbols.setdefault(s, sp.Symbol(s)) for s in group]
        try:
            A, b = sp.linear_eq_to_matrix(eqs, xs)
        except (sp.polys.polyerrors.PolynomialError, ValueError, NotImplementedError) as exc:
            raise RestStartError(_why(group, f"its steady state is not linear in it ({exc})")) from exc
        if A.free_symbols & set(xs) or b.free_symbols & set(xs):
            raise RestStartError(_why(group, "its steady state is not linear in it"))
        try:
            sol = A.LUsolve(b)
        except (ValueError, ZeroDivisionError) as exc:
            raise RestStartError(_why(group, f"its steady-state equations are singular ({exc})")) from exc
        values = {s: sp.cancel(v) for s, v in zip(group, sol)}
        for gene, (forms, total) in scaled.items():
            if forms[0] in members:
                denom = sum((values[f] for f in forms), sp.Integer(0))
                for f in forms:
                    values[f] = sp.cancel(sp.Float(total, 17) * values[f] / denom)
        for s in group:
            out[s] = _sbml_of(values[s])
    _refuse_cycles(plan, out)
    return out


def _refuse_cycles(plan, out: dict) -> None:
    """SBML forbids circular definitions among initial assignments, assignment rules and kinetic laws (L3V1 4.9.5).
    A cycle here means the mechanism computes a parameter from a free species' initial amount (``initial = "..."``
    in [[parameters]], e.g. a transcription rate that puts the measured mRNA at rest) while that species' steady state
    reads the parameter."""
    import networkx as nx

    defs = {**dict(plan.assignments), **dict(getattr(plan, "initial_assignments", None) or {}), **out}
    G = nx.DiGraph()
    for target, formula in defs.items():
        for name in _ids(formula):
            if name in defs:
                G.add_edge(target, name)
    try:
        cycle = nx.find_cycle(G)
    except nx.NetworkXNoCycle:
        return
    names = [a for a, _ in cycle]
    raise RestStartError(_why([n for n in names if n in out] or names,
                              f"their steady state reads a quantity the mechanism computes from their own initial "
                              f"amount (cycle {' -> '.join(names + names[:1])})"))


def _why(group, reason) -> str:
    head = ", ".join(group[:6]) + (" ..." if len(group) > 6 else "")
    return (f"initial_condition_policy = 'per_layer': the species {head} have no measurement at the first time and "
            f"{reason}. Measure the layer at the first time, or use initial_condition_policy = 'steady_state_all' "
            "(every state at rest) or 'data' (KNOWN_ISSUES N18).")
