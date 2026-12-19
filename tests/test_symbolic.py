"""Symbolic analysis of a compiled model (model.symbolic; Q3)."""
from __future__ import annotations

import numpy as np
import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.model import symbolic as S
from tests.test_export_petab import Sys


@pytest.fixture(scope="module", params=[0, 2])
def plan(request):
    code = request.param
    return ex.make_plan(Sys(code), Sys(code).p, model_code=code)


def _values(plan, rng):
    return {n: float(rng.uniform(0.2, 2.0)) for n in [*plan.species, *plan.parameters, "time"]}


def _num(tree, env):
    """A plain evaluator of a formula tree (independent of SymPy), for the reference values."""
    import math

    from phoskintime.networkmodel.model import formula as F

    if isinstance(tree, F.Num):
        return float(tree.text)
    if isinstance(tree, F.Name):
        return env[tree.id]
    if isinstance(tree, F.Unary):
        v = _num(tree.arg, env)
        return -v if tree.op == "-" else v
    if isinstance(tree, F.Binary):
        a, b = _num(tree.left, env), _num(tree.right, env)
        return {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else math.inf, "^": a ** b, "<": a < b,
                "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b}[tree.op]
    args = [_num(x, env) for x in tree.args] if tree.name != "piecewise" else None
    if tree.name == "piecewise":
        xs = tree.args
        for k in range(0, len(xs) - 1, 2):
            if _num(xs[k + 1], env):
                return _num(xs[k], env)
        return _num(xs[-1], env)
    return {"abs": lambda a: abs(a), "exp": math.exp, "ln": math.log, "sqrt": math.sqrt, "pow": pow,
            "lt": lambda a, b: a < b, "leq": lambda a, b: a <= b, "gt": lambda a, b: a > b,
            "geq": lambda a, b: a >= b, "and": lambda *a: all(a), "or": lambda *a: any(a), "not": lambda a: not a,
            "max": max, "min": min}[tree.name](*args)


def _lam(expr, vals):
    import sympy as sp

    syms = sorted(expr.free_symbols, key=str)
    return float(sp.lambdify(syms, expr, "math")(*[vals[str(x)] for x in syms]))


def test_the_symbolic_rhs_equals_the_plans_numbers(plan):
    from phoskintime.networkmodel.model import formula as F

    rng = np.random.default_rng(0)
    vals = _values(plan, rng)
    env, pending = dict(vals), dict(plan.assignments)
    while pending:  # the assignment rules in dependency order
        for k, text in list(pending.items()):
            tree = F.parse(text)
            if all(n in env for n in F.names_of(tree)):
                env[k] = float(_num(tree, env))
                del pending[k]
    rates = {r.id: float(_num(F.parse(r.formula), env)) for r in plan.reactions}
    f = S.rhs(plan)
    for s, expr in f.items():
        want = sum(-rates[r.id] for r in plan.reactions if s in r.reactants) + \
            sum(rates[r.id] for r in plan.reactions if s in r.products)
        assert _lam(expr, vals) == pytest.approx(want, rel=1e-10, abs=1e-12), s


def test_the_jacobian_matches_finite_differences(plan):
    rng = np.random.default_rng(1)
    vals = _values(plan, rng)
    species, J = S.jacobian(plan)
    f = S.rhs(plan)
    i = 0
    s = species[i]
    for j, x in enumerate(species[:6]):
        h = 1e-6 * vals[x]
        fd = (_lam(f[s], {**vals, x: vals[x] + h}) - _lam(f[s], {**vals, x: vals[x] - h})) / (2 * h)
        assert _lam(J[i, j], vals) == pytest.approx(fd, rel=1e-5, abs=1e-9)
    _, repl, Jc = S.jacobian(plan, cse=True)
    assert Jc.shape == J.shape
    with pytest.raises(ValueError, match="max_terms"):
        S.jacobian(plan, max_terms=1)


def test_positivity(plan):
    rep = S.positivity(plan)
    assert len(rep) == len(plan.reactions)
    results = {r["result"] for r in rep}
    assert results <= {"proved", "cannot prove", "negative"}
    assert "proved" in results  # first-order decay of a positive species, at least
    assert "negative" not in results
