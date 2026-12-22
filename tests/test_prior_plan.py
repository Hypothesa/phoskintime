"""KNOWN_ISSUES V64: the prior's group structure (``fit.priors.PriorPlan``) is built once per prior and reused, and
built again when the prior's rows change. ``tests/test_prior_groups_bit_identical.py`` pins the values bit for bit."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from tests.test_prior_fixed_excluded import _prior

THETA = np.array([1.3, 0.2, 2.0, 0.7])


def test_the_plan_is_built_once_and_reused():
    p = _prior()
    t = p.term(THETA)
    plan = p._plan()
    for _ in range(3):
        assert p.term(THETA) == t
        p.residuals(THETA * 1.1)
    assert p._plan() is plan
    lik = replace(p, mode="likelihood", strength=1.0)
    lik.neg_log_density(THETA)
    assert set(lik._plan().consts) == {(1.0, id(lik.laplacian), 0, id(lik.rw2), 0)}  # V71: the RW2 blocks too


def test_new_rows_give_a_new_plan():
    p = _prior()
    plan = p._plan()
    q = replace(p, rows=[dict(r) for r in p.rows])  # a new prior: its own plan, equal values
    assert q._plan() is not plan and q.term(THETA) == p.term(THETA)
    # a row replaced in the same list: the plan is built again and the term follows the new centre
    before = p.term(THETA)
    p.rows[1] = {**p.rows[1], "center": p.rows[1]["center"] * 3.0}
    assert p._plan() is not plan and p.term(THETA) != before
    # a row changed in place: forget_plan
    plan = p._plan()
    p.rows[0]["width"] = 2.0 * p.rows[0]["width"]
    stale = p.term(THETA)
    p.forget_plan()
    assert p._plan() is not plan and p.term(THETA) != stale


def test_empirical_bayes_updates_build_their_own_plan():
    p = _prior()
    rows = [dict(r, pooling="empirical_bayes", pool="A_i") if r["group"] == "A_i" else dict(r) for r in p.rows]
    eb = replace(p, rows=rows)
    t0 = eb.term(THETA)
    up = eb.with_pool_values({"A_i": (0.5, 0.4)})
    assert up._plan() is not eb._plan() and up.term(THETA) != t0
    (block,) = [b for b in up._plan().blocks if 1 in b["ks"]]
    assert [float(block["c"][block["ks"].index(k)]) for k in (1, 2)] == [float(np.exp(0.5))] * 2
