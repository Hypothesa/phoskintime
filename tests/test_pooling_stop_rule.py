"""DECISIONS_S5 item 2: stop rule on the hyperparameters (two consecutive iterations, 50 at most), objective change as a
diagnostic only, non-convergence flagged, and an indefinite Hessian direction leaves its members out of the update
instead of aborting.

Without JAX (PHASE_FINAL_ADD6/ADD7): ln_variances and fit_pools were removed (the sbmlsim loop is
phoskintime/networkmodel/uncertainty/empirical_bayes_sbmlsim.py); the exclusion of indefinite members is checked on pool_update, and the
fit_pools record test is gone."""
from __future__ import annotations


import numpy as np
import pytest

from tests.test_pooling_general import _draw, _run


def _scripted(taus_m, objective=None):
    """Inner step whose M-step is driven by the member values given per iteration."""
    calls = []

    def inner(values, theta):
        i = len(calls)
        calls.append(values)
        m = np.asarray(taus_m[min(i, len(taus_m) - 1)], float)
        return {"theta": theta, "objective": objective(i) if objective else 1.0, "ln_members": {"g": m},
                "V": {"g": np.full(m.size, 0.25)}}

    return inner, calls


def _fixed_point(m):
    """(mu, tau) the update returns for these members, whatever went in."""
    from phoskintime.networkmodel.uncertainty.empirical_bayes import pool_update

    mu, tau, _ = pool_update(m, np.full(len(m), 0.25))
    return mu, tau


def test_converged_needs_two_consecutive_small_changes_and_ignores_the_objective():
    from phoskintime.networkmodel.uncertainty.empirical_bayes import MAX_ITER, run_empirical_bayes

    assert MAX_ITER == 50
    m = [-3.0, -1.0]
    start = _fixed_point(m)
    inner, calls = _scripted([m], objective=lambda i: float(10 ** i))  # objective keeps changing
    out = run_empirical_bayes({"g": start}, inner, theta0=np.zeros(1))
    assert out["status"] == "converged" and out["iterations"] == 2  # one small change is not enough
    assert out["history"][1]["objective_rel_change"] == pytest.approx(9.0)
    assert out["history"][0]["objective_rel_change"] is None


def test_a_single_small_change_followed_by_a_large_one_does_not_stop():
    from phoskintime.networkmodel.uncertainty.empirical_bayes import run_empirical_bayes

    a, b = [-3.0, -1.0], [-4.0, 1.0]
    inner, _ = _scripted([a, b, b, b])
    out = run_empirical_bayes({"g": _fixed_point(a)}, inner, theta0=np.zeros(1))
    assert out["status"] == "converged" and out["iterations"] == 4


def test_changes_are_relative():
    """mu = -6 moving by 3e-3 per iteration is a relative change of 5e-4: settled."""
    from phoskintime.networkmodel.uncertainty.empirical_bayes import hyper_change

    assert hyper_change((-6.0, 2.0), (-6.003, 2.001)) == pytest.approx(max(0.003 / 6.0, 0.001 / 2.0))
    assert hyper_change((0.0, 1.0), (0.002, 1.0)) == pytest.approx(0.002)  # |mu| < 1: absolute


def test_synthetic_tests_now_converge_within_50_iterations():
    for K, seed in ((60, 5), (10, 11), (200, 11)):
        d, informed = _draw(K, seed)
        _, out = _run(d, 0.1, informed)
        assert out["status"] == "converged" and out["iterations"] <= 50


def test_indefinite_direction_excludes_only_the_members_in_it():
    from phoskintime.networkmodel.uncertainty.empirical_bayes import pool_update

    m, V = np.array([-1.0, 4.0, 1.0]), np.array([0.5, 0.25, 0.25])
    mask = np.array([False, True, False])  # member 1 is on the negative direction
    assert pool_update(m, V, indefinite=mask) == pool_update(m[[0, 2]], V[[0, 2]])
    assert pool_update(m, V, indefinite=np.ones(3, bool)) == (None, None, 0)


def test_a_pool_without_any_variance_keeps_tau_and_is_not_converged():
    from phoskintime.networkmodel.uncertainty.empirical_bayes import run_empirical_bayes

    def inner(values, theta):
        return {"theta": theta, "objective": 1.0, "ln_members": {"g": np.array([-2.0, -2.0])},
                "V": {"g": np.full(2, np.nan)}}

    out = run_empirical_bayes({"g": (-2.0, 0.7)}, inner, theta0=np.zeros(1), max_iter=4)
    assert out["status"] == "empirical_bayes_not_converged" and out["values"]["g"] == (-2.0, 0.7)
    assert out["history"][0]["V"]["g"]["n_used"] == 0
