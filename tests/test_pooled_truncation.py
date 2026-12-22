"""Pooled priors whose hyperparameters are fitted (owner decision 2026-12-22, KNOWN_ISSUES V73): each member's prior
is truncated to its bounds, and the normaliser Z_k depends on the fitted hyperparameters, so it is part of the
objective (fixed_tau: ``Prior._pooled`` and ``conditional_mu``; empirical_bayes: the M-step of ``pool_update``).
Every normaliser is checked against a numerical integral of the density, not against the formula it uses."""
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from phoskintime.networkmodel.fit.priors import truncation_log_z
from phoskintime.networkmodel.uncertainty.empirical_bayes import pool_update, tau_update
from tests.test_pooling_fixed_tau import _resolve


def _log_z_quad(mu, sd, a, b):
    inside = [mu] if a < mu < b else None  # the peak, so that a narrow density is not missed
    val, _ = quad(lambda x: math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)), a, b,
                  epsabs=0.0, epsrel=1e-13, limit=200, points=inside)
    return math.log(val)


@pytest.mark.parametrize("mu, sd, a, b", [(0.0, 1.0, -1.0, 2.0), (3.0, 0.5, -2.0, 2.5), (-1.0, 2.0, 0.0, 6.0),
                                          (5.0, 0.3, -1.0, 4.0), (0.2, 0.1, -0.05, 0.3)])
def test_the_normaliser_equals_the_numerical_integral(mu, sd, a, b):
    assert math.isclose(float(truncation_log_z(mu, sd, a, b)), _log_z_quad(mu, sd, a, b), rel_tol=1e-9,
                        abs_tol=1e-12)


def _tight():
    """A fixed_tau pool whose members' bounds are close to mu (Z_k < 1 and changes with mu)."""
    pr = _resolve(tau=0.7)
    for k in range(3):
        pr.rows[k]["lower"], pr.rows[k]["upper"] = 0.05, 0.8
    pr.forget_plan()
    return pr


def test_fixed_tau_term_is_minus_twice_the_truncated_log_density_over_kappa():
    """κ·_pooled = Σ_k −log p_trunc(ln θ_k | mu) + hyperprior, up to a θ- and mu-free constant; p_trunc integrated
    numerically. Compared at two values of mu, so the constant cancels."""
    pr = _tight()
    x = np.array([0.2, 0.1, 0.4, 1.0, 0.05, 0.5, 0.05, 0.1, 1.0, 1.0])
    kappa = pr._kappa()
    h = pr.hyper_rows[0]
    sd = pr._sigma_eff(float(h["hyper_width"]))
    a, b = math.log(0.05), math.log(0.8)

    def direct(mu):  # −log density of the members (truncated) and of mu (its hyperprior, untruncated: a constant)
        z = _log_z_quad(mu, sd, a, b)
        members = sum(0.5 * ((math.log(x[k]) - mu) / sd) ** 2 + z for k in range(3))
        return members + kappa * ((mu - h["center"]) / h["width"]) ** 2

    m1, m2 = math.log(0.12), math.log(0.6)
    got = kappa * (pr._pooled(x, [math.exp(m1)]) - pr._pooled(x, [math.exp(m2)]))
    assert math.isclose(got, direct(m1) - direct(m2), rel_tol=1e-8)


def test_conditional_mu_minimises_the_truncated_term_and_moves_off_the_closed_form():
    pr = _tight()
    x = np.array([0.7, 0.75, 0.6, 1.0, 0.05, 0.5, 0.05, 0.1, 1.0, 1.0])  # members near their upper bound
    (got,) = pr.conditional_mu(x)
    lo, hi = math.log(pr.hyper_rows[0]["lower"]), math.log(pr.hyper_rows[0]["upper"])
    best = minimize_scalar(lambda m: pr._pooled(x, [math.exp(m)]), bounds=(lo, hi), method="bounded",
                           options={"xatol": 1e-12}).x
    assert math.isclose(math.log(got), best, abs_tol=1e-7)
    h = pr.hyper_rows[0]
    tau2, s2 = float(h["hyper_width"]) ** 2, float(h["width"]) ** 2
    closed = (np.sum(np.log(x[:3])) / tau2 + h["center"] / s2) / (3 / tau2 + 1 / s2)
    assert abs(math.log(got) - closed) > 1e-3  # the normalisers matter here


def test_far_from_the_bounds_nothing_changes():
    """Members far from their bounds (Z_k = 1 in floating point): the term is exactly the untruncated one."""
    wide = _resolve(tau=0.01)
    xs = np.array([0.2, 0.21, 0.19, 1.0, 0.05, 0.5, 0.05, 0.1, 1.0, 1.0])
    hw = wide.hyper_rows[0]
    m = math.log(0.2)
    exact = (np.sum(((np.log(xs[:3]) - m) / 0.01) ** 2) + ((m - hw["center"]) / hw["width"]) ** 2)
    assert wide._pooled(xs, [0.2]) == exact


def test_empirical_bayes_m_step_with_truncation_maximises_the_truncated_marginal():
    """The truncated M-step's (mu, tau) is the fixed point of its two coordinate minimisations, each normaliser a
    numerical integral; without bounds (or far from them) it is the closed form, bit for bit."""
    m = np.array([0.1, 0.3, 0.35, 0.5])
    V = np.array([0.02, 0.03, 0.01, 0.02])
    a, b = np.full(4, -0.5), np.full(4, 0.6)
    mu, tau, n = pool_update(m, V, bounds=(a, b))
    assert n == 4

    def f_mu(x):
        return sum((mk - x) ** 2 / (2 * tau * tau) + _log_z_quad(x, tau, -0.5, 0.6) for mk in m)

    def f_u(u):
        t = math.exp(u)
        return sum(u + ((mk - mu) ** 2 + vk) / (2 * t * t) + _log_z_quad(mu, t, -0.5, 0.6)
                   for mk, vk in zip(m, V)) + u ** 2 / 2.0  # tau0 = 1, s_tau = 1

    assert math.isclose(minimize_scalar(f_mu, bounds=(-3, 3), method="bounded", options={"xatol": 1e-11}).x, mu,
                        abs_tol=1e-6)
    assert math.isclose(math.exp(minimize_scalar(f_u, bounds=(-4, 1), method="bounded",
                                                 options={"xatol": 1e-11}).x), tau, rel_tol=1e-6)
    mu0 = float(np.mean(m))
    tau0 = tau_update(float(np.sum((m - mu0) ** 2 + V)), 4)
    assert (mu, tau) != (mu0, tau0)
    assert pool_update(m, V) == (mu0, tau0, 4)
    assert pool_update(m, V, bounds=(np.full(4, -50.0), np.full(4, 50.0))) == (mu0, tau0, 4)
