"""POOLING_GENERAL (owner pooling decisions; design .mx/decisions/POOLING_GENERAL_design.md): pooling of any prior
group, pooling = "empirical_bayes", group_by. Tests a-e use a quadratic data term on ln θ (known posterior), no ODE.

Objective units: f = 2·κ1·(−log posterior), so data = κ1 Σ ((ln θ − d)/σ)² and Cov(ln θ) = 2·κ1·H_f⁻¹.

Without JAX (PHASE_FINAL_ADD6/ADD7): the gradient of the quadratic test objective is written out in numpy and its
Hessian is the central difference of that gradient (exact for a quadratic up to rounding); the JAX ln_variances
(Hessian / HVP-CG) and fit_pools were removed, so their tests (CG vs exact Hessian, the chain rule of ln_variances, the
fit_pools glue) are gone; the outer loop run_empirical_bayes and pool_update are tested as before."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
KAPPA = 3e-4
SIGMA = 0.1
LO, HI = 1e-6, 50.0
NAMES = ["c_k[K0]", "c_k[K1]", "c_k[K2]", "D_i[P0]", "D_i[P1]", "D_i[P2]", "tf_scale"]


def _spec(groups):
    from phoskintime.networkmodel.fit.priors import load_spec

    spec = load_spec(ROOT / "configs" / "priors_lognormal.toml")
    for g, keys in groups.items():
        spec["group"][g].update(keys)
    return spec


def _small(groups, spec_path=None, fixed=None):
    from phoskintime.networkmodel.fit.priors import resolve

    return resolve(_spec(groups), NAMES, np.full(7, 1e-4), np.full(7, 10.0), fixed=fixed, kinopt_beta={},
                   pseudo_observation_weight=KAPPA, spec_path=spec_path)


def _c_k_prior(K, pooling="empirical_bayes"):
    from phoskintime.networkmodel.fit.priors import resolve

    spec = _spec({"c_k": {"pooling": pooling, "center": "design_geomean"}})
    spec["group"] = {"c_k": spec["group"]["c_k"]}
    return resolve(spec, [f"c_k[K{k}]" for k in range(K)], np.full(K, LO), np.full(K, HI),
                   pseudo_observation_weight=KAPPA)


def _problem(d, sigma, informed):
    """(prior, objective builder, inner solver) for run_empirical_bayes on the quadratic data term."""
    K = len(d)
    prior = _c_k_prior(K)
    d, sigma = np.asarray(d, float), np.broadcast_to(np.asarray(sigma, float), (K,))
    assert all(r["family"] == "lognormal" for r in prior.rows)  # one residual per row, in row order

    def objective(values):
        """(f, ∇f) of z = ln θ: f = κ Σ_informed ((z − d)/σ)² + term(exp z), term = strength Σ r², r = (z − ln c)/w."""
        pr = prior.with_pool_values(values)
        w = np.array([r["width"] for r in pr.rows])

        def f(z):
            return KAPPA * np.sum(np.where(informed, ((z - d) / sigma) ** 2, 0.0)) + pr.term(np.exp(z))

        def grad(z):
            r = np.asarray(pr.residuals(np.exp(z)), float)
            return 2.0 * KAPPA * np.where(informed, (z - d) / sigma ** 2, 0.0) + 2.0 * pr.strength * r / w

        return f, grad

    def inner(values, z0):
        f, grad = objective(values)
        res = minimize(lambda z: (f(z), grad(z)), z0, jac=True,
                       method="L-BFGS-B", bounds=[(math.log(LO), math.log(HI))] * K,
                       options={"gtol": 1e-14, "ftol": 1e-17, "maxiter": 20000, "maxcor": 100})
        h = 1e-4  # central difference of the gradient: exact for this quadratic up to rounding
        H = np.empty((K, K))
        for j in range(K):
            e = np.zeros(K)
            e[j] = h
            H[:, j] = (grad(res.x + e) - grad(res.x - e)) / (2 * h)
        V = 2.0 * KAPPA * np.diag(np.linalg.inv(0.5 * (H + H.T)))
        return {"theta": res.x, "objective": float(res.fun), "ln_members": {"c_k": res.x.copy()}, "V": {"c_k": V}}

    return prior, objective, inner


def _run(d, sigma, informed, **kw):
    from phoskintime.networkmodel.uncertainty.empirical_bayes import run_empirical_bayes

    prior, _, inner = _problem(d, sigma, informed)
    out = run_empirical_bayes(prior.initial_pool_values(), inner, theta0=np.zeros(len(d)), **kw)
    return prior, out


def _draw(K, seed, mu=-2.0, tau=0.8, sigma=SIGMA):
    rng = np.random.default_rng(seed)
    truth = rng.normal(mu, tau, K)
    return truth + rng.normal(0.0, sigma, K), np.arange(K) < K // 2


def test_a_recovers_mu_and_tau_with_half_the_members_informed():
    K, mu_true, tau_true = 60, -2.0, 0.8
    d, informed = _draw(K, 5)
    _, out = _run(d, SIGMA, informed)
    mu, tau = out["values"]["c_k"]
    z = out["theta"]
    assert out["status"] == "converged" and out["iterations"] <= 50
    assert abs(mu - mu_true) <= 3 * tau_true / math.sqrt(K)
    assert abs(tau - tau_true) / tau_true <= 0.30
    assert np.all(np.abs(z[informed] - d[informed]) <= 0.02 * np.abs(d[informed] - mu) + 1e-3)
    assert np.all(np.abs(z[~informed] - mu) < 0.05)


def test_b_all_uninformed_stays_at_the_hyperprior_mode():
    K = 20
    _, out = _run(np.zeros(K), SIGMA, np.zeros(K, bool))
    mu, tau = out["values"]["c_k"]
    assert out["status"] == "converged"
    assert 1.0 / 1.5 <= tau <= 1.5  # hyperprior mode of ln tau: tau0 = 1
    assert math.isclose(mu, 0.5 * (math.log(LO) + math.log(HI)), abs_tol=0.05)  # nothing moves it


def test_c_strong_outlier_stays_inside_its_data_only_interval():
    d, informed = _draw(40, 7)
    d = d.copy()
    d[0] = -2.0 + 4 * 0.8
    sigma = np.full(40, SIGMA)
    sigma[0] = 0.01
    informed = informed.copy()
    informed[0] = True
    _, out = _run(d, sigma, informed)
    assert out["status"] == "converged"
    assert abs(out["theta"][0] - d[0]) <= 1.96 * 0.01


@pytest.mark.parametrize("K", [10, 50, 200])
def test_d_scaling_and_the_laplace_variance_matches_the_closed_form(K):
    d, informed = _draw(K, 11)
    prior, objective, inner = _problem(d, SIGMA, informed)
    values = prior.initial_pool_values()
    exact = inner(values, np.zeros(K))["V"]["c_k"]
    s2 = SIGMA ** 2
    tau2 = values["c_k"][1] ** 2
    np.testing.assert_allclose(exact[informed], 1 / (1 / s2 + 1 / tau2), rtol=1e-6)
    np.testing.assert_allclose(exact[~informed], tau2, rtol=1e-6)
    t0 = time.perf_counter()
    _, out = _run(d, SIGMA, informed)
    wall = time.perf_counter() - t0
    mu, tau = out["values"]["c_k"]
    print(f"K={K}: status={out['status']} iterations={out['iterations']} mu={mu:.4f} tau={tau:.4f} "
          f"tau_rel_error={abs(tau - 0.8) / 0.8:.3f} wall_per_iteration={wall / out['iterations']:.3f}s")
    assert out["status"] == "converged"


def test_e_group_with_one_member_raises():
    from phoskintime.networkmodel.fit.priors import PriorSpecError

    with pytest.raises(PriorSpecError, match="at least two"):
        _small({"c_k": {"pooling": "empirical_bayes"}}, fixed=[False, True, True] + [False] * 4)


def test_tf_scale_pooling_is_refused_and_pooling_needs_lognormal():
    from phoskintime.networkmodel.fit.priors import PriorSpecError

    with pytest.raises(PriorSpecError, match=r"single \(global\) parameter"):
        _small({"tf_scale": {"family": "lognormal", "center": 1.0, "width": 1.0, "pooling": "fixed_tau"}})
    with pytest.raises(PriorSpecError, match="lognormal"):
        _small({"D_i": {"family": "normal", "pooling": "empirical_bayes"}})


def test_fixed_tau_for_another_group_has_its_own_hyperparameter(tmp_path):
    from scipy.stats import norm

    from phoskintime.networkmodel.fit.priors import Prior

    pr = _small({"D_i": {"pooling": "fixed_tau"}, "c_k": {"pooling": "fixed_tau", "tau": 0.5}})
    assert [h["parameter"] for h in pr.hyper_rows] == ["c_k_hyper[mu]", "D_i_hyper[mu]"]
    x = np.array([0.2, 0.05, 1.5, 0.3, 0.02, 0.1, 1.0])
    m = np.array([0.4, 0.07])
    expected = 0.0
    for (ks, tau, hm, h) in ((range(0, 3), 0.5, m[0], pr.hyper_rows[0]), (range(3, 6), 1.0, m[1], pr.hyper_rows[1])):
        mu = math.log(hm)
        expected += sum(((math.log(x[k]) - mu) / tau) ** 2 for k in ks) + ((mu - h["center"]) / h["width"]) ** 2
        # each member truncated to its bounds; the normaliser depends on mu (owner decision 2026-12-22)
        sd = pr._sigma_eff(tau)
        expected += sum(math.log(norm.cdf((math.log(pr.rows[k]["upper"]) - mu) / sd)
                                 - norm.cdf((math.log(pr.rows[k]["lower"]) - mu) / sd)) for k in ks) / KAPPA
    assert math.isclose(float(pr.term(x, m)), KAPPA * expected, rel_tol=1e-12)
    pr.to_csv(tmp_path / "p.csv")
    back = Prior.from_csv(tmp_path / "p.csv")
    assert back.n_hyper == 2 and math.isclose(float(back.term(x, m)), float(pr.term(x, m)), rel_tol=1e-12)


def test_group_by_makes_one_pool_per_subgroup(tmp_path):
    (tmp_path / "sub.csv").write_text("entity,subgroup\nK0,tyr\nK1,tyr\n")
    pr = _small({"c_k": {"pooling": "fixed_tau", "group_by": "sub.csv"}, "D_i": {"pooling": "empirical_bayes"}},
                spec_path=tmp_path / "priors.toml")
    assert [h["parameter"] for h in pr.hyper_rows] == ["c_k_hyper[tyr][mu]", "c_k_hyper[default][mu]"]
    assert [r["pool"] for r in pr.rows[:3]] == ["c_k:tyr", "c_k:tyr", "c_k:default"]
    assert list(pr.pools("empirical_bayes")) == ["D_i"]


def test_empirical_bayes_values_enter_as_a_fixed_lognormal_and_round_trip(tmp_path):
    from phoskintime.networkmodel.fit.priors import Prior

    pr = _small({"D_i": {"pooling": "empirical_bayes"}})
    assert pr.n_hyper == 0  # nothing on the tail of theta
    mu0, tau0 = pr.initial_pool_values()["D_i"]
    assert math.isclose(mu0, 0.5 * (math.log(1e-4) + math.log(10.0))) and tau0 == 1.0
    set_ = pr.with_pool_values({"D_i": (-3.0, 0.4)})
    for r in set_.rows[3:6]:
        assert math.isclose(r["center"], math.exp(-3.0)) and r["width"] == 0.4
    x = np.array([0.2, 0.05, 1.5, 0.3, 0.02, 0.1, 1.0])
    diff = sum(((math.log(x[k]) + 3.0) / 0.4) ** 2 - ((math.log(x[k]) - math.log(pr.rows[k]["center"])) /
                                                       pr.rows[k]["width"]) ** 2 for k in range(3, 6))
    assert math.isclose(float(set_.term(x)) - float(pr.term(x)), KAPPA * diff, rel_tol=1e-10)
    set_.to_csv(tmp_path / "p.csv")
    assert "D_i_pool[mu]" in (tmp_path / "p.csv").read_text()
    back = Prior.from_csv(tmp_path / "p.csv")
    assert back.n == 7 and back.n_hyper == 0
    assert math.isclose(float(back.term(x)), float(set_.term(x)), rel_tol=1e-12)


def test_without_pooling_the_resolved_file_is_unchanged(tmp_path):
    _small({}).to_csv(tmp_path / "p.csv")
    assert "pool_id" not in (tmp_path / "p.csv").read_text().splitlines()[0]


def test_floor_is_a_failure_and_members_without_a_variance_are_left_out_of_tau():
    from phoskintime.networkmodel.uncertainty.empirical_bayes import pool_update, run_empirical_bayes

    mu, tau, n_used = pool_update(np.array([-1.0, 1.0, 5.0]), np.array([0.5, 0.5, np.nan]))
    assert math.isclose(mu, 5.0 / 3) and n_used == 2

    def inner(values, z0):  # all members identical and sharp: tau runs to zero
        return {"theta": z0, "objective": 1.0, "ln_members": {"g": np.zeros(500)}, "V": {"g": np.full(500, 1e-12)}}

    out = run_empirical_bayes({"g": (0.0, 1.0)}, inner, theta0=np.zeros(1))
    assert out["status"] == "empirical_bayes_floor"


def test_not_converged_is_reported():
    from phoskintime.networkmodel.uncertainty.empirical_bayes import run_empirical_bayes

    calls = []

    def inner(values, z0):
        calls.append(1)
        return {"theta": z0, "objective": float(len(calls)), "ln_members": {"g": np.array([-1.0, 1.0])},
                "V": {"g": np.array([0.1, 0.1])}}

    out = run_empirical_bayes({"g": (0.0, 1.0)}, inner, theta0=np.zeros(1), max_iter=2)
    assert out["status"] == "empirical_bayes_not_converged" and out["iterations"] == 2 == len(calls)
    assert len(out["history"]) == 2 and {"mu", "tau", "objective", "V"} <= set(out["history"][0])


def test_independent_prior_is_the_none_prior():
    pr = _small({"D_i": {"pooling": "empirical_bayes"}})
    none = _small({})
    x = np.array([0.2, 0.05, 1.5, 0.3, 0.02, 0.1, 1.0])
    assert float(pr.independent().term(x)) == float(none.term(x))
