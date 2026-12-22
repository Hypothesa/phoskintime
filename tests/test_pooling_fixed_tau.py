"""c_k pooling = "fixed_tau" (owner POOLING_DECISION_1 item 4 / POOLING_GENERAL "fixed_tau"): ln c_k ~ N(mu, tau²) with
mu estimated (broad normal hyperprior on the design middle) and tau FIXED by the priors file (default 1.0, ln scale).
The joint-MAP estimated-tau mode is removed (POOLING_GENERAL 1): its names stop with an error naming empirical_bayes.

Without JAX (PHASE_FINAL_ADD6/ADD7): the no-collapse fit uses the gradient written out in numpy, and the θ seam
(formerly backend.prior_term_from_theta) is checked on phoskintime.networkmodel.fit.objective_np.Objective."""
import math
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
NAMES = ["c_k[K0]", "c_k[K1]", "c_k[K2]", "A_i[P0]", "B_i[P0]", "C_i[P0]", "D_i[P0]", "Dp_i[P0_S1]", "E_i[P0]",
         "tf_scale"]
LO = np.array([1e-4, 2e-4, 1e-4, 2e-5, 1e-4, 3e-5, 1e-4, 1e-4, 1e-4, 0.5])
HI = np.array([11.0, 5.0, 11.0, 8.0, 0.6, 65.0, 9.2, 9.2, 9.2, 5.0])
BETA = {"K0": 0.3, "K1": -1.73}


def _spec(pooling, **extra):
    from phoskintime.networkmodel.fit.priors import load_spec

    spec = load_spec(ROOT / "configs" / "priors_lognormal.toml")
    spec["group"]["c_k"]["pooling"] = pooling
    spec["group"]["c_k"].update(extra)
    return spec


def _resolve(pooling="fixed_tau", fixed=None, **extra):
    from phoskintime.networkmodel.fit.priors import resolve

    return resolve(_spec(pooling, **extra), NAMES, LO, HI, fixed=fixed, kinopt_beta=BETA, pseudo_observation_weight=1.0)


def test_fixed_tau_has_one_hyperparameter_mu_centred_on_the_design_middle():
    pr = _resolve()
    assert pr.n_hyper == 1
    (mu,) = pr.hyper_rows
    assert mu["parameter"] == "c_k_hyper[mu]"
    mids = [math.log(math.sqrt(LO[k] * HI[k])) for k in range(3)]
    # c_k's width: design_range/4_within_bounds (owner decision 2026-12-22, V73 (3)), from each member's own centre
    members = {r["parameter"]: r for r in pr.rows if r["group"] == "c_k"}
    widths = []
    for k in range(3):
        c = members[NAMES[k]]["center"]
        d = min(math.log(HI[k]) - math.log(c), math.log(c) - math.log(LO[k]))
        widths.append(min((math.log(HI[k]) - math.log(LO[k])) / 4, d / 1.96))
    assert math.isclose(mu["center"], float(np.mean(mids)), rel_tol=1e-12)
    assert math.isclose(mu["width"], float(np.mean(widths)), rel_tol=1e-12)
    assert mu["hyper_width"] == 1.0 and "fixed" in mu["source"]
    assert mu["lower"] == 1e-4 and mu["upper"] == 11.0
    assert _resolve(tau=0.5).hyper_rows[0]["hyper_width"] == 0.5


def test_fixed_tau_term():
    pr = _resolve(tau=0.7)
    x = np.array([0.2, 0.05, 1.5, 1.0, 0.05, 0.5, 0.05, 0.1, 1.0, 1.0])
    m = 0.4
    ind = sum(((math.log(v) - math.log(r["center"])) / r["width"]) ** 2
              for r, v in zip(pr.rows, x) if r["family"] == "lognormal" and r["pooling"] == "none")
    mu, (h,) = math.log(m), pr.hyper_rows
    pooled = float(np.sum(((np.log(x[:3]) - mu) / 0.7) ** 2)) + ((mu - h["center"]) / h["width"]) ** 2
    # each member's prior is truncated to its bounds; its normaliser depends on mu (owner decision 2026-12-22)
    from scipy.stats import norm

    sd = pr._sigma_eff(0.7)
    log_z = sum(math.log(norm.cdf((math.log(HI[k]) - mu) / sd) - norm.cdf((math.log(LO[k]) - mu) / sd))
                for k in range(3))
    pooled += log_z / pr._kappa()
    assert math.isclose(float(pr.term(x, np.asarray([m]))), ind + pooled, rel_tol=1e-12)


def test_fixed_tau_does_not_collapse():
    """K = 40 kinases, half informed by data (ln c_k ≈ d_k, sd 0.1), tau = 1: informed members keep their spread and
    move by at most tau-shrinkage (σ²/(σ²+τ²) ≈ 1 %) towards mu; uninformed members go to mu-hat."""
    from scipy.optimize import minimize

    from phoskintime.networkmodel.fit.priors import resolve

    K = 40
    names = [f"c_k[K{k}]" for k in range(K)]
    lo, hi = np.full(K, 1e-4), np.full(K, 11.0)
    spec = _spec("fixed_tau")
    spec["group"] = {"c_k": spec["group"]["c_k"]}
    pr = resolve(spec, names, lo, hi, kinopt_beta={}, pseudo_observation_weight=1.0)
    rng = np.random.default_rng(3)
    d = rng.normal(-1.0, 1.2, K)
    informed = np.arange(K) < K // 2
    sigma = 0.1

    (h,) = pr.hyper_rows
    tau, mu0, s_mu = float(h["hyper_width"]), float(h["center"]), float(h["width"])
    assert pr.aggregation == "sum" and all(r["pooling"] == "fixed_tau" for r in pr.rows)

    def f(z):  # z = (ln c_1..K, ln m)
        lc, lm = z[:K], z[K:]
        data = np.sum(np.where(informed, ((lc - d) / sigma) ** 2, 0.0))
        return data + pr.term(np.exp(lc), np.exp(lm))

    def grad(z):  # of f: the pooled term strength·(Σ ((lc − lm)/τ)² + ((lm − mu0)/s_mu)²)
        lc, lm = z[:K], z[K]
        g = np.empty(K + 1)
        g[:K] = 2.0 * np.where(informed, (lc - d) / sigma ** 2, 0.0) + 2.0 * pr.strength * (lc - lm) / tau ** 2
        g[K] = 2.0 * pr.strength * (-np.sum(lc - lm) / tau ** 2 + (lm - mu0) / s_mu ** 2)
        return g

    z0 = np.zeros(K + 1)
    res = minimize(lambda z: (f(z), grad(z)), z0, jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 10000})
    lc, mu = res.x[:K], res.x[K]
    shift = np.abs(lc[informed] - d[informed])
    assert np.all(shift <= 0.02 * np.abs(d[informed] - mu) + 1e-6)
    assert np.std(lc[informed]) >= 0.95 * np.std(d[informed])
    np.testing.assert_allclose(lc[~informed], mu, atol=1e-5)


def test_removed_estimated_tau_mode_stops_with_an_error_naming_empirical_bayes():
    from phoskintime.networkmodel.fit.priors import PriorSpecError

    for name in ("partial", "partial_estimated_tau"):
        with pytest.raises(PriorSpecError, match="empirical_bayes"):
            _resolve(name)
    assert _resolve("empirical_bayes").n_hyper == 0  # POOLING_GENERAL: mu, tau come from the outer loop


def test_fixed_tau_round_trip_seam_and_adapters(tmp_path):
    from types import SimpleNamespace

    from phoskintime.networkmodel.fit.objective_np import Objective
    from phoskintime.networkmodel.model.parameterisation import to_physical_np
    from phoskintime.networkmodel.fit.priors import Prior

    pr = _resolve(tau=0.8)
    pr.to_csv(tmp_path / "p.csv")
    back = Prior.from_csv(tmp_path / "p.csv")
    assert back.n_hyper == 1 and back.hyper_rows[0]["hyper_width"] == 0.8
    slices = {"c_k": slice(0, 3), "A_i": slice(3, 4), "B_i": slice(4, 5), "C_i": slice(5, 6), "D_i": slice(6, 7),
              "Dp_i": slice(7, 8), "E_i": slice(8, 9), "tf_scale": slice(9, 10)}
    raw = np.linspace(-2.0, 1.0, 11)
    sp = to_physical_np(raw)
    problem = SimpleNamespace(sys=SimpleNamespace(), prior=back, lambdas={}, loss_data={}, data_mode=SimpleNamespace(),
                              slices=slices, solver_times=np.zeros(1), noise=None)
    ob = Objective(problem)
    ob.trajectory = lambda theta: (ob.time_grid, np.ones((1, 1)))  # the prior term only
    assert float(ob.terms(raw)["prior_term"]) == float(pr.term(sp[:10], sp[10:]))
    assert pr.hyper_init().shape == (1,) and pr.hyper_bounds()[0].shape == (1,)
    # PHASE_FINAL_ADD7 item 5: the PEtab form is the members' marginal prior (mu integrated out) plus the correlation
    import math

    h = pr.hyper_rows[0]
    tab = pr.to_petab().set_index("parameterName")
    corr = pr.petab_correlation()
    members = sorted({n for pair in corr for n in pair})
    assert len(members) >= 2
    sd = pr._sigma_eff(math.sqrt(h["hyper_width"] ** 2 + h["width"] ** 2))
    for name in members:
        assert tab.loc[name, "objectivePriorType"] == "parameterScaleNormal"
        assert tab.loc[name, "objectivePriorParameters"] == f"{h['center']!r};{sd!r}"
    rho = h["width"] ** 2 / (h["hyper_width"] ** 2 + h["width"] ** 2)
    assert all(abs(v - rho) < 1e-15 for v in corr.values())


def test_fixed_tau_conditional_mu_minimises_the_pooled_term():
    """The conditional mu (the fit maps sbmlsim's repeats back with it) is the minimiser of the pooled penalty term
    in mu; the marginal prior + correlation is that term minimised over mu, up to a constant."""
    import numpy as np

    pr = _resolve(tau=0.8)
    rng = np.random.default_rng(0)
    th = np.exp(rng.normal(-2.0, 1.0, len(pr.rows)))
    mu_hat = pr.conditional_mu(th)
    f = lambda m: float(pr._pooled(th, np.asarray([m])))  # noqa: E731
    lo, hi = pr.hyper_rows[0]["lower"], pr.hyper_rows[0]["upper"]
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), 2001))
    assert f(mu_hat[0]) <= min(f(g) for g in grid) + 1e-12
