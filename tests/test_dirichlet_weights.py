"""λ option 4 (fit.dirichlet; no-hardcoding run, phase 4): the kinase network's weights fitted on a simplex per site
with a Dirichlet prior centred on the given weights and a fitted concentration κ."""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import stats

from phoskintime.networkmodel.fit import dirichlet as D
from phoskintime.networkmodel.model import mechanism as M

EXAMPLE = M.MODELS_DIR / "examples" / "dirichlet_weights.toml"
LIKELIHOOD = M.MODELS_DIR.parent / "configs" / "priors_likelihood.toml"


@pytest.mark.parametrize("w0, kappa, ell", [
    ([0.2, 0.8], 5.0, [0.1, -0.3]),
    ([0.5, 0.3, 0.2], 40.0, [-1.0, 0.4, 0.0]),
    ([0.01, 0.09, 0.9], 0.7, [2.0, -2.0, 0.5]),
])
def test_the_density_is_the_dirichlet_one(w0, kappa, ell):
    w0, ell = np.asarray(w0), np.asarray(ell)
    v = np.exp(ell)
    t, w = v.sum(), v / v.sum()
    alpha = kappa * w0
    # log p(ℓ) = log Dir(w; α) + log Gamma(t; Σα = κ, rate κ) + log t + Σ log w
    expected = (stats.dirichlet.logpdf(w, alpha) + stats.gamma.logpdf(t, a=alpha.sum(), scale=1.0 / kappa)
                + math.log(t) + float(np.sum(np.log(w))))
    assert D.log_density(ell, w0, kappa) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    # and the independent Gammas on v, with the Jacobian of ℓ = ln v
    direct = float(np.sum(stats.gamma.logpdf(v, a=alpha, scale=1.0 / kappa) + ell))
    assert D.log_density(ell, w0, kappa) == pytest.approx(direct, rel=1e-12, abs=1e-12)


def test_the_shares_are_dirichlet_distributed():
    rng = np.random.default_rng(0)
    w0, kappa = np.array([0.6, 0.3, 0.1]), 12.0
    v = rng.gamma(kappa * w0, 1.0 / kappa, size=(200_000, 3))
    w = v / v.sum(axis=1, keepdims=True)
    mean = w0
    var = w0 * (1 - w0) / (kappa + 1)  # Dirichlet(κ w0)
    assert np.allclose(w.mean(axis=0), mean, atol=3e-3)
    assert np.allclose(w.var(axis=0), var, rtol=2e-2)
    assert np.allclose(v.sum(axis=1).mean(), 1.0, atol=3e-3)  # t ~ Gamma(κ, rate κ): mean 1


def test_a_large_concentration_pins_the_weights():
    """MAP of a row's shares under the prior and a data term that pulls them away: κ -> ∞ gives w0."""
    from scipy.optimize import minimize

    w0, pull = np.array([0.7, 0.2, 0.1]), np.array([0.1, 0.1, 0.8])

    def map_shares(kappa):
        def f(ell):
            w = D.shares(np.exp(ell))
            return 50.0 * float(np.sum((w - pull) ** 2)) - D.log_density(ell, w0, kappa)
        res = minimize(f, np.log(w0), method="BFGS", options={"gtol": 1e-10})
        return D.shares(np.exp(res.x))

    gaps = [float(np.abs(map_shares(k) - w0).max()) for k in (1.0, 1e2, 1e4, 1e6)]
    assert gaps[0] > 0.1  # a weak prior lets the data move the shares
    assert all(b < a for a, b in zip(gaps, gaps[1:]))
    assert gaps[-1] < 1e-3


def test_prepare_keeps_the_given_network_at_its_centre():
    W = sp.csr_matrix(np.array([[0.3, 0.7, 0.0], [0.0, 2.0, 0.0], [0.5, 0.0, 1e-6]]))
    prep = D.prepare(W, lambda r, c: (f"s{r}", f"k{c}"), floor=1e-3)
    assert [r["row"] for r in prep["rows"]] == [0, 2]  # the one-kinase row is not fitted
    assert prep["entities"] == [("s0", "k0"), ("s0", "k1"), ("s2", "k0"), ("s2", "k2")]
    # without a floored entry, W at the start is the given W
    at_start = D.weights_of(prep, prep["start"])
    assert at_start[(0, 0)] == pytest.approx(0.3, rel=1e-15) and at_start[(0, 1)] == pytest.approx(0.7, rel=1e-15)
    # the floor lifts the tiny share (1e-6 / 0.500001 < 1e-3); the row keeps its total
    assert prep["rows"][1]["centre"][1] == pytest.approx(1e-3 / (0.5 / 0.500001 + 1e-3), rel=1e-12)
    assert at_start[(2, 0)] + at_start[(2, 2)] == pytest.approx(0.500001, rel=1e-12)
    with pytest.raises(D.DirichletError, match="no positive weight"):
        D.centre([0.0, 0.0], 1e-3)


def test_the_example_declares_the_groups():
    from phoskintime.networkmodel.model import edges as E
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    mech = M.load(EXAMPLE)
    s = E.get(mech, "site_kinases")
    assert s.estimated and s.dirichlet.kappa_start == 20.0 and s.dirichlet.weight_bounds == (1e-4, 10.0)
    assert ParameterTable.of(mech).ids[-2:] == ["v_site_kinases", "kappa_site_kinases"]


def _problem(tmp_path, mechanism, prior=LIKELIHOOD):
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    obs = "log_fc_gaussian" if prior == LIKELIHOOD else "linear_fc_mse"  # a likelihood prior needs the likelihood
    return api.problem(conf, ["--mechanism", str(mechanism), "--prior-file", str(prior), "--observation-model", obs],
                       work_dir=tmp_path / "w")


def test_the_run_fits_the_shares_with_the_dirichlet_term(tmp_path):
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    prob = _problem(tmp_path, EXAMPLE)
    names = list(prob.parameter_names)
    v_names = [n for n in names if n.startswith("v_site_kinases[")]
    assert v_names and "kappa_site_kinases" in names
    prep = prob.sys.dirichlet["site_kinases"]
    assert len(v_names) == len(prep["entities"])
    terms = prob.prior.dirichlet
    assert len(terms) == 1 and terms[0]["kappa"] == "kappa_site_kinases"
    assert [m for r in terms[0]["rows"] for m in r["members"]] == v_names
    theta = np.asarray(prob.theta_start, float)
    assert np.isfinite(prob.value(theta))

    # the prior term holds the Dirichlet density at the start (v = centre, κ = 20)
    from phoskintime.networkmodel.model import parameterisation as P

    phys = np.asarray(P.to_physical_np(theta[: prob.n_model]), float)
    pos = {n: k for k, n in enumerate(names)}
    expected = -sum(D.log_density(np.log([phys[pos[m]] for m in r["members"]]), r["centre"], phys[pos["kappa_site_kinases"]])
                    for r in terms[0]["rows"])
    flat = prob.prior.without_term()
    assert flat.dirichlet  # the layout keeps the terms; mode none adds none
    got = prob.prior.neg_log_density(phys) - _without_dirichlet(prob.prior).neg_log_density(phys)
    assert got == pytest.approx(expected, rel=1e-10)

    # the SBML model reads the shares: doubling one edge's v moves that site's weights, keeping the row's total
    r = prep["rows"][0]
    m = model_of(prob.sys)
    from phoskintime.networkmodel.exchange.sbml import sid

    w_ids = [sid("w_site_kinases", lab, k) for lab, k in r["entities"]]
    m.set_parameters(prob.sys)
    before = np.array([m.rr[w] for w in w_ids])
    assert before.sum() == pytest.approx(r["scale"], rel=1e-12)
    v = prob.sys.v_site_kinases.copy()
    v[0] *= 2.0
    prob.sys.update(v_site_kinases=v)
    m.set_parameters(prob.sys)
    after = np.array([m.rr[w] for w in w_ids])
    assert after.sum() == pytest.approx(r["scale"], rel=1e-12) and after[0] > before[0]
    # the parameter table of the run's result files names the edge
    from phoskintime.networkmodel.fit.problem import parameter_rows

    rows = parameter_rows(prob).set_index("parameter")
    e = rows.loc[v_names[0]]
    assert (e["group"], e["per"]) == ("v_site_kinases", "edge") and e["kinase"] == v_names[0][:-1].split("|")[1]
    assert rows.loc["kappa_site_kinases", "per"] == "global"
    # System.update rebuilt W at the same shares (for the exports that read the matrix)
    W = prob.sys.W_global.tocsr()
    assert [W[r["row"], c] for c in r["columns"]] == pytest.approx(after.tolist(), rel=1e-12)


def _without_dirichlet(prior):
    from dataclasses import replace

    return replace(prior, dirichlet=[])


def test_petab_and_a_penalty_prior_refuse_it(tmp_path):
    prob = _problem(tmp_path, EXAMPLE)
    with pytest.raises(ValueError, match="PEtab has no Dirichlet prior"):
        prob.prior.to_petab()
    from phoskintime.networkmodel.fit import fit_pypesto, fit_sbmlsim

    eff = dict(getattr(prob, "settings", None) or {})
    for engine in (fit_sbmlsim, fit_pypesto):
        assert any("Dirichlet" in w for w in engine.unsupported(prob, eff)), engine.__name__
    with pytest.raises(Exception, match="mode \"likelihood\""):
        _problem(tmp_path / "pen", EXAMPLE, prior=M.MODELS_DIR.parent / "configs" / "priors_lognormal.toml")


def test_the_preset_has_no_dirichlet_term(tmp_path):
    # the example project's model is the distributive one (the other presets: tests/test_edge_sets.py, golden files)
    prob = _problem(tmp_path, M.MODELS_DIR / "distributive.toml")
    assert prob.prior.dirichlet == [] and prob.sys.dirichlet == {}
    assert not any(n.startswith(("v_", "kappa_")) for n in prob.parameter_names)


def test_a_model_without_data_refuses_it():
    from phoskintime.networkmodel.model import unfitted as U

    with pytest.raises(U.UnfittedError, match="λ option 4"):
        U.build(EXAMPLE, None, None, parameters={}, provenance={})


def test_the_run_refuses_what_it_cannot_fit(tmp_path):
    from types import SimpleNamespace

    from phoskintime.networkmodel.fit.posterior_objective import dirichlet_rows

    idx = SimpleNamespace(proteins=["A"], sites=[["S_1"]], kinases=["K1", "K2"])
    W = sp.csr_matrix(np.array([[0.4, 0.6]]))
    mech = M.load(EXAMPLE)
    with pytest.raises(ValueError, match="weight_smoothing_estimate"):
        dirichlet_rows(mech, idx, W, weight_smoothing=True)
    rows = dirichlet_rows(mech, idx, W)
    assert idx.edge_entities == {"site_kinases": [("A_S_1", "K1"), ("A_S_1", "K2")]}
    assert rows["site_kinases"]["start"].tolist() == pytest.approx([0.4, 0.6], rel=1e-15)
    text = EXAMPLE.read_text(encoding="utf-8").replace('id = "site_kinases"\nweights', 'id = "regulators"\nweights')
    p = tmp_path / "tf.toml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="site_kinases"):
        dirichlet_rows(M.load(p), idx, W)
