"""λ option 4 (fit.dirichlet; no-hardcoding run, phase 4): the kinase network's weights fitted on a simplex per site
with a Dirichlet prior centred on the given weights and a fitted concentration κ; since round 2 the TF network's too
(per gene, a simplex over |w| with each edge's sign kept, its own κ)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import stats

from phoskintime.networkmodel.fit import dirichlet as D
from phoskintime.networkmodel.model import mechanism as M
from tests.policy_pin import pin_data

EXAMPLE = M.MODELS_DIR / "examples" / "dirichlet_weights.toml"
TF_EXAMPLE = M.MODELS_DIR / "examples" / "dirichlet_tf_weights.toml"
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

    conf = pin_data(api.write_example(tmp_path / "proj"))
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

    from phoskintime.networkmodel.fit.posterior_objective import dirichlet_rows

    idx = SimpleNamespace(proteins=["A"], sites=[["S_1"]], kinases=["K1", "K2"])
    W = sp.csr_matrix(np.array([[0.4, 0.6]]))
    mech = M.load(EXAMPLE)
    with pytest.raises(ValueError, match="weight_smoothing_estimate"):
        dirichlet_rows(mech, idx, W, weight_smoothing=True)
    rows = dirichlet_rows(mech, idx, W)
    assert idx.edge_entities == {"site_kinases": [("A_S_1", "K1"), ("A_S_1", "K2")]}
    assert rows["site_kinases"]["start"].tolist() == pytest.approx([0.4, 0.6], rel=1e-15)
    # the TF network is fitted too (round 2); it needs the TF matrix
    text = EXAMPLE.read_text(encoding="utf-8").replace('id = "site_kinases"\nweights', 'id = "regulators"\nweights')
    p = tmp_path / "tf.toml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="needs the TF network"):
        dirichlet_rows(M.load(p), idx, W)
    TF = sp.csr_matrix(np.array([[0.0]]))
    assert dirichlet_rows(M.load(p), idx, W, tf_mat=TF) == {"regulators": {"entities": [], "start": pytest.approx([]),
                                                                         "rows": []}}
    # a file's own set is refused (open item)
    from phoskintime.networkmodel.model import edges as E

    own = E.EdgeSet("mine", "kinase", "site", "file", edges=(E.Edge("K1", ("A", "S_1"), 1.0),), weights="dirichlet",
                    dirichlet=E.get(mech, "site_kinases").dirichlet)
    with pytest.raises(ValueError, match=r"\['mine'\]"):
        dirichlet_rows(SimpleNamespace(edges=(*E.DEFAULT, own)), idx, W)


# ---- the TF network (regulators; no-hardcoding run, round 2) ---------------------------------------------------------
#: a TF network (targets × TFs): a gene with a repressor and two activators, a gene with one TF, a gene with a 0 edge
TF_SIGNED = np.array([[0.0, -0.35, 0.3, 0.2],
                      [0.0, 0.0, 0.9, 0.0],
                      [0.5, 0.0, 0.0, 0.0],
                      [0.4, 0.0, 0.0, 0.0]])


def _tf_prep(floor=1e-3):
    # G3's edge from G1 is stored with weight 0 (an explicit zero, as build_tf_matrix keeps an edge with α·β = 0)
    data, indices, indptr = [-0.35, 0.3, 0.2, 0.9, 0.5, 0.4, 0.0], [1, 2, 3, 2, 0, 0, 1], [0, 3, 4, 5, 7]
    M_ = sp.csr_matrix((data, indices, indptr), shape=(4, 4))
    assert M_.nnz == 7
    names = ["G0", "G1", "G2", "G3"]
    return D.prepare(M_, lambda r, c: (names[r], names[c]), floor)


def test_tf_rows_are_the_genes_with_two_non_zero_tfs():
    prep = _tf_prep()
    assert [r["row"] for r in prep["rows"]] == [0]  # one TF (G1, G2), and one TF beside a zero edge (G3): not fitted
    r = prep["rows"][0]
    assert r["entities"] == [("G0", "G1"), ("G0", "G2"), ("G0", "G3")]
    assert r["signs"] == [-1.0, 1.0, 1.0]
    assert r["scale"] == pytest.approx(0.85, rel=1e-15)
    assert r["centre"] == pytest.approx([0.35 / 0.85, 0.3 / 0.85, 0.2 / 0.85], rel=1e-12)  # shares of |w|
    # at the start the weights are the given ones, with their signs
    at = D.weights_of(prep, prep["start"])
    assert [at[(0, c)] for c in (1, 2, 3)] == pytest.approx([-0.35, 0.3, 0.2], rel=1e-12)


@pytest.mark.parametrize("kappa", [0.5, 7.0, 300.0])
def test_the_tf_density_is_the_dirichlet_one_of_the_magnitudes(kappa):
    prep = _tf_prep()
    terms = D.blocks({"regulators": prep}, {"regulators": ([f"v{k}" for k in range(3)], "kappa")})
    ell = np.array([0.2, -0.7, 0.4])
    v = np.exp(ell)
    vals = {**{f"v{k}": float(v[k]) for k in range(3)}, "kappa": kappa}
    t, w = v.sum(), v / v.sum()
    alpha = kappa * np.abs(TF_SIGNED[0, 1:]) / np.abs(TF_SIGNED[0, 1:]).sum()
    expected = (stats.dirichlet.logpdf(w, alpha) + stats.gamma.logpdf(t, a=alpha.sum(), scale=1.0 / kappa)
                + math.log(t) + float(np.sum(np.log(w))))
    assert -D.neg_log_density(terms, vals.__getitem__) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_tf_signs_never_flip_and_the_row_keeps_its_degree():
    prep = _tf_prep()
    rng = np.random.default_rng(3)
    for _ in range(200):
        v = np.exp(rng.normal(0.0, 3.0, size=3))
        W = D.weights_of(prep, v)
        got = np.array([W[(0, c)] for c in (1, 2, 3)])
        assert np.array_equal(np.sign(got), np.sign(TF_SIGNED[0, 1:]))
        assert np.abs(got).sum() == pytest.approx(0.85, rel=1e-12)  # tf_deg of the row


def test_a_large_tf_concentration_pins_the_signed_weights():
    """MAP of a gene's TF weights under the prior and a data term that pulls them towards other values, one of them
    of the other sign: κ -> ∞ gives the given signed weights; no κ flips a sign."""
    from scipy.optimize import minimize

    prep = _tf_prep()
    r = prep["rows"][0]
    w0 = np.asarray(r["centre"])
    given = TF_SIGNED[0, 1:]
    pull = np.array([0.4, 0.1, -0.3])  # the repressor pulled to an activator, an activator to a repressor

    def map_weights(kappa):
        def f(ell):
            W = D.weights_of(prep, np.exp(ell))
            got = np.array([W[(0, c)] for c in (1, 2, 3)])
            return 50.0 * float(np.sum((got - pull) ** 2)) - D.log_density(ell, w0, kappa)
        res = minimize(f, np.log(w0), method="BFGS", options={"gtol": 1e-10})
        W = D.weights_of(prep, np.exp(res.x))
        return np.array([W[(0, c)] for c in (1, 2, 3)])

    fits = [map_weights(k) for k in (1.0, 1e2, 1e4, 1e6)]
    gaps = [float(np.abs(x - given).max()) for x in fits]
    assert gaps[0] > 0.05  # a weak prior lets the data move the weights
    assert all(b < a for a, b in zip(gaps, gaps[1:]))
    assert gaps[-1] < 1e-3
    assert all(np.array_equal(np.sign(x), np.sign(given)) for x in fits)


def test_the_tf_example_declares_its_own_groups():
    from phoskintime.networkmodel.model import edges as E
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    mech = M.load(TF_EXAMPLE)
    assert E.get(mech, "regulators").estimated and not E.get(mech, "site_kinases").estimated
    assert ParameterTable.of(mech).ids[-2:] == ["v_regulators", "kappa_regulators"]


def test_the_run_fits_the_tf_shares_with_their_signs(tmp_path):
    from phoskintime.networkmodel.exchange.sbml import sid
    from phoskintime.networkmodel.fit.problem import parameter_rows
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    prob = _problem(tmp_path, TF_EXAMPLE)
    names = list(prob.parameter_names)
    v_names = [n for n in names if n.startswith("v_regulators[")]
    # the synthetic example: B <- A (-0.35), T1 (0.3); A <- T1 alone (not fitted; A <- T2 and K1 <- T3 left with
    # V29's default: T2 and T3 have no data and no regulator)
    assert v_names == ["v_regulators[B|A]", "v_regulators[B|T1]"]
    assert "kappa_regulators" in names and not any(n.startswith(("v_site_kinases", "kappa_site")) for n in names)
    assert set(prob.sys.dirichlet) == {"regulators"}
    prep = prob.sys.dirichlet["regulators"]
    assert [r["signs"] for r in prep["rows"]] == [[-1.0, 1.0]]
    terms = prob.prior.dirichlet
    assert [t["edge_set"] for t in terms] == ["regulators"] and terms[0]["kappa"] == "kappa_regulators"
    theta = np.asarray(prob.theta_start, float)
    value = prob.value(theta)
    assert np.isfinite(value)

    # the prior term holds the Dirichlet density at the start (v = centre, κ = 20)
    phys = np.asarray(P.to_physical_np(theta[: prob.n_model]), float)
    pos = {n: k for k, n in enumerate(names)}
    expected = -sum(D.log_density(np.log([phys[pos[m]] for m in r["members"]]), r["centre"],
                                  phys[pos["kappa_regulators"]]) for r in terms[0]["rows"])
    got = prob.prior.neg_log_density(phys) - _without_dirichlet(prob.prior).neg_log_density(phys)
    assert got == pytest.approx(expected, rel=1e-10)

    # the SBML model reads the shares: the given signed weights at the start; moving v moves them, signs and the
    # gene's degree kept
    deg = prob.sys.tf_deg.copy()
    m = model_of(prob.sys)
    m.set_parameters(prob.sys)
    r = prep["rows"][0]  # B: the repressor A and the activator T1
    w_ids = [sid("w_regulators", lab, tf) for lab, tf in r["entities"]]
    before = np.array([m.rr[w] for w in w_ids])
    assert before.tolist() == pytest.approx([-0.35, 0.3], rel=1e-12)
    v = prob.sys.v_regulators.copy()
    v[0] *= 3.0  # v_regulators[B|A]
    prob.sys.update(v_regulators=v)
    m.set_parameters(prob.sys)
    after = np.array([m.rr[w] for w in w_ids])
    assert np.array_equal(np.sign(after), np.sign(before)) and after[0] < before[0]
    assert np.abs(after).sum() == pytest.approx(0.65, rel=1e-12)
    # System.update rebuilt the TF matrix at the same weights; the degree is unchanged
    TF = prob.sys.tf_mat.tocsr()
    assert [TF[r["row"], c] for c in r["columns"]] == pytest.approx(after.tolist(), rel=1e-12)
    assert np.array_equal(prob.sys.tf_deg, deg)
    # the data read the TF weights
    k = pos["v_regulators[B|A]"]
    moved = theta.copy()
    moved[k] += 1.0
    assert np.isfinite(prob.value(moved)) and prob.value(moved) != value
    # the parameter table names the target
    rows = parameter_rows(prob).set_index("parameter")
    e = rows.loc["v_regulators[B|A]"]
    assert (e["group"], e["per"], e["protein"]) == ("v_regulators", "edge", "B")
    assert rows.loc["kappa_regulators", "per"] == "global"


def test_both_networks_together_have_a_kappa_each(tmp_path):
    tail = EXAMPLE.read_text(encoding="utf-8").split("# ---- λ option 4: the kinase network's weights fitted")[1]
    p = tmp_path / "both.toml"
    p.write_text(TF_EXAMPLE.read_text(encoding="utf-8") + "\n# ---- the kinase network too" + tail, encoding="utf-8")
    prob = _problem(tmp_path, p)
    assert [t["edge_set"] for t in prob.prior.dirichlet] == ["site_kinases", "regulators"]
    assert [t["kappa"] for t in prob.prior.dirichlet] == ["kappa_site_kinases", "kappa_regulators"]
    assert {"kappa_site_kinases", "kappa_regulators"} <= set(prob.parameter_names)
    assert np.isfinite(prob.value(np.asarray(prob.theta_start, float)))


def test_petab_refuses_the_tf_network_by_name(tmp_path):
    prob = _problem(tmp_path, TF_EXAMPLE)
    with pytest.raises(ValueError, match=r"PEtab has no Dirichlet prior") as err:
        prob.prior.to_petab()
    assert "regulators (the TF network)" in str(err.value)
    from phoskintime.networkmodel.exchange import petab

    eff = dict(getattr(prob, "settings", None) or {})
    with pytest.raises(ValueError, match=r"regulators \(the TF network\).*PEtab has no Dirichlet prior"):
        petab.export_problem(prob, prob.theta_start, tmp_path / "petab", eff=eff)
    from phoskintime.networkmodel.fit import fit_pypesto, fit_sbmlsim

    for engine in (fit_sbmlsim, fit_pypesto):
        why = [w for w in engine.unsupported(prob, eff) if "Dirichlet" in w]
        assert why and "regulators (the TF network)" in why[0], engine.__name__


def test_a_model_without_data_refuses_the_tf_network():
    from phoskintime.networkmodel.model import unfitted as U

    with pytest.raises(U.UnfittedError, match="regulators"):
        U.build(TF_EXAMPLE, None, None, parameters={}, provenance={})


# kinase-only λ option 4 at c68487b (before the TF network was added), on the synthetic example: the parameter
# names, the objective at θ_start and at a θ with moved v (float.hex, bit-identical) and the matrices. The two values
# were re-recorded for sbmlsim-core's Rust SBML writer (owner decision 2026-12-20; libSBML's numbers gave
# 0x1.b1f3019c79db0p+15 and 0x1.b33b4ca9302ffp+15, 1.1e-14 and 2.7e-15 relative)
# Re-recorded 2026-12-22 (owner approval) for V29's default (T2 and T3 leave the example) and c_k's prior width
# design_range/4_within_bounds (V73 (3)); with data_drive_fallback = "state", the V29 refusal lifted and the old width
# the earlier values 0x1.b1f3019c79d5bp+15 and 0x1.b33b4ca9302eap+15 are reproduced bit for bit.
KINASE_ONLY_AT_C68487B = {"value_start": "0x1.50c746739ab99p+15", "value_2": "0x1.51ea1463154eep+15"}


def test_kinase_only_option_4_is_unchanged(tmp_path):
    prob = _problem(tmp_path, EXAMPLE)
    names = list(prob.parameter_names)
    assert [n for n in names if n.startswith(("v_", "kappa_"))] == [
        "v_site_kinases[B_Y_4|K1]", "v_site_kinases[B_Y_4|K2]", "kappa_site_kinases"]
    theta = np.asarray(prob.theta_start, float)
    moved = theta.copy()
    for k, n in enumerate(names):
        if n.startswith("v_site_kinases["):
            moved[k] += 0.3 * ((k % 3) - 1)
    assert float(prob.value(theta)).hex() == KINASE_ONLY_AT_C68487B["value_start"]
    assert float(prob.value(moved)).hex() == KINASE_ONLY_AT_C68487B["value_2"]
    assert set(prob.sys.dirichlet) == {"site_kinases"} and prob.sys.idx.edge_entities.keys() == {"site_kinases"}
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    sbml = model_of(prob.sys).sbml
    assert "w_regulators" not in sbml and "v_regulators" not in sbml
