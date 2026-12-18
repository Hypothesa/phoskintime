"""LK-1 (final phase): the observation model seam, the log fold-change Gaussian likelihood, exact χ² profile
thresholds, n_eff from residual autocorrelation (N36), the control reference, signed smoothing and fitted λ.

Without JAX (PHASE_FINAL_ADD6/ADD7): the data terms are phoskintime.networkmodel.fit.objective_np's (predict_observables,
linear_fc_mse, log_fc_gaussian) and the objective is objective_np.Objective; the JAX multimodal_loss_from_trajectory,
log_fc_gaussian_nll, profiled_log_fc_gaussian_nll and make_simple_objective were removed. The data term depends on θ
only through the trajectory, so the objective tests use a fixed trajectory in place of the SBML simulation."""
from types import SimpleNamespace

import numpy as np
import pytest


def _loss_data():
    from phoskintime.networkmodel.model.backend import detect_data_mode
    from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
    from tests.dummy_fixtures import networkmodel_dummy_frames

    idx, prot, rna, pho, times = networkmodel_dummy_frames()
    ld = prepare_fast_loss_data(idx, prot, rna, pho, times)
    ld["prot_base_idx"] = 0
    ld["rna_base_idx"] = 0
    ld["pho_base_idx"] = 0
    return ld, detect_data_mode(loss_data=ld), np.asarray(times, float)


def _width(ld):
    return int(np.max(np.asarray(ld["prot_map"])[:, 0] + 2 + np.asarray(ld["prot_map"])[:, 1]))


def _legacy_loss(Y, ld, mode, weights):
    """The linear data term written out row by row (network layout, standard states R, P, P_s; fold changes against
    the baseline row b, both floored at FC_FLOOR), for the identity check."""
    from phoskintime.networkmodel.data.baselines import FC_FLOOR

    pm = np.asarray(ld["prot_map"]).reshape(-1, 2)

    def fold(v, b):
        return max(v, FC_FLOOR) / max(b, FC_FLOOR)

    total, out = 0.0, {}
    for m, key, lam, base in (("protein", "prot", "protein", "prot_base_idx"), ("mrna", "rna", "rna", "rna_base_idx"),
                              ("phospho", "pho", "phospho", "pho_base_idx")):
        if not getattr(mode, f"fit_{m}"):
            continue
        b = int(ld[base])
        pred = []
        for r, (p, t) in enumerate(zip(ld[f"p_{key}"], ld[f"t_{key}"])):
            off, count = (int(v) for v in pm[int(p)])
            if m == "protein":
                pred.append(fold(Y[t, off + 1:off + 2 + count].sum(), Y[b, off + 1:off + 2 + count].sum()))
            elif m == "mrna":
                pred.append(fold(Y[t, off], Y[b, off]))
            else:
                s = int(ld["s_pho"][r])
                pred.append(fold(Y[t, off + 2 + s], Y[b, off + 2 + s]))
        pred = np.asarray(pred)
        obs, w = np.asarray(ld[f"obs_{key}"], float), np.asarray(ld[f"w_{key}"], float)
        loss = float(np.sum(w * (pred - obs) ** 2) / max(float(np.sum(w)), 1.0))
        total, out[m] = total + float(weights.get(lam, 1.0)) * loss, loss
    return total, out


def test_seam_keeps_the_linear_loss_bit_identical():
    from phoskintime.networkmodel.fit.objective_np import linear_fc_mse, predict_observables

    ld, mode, times = _loss_data()
    rng = np.random.default_rng(3)
    Y = rng.uniform(0.5, 2.0, size=(times.size, _width(ld)))
    weights = {"protein": 0.7, "rna": 1.3, "phospho": 0.4}
    new_total, new = linear_fc_mse(predict_observables(Y, ld, mode), weights)
    old_total, old = _legacy_loss(Y, ld, mode, weights)
    assert float(new_total) == float(old_total)
    assert {k: float(v) for k, v in new.items()} == {k: float(v) for k, v in old.items()}


def test_likelihood_rows_exclude_baseline_ones_and_reject_nonpositive():
    from phoskintime.networkmodel.model.backend import likelihood_rows

    ld, mode, _ = _loss_data()
    rows = likelihood_rows(ld, mode)
    obs, t = np.asarray(ld["obs_prot"]), np.asarray(ld["t_prot"])
    assert rows["protein"]["n"] == int(np.sum(~((t == 0) & (obs == 1.0))))
    np.testing.assert_allclose(rows["protein"]["z"], np.log(obs[rows["protein"]["index"]]))
    assert "mrna" not in likelihood_rows(ld, mode, {"rna": 0.0})  # λ_m = 0: not in the likelihood
    bad = dict(ld, obs_rna=np.asarray(ld["obs_rna"]) * -1.0)
    with pytest.raises(ValueError, match="positive"):
        likelihood_rows(bad, mode)


def test_profiled_sigma_is_the_minimum_over_fixed_sigma():
    """The profiled value (σ = sqrt(RSS/n), n/2 ln(RSS/n) + n/2 (1 + ln 2π); no longer a noise treatment, see
    tests/test_noise_parameters.py) is the minimum over σ of the fixed-σ likelihood."""
    from phoskintime.networkmodel.fit.objective_np import log_fc_gaussian

    rng = np.random.default_rng(0)
    z = rng.normal(size=12)
    rows = {"protein": {"index": np.arange(12), "z": z, "w": np.ones(12), "n": 12, "sum_log_w": 0.0}}
    pred = np.exp(z + rng.normal(scale=0.2, size=12))
    preds = {"protein": (pred, None, None)}
    rss = float(np.sum((z - np.log(pred)) ** 2))
    sig = np.sqrt(rss / 12)
    prof = 6 * np.log(rss / 12) + 6 * (1 + np.log(2 * np.pi))
    _, br = log_fc_gaussian(preds, rows, {"protein": sig})
    assert br["rss_protein"] == pytest.approx(rss, rel=1e-14)
    grid = sig * np.exp(np.linspace(-1, 1, 41))
    fixed = [float(log_fc_gaussian(preds, rows, {"protein": g})[0]) for g in grid]
    assert float(prof) == pytest.approx(min(fixed), rel=1e-4)
    assert float(prof) <= min(fixed) + 1e-12
    # fixed formula, by hand
    by_hand = 12 * np.log(0.3) + rss / (2 * 0.09) + 6 * np.log(2 * np.pi)
    assert float(log_fc_gaussian(preds, rows, {"protein": 0.3})[0]) == pytest.approx(by_hand)


def _objective(ld, mode, times, sys, prior):
    from phoskintime.networkmodel.fit.objective_np import Objective

    problem = SimpleNamespace(sys=sys, prior=prior, lambdas={}, loss_data=ld, data_mode=mode,
                              slices={"A_i": slice(0, _width(ld))}, solver_times=times, noise=None)
    ob = Objective(problem)
    ob.trajectory = lambda theta: (times, np.ones((times.size, _width(ld))))
    return ob


def _one_row_prior(mode_):
    from phoskintime.networkmodel.fit.priors import Prior

    return Prior(rows=[{"parameter": "x", "group": "A_i", "entity": "", "family": "normal", "center": 1.0,
                        "width": 1.0, "scale": "linear", "pooling": "none"}], mode=mode_, strength=1.0,
                 aggregation="sum", source="t", initialization={})


def test_log_model_refuses_a_penalty_prior_and_evaluates():
    ld, mode, times = _loss_data()
    sys = SimpleNamespace(observation_model="log_fc_gaussian", noise_sigma="fixed",
                          noise_delta={"protein": 0.1, "mrna": 0.1, "phospho": 0.1})
    with pytest.raises(ValueError, match="penalty"):
        _objective(ld, mode, times, sys, _one_row_prior("penalty"))
    r = _objective(ld, mode, times, sys, None).terms(np.zeros(_width(ld)))
    assert np.isfinite(float(r["objective"])) and "sigma_protein" in r["breakdown"] and "mse_protein" in r["breakdown"]


def test_linear_model_refuses_a_likelihood_prior():
    """V13: a likelihood-mode prior (nats) added to the linear MSE data term (objective units) is an error, not a warning;
    the linear model still takes a penalty-mode prior and no prior."""
    ld, mode, times = _loss_data()
    sys = SimpleNamespace(observation_model="linear_fc_mse")
    with pytest.raises(ValueError, match="likelihood.*linear_fc_mse|linear_fc_mse.*likelihood"):
        _objective(ld, mode, times, sys, _one_row_prior("likelihood"))
    for ok in (_one_row_prior("penalty"), None):
        _objective(ld, mode, times, sys, ok)


def test_profile_thresholds():
    from phoskintime.networkmodel.utils import PROFILE_CHI2_95, profile_threshold

    assert profile_threshold(0.04, 100) == PROFILE_CHI2_95 * 0.04 / 100  # legacy rule unchanged
    assert profile_threshold(123.0, 100, observation_model="log_fc_gaussian") == pytest.approx(1.9207294103470621)
    assert profile_threshold(1.0, 100, observation_model="log_fc_gaussian", inflation=2.5) == \
        pytest.approx(2.5 * PROFILE_CHI2_95 / 2)
    assert np.isnan(profile_threshold(float("nan"), 10, observation_model="log_fc_gaussian"))


def test_n_eff_from_autocorrelation():
    from phoskintime.networkmodel.utils import lag1_autocorrelation, n_eff_autocorrelation

    rng = np.random.default_rng(1)
    rho = 0.6
    series = []
    for _ in range(200):
        e = np.zeros(30)
        e[0] = rng.normal()
        for t in range(1, 30):
            e[t] = rho * e[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
        series.append(e)
    assert lag1_autocorrelation(series) == pytest.approx(rho, abs=0.03)
    out = n_eff_autocorrelation({"protein": series, "mrna": [rng.normal(size=9) for _ in range(50)]})
    assert out["protein"]["n_eff"] == pytest.approx(6000 * (1 - rho) / (1 + rho), rel=0.1)
    assert out["mrna"]["n_eff"] <= out["mrna"]["n"]
    alt = n_eff_autocorrelation({"protein": [np.array([1.0, -1.0, 1.0, -1.0])]})  # ρ < 0: no gain
    assert alt["protein"]["n_eff"] == 4 and alt["total"]["inflation"] == 1.0


def test_baseline_times_for_reference():
    from phoskintime.networkmodel.data.baselines import baseline_times_for

    tp = {"protein": [0.0, 1.0], "phospho": [0.0, 1.0], "rna": [4.0, 8.0]}
    assert baseline_times_for("baseline_time", tp) == {"protein": 0.0, "phospho": 0.0, "rna": 4.0}
    assert baseline_times_for("control", tp) == {"protein": 0.0, "phospho": 0.0, "rna": 0.0}
    assert baseline_times_for("control", tp, {"protein": 0.0, "phospho": 0.0, "rna": 4.0})["rna"] == 4.0  # recorded


def test_control_reference_requires_pre_equilibration_and_unscaled_data():
    from phoskintime.networkmodel.run.options import OptionError, check_combinations

    with pytest.raises(OptionError, match="steady_state_all"):
        check_combinations({"observable_reference": "control"}, initial_condition_policy="data")
    with pytest.raises(OptionError, match="scaling_method"):
        check_combinations({"observable_reference": "control"}, scaling_method="fc_start",
                           initial_condition_policy="steady_state_all")
    check_combinations({"observable_reference": "control"}, scaling_method="none",
                       initial_condition_policy="steady_state_all")


def test_signed_smoothing_targets():
    from phoskintime.networkmodel.data.tf_orphans import row_targets, smooth_rows

    w = np.array([0.6, -0.2, 0.0, 0.5, 0.5, 0.0, 0.0])
    rows = np.array(["a", "a", "a", "b", "b", "c", "c"])
    u, cls = row_targets(w, rows, signed="magnitude", edge_signs=[1, 1, -1, 1, 1, 1, 1])
    assert cls == {"a": "negative_signed", "b": "regular", "c": "all_zero"}
    np.testing.assert_allclose(u[:3], [0.8 / 3, -0.8 / 3, -0.8 / 3])  # zero edge takes its network sign (−)
    np.testing.assert_allclose(u[3:], [0.5, 0.5, 0.5, 0.5])
    sm, st = smooth_rows(w, rows, 0.5, zero_rows="uniform", what="t", signed="magnitude",
                         edge_signs=[1, 1, -1, 1, 1, 1, 1])
    assert st["rows_negative_smoothed"] == 1
    legacy, _ = smooth_rows(w, rows, 0.5, zero_rows="uniform", what="t")
    np.testing.assert_array_equal(legacy[:3], w[:3])  # exclude (legacy): the negative row is left unchanged


def test_fitted_lambda_groups_and_network_update():
    from scipy import sparse

    from phoskintime.networkmodel.model.network import System
    from phoskintime.networkmodel.model.params import init_raw_params, unpack_params

    defaults = {"A_i": [1.0], "B_i": [0.05], "C_i": [0.5], "D_i": [0.05], "E_i": [1.0], "c_k": [1.0],
                "tf_scale": 1.0, "Dp_i": [0.1], "lambda_kin": 0.3, "lambda_tf": 1e-3}
    bounds = {k: (1e-3, 10.0) for k in ("A_i", "B_i", "C_i", "D_i", "E_i", "c_k", "tf_scale", "Dp_i")}
    theta0, slices, xl, xu = init_raw_params(defaults, custom_bounds=bounds)
    assert list(slices)[-2:] == ["lambda_kin", "lambda_tf"]
    p = unpack_params(theta0, slices)
    assert p["lambda_kin"] == pytest.approx(0.3)
    assert np.ndim(p["lambda_tf"]) == 0
    sys_ = System.__new__(System)
    for k in ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i"):
        setattr(sys_, k, np.zeros(1))
    W0, W1 = sparse.csr_matrix(np.array([[1.0, 0.0]])), sparse.csr_matrix(np.array([[0.5, 0.5]]))
    T0, T1 = sparse.csr_matrix(np.array([[0.0, 2.0], [0.0, 0.0]])), sparse.csr_matrix(np.array([[1.0, 1.0], [0, 0]]))
    sys_.smoothing_targets = {"W0": W0, "W1": W1, "TF0": T0, "TF1": T1}
    sys_.update(**{k: p[k] for k in ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale")},
                lambda_kin=0.5, lambda_tf=0.25)
    np.testing.assert_allclose(sys_.W_global.toarray(), [[0.75, 0.25]])
    np.testing.assert_allclose(sys_.tf_mat.toarray(), [[0.25, 1.75], [0, 0]])
    np.testing.assert_allclose(sys_.tf_deg, [2.0, 1.0])


def test_likelihood_priors_file_resolves():
    from pathlib import Path

    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    spec = load_spec(Path(__file__).resolve().parents[1] / "configs" / "priors_likelihood.toml")
    names = ["A_i[X]", "B_i[X]", "C_i[X]", "D_i[X]", "E_i[X]", "c_k[K]", "tf_scale", "Dp_i[X_S_1]", "lambda_kin"]
    lo = np.full(len(names), 1e-3)
    hi = np.full(len(names), 10.0)
    hi[-1] = 1.0
    prior = resolve(spec, names, lo, hi, kinopt_beta={"K": 0.5})
    assert prior.mode == "likelihood" and prior.rows[-1]["family"] == "flat"
    assert np.isfinite(float(prior.term(np.full(len(names), 0.5))))


def test_ck_prior_centre_design_rewrites_kinopt_beta():
    from phoskintime.networkmodel.fit.priors import with_ck_centre

    spec = {"group": {"c_k": {"center": "kinopt_beta", "center_fallback": "design_geomean", "source": "s"}},
            "entity": {"c_k:ABL2": {"center": "kinopt_beta", "source": "e"}, "A_i:X": {"center": 1.0}}}
    out = with_ck_centre(spec, "design")
    assert out["group"]["c_k"]["center"] == "design_geomean" and "center_fallback" not in out["group"]["c_k"]
    assert out["entity"]["c_k:ABL2"]["center"] == "design_geomean" and out["entity"]["A_i:X"]["center"] == 1.0
    assert with_ck_centre(spec, "kinopt_beta") is spec
