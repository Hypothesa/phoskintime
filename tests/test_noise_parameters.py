"""log_fc_gaussian: σ_m is a parameter of the problem with LK-2's prior ln σ_m ~ N(ln δ_m, sd) (owner decision
2026-12-02, PHASE_FINAL_ADD3 "σ as parameters"). One noise treatment per observation model, defined once
(phoskintime.networkmodel.fit.noise): linear_fc_mse keeps fixed weights; log_fc_gaussian estimates σ_m jointly with θ in the fit, the
profiles and the PEtab export, and LK-2 samples it. Synthetic data only."""
from __future__ import annotations

import math

import numpy as np
import pytest


def test_noise_sigma_option_estimated_replaces_profiled():
    from phoskintime.networkmodel.run import options

    opt = next(o for o in options.OPTIONS if o.key == "noise_sigma")
    assert opt.default == "estimated" and set(opt.choices) == {"estimated", "fixed"}
    from phoskintime.networkmodel.fit.noise import NOISE_SIGMA_MODES

    assert "profiled" not in NOISE_SIGMA_MODES


def test_config_documents_the_estimated_noise():
    from tests.synthetic_network import ROOT

    text = (ROOT / "configs" / "config.toml").read_text(encoding="utf-8")
    assert 'noise_sigma = "estimated"' in text and '"profiled"' not in text


def test_noise_model_prior_is_lk2s_normal_on_ln_sigma():
    from scipy.stats import norm

    from phoskintime.networkmodel.fit.noise import NoiseModel

    nm = NoiseModel(observation_model="log_fc_gaussian", treatment="estimated", modalities=("protein", "mrna"),
                    offset=7, delta={"protein": 0.1, "mrna": 0.2, "phospho": 0.1}, prior_sd=1.5)
    assert nm.names == ["sigma[protein]", "sigma[mrna]"] and nm.n == 2
    assert nm.index == [7, 8]
    sig = np.array([0.15, 0.05])
    want = -sum(norm.logpdf(math.log(s), math.log(d), 1.5) for s, d in zip(sig, (0.1, 0.2)))
    assert float(nm.neg_log_prior(sig)) == pytest.approx(want, rel=1e-14)
    lo, hi = nm.bounds_physical()
    np.testing.assert_allclose(lo, [0.1 * math.exp(-5 * 1.5), 0.2 * math.exp(-5 * 1.5)], rtol=1e-15)
    np.testing.assert_allclose(hi, [0.1 * math.exp(5 * 1.5), 0.2 * math.exp(5 * 1.5)], rtol=1e-15)
    np.testing.assert_allclose(nm.start_physical(), [0.1, 0.2])


def test_linear_model_has_no_noise_parameters():
    from phoskintime.networkmodel.fit.noise import NoiseModel

    nm = NoiseModel.linear()
    assert nm.n == 0 and nm.names == [] and nm.treatment == "fixed weights"


def _rows():
    rng = np.random.default_rng(0)
    z = rng.normal(0.0, 0.3, 12)
    return {"protein": {"index": np.arange(12), "z": z, "w": np.ones(12), "n": 12, "sum_log_w": 0.0}}


def test_minimum_over_sigma_of_the_estimated_likelihood_is_the_former_closed_form():
    """Data-only (no σ prior): min over σ of n ln σ + RSS/(2σ²) + n/2 ln 2π equals (n/2) ln(RSS/n) + (n/2)(1 + ln 2π),
    the former "profiled" value, so the χ² profile threshold keeps its meaning with σ_m as nuisance parameters."""
    from scipy.optimize import minimize_scalar

    from phoskintime.networkmodel.fit.objective_np import log_fc_gaussian

    rows = _rows()
    pred = np.ones(12)
    preds = {"protein": (pred, None, None)}
    rss = float(np.sum(rows["protein"]["z"] ** 2))
    closed = 0.5 * 12 * math.log(rss / 12) + 0.5 * 12 * (1 + math.log(2 * math.pi))
    best = minimize_scalar(lambda ls: float(log_fc_gaussian(preds, rows, {"protein": math.exp(ls)})[0]),
                           bounds=(-10, 5), method="bounded", options={"xatol": 1e-12})
    assert best.fun == pytest.approx(closed, rel=1e-10)
    assert math.exp(best.x) == pytest.approx(math.sqrt(rss / 12), rel=1e-5)


@pytest.fixture
def log_problem(tmp_path, monkeypatch):
    from phoskintime.networkmodel.fit import problem as pm
    from tests.test_problem import build_synthetic

    run, prob, _ = build_synthetic(tmp_path, monkeypatch, extra=["--observation-model", "log_fc_gaussian"],
                                   prior_file="priors_likelihood.toml")
    fit = pm.write_fit(prob, run, prob.theta_start)
    return run, prob, fit


def test_log_model_problem_has_sigma_on_the_tail_and_lk2_prior_in_the_prior_term(log_problem):
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.fit import problem as pm

    run, prob, fit = log_problem
    nz = prob.noise
    mods = [m for m in ("protein", "mrna", "phospho") if m in prob.likelihood_rows()]
    assert list(nz.modalities) == mods and nz.treatment == "estimated"
    assert prob.parameter_names[-nz.n:] == [f"sigma[{m}]" for m in mods]
    assert nz.index == list(range(len(prob.parameter_names) - nz.n, len(prob.parameter_names)))
    np.testing.assert_allclose(P.to_physical_np(prob.theta_start[nz.index]), nz.start_physical(), rtol=1e-12)
    lo, hi = nz.bounds_physical()
    np.testing.assert_allclose(P.to_physical_np(prob.lower[nz.index]), lo, rtol=1e-12)
    np.testing.assert_allclose(P.to_physical_np(prob.upper[nz.index]), hi, rtol=1e-12)
    # the σ prior is part of the prior term; the data-only objective has neither
    terms = prob.terms(prob.theta_start)
    br = terms["breakdown"]
    sig = np.asarray([br[f"sigma_{m}"] for m in mods])
    np.testing.assert_allclose(sig, nz.start_physical(), rtol=1e-12)
    assert br["noise_prior"] == pytest.approx(float(nz.neg_log_prior(sig)), rel=1e-12)
    assert prob.value(prob.theta_start, prior_off=True) == pytest.approx(terms["data_term"], rel=1e-12)
    spec = pm.read_spec(run)
    assert spec["noise"]["treatment"] == "estimated" and spec["noise"]["parameters"] == nz.names
    # the rebuild has the same layout and objective (P2)
    rb = pm.load_problem(run)
    assert rb.parameter_names == prob.parameter_names and rb.noise == nz
    assert rb.value(rb.theta_hat) == fit["objective"]


def test_bundle_gives_the_noise_parameters_no_entity():
    from phoskintime.common.bundle.build import split_parameter_name

    assert split_parameter_name("sigma[mrna]") == {"protein": None, "psite": None, "kinase": None}
    assert split_parameter_name("A_i[ABL2]")["protein"] == "ABL2"
