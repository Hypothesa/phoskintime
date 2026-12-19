"""PEtab noise models of observation model "likelihood" (no-hardcoding phase 2, step 2; ``fit.noise``).

- each noise model (normal, laplace on lin, log, log10) against petab's own likelihood (``calculate_single_llh``)
  and sbmlsim's PEtab v2 density (``log_density``, log10 as log-<distribution> with σ·ln 10), on synthetic values;
- "likelihood" with the default noise (normal on log) is ``log_fc_gaussian`` bit for bit: objective and PEtab files;
- end to end: the PEtab export of a "likelihood" problem, read by sbmlsim, gives −llh = our data term + the
  transformations' Jacobians (``exchange.petab.likelihood_offset``).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.fit.noise import (DEFAULT_NOISE, DISTRIBUTIONS, TRANSFORMATIONS, LayerNoise,
                                                check_default_noise, layer_noise, nll_rows)
from phoskintime.networkmodel.model.observables import Observables, ObservablesError, parse_observables

CASES = [(d, t) for d in DISTRIBUTIONS for t in TRANSFORMATIONS]


def _values(seed=3, n=40):
    rng = np.random.default_rng(seed)
    obs = rng.lognormal(0.0, 0.5, n)
    pred = obs * rng.lognormal(0.0, 0.2, n)
    return obs, pred


@pytest.mark.parametrize("dist,trans", CASES)
def test_each_noise_model_is_petabs_likelihood(dist, trans):
    from petab.v1.calculate import calculate_single_llh

    obs, pred = _values()
    noise = LayerNoise(dist, trans)
    sigma = 0.37
    resid = noise.transform(obs) - noise.transform_model(pred, 1e-12)
    ours, _ = nll_rows(resid, np.ones(obs.size), sigma, noise, 0.0)
    petab = -sum(calculate_single_llh(float(m), float(y), trans, dist, sigma) for m, y in zip(obs, pred))
    assert math.isclose(ours + noise.jacobian(obs), petab, rel_tol=1e-12)


@pytest.mark.parametrize("dist,trans", CASES)
def test_each_noise_model_is_sbmlsims_petab_v2_density(dist, trans):
    from sbmlsim.fit.objects import NoiseDistribution
    from sbmlsim.fit.petab_v2.likelihood import log_density

    obs, pred = _values(5)
    noise = LayerNoise(dist, trans)
    sigma = 0.21
    resid = noise.transform(obs) - noise.transform_model(pred, 1e-12)
    ours, _ = nll_rows(resid, np.ones(obs.size), sigma, noise, 0.0)
    v2, factor = noise.petab_v2()
    assert v2 in {d.value for d in NoiseDistribution}
    sbmlsim = -float(np.sum(log_density(obs, pred, sigma * factor, NoiseDistribution(v2))))
    assert math.isclose(ours + noise.jacobian(obs), sbmlsim, rel_tol=1e-12)


def test_weights_scale_the_noise():
    """A row's scale is σ / √w (as log_fc_gaussian's σ² / w)."""
    obs, pred = _values(7, 10)
    w = np.linspace(0.5, 2.0, obs.size)
    for dist in DISTRIBUTIONS:
        noise = LayerNoise(dist, "log")
        r = noise.transform(obs) - noise.transform_model(pred, 1e-12)
        ours, _ = nll_rows(r, w, 0.3, noise, float(np.sum(np.log(w))))
        one = sum(nll_rows(np.array([ri]), np.ones(1), 0.3 / math.sqrt(wi), noise, 0.0)[0] for ri, wi in zip(r, w))
        assert math.isclose(ours, one, rel_tol=1e-12)


def test_the_normal_log_rows_are_log_fc_gaussians_formula_bit_for_bit():
    from phoskintime.networkmodel.fit.objective_np import likelihood_nll, log_fc_gaussian

    obs, pred = _values(11, 25)
    rows = {"protein": {"index": np.arange(obs.size), "z": np.log(obs), "w": np.ones(obs.size), "n": obs.size,
                        "sum_log_w": 0.0}}
    preds = {"protein": (pred, obs, np.ones(obs.size))}
    a, ba = log_fc_gaussian(preds, rows, {"protein": 0.2})
    b, bb = likelihood_nll(preds, rows, {"protein": 0.2}, {"protein": DEFAULT_NOISE})
    assert a == b and ba == bb


def test_observables_take_a_noise_model_and_the_run_fills_the_rest():
    obs = parse_observables([
        {"layer": "mrna", "value": "R", "noise": "laplace", "transformation": "lin"},
        {"layer": "protein", "value": "sum(forms)"},
        {"layer": "phospho", "value": "sum(forms_with_site)", "transformation": "log10"}], "f.toml")
    layers = layer_noise(Observables(obs), {"noise_distribution": "normal", "noise_transformation": "log"})
    assert layers == {"mrna": LayerNoise("laplace", "lin"), "protein": DEFAULT_NOISE,
                      "phospho": LayerNoise("normal", "log10")}
    assert layer_noise(None, {"noise_distribution": "laplace"})["protein"] == LayerNoise("laplace", "log")
    assert Observables(obs).records()[0]["noise"] == "laplace"
    assert "noise" not in Observables.default().records()[0]  # the presets' records are unchanged
    with pytest.raises(ObservablesError, match="noise must be one of"):
        parse_observables([{"layer": "mrna", "value": "R", "noise": "cauchy"}], "f.toml")
    with pytest.raises(ValueError, match="observation_model = 'likelihood'"):
        check_default_noise("log_fc_gaussian", Observables(obs))
    with pytest.raises(ValueError, match="observation_model = 'likelihood'"):
        check_default_noise("linear_fc_mse", None, {"noise_transformation": "lin"})
    check_default_noise("log_fc_gaussian", Observables.default(), {"noise_distribution": "normal"})


def _problem(tmp_path, monkeypatch, *extra):
    from tests.test_problem import build_synthetic

    _, prob, args = build_synthetic(tmp_path, monkeypatch, extra=list(extra), prior_file="priors_likelihood.toml")
    return prob, args


def test_likelihood_with_the_defaults_is_log_fc_gaussian(tmp_path, monkeypatch):
    from phoskintime.networkmodel.exchange.petab import export_problem
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    out = {}
    for om in ("log_fc_gaussian", "likelihood"):
        prob, args = _problem(tmp_path / om, monkeypatch, "--observation-model", om)
        theta = np.asarray(prob.theta_start, float)
        terms = prob.terms(theta)
        export_problem(prob, theta, tmp_path / om / "petab", eff=load_run_settings(tmp_path / om / "run"))
        tables = {f: (tmp_path / om / "petab" / f).read_text() for f in ("observables.tsv", "measurements.tsv",
                                                                       "parameters.tsv")}
        out[om] = (terms, tables, list(prob.parameter_names))
    (ta, fa, na), (tb, fb, nb) = out["log_fc_gaussian"], out["likelihood"]
    assert na == nb and fa == fb
    assert ta["objective"] == tb["objective"] and ta["breakdown"] == tb["breakdown"]


@pytest.mark.parametrize("dist,trans", [("laplace", "log"), ("normal", "lin"), ("normal", "log10"),
                                        ("laplace", "log10")])
def test_sbmlsim_cost_of_the_export_is_our_objective_plus_a_constant(tmp_path, monkeypatch, dist, trans):
    """The PEtab export of a "likelihood" problem (σ fixed at δ, so no prior on σ): sbmlsim's −log likelihood equals
    our data term plus the transformations' Jacobians, at θ_start."""
    from sbmlsim.fit.petab_v2.likelihood import log_likelihood

    from phoskintime.networkmodel.exchange import petab
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    prob, _ = _problem(tmp_path, monkeypatch, "--observation-model", "likelihood", "--noise-sigma", "fixed",
                       "--noise-distribution", dist, "--noise-transformation", trans)
    assert set(prob.noise.layers.values()) == {LayerNoise(dist, trans)}
    theta = np.asarray(prob.theta_start, float)
    ref = petab.export_problem(prob, theta, tmp_path / "v1", eff=load_run_settings(tmp_path / "run"))
    obs = pd.read_csv(tmp_path / "v1" / "observables.tsv", sep="\t")
    assert set(obs["observableTransformation"]) == {trans} and set(obs["noiseDistribution"]) == {dist}
    yaml = petab.convert(tmp_path / "v1", tmp_path / "v2")
    nllh = -log_likelihood(yaml)
    data = ref["data_term"]
    assert ref["observation_model"] == "likelihood"
    print(f"{dist}/{trans}: sbmlsim -llh {nllh!r}, ours + offset {data + ref['constant_offset']!r}, relative "
          f"{abs(nllh - data - ref['constant_offset']) / abs(nllh):.3g}")
    assert math.isclose(nllh, data + ref["constant_offset"], rel_tol=1e-6), (nllh, data, ref["constant_offset"])


def test_the_example_file_declares_its_layers_noise(tmp_path):
    """models/examples/observation_noise.toml: Laplace on ln mRNA, normal on log10 sites, the run's default for
    protein; the problem fits with σ per layer and its PEtab table says so."""
    from phoskintime.networkmodel.exchange.petab import export_problem
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.run import api

    path = M.MODELS_DIR / "examples" / "observation_noise.toml"
    mech = M.load(path)
    assert layer_noise(Observables.of(mech)) == {"mrna": LayerNoise("laplace", "log"), "protein": DEFAULT_NOISE,
                                                 "phospho": LayerNoise("normal", "log10")}
    conf = api.write_example(tmp_path / "proj")
    lik = str(M.MODELS_DIR.parent / "configs" / "priors_likelihood.toml")
    with pytest.raises(ValueError, match="observation_model = 'likelihood'"):  # its noise needs the likelihood
        api.problem(conf, ["--mechanism", str(path), "--observation-model", "log_fc_gaussian",
                           "--prior-file", lik], work_dir=tmp_path / "w0")
    prob = api.problem(conf, ["--mechanism", str(path), "--observation-model", "likelihood", "--prior-file", lik],
                       work_dir=tmp_path / "w")
    assert prob.noise.layers["mrna"] == LayerNoise("laplace", "log")
    terms = prob.terms(np.asarray(prob.theta_start, float))
    assert "sad_mrna" in terms["breakdown"] and "rss_phospho" in terms["breakdown"]
    export_problem(prob, np.asarray(prob.theta_start, float), tmp_path / "petab", eff=prob.settings)
    obs = pd.read_csv(tmp_path / "petab" / "observables.tsv", sep="\t")
    kinds = {r.observableId.split("_")[1]: (r.observableTransformation, r.noiseDistribution) for r in obs.itertuples()}
    assert kinds["mrna"] == ("log", "laplace") and kinds["protein"] == ("log", "normal")
    assert kinds["phospho"] == ("log10", "normal")
