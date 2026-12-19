"""Normalisation, a layer's baseline time, and the scale and offset of an observable (no-hardcoding phase 2, step 3).

``[[observables]] normalise`` is fold_change (v0.7.1, the default), relative (over ``reference`` at the same time),
absolute or none; ``baseline`` chooses a fold-change layer's time; ``scale`` / ``offset`` name parameter groups of
the file (fitted). The presets are unchanged (the golden records); here: the objective's rows against a direct
computation on the trajectory, the PEtab formulas against the objective (the export's self-check), and the example
file ``models/examples/observation_scale.toml`` end to end.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.forms import Forms
from phoskintime.networkmodel.model.observables import Observables, ObservablesError, parse_observables

EXAMPLE = M.MODELS_DIR / "examples" / "observation_scale.toml"


def _entries(**phospho):
    return [{"layer": "mrna", "value": "R"}, {"layer": "protein", "value": "sum(forms)"},
            {"layer": "phospho", "value": "sum(forms_with_site)", **phospho}]


@pytest.mark.parametrize("bad,match", [
    ({"normalise": "relative"}, "reference"),
    ({"normalise": "relative", "reference": "sum(forms_with_site)"}, "reference must be one of"),
    ({"reference": "sum(forms)"}, "not allowed otherwise"),
    ({"normalise": "absolute", "baseline": 5.0}, "baseline is the time of a fold change"),
    ({"baseline": "five"}, "a time in min"),
    ({"normalise": "zscore"}, "normalise must be one of"),
    ({"scale": "1x"}, "must name a"),
])
def test_the_loader_refuses(bad, match):
    with pytest.raises(ObservablesError, match=match):
        parse_observables(_entries(**bad), "f.toml")


def test_records_and_defaults():
    obs = Observables(parse_observables(_entries(normalise="relative", reference="sum(forms)", scale="s"), "f"))
    assert obs.records()[2] == {"layer": "phospho", "per": "site", "value": "sum(forms_with_site)",
                                "normalise": "relative", "reference": "sum(forms)", "scale": "s"}
    assert Observables.default().plain_fold_changes and not obs.plain_fold_changes
    assert obs.scale_offset_groups == ["s"]
    with pytest.raises(NotImplementedError, match="phospho"):
        obs.require_plain("an analysis")
    b = Observables(parse_observables(_entries(baseline=30.0), "f"))
    assert b.baseline_times({"protein": 0.0, "phospho": 0.0, "rna": 4.0}) == {"protein": 0.0, "phospho": 30.0,
                                                                             "rna": 4.0}


def test_observable_baselines_check_the_grid_and_the_scaling():
    from phoskintime.networkmodel.data.baselines import observable_baselines

    tp = {"protein": [0.0, 5.0, 30.0], "phospho": [0.0, 5.0, 30.0], "rna": [4.0, 30.0]}
    obs = Observables(parse_observables(_entries(baseline=30.0), "f"))
    assert observable_baselines(obs, {"protein": 0.0, "phospho": 0.0, "rna": 4.0}, tp, "none")["phospho"] == 30.0
    with pytest.raises(ValueError, match="fc_start"):
        observable_baselines(obs, {"protein": 0.0, "phospho": 0.0, "rna": 4.0}, tp, "fc_start")
    with pytest.raises(ValueError, match="not a time"):
        observable_baselines(Observables(parse_observables(_entries(baseline=7.0), "f")), {}, tp, "none")


@pytest.mark.parametrize("sets", ["singletons", "prefixes", "subsets"])
@pytest.mark.parametrize("how", ["relative", "absolute", "none"])
def test_the_objectives_observable_is_the_declared_normalisation(sets, how):
    from phoskintime.networkmodel.data.baselines import model_fold_change
    from phoskintime.networkmodel.fit.objective_np import _observable

    forms = Forms.of(sets)
    n_sites, off = 3, 2
    rng = np.random.default_rng(1)
    Y = rng.lognormal(size=(4, off + forms.block_size(n_sites) + 1))
    extra = {"reference": "sum(forms)"} if how == "relative" else {}
    obs = Observables(parse_observables(_entries(normalise=how, **extra), "f"))
    default = Observables.default()
    count = forms.n_forms(n_sites) if forms.by_mask else n_sites
    for site in range(n_sites):
        for t in range(4):
            kw = dict(layer="phospho", site=site, layout=forms.layout, forms=forms)
            got = _observable(Y, off, count, n_sites, t, 0, normalise=True, observables=obs, **kw)
            raw = _observable(Y, off, count, n_sites, t, 0, normalise=False, observables=default, **kw)
            if how == "relative":
                tot = _observable(Y, off, count, n_sites, t, 0, normalise=False, observables=default,
                                  **{**kw, "layer": "protein"})
                assert got == model_fold_change(raw, tot)
            else:
                assert got == raw


def _problem(tmp_path, *extra):
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    return api.problem(conf, ["--mechanism", str(EXAMPLE), *extra], work_dir=tmp_path / "w")


def test_the_example_fits_its_scale_and_offset(tmp_path):
    from phoskintime.networkmodel.data.baselines import model_fold_change
    from phoskintime.networkmodel.fit.objective_np import predict_observables
    from phoskintime.networkmodel.model.params import unpack_params

    prob = _problem(tmp_path)
    names = list(prob.parameter_names)
    assert "occ_offset" in names and any(n.startswith("occ_scale[") for n in names)
    assert not set(prob.zero_influence.get("held_by_mechanism", ())) & {"occ_scale", "occ_offset"}
    obj = prob.numpy_objective()
    theta = np.asarray(prob.theta_start, float)
    _, Y = obj.trajectory(theta)
    params = unpack_params(theta[: obj.n_model], obj.layout)
    with pytest.raises(ValueError, match="needs the parameters"):
        predict_observables(Y, prob.loss_data, prob.data_mode)
    pred = predict_observables(Y, prob.loss_data, prob.data_mode, params=params)["phospho"][0]
    ld, idx = prob.loss_data, prob.sys.idx
    for r in range(len(ld["p_pho"])):  # occ_scale[site] * (site forms / total) + occ_offset, row by row
        p, s, t = int(ld["p_pho"][r]), int(ld["s_pho"][r]), int(ld["t_pho"][r])
        off, ns = int(idx.offset_y[p]), int(idx.n_sites[p])
        site = Y[t, off + 1 + np.asarray(idx.forms.forms_with_site(ns, s))].sum()
        tot = Y[t, off + 1: off + 1 + idx.forms.n_forms(ns)].sum()
        want = params["occ_scale"][int(idx.offset_s[p]) + s] * model_fold_change(site, tot) + params["occ_offset"]
        assert np.isclose(pred[r], want, rtol=1e-14, atol=0), r
    # the scale moves the objective: the groups are parameters of the fit, not placeholders
    k = names.index("occ_offset")
    th2 = theta.copy()
    th2[k] += 0.5
    assert prob.value(th2) != prob.value(theta)


def test_the_example_exports_its_observable_formulas(tmp_path):
    """The PEtab export's self-check (formula on the trajectory = PhosKinTime's prediction, 1e-10) passes, and the
    formulas read the groups' SBML parameters."""
    from phoskintime.networkmodel.exchange.petab import export_problem

    prob = _problem(tmp_path)
    ref = export_problem(prob, np.asarray(prob.theta_start, float), tmp_path / "petab", eff=prob.settings)
    assert ref["observable_self_check_max_rel"] <= 1e-10
    obs = pd.read_csv(tmp_path / "petab" / "observables.tsv", sep="\t")
    pho = obs[obs["observableId"].str.startswith("obs_phospho")]
    assert pho["observableFormula"].str.startswith("occ_scale_").all()
    assert pho["observableFormula"].str.endswith("+ occ_offset").all()
    par = pd.read_csv(tmp_path / "petab" / "parameters.tsv", sep="\t")
    assert "occ_offset" in set(par["parameterId"]) and par["parameterId"].str.startswith("occ_scale_").any()


def test_trajectories_follow_the_declared_observable(tmp_path):
    """model_trajectories.csv (sim.trajectory) computes the phospho series as the objective does."""
    from phoskintime.networkmodel.fit.objective_np import predict_observables
    from phoskintime.networkmodel.model.params import unpack_params
    from phoskintime.networkmodel.sim.trajectory import measure_trajectory

    prob = _problem(tmp_path)
    obj = prob.numpy_objective()
    theta = np.asarray(prob.theta_start, float)
    t, Y = obj.trajectory(theta)
    params = unpack_params(theta[: obj.n_model], obj.layout)
    tp = prob.settings["time_points"]
    _, _, pho = measure_trajectory(Y, prob.sys.idx, t, tp["protein"], tp["rna"], tp["phospho"],
                                   baseline_times=prob.sys.baseline_times, params=params)
    pred = predict_observables(Y, prob.loss_data, prob.data_mode, params=params)["phospho"][0]
    ld, idx = prob.loss_data, prob.sys.idx
    for r in range(0, len(ld["p_pho"]), 7):
        p, s = int(ld["p_pho"][r]), int(ld["s_pho"][r])
        row = pho[(pho["protein"] == idx.proteins[p]) & (pho["psite"] == idx.sites[p][s])
                  & (pho["time"] == t[int(ld["t_pho"][r])])]
        assert np.isclose(float(row["pred_fc"].iloc[0]), pred[r], rtol=1e-12, atol=0)


def test_absolute_needs_unscaled_data(tmp_path):
    text = EXAMPLE.read_text(encoding="utf-8").replace('normalise = "relative"\nreference = "sum(forms)"',
                                                       'normalise = "absolute"')
    path = tmp_path / "absolute.toml"
    path.write_text(text, encoding="utf-8")
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    with pytest.raises(Exception, match="scaling_method"):
        api.problem(conf, ["--mechanism", str(path)], work_dir=tmp_path / "w")


def test_a_scale_must_be_a_declared_group(tmp_path):
    text = EXAMPLE.read_text(encoding="utf-8").replace('scale = "occ_scale"', 'scale = "nope"')
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(M.MechanismError, match="no \\[\\[parameters\\]\\] group"):
        M.load(path)
    text = EXAMPLE.read_text(encoding="utf-8").replace('offset = "occ_offset"', 'offset = "c_k"')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(M.MechanismError, match="per 'kinase'"):
        M.load(path)
