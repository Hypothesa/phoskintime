"""Starts outside their bounds are moved to the nearer edge (owner decision 2026-12-22).

The shipped start values are constants while the bounds follow the time grids and the data, so they can disagree. In
this synthetic study A_i starts at 1.0 with an upper bound near 0.15: B_i.upper (from the mRNA grid 0, 30, ..., 240
min, shortest step 30 min) times the mRNA data's R_hi. The phospho grid is 0, 5, ..., 240 min. ``build_problem`` moves such a start to the
nearer edge, as ``_bound_overrides`` moves one into a narrowed box, records it (bound_record / metadata.json
``start_clamped``, the log, the bundle warning ``start_values_clamped``) and refuses nothing; ``study check`` reports
the count. The multistart (LHS) never starts from theta_start, so an ordinary fit is unchanged (the goldens and the
old-run rebuilds); the paths that do start there are tested here: fit_once, the PEtab export with its lint,
empirical-Bayes pooling and a profile run (the last two end to end, PHOSKINTIME_E2E=1)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import tests.study_synthetic as syn

ROOT = Path(__file__).resolve().parents[1]
GRID = [0.0, 5.0, 10.0, 20.0, 30.0, 60.0, 90.0, 120.0, 240.0]
E2E = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end: set PHOSKINTIME_E2E=1")


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(syn, "TIMES", GRID)
    return syn.write_study(tmp_path / "s", network=False)


def _problem(study, tmp_path, extra=()):
    from phoskintime.networkmodel.run import api
    from phoskintime.study import folder, materialize

    conf = materialize.materialize(folder.load(study), tmp_path / "work")
    return api.problem(conf, list(extra), work_dir=tmp_path / "p"), conf


def test_a_start_outside_its_bounds_is_moved_to_the_nearer_edge_and_recorded(study, tmp_path):
    from phoskintime.networkmodel.model.params import _to_phys

    prob, _ = _problem(study, tmp_path)
    clamped = {c["parameter"]: c for c in prob.bound_record["start_clamped"]}
    a = clamped["A_i[P10001]"]
    upper = float(_to_phys(prob.upper)[list(map(str, prob.parameter_names)).index("A_i[P10001]")])
    assert a["old"] == pytest.approx(1.0) and a["new"] == pytest.approx(upper, rel=1e-12) and upper < 0.2
    free = ~prob.fixed_mask
    assert np.all((prob.lower[free] <= prob.theta_start[free]) & (prob.theta_start[free] <= prob.upper[free]))
    assert not any(n.startswith("k_basal[") for n in clamped)  # k_basal starts inside (design_geomean)


def test_study_check_reports_the_clamped_starts_with_their_count(study):
    from phoskintime.study import check

    rep = check(study)
    assert rep["ok"], rep["validation"]
    warn = [w for w in rep["validation"]["warnings"] if str(w).startswith("start_values_clamped (")]
    assert len(warn) == 1 and "A_i[" in warn[0]
    assert int(warn[0].split("(", 1)[1].split(")", 1)[0]) >= 1


def test_the_petab_export_at_the_start_lints_and_its_nominal_values_lie_inside_the_bounds(study, tmp_path):
    import pandas as pd
    import petab.v1 as pv1

    from phoskintime.networkmodel.exchange import petab

    prob, _ = _problem(study, tmp_path)
    eff = {**prob.settings, "baseline_times": dict(prob.sys.baseline_times), "model_code": 0}
    petab.export_problem(prob, np.asarray(prob.theta_start, float), tmp_path / "v1", eff=eff)
    par = pd.read_csv(next((tmp_path / "v1").glob("parameters*.tsv")), sep="\t")
    est = par[par["estimate"] == 1]
    assert ((est["lowerBound"] <= est["nominalValue"]) & (est["nominalValue"] <= est["upperBound"])).all()
    yaml_file = next((tmp_path / "v1").glob("*.yaml"))
    assert not pv1.lint_problem(pv1.Problem.from_yaml(str(yaml_file)))


def test_fit_once_starts_from_the_clamped_start(study, tmp_path):
    """least_squares refuses an initial guess outside its bounds: from the clamped start the fit runs."""
    from phoskintime.networkmodel.fit import fit_sbmlsim

    prob, _ = _problem(study, tmp_path)
    eff = {**prob.settings, "baseline_times": dict(prob.sys.baseline_times), "model_code": 0}
    res = fit_sbmlsim.fit_once(prob, np.asarray(prob.theta_start, float), tmp_path / "once", eff=eff)
    theta = np.asarray(res["theta"], float)
    assert np.isfinite(res["objective"]) and theta.shape == prob.theta_start.shape
    free = ~prob.fixed_mask
    assert np.all((prob.lower[free] - 1e-9 <= theta[free]) & (theta[free] <= prob.upper[free] + 1e-9))


@E2E
def test_empirical_bayes_pooling_starts_from_the_clamped_start(study, tmp_path):
    from phoskintime.networkmodel.uncertainty.empirical_bayes_sbmlsim import fit_pools_sbmlsim

    pooled = tmp_path / "priors_pooled.toml"
    text = (ROOT / "configs" / "priors_lognormal.toml").read_text(encoding="utf-8")
    assert text.count("[group.A_i]\n") == 1
    pooled.write_text(text.replace("[group.A_i]\n", '[group.A_i]\npooling = "empirical_bayes"\n'), encoding="utf-8")
    prob, _ = _problem(study, tmp_path, ["--prior-file", str(pooled)])
    assert any(c["parameter"].startswith("A_i[") for c in prob.bound_record["start_clamped"])
    eff = {**prob.settings, "baseline_times": dict(prob.sys.baseline_times), "model_code": 0}
    out = fit_pools_sbmlsim(prob, theta0=np.asarray(prob.theta_start, float), output_dir=tmp_path / "eb", eff=eff,
                            max_iter=1)
    assert out["record"]["iterations"] >= 1 and np.all(np.isfinite(out["theta"]))


@E2E
def test_a_profile_run_on_the_grid(study, tmp_path):
    """A study run on the 0-240 min grid (its starts clamped), then a profile of one parameter."""
    import json

    from phoskintime.study import run
    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import run_profiles

    out = run(study, output_dir=tmp_path / "run", log=tmp_path / "run.log")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert any(c["parameter"].startswith("A_i[") for c in meta["start_clamped"])
    res = run_profiles(out, [0], cores=1)
    assert res is not None


# ---- the declared-drive α reset through the engine (9a07190) --------------------------------------------------------
def test_a_declared_drive_site_takes_the_default_weights_in_a_run(tmp_path, monkeypatch):
    """The example project with a mechanism that declares K2's drive, and a KinOpt bundle that fitted A S_2 without K2
    (only K1): the run's edges of A S_2 take α = 1.0, listed; use_kinopt_weights_with_declared_drives keeps KinOpt's."""
    import re

    import pandas as pd

    import tests.test_external_bundles as tb
    from phoskintime.networkmodel.run import api

    tables = {"edge_weights": pd.DataFrame({"protein": ["A", "A", "B", "B"], "psite": ["S_1", "S_2", "Y_4", "Y_4"],
                                            "kinase": ["K1", "K1", "K1", "K2"], "alpha": [1.0, 0.6, 0.7, 0.3]}),
              "regulator_weights": pd.DataFrame({"kinase": ["K1", "K2"], "component": [None, None],
                                                 "beta": [1.0, 1.0]})}
    monkeypatch.setattr(tb, "_tables", lambda tool: {k: v.copy() for k, v in tables.items()})
    bundle = tb._bundle(tmp_path / "kb", "KinOpt")
    mech = tmp_path / "declared.toml"
    from phoskintime.networkmodel.model.mechanism import MODELS_DIR

    text = (MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    mech.write_text(text + '\n[[inputs]]\nid = "kinase_drive"\nkind = "expr"\nvalue = "1 + t / 100"\n'
                           'grid = [0, 100]\nkinases = ["K2"]\n', encoding="utf-8")
    conf = api.write_example(tmp_path / "project", n_starts=1, cores=1)
    base = re.sub(r'(?m)^kinopt\s*=.*$', f'kinopt = "{bundle}"', conf.read_text(), count=1)

    def problem(keep):
        t = base if not keep else re.sub(r"(?m)^\[networkmodel\]\n",
                                         "[networkmodel]\nuse_kinopt_weights_with_declared_drives = true\n", base, count=1)
        conf.write_text(t)
        return api.problem(conf, ["--mechanism", str(mech)], work_dir=tmp_path / f"w{int(keep)}")

    def alpha(prob, p, s, k):
        d = prob.net.df_kin
        return float(d[(d["protein"] == p) & (d["psite"] == s) & (d["kinase"] == k)]["alpha"].iloc[0])

    prob = problem(False)
    rec = prob.net.report["declared_drive_sites"]
    assert rec["sites"] == [["A", "S_2"]] and rec["kinases"] == ["K2"] and rec["weights"] == "default"
    assert alpha(prob, "A", "S_2", "K1") == 1.0 and alpha(prob, "A", "S_2", "K2") == 1.0  # reset
    assert alpha(prob, "B", "Y_4", "K1") == 0.7  # KinOpt fitted K2 there: kept
    prob = problem(True)
    assert prob.net.report["declared_drive_sites"]["weights"] == "kinopt"
    assert alpha(prob, "A", "S_2", "K1") == 0.6
