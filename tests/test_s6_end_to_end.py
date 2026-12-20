"""DECISIONS_S6 item 2: end-to-end runs of the networkmodel runner on a small synthetic network (no real data).

a. the fit objective under pre-equilibration (initial_condition_policy = "steady_state_all");
b. the posterior/profile rebuild (PosteriorObjective) under the data_drive variants and weight smoothing:
   the rebuilt network, observations and objective must be the fit's;
c. the saturation model end to end.

Each case runs the runner in its own process (minutes each, mostly JIT compilation), so the module runs only with
PHOSKINTIME_E2E=1 (run cases in parallel as separate pytest processes; .mx/tools/run_e2e.sh)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from tests.synthetic_network import rebuild, run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")

# tf_orphan_policy data_drive is the only policy (proxy, state and drop were removed in v0.7.0); a TF without the
# chosen data falls back to its own state (data_drive_fallback state, the default) or loses its edges (drop)
CASES = {
    "data_drive_mrna": ["--tf-orphan-policy", "data_drive", "--tf-data-drive-measurement", "mrna"],
    "data_drive_phospho": ["--tf-orphan-policy", "data_drive", "--tf-data-drive-measurement", "phospho"],
    "data_drive_fallback_drop": ["--data-drive-fallback", "drop"],
    "smoothing": ["--weight-smoothing-kin", "0.3", "--weight-smoothing-tf", "0.3"],
    "smoothing_tf1": ["--weight-smoothing-kin", "0.1", "--weight-smoothing-tf", "1"],
}


def _fit_network(out):
    """W and the TF matrix as the fit wrote them (network_W_global.csv, network_tf_mat.csv), as label dicts."""
    w = pd.read_csv(out / "network_W_global.csv")
    t = pd.read_csv(out / "network_tf_mat.csv")
    return ({(r.Site, r.Kinase): r.Weight for r in w.itertuples()},
            {(r.Target, r.Source_TF): r.Weight for r in t.itertuples()})


def _rebuilt_network(rb):
    labels = [f"{p}_{s}" for p, sites in zip(rb["proteins"], rb["sites"]) for s in sites]
    W = np.asarray(rb["W"])
    T = np.asarray(rb["tf_mat"])
    return ({(labels[i], rb["kinases"][j]): W[i, j] for i, j in zip(*np.nonzero(W))},
            {(rb["proteins"][i], rb["proteins"][j]): T[i, j] for i, j in zip(*np.nonzero(T))})


def _assert_same_network(fit, rebuilt):
    for a, b in zip(fit, rebuilt):
        a = {k: v for k, v in a.items() if v != 0.0}
        assert set(a) == set(b)
        for k in a:
            assert b[k] == pytest.approx(a[k], rel=1e-12, abs=0.0), k


def _run(tmp_path, name, flags, **kw):
    out, conf, rc = run_networkmodel(tmp_path / name, flags=flags, **kw)
    assert rc == 0, (tmp_path / name / "run.log").read_text()[-4000:]
    return out, conf


def _fit_objective(out):
    """The fit's objective at its selected start (optimization/multistart_summary.csv): theta-hat of the payload."""
    ms = pd.read_csv(out / "optimization" / "multistart_summary.csv")
    return float(ms.loc[ms["selected_best"], "final_objective"].iloc[0])


def _assert_rebuild_is_the_fit(tmp_path, out, conf):
    rb = rebuild(out, conf, tmp_path)
    _assert_same_network(_fit_network(out), _rebuilt_network(rb))
    obs = {m: len(pd.read_csv(out / "observations_scaled" / f"{m}.csv")) for m in ("protein", "rna", "phospho")}
    assert rb["n_obs"] == obs
    meta = json.loads((out / "metadata.json").read_text())
    driven = sorted((meta.get("regulators") or {}).get("data_driven") or {})
    assert (rb["tf_drive"] or {"names": []})["names"] == driven
    if driven:  # what the driven TFs read is written beside the trajectories (v0.7.1), for every measurement
        inputs = pd.read_csv(out / "model_inputs.csv")
        assert sorted(set(inputs["protein"])) == driven and inputs["fc_input"].notna().all()
    assert rb["objective_at_theta0"] == pytest.approx(_fit_objective(out), rel=1e-9)
    return rb, meta


@pytest.mark.parametrize("case", sorted(CASES))
def test_rebuild_reproduces_the_fit_network_and_objective(tmp_path, case):
    """2b: under every non-default regulator setting the rebuilt objective is the fit's."""
    out, conf = _run(tmp_path, case, CASES[case], until_payload=True)
    rb, meta = _assert_rebuild_is_the_fit(tmp_path, out, conf)
    record = meta["regulators"]
    assert record["policy"] == "data_drive"
    assert rb["tf_drive"] is not None and rb["tf_drive"]["names"]


def test_fit_objective_under_pre_equilibration_is_the_loss_at_rest(tmp_path):
    """2a: constant kinase drive and steady_state_all: the solve starts at the rest point and stays there, so every
    predicted fold change is 1 and each modality term is mean((y - 1)^2), whatever the parameters."""
    out, conf = _run(tmp_path, "pre_eq", ["--initial-condition-policy", "steady_state_all"], flat_kinases=True)
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["effective_settings"]["initial_condition_policy"] == "steady_state_all"
    pe = meta["pre_equilibration"]
    rest = pe["at_steady_state"]
    assert rest["max_abs_rate"] <= pe["tolerance"]
    # The rest point is accepted at max |dy/dt| <= steady_state_tol (the default method simulates to rest, V57), so
    # it lies about max_abs_rate / |slowest eigenvalue| from the exact one, and a solve from it drifts by up to that
    # (8.8e-9 / 0.008 = 1.1e-6 here; Newton, v0.7.x's method, landed within ~1e-14). Twice that bound, at least 1e-6.
    assert rest["max_real_eigenvalue"] < 0
    drift = max(1e-6, 2.0 * rest["max_abs_rate"] / abs(rest["max_real_eigenvalue"]))
    picked = json.loads((out / "picked_objectives.json").read_text())
    traj = pd.read_csv(out / "model_trajectories.csv")
    for modality, key, layer in (("protein", "protein", "Protein"), ("rna", "mrna", "RNA"),
                                 ("phospho", "phospho", "Phosphorylation")):
        p = traj[traj["type"] == layer]
        assert len(p)
        np.testing.assert_allclose(p["fc_pred"], 1.0, rtol=0, atol=drift)
        y = pd.read_csv(out / "observations_scaled" / f"{modality}.csv")["fc"].to_numpy(float)
        # predictions within `drift` of 1 move mean((y - 1)^2) by at most 2 mean|y - 1| drift + drift^2
        bound = 2.0 * np.mean(np.abs(y - 1.0)) * drift + drift ** 2
        assert picked[key] == pytest.approx(np.mean((y - 1.0) ** 2), rel=1e-6, abs=bound)


def test_saturation_model_runs_end_to_end(tmp_path):
    """2c: the saturation model (model 4) fits, exports and rebuilds on the synthetic case."""
    out, conf = _run(tmp_path, "saturation", [], model="saturation")
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["effective_settings"]["model_code"] == 4
    traj = pd.read_csv(out / "model_trajectories.csv")
    assert set(traj["type"]) == {"Protein", "RNA", "Phosphorylation"} and np.all(np.isfinite(traj["fc_pred"]))
    assert (out / "parameter_status.csv").is_file()
    picked = json.loads((out / "picked_objectives.json").read_text())
    assert np.isfinite(picked["scalar_score"]) and picked["scalar_score"] == pytest.approx(_fit_objective(out),
                                                                                          rel=1e-9)


def test_rebuild_of_pre_equilibration_and_saturation_runs(tmp_path):
    """2a/2c: the rebuild also reproduces a steady_state_all run and a saturation-model run."""
    for name, flags, kw in (("pre_eq_rb", ["--initial-condition-policy", "steady_state_all"], {}),
                            ("saturation_rb", [], {"model": "saturation"})):
        out, conf = _run(tmp_path, name, flags, until_payload=True, **kw)
        rb, _ = _assert_rebuild_is_the_fit(tmp_path / name, out, conf)
        assert rb["ic_policy"] == ("steady_state_all" if name == "pre_eq_rb" else "data")


def _fitted_networks_equal(out, rb):
    _assert_same_network(_fit_network(out), _rebuilt_network(rb))


ANALYSIS_SCRIPT = r'''
import json, sys
import numpy as np
from phoskintime.networkmodel.exchange.sbml import fitted_plan  # the rebuild temporal_sensitivity uses (R7)

_plan, _start, _fitted, problem = fitted_plan(sys.argv[1])
s, idx = problem.sys, problem.net.idx
json.dump({"proteins": list(idx.proteins), "kinases": list(idx.kinases),
           "sites": [[str(x) for x in row] for row in idx.sites],
           "W": np.asarray(s.W_global.toarray()).tolist(), "tf_mat": np.asarray(s.tf_mat.toarray()).tolist(),
           "c_k": np.asarray(s.c_k).tolist(), "tf_scale": float(s.tf_scale)}, open(sys.argv[2], "w"))
'''


def test_analysis_scripts_use_the_fitted_network(tmp_path):
    """3c: temporal_sensitivity rebuilds the fitted network (the run's policy, weights, scaling) with its fitted
    parameters (phoskintime.networkmodel.exchange.sbml.fitted_plan since R7). 3f (the network mechanistic_insights builds): its
    report takes transcriptional strength from the model's TF terms, not from E_i (N8)."""
    import os
    import subprocess
    import sys

    from tests.synthetic_network import ROOT

    flags = ["--weight-smoothing-kin", "0.3"]
    out, conf = _run(tmp_path, "analysis", flags)
    env = dict(os.environ, PHOSKINTIME_NETWORKMODEL_CONFIG=str(conf), MPLBACKEND="Agg")
    dump = tmp_path / "gsa.json"
    proc = subprocess.run([sys.executable, "-c", ANALYSIS_SCRIPT, str(out), str(dump)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stderr[-3000:]
    rb = json.loads(dump.read_text())
    _fitted_networks_equal(out, rb)
    fitted = json.loads((out / "fitted_params_picked.json").read_text())
    np.testing.assert_allclose(rb["c_k"], fitted["c_k"], rtol=1e-12)
    # A5: the script rebuilds the run's own network (load_run_system); it takes only the run folder.
    cmd = [sys.executable, "-m", "phoskintime.networkmodel.analysis.mechanistic_insights", "--output-dir", str(out), "--cores", "1"]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    report = out / "analysis" / "insights" / "Mechanistic_Discovery_Report.xlsx"  # P6: not in the run's own files
    assert not (out / "Mechanistic_Discovery_Report.xlsx").exists()
    sat = pd.read_excel(report, sheet_name="3_Saturation")
    assert "TF_Efficacy_Alpha" not in sat.columns and "Transcription_Gain" in sat.columns
    assert np.all(np.isfinite(sat["Transcription_Gain"])) and np.all(sat["Transcription_Gain"] > 0)
    e_i = dict(zip(rb["proteins"], fitted["E_i"]))
    assert not np.allclose(sat["Transcription_Gain"], [e_i[q] for q in sat["Protein"]])  # not E_i any more
    refr = pd.read_excel(report, sheet_name="1_Refractory_Period")
    assert "Protein_Degradation_D_i" in refr.columns and "Protein_Stability" not in refr.columns  # A5: D_i, not B_i
    loops = pd.read_excel(report, sheet_name="4_Feedback_Gain")
    assert "Efficacy_Alpha" not in loops.columns and "TF_Weight" in loops.columns
