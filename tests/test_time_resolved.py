"""TIME_RESOLVED_EXPORT §5 b-f (+ flux completeness and the check against the fit's solve) for
phoskintime.networkmodel.sim.time_resolved.

Small synthetic systems (the S1 parity fixtures: 5 proteins, 3 kinases, knots 0..16) for models 0/1/2/4; gated
(PHOSKINTIME_E2E=1): the export of finished synthetic runs (data_drive, every family through its own process).
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


from tests.test_rhs_parity import KIN_GRID, _make_sys, _random_params

MODELS = [0, 1, 2, 4]


def _csv(*a, **k):
    return pd.read_csv(*a, **k)  # pandas >= 3.1 parses floats round-trip exactly by default

IDS = ["distributive", "sequential", "combinatorial", "saturation"]
OBS = {"protein": [0.0, 1.0, 4.0, 16.0], "phospho": [0.0, 0.5, 2.0, 8.0, 16.0], "rna": [1.0, 3.0, 12.0]}


SOLVER = {"rtol": 1e-8, "atol": 1e-8, "max_steps": 200000}


def _sbml(model):
    """The toy model's SBML model (rebuilt after a change of the System)."""
    from phoskintime.networkmodel.sim.simulate_sbml import SbmlModel

    return SbmlModel(model.sys, model.model_id, drive_extrapolation=model.drive_extrapolation,
                     drive_baseline_tau=model.drive_tau)


def _solve(model, t):
    return model.sbml.simulate(model.sys, np.asarray(t, dtype=float), y0=model.y0, **SOLVER)


def _model(model_id, seed=11, extrapolation="hold", tau=60.0):
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive
    from phoskintime.networkmodel.sim.time_resolved import PARAM_ORDER, RunModel, state_names_of

    rng = np.random.default_rng(seed + model_id)
    sys = _make_sys(2 if model_id == 2 else 0, rng)
    idx = sys.idx
    idx.sites = [[f"S{j}" for j in range(int(n))] for n in idx.n_sites]
    idx.proxy_map = {}
    par = {k: np.atleast_1d(np.asarray(v, dtype=np.float64)) for k, v in _random_params(sys, rng).items()}
    drive = KinaseDrive(sys.kin.grid, sys.kin.Kmat, extrapolation=extrapolation, tau=tau)
    names = state_names_of(idx)
    y0 = rng.uniform(0.1, 1.0, idx.state_dim)
    for k in PARAM_ORDER:  # the fitted parameters on the System, as the SBML model reads them
        setattr(sys, k, par[k] if k != "tf_scale" else float(np.ravel(par[k])[0]))
    sys.data_y0 = lambda: y0.copy()
    sys.y0 = sys.data_y0
    model = RunModel(run_dir=Path("."), sys=sys, model_id=model_id, params=par, y0=y0, state_names=names,
                     site_labels=[(p, s) for i, p in enumerate(idx.proteins) for s in idx.sites[i]],
                     solver=dict(SOLVER), drive_extrapolation=drive.extrapolation, drive_tau=drive.tau,
                     obs_times=OBS, status=None, metadata={})
    model.sbml = _sbml(model)
    return model


def _export(model, tmp_path, **kw):
    from phoskintime.networkmodel.sim.time_resolved import export_model

    return export_model(model, tmp_path / "time_resolved", **kw)


def test_time_sets_labels_and_union():
    from phoskintime.networkmodel.sim.time_resolved import time_sets

    k, lab, c, t_end = time_sets(KIN_GRID, OBS)
    assert t_end == KIN_GRID[-1]
    assert np.all(np.diff(k) > 0) and np.all(np.diff(c) > 0)
    assert set(k) == set(KIN_GRID) | {t for v in OBS.values() for t in v}
    lab = dict(zip(k, lab))
    assert lab[0.0] == "knot;obs_protein;obs_phospho" and lab[3.0] == "obs_rna" and lab[0.5] == "obs_phospho" and lab[4.0] == "knot;obs_protein"
    assert set(k) <= set(c) and c[0] == 0.0 and c[-1] == t_end
    assert c.size >= 600  # 600 linear + 400 log-spaced points, minus coincidences


@pytest.mark.parametrize("model_id", MODELS, ids=IDS)
def test_S_at_knots_equals_S_rates_picked(model_id, tmp_path, monkeypatch):
    """§5b: S at the knot times equals export_S_rates (S_rates_picked.csv); model 2 via build_S_cache_into."""
    import scipy.sparse as sp

    import phoskintime.networkmodel.run.export as nm_export

    model = _model(model_id)
    out = _export(model, tmp_path)
    s_tr = _csv(out / "knots" / "S_sites.csv")
    s_tr = s_tr[s_tr["time_label"].str.contains("knot")]
    sys, idx = model.sys, model.idx
    W = sp.csr_matrix(sys.W_global)
    shim = type("S", (), {})()
    shim.kin_Kmat, shim.kin_grid, shim.c_k, shim.W_global = sys.kin.Kmat, sys.kin.grid, model.params["c_k"], W
    shim.n_W_rows, shim.W_indptr, shim.W_indices, shim.W_data = W.shape[0], W.indptr, W.indices, W.data
    monkeypatch.setattr(nm_export, "MODEL", model_id)
    ref = nm_export.export_S_rates(shim, idx, str(tmp_path / "s"), long=True)
    for (p, s), g in ref.groupby(["protein", "psite"], sort=False):
        got = s_tr[f"{p}_{s}"].to_numpy()
        np.testing.assert_allclose(got, g["S"].to_numpy(), rtol=0, atol=1e-12 * max(1.0, g["S"].abs().max()))


@pytest.mark.parametrize("model_id", MODELS, ids=IDS)
def test_knot_and_continuous_sets_share_one_evaluation(model_id, tmp_path):
    """§5c: at shared times the knot-set and continuous-set values are bit-identical."""
    out = _export(_model(model_id), tmp_path)
    for name in ("kinase_drive", "S_sites", "driver_activity", "tf_input", "effective_synthesis", "states", "dydt"):
        k = _csv(out / "knots" / f"{name}.csv").drop(columns=["time_label", "extrapolated"]).set_index("time")
        c = _csv(out / "continuous" / f"{name}.csv").drop(columns=["extrapolated"]).set_index("time")
        shared = k.index.intersection(c.index)
        assert len(shared) == len(k)
        assert np.array_equal(k.loc[shared].to_numpy(), c.loc[shared].to_numpy()), name


@pytest.mark.parametrize("model_id", MODELS, ids=IDS)
def test_signs_and_constants(model_id, tmp_path):
    """§5d: S >= 0 and K_raw > 0 everywhere; constants identical across all time points."""
    model = _model(model_id)
    out = _export(model, tmp_path)
    z = np.load(out / "time_resolved.npz")
    assert np.all(z["S"] >= 0.0) and np.all(z["K_raw"] > 0.0)
    assert np.all(z["constants"] == z["constants"][0])
    consts = _csv(out / "constants.csv")
    assert len(consts) == z["constants"].shape[1]
    np.testing.assert_array_equal(z["constants"][0], consts["value"].to_numpy())
    long = pd.read_parquet(out / "long.parquet") if (out / "long.parquet").exists() else _csv(out / "long.csv")
    cst = long[long["quantity"] == "constant"].groupby("entity")["value"].nunique()
    assert (cst == 1).all()
    assert set(long["time_set"]) == {"knots", "continuous"}


@pytest.mark.parametrize("model_id", MODELS, ids=IDS)
def test_states_at_observation_times_match_the_fit_solve(model_id, tmp_path):
    """States at the observation times agree with the fit's own solve (on the fit grid) to solver accuracy:
    max |dy| <= FIT_AGREEMENT_REL = 5e-8 of the largest state (owner decision 2026-12-02; formerly Q0, 2e-7
    absolute, which the combinatorial toy missed at 2.06e-7)."""
    from phoskintime.networkmodel.sim.time_resolved import FIT_AGREEMENT_REL

    model = _model(model_id)
    out = _export(model, tmp_path)
    fit_grid = np.unique(np.concatenate([np.asarray(v) for v in OBS.values()]))
    ref = _solve(model, fit_grid)
    st = _csv(out / "knots" / "states.csv").set_index("time")
    got = st.loc[fit_grid, model.state_names].to_numpy()
    assert np.max(np.abs(got - ref)) <= FIT_AGREEMENT_REL * np.max(np.abs(ref))


def test_baseline_extrapolation_decays_to_one(tmp_path):
    """§5f: with drive_extrapolation = 'baseline', K after the last knot is 1 + (K_last - 1) exp(-(t - t_last)/tau)."""
    model = _model(0, extrapolation="baseline", tau=2.0)
    out = _export(model, tmp_path, t_end=KIN_GRID[-1] + 30.0)
    kd = _csv(out / "continuous" / "kinase_drive.csv")
    last = KIN_GRID[-1]
    after = kd[kd["time"] > last]
    assert len(after) > 0 and after["extrapolated"].all() and not kd[kd["time"] <= last]["extrapolated"].any()
    for k, kin in enumerate(model.idx.kinases):
        expect = 1.0 + (model.sys.kin.Kmat[k, -1] - 1.0) * np.exp(-(after["time"].to_numpy() - last) / 2.0)
        np.testing.assert_allclose(after[f"K_raw:{kin}"].to_numpy(), expect, rtol=0, atol=1e-14)
        dev = np.abs(after[f"K_raw:{kin}"].to_numpy() - 1.0)
        assert np.all(np.diff(dev) <= 1e-15) and dev[-1] < 1e-5
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["drive_extrapolation"] == "baseline" and meta["drive_baseline_tau"] == 2.0
    assert meta["n_extrapolated_points"] == len(after)


@pytest.mark.parametrize("model_id", MODELS, ids=IDS)
def test_fluxes_are_complete(model_id, tmp_path):
    """§2d: the per-reaction fluxes (the SBML model's reaction rates) add up to dy/dt (inflows - outflows)."""
    from phoskintime.networkmodel.sim.time_resolved import dydt_from_fluxes

    model = _model(model_id)
    out = _export(model, tmp_path, export_fluxes=True)
    for set_name in ("knots", "continuous"):
        fx = _csv(out / set_name / "fluxes.csv", keep_default_na=False)
        dy = _csv(out / set_name / "dydt.csv")
        rebuilt = dydt_from_fluxes(model.state_names, fx, dy["time"].to_numpy())
        ref = dy[model.state_names].to_numpy()
        assert np.max(np.abs(rebuilt - ref)) <= 1e-12 * max(1.0, np.max(np.abs(ref)))


def test_fluxes_off_by_default(tmp_path):
    out = _export(_model(0), tmp_path)
    assert not (out / "knots" / "fluxes.csv").exists() and not (out / "continuous" / "fluxes.csv").exists()


def test_the_check_against_the_fits_solve(tmp_path):
    """The export compares its states with the fit's own solve at the fit's times; a mismatch stops it."""
    from phoskintime.networkmodel.sim.time_resolved import FIT_AGREEMENT_REL

    model = _model(0)
    t_fit = np.unique(np.concatenate([np.asarray(v) for v in OBS.values()]))
    model.fit_reference = (t_fit, _solve(model, t_fit))
    out = _export(model, tmp_path)
    chk = json.loads((out / "metadata.json").read_text())["fit_check"]
    assert chk["n_times"] == t_fit.size and chk["max_rel_diff"] <= FIT_AGREEMENT_REL and chk["within_bound"]
    model.fit_reference = (t_fit, _solve(model, t_fit) * 1.01)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        _export(model, tmp_path)


EXPORT_SCRIPT = r"""
import json, sys
from phoskintime.networkmodel.sim.time_resolved import export_time_resolved
out = export_time_resolved(sys.argv[1], export_fluxes=True)
print("TR=" + json.dumps({"out": str(out), **json.loads((out / "metadata.json").read_text())["fit_check"]}))
"""


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
@pytest.mark.parametrize("model", ["distributive", "combinatorial"])
def test_export_of_a_finished_run(tmp_path, model):
    """A finished synthetic run (tf_orphan_policy data_drive, the default) exports: the states agree with the fit's
    solve, the fluxes add up to dy/dt, the data drives of the driven TFs are exported."""
    import subprocess
    import sys

    from phoskintime.networkmodel.sim.time_resolved import dydt_from_fluxes
    from tests.synthetic_network import ROOT, run_networkmodel

    out, conf, rc = run_networkmodel(tmp_path / "run", model=model)
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    env = {**os.environ, "PHOSKINTIME_NETWORKMODEL_CONFIG": str(conf)}
    proc = subprocess.run([sys.executable, "-c", EXPORT_SCRIPT, str(out)], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=1800)
    assert proc.returncode == 0, proc.stderr[-4000:]
    res = json.loads(next(x for x in proc.stdout.splitlines() if x.startswith("TR="))[3:])
    assert res["n_times"] > 0 and res["max_rel_diff"] <= 1e-5, res
    tr = Path(res["out"])
    meta = json.loads((out / "metadata.json").read_text())
    driven = sorted((meta.get("regulators") or {}).get("data_driven") or [])
    if driven:
        dd = _csv(tr / "knots" / "tf_data_drive.csv")
        assert {d.replace("-", "_") for d in driven} <= set(dd.columns)
    st = _csv(tr / "continuous" / "states.csv")
    for set_name in ("knots", "continuous"):
        fx = _csv(tr / set_name / "fluxes.csv", keep_default_na=False)
        dy = _csv(tr / set_name / "dydt.csv")
        names = [c for c in st.columns if ":" in c]
        rebuilt = dydt_from_fluxes(names, fx, dy["time"].to_numpy())
        assert np.max(np.abs(rebuilt - dy[names].to_numpy())) <= 1e-10 * max(1.0, np.abs(dy[names].to_numpy()).max())


def test_cli_parser_and_runner_flags():
    from phoskintime.networkmodel.sim.time_resolved import build_parser

    a = build_parser().parse_args(["--run-dir", "x"])
    assert a.t_end is None and a.export_fluxes is False and a.out_dir is None
    import phoskintime.networkmodel.run.runner as runner

    src = Path(runner.__file__).read_text()
    assert '"--export-time-resolved"' in src and '"--export-fluxes"' in src


def test_reexport_clears_stale_files_and_records_tree_state(tmp_path):
    """Review m6/m5: an export into an existing folder leaves no stale files; metadata records commit_dirty, the
    sha256 of the run files it used and the check against the fit's solve."""
    out = _export(_model(0), tmp_path, export_fluxes=True)
    assert (out / "knots" / "fluxes.csv").exists()
    (out / "long.csv").write_text("stale")
    out = _export(_model(0), tmp_path)
    assert not (out / "knots" / "fluxes.csv").exists() and not (out / "continuous" / "fluxes.csv").exists()
    assert not (out / "long.csv").exists() or not (out / "long.parquet").exists()
    meta = json.loads((out / "metadata.json").read_text())
    assert "commit_dirty" in meta and "run_files_sha256" in meta and "fit_check" in meta
