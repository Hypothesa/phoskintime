"""R7 (PHASE_FINAL_ADD4): the temporal sensitivity analysis in sbmlsim. Unit: the Sobol indices of the synthetic
SBML model. Gated (PHOSKINTIME_E2E=1): parity with the former implementation (SALib's Saltelli sample and Sobol
estimator on PhosKinTime's own simulation of the fitted System) on synthetic runs of models 0, 1, 2 and 4, and the
command on a run."""
import os
from pathlib import Path

import numpy as np
import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.analysis import temporal_sensitivity as ts
from phoskintime.networkmodel.exchange import sbml_model as sm
from tests.test_export_petab import Sys

#: |ST(sbmlsim) - ST(SALib)| allowed at every time > 0, parameter and protein (stated in the module docstring)
TOLERANCE = 0.02
#: relative spread of an output over the samples below which it does not respond to the varied parameters
VARIES = 1e-5


def test_sobol_indices_of_every_protein(tmp_path):
    s = Sys(0)
    plan = ex.make_plan(s, s.p, model_code=0)
    xml = tmp_path / "m.xml"
    sm.write_sbml(plan, s, xml)
    params = ["ck_EGFR", "ck_MAPK1", "A_EGFR", "D_EGFR"]
    tables, design, failed = ts.run_gsa(xml, params, ["EGFR", "MAPK1"], n_samples=16)
    assert design["method"] == "sobol" and failed == {"EGFR": 0, "MAPK1": 0}
    for p in ("EGFR", "MAPK1"):
        t = tables[p]
        assert set(t["parameter"]) == set(params) and set(t["time"]) == set(ts.TIME_GRID)
        assert t.loc[t["time"] == 0.0, "ST"].isna().all()  # the initial state does not vary
        assert np.isfinite(t.loc[t["time"] > 0, "ST"]).all()
    assert ts.protein_forms(xml, "EGFR") == ["P_EGFR", "X_EGFR_T_693", "X_EGFR_Y_1172"]


def test_samples_must_be_a_power_of_two():
    with pytest.raises(SystemExit):
        ts.main(["--results-dir", ".", "--samples", "100"])


def _salib_reference(out, n):
    """The former implementation: SALib's Saltelli sample of ck_<kinase> and the TFs' E_i (0.5-1.5 x fitted) and
    SALib's Sobol estimator on PhosKinTime's own simulation (phoskintime.networkmodel.sim.trajectory.simulate_and_measure)."""
    from SALib.analyze import sobol
    from SALib.sample import saltelli

    from phoskintime.networkmodel.fit.posterior_objective import load_run_system
    from phoskintime.networkmodel.sim.trajectory import simulate_and_measure

    net = load_run_system(out)
    sys_, idx, df_tf = net.sys, net.idx, net.df_tf_model
    names, bounds = [], []
    for k in idx.kinases:
        v = sys_.c_k[idx.k2i[k]]
        names.append(f"ck_{k}")
        bounds.append([0.5 * v, 1.5 * v])
    for p in idx.proteins:
        if df_tf is not None and p in set(df_tf["tf"]):
            v = sys_.E_i[idx.p2i[p]]
            names.append(f"E_{p}")
            bounds.append([0.5 * v, 1.5 * v])
    problem = {"num_vars": len(names), "names": names, "bounds": bounds}
    X = saltelli.sample(problem, n, calc_second_order=False)
    base_ck, base_E = np.array(sys_.c_k), np.array(sys_.E_i)
    out_rows = {p: [] for p in map(str, idx.proteins)}
    for x in X:
        ck, E = base_ck.copy(), base_E.copy()
        for val, name in zip(x, names):
            if name.startswith("ck_"):
                ck[idx.k2i[name[3:]]] = val
            else:
                E[idx.p2i[name[2:]]] = val
        sys_.update(c_k=ck, E_i=E, A_i=sys_.A_i, B_i=sys_.B_i, C_i=sys_.C_i, D_i=sys_.D_i, Dp_i=sys_.Dp_i,
                    tf_scale=sys_.tf_scale)
        dfp, _, _ = simulate_and_measure(sys_, idx, list(ts.TIME_GRID), [], [])
        for p in out_rows:
            out_rows[p].append(dfp[dfp["protein"] == p].sort_values("time")["pred_fc"].to_numpy())
    st = {}
    for p, rows in out_rows.items():
        Y = np.asarray(rows)
        # an output the varied parameters do not move (relative spread at integration noise, e.g. a protein without
        # sites under data_drive) has no sensitivity: SALib's indices of it are noise, sbmlsim reports none
        st[p] = {t: dict(zip(names, sobol.analyze(problem, Y[:, k], calc_second_order=False)["ST"]))
                 for k, t in enumerate(ts.TIME_GRID) if t > 0 and np.ptp(Y[:, k]) > VARIES * abs(Y[:, k].mean())}
    return names, st


def _parity(out, n: int = 512) -> dict:
    """Both implementations on a finished run (in a process whose configuration is the run's): the largest
    |ΔST| over proteins, times > 0 and parameters, and whether the most influential parameter agrees everywhere."""
    from phoskintime.networkmodel.exchange.sbml import fitted_plan

    names, ref = _salib_reference(out, n)
    plan, start, _f, _problem = fitted_plan(out)
    xml = Path(out) / "r7_parity_model.xml"
    sm.write_sbml(plan, start, xml)
    tables, _d, failed = ts.run_gsa(xml, names, list(ref), n_samples=n)
    worst, top_same = 0.0, True
    for p in ref:
        t = tables[p].set_index(["time", "parameter"])["ST"]
        for time, sts in ref[p].items():
            got = {name: float(t.loc[(time, name)]) for name in names}
            worst = max(worst, max(abs(got[k] - sts[k]) for k in names))
            top_same &= max(got, key=got.get) == max(sts, key=sts.get)
    return {"worst": worst, "top_same": bool(top_same), "failed": int(sum(failed.values()))}


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
@pytest.mark.parametrize("model", ["distributive", "sequential", "combinatorial", "saturation"])
def test_parity_with_the_former_salib_implementation(tmp_path, model):
    import json
    import subprocess
    import sys

    from tests.synthetic_network import run_networkmodel

    out, conf, rc = run_networkmodel(tmp_path / "run", model=model)
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    # phoskintime.networkmodel.run.config reads the configuration once per process: compare in a process of the run's configuration
    code = ("import json; from tests.test_temporal_sensitivity import _parity; "
            f"print('R7=' + json.dumps(_parity({str(out)!r})))")
    env = {**os.environ, "PHOSKINTIME_NETWORKMODEL_CONFIG": str(conf)}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=1800,
                          cwd=Path(__file__).resolve().parents[1])
    assert proc.returncode == 0, proc.stderr[-4000:]
    res = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("R7="))[3:])
    assert res["failed"] == 0 and res["top_same"], res
    assert res["worst"] <= TOLERANCE, res


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
def test_the_command_writes_tables_and_heatmaps(tmp_path):
    import pandas as pd

    from tests.synthetic_network import run_networkmodel

    out, _conf, rc = run_networkmodel(tmp_path / "run")
    assert rc == 0
    assert ts.main(["--results-dir", str(out), "--samples", "16"]) == 0
    gsa = out / "analysis" / "temporal"  # D2 P6: not in the run's own files
    tables = sorted(gsa.glob("gsa_*.csv"))
    assert tables and len(tables) == len(list(gsa.glob("gsa_*.html")))
    t = pd.read_csv(tables[0])
    assert {"time", "parameter", "S1", "S1_conf", "ST", "ST_conf"} <= set(t.columns)
    assert not t["parameter"].str.startswith("E_").any()  # E is not varied as a TF efficacy (N8, A5)
