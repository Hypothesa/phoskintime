"""Post-run analyses on one synthetic fit (tests.cov_analysis_helpers), called in-process: mechanistic insights,
temporal sensitivity, the experiment-design report with phoskintime.networkmodel.uncertainty.experiment_design and sensitivity_matrix."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests import cov_analysis_helpers as H


@pytest.fixture(scope="module")
def run():
    return H.synthetic_run()


@pytest.fixture(scope="module")
def problem():
    return H.synthetic_problem()


@pytest.fixture
def mode(run):
    with H.run_mode(run[0]) as P:
        yield P


def record(folder):
    return json.loads((Path(folder) / "record.json").read_text())


# ------------------------------------------------------------------------------------------------ mechanistic

def test_insights_command_reports_the_fitted_rates(tmp_path, run, problem, mode):
    from phoskintime.networkmodel.analysis import mechanistic_insights as mi

    out = tmp_path / "ins"
    mi.main(["--output-dir", str(run[0]), "--out", str(out)])
    assert record(out)["status"] == "ok"
    book = pd.read_excel(out / "Mechanistic_Discovery_Report.xlsx", sheet_name=None, index_col=0)
    assert list(book) == ["1_Refractory_Period", "2_Kinetic_Lag", "3_Saturation", "4_Feedback_Gain"]
    p = H.at_theta_hat(problem)
    idx = problem.sys.idx
    ref = book["1_Refractory_Period"].set_index("Protein")
    assert set(ref.index) == {"A", "B", "K1"}  # only proteins with sites
    i = idx.p2i["A"]
    s0 = int(idx.offset_s[i])
    reset = p["E_i"][i] + np.mean(p["Dp_i"][s0:s0 + 2]) + p["D_i"][i]
    assert ref.loc["A", "Signal_Reset"] == pytest.approx(reset, rel=1e-9)
    assert ref.loc["A", "Flash_Index"] == pytest.approx(reset / (p["D_i"][i] + 1e-9), rel=1e-6)
    sat = book["3_Saturation"].set_index("Protein")
    assert set(sat.index) == set(idx.proteins)
    assert np.allclose(sat["Saturation_Index"], sat["Transcription_Gain"] / (sat["Max_mRNA_FC"] + 1e-9))
    assert sat.loc["T1", "Transcription_Gain"] == pytest.approx(1.0, rel=1e-5)  # no TF input: basal synthesis


def test_a_feedback_loop_and_a_lag_are_found(tmp_path, problem, mode):
    from phoskintime.networkmodel.analysis import mechanistic_insights as mi

    H.at_theta_hat(problem)
    sys_, idx = problem.sys, problem.sys.idx
    # A -> K1 (a TF edge to a kinase that phosphorylates sites of A), edges that cannot form a loop
    df_tf = pd.DataFrame({"tf": ["A", "nobody", "T1", "A"], "target": ["K1", "K1", "K2", "B"]})
    mi.run_mechanistic_discovery(sys_, idx, df_tf, str(tmp_path))
    loops = pd.read_excel(tmp_path / "Mechanistic_Discovery_Report.xlsx", sheet_name="4_Feedback_Gain")
    i, k = idx.p2i["A"], idx.k2i["K1"]
    s0 = int(idx.offset_s[i])
    beta = sys_.W_global.toarray()[s0:s0 + 2, k].sum()
    alpha = sys_.tf_mat[idx.p2i["K1"], i] / max(sys_.tf_deg[idx.p2i["K1"]], 1e-12)
    assert list(loops["TF"]) == ["A"] and list(loops["Kinase"]) == ["K1"]
    assert loops["Signaling_Beta"][0] == pytest.approx(beta) and loops["TF_Weight"][0] == pytest.approx(alpha)
    assert loops["Loop_Gain"][0] == pytest.approx(alpha * beta)
    lag = pd.read_excel(tmp_path / "Mechanistic_Discovery_Report.xlsx", sheet_name="2_Kinetic_Lag")
    assert (lag["RNA_Peak"] > 1.1).all() and np.all(np.abs(lag["Lag_Minutes"]) <= 120)
    mi.run_mechanistic_discovery(sys_, idx, df_tf.iloc[:0], str(tmp_path))
    assert pd.read_excel(tmp_path / "Mechanistic_Discovery_Report.xlsx", sheet_name="4_Feedback_Gain").empty


def test_insights_command_refuses_missing_inputs_and_run_folders(tmp_path, run, capsys):
    from phoskintime.networkmodel.analysis import mechanistic_insights as mi

    with pytest.raises(SystemExit) as e:
        mi.main(["--output-dir", str(tmp_path)])
    assert e.value.code == 1
    with pytest.raises(SystemExit) as e:
        mi.main(["--output-dir", str(run[0]), "--out", str(run[0] / "elsewhere")])
    assert e.value.code == 2 and "finished run" in capsys.readouterr().err
    assert not (run[0] / "elsewhere").exists()


# ------------------------------------------------------------------------------------------------ temporal

def test_temporal_command(tmp_path, run, mode):
    from phoskintime.networkmodel.analysis import temporal_sensitivity as ts

    out = tmp_path / "gsa"
    assert ts.main(["--results-dir", str(run[0]), "--out", str(out), "--samples", "4"]) == 0
    assert record(out)["status"] == "ok" and (out / "model.xml").is_file()
    assert json.loads((out / "design.json").read_text())["method"] == "sobol"
    a = pd.read_csv(out / "gsa_A.csv")
    assert {"ck_K1", "ck_K2", "A_A", "B_T1", "tf_scale"} <= set(a["parameter"])
    assert not any(p.startswith("E_") for p in a["parameter"])
    assert set(a["time"]) == set(ts.TIME_GRID) and np.isfinite(a.loc[a["time"] > 0, "ST"]).all()
    assert "Temporal Sensitivity (ST) Drivers for A" in (out / "gsa_A.html").read_text()
    # T1 (V29: T2 left the example) is a TF without regulators or sites: only its own rates move its total amount
    t1 = pd.read_csv(out / "gsa_T1.csv")
    own = t1[t1["parameter"].isin(["A_T1", "B_T1", "C_T1", "D_T1"]) & (t1["time"] > 0)]
    others = t1[~t1["parameter"].isin(["A_T1", "B_T1", "C_T1", "D_T1"]) & (t1["time"] > 0)]
    assert own["ST"].max() > 0.05 and np.nanmax(np.abs(others["ST"])) < 1e-6


def test_temporal_skips_failed_and_missing_proteins(tmp_path, run, mode, monkeypatch):
    from phoskintime.networkmodel.analysis import temporal_sensitivity as ts

    table = pd.DataFrame({"time": [5.0], "parameter": ["ck_K1"], "ST": [0.5]})
    monkeypatch.setattr(ts, "run_gsa", lambda *a, **k: ({"A": table, "B": table}, {}, {"B": 3}))
    out = tmp_path / "gsa"
    assert ts.main(["--results-dir", str(run[0]), "--out", str(out), "--samples", "2"]) == 0
    assert (out / "gsa_A.csv").is_file() and not (out / "gsa_B.csv").exists()
    assert record(out)["result"]["failed_proteins"] == {"B": 3}


def test_temporal_does_not_analyse_a_constant_or_absent_protein(tmp_path, run, mode, monkeypatch):
    from phoskintime.networkmodel.analysis import temporal_sensitivity as ts

    constant = pd.DataFrame({"time": [0.0, 5.0], "parameter": ["ck_K1"] * 2, "ST": [np.nan, np.nan]})
    monkeypatch.setattr(ts, "run_gsa", lambda *a, **k: ({"A": constant}, {}, {"A": 0}))
    out = tmp_path / "gsa"
    assert ts.main(["--results-dir", str(run[0]), "--out", str(out), "--samples", "2"]) == 0
    assert not list(out.glob("gsa_*")) and record(out)["status"] == "ok"


def test_temporal_command_errors(tmp_path, run, capsys):
    from phoskintime.networkmodel.analysis import temporal_sensitivity as ts

    assert ts.main(["--results-dir", str(tmp_path / "none")]) == 1
    (tmp_path / "notrun").mkdir()
    assert ts.main(["--results-dir", str(tmp_path / "notrun"), "--out", str(tmp_path / "o")]) == 1
    rec = record(tmp_path / "o")
    assert rec["status"] == "failed" and "failed to rebuild" in rec["error"]
    with pytest.raises(SystemExit):
        ts.main(["--results-dir", str(run[0]), "--out", str(run[0] / "x")])
    assert "finished run" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ Fisher information

def test_sensitivity_matrix_and_observables(problem, mode):
    from phoskintime.networkmodel.uncertainty import sensitivity_matrix as SM

    H.at_theta_hat(problem)
    sigma = {"protein": 0.5, "mrna": 0.5, "phospho": 0.5}
    f, free, rows, table, log_model = SM.observable_function(problem)
    assert log_model and set(rows) == {t["modality"] for t in table} == set(sigma)
    y = f(problem.theta_hat, sigma)
    assert len(y) == len(table) and np.isfinite(y).all()
    assert np.allclose(f(problem.theta_hat, {m: 1.0 for m in sigma}), 0.5 * y)
    assert free[: problem.n_model].any() and not free[problem.n_model:].any()
    one = SM.sensitivity_matrix(problem, problem.theta_hat, sigma, modalities=["phospho"])
    assert one["S"].shape == (sum(t["modality"] == "phospho" for t in table), free.sum())
    assert {t["modality"] for t in one["table"]} == {"phospho"}
    assert np.allclose(one["y"], y[[t["modality"] == "phospho" for t in table]])
    assert np.allclose(one["phi"], np.log(mode.to_physical_np(problem.theta_hat))[free])
    # a directional difference of f agrees with S
    j = int(np.argmax(np.abs(one["S"]).max(axis=0)))
    k = np.flatnonzero(free)[j]
    raw = problem.theta_hat.copy()
    raw[k] = mode.to_raw_np(mode.to_physical_np(raw[k]) * np.exp(1e-3))
    fwd = (f(raw, sigma)[[t["modality"] == "phospho" for t in table]] - one["y"]) / 1e-3
    assert np.allclose(fwd, one["S"][:, j], rtol=2e-2, atol=1e-3)
    assert SM.observable_function(problem, modalities=[])[0](problem.theta_hat, sigma).size == 0
    H.at_theta_hat(problem)


def test_solve_under_the_steady_state_policy(problem, mode, monkeypatch):
    from phoskintime.networkmodel.uncertainty import sensitivity_matrix as SM
    from phoskintime.networkmodel.sim import simulate_sbml

    H.at_theta_hat(problem)
    monkeypatch.setattr(problem.sys, "ic_policy", "steady_state_all", raising=False)
    monkeypatch.setattr(simulate_sbml, "steady_state", lambda *a, **k: None)
    out = SM.solve(problem, problem.theta_hat, [0.0, 1.0])
    assert out.shape == (2, problem.sys.idx.state_dim) and np.isnan(out).all()
    rest = problem.sys.data_y0() * 1.5
    monkeypatch.setattr(simulate_sbml, "steady_state", lambda *a, **k: rest)
    assert np.allclose(SM.solve(problem, problem.theta_hat, [0.0, 1.0])[0], rest)


def test_design_rows_equal_the_fit_observables(problem, mode):
    from phoskintime.networkmodel.uncertainty import experiment_design as ED

    H.at_theta_hat(problem)
    grid = np.asarray(problem.solver_times, float)
    series = ED._series(problem)
    assert {m for m, *_ in series} == {"protein", "mrna", "phospho"} and series == sorted(series)
    auto = ED.design_times(problem)
    for name, times in (("D1", auto["D1"]), ("D2", auto["D2"]), ("D3", (0.0,))):
        rows, g, absolute = ED.extra_rows(problem, name)
        assert not absolute and {t for *_, t in rows} == set(times) and set(times) <= set(g) and set(grid) <= set(g)
    assert {m for m, *_ in ED.extra_rows(problem, "D1")[0]} == {"protein", "phospho"}
    assert {m for m, *_ in ED.extra_rows(problem, "D3")[0]} == {"mrna"}
    rows, g, absolute = ED.extra_rows(problem, "D4")
    assert absolute and np.array_equal(g, grid) and {m for m, *_ in rows} == {"protein", "mrna"}
    with pytest.raises(ValueError, match="D9"):
        ED.extra_rows(problem, "D9")
    # absolute levels are ln of the state values; fold changes at the baseline time are 0 on the log scale
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import solve

    i = problem.sys.idx.p2i["A"]
    o = int(problem.sys.idx.offset_y[i])
    t = float(rows[0][3])
    level = ED.design_rows_function(problem, [("mrna", i, -1, t)], grid, absolute=True)(problem.theta_hat)
    Y = solve(problem, problem.theta_hat, grid)
    assert level[0] == pytest.approx(np.log(Y[list(grid).index(t), o]), rel=1e-8)
    base_t = float((problem.sys.baseline_times or {}).get("protein", grid[0]))
    base_t = grid[np.argmin(np.abs(grid - base_t))]
    fc = ED.design_rows_function(problem, [("protein", i, -1, base_t)], grid)(problem.theta_hat)
    assert fc[0] == pytest.approx(0.0, abs=1e-8)


# a huge sd on purpose: exp(1.96 sd) overflows to inf, which labels the parameter as not identifiable (intended)
@pytest.mark.filterwarnings("ignore:overflow encountered in exp:RuntimeWarning")
def test_design_scores_skip_and_failure(problem, mode, monkeypatch):
    from phoskintime.networkmodel.uncertainty import experiment_design as ED

    H.at_theta_hat(problem)
    sigma = {"protein": 0.2, "mrna": 0.2, "phospho": 0.2}
    real = ED.extra_rows
    monkeypatch.setattr(ED, "extra_rows", lambda pr, d, times=None: ([], None, False) if d == "D3" else real(pr, d, times))
    res = ED.score_designs(problem, problem.theta_hat, sigma, designs=("D3", "D6", "D9"))
    assert res["D3"] == {"design": "D3", "skipped": "no rows"} and "D9" in res["D9"]["failed"]
    cur, d6 = res["current"], res["D6"]
    assert np.allclose(d6["singular_values"], np.sqrt(2) * np.array(cur["singular_values"]))
    assert d6["rank"] == cur["rank"] and np.allclose(d6["sd_ln"], np.array(cur["sd_ln"]) / np.sqrt(2),
                                                     rtol=1e-3) or cur["log_det_F"] == float("-inf")
    assert d6["design"].startswith("replicates")


def test_design_command_writes_the_report(tmp_path, run, mode):
    from phoskintime.networkmodel.analysis import design_report as dr

    H.at_theta_hat(H.synthetic_problem())
    refs = tmp_path / "profiles_out"
    (refs / run[0].name / "profiles").mkdir(parents=True)
    theta = np.load(run[0] / "model_spec" / "theta_hat.npy")
    (refs / run[0].name / "profiles" / "profile_reference.json").write_text(json.dumps({"theta_ref": theta.tolist()}))
    out = tmp_path / "design"
    broken = tmp_path / "broken"
    broken.mkdir()
    assert dr.main(["--runs", str(run[0]), str(broken), "--out", str(out), "--points", "0",
                    "--profiles-dir", str(refs)]) == 0
    res = json.loads((out / run[0].name / "experiment_design.json").read_text())
    assert set(res["points"]) == {"theta_hat", "reference"} and res["sigma_rule"].startswith("LK-1")
    hat, ref = res["points"]["theta_hat"], res["points"]["reference"]
    assert hat["current"]["singular_values"] == pytest.approx(ref["current"]["singular_values"], rel=1e-6)
    n = hat["current"]["n_params"]
    assert 0 < hat["D6"]["delta_log_det"] <= n * np.log(2) + 1e-8
    for d in ("D1", "D2", "D3", "D4", "D5"):
        assert hat[d]["delta_log_det"] >= -1e-8, d  # added rows never lose information
    assert hat["D5"]["design"].split(":")[0] in ("kinase inhibition c_k × 0.5", "knock-down A_i × 0.5")
    text = (out / "experiment_design_report.md").read_text()
    assert "## broken" in text and "failed:" in text and "| D6: replicates" in text
    runs = record(out)["result"]["runs"]
    assert runs[run[0].name]["status"] == "ok" and runs["broken"]["status"] == "failed"
    assert runs[run[0].name]["reference_file"].endswith("profile_reference.json")


def test_design_report_lines_and_reference_lookup(tmp_path):
    from phoskintime.networkmodel.analysis import design_report as dr

    res = {"sigma_rule": "r", "sigma": {}, "points": {"theta_hat": {"failed": "stiff"}}}
    assert dr.report_lines("n", res)[-2] == "θ̂: stiff"
    cur = {"rank": 1, "n_params": 2, "condition_number": 3.0, "two_sided": 0, "flat_dimension": 0, "near_null": []}
    res["points"]["theta_hat"] = {"current": cur, "D1": {"failed": "why"}, "D2": {"skipped": "no rows"}}
    lines = dr.report_lines("n", res)
    assert "- none" in lines and "| D1 | why | | | |" in lines and "| D2 | no rows | | | |" in lines
    assert "| D3 | — | | | |" in lines and "min 1, max 1" in lines[-2]
    assert dr.profile_reference_file(tmp_path) is None
    post = tmp_path / "analysis" / "profiles" / tmp_path.name / "profiles"
    post.mkdir(parents=True)
    (post / "profile_reference.json").write_text("{}")
    assert dr.profile_reference_file(tmp_path) == post / "profile_reference.json"
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles" / "profile_reference.json").write_text("{}")
    assert dr.profile_reference_file(tmp_path) == tmp_path / "profiles" / "profile_reference.json"
    assert dr.profile_reference_file(tmp_path, tmp_path / "other") is None


def test_legacy_noise_rule(problem):
    from phoskintime.networkmodel.analysis import design_report as dr
    from phoskintime.networkmodel.utils import n_eff_per_modality

    lam = {"protein": 2.0, "rna": 1.0, "phospho": 1.0}
    fake = type("P", (), {"sys": object(), "lambdas": lam, "loss_data": problem.loss_data,
                          "data_mode": problem.data_mode,
                          "terms": lambda self, t: {"breakdown": {"protein": 0.5, "mrna": 0.25, "phospho": 1.0}}})()
    sigma, rule = dr._noise(fake, [0.0])
    n = n_eff_per_modality(problem.loss_data, problem.data_mode, lam)
    f = 2.0 * 0.5 + 0.25 + 1.0
    assert rule.startswith("PROFILE_RULE")
    for m, lm in (("protein", 2.0), ("mrna", 1.0), ("phospho", 1.0)):
        assert sigma[m] == pytest.approx(np.sqrt(f * n[m] / (lm * sum(n.values()))))


def test_design_command_needs_an_output_folder_for_two_runs(tmp_path, capsys):
    from phoskintime.networkmodel.analysis import design_report as dr

    with pytest.raises(SystemExit):
        dr.main(["--runs", str(tmp_path), str(tmp_path / "b")])
    assert "--out" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ profiles helpers

def test_profile_helpers(tmp_path, run, capsys):
    from phoskintime.networkmodel.analysis import milestone_profiles as mp

    lo, hi = (np.load(run[0] / "model_spec" / f"{k}.npy") for k in ("lower", "upper"))
    assert mp.free_indices(run[0]) == list(np.flatnonzero(hi > lo))
    assert np.isnan(mp.fit_data_term(tmp_path)) and mp.read_refinement(tmp_path) is None
    assert mp.fit_data_term(run[0]) == json.loads((run[0] / "model_spec" / "fit.json").read_text())["data_term"]
    with pytest.raises(SystemExit):
        mp.main(["--runs", "a", "b"])
    assert "--out" in capsys.readouterr().err
