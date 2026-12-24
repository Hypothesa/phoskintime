"""phoskintime.networkmodel.run.export, SteadyStateAnalysis and sensitivity on one synthetic fit (tests.cov_analysis_helpers)."""
from __future__ import annotations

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
def fitted(problem):
    """(System at θ̂, index, physical parameters)."""
    params = H.at_theta_hat(problem)
    yield problem.sys, problem.sys.idx, params
    H.at_theta_hat(problem)


@pytest.fixture
def frames(problem, fitted):
    """(observed protein, rna, phospho) and the predictions at θ̂ at the observed times."""
    from phoskintime.networkmodel.sim.trajectory import simulate_and_measure

    sys_, idx, _ = fitted
    net = problem.net
    obs = (net.df_prot, net.df_rna, net.df_pho)
    pred = simulate_and_measure(sys_, idx, *[np.unique(d["time"]) for d in obs])
    return obs, pred


def png(path):
    assert path.read_bytes()[:4] == b"\x89PNG", path


# ------------------------------------------------------------------------------------------------ export

def test_exported_tables_hold_the_system_parameters(tmp_path, fitted, frames):
    from phoskintime.networkmodel.run.export import export_results

    sys_, idx, _ = fitted
    obs, pred = frames
    status = pd.DataFrame({"parameter": ["A_i[A]", "tf_scale", "c_k[K2]", "Dp_i[A_S_2]"],
                           "label": ["flat", "upper", "fixed", "lower"], "is_estimate": [False, False, False, False]})
    export_results(sys_, idx, *obs, *pred, str(tmp_path), param_status=status)
    traj = pd.read_csv(tmp_path / "model_trajectories.csv")
    assert set(traj["type"]) == {"Protein", "RNA", "Phosphorylation"}
    for typ, o, p in zip(("Protein", "RNA", "Phosphorylation"), obs, pred):
        t = traj[traj["type"] == typ]
        assert t["fc_obs"].notna().sum() == len(o) and t["fc_pred"].notna().sum() == len(p)
        assert t["psite"].notna().all() == (typ == "Phosphorylation")
    genes = pd.read_csv(tmp_path / "model_parameters_genes.csv").set_index("Protein_Gene")
    assert list(genes.index) == list(idx.proteins)
    assert np.allclose(genes["Synthesis_A"], sys_.A_i) and np.allclose(genes["De-Phosphorylation_E"], sys_.E_i)
    s0 = int(idx.offset_s[0])
    assert genes.loc["A", "Phospho_Degradation_Dp_mean"] == pytest.approx(np.mean(sys_.Dp_i[s0:s0 + 2]))
    assert np.isnan(genes.loc["T1", "Phospho_Degradation_Dp_max"])
    assert genes.loc["A", "Not_point_estimates"] == "Synthesis_A: flat; Global_TF_Scale: upper; Dp_i[A_S_2]: lower"
    sites = pd.read_csv(tmp_path / "model_parameters_genes_psites.csv")
    a2 = sites[(sites.Protein_Gene == "A") & (sites.psite == "S_2")].iloc[0]
    assert a2.Phospho_Degradation_Dp == pytest.approx(sys_.Dp_i[s0 + list(idx.sites[0]).index("S_2")])
    assert a2.Dp_status == "lower"
    assert sites[sites.Protein_Gene == "T1"]["psite"].isna().all()
    kin = pd.read_csv(tmp_path / "model_parameters_kinases.csv").set_index("Kinase")
    assert np.allclose(kin["Activity_Scale_ck"], sys_.c_k) and kin.loc["K2", "Status"] == "fixed"


def test_annotation_without_a_site_map_matches_by_prefix(tmp_path):
    from phoskintime.networkmodel.run.export import annotate_parameter_tables

    pd.DataFrame({"Protein_Gene": ["A"], "Synthesis_A": [1.0], "Other": [0]}).to_csv(
        tmp_path / "model_parameters_genes.csv", index=False)
    annotate_parameter_tables(str(tmp_path), pd.DataFrame({"parameter": ["Dp_i[A_S_1]", "A_i[A]"],
                                                           "label": ["flat", "ok"]}))
    out = pd.read_csv(tmp_path / "model_parameters_genes.csv")
    assert out["Not_point_estimates"][0] == "Synthesis_A: ok; Dp_i[A_S_1]: flat"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model_parameters_genes.csv", "parameter_status.csv"]


def test_standardized_fold_change_columns():
    from phoskintime.networkmodel.run.export import _standardize_merged_fc as f

    ready = pd.DataFrame({"fc_obs": [1], "fc_pred": [2]})
    assert f(ready) is ready
    for cols in (("fc_obs", "pred_fc"), ("fc", "pred_fc"), ("fc", "fc_pred"), ("pred_fc_obs", "pred_fc_pred"),
                 ("meas_fc_obs", "meas_fc_pred")):
        out = f(pd.DataFrame([[1, 2]], columns=list(cols)))
        assert (out["fc_obs"][0], out["fc_pred"][0]) == (1, 2), cols
    with pytest.raises(KeyError, match="Could not infer"):
        f(pd.DataFrame({"a": [1]}))


def test_goodness_of_fit_plots(tmp_path, frames):
    from phoskintime.networkmodel.run.export import plot_goodness_of_fit

    obs, pred = frames
    plot_goodness_of_fit(obs[0], pred[0], obs[1], pred[1], obs[2], pred[2], str(tmp_path), file_prefix="x_")
    for name in ("", "_Protein", "_RNA", "_Phosphorylation"):
        png(tmp_path / f"x_goodness_of_fit{name}.png")
    # a perfect fit (zero residual spread) and a modality without data
    perfect = pd.DataFrame({"protein": list("ABCDEFGHIJKL"), "time": 0.0, "fc": np.linspace(1, 2, 12)})
    empty = perfect.iloc[:0]
    pho = pd.DataFrame(columns=["protein", "psite", "time", "fc"]).astype({"time": float, "fc": float})
    plot_goodness_of_fit(perfect, perfect.rename(columns={"fc": "pred_fc"}), empty,
                         empty.rename(columns={"fc": "pred_fc"}), pho, pho.rename(columns={"fc": "pred_fc"}),
                         str(tmp_path / "p"))
    assert sorted(p.name for p in (tmp_path / "p").iterdir()) == ["goodness_of_fit.png",
                                                                  "goodness_of_fit_Protein.png"]
    # many points of which a few are far outside the band (labelled), with a nearly constant bulk
    n = 40
    o = pd.DataFrame({"protein": [f"g{i}" for i in range(n)], "time": 0.0, "fc": np.linspace(1, 2, n)})
    p = o.rename(columns={"fc": "pred_fc"}).copy()
    p.loc[:5, "pred_fc"] += 3.0
    plot_goodness_of_fit(o, p, empty, empty.rename(columns={"fc": "pred_fc"}), pho,
                         pho.rename(columns={"fc": "pred_fc"}), str(tmp_path / "q"))
    png(tmp_path / "q" / "goodness_of_fit.png")


@pytest.mark.parametrize("mode", ["per_psite", "mean"])




def expected_S(sys_, idx):
    return sys_.W_global.toarray() @ (np.asarray(sys_.kin_Kmat) * np.asarray(sys_.c_k)[:, None])


def test_exported_rates_are_W_times_the_scaled_drive(tmp_path, fitted):
    from phoskintime.networkmodel.run.export import export_S_rates, plot_s_rates_report

    sys_, idx, _ = fitted
    want = expected_S(sys_, idx)
    long = export_S_rates(sys_, idx, str(tmp_path))
    assert len(long) == want.size and np.allclose(long["S"], want.ravel())
    assert list(long[["protein", "psite"]].drop_duplicates().itertuples(index=False, name=None)) == [
        (p, s) for p, ss in zip(idx.proteins, idx.sites) for s in ss]
    wide = export_S_rates(sys_, idx, str(tmp_path), filename="w.csv", long=False)
    assert np.allclose(wide.iloc[:, 2:].to_numpy(), want) and wide.columns[2] == "S_t0"
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "S_rates_picked.csv"), long, check_dtype=False)
    pdf = plot_s_rates_report(tmp_path / "S_rates_picked.csv", tmp_path / "r" / "a.pdf", max_sites_per_page=1,
                              ncols=2, normalize_per_site=True, dpi=40)
    assert pdf.read_bytes()[:4] == b"%PDF"
    plain = plot_s_rates_report(tmp_path / "S_rates_picked.csv", tmp_path / "b.pdf", log_x=False,
                                top_k_sites_per_protein=None, heatmap_per_protein=False, heatmap_cap_sites=None,
                                agg_duplicates="", dpi=40)
    assert plain.read_bytes()[:4] == b"%PDF"


def test_rate_report_of_single_time_rows_and_missing_columns(tmp_path):
    from phoskintime.networkmodel.run.export import plot_s_rates_report

    pd.DataFrame({"protein": ["A", "B"], "psite": ["S", "T"], "time": [1.0, 1.0], "S": [0.0, 2.0]}
                 ).to_csv(tmp_path / "s.csv", index=False)
    out = plot_s_rates_report(tmp_path / "s.csv", tmp_path / "s.pdf", normalize_per_site=True, dpi=30)
    assert out.read_bytes()[:4] == b"%PDF"
    pd.DataFrame({"protein": ["A"]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        plot_s_rates_report(tmp_path / "bad.csv", tmp_path / "x.pdf")


def test_rate_export_reads_the_models_site_drives(tmp_path, fitted):
    """S_rates_picked.csv: the SBML model's site-drive rules at the knots equal W · (c_k · K) (every family; the
    combinatorial family had its own numba path before mechanism v2, step 2)."""
    from phoskintime.networkmodel.run import export as E

    sys_, idx, _ = fitted
    out = E.export_S_rates(sys_, idx, str(tmp_path))
    assert np.allclose(out["S"], expected_S(sys_, idx).ravel(), rtol=1e-12, atol=1e-14)


def test_rate_export_refuses_an_index_of_another_system(tmp_path, fitted):
    from phoskintime.networkmodel.run.export import export_S_rates

    sys_, idx, _ = fitted
    other = type("I", (), {"proteins": ["NOT_A_GENE"], "sites": [["S_1"]]})()
    with pytest.raises(RuntimeError, match="no site drive"):
        export_S_rates(sys_, other, str(tmp_path))


def test_dense_diagnostics_and_kinase_activities(tmp_path, fitted):
    from phoskintime.networkmodel.run.export import export_dense_diagnostics, export_kinase_activities

    sys_, idx, _ = fitted
    export_dense_diagnostics(sys_, idx, str(tmp_path), n_points=11)
    drive = pd.read_csv(tmp_path / "diagnostics" / "dense_kinase_drive.csv")
    assert list(drive.columns) == ["time", *idx.kinases] and set(sys_.kin.grid) <= set(drive["time"])
    last = drive.iloc[-1]
    assert np.allclose(last[list(idx.kinases)], sys_.kin.Kmat[:, -1] * sys_.c_k)
    tr = pd.read_csv(tmp_path / "diagnostics" / "dense_trajectories.csv")
    assert tr.shape[1] == 1 + idx.state_dim and len(tr) == len(drive)
    assert np.allclose(tr.iloc[0, 1:].to_numpy(float), sys_.y0(), rtol=1e-8, atol=1e-10)

    export_kinase_activities(sys_, idx, str(tmp_path), t_max=2 * sys_.kin.grid[-1], n_points=7)
    act = pd.read_csv(tmp_path / "kinase_activities_dynamic.csv")
    assert len(act) == 7 and act["time"].iloc[-1] == 2 * sys_.kin.grid[-1]
    assert np.allclose(act.iloc[0, 1:], sys_.kin.Kmat[:, 0] * sys_.c_k)
    png(tmp_path / "kinase_activities_plot.png")
    export_kinase_activities(sys_, idx, str(tmp_path), n_points=3)
    assert pd.read_csv(tmp_path / "kinase_activities_dynamic.csv")["time"].iloc[-1] == sys_.kin.grid[-1]


def test_residuals(tmp_path, fitted, frames):
    from phoskintime.networkmodel.run.export import export_residuals

    sys_, idx, _ = fitted
    obs, pred = frames
    export_residuals(sys_, idx, *obs, str(tmp_path))
    res = pd.read_csv(tmp_path / "residuals_table.csv")
    assert len(res) == sum(map(len, obs))
    assert np.allclose(res["residual"], res["pred_fc"] - res["fc"])
    png(tmp_path / "residuals_analysis.png")
    export_residuals(sys_, idx, obs[0], obs[1], obs[2].iloc[:0], str(tmp_path / "."))
    assert len(pd.read_csv(tmp_path / "residuals_table.csv")) == len(obs[0]) + len(obs[1])


# ------------------------------------------------------------------------------------------------ steady state

def test_steady_state_simulation_and_reports(tmp_path, fitted):
    from phoskintime.networkmodel.uncertainty import steady_state_analysis as SSA
    from phoskintime.networkmodel.sim.trajectory import rhs_value

    sys_, idx, _ = fitted
    t, Y = SSA.simulate_until_steady(sys_, t_max=500.0, n_points=40)
    assert t[0] == 0 and t[-1] == pytest.approx(500) and len(t) == 40 and Y.shape == (40, idx.state_dim)
    assert np.allclose(Y[0], sys_.y0(), rtol=1e-8, atol=1e-10)
    rep = SSA.steady_state_tail_report(Y, idx, window=3, tol=np.inf)
    assert [r["protein"] for r in rep] == list(idx.proteins) and all(r["reached"] for r in rep)
    o = int(idx.offset_y[0])
    assert rep[0]["final_total_protein"] == pytest.approx(Y[-1, o + 1: o + 4].sum())
    flat = SSA.steady_state_tail_report(np.tile(Y[-1], (5, 1)), idx, window=100, tol=1e-12)
    assert all(r["reached"] and r["rel_tail_change"] == 0 for r in flat)

    SSA.plot_steady_state_all(t, Y, sys_, idx, str(tmp_path))
    d = tmp_path / "steady_state_summary"
    summary = pd.read_csv(d / "steady_state_protein_summary.csv").set_index("protein")
    assert summary.loc["A", "P_total_ss"] == pytest.approx(rep[0]["final_total_protein"])
    assert summary.loc["T1", "phos_fraction"] == 0 and (summary["time"] == t[-1]).all()
    # the method of this steady state (KNOWN_ISSUES V57): a column and the record beside the summary
    assert (summary["method"] == "simulation").all()
    import json

    rec = json.loads((d / "steady_state_method.json").read_text())
    assert rec["method_label"] == "simulation, fixed horizon of 500 min (the fitted drive)"
    assert rec["time_reached"] == pytest.approx(500) and rec["wall_time_s"] > 0 and rec["tolerance"] == 1e-8
    assert rec["max_abs_rate"] == pytest.approx(float(np.max(np.abs(rhs_value(sys_, float(t[-1]), Y[-1])))))
    assert rec["converged"] == (rec["max_abs_rate"] <= 1e-8)
    dy = pd.read_csv(d / "steady_state_top_dy.csv")
    assert len(dy) == idx.state_dim and np.all(np.diff(dy["abs_dy"]) <= 0)
    assert np.allclose(dy.sort_values("state_index")["dy"], rhs_value(sys_, float(t[-1]), Y[-1]))
    Kt = np.asarray(sys_.kin.eval(float(t[-1]))) * sys_.c_k
    W = sys_.W_global.toarray()
    S_all = pd.read_csv(d / "steady_state_S_all.csv")["S_all"]
    assert np.allclose(S_all, W @ Kt)
    drive = pd.read_csv(d / "steady_state_kinase_drive.csv").set_index("kinase")
    assert np.allclose(drive.loc[list(idx.kinases), "phospho_drive_sum"], (W * Kt).sum(axis=0))
    dom = pd.read_csv(d / "steady_state_dominant_kinase_per_site.csv")
    for row in dom.itertuples():
        i = [f"{p}_{s}" for p, ss in zip(idx.proteins, idx.sites) for s in ss].index(row.site)
        assert row.dominant_contrib == pytest.approx((W[i] * Kt).max())
        assert row.dominant_kinase == idx.kinases[int(np.argmax(W[i] * Kt))]
    counts = pd.read_csv(d / "steady_state_dominant_kinase_counts.csv")
    assert counts["n_sites_dominated"].sum() == len(dom)
    png(d / "steady_state_kinase_Kt_vs_drive.png")
    assert (d / "steady_state_labels_top_mismatch.csv").is_file()


def test_steady_state_plots_pad_unlabelled_rows(tmp_path, fitted):
    from phoskintime.networkmodel.uncertainty import steady_state_analysis as SSA

    sys_, idx, _ = fitted
    # an index that names fewer sites than W has rows: the others get generic labels; short times: linear axis
    names = list(idx.sites[0])[:1]
    short = type("I", (), {"proteins": idx.proteins[:1], "sites": [names], "kinases": idx.kinases,
                           "offset_y": idx.offset_y, "n_sites": np.array([len(names)])})()
    t = np.array([0.0, 1.0])
    SSA.plot_steady_state_all(t, np.tile(sys_.y0(), (2, 1)), sys_, short, str(tmp_path))
    dom = pd.read_csv(tmp_path / "steady_state_summary" / "steady_state_dominant_kinase_per_site.csv")
    assert "site_1" in set(dom["site"])


# ------------------------------------------------------------------------------------------------ Morris

def test_one_perturbation_worker(fitted):
    from phoskintime.networkmodel.uncertainty import sensitivity as S

    sys_, idx, params = fitted
    shapes = S._infer_original_shapes(params)
    vec = np.concatenate([np.ravel(np.asarray(params[k], float)) for k in shapes])
    task = S._make_task(3, vec, shapes, sys_, idx, "l2_norm", keep_trajectory=True)
    i, y, p, r, ph = S._worker_simulation(task)
    assert i == 3 and y == pytest.approx(S._compute_scalar_metric(p, r, ph, "l2_norm"))
    assert {"protein", "psite", "time", "pred_fc"} == set(ph.columns)
    assert S._worker_simulation((*task[:-1], False))[2:] == (None, None, None)


def test_a_non_finite_metric_aborts_the_worker(fitted, monkeypatch):
    from phoskintime.networkmodel.uncertainty import sensitivity as S

    sys_, idx, params = fitted
    shapes = S._infer_original_shapes(params)
    vec = np.concatenate([np.ravel(np.asarray(params[k], float)) for k in shapes])
    monkeypatch.setattr(S, "_compute_scalar_metric", lambda *a: np.nan)
    with pytest.raises(FloatingPointError, match="sample 0"):
        S._worker_simulation(S._make_task(0, vec, shapes, sys_, idx, "mean"))


@pytest.fixture
def morris(monkeypatch):
    from phoskintime.networkmodel.uncertainty import sensitivity as S

    # af79066 moved the Morris samples from a process per sample to a thread pool
    monkeypatch.setattr(S, "ThreadPoolExecutor", H.SyncExecutor)
    # the settings come from the System's config (#115): a small design through run.config.of
    small = {"SENSITIVITY_TRAJECTORIES": 2, "SENSITIVITY_TOP_CURVES": 3}
    real_of = S._run_config.of

    class _Small:
        def __init__(self, rc):
            self._rc = rc

        def __getattr__(self, name):
            return small[name] if name in small else getattr(self._rc, name)

    monkeypatch.setattr(S._run_config, "of", lambda obj=None: _Small(real_of(obj)))
    return S


@pytest.mark.parametrize("cpus", [4, 16])
def test_morris_analysis_of_the_fit(tmp_path, fitted, morris, monkeypatch, cpus):
    sys_, idx, params = fitted
    monkeypatch.setattr(morris.os, "cpu_count", lambda: cpus)
    df = morris.run_sensitivity_analysis(sys_, idx, params, tmp_path, metric="l2_norm", seed=1)
    n = sum(np.size(v) for v in params.values())
    resp = pd.read_csv(tmp_path / "sensitivity_model_responses.csv")
    assert len(resp) == 2 * (n + 1) and np.isfinite(resp["response"]).all()
    assert len(df) == n and {"tf_scale", "c_k_0", "c_k_1"} <= set(df["Parameter"]) and np.all(np.diff(df["mu_star"]) <= 0)
    assert np.all(df["mu_star"] >= np.abs(df["mu"]) - 1e-12)
    top = pd.read_csv(tmp_path / "sensitivity_trajectories.csv")
    assert np.allclose(top["y_val"], np.sort(resp["response"])[::-1][:3])
    bounds = pd.read_csv(tmp_path / "sensitivity_parameter_bounds.csv").set_index("Parameter")
    assert bool(bounds.loc["tf_scale", "nonnegative_constrained"])
    assert not bounds.loc["c_k_0", "nonnegative_constrained"]
    png(tmp_path / "sensitivity_mu_star.png")
    assert list((tmp_path / "sensitivity_perturbations").glob("cloud_*.png"))


@pytest.mark.parametrize("fault", ["raises", "nan"])
def test_morris_aborts_when_a_sample_fails(tmp_path, fitted, morris, monkeypatch, fault):
    sys_, idx, params = fitted

    def worker(task):
        if task[0] == 1:
            if fault == "raises":
                raise ArithmeticError("boom")
            return 1, np.nan, None, None, None
        return task[0], 1.0, None, None, None

    monkeypatch.setattr(morris, "_worker_simulation", worker)
    match = "1 simulations failed" if fault == "raises" else "non-finite responses"
    with pytest.raises(RuntimeError, match=match):
        morris.run_sensitivity_analysis(sys_, idx, {"tf_scale": 1.0}, tmp_path)
    assert (tmp_path / "sensitivity_model_responses.csv").is_file()
    assert (tmp_path / "sensitivity_failed_simulations.csv").is_file() == (fault == "raises")
    assert not (tmp_path / "sensitivity_indices.csv").exists()
