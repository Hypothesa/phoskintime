"""phoskintime.networkmodel.insights (topology, parameter and trajectory reports) and the pure parts of
phoskintime.networkmodel.uncertainty.sensitivity and phoskintime.networkmodel.uncertainty.sensitivity_matrix, on a hand-made network."""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from phoskintime.networkmodel import insights as I
from phoskintime.networkmodel.uncertainty import sensitivity as S
from phoskintime.networkmodel.uncertainty import sensitivity_matrix as SM


class Idx:
    proteins = ["A", "B", "C"]
    kinases = ["K1", "K2"]
    sites = [["S_1", "S_2"], ["Y_3"], []]
    n_sites = np.array([2, 1, 0])
    offset_y = np.array([0, 4, 7])
    offset_s = np.array([0, 2, 3])
    N, total_sites, state_dim = 3, 3, 9
    p2i = {"A": 0, "B": 1, "C": 2}

    def block(self, i):
        ends = [4, 7, 9]
        return slice(int(self.offset_y[i]), ends[i])


W = sparse.csr_matrix(np.array([[1.0, 0], [2.0, 0], [0, 0]]))  # Y_3 has no kinase, K2 no site
TF = sparse.csr_matrix(np.array([[0, 0, 0], [1.0, 0, 0], [1.0, 0, 0]]))


def test_network_diagnostics(tmp_path, caplog):
    logger = logging.getLogger("cov.insights")
    kin = type("K", (), {"grid": [0.0, 1.0], "Kmat": np.array([[1.0, 3.0], [np.nan, np.nan]])})()
    pho = pd.DataFrame({"protein": ["A"], "psite": ["S_2"]})
    with caplog.at_level(logging.INFO, "cov.insights"):
        s = I.run_network_diagnostics(idx=Idx(), W_global=W, tf_mat=TF, kin_input=kin, df_pho=pho,
                                      df_prot=pd.DataFrame({"protein": ["B"]}),
                                      df_tf=pd.DataFrame({"tf": ["A", "A", "X"], "target": ["B", "C", "A"]}),
                                      output_dir=tmp_path, logger=logger)
    assert (s["n_proteins"], s["n_kinases"], s["n_sites"], s["w_global_nnz"], s["tf_nnz"]) == (3, 2, 3, 2, 2)
    assert s["n_sites_without_upstream_kinase"] == 1 and s["n_kinases_without_downstream_site"] == 1
    assert s["n_unobserved_model_proteins"] == 1
    assert "1 modeled sites have zero upstream kinases" in caplog.text and "not directly observed" in caplog.text
    sites = pd.read_csv(s["paths"]["site_topology"])
    assert list(sites.n_upstream_kinases) == [1, 1, 0] and list(sites.observed_phosphosite) == [False, True, False]
    prot = pd.read_csv(s["paths"]["protein_observability"]).set_index("protein")
    assert list(prot.tf_in_degree) == [0, 1, 1] and list(prot.tf_out_degree) == [2, 0, 0]
    assert list(prot.observed_any) == [True, True, False] and list(prot.weak_flag) == [False, True, True]
    k = pd.read_csv(s["paths"]["kinase_support"]).set_index("kinase")
    assert k.loc["K1", "input_dynamic_range"] == 2.0 and not k.loc["K2", "has_input_trajectory"]
    assert bool(k.loc["K2", "weak_flag"])
    tf = pd.read_csv(s["paths"]["tf_support"]).set_index("node")
    assert tf.loc["A", "n_targets"] == 2 and tf.loc["A", "n_regulators"] == 1 and not tf.loc["X", "in_idx"]
    saved = json.loads(open(s["paths"]["summary"]).read())
    assert saved["time_grid_kinase"] == [0.0, 1.0] and saved["w_global_shape"] == [3, 2]
    assert (tmp_path / "insights" / "network" / "site_indegree_hist.png").is_file()


def test_network_diagnostics_without_optional_inputs(tmp_path):
    s = I.run_network_diagnostics(idx=Idx(), W_global=W.tocsc(), output_dir=tmp_path, report_subdir="r")
    assert s["tf_shape"] == [0, 0] and s["tf_nnz"] == 0 and s["n_unobserved_model_proteins"] == 3
    assert (tmp_path / "r" / "network" / "tf_support.csv").is_file()


def test_parameter_names_and_labels():
    slices = {"A_i": slice(0, 3), "c_k": slice(3, 5), "tf_scale": slice(5, 6), "Dp_i": slice(6, 9),
              "extra": slice(9, 11)}
    assert I.build_parameter_names(Idx(), slices) == [
        "A_i[A]", "A_i[B]", "A_i[C]", "c_k[K1]", "c_k[K2]", "tf_scale", "Dp_i[A_S_1]", "Dp_i[A_S_2]", "Dp_i[B_Y_3]",
        "extra[0]", "extra[1]"]
    assert I._parameter_labels("Dp_i", [1, 2, 3], Idx())[1] == ["A:S_1", "A:S_2", "B:Y_3"]
    assert I._parameter_labels("x", [1, 2], Idx())[2] == "index"


def test_parameter_diagnostics_flags_bounds(tmp_path, caplog):
    slices = {"A_i": slice(0, 3), "c_k": slice(3, 5)}
    lo = np.array([0, 0, 0, 0, 2.0])
    hi = np.array([1, 1, 1, 1, 2.0])
    theta = np.array([0.001, 0.5, 0.999, 0.5, 2.0])
    with caplog.at_level(logging.WARNING, "cov.param"):
        s = I.run_parameter_diagnostics(params={"A_i": [1.0, 2.0, 3.0], "c_k": [4.0, 5.0], "tf_scale": 7.0},
                                        idx=Idx(), slices=slices, theta=theta, lower=lo, upper=hi,
                                        output_dir=tmp_path, logger=logging.getLogger("cov.param"))
    assert s["n_physical_parameters"] == 6 and s["n_raw_parameters_near_bounds"] == 3
    assert s["n_raw_fixed_or_degenerate_bounds"] == 1 and "close to optimizer bounds" in caplog.text
    near = pd.read_csv(s["paths"]["raw_theta_parameters_near_bounds"])
    assert list(near.parameter) == ["A_i[A]", "A_i[C]", "c_k[K2]"]
    assert list(near.near_lower_bound) == [True, False, True] and list(near.parameter_group) == ["A_i", "A_i", "c_k"]
    tidy = pd.read_csv(s["paths"]["physical_parameters"])
    assert tidy.set_index(["parameter_group", "entity"]).loc[("c_k", "K2"), "value"] == 5.0
    g = pd.read_csv(s["paths"]["physical_group_summary"]).set_index("parameter_group")
    assert g.loc["A_i", "mean"] == 2.0 and g.loc["A_i", "n"] == 3
    assert (tmp_path / "insights" / "parameters" / "parameter_distribution_A_i.png").is_file()


def test_parameter_diagnostics_without_theta_or_parameters(tmp_path):
    s = I.run_parameter_diagnostics(params={}, idx=Idx(), slices={}, output_dir=tmp_path)
    assert s["n_physical_parameters"] == 0 and s["n_raw_theta_parameters"] == 0
    assert I._raw_bound_table([], [], [], [], {}, 0.1).empty
    assert I._raw_bound_table(None, [0], [1], ["a"], {}, 0.1).empty


def test_json_default_and_small_helpers(tmp_path):
    p = tmp_path / "j.json"
    I._write_json(p, {"a": np.int64(2), "b": np.float32(0.5), "c": np.arange(2), "d": tmp_path})
    assert json.loads(p.read_text()) == {"a": 2, "b": 0.5, "c": [0, 1], "d": str(tmp_path)}
    I._hist([np.nan], "t", "x", tmp_path / "none.png")
    I._barh_top(pd.DataFrame(), "v", "l", "t", tmp_path / "none.png")
    I._barh_top(pd.DataFrame({"v": [1.0], "l": ["a"]}), "v", "l", "t", tmp_path / "none.png", top_n=0)
    assert not (tmp_path / "none.png").exists()
    assert I._nnz(None, 0).size == 0 and I._observed_set(pd.DataFrame(), "x") == set()


def _series(values, t=(0.0, 1.0, 3.0), **keys):
    return pd.DataFrame({**{k: [v] * len(values) for k, v in keys.items()}, "time": list(t), "pred_fc": list(values)})


def test_trajectory_features_of_a_pulse():
    f = I.compute_trajectory_features(_series([1.0, 3.0, 2.0], protein="A"), layer="protein", value_col="pred_fc",
                                      source="predicted").iloc[0]
    assert (f.baseline, f.final, f["min"], f["max"], f.amplitude) == (1.0, 2.0, 1.0, 3.0, 2.0)
    assert f.auc == pytest.approx(2.0 + 5.0) and f.auc_centered == pytest.approx(7.0 - 3.0)
    assert (f.time_to_peak, f.time_to_min, f.max_abs_slope, f.net_change) == (1.0, 0.0, 2.0, 1.0)
    assert f.recovery_fraction == pytest.approx(0.5) and f.monotonicity == pytest.approx(1 / 3)
    assert f.n_direction_changes == 1 and f.response_class == "induced" and f.final_over_baseline == 2.0


@pytest.mark.parametrize("values, cls", [([2.0, 0.5, 1.0], "repressed"), ([1.0, 1.0, 1.0], "flat"),
                                         ([1.0, 1.0 + 1e-10, 1.0], "flat")])
def test_trajectory_response_classes(values, cls):
    f = I.compute_trajectory_features(_series(values, protein="A"), layer="rna", value_col="pred_fc", source="p")
    assert f.iloc[0].response_class == cls


def test_trajectory_feature_errors_and_empty_series():
    assert I.compute_trajectory_features(None, layer="rna", value_col="fc", source="x").empty
    with pytest.raises(ValueError, match="Unsupported layer"):
        I.compute_trajectory_features(_series([1.0] * 3, protein="A"), layer="dna", value_col="pred_fc", source="x")
    with pytest.raises(ValueError, match="psite"):
        I.compute_trajectory_features(_series([1.0] * 3, protein="A"), layer="phospho", value_col="pred_fc",
                                      source="x")
    f = I.compute_trajectory_features(_series([np.nan] * 3, protein="A", psite="S"), layer="phospho",
                                      value_col="pred_fc", source="x").iloc[0]
    assert f.n_points == 0 and f.response_class == "empty" and f.entity == "A:S" and np.isnan(f.auc)


def test_trajectory_feature_export(tmp_path):
    prot = pd.concat([_series([1.0, 2.0, 1.0], protein="A"), _series([1.0, 6.0, 1.0], protein="B")])
    pho = _series([1.0, 0.5, 0.5], protein="A", psite="S_1")
    obs = _series([1.0, 1.1, 1.2], protein="A").rename(columns={"pred_fc": "fc"})
    s = I.run_trajectory_feature_export(df_prot_pred=prot, df_rna_pred=None, df_pho_pred=pho, df_prot_obs=obs,
                                        output_dir=tmp_path)
    assert s["n_feature_rows"] == 4 and s["n_predicted_rows"] == 3
    assert [r["entity"] for r in s["top_predicted_entities"]] == ["B", "A", "A:S_1"]
    ranked = pd.read_csv(s["paths"]["top_dynamic_entities"])
    assert ranked.entity.iloc[0] == "B"
    d = tmp_path / "insights" / "trajectory_features"
    assert (d / "top_protein_amplitudes.png").is_file() and (d / "top_phospho_amplitudes.png").is_file()
    assert json.loads((d / "trajectory_feature_summary.json").read_text())["n_feature_rows"] == 4
    empty = I.run_trajectory_feature_export(df_prot_pred=None, df_rna_pred=None, df_pho_pred=None,
                                            output_dir=tmp_path / "e", logger=logging.getLogger("x"))
    assert empty["n_feature_rows"] == 0 and "top_predicted_entities" not in empty


# ------------------------------------------------------------------------------------------------ Morris helpers

def test_morris_bounds():
    b = S.compute_bounds({"A_i": np.array([2.0, 0.0]), "c_k": [-3.0, 0.0], "tf_scale": 0.0, "x": -4.0,
                          "E_i": 1e-300, "z": 1.0}, perturbation=0.5)
    got = dict(zip(b["names"], b["bounds"]))
    assert got["A_i_0"] == [1.0, 3.0] and got["A_i_1"] == [0.0, 0.01]
    assert got["c_k_0"] == [-4.5, -1.5] and got["c_k_1"] == [-0.01, 0.01]
    assert got["tf_scale"] == [0.0, 0.01] and got["x"] == [-6.0, -2.0] and got["E_i"] == [-0.01, 0.01]  # a scalar named without index
    assert b["num_vars"] == len(b["names"]) == 8
    wide = S.compute_bounds({"A_i": np.array([2.0]), "w": 3.0}, perturbation=0.0)["bounds"]
    assert all(u > lo for lo, u in wide)
    clipped = S.compute_bounds({"A_i": [-2.0], "tf_scale": -1.0}, perturbation=0.1)["bounds"]
    assert all(lo == 0.0 and u > lo for lo, u in clipped)
    for bad in ({}, {"x": np.nan}, {"x": [np.inf]}):
        with pytest.raises(ValueError):
            S.compute_bounds(bad)


def test_parameter_reconstruction_roundtrip():
    p = {"a": np.arange(4.0).reshape(2, 2), "b": 5.0, "c": [6.0]}
    shapes = S._infer_original_shapes(p)
    assert shapes == {"a": (2, 2), "b": (), "c": (1,)}
    back = S._reconstruct_params(np.arange(6.0), shapes)
    assert np.array_equal(back["a"], p["a"].reshape(2, 2)) and back["b"] == 4.0 and back["c"][0] == 5.0
    with pytest.raises(ValueError, match="consumed 6"):
        S._reconstruct_params(np.arange(7.0), shapes)


@pytest.mark.parametrize("metric, value", [
    ("total_signal", -2.0), ("absolute_total_signal", 10.0), ("mean", -2 / 3), ("absolute_mean", 10 / 3),
    ("variance", np.var([1.0, -6.0, 3.0])), ("L2_NORM", np.sqrt(46)), ("max_abs", 6.0), ("unknown", np.sqrt(46))])
def test_scalar_metrics(metric, value):
    a = pd.DataFrame({"pred_fc": [1.0, np.nan]})
    b = pd.DataFrame({"pred_fc": ["-6"]})
    c = pd.DataFrame({"pred_fc": [3.0, np.inf]})
    assert S._compute_scalar_metric(a, b, c, metric) == pytest.approx(value)


def test_scalar_metric_of_nothing_and_prediction_subsets():
    assert S._compute_scalar_metric(None, pd.DataFrame(), pd.DataFrame({"x": [1]})) == 0.0
    full = pd.DataFrame({"protein": ["A"], "psite": ["S"], "time": [0], "pred_fc": [1.0], "extra": [2]})
    p, r, ph = S._subset_prediction_frames(full, None, full)
    assert list(p.columns) == ["protein", "time", "pred_fc"] and r is None
    assert list(ph.columns) == ["protein", "psite", "time", "pred_fc"]
    assert S._subset_prediction_frames(full[["protein"]], full[["time"]], full[["psite"]]) == (None, None, None)
    top = S._select_top_trajectories([{"y_val": 1}, {"y_val": 3}, {"y_val": 2}], 2)
    assert [t["y_val"] for t in top] == [3, 2] and S._select_top_trajectories([], 3) == []


def test_perturbation_plots(tmp_path):
    S._plot_sensitivity_indices(pd.DataFrame(), tmp_path)
    assert not (tmp_path / "sensitivity_mu_star.png").exists()
    idx = type("I", (), {"proteins": ["A/1", "B"]})()
    S._plot_perturbation_cloud([], tmp_path, idx)
    assert not list((tmp_path / "sensitivity_perturbations").iterdir())
    # only phospho trajectories: no protein or RNA spread to rank by, so the first proteins of the index are drawn
    ph = pd.DataFrame({"protein": ["B", "B"], "psite": ["S", "S"], "time": [0.0, 1.0], "pred_fc": [1.0, 2.0]})
    S._plot_perturbation_cloud([{"id": 0, "phos_df": ph}, {"id": 1, "phos_df": ph.assign(pred_fc=[1.0, 3.0])}],
                               tmp_path, idx, top_n_proteins=2)
    assert {p.name for p in (tmp_path / "sensitivity_perturbations").iterdir()} == {"cloud_A_1.png", "cloud_B.png"}


# (The sensitivity samples ran in processes and `_get_process_context` chose their start method. They run in threads
# now -- one `System.private()` per thread -- so there is no start method to choose and no test for one.)


# ------------------------------------------------------------------------------------------------ Fisher summary

def test_fisher_labels_one_sided_and_singular():
    S_ = np.diag([2.0, 2.0, 0.0])
    out = SM.fisher_summary(S_, theta=np.array([1.0, 1.0, 1.0]), lower=np.array([0.9, 0.01, 0.01]),
                            upper=np.array([100.0, 1.1, 100.0]))
    assert out["labels"] == ["not assessed"] * 3  # F is singular
    assert out["log_det_F"] == float("-inf") and out["condition_number"] == float("inf") and out["rank"] == 2
    out = SM.fisher_summary(np.diag([2.0, 2.0, 2.0]), theta=np.ones(3), lower=np.array([0.9, 0.01, 0.9]),
                            upper=np.array([100.0, 1.1, 1.1]))
    assert out["labels"] == ["upper limit only (predicted)", "lower limit only (predicted)",
                             "not identifiable (predicted)"]
    assert out["sd_ln"] == pytest.approx([0.5] * 3) and out["condition_number"] == 1.0
    assert out["log_det_F"] == pytest.approx(3 * np.log(4)) and out["min_eigenvalue"] == pytest.approx(4)
    assert SM.fisher_summary(np.eye(2))["labels"] == ["not assessed"] * 2
    assert SM.central_jacobian(lambda r: r, np.ones(2), np.zeros(2, bool)).shape == (0, 0)
