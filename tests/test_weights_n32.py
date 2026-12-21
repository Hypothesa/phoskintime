"""N32 (owner decision 2026-12-21): the KinOpt/TFOpt edge weights in the model.

- every zero-weight edge is listed, with its row (``regulators.zero_weight_edges``);
- the data-driven λ per row from the spread of KinOpt's weights across its starts (``row_lambdas``);
- a negative kinase weight never makes a negative flux (``negative_kinase_weights``: drop | inhibit | keep);
- TF smoothing within sign groups (``weight_smoothing_signed = "groups"``): signs never flip;
- a site whose kinase weights are all zero gets a fitted basal rate (``sites_without_kinase = "basal"``), or is
  excluded with a report; its weights do not become uniform.

Synthetic data only (phoskintime.networkmodel.run.example and invented ensembles).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.data import tf_orphans as T


# ---- the data-driven λ ---------------------------------------------------------------------------------------------
def test_row_lambdas_stable_row_zero_noise_row_one():
    rng = np.random.default_rng(0)
    n = 400
    stable = np.tile([0.7, 0.3], (n, 1))  # every start agrees
    # pure noise: each start puts the weight on one of two edges at random (a vertex), so the edges' means are equal
    pick = rng.integers(0, 2, n)
    noise = np.stack([pick == 0, pick == 1], axis=1).astype(float)
    x = np.hstack([stable, noise, rng.uniform(size=(n, 1))])
    rows = np.array(["s", "s", "n", "n", "one"])
    lam = T.row_lambdas(rows, x)
    assert lam["s"] == pytest.approx(0.0, abs=1e-12)
    assert lam["n"] > 0.98  # d_r is the sampling noise of the means only
    assert lam["one"] == 0.0  # a single-edge row is not shrunk


def test_row_lambdas_formula():
    x = np.array([[1.0, 0.0, 0.5], [0.5, 0.5, 0.5]])  # two starts, one row of three edges
    lam = T.row_lambdas(["r"] * 3, x)["r"]
    mean_e = x.mean(0)
    v = x.var(0).mean()
    d = ((mean_e - mean_e.mean()) ** 2).mean()
    assert lam == pytest.approx(v / (v + d))
    with pytest.raises(ValueError):
        T.row_lambdas(["r"] * 2, x)


def test_per_row_lambda_preserves_row_sums_and_signs():
    w = np.array([0.9, 0.1, 0.0, 0.5, 0.5, 1.0])
    rows = np.array(["a", "a", "a", "b", "b", "c"])
    out, _ = T.smooth_rows(w, rows, {"a": 0.5, "b": 1.0}, zero_rows="keep", what="t", signed="groups")
    for r in "abc":
        assert out[rows == r].sum() == pytest.approx(w[rows == r].sum())
    assert np.all(out >= 0.0)
    assert out[5] == 1.0 and np.allclose(out[3:5], 0.5)  # row c not named: λ 0
    assert np.allclose(out[:3], 0.5 * w[:3] + 0.5 * (1.0 / 3))


# ---- sign groups -----------------------------------------------------------------------------------------------------
def test_sign_groups_smooth_within_each_group_and_never_flip():
    w = np.array([0.6, 0.2, -0.9, -0.1, 0.0, 0.0])
    signs = np.array([1, 1, -1, -1, -1, 1])  # the zero edges: a repressor and an activator by their network sign
    rows = np.array(["t"] * 6)
    out, stats = T.smooth_rows(w, rows, 1.0, zero_rows="uniform", what="TF", signed="groups", edge_signs=signs)
    act, rep = np.array([0, 1, 5]), np.array([2, 3, 4])
    assert np.allclose(out[act], 0.8 / 3) and np.allclose(out[rep], -1.0 / 3)
    assert out[act].sum() == pytest.approx(0.8) and out[rep].sum() == pytest.approx(-1.0)
    for lam in (0.1, 0.5, 0.9):
        o, _ = T.smooth_rows(w, rows, lam, zero_rows="uniform", what="TF", signed="groups", edge_signs=signs)
        assert np.all(np.sign(o[np.abs(w) > 0]) == np.sign(w[np.abs(w) > 0]))
        assert np.all(o[act] >= 0.0) and np.all(o[rep] <= 0.0)
    assert stats["rows_negative_smoothed"] == 1


def test_sign_groups_without_negatives_is_the_row_mean():
    w = np.array([0.6, 0.4, 0.0])
    out_g, _ = T.smooth_rows(w, ["r"] * 3, 0.3, zero_rows="uniform", what="t", signed="groups")
    out_x, _ = T.smooth_rows(w, ["r"] * 3, 0.3, zero_rows="uniform", what="t", signed="exclude")
    assert np.allclose(out_g, out_x)


def test_tf_zero_edge_takes_the_sign_of_its_beta():
    df_tf = pd.DataFrame({"tf": ["A", "B", "C"], "target": ["X", "X", "X"], "alpha": [0.5, 0.5, 0.0]})
    beta = {"A": 1.0, "B": -1.0, "C": -1.0}
    _, tf, _ = T.smooth_networks(pd.DataFrame({"protein": [], "psite": [], "kinase": [], "alpha": []}), df_tf, beta,
                                 lambda_tf=1.0, signed="groups")
    from phoskintime.networkmodel.model.build_matrix import tf_edge_weights

    w = tf_edge_weights(tf, beta)
    assert w[0] == pytest.approx(0.5) and w[1] == pytest.approx(-0.25) and w[2] == pytest.approx(-0.25)


# ---- negative kinase weights -----------------------------------------------------------------------------------------
def _kin(rows):
    return pd.DataFrame(rows, columns=["protein", "psite", "kinase", "alpha"])


def test_negative_kinase_weight_dropped_and_reported():
    df = _kin([("A", "S_1", "K1", 0.8), ("A", "S_1", "K2", -0.2), ("B", "Y_4", "K1", -0.5),
               ("C", "T_1", "K1", -1e-17), ("C", "T_1", "K2", 1.0)])
    out, rec = T.negative_kinase_weights(df, "drop")
    assert rec["edges"] == [["A_S_1", "K2", -0.2], ["B_Y_4", "K1", -0.5]]
    assert rec["kept_at_zero"] == [["B_Y_4", "K1", -0.5]]  # its only edge: the site stays, at weight 0
    assert ("A", "S_1", "K2") not in set(zip(out["protein"], out["psite"], out["kinase"]))
    assert out.loc[out["psite"] == "Y_4", "alpha"].tolist() == [0.0]
    assert out.loc[out["psite"] == "T_1", "alpha"].tolist() == [0.0, 1.0]  # a tiny negative weight is a zero
    assert (out["alpha"] >= 0.0).all()
    kept, rec_k = T.negative_kinase_weights(df, "keep")
    assert kept is df and len(rec_k["edges"]) == 2
    inh, _ = T.negative_kinase_weights(df, "inhibit")
    assert inh is df
    with pytest.raises(ValueError):
        T.negative_kinase_weights(df, "flip")


def test_inhibit_needs_a_dividing_mechanism():
    from phoskintime.networkmodel.model import mechanism as M

    with pytest.raises(ValueError, match="saturating_drive"):
        T.check_inhibit_mechanism(M.load(M.MODELS_DIR / "distributive.toml"))
    T.check_inhibit_mechanism(M.load(M.MODELS_DIR / "examples" / "saturating_drive.toml"))


# ---- sites without kinase weight ------------------------------------------------------------------------------------
def test_sites_without_kinase_basal_exclude_keep():
    df = _kin([("A", "S_1", "K1", 0.8), ("A", "S_1", "K2", 0.2), ("B", "Y_4", "K1", 0.0), ("B", "Y_4", "K2", 1e-17)])
    pho = pd.DataFrame({"protein": ["B", "B", "A"], "psite": ["Y_4", "Y_4", "S_1"]})
    same, rec = T.sites_without_kinase(df, "basal", df_pho=pho)
    assert same is df and rec["sites"] == ["B_Y_4"] and rec["pairs"] == [["B", "Y_4"]]
    out, rec = T.sites_without_kinase(df, "exclude", df_pho=pho)
    assert set(out["protein"]) == {"A"} and rec["observation_rows"] == {"B_Y_4": 2}
    same, rec = T.sites_without_kinase(df, "keep")
    assert same is df and rec["sites"] == ["B_Y_4"]


def test_prepare_regulators_lists_zero_edges_and_flags_basal_sites_without_uniform_weights():
    df = _kin([("A", "S_1", "K1", 0.8), ("A", "S_1", "K2", 0.0), ("B", "Y_4", "K1", 0.0), ("B", "Y_4", "K2", 0.0)])
    empty = pd.DataFrame({"protein": [], "time": [], "fc": []})
    pho = pd.DataFrame({"protein": [], "psite": [], "time": [], "fc": []})
    kin, _, idx, info = T.prepare_regulators(df, None, empty, pho, empty, lambda_kin=0.5, signed="groups",
                                             negative_kinase="drop", no_kinase="basal")
    assert idx.no_kinase_sites == (("B", "Y_4"),)
    assert kin.loc[kin["protein"] == "B", "alpha"].tolist() == [0.0, 0.0]  # not uniform
    assert kin.loc[kin["protein"] == "A", "alpha"].tolist() == pytest.approx([0.6, 0.2])
    zero = info["zero_weight_edges"]["kinase"]
    assert ["B_Y_4", "K1", 0.0] in zero and ["B_Y_4", "K2", 0.0] in zero
    # the former behaviour: uniform weights for the all-zero row, no flagged site
    kin, _, idx, info = T.prepare_regulators(df, None, empty, pho, empty, lambda_kin=0.5)
    assert kin.loc[kin["protein"] == "B", "alpha"].tolist() == [0.5, 0.5] and idx.no_kinase_sites == ()
    rec = T.run_record(info)
    assert rec["sites_without_kinase"]["mode"] == "keep" and "zero_weight_edges" in rec


def test_starts_lambdas_cover_the_model_rows():
    df = _kin([("A", "S_1", "K1", 0.5), ("A", "S_1", "K2", 0.5), ("B", "Y_4", "K1", 1.0)])
    starts = pd.DataFrame({"protein": ["A", "A", "B", "Z"], "psite": ["S_1", "S_1", "Y_4", "S_9"],
                           "kinase": ["K1", "K2", "K1", "K9"]})
    alpha = np.array([[1.0, 0.0, 1.0, 0.3], [0.0, 1.0, 1.0, 0.7]])
    lam = T.starts_lambdas(df, starts, alpha)
    assert lam == {"A|S_1": pytest.approx(1.0), "B|Y_4": 0.0}


# ---- options ---------------------------------------------------------------------------------------------------------
def test_options_defaults_old_runs_and_refusals():
    from phoskintime.networkmodel.run import options as O

    vals = O.parse_config({})
    assert (vals["negative_kinase_weights"], vals["sites_without_kinase"], vals["weight_smoothing_signed"],
            vals["weight_smoothing_kin_source"]) == ("drop", "basal", "groups", "fixed")
    old = O.from_run({"options": {}})  # a run made before the options: the former behaviour
    assert (old["negative_kinase_weights"], old["sites_without_kinase"], old["weight_smoothing_signed"]) == (
        "keep", "keep", "exclude")
    with pytest.raises(O.OptionError, match="TFOpt"):
        O.parse_config({"weight_smoothing_tf_source": "data"})
    with pytest.raises(O.OptionError, match="kinopt_run_dir"):
        O.parse_config({"weight_smoothing_kin_source": "data"})
    with pytest.raises(O.OptionError, match="weight_smoothing_kin"):
        O.parse_config({"weight_smoothing_kin_source": "data", "kinopt_run_dir": "x", "weight_smoothing_kin": 0.2})


# ---- the model: a basal rate in S, θ, the SBML model, the rebuild and the PEtab export --------------------------------
def _vertex_inputs(monkeypatch):
    """The example inputs with B Y_4's kinase weights all zero and a negative weight on A S_2 (K2)."""
    from phoskintime.networkmodel.run import example

    original = example.write_inputs

    def write_inputs(folder, **kw):
        paths = original(folder, **kw)
        with pd.ExcelFile(paths["kinopt"]) as xls:
            sheets = {n: pd.read_excel(xls, sheet_name=n) for n in xls.sheet_names}
        a = sheets["Alpha Values"]
        a.loc[(a["Gene"] == "B") & (a["Psite"] == "Y_4"), "Alpha"] = 0.0
        a.loc[(a["Gene"] == "A") & (a["Psite"] == "S_2") & (a["Kinase"] == "K2"), "Alpha"] = -0.2
        with pd.ExcelWriter(paths["kinopt"]) as w:
            for n, df in sheets.items():
                df.to_excel(w, sheet_name=n, index=False)
        return paths

    monkeypatch.setattr(example, "write_inputs", write_inputs)


def test_basal_rate_enters_theta_sbml_rebuild_and_petab(tmp_path, monkeypatch):
    from phoskintime.networkmodel.exchange.petab import export_problem
    from phoskintime.networkmodel.fit import problem as pm
    from phoskintime.networkmodel.run.run_settings import load_run_settings
    from phoskintime.networkmodel.sim.simulate_sbml import model_of
    from tests.test_problem import build_synthetic

    _vertex_inputs(monkeypatch)
    run, prob, _ = build_synthetic(tmp_path, monkeypatch)
    names = list(prob.parameter_names)
    assert "k_basal[B_Y_4]" in names and sum(n.startswith("k_basal[") for n in names) == 1
    info = prob.net.tf_info
    assert info["negative_kinase_weights"]["edges"] == [["A_S_2", "K2", -0.2]]
    assert ["B_Y_4", "K1", 0.0] in info["zero_weight_edges"]["kinase"]
    sbml = model_of(prob.sys).sbml
    assert 'id="kb_B_Y_4"' in sbml
    # the basal rate has data influence: the objective moves with it
    obj = prob.numpy_objective()
    th = np.asarray(prob.theta_start, float)
    j = names.index("k_basal[B_Y_4]")
    assert not prob.fixed_mask[j]
    th2 = th.copy()
    th2[j] += 1.0
    f1, f2 = float(obj.value(th)), float(obj.value(th2))
    assert np.isfinite(f1) and f1 != f2
    fit = pm.write_fit(prob, run, prob.theta_start)
    rb = pm.load_problem(run)  # the rebuild check (P2) inside
    assert rb.parameter_names == prob.parameter_names and np.isfinite(fit["objective"])
    ref = export_problem(rb, np.asarray(rb.theta_hat, float), tmp_path / "petab", eff=load_run_settings(run))
    assert ref["observable_self_check_max_rel"] <= 1e-10 and ref["rhs_check"]["max_abs_rhs_error"] < 1e-8
    params = pd.read_csv(tmp_path / "petab" / "parameters.tsv", sep="\t")
    assert "kb_B_Y_4" in set(params["parameterId"])


def test_exclude_removes_the_site_and_reports_its_observations(tmp_path, monkeypatch):
    from tests.test_problem import build_synthetic

    _vertex_inputs(monkeypatch)
    _, prob, _ = build_synthetic(tmp_path, monkeypatch, extra=["--sites-without-kinase", "exclude"])
    idx = prob.net.idx
    assert "Y_4" not in idx.sites[idx.p2i["B"]] if "B" in idx.p2i else True
    assert not any(n.startswith("k_basal[") for n in prob.parameter_names)
    rep = prob.net.report["sites_without_kinase_excluded"]
    assert rep["sites"] == ["B_Y_4"] and rep["observation_rows"]["B_Y_4"] > 0


def test_inhibit_keeps_the_negative_weight_in_the_dividing_mechanism(tmp_path, monkeypatch):
    from phoskintime.networkmodel.exchange.sbml import make_plan  # noqa: F401  (the SBML model is the plan's)
    from phoskintime.networkmodel.model.mechanism import MODELS_DIR
    from phoskintime.networkmodel.run import options as O
    from tests.test_problem import build_synthetic

    _vertex_inputs(monkeypatch)
    t2 = str(MODELS_DIR / "examples" / "saturating_drive.toml")
    _, prob, _ = build_synthetic(tmp_path / "a", monkeypatch, extra=[
        "--mechanism", t2, "--negative-kinase-weights", "inhibit", "--sites-without-kinase", "keep"])
    kin = prob.net.df_kin
    assert kin.loc[(kin["psite"] == "S_2") & (kin["kinase"] == "K2"), "alpha"].tolist() == [-0.2]
    assert np.isfinite(prob.numpy_objective().value(np.asarray(prob.theta_start, float)))
    with pytest.raises(O.OptionError, match="divide"):
        build_synthetic(tmp_path / "b", monkeypatch, extra=["--negative-kinase-weights", "inhibit"])
    with pytest.raises(O.OptionError, match="basal_inflow"):  # T2 declares no basal group
        build_synthetic(tmp_path / "c", monkeypatch, extra=["--mechanism", t2])


def test_kinopt_start_alpha_reads_the_ensemble(tmp_path):
    from phoskintime.networkmodel.data import io as nm_io
    from phoskintime.networkmodel.run.example import write_inputs

    p = write_inputs(tmp_path / "in")
    a = pd.read_excel(p["kinopt"], sheet_name="Alpha Values")["Alpha"].to_numpy(float)
    b = pd.read_excel(p["kinopt"], sheet_name="Beta Values")["Beta"].to_numpy(float)
    other = a.copy()
    other[1:3] = [0.0, 1.0]  # A S_2: the vertex on the other kinase
    far = a * 0.0
    params = np.stack([np.r_[a, b], np.r_[other, b], np.r_[far, b]])
    run = tmp_path / "kinopt_run" / "General"
    run.mkdir(parents=True)
    np.savez(run / "multistart_params.npz", params=params, start_id=np.array([0, 1, 2]))
    pd.DataFrame({"start_id": [0, 1, 2], "fun": [1.0, 1.005, 5.0], "accepted": [True, True, True],
                  "rank": [1, 2, 3]}).to_csv(run / "multistart_summary.csv", index=False)
    edges, alpha, rec = nm_io.kinopt_start_alpha(p["kinopt"], run.parent, 0.01)
    assert rec["members"] == [0, 1] and alpha.shape == (2, len(a))
    df = pd.DataFrame({"protein": edges["protein"], "psite": edges["psite"], "kinase": edges["kinase"], "alpha": a})
    lam = T.starts_lambdas(df, edges, alpha)
    assert lam["A|S_2"] == pytest.approx(1.0) and lam["B|Y_4"] == 0.0 and lam["A|S_1"] == 0.0
