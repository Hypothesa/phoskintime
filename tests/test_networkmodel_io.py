"""A1 (final phase): the one ingestion path phoskintime.networkmodel.data.io.load_data and its options.

Replaces tests/test_networkmodel_io_wide_ms.py: the wide-MS branch it tested was dead (process_and_scale_raw_data
always returns tidy data) and was removed."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

PT = np.array([0.0, 2.5, 7.5])
RT = np.array([4.0, 8.0])


@pytest.fixture(autouse=True)
def _quiet_logger(monkeypatch):
    import phoskintime.networkmodel.data.io as io_mod

    monkeypatch.setattr(io_mod, "logger", logging.getLogger("test_networkmodel_io"))


def _inputs(tmp_path, *, kin_rows=None, tf_rows=None, ms_extra_col=False, kinopt=True, tfopt=True):
    kin = tmp_path / "kin.csv"
    pd.DataFrame(kin_rows or {"GeneID": ["egfr", "EGFR", "B"], "Psite": ["Y_1068", "S_2", "T_3"],
                              "Kinase": ["{SRC, K2}", "{SRC}", "{K2}"]}).to_csv(kin, index=False)
    tf = tmp_path / "tf.csv"
    pd.DataFrame(tf_rows or {"Source": ["ELK1", "ELK1", "T9"], "Target": ["EGFR", "B", "EGFR"]}).to_csv(tf, index=False)
    ms = tmp_path / "ms.csv"
    cols = {"GeneID": ["egfr", "EGFR", "SRC"], "Psite": ["", "Y_1068", None],
            "0": [2.0, 4.0, 1.0], "2.5": [3.0, 2.0, 2.0], "7.5": [4.0, np.nan, 3.0]}
    if ms_extra_col:
        cols["9"] = [1.0, 1.0, 1.0]  # a time that is not on the grid
    pd.DataFrame(cols).to_csv(ms, index=False)
    rna = tmp_path / "rna.csv"
    pd.DataFrame({"GeneID": ["egfr"], "4": [2.0], "8": [4.0]}).to_csv(rna, index=False)
    paths = dict(kinase_net=str(kin), tf_net=str(tf), ms=str(ms), rna=str(rna), kinopt=None, tfopt=None)
    if kinopt:
        p = tmp_path / "kinopt.xlsx"
        with pd.ExcelWriter(p) as w:
            pd.DataFrame({"Gene": ["EGFR", "EGFR"], "Psite": ["Y_1068", "Y_1068"], "Kinase": ["SRC", "K2"],
                          "Alpha": [0.75, 0.25]}).to_excel(w, sheet_name="Alpha Values", index=False)
            pd.DataFrame({"Kinase": ["SRC", "SRC", "K2"], "Psite": [None, "Y_1", None],
                          "Beta": [0.4, 0.6, 1.0]}).to_excel(w, sheet_name="Beta Values", index=False)
            pd.DataFrame({"Gene": ["EGFR"], "Psite": ["Y_1068"]}).to_excel(w, sheet_name="Estimated", index=False)
        paths["kinopt"] = str(p)
    if tfopt:
        p = tmp_path / "tfopt.xlsx"
        with pd.ExcelWriter(p) as w:
            pd.DataFrame({"mRNA": ["EGFR", "B"], "TF": ["ELK1", "ELK1"],
                          "Value": [0.5, 0.3]}).to_excel(w, sheet_name="Alpha Values", index=False)
            pd.DataFrame({"TF": ["ELK1", "ELK1", "T9"], "PSite": [None, "S_1", None], "Value": [-0.5, 1.5, 1.0],
                          "Source": ["protein", "site", "mrna"]}).to_excel(w, sheet_name="Beta Values", index=False)
            pd.DataFrame({"mRNA": ["EGFR"]}).to_excel(w, sheet_name="Estimated", index=False)
        paths["tfopt"] = str(p)
    return paths


def _args(paths, **opts):
    opts.setdefault("time_unit", "min")  # round 4: the unit is declared, never assumed
    return SimpleNamespace(**paths, scaling_method="raw", time_points_protein=PT, time_points_rna=RT, **opts)


def test_load_data_tidy_path_and_identifiers(tmp_path):
    import phoskintime.networkmodel.data.io as io_mod

    kin, tf, prot, pho, rna, kb, tb = io_mod.load_data(_args(_inputs(tmp_path)))
    # time-major (the melt order of process_and_scale_raw_data, unchanged)
    assert prot.to_dict("list") == {"protein": ["EGFR", "SRC"] * 3, "time": [0.0, 0.0, 2.5, 2.5, 7.5, 7.5],
                                    "fc": [2.0, 1.0, 3.0, 2.0, 4.0, 3.0]}
    assert pho.to_dict("list") == {"protein": ["EGFR"] * 2, "psite": ["Y_1068"] * 2, "time": [0.0, 2.5],
                                   "fc": [4.0, 2.0]}  # NaN at t = 7.5 dropped (counted)
    assert rna.to_dict("list") == {"protein": ["EGFR", "EGFR"], "time": [4.0, 8.0], "fc": [2.0, 4.0]}
    assert set(map(tuple, kin[["protein", "psite", "kinase"]].to_numpy())) == {
        ("EGFR", "Y_1068", "SRC"), ("EGFR", "Y_1068", "K2"), ("EGFR", "S_2", "SRC"), ("B", "T_3", "K2")}
    assert kb == {"SRC": 0.4, "K2": 1.0} and tb == {"ELK1": -0.5, "T9": 1.0}
    rep = io_mod.INPUT_REPORT
    assert rep["ms"]["missing_values_dropped"] == 1
    assert rep["kinase_alpha"]["without_alpha"] == 2  # S_2 <- SRC, T_3 <- K2
    assert rep["tfopt"]["tf_level_beta_source"] == {"protein": 1, "mrna": 1}
    assert "sign" not in tf.columns  # tf_sign_source "beta" (legacy): no sign column


def test_missing_alpha_policy_one_row_mean_drop(tmp_path):
    import phoskintime.networkmodel.data.io as io_mod

    paths = _inputs(tmp_path)
    kin, tf, *_ = io_mod.load_data(_args(paths))
    a = {(r.protein, r.psite, r.kinase): r.alpha for r in kin.itertuples()}
    assert a[("EGFR", "S_2", "SRC")] == 1.0 and a[("EGFR", "Y_1068", "SRC")] == 0.75
    assert dict(zip(tf["tf"] + tf["target"], tf["alpha"]))["T9EGFR"] == 1.0

    kin, tf, *_ = io_mod.load_data(_args(paths, missing_alpha_policy="row_mean"))
    a = {(r.protein, r.psite, r.kinase): r.alpha for r in kin.itertuples()}
    assert a[("EGFR", "S_2", "SRC")] == 1.0  # its row (EGFR S_2) has no covered edge: kept at 1.0, counted
    assert io_mod.INPUT_REPORT["kinase_alpha"]["edges_kept_at_one"] == 2
    t = dict(zip(tf["tf"] + tf["target"], tf["alpha"]))
    assert t["T9EGFR"] == pytest.approx(0.5)  # mean of EGFR's covered TF edges (ELK1 0.5)

    kin, tf, *_ = io_mod.load_data(_args(paths, missing_alpha_policy="drop"))
    assert len(kin) == 2 and set(tf["tf"] + tf["target"]) == {"ELK1EGFR", "ELK1B"}

    with pytest.raises(ValueError, match="missing_alpha_policy"):
        io_mod.load_data(_args(paths, missing_alpha_policy="zero"))


def test_absent_workbooks_give_alpha_one_and_no_priors(tmp_path):
    import phoskintime.networkmodel.data.io as io_mod

    kin, tf, *_, kb, tb = io_mod.load_data(_args(_inputs(tmp_path, kinopt=False, tfopt=False),
                                                 missing_alpha_policy="drop"))
    assert (kin["alpha"] == 1.0).all() and (tf["alpha"] == 1.0).all() and kb == {} and tb == {}
    assert [p["status"] for p in io_mod.EXTERNAL_RESULTS_PROVENANCE] == ["absent", "absent"]


def test_surplus_time_columns_are_an_error(tmp_path):
    import phoskintime.networkmodel.data.io as io_mod

    with pytest.raises(io_mod.InputError, match="not on the MS time grid"):
        io_mod.load_data(_args(_inputs(tmp_path, ms_extra_col=True)))


def test_empty_identifier_cells_are_dropped_and_counted(tmp_path):
    import phoskintime.networkmodel.data.io as io_mod

    paths = _inputs(tmp_path, kin_rows={"GeneID": ["A", None, "C"], "Psite": ["S_1", "S_2", "S_3"],
                                        "Kinase": ["{K1}", "{K1}", None]},
                    tf_rows={"Source": ["T1", None], "Target": ["A", "B"]})
    with pytest.raises(io_mod.InputError, match="empty_identifier_cell"):  # strict, the default (N37)
        io_mod.load_data(_args(paths))
    kin, tf, *_ = io_mod.load_data(_args(paths, input_strictness="lenient"))
    assert list(kin["protein"]) == ["A"] and "NAN" not in set(kin["kinase"])
    assert io_mod.INPUT_REPORT["kinase_network"]["rows_with_empty_cell_dropped"] == 2
    assert io_mod.INPUT_REPORT["tf_network"]["rows_with_empty_cell_dropped"] == 1


def _collectri(tmp_path, rows):
    p = tmp_path / "collectri.csv"
    pd.DataFrame(rows, columns=["source_genesymbol", "target_genesymbol", "is_stimulation",
                                "is_inhibition"]).to_csv(p, index=False)
    return str(p)


def test_collectri_signs_and_conflicts(tmp_path):
    from phoskintime.networkmodel.data.io import read_collectri_signs

    path = _collectri(tmp_path, [("elk1", "EGFR", 1, 0), ("ELK1", "B", 0, 1), ("X", "Y", 1, 0), ("X", "Y", 0, 1),
                                 ("Z", "W", 0, 0)])
    rep = {}
    signs = read_collectri_signs(path, rep)
    assert signs == {("ELK1", "EGFR"): 1, ("ELK1", "B"): -1}
    assert rep["pairs_without_sign"] == 2 and len(rep["sha256"]) == 64


@pytest.mark.parametrize("missing", ["activating", "drop", "error"])
def test_tf_sign_source_network(tmp_path, missing):
    import phoskintime.networkmodel.data.io as io_mod

    paths = _inputs(tmp_path)
    col = _collectri(tmp_path, [("ELK1", "EGFR", 1, 0), ("ELK1", "B", 0, 1)])  # T9 -> EGFR has no sign
    args = _args(paths, tf_sign_source="network", tf_sign_policy_missing=missing, collectri=col)
    if missing == "error":
        with pytest.raises(io_mod.InputError, match="no CollecTRI sign"):
            io_mod.load_data(args)
        return
    _, tf, *_, tb = io_mod.load_data(args)
    s = dict(zip(tf["tf"] + tf["target"], tf["sign"]))
    assert s["ELK1EGFR"] == 1.0 and s["ELK1B"] == -1.0
    assert ("T9EGFR" in s) == (missing == "activating")
    assert io_mod.EXTERNAL_RESULTS_PROVENANCE[-1]["tool"] == "CollecTRI"


def test_tf_edge_weight_rules():
    from phoskintime.networkmodel.model.build_matrix import tf_edge_weights

    df = pd.DataFrame({"tf": ["A", "B"], "target": ["X", "X"], "alpha": [0.5, 0.25]})
    beta = {"A": -2.0}
    assert tf_edge_weights(df, beta).tolist() == [-1.0, 0.25]  # legacy: alpha * beta
    assert tf_edge_weights(df.assign(sign=[1.0, -1.0]), beta).tolist() == [1.0, -0.25]  # sign * alpha * |beta|
    assert tf_edge_weights(df.assign(sign=1.0), beta).tolist() == [1.0, 0.25]  # "none"


def _kinopt_run(tmp_path, alpha, beta, fun, accepted):
    run = tmp_path / "kinopt_run" / "General"
    run.mkdir(parents=True)
    params = np.array([list(a) + list(b) for a, b in zip(alpha, beta)], dtype=float)
    np.savez(run / "multistart_params.npz", params=params, fun=np.array(fun), seed=np.arange(len(fun)) + 7,
             start_id=np.arange(len(fun)))
    order = np.argsort(fun, kind="stable")
    rank = np.empty(len(fun), int)
    rank[order] = np.arange(1, len(fun) + 1)
    pd.DataFrame({"rank": rank, "start_id": np.arange(len(fun)), "fun": fun, "accepted": accepted}).sort_values(
        "rank").to_csv(run / "multistart_summary.csv", index=False)
    return str(run.parent)


def test_kinopt_per_start_ensemble(tmp_path):
    import phoskintime.networkmodel.data.io as io_mod

    paths = _inputs(tmp_path)
    # workbook = start 1 (α 0.75/0.25, β 0.4/0.6/1.0), the best accepted start
    run = _kinopt_run(tmp_path, alpha=[(0.5, 0.5), (0.75, 0.25), (1.0, 0.0), (0.0, 1.0)],
                      beta=[(0.5, 0.5, 1.0), (0.4, 0.6, 1.0), (0.2, 0.8, 1.0), (0.4, 0.6, 1.0)],
                      fun=[1.005, 1.0, 1.009, 1.001], accepted=[True, True, True, False])
    kin, *_, kb, _ = io_mod.load_data(_args(paths, kinopt_alpha_source="ensemble_mean", kinopt_run_dir=run,
                                            kinopt_ensemble_tol=0.006))
    a = {(r.psite, r.kinase): r.alpha for r in kin.itertuples()}
    assert a[("Y_1068", "SRC")] == pytest.approx((0.5 + 0.75) / 2)  # starts 0 and 1 (3 too far, 3 not accepted)
    assert kb["SRC"] == pytest.approx(0.45)
    assert io_mod.INPUT_REPORT["kinopt"]["per_start"]["members"] == [0, 1]

    kin, *_ = io_mod.load_data(_args(paths, kinopt_alpha_source="ensemble_member", kinopt_run_dir=run,
                                     kinopt_ensemble_member=2))
    assert {(r.psite, r.kinase): r.alpha for r in kin.itertuples()}[("Y_1068", "SRC")] == 1.0


def test_kinopt_run_folder_must_belong_to_the_workbook(tmp_path):
    import phoskintime.networkmodel.data.io as io_mod

    paths = _inputs(tmp_path)
    run = _kinopt_run(tmp_path, alpha=[(0.6, 0.4)], beta=[(0.4, 0.6, 1.0)], fun=[1.0], accepted=[True])
    with pytest.raises(io_mod.InputError, match="does not belong to the workbook"):
        io_mod.load_data(_args(paths, kinopt_alpha_source="ensemble_mean", kinopt_run_dir=run))


# --------------------------------------------------------------------------------------------------------------------
# S7 (GitHub issue #79): the golden tables. load_data must keep returning exactly these seven tables on the example
# project and on the reference inputs, whatever the ingestion is refactored into (issue #79, "Acceptance").
# --------------------------------------------------------------------------------------------------------------------
# The snapshot was written from the tables of v0.7.0, before the S7 refactor, and must not be regenerated to make a
# test pass: a difference here means the ingestion changed. To write it again after an *intended* change, run these
# tests with the frames dumped the way they are read below (df.to_csv(index=False), the β maps as beta.json, the
# counts of INPUT_REPORT without the path-dependent keys as inputs_report.json), and record why in the commit.
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "dataset_golden"
GOLDEN_TABLES = ("kin", "tf", "prot", "pho", "rna")
_STR_COLS = {"protein": str, "psite": str, "kinase": str, "tf": str, "target": str}
# entries of INPUT_REPORT that depend on where the input files are (not part of the golden comparison)
_VOLATILE = ("path", "workbook", "resolved_path", "run_dir", "sha256", "params_sha256", "summary_sha256")


def _golden_table(label: str, name: str) -> pd.DataFrame:
    """One golden table, read back with the dtypes ``load_data`` returns."""
    path = GOLDEN / label / f"{name}.csv"
    cols = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, dtype={c: t for c, t in _STR_COLS.items() if c in cols}, keep_default_na=False,
                       na_values=[])


def _assert_golden(label: str, tup, report=None):
    """The seven tables of ``load_data`` equal the golden snapshot of ``label`` (and the counts, when given)."""
    kin, tf, prot, pho, rna, kin_beta, tf_beta = tup
    for name, got in zip(GOLDEN_TABLES, (kin, tf, prot, pho, rna)):
        pd.testing.assert_frame_equal(got, _golden_table(label, name), check_exact=True,
                                      obj=f"{label}/{name}")
    want = json.loads((GOLDEN / label / "beta.json").read_text(encoding="utf-8"))
    assert {str(k): float(v) for k, v in kin_beta.items()} == want["kinase"]
    assert {str(k): float(v) for k, v in tf_beta.items()} == want["tf"]
    if report is not None:
        counts = {k: {kk: vv for kk, vv in v.items() if kk not in _VOLATILE} for k, v in report.items()}
        assert counts == json.loads((GOLDEN / label / "inputs_report.json").read_text(encoding="utf-8"))


def _default_options() -> dict:
    """The registered run options at their defaults, with the time unit declared (round 4: never assumed; the
    goldens were recorded in minutes)."""
    from phoskintime.networkmodel.run.options import OPTIONS

    return {**{o.key: o.default for o in OPTIONS}, "time_unit": "min"}


def _example_args(tmp_path, **extra):
    """``args`` for the example project's inputs (``phoskintime example``), with the run defaults."""
    from phoskintime.networkmodel.run import example

    example.write_example_project(tmp_path / "project")
    data = tmp_path / "project" / "data"
    paths = {"kinase_net": str(data / "kinase_net.csv"), "tf_net": str(data / "tf_net.csv"),
             "ms": str(data / "ms.csv"), "rna": str(data / "rna.csv"),
             "kinopt": str(data / "kinopt_results.xlsx"), "tfopt": str(data / "tfopt_results.xlsx")}
    return SimpleNamespace(**paths, scaling_method="fc_start", time_points_protein=example.PROTEIN_TIMES,
                           time_points_rna=example.RNA_TIMES, **{**_default_options(), **extra})


@pytest.mark.parametrize("label, extra", [("example_default", {}), ("example_sign_none", {"tf_sign_source": "none"})])
def test_golden_tables_example_project(tmp_path, label, extra):
    """S7: the tables of the example project, value for value (the acceptance clause of issue #79)."""
    import phoskintime.networkmodel.data.io as io_mod

    _assert_golden(label, io_mod.load_data(_example_args(tmp_path, **extra)), io_mod.INPUT_REPORT)


@pytest.mark.parametrize("label, extra", [("synthetic_default", {}),
                                          ("synthetic_alpha_one", {"missing_alpha_policy": "one"})])
def test_golden_tables_synthetic_inputs(tmp_path, label, extra):
    """S7: the same, on the synthetic inputs of this file (α policies, edges without α, a dropped NaN)."""
    import phoskintime.networkmodel.data.io as io_mod

    args = SimpleNamespace(**_inputs(tmp_path), scaling_method="raw", time_points_protein=PT, time_points_rna=RT,
                           **{**_default_options(), **extra})
    _assert_golden(label, io_mod.load_data(args), io_mod.INPUT_REPORT)


REFERENCE = {"kinase_net": "data/input2.csv", "tf_net": "data/input4.csv", "ms": "data/input1.csv",
             "rna": "data/input3.csv", "kinopt": "data/kinopt_results.xlsx", "tfopt": "data/tfopt_results.xlsx"}
_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not all((_ROOT / p).is_file() for p in REFERENCE.values()),
                    reason="the reference inputs (data/, unpublished) are not in this checkout")
def test_golden_tables_reference_inputs(tmp_path):
    """S7: the reference inputs (data/, git-ignored and unpublished), compared through a digest: the shape, the
    columns and the SHA-256 of each table's CSV, and the size and hash of the two β maps -- never their values.

    Files still with positional time columns (x1.., before N37) are read through a converted copy in ``tmp_path``
    (``time_columns.convert_file`` with the config's grids); data/ is not changed."""
    import hashlib

    import phoskintime.networkmodel.data.io as io_mod
    from phoskintime.networkmodel.data import time_columns as TC
    from phoskintime.networkmodel.run.config import SCALING_METHOD, TIME_POINTS_PROTEIN, TIME_POINTS_RNA

    paths = {k: _ROOT / v for k, v in REFERENCE.items()}
    for key, grid in (("ms", TIME_POINTS_PROTEIN), ("rna", TIME_POINTS_RNA)):
        if TC.positional_columns(TC.header_cells(paths[key])):
            paths[key] = TC.convert_file(paths[key], [float(t) for t in grid], tmp_path / f"{key}.csv")
    args = SimpleNamespace(**{k: str(v) for k, v in paths.items()}, scaling_method=SCALING_METHOD,
                           time_points_protein=TIME_POINTS_PROTEIN, time_points_rna=TIME_POINTS_RNA,
                           **_default_options())
    kin, tf, prot, pho, rna, kin_beta, tf_beta = io_mod.load_data(args)
    got = {}
    for name, df in zip(GOLDEN_TABLES, (kin, tf, prot, pho, rna)):
        got[name] = {"rows": int(len(df)), "columns": [str(c) for c in df.columns],
                     "sha256": hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()}
    for name, beta in (("kinase_beta", kin_beta), ("tf_beta", tf_beta)):
        blob = json.dumps({str(k): float(v) for k, v in beta.items()}, sort_keys=True).encode()
        got[name] = {"n": len(beta), "sha256": hashlib.sha256(blob).hexdigest()}
    assert got == json.loads((GOLDEN / "reference_digest.json").read_text(encoding="utf-8"))
