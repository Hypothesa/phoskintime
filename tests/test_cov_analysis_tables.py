"""Table analyses of ``phoskintime analyze``: counts, similarity, accumulators, subnetworks, summary, the KinOpt
ensemble and the registry. Synthetic inputs only."""
from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import phoskintime.networkmodel.analysis as analysis
from phoskintime.networkmodel.analysis import analyze_tf_kin_counts as counts
from phoskintime.networkmodel.analysis import curve_similarity as cs
from phoskintime.networkmodel.analysis import export_subnetworks as es
from phoskintime.networkmodel.analysis import find_protein_accumulators as acc
from phoskintime.networkmodel.analysis import kinopt_ensemble as ke
from phoskintime.networkmodel.analysis import summary_table as st
from phoskintime.networkmodel.run.example import write_inputs


# ------------------------------------------------------------------------------------------------ registry

def test_command_uses_this_interpreter_and_stringifies_arguments():
    import sys

    assert analysis.command("a.b", ["--n", 3, Path("x")]) == [sys.executable, "-m", "a.b", "--n", "3", "x"]


def test_run_module_puts_the_repository_first_on_the_path(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, cwd=None, env=None, **kw):
        seen.update(cmd=cmd, cwd=cwd, env=env, kw=kw)
        return type("R", (), {"returncode": 7})()

    monkeypatch.setattr(analysis.subprocess, "run", fake_run)
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    assert analysis.run_analysis("summary", ["--out", "o"], cwd=tmp_path, stdout=None) == 7
    assert seen["cmd"][1:] == ["-m", "phoskintime.networkmodel.analysis.summary_table", "--out", "o"]
    assert seen["cwd"] == tmp_path and seen["kw"] == {"stdout": None}
    assert seen["env"]["PYTHONPATH"].split(":") == [str(analysis.ROOT), "/somewhere"]


def test_unknown_analysis_is_a_key_error_that_lists_the_known_ones():
    with pytest.raises(KeyError, match="accumulators"):
        analysis.run_analysis("nope")


def test_every_registered_analysis_module_exists():
    import importlib.util

    for module, description in analysis.ANALYSES.values():
        assert importlib.util.find_spec(module) is not None and description


# ------------------------------------------------------------------------------------------------ counts

def test_psite_counts_beta_counts_and_orders():
    df = pd.DataFrame({"TF": ["a", "a", "a", "b", "c", "c"], "PSite": [None, "S_1", "S_1", None, "S_1", "T_2"]})
    out = counts.psite_counts_beta(df, "TF", "PSite")
    assert list(out["TF"]) == ["c", "a", "b"]
    a = out.set_index("TF").loc["a"]
    assert (a.n_rows, a.n_psites_nonnull, a.n_unique_psites, a.n_rows_psite_missing) == (3, 2, 1, 1)
    assert bool(a.has_any_psite) and not bool(out.set_index("TF").loc["b", "has_any_psite"])


def test_counts_of_the_example_workbooks(tmp_path, capsys):
    p = write_inputs(tmp_path / "in")
    out = tmp_path / "out"
    counts.cli(["--tfopt-xlsx", str(p["tfopt"]), "--kinopt-xlsx", str(p["kinopt"]), "--out-dir", str(out)])
    genes = pd.read_csv(out / "per_gene_num_tfs_num_kinases.csv").set_index("Gene")
    assert (genes.loc["A", "n_tfs"], genes.loc["A", "n_kinases"]) == (2, 2)
    assert (genes.loc["K1", "n_tfs"], genes.loc["K1", "n_kinases"]) == (1, 1)
    assert genes["in_tfopt"].all() and genes["in_kinopt"].all()
    tf = pd.read_csv(out / "tf_beta_psite_counts.csv").set_index("TF")
    assert tf.loc["T1", "n_unique_psites"] == 1 and tf.loc["T2", "n_unique_psites"] == 0
    kin = pd.read_csv(out / "kin_beta_psite_counts.csv").set_index("Kinase")
    assert kin.loc["K1", "n_rows"] == 2
    assert "Wrote:" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ similarity

def _curves(offset=0.0, ids=True, n_t=9):
    base = np.array([np.linspace(0, 1, n_t), np.linspace(1, 0, n_t), np.ones(n_t)])
    df = pd.DataFrame(base + offset, columns=[f"x{i}" for i in range(n_t)])
    if ids:
        df.insert(0, "extra", ["p", "q", "r"])
        df.insert(0, "Psite", ["S_1", "S_2", "S_3"])
        df.insert(0, "Gene", ["A", "B", "C"])
    return df


def test_identifier_columns_are_ordered_gene_and_site_first():
    df = _curves()
    assert cs._find_common_id_cols(df[["extra", "Psite", "Gene", "x0"]], df) == ["Gene", "Psite", "extra"]


def test_frechet_of_a_vertical_offset_is_the_offset_and_nan_rows_are_flagged():
    obs, est = _curves(), _curves(0.25)
    est.loc[2, "x3"] = np.nan
    t = np.arange(1, 10, dtype=float)
    out = cs.compute_frechet_per_row(obs, est, timepoints=t)
    assert np.allclose(out["frechet"].iloc[:2], 0.25)
    assert bool(out["has_nan"].iloc[2]) and np.isnan(out["frechet"].iloc[2])
    assert list(out["frechet_rank"]) == [1, 1, 3]
    assert out["frechet_bucket"].iloc[2] == "nan"
    assert list(out["Gene"]) == ["A", "B", "C"]
    assert out.attrs["frechet_quantiles"]["q50"] == pytest.approx(0.25)


def test_frechet_buckets_grade_the_distances():
    n = 200
    obs = pd.DataFrame(np.zeros((n, 3)), columns=["x0", "x1", "x2"])
    est = pd.DataFrame(np.arange(n)[:, None] * np.ones((1, 3)), columns=["x0", "x1", "x2"])
    out = cs.compute_frechet_per_row(obs, est)
    assert list(out["frechet_bucket"].iloc[[0, 150, 197, 199]]) == ["best_half", "mid", "poor", "worst_1pct"]
    assert np.allclose(out["frechet"], np.arange(n))


def test_frechet_input_errors():
    obs = _curves()
    with pytest.raises(ValueError, match="Row count"):
        cs.compute_frechet_per_row(obs, obs.iloc[:2])
    with pytest.raises(ValueError, match="shape"):
        cs.compute_frechet_per_row(obs, obs.drop(columns="x0"))
    with pytest.raises(ValueError, match="No numeric"):
        cs.compute_frechet_per_row(obs[["Gene"]], obs[["Gene"]])
    with pytest.raises(ValueError, match="length"):
        cs._row_coords_from_y(np.zeros(3), x=np.zeros(2))
    coords = cs._row_coords_from_y(np.array([5.0, 6.0]), x=np.array([2.0, 4.0]))
    assert np.allclose(coords, [[0.5, 5.0], [1.0, 6.0]])


def test_similarity_command_writes_both_tables(tmp_path, capsys):
    books = {}
    for name, n_t in (("tfopt", 9), ("kinopt", 14)):
        obs, est = _curves(n_t=n_t), _curves(0.1, n_t=n_t)
        if name == "kinopt":
            obs = obs.rename(columns={"Gene": "GeneID"})
        books[name] = tmp_path / f"{name}.xlsx"
        with pd.ExcelWriter(books[name]) as w:
            obs.to_excel(w, sheet_name="Observed", index=False)
            est.to_excel(w, sheet_name="Estimated", index=False)
    out = tmp_path / "out"
    cs.cli(["--tfopt-xlsx", str(books["tfopt"]), "--kinopt-xlsx", str(books["kinopt"]), "--out-dir", str(out)])
    for name in ("tfopt", "kinopt"):
        t = pd.read_csv(out / f"frechet_{name}.csv")
        assert np.allclose(t["frechet"], 0.1) and len(t) == 3
    assert "Gene" in pd.read_csv(out / "frechet_kinopt.csv").columns
    assert "rows=3  computed=3" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ accumulators

def _trajectories(path, rows):
    pd.DataFrame(rows, columns=["type", "protein", "fc_pred"]).to_csv(path, index=False)
    return str(path)


def test_accumulators_flags_only_the_ratio_above_the_threshold(tmp_path, capsys):
    f = _trajectories(tmp_path / "t.csv", [("Protein", "A", 5.0), ("Protein", "A", 300.0), ("RNA", "A", 2.0),
                                           ("Protein", "B", 2.0), ("RNA", "B", 1.0), ("Protein", "C", 9e9)])
    acc.main(["--trajectories", f])
    text = capsys.readouterr().out
    assert "Total accumulators found: 1" in text and "\nA " in text and "\nB " not in text and "\nC " not in text
    acc.main(["--trajectories", f, "--threshold", "1000"])
    assert "No accumulators found" in capsys.readouterr().out


def test_accumulators_missing_file_or_column_exits_1(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        acc.main(["--trajectories", str(tmp_path / "none.csv")])
    assert e.value.code == 1 and "not found" in capsys.readouterr().err
    pd.DataFrame({"protein": ["A"]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SystemExit) as e:
        acc.main(["--trajectories", str(tmp_path / "bad.csv")])
    assert e.value.code == 1 and "missing columns" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ subnetworks

def _networks():
    df2 = pd.DataFrame({"GeneID": ["A", "B", "Z"], "Psite": ["S_1", "Y_4", "T_9"],
                        "Kinase": ["{K1, K2}", "{'K1'}", "{Q}"]})
    df4 = pd.DataFrame({"Source": ["A", "T", "B"], "Target": ["B", "K1", "C"], "w": [1, 2, 3]})
    return df2, df4


def test_setlike_parsing_and_formatting():
    assert es.parse_setlike("{B, A, B}") == ["B", "A"]
    assert es.parse_setlike("['x', \"y\"]".strip("[]")) == ["x", "y"]
    assert es.parse_setlike(np.nan) == [] and es.parse_setlike("   ") == [] and es.parse_setlike("{'', }") == []
    assert es.setlike_to_str(["b", "a", "b"]) == "{a, b}"
    assert es.setlike_to_str(["b", "a", "b"], sort_items=False) == "{b, a}"


def test_setlike_parsing_of_a_list_string():
    assert es.parse_setlike("['A','B']") == ["A", "B"]


def test_graph_neighbourhoods():
    G = es.build_merged_graph(*_networks())
    assert G["K1"]["A"]["edge_type"] == "kinase" and G["K1"]["A"]["psite"] == "S_1"
    assert G["A"]["B"]["edge_type"] == "reg"
    assert es.k_hop_nodes_undirected(G, "A", 0) == {"A"} and es.k_hop_nodes_undirected(G, "A", -1) == {"A"}
    assert es.k_hop_nodes_undirected(G, "A", 1) == {"A", "B", "K1", "K2"}
    assert "Z" not in es.weak_component_nodes(G, "A") and es.weak_component_nodes(G, "nope") == {"nope"}
    assert es.max_hops_reachable_in_component(G, "A") == max(
        nx.single_source_shortest_path_length(G.to_undirected(), "A").values())
    assert es.max_hops_reachable_in_component(G, "nope") == 0


@pytest.mark.parametrize("mode", ["all", "smart", "center_only"])
def test_subnetwork_png_label_modes(tmp_path, mode):
    G = es.build_merged_graph(*_networks())
    out = tmp_path / "d" / f"{mode}.png"
    es.save_subnetwork_png(G, "A", {"A", "B", "K1"}, out, shared_nodes={"B"}, label_mode=mode, dpi=40)
    assert out.read_bytes()[:4] == b"\x89PNG"
    with pytest.raises(ValueError, match="empty"):
        es.save_subnetwork_png(G, "A", set(), tmp_path / "e.png")


def test_subnetworks_command(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(es.plt, "savefig", lambda path, **kw: Path(path).write_bytes(b"png"))
    df2, df4 = _networks()
    df2.to_csv(tmp_path / "i2.csv", index=False)
    df4.to_csv(tmp_path / "i4.csv", index=False)
    out = tmp_path / "sub"
    base = ["--input2", str(tmp_path / "i2.csv"), "--input4", str(tmp_path / "i4.csv"), "--outdir", str(out)]
    assert es.main(base + ["--hops", "1", "--zip"]) == 0
    index = pd.read_csv(out / "INDEX.csv").set_index("shared_node")
    assert list(index.index) == ["A", "B", "K1"]  # the nodes present in both networks
    a2 = pd.read_csv(out / "A" / "A_input2.csv")
    assert list(a2["GeneID"]) == ["A", "B"] and list(a2["Kinase"]) == ["{K1, K2}", "{K1}"]
    a4 = pd.read_csv(out / "A" / "A_input4.csv")
    assert list(zip(a4.Source, a4.Target, a4.w)) == [("A", "B", 1)]
    assert index.loc["A", "input4_rows"] == 1 and (out / "A" / "A_graph.png").is_file()
    with zipfile.ZipFile(tmp_path / "sub.zip") as z:
        names = z.namelist()
    assert names[0] == "INDEX.csv" and "A/A_input2.csv" in names and not any(n.endswith(".png") for n in names)
    # B's 1-hop neighbourhood has no K2: the kinase set is rewritten
    assert list(pd.read_csv(out / "B" / "B_input2.csv")["Kinase"]) == ["{K1}", "{K1}"]  # A: {K1, K2} -> {K1}
    assert es.main(base + ["--hops", "auto", "--zip", "--no-sort-kinases"]) == 0  # the zip is replaced
    assert pd.read_csv(out / "INDEX.csv").set_index("shared_node").loc["A", "input4_rows"] == 3
    assert "Done." in capsys.readouterr().out


def test_subnetworks_command_errors(tmp_path, capsys):
    df2, df4 = _networks()
    df2.to_csv(tmp_path / "i2.csv", index=False)
    df4.to_csv(tmp_path / "i4.csv", index=False)
    i2, i4, out = str(tmp_path / "i2.csv"), str(tmp_path / "i4.csv"), str(tmp_path / "o")

    def run(a, b, *extra):
        rc = es.main(["--input2", a, "--input4", b, "--outdir", out, *extra])
        return rc, capsys.readouterr().err

    for args, message in (((i2 + "x", i4), "input2 not found"), ((i2, i4 + "x"), "input4 not found"),
                          ((i2, i4, "--gene-col", "g"), "input2 missing columns"),
                          ((i2, i4, "--source-col", "s"), "input4 missing columns"),
                          ((i2, i4, "--hops", "-1"), "--hops"), ((i2, i4, "--hops", "two"), "--hops")):
        rc, err = run(*args)
        assert rc == 2 and message in err, args
    assert not (tmp_path / "o").exists()


# ------------------------------------------------------------------------------------------------ summary table

def _run_folder(path: Path, meta: dict) -> Path:
    path.mkdir(parents=True)
    (path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_summary_row_and_command(tmp_path, capsys):
    from phoskintime.networkmodel.run.options import OPTIONS

    opt = OPTIONS[0]
    other = f"not-{opt.default}"
    full = _run_folder(tmp_path / "R1", {
        "timestamp": datetime(2000, 1, 1).isoformat(),
        "effective_settings": {"optimizer": "slsqp", "options": {opt.key: other}},
        "multistart": {"selection_rule": "best", "starts": [
            {"selected_best": True, "final_objective": 1.5, "convergence_status": "converged", "accepted": True,
             "kkt_passed": True, "kkt_stationarity": 1e-9, "kkt_residual": 2e-9},
            {"convergence_status": "failed"}, {"convergence_status": "not_converged"},
            {"convergence_status": "near_converged", "accepted": True}]},
        "zero_influence": {"set_by_kinopt_weight": ["c_k[K2]"]},
        "parameter_status": {"identifiability": {"labels": {"a": "estimate (two-sided)"}}}})
    (full / "fitted_params_picked.json").write_text("{}")
    labels = tmp_path / "labels"
    labels.mkdir()
    pd.DataFrame({"label": ["estimate (two-sided) (approximate: near-converged)", "upper limit only",
                            "not assessed"], "fit_inside_interval": [True, True, False]}
                 ).to_csv(labels / "R1_labels.csv", index=False)
    row = st.run_row("x", full, labels)
    assert row["objective"] == 1.5 and row["n_starts"] == 4 and row["converged"] == 1
    assert row["near_converged"] == 1 and row["not_converged"] == 2 and row["accepted"] == 2 and row["kkt_passed"] == 1
    assert json.loads(row["options_not_default"]) == {opt.key: other}
    assert row["set_by_kinopt_weight"] == "c_k[K2] (N32)" and row["wall_time_s"] > 0
    assert (row["upper_only"], row["not_assessed"], row["lower_only"]) == (1, 1, 0)  # two_sided/flat: see below
    assert row["fit_inside_interval"] is False
    from_meta = st.run_row("x", full, None)  # without a labels folder: the labels of the metadata
    assert from_meta["upper_only"] == 0 and "two_sided" in from_meta and "fit_inside_interval" not in from_meta
    bare = _run_folder(tmp_path / "R2", {})
    r2 = st.run_row("y", bare, labels)
    assert r2["n_starts"] == 0 and r2["objective"] is None and np.isnan(r2["wall_time_s"]) and "two_sided" not in r2
    stem = tmp_path / "out" / "summary"
    assert st.main(["--runs", f"first={full}", str(bare), "--out", str(stem), "--labels-dir", str(labels)]) == 0
    table = pd.read_csv(stem.with_suffix(".csv"))
    assert list(table["run"]) == ["first", str(bare)]
    md = stem.with_suffix(".md").read_text().splitlines()
    assert md[0].startswith("| run | optimizer") and len(md) == 4 and "| first | slsqp |" in md[2]
    assert "| 1.5 |" in md[2] and md[2] in capsys.readouterr().out


@pytest.mark.parametrize("label, column", [("estimate (two-sided)", "two_sided"),
                                           ("not identifiable (flat)", "flat")])
def test_summary_counts_two_sided_and_flat_labels(tmp_path, label, column):
    run = _run_folder(tmp_path / "R", {"parameter_status": {"identifiability": {"labels": {"a": label}}}})
    assert st.run_row("x", run, None)[column] == 1


# ------------------------------------------------------------------------------------------------ KinOpt ensemble

def _kinopt_run(folder: Path) -> Path:
    (folder / "General").mkdir(parents=True)
    pd.DataFrame({"start_id": [2, 0, 1, 3], "fun": [1.001, 1.0, 5.0, 1.0005], "accepted": [True, True, True, True]}
                 ).to_csv(folder / "General" / "multistart_summary.csv", index=False)
    return folder


def test_select_members_orders_by_objective_within_the_window(tmp_path):
    run = _kinopt_run(tmp_path)
    assert ke.select_members(str(run), 0.01, None) == [0, 3, 2]
    assert ke.select_members(str(run), 0.01, 2) == [0, 3]
    assert ke.select_members(str(run), 10.0, 0) == [0, 3, 2, 1]


def test_flatten_labels_and_summary(tmp_path):
    pd.DataFrame({"parameter": ["A_i[A]", "A_i[B]", "tau", "x"], "group": ["A_i", "A_i", "A_i_hyper", "tf_pool"]}
                 ).to_csv(tmp_path / "priors_resolved.csv", index=False)
    names = ke._labels(tmp_path)
    assert names == {"A_i": ["A_i[A]", "A_i[B]"]} and ke._labels(tmp_path / "none") == {}
    flat = ke.flatten_parameters({"A_i": [1, 2], "tf_scale": 3.0, "c_k": [4, 5]}, names)
    assert flat == {"A_i[A]": 1.0, "A_i[B]": 2.0, "tf_scale": 3.0, "c_k[0]": 4.0, "c_k[1]": 5.0}
    s = ke.summarise({1: {"a": 1.0, "z": 0.0}, 0: {"a": 3.0, "z": 0.0}}, {1: 2.0, 0: 4.0}).set_index("parameter")
    assert s.loc["a", "mean"] == 2.0 and s.loc["a", "sd"] == pytest.approx(np.sqrt(2))
    assert s.loc["a", "relative_range"] == 1.0 and np.isnan(s.loc["z", "relative_range"])
    one = ke.summarise({0: {"a": 1.0}}, {})
    assert one["sd"].iloc[0] == 0.0 and one.attrs["objective"] == {}


def test_kinopt_ensemble_command(tmp_path, monkeypatch, capsys):
    run = _kinopt_run(tmp_path / "kinopt")
    out = tmp_path / "ens"
    calls = []

    def fake_call(cmd):
        calls.append(cmd)
        member = int(cmd[cmd.index("--kinopt-ensemble-member") + 1])
        folder = Path(cmd[cmd.index("--output-dir") + 1])
        if member == 2:
            return 3  # a failing runner: the member is skipped
        folder.mkdir(parents=True)
        (folder / "fitted_params_picked.json").write_text(json.dumps({"tf_scale": 1.0 + member}))
        starts = [{"selected_best": True, "final_objective": 10.0 + member}] if member == 0 else []
        (folder / "metadata.json").write_text(json.dumps({"multistart": {"starts": starts}}))
        return 0

    monkeypatch.setattr(ke.subprocess, "call", fake_call)
    argv = ["--conf", "c.toml", "--kinopt", "k.xlsx", "--kinopt-run-dir", str(run), "--out", str(out), "--",
            "--cores", "1"]
    assert ke.main(argv) == 0
    assert len(calls) == 3 and calls[0][-2:] == ["--cores", "1"] and "--" not in calls[0]
    table = pd.read_csv(out / "kinopt_ensemble_parameters.csv").set_index("kinopt_start")
    assert list(table.index) == [0, 3] and table.loc[0, "objective"] == 10.0 and np.isnan(table.loc[3, "objective"])
    assert table.loc[3, "tf_scale"] == 4.0
    summary = pd.read_csv(out / "kinopt_ensemble_summary.csv")
    assert summary.loc[0, "mean"] == 2.5
    assert "KinOpt per-start ensemble (2 members: [0, 3])" in (out / "kinopt_ensemble.md").read_text()
    assert "runner exited 3" in capsys.readouterr().out
    calls.clear()
    assert ke.main(argv) == 0 and len(calls) == 1  # finished members are not rerun
    monkeypatch.setattr(ke.subprocess, "call", lambda cmd: 1)
    assert ke.main([*argv[:7], str(tmp_path / "empty")]) == 1
    assert "no member finished" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ the run's config

def _run_made_with(tmp_path, name, conf):
    run = tmp_path / name
    run.mkdir()
    (run / "command.txt").write_text(f"runner.py --conf {conf} --output-dir {run}", encoding="utf-8")
    return run


def test_an_analysis_reads_the_config_its_run_was_made_with(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(analysis.subprocess, "run",
                        lambda cmd, cwd=None, env=None, **kw: seen.update(env=env) or type("R", (), {"returncode": 0})())
    monkeypatch.delenv(analysis.CONFIG_ENV_VAR, raising=False)
    conf = tmp_path / "study.toml"
    conf.write_text("", encoding="utf-8")
    run = _run_made_with(tmp_path, "run", conf)
    for argv in (["--runs", str(run)], ["--runs", f"A={run}"], [f"--results-dir={run}", "--out", "o"],
                 ["--output-dir", str(run)], ["--run", str(run), "--samples", "16"]):
        analysis.run_analysis("summary", argv)
        assert seen["env"][analysis.CONFIG_ENV_VAR] == str(conf), argv
    monkeypatch.setenv(analysis.CONFIG_ENV_VAR, "/mine.toml")  # set by the user: kept
    analysis.run_analysis("summary", ["--runs", str(run)])
    assert seen["env"][analysis.CONFIG_ENV_VAR] == "/mine.toml"


def test_runs_of_different_configs_or_none_leave_the_choice_to_the_user(tmp_path):
    a, b = tmp_path / "a.toml", tmp_path / "b.toml"
    for f in (a, b):
        f.write_text("", encoding="utf-8")
    ra, rb = _run_made_with(tmp_path, "ra", a), _run_made_with(tmp_path, "rb", b)
    assert analysis.analysed_run_config(["--runs", str(ra), str(ra)]) == a
    assert analysis.analysed_run_config(["--runs", str(ra), str(rb)]) is None
    assert analysis.analysed_run_config(["--out", str(ra)]) is None  # not a run option
    assert analysis.analysed_run_config(["--runs", str(tmp_path / "missing")]) is None
    a.unlink()
    assert analysis.analysed_run_config(["--runs", str(ra)]) is None  # the named config is gone
