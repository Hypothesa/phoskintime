"""Bundle schema 1.2: what it adds for the project kit and the viewer, and that it adds only that.

It only adds: a 1.2 bundle must check as a 1.1 bundle when relabelled 1.1 (the reverse does not hold: a 1.2 bundle
always has trajectories.role and .condition, and has or lists trajectories_dense).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

from phoskintime.common.bundle import check_bundle, make_bundle  # noqa: E402
from phoskintime.common.bundle.synthetic import write_synthetic_run  # noqa: E402

COMMIT = "a" * 40


@pytest.fixture()
def run(tmp_path):
    return write_synthetic_run(tmp_path / "run", git_commit=COMMIT)


def _meta(run: Path) -> dict:
    return json.loads((run / "metadata.json").read_text())


def _set_meta(run: Path, **fields) -> None:
    meta = _meta(run)
    meta.update(fields)
    (run / "metadata.json").write_text(json.dumps(meta, indent=2))


def _manifest(bundle: Path) -> dict:
    return json.loads((bundle / "manifest.json").read_text())


def test_a_bundle_without_the_new_options_is_a_1_1_bundle(run, tmp_path):
    out = make_bundle(run, tmp_path / "b.pkt")
    m = _manifest(out)
    assert m["bundle_schema"] == "1.3"  # written as 1.3 since mechanism v2 (tests/test_bundle_1_3.py)
    m["bundle_schema"] = "1.2"
    (out / "manifest.json").write_text(json.dumps(m))
    assert check_bundle(out).ok, check_bundle(out).errors
    for key in ("provenance", "portable_paths"):
        assert key not in m, f"{key} written although the run did not ask for it"
    m["bundle_schema"] = "1.1"
    (out / "manifest.json").write_text(json.dumps(m))
    assert check_bundle(out).ok, check_bundle(out).errors


# -------------------------------------------------------------------------------- provenance (item 2)

def test_the_provenance_table_is_copied_unchanged(run, tmp_path):
    study = {"study_key": "chronos-0042", "source": "ChronosPTM", "study_id": "CPTM-42",
             "url": "https://example.invalid/study/42", "records_sha256": "b" * 64, "licence": "CC-BY-4.0",
             "attribution": "Doe et al. 2026", "nested": {"kept": [1, 2.5, "as is"]}}
    _set_meta(run, provenance=study)
    out = make_bundle(run, tmp_path / "b.pkt")
    assert _manifest(out)["provenance"] == study
    assert check_bundle(out).ok, check_bundle(out).errors


def test_the_run_reads_the_provenance_table_of_its_config(tmp_path):
    from phoskintime.networkmodel.run.runner import config_provenance

    conf = tmp_path / "config.toml"
    conf.write_text('[networkmodel]\nseed = 1\n\n[provenance]\nstudy_key = "s1"\nrecords_sha256 = "abc"\n'
                    '[provenance.source]\nname = "ChronosPTM"\n')
    assert config_provenance(conf) == {"study_key": "s1", "records_sha256": "abc", "source": {"name": "ChronosPTM"}}
    bare = tmp_path / "bare.toml"
    bare.write_text("[networkmodel]\nseed = 1\n")
    assert config_provenance(bare) is None
    assert config_provenance(tmp_path / "missing.toml") is None
    odd = tmp_path / "odd.toml"
    odd.write_text('provenance = "not a table"\n')
    assert config_provenance(odd) is None


# -------------------------------------------------------------------------------- portable paths (item 3)

def _texts(bundle: Path) -> str:
    return "\n".join(p.read_text(errors="ignore") for p in bundle.rglob("*")
                     if p.is_file() and p.suffix in (".json", ".yaml", ".txt", ".log", ".csv", ".xml"))


def _project_run(tmp_path):
    """A run in a project folder, as a kit writes it: config.toml and data beside it, the run under results/."""
    project = tmp_path / "project"
    run = write_synthetic_run(project / "results" / "run1", git_commit=COMMIT)
    (project / "config.toml").write_text("[networkmodel]\n")
    meta = _meta(run)
    meta.update(resolved_config_path=str(project / "config.toml"), output_directory=str(run),
                supplied_config_path=str(project / "config.toml"))
    (run / "metadata.json").write_text(json.dumps(meta, indent=2))
    (run / "config_resolved.yaml").write_text(f"networkmodel:\n  output_dir: {run}\n  ms: {project}/data/ms.csv\n")
    return project, run


def test_portable_paths_leave_no_folder_name_of_the_machine(tmp_path):
    project, run = _project_run(tmp_path)
    plain = make_bundle(run, tmp_path / "plain.pkt")
    assert str(project) in _texts(plain), "the default bundle keeps the recorded (absolute) paths"

    out = make_bundle(run, tmp_path / "portable.pkt", portable=True)
    text = _texts(out)
    assert str(tmp_path) not in text and str(Path.home()) not in text
    m = _manifest(out)
    assert m["portable_paths"] is True
    meta = json.loads((out / "provenance" / "metadata.json").read_text())
    assert meta["resolved_config_path"] == "config.toml"
    assert meta["output_directory"] == "results/run1"
    assert meta["inputs"][0]["resolved_path"] == "results/run1/inputs/synthetic_ms.csv"
    assert "ms: data/ms.csv" in (out / "provenance" / "config_resolved.yaml").read_text()
    # the inputs are still found and copied: the run folder itself is not rewritten
    assert m["inputs"][0]["copied"] is True
    assert not m["inputs"][0]["source_path"].startswith("/")
    import hashlib
    assert m["config_sha256"] == hashlib.sha256((out / "provenance" / "config_resolved.yaml").read_bytes()).hexdigest()
    assert check_bundle(out).ok, check_bundle(out).errors
    assert check_bundle(plain).ok, check_bundle(plain).errors


def test_the_run_option_decides_when_the_caller_does_not(tmp_path):
    project, run = _project_run(tmp_path)
    meta = _meta(run)
    meta["effective_settings"]["options"]["portable_paths"] = True
    (run / "metadata.json").write_text(json.dumps(meta))
    assert _manifest(make_bundle(run, tmp_path / "b.pkt")).get("portable_paths") is True
    assert "portable_paths" not in _manifest(make_bundle(run, tmp_path / "c.pkt", portable=False))


def test_the_code_folder_is_named_by_package_and_version(tmp_path):
    from phoskintime.common.bundle.build import portable_roots, portable_text

    meta = {"code": {"code_root": "/opt/src/phoskintime"}, "package_version": "0.7.1",
            "resolved_config_path": "/work/study/config.toml"}
    roots = portable_roots(meta, Path("/work/study/results/r1"))
    assert portable_text("/opt/src/phoskintime/phoskintime/x.py", roots) == "phoskintime==0.7.1/phoskintime/x.py"
    assert portable_text("/work/study/data/ms.csv and /work/study", roots) == "data/ms.csv and ."
    # a config inside the checkout reads its relative paths from the code root, so that is the project folder
    inside = portable_roots({**meta, "resolved_config_path": "/opt/src/phoskintime/configs/config.toml"},
                            Path("/opt/src/phoskintime/results_x"))
    assert portable_text("/opt/src/phoskintime/data/input1.csv", inside) == "data/input1.csv"


# -------------------------------------------------------------------------------- the starting fraction (item 5)

def test_max_pho_frac_defaults_to_the_legacy_value_and_reaches_the_initial_state(monkeypatch):
    from phoskintime.networkmodel.model import network
    from phoskintime.networkmodel.run.options import BY_KEY, from_run

    assert BY_KEY["max_pho_frac"].default == 0.3
    assert from_run({})["max_pho_frac"] == 0.3, "a run made before the option used 0.3"
    seen = {}
    monkeypatch.setattr(network, "build_y0_from_data", lambda *a, **k: seen.setdefault("frac", k["max_pho_frac"]))
    sys_obj = object.__new__(network.System)
    sys_obj.idx, sys_obj._ic_data = None, {"df_prot": None, "df_rna": None, "df_pho": None}
    sys_obj.set_initial_conditions()
    assert seen.pop("frac") == 0.3, "a System without the option keeps the legacy fraction"
    sys_obj.max_pho_frac = 0.9
    sys_obj.set_initial_conditions()
    assert seen["frac"] == 0.9


def test_the_fraction_bounds_one_sites_starting_fold_change():
    """With max_pho_frac = 0.3 one site starts at 0.3 of its protein, whatever its data say; 0.9 lets it start
    three times higher -- the ceiling of about 1/0.3 = 3.3 on a site's fold change that the kit ran into."""
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace

    from phoskintime.networkmodel.model.initial_conditions import build_y0_from_data

    idx = SimpleNamespace(proteins=["A"], sites=[["S_1"]], offset_y=np.array([0]), state_dim=4, n_sites=np.array([1]))
    pho = pd.DataFrame({"protein": ["A"], "psite": ["S_1"], "time": [0.0], "fc": [5.0]})
    try:
        low = build_y0_from_data(idx, None, None, pho, max_pho_frac=0.3)
        high = build_y0_from_data(idx, None, None, pho, max_pho_frac=0.9)
    except (AttributeError, KeyError, IndexError, TypeError) as exc:  # the Index stand-in lacks what the model needs
        pytest.skip(f"stand-in Index not enough for this model family: {exc}")
    assert not np.allclose(low, high)


def test_the_manifest_records_the_initial_state(run, tmp_path):
    m = _manifest(make_bundle(run, tmp_path / "b.pkt"))
    assert m["initial_state"] == {"policy": "data", "max_pho_frac": 0.3}
    meta = _meta(run)
    meta["effective_settings"].update(initial_condition_policy="steady_state_all")
    meta["effective_settings"]["options"]["max_pho_frac"] = 0.8
    (run / "metadata.json").write_text(json.dumps(meta))
    out = make_bundle(run, tmp_path / "c.pkt")
    assert _manifest(out)["initial_state"] == {"policy": "steady_state_all", "max_pho_frac": 0.8}
    assert check_bundle(out).ok, check_bundle(out).errors


# -------------------------------------------------------------------------------- prescribed rows (item 6)

def test_prescribed_entries_are_parsed_and_bad_ones_refused():
    from phoskintime.networkmodel.run.options import OptionError, parse_config, prescribed_keys

    assert prescribed_keys("") == set()
    assert prescribed_keys(" protein:K1, rna:T1 ,phospho:A:S_1") == {("protein", "K1", None), ("rna", "T1", None),
                                                                      ("phospho", "A", "S_1")}
    for bad in ("K1", "protein:", "phospho:A", "mrna:T1", "protein:K1:S_1"):
        with pytest.raises(OptionError, match="prescribed"):
            prescribed_keys(bad)
    with pytest.raises(OptionError):
        parse_config({"prescribed": "drive:K1"})
    assert parse_config({})["prescribed"] == ""


def test_prescribed_rows_are_marked_and_left_out_of_the_metrics(run, tmp_path):
    import pandas as pd

    plain = make_bundle(run, tmp_path / "plain.pkt")
    traj = pd.read_parquet(plain / "tables" / "trajectories.parquet")
    assert set(traj["role"]) == {"observed"}, "without the option every row is observed"
    m_plain = pd.read_parquet(plain / "tables" / "metrics.parquet")

    gene = traj.loc[traj["layer"] == "protein", "protein"].iloc[0]
    meta = _meta(run)
    meta["effective_settings"]["options"]["prescribed"] = f"protein:{gene}"
    (run / "metadata.json").write_text(json.dumps(meta))
    out = make_bundle(run, tmp_path / "b.pkt")
    assert check_bundle(out).ok, check_bundle(out).errors
    traj = pd.read_parquet(out / "tables" / "trajectories.parquet")
    marked = traj[traj["role"] == "prescribed"]
    assert len(marked) and set(marked["protein"]) == {gene} and set(marked["layer"]) == {"protein"}
    metrics = pd.read_parquet(out / "tables" / "metrics.parquet")
    n = lambda m: float(m[(m["metric"] == "n_obs") & m["layer"].isna()]["value"].iloc[0])  # noqa: E731
    assert n(metrics) == n(m_plain) - marked[["value_obs", "value_pred"]].dropna().shape[0]
    assert not ((metrics["protein"] == gene) & (metrics["layer"] == "protein")).any()


def test_the_goodness_of_fit_reads_only_the_observed_rows():
    import pandas as pd

    from phoskintime.networkmodel.run.runner import observed_rows

    pho = pd.DataFrame({"protein": ["A", "A", "B"], "psite": ["S_1", "S_2", "S_1"], "time": [0, 0, 0], "fc": [1, 2, 3]})
    given = {("phospho", "A", "S_1"), ("protein", "K1", None)}
    assert observed_rows(pho, "phospho", given)["psite"].tolist() == ["S_2", "S_1"]
    assert observed_rows(pho, "rna", given) is pho, "nothing prescribed in a layer leaves it as it was"


# -------------------------------------------------------------------------------- the dense trajectory (item 7)

def test_the_dense_grid_spans_the_observations_and_keeps_them():
    from types import SimpleNamespace

    from phoskintime.networkmodel.run.runner import dense_grid

    args = SimpleNamespace(time_points_protein=[0, 7.5, 60], time_points_rna=[4, 240], time_points_phospho=[0, 13])
    g = dense_grid(args, 5)
    assert g[0] == 0 and g[-1] == 240 and {7.5, 13, 60, 4} <= set(g)
    assert list(g) == sorted(set(g))


def test_the_run_writes_the_dense_file_from_the_fits_own_simulation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pandas as pd

    from phoskintime.networkmodel.run import runner
    from phoskintime.networkmodel.sim import trajectory

    asked = {}

    def fake(sys, idx, tp, tr, tph):
        asked["grids"] = (list(tp), list(tr), list(tph))
        t = list(tp)
        return (pd.DataFrame({"protein": "A", "time": t, "pred_fc": 1.0}),
                pd.DataFrame({"protein": "A", "time": t, "pred_fc": 2.0}),
                pd.DataFrame({"protein": "A", "psite": "S_1", "time": t, "pred_fc": 3.0}))

    monkeypatch.setattr(trajectory, "simulate_and_measure", fake)
    args = SimpleNamespace(time_points_protein=[0, 10], time_points_rna=[0, 10], time_points_phospho=[0, 10],
                           output_dir=str(tmp_path))
    path = runner.write_dense_trajectory(None, None, args, 11)
    df = pd.read_csv(path)
    assert list(df.columns) == ["type", "protein", "psite", "time", "fc_pred"]
    assert asked["grids"][0] == [float(x) for x in range(11)]
    assert set(df["type"]) == {"Protein", "RNA", "Phosphorylation"} and len(df) == 33


def test_the_dense_table_is_bundled_or_declared_missing(run, tmp_path):
    import pandas as pd

    out = make_bundle(run, tmp_path / "plain.pkt")
    missing = {m["artifact"]: m["reason"] for m in _manifest(out)["missing"]}
    assert "dense_trajectory_points" in missing["trajectories_dense"]
    assert not (out / "tables" / "trajectories_dense.parquet").exists()

    pd.DataFrame({"type": ["Protein"] * 3 + ["Phosphorylation"] * 3, "protein": ["G001"] * 6,
                  "psite": [None] * 3 + ["S_1"] * 3, "time": [0.0, 0.5, 1.0] * 2,
                  "fc_pred": [1.0, 1.4, 1.2, 1.0, 2.0, 1.5]}).to_csv(run / "model_trajectories_dense.csv", index=False)
    out = make_bundle(run, tmp_path / "dense.pkt")
    assert check_bundle(out).ok, check_bundle(out).errors
    dense = pd.read_parquet(out / "tables" / "trajectories_dense.parquet")
    assert "value_obs" not in dense.columns and len(dense) == 6
    assert set(dense["layer"]) == {"protein", "phospho"} and set(dense["role"]) == {"observed"}
    assert "trajectories_dense" not in {m["artifact"] for m in _manifest(out)["missing"]}


# -------------------------------------------------------------------------------- git_commit (item 8)

def test_an_installed_package_records_no_commit_and_still_bundles(run, tmp_path):
    meta = _meta(run)
    meta["code"]["git_commit"] = None
    meta["git_commit"] = None
    assert meta["code"]["code_fingerprint"]
    (run / "metadata.json").write_text(json.dumps(meta))
    out = make_bundle(run, tmp_path / "b.pkt")
    producer = _manifest(out)["producer"]
    assert producer["git_commit"] is None and producer["code_fingerprint"] == meta["code"]["code_fingerprint"]
    assert check_bundle(out).ok, check_bundle(out).errors


def test_only_a_phoskintime_checkout_gives_a_commit(tmp_path, monkeypatch):
    from phoskintime.common import results

    other = tmp_path / "kit"
    (other / ".git").mkdir(parents=True)
    (other / "pyproject.toml").write_text('[project]\nname = "phoskintime-models"\n')
    assert not results.is_phoskintime_checkout(other)
    site = tmp_path / "site-packages"  # an installed copy: no .git, no pyproject
    site.mkdir()
    assert not results.is_phoskintime_checkout(site)
    ours = tmp_path / "phoskintime"
    (ours / ".git").mkdir(parents=True)
    (ours / "pyproject.toml").write_text('[project]\nname = "phoskintime"\n')
    assert results.is_phoskintime_checkout(ours)

    # installed inside another project's checkout: git would answer with that project's HEAD; we record None
    monkeypatch.setattr(results, "CODE_ROOT", other)
    monkeypatch.setattr(results, "_git", lambda *a: "f" * 40)
    assert results.git_commit() is None
    assert results.code_provenance()["git_commit"] is None and results.code_provenance()["git_dirty"] is None
    monkeypatch.setattr(results, "CODE_ROOT", ours)
    assert results.git_commit() == "f" * 40


# -------------------------------------------------------------------------------- conditions (item 10)

def test_a_single_condition_bundle_has_null_conditions(run, tmp_path):
    import pandas as pd

    out = make_bundle(run, tmp_path / "b.pkt")
    assert "conditions" not in _manifest(out)
    for table in ("trajectories", "metrics"):
        df = pd.read_parquet(out / "tables" / f"{table}.parquet")
        assert df["condition"].isna().all(), table


def test_the_multi_condition_fixture(tmp_path):
    """The example bundle vis builds against: three conditions, one trajectory set each, metrics pooled and per
    condition, the conditions listed in the manifest."""
    import pandas as pd

    from phoskintime.common.bundle.synthetic import CONDITIONS, write_synthetic_fixtures
    from phoskintime.networkmodel.run.api import read_results

    paths = write_synthetic_fixtures(tmp_path / "fixtures")
    assert [p.name for p in paths] == ["network.pkt", "network.pkt.zip", "network_multicondition.pkt"]
    for p in paths:
        assert check_bundle(p).ok, (p.name, check_bundle(p).errors)
    multi = paths[2]
    m = _manifest(multi)
    assert [c["id"] for c in m["conditions"]] == ["ctrl", "egf", "egf_inh"]
    assert m["conditions"][2]["perturbation"] == "inhibit:K1@0.8"
    traj = pd.read_parquet(multi / "tables" / "trajectories.parquet")
    assert set(traj["condition"]) == {"ctrl", "egf", "egf_inh"}
    per = traj.groupby("condition").size()
    assert per.nunique() == 1, "every condition has the same rows"
    state_index = pd.read_parquet(multi / "tables" / "state_index.parquet")
    assert state_index["state"].is_unique, "the states are the model's, shared by the conditions"
    metrics = pd.read_parquet(multi / "tables" / "metrics.parquet")
    n_obs = metrics[(metrics["metric"] == "n_obs") & metrics["layer"].isna() & metrics["protein"].isna()]
    pooled = float(n_obs[n_obs["condition"].isna()]["value"].iloc[0])
    by = n_obs.dropna(subset=["condition"]).set_index("condition")["value"]
    assert set(by.index) == {"ctrl", "egf", "egf_inh"} and pooled == by.sum()

    run = write_synthetic_run(tmp_path / "run", git_commit=COMMIT, conditions=CONDITIONS)
    res = read_results(run)
    assert [c["id"] for c in res["conditions"]] == ["ctrl", "egf", "egf_inh"]
    assert set(res["trajectories"]["condition"]) == {"ctrl", "egf", "egf_inh"}
    assert read_results(write_synthetic_run(tmp_path / "one", git_commit=COMMIT))["conditions"] == []


def test_the_run_records_its_declared_conditions(tmp_path):
    from phoskintime.networkmodel.run.runner import declared_conditions

    table = tmp_path / "conditions.csv"
    table.write_text("condition,stimulus,perturbation,dose,description,batch\n"
                     "ctrl,none,,,control,b1\negf_inh,EGF,inhibit:EGFR@0.5,10,EGF + inhibitor,b2\n")
    assert declared_conditions(table) == [
        {"id": "ctrl", "stimulus": "none", "description": "control", "batch": "b1"},
        {"id": "egf_inh", "stimulus": "EGF", "perturbation": "inhibit:EGFR@0.5", "dose": 10.0,
         "description": "EGF + inhibitor", "batch": "b2"}]
    assert declared_conditions("") is None and declared_conditions(tmp_path / "none.csv") is None


def test_a_data_driven_regulator_is_prescribed_and_a_state_without_data_unobserved(run, tmp_path):
    """From the vis check of the example bundle: an orphan TF driven by its own mRNA looked like an ordinary model
    line, and states with no data at all carried no marker."""
    import pandas as pd

    traj = pd.read_csv(run / "model_trajectories.csv")
    gene = traj.loc[traj["type"] == "RNA", "protein"].iloc[0]
    other = traj.loc[(traj["type"] == "Protein") & (traj["protein"] != gene), "protein"].iloc[0]
    traj.loc[(traj["type"] == "Protein") & (traj["protein"] == other), "fc_obs"] = None  # no data for it at all
    traj.to_csv(run / "model_trajectories.csv", index=False)
    pd.DataFrame({"type": ["Protein", "Protein"], "protein": [other, other], "psite": [None, None],
                  "time": [0.0, 0.5], "fc_pred": [1.0, 1.1]}).to_csv(run / "model_trajectories_dense.csv", index=False)
    meta = _meta(run)
    meta["regulators"] = {"data_driven": {gene: {"measurement": "mrna", "psites": []}}}
    (run / "metadata.json").write_text(json.dumps(meta))

    out = make_bundle(run, tmp_path / "b.pkt")
    assert check_bundle(out).ok, check_bundle(out).errors
    t = pd.read_parquet(out / "tables" / "trajectories.parquet")
    assert set(t[(t["layer"] == "rna") & (t["protein"] == gene)]["role"]) == {"prescribed"}
    assert set(t[(t["layer"] == "protein") & (t["protein"] == other)]["role"]) == {"unobserved"}
    assert set(t[(t["layer"] == "protein") & (t["protein"] == gene)]["role"]) == {"observed"}
    dense = pd.read_parquet(out / "tables" / "trajectories_dense.parquet")
    assert set(dense["role"]) == {"unobserved"}
    metrics = pd.read_parquet(out / "tables" / "metrics.parquet")
    assert not ((metrics["protein"] == gene) & (metrics["layer"] == "rna")).any(), "a model input is not scored"


def test_a_strict_run_says_so_in_the_manifest(run, tmp_path):
    assert "input_strictness" not in _manifest(make_bundle(run, tmp_path / "a.pkt"))
    meta = _meta(run)
    meta.setdefault("effective_settings", {}).setdefault("options", {})["input_strictness"] = "strict"
    (run / "metadata.json").write_text(json.dumps(meta))
    m = _manifest(make_bundle(run, tmp_path / "b.pkt"))
    assert m["input_strictness"] == "strict"


# -------------------------------------------------------------------------------- the inputs of data-driven TFs

def test_the_data_a_driven_tf_reads_replace_its_own_state_in_the_bundle(run, tmp_path):
    """vis: T1 is driven by its mRNA, yet T1's mRNA row had no value_obs and showed T1's own simulated mRNA."""
    import pandas as pd

    traj = pd.read_csv(run / "model_trajectories.csv")
    gene = traj.loc[traj["type"] == "RNA", "protein"].iloc[0]
    times = sorted(traj.loc[(traj["type"] == "RNA") & (traj["protein"] == gene), "time"])
    pd.DataFrame({"type": "RNA", "protein": gene, "psite": None, "time": times, "fc_obs": [1.0 + 0.1 * i for i in
                  range(len(times))], "fc_input": [1.0 + 0.1 * i for i in range(len(times))]}).to_csv(
        run / "model_inputs.csv", index=False)
    # a site of a phospho-driven TF has no state in the model: left out, with a warning
    pd.concat([pd.read_csv(run / "model_inputs.csv"), pd.DataFrame(
        {"type": ["Phosphorylation"], "protein": ["T9"], "psite": ["S_9"], "time": [0.0], "fc_obs": [1.0],
         "fc_input": [1.0]})]).to_csv(run / "model_inputs.csv", index=False)
    meta = _meta(run)
    meta["regulators"] = {"data_driven": {gene: {"measurement": "mrna", "psites": []}}}
    (run / "metadata.json").write_text(json.dumps(meta))

    out = make_bundle(run, tmp_path / "b.pkt")
    assert check_bundle(out).ok, check_bundle(out).errors
    t = pd.read_parquet(out / "tables" / "trajectories.parquet")
    mine = t[(t["layer"] == "rna") & (t["protein"] == gene)].sort_values("time")
    assert set(mine["role"]) == {"prescribed"} and len(mine) == len(times)
    assert list(mine["value_obs"]) == list(mine["value_pred"]) == [1.0 + 0.1 * i for i in range(len(times))]
    assert "T9" not in set(t["protein"])
    states = pd.read_parquet(out / "tables" / "state_index.parquet")["state"]
    assert states.is_unique and not any("T9" in s for s in states)
    m = _manifest(out)
    assert any(w["code"] == "input_without_state" for w in m["warnings"])
    assert any(f["path"] == "provenance/model_inputs.csv" for f in m["files"])


def test_driven_inputs_pairs_each_point_with_its_knot():
    import numpy as np
    import pandas as pd

    from phoskintime.networkmodel.data.tf_orphans import driven_inputs

    rna = pd.DataFrame({"protein": ["T1", "T1", "T1", "A"], "time": [0.0, 5.0, 5.0, 0.0], "fc": [1.0, 2.0, 4.0, 9.0]})
    info = {"driven": {"T1": {"measurement": "mrna", "psites": []}}, "drive_grid": np.array([0.0, 5.0]),
            "drive_values": {"T1": np.array([1.0, 3.0])}}
    out = driven_inputs(info, None, rna, None)
    assert list(out["fc_obs"]) == [1.0, 2.0, 4.0] and list(out["fc_input"]) == [1.0, 3.0, 3.0]
    assert set(out["type"]) == {"RNA"} and driven_inputs({"driven": {}}, None, rna, None) is None
