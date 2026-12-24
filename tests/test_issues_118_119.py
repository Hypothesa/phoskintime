"""Issues #118 and #119 (phoskintime-models facade report): one test per finding."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.study_synthetic import write_study

GRIDS = {"protein": [0.0, 10.0, 60.0], "rna": [0.0, 30.0, 120.0], "phospho": [0.0, 5.0, 30.0]}


# ---- P-24: a draw from the prior without data takes its grids -----------------------------------------------------
def test_a_draw_takes_its_time_grids_and_records_them(tmp_path):
    from phoskintime.networkmodel.model import unfitted as U
    from tests.test_unfitted import VALUES, _example_edges, _mechanism

    kin, tf = _example_edges()
    given = {g: v for g, v in VALUES.items() if g not in ("A_i", "D_i")}
    prov = {g: "estimate" for g in given}
    m = U.build(_mechanism(tmp_path), kin, tf, parameters=given, provenance=prov,
                draw=U.Draw(seed=7, time_points=GRIDS))
    assert m.manifest["parameters"]["draw"]["time_points"] == GRIDS
    with pytest.raises(U.UnfittedError, match=r"fewer than two distinct points in \['protein'\].*time_points="):
        U.build(_mechanism(tmp_path), kin, tf, parameters=given, provenance=prov,
                draw=U.Draw(seed=7, time_points={**GRIDS, "protein": [0.0, 0.0]}))
    with pytest.raises(U.UnfittedError, match="no grid"):
        U.build(_mechanism(tmp_path), kin, tf, parameters=given, provenance=prov,
                draw=U.Draw(seed=7, time_points={"protein": [0, 1]}))


def test_a_draw_without_grids_names_them(monkeypatch):
    from phoskintime.networkmodel.model import unfitted as U
    from phoskintime.networkmodel.run import config

    monkeypatch.setattr(config, "TIME_POINTS_PROTEIN", np.array([]))
    with pytest.raises(U.UnfittedError, match=r"selected config's \[networkmodel.timepoints\].*'protein'"):
        U._draw_grids(None)


def test_build_model_passes_the_grids_only_with_a_draw():
    from phoskintime.networkmodel.run import api

    with pytest.raises(ValueError, match="time_points"):
        api.build_model("m.toml", "kin.csv", parameters={}, provenance={}, time_points=GRIDS)


# ---- P-26: the default priors file is found in a wheel too ---------------------------------------------------------
def test_the_draw_reads_the_shipped_priors_file():
    import inspect

    from phoskintime.networkmodel.model import unfitted as U

    assert "default_prior_file()" in inspect.getsource(U.draw_from_prior)
    assert "MODELS_DIR" not in inspect.getsource(U.draw_from_prior)


# ---- P-23: the study's own priors file --------------------------------------------------------------------------------
def test_the_study_priors_file_is_the_one_the_run_reads(tmp_path):
    from phoskintime.study import load
    from phoskintime.study.materialize import materialize, study_prior_file

    root = write_study(tmp_path / "s")
    assert study_prior_file(root, "priors_lognormal.toml") == (root / "priors_lognormal.toml").resolve()
    assert study_prior_file(root, "../elsewhere.toml") is None and study_prior_file(root, "") is None
    (tmp_path / "elsewhere.toml").write_text("x")
    assert study_prior_file(root, "../elsewhere.toml") is None, "outside the folder"
    for hidden in ("results/p.toml", ".cache/p.toml"):  # a run does not copy these folders
        (root / hidden).parent.mkdir(exist_ok=True)
        (root / hidden).write_text("x")
        assert study_prior_file(root, hidden) is None
    run = tmp_path / "run"
    conf = materialize(load(root), run)
    text = conf.read_text(encoding="utf-8")
    want = str(run / "study" / "folder" / "priors_lognormal.toml")
    assert f'prior_file = "{want}"' in text
    rec = json.loads((run / "study" / "study.json").read_text(encoding="utf-8"))
    assert rec["config_set"]["prior_file"] == "folder/priors_lognormal.toml"


def test_a_priors_file_outside_the_folder_is_a_warning(tmp_path):
    import tomlkit

    from phoskintime.study import load

    root = write_study(tmp_path / "s")
    cfg = tomlkit.parse((root / "config.toml").read_text(encoding="utf-8"))
    cfg["networkmodel"]["prior_file"] = "priors_none_here.toml"
    (root / "config.toml").write_text(tomlkit.dumps(cfg), encoding="utf-8")
    assert any("priors_none_here.toml" in w and "shipped" in w for w in load(root).warnings)
    (tmp_path / "outside.toml").write_text((root / "priors_lognormal.toml").read_text())
    cfg["networkmodel"]["prior_file"] = "../outside.toml"  # a file, but not one of the folder
    (root / "config.toml").write_text(tomlkit.dumps(cfg), encoding="utf-8")
    assert any("../outside.toml" in w and "shipped" in w for w in load(root).warnings)


# ---- P-22: compare_runs over several conditions -------------------------------------------------------------------------
def test_a_run_with_conditions_counts_the_rows_of_each(tmp_path):
    from phoskintime.networkmodel.analysis.compare import criteria
    from tests.test_compare import _run

    d = _run(tmp_path / "c", nll=10.0)
    fit = json.loads((d / "model_spec" / "fit.json").read_text())
    fit["breakdown"] = {"sigma_mrna": 0.1}  # several conditions: the counts are per condition
    fit["per_condition"] = {"ctrl": {"n_mrna": 30, "n_protein": 20}, "tgfb": {"n_mrna": 30, "n_protein": 20}}
    (d / "model_spec" / "fit.json").write_text(json.dumps(fit))
    r = criteria(d)
    assert r["n"] == 100 and r["conditions"] == 2 and r["nll"] == 10.0


# ---- P-27: sensitivity(site) of observables <state>__<reduction> ---------------------------------------------------------
def _model_with_sensitivity(tmp_path, observables):
    from phoskintime.facade import Model
    from phoskintime.networkmodel.sim.sensitivity import BY_OBSERVABLE_CSV

    m = Model.__new__(Model)
    m.root, m.run_dir = tmp_path, tmp_path / "run"
    m.run_dir.mkdir(parents=True)
    pd.DataFrame({"Parameter": ["a"] * len(observables), "observable": observables,
                  "mu_star": np.arange(len(observables), dtype=float), "sigma": 0.1}).to_csv(
        m.run_dir / BY_OBSERVABLE_CSV, index=False)
    return m


def test_a_site_matches_its_reduced_observables(tmp_path):
    m = _model_with_sensitivity(tmp_path, ["X_P1_S_1__mean", "X_P1_S_1__max", "X_P1_S_2__mean"])
    assert m.sensitivity("P1_S_1")["observable"].tolist() == ["X_P1_S_1__mean"]  # mean by default
    assert m.sensitivity("P1_S_1", reduction="max")["observable"].tolist() == ["X_P1_S_1__max"]
    assert m.sensitivity("X_P1_S_1")["observable"].tolist() == ["X_P1_S_1__mean"]
    assert m.sensitivity("X_P1_S_2__mean")["observable"].tolist() == ["X_P1_S_2__mean"]
    with pytest.raises(KeyError, match="reductions mean, max, min, last"):
        m.sensitivity("P1_S_1", reduction="last")
    one = _model_with_sensitivity(tmp_path / "b", ["X_P1_S_1__max"])
    assert one.sensitivity("P1_S_1")["observable"].tolist() == ["X_P1_S_1__max"]  # the only one there is


# ---- P-21: a finished run is read with its own config --------------------------------------------------------------------
def test_a_run_is_rebuilt_with_its_own_config_and_the_selection_is_restored(tmp_path):
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.run import config as rc

    text = Path(rc.current().path).read_text(encoding="utf-8")
    conf, other = tmp_path / "config.toml", tmp_path / "other.toml"
    conf.write_text(text, encoding="utf-8")
    other.write_text(text, encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    (run / "command.txt").write_text(f"python -m phoskintime.networkmodel.run.runner --conf {conf}\n")
    before = rc.selected()
    try:
        rc.use(str(other))  # an earlier selection (a check, a problem, build_model) does not win
        with api.run_config_of(run) as cfg:
            assert cfg.path == str(conf) and rc.selected().path == str(conf)
        assert rc.selected().path == str(other), "the selection before the block is restored"
        bare = tmp_path / "bare"
        bare.mkdir()
        with api.run_config_of(bare) as cfg:  # no command.txt: the current selection stands
            assert cfg is None and rc.selected().path == str(other)
    finally:
        rc._CURRENT = before


def test_reading_a_run_does_not_load_its_config(tmp_path):
    """Plain reads (tables, parameters) read files only: a run whose config this version refuses is still read."""
    import inspect

    from phoskintime.facade import Model

    assert "run_config_of" not in inspect.getsource(Model._run.fget)


# ---- Model.fit(**settings) ----------------------------------------------------------------------------------------------------
def test_runner_settings_by_name():
    from phoskintime.facade import runner_settings

    assert runner_settings(fit_evaluations_per_parameter=500, sensitivity=True, sensitivity_by_observable=True,
                           cores=2) == ["--fit-evaluations-per-parameter", "500", "--sensitivity",
                                        "--sensitivity-by-observable", "true", "--cores", "2"]
    with pytest.raises(TypeError, match="takes only True.*config.toml"):
        runner_settings(sensitivity=False)  # a switch cannot turn off what the config turns on
    with pytest.raises(TypeError, match="did you mean observation_model"):
        runner_settings(observation_modl="x")
    with pytest.raises(TypeError, match="set by the study folder"):
        runner_settings(ms="a.csv")
    with pytest.raises(TypeError, match="switch"):
        runner_settings(sensitivity="yes")
    assert runner_settings(sensitivity_by_observable=False) == ["--sensitivity-by-observable", "false"]


# ---- P-8: a script read from standard input ------------------------------------------------------------------------------------
def test_a_pool_from_a_script_on_stdin_says_why(tmp_path):
    code = ("from phoskintime.common.workers import require_importable_main\n"
            "try:\n    require_importable_main('spawn')\nexcept RuntimeError as e:\n    print('refused:', e)\n")
    out = subprocess.run([sys.executable, "-"], input=code, capture_output=True, text=True, cwd=tmp_path,
                         timeout=120)
    assert "refused:" in out.stdout and "if __name__" in out.stdout, out.stderr
    script = tmp_path / "s.py"
    script.write_text(code + "print('fine')\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    assert "refused" not in out.stdout and "fine" in out.stdout, out.stderr


# ---- P-10: the template shows exports --------------------------------------------------------------------------------------------
def test_a_new_study_shows_its_exports(tmp_path):
    import tomllib

    from phoskintime.study.template import init

    conf = init(tmp_path / "new")
    cfg = tomllib.loads(conf.read_text(encoding="utf-8"))
    assert cfg["networkmodel"]["exports"] == "all"
    assert str(tmp_path) not in (tmp_path / "new" / "README.md").read_text(encoding="utf-8")


# ---- P-15: no KinOpt/TFOpt warning without them ------------------------------------------------------------------------------------
def test_a_study_without_kinopt_or_tfopt_has_no_warning_about_them(tmp_path):
    from phoskintime import study

    warns = study.check(write_study(tmp_path / "s"))["validation"]["warnings"]
    assert not [w for w in warns if w.startswith(("kinopt:", "tfopt:"))], warns


# ---- P-16 / P-9 / P-13: what a bundle carries -----------------------------------------------------------------------------------------
def test_a_network_by_reference_keeps_only_counts_of_its_edges():
    from phoskintime.common.bundle.build import edges_by_count

    meta = {"regulators": {"dropped_edges": [["T1", "P2", "orphan"], ["T1", "P3", "orphan"]],
                           "kinases_without_data": {"dropped_edges": [["P1", "S_1", "K9"]]},
                           "zero_weight_edges": {"threshold": 1e-12, "kinase": [["P1_S_1", "K2", 0.0]], "tf": []},
                           "policy": "drop"}}
    out = json.loads(edges_by_count(json.dumps(meta).encode()))["regulators"]
    assert out["dropped_edges"] == {"n_edges": 2, "regulators": ["T1"]}
    assert out["kinases_without_data"]["dropped_edges"] == {"n_edges": 1, "regulators": ["K9"]}
    assert out["zero_weight_edges"]["kinase"] == {"n_edges": 1, "regulators": ["K2"]}
    assert out["zero_weight_edges"]["tf"] == {"n_edges": 0, "regulators": []} and out["policy"] == "drop"
    assert "P2" not in json.dumps(out)


def test_a_study_run_is_portable_relative_to_its_folder(tmp_path):
    from phoskintime.common.bundle.build import portable_roots, portable_text

    study_root = tmp_path / "s"
    run = study_root / "results" / "r1"
    (run / "study").mkdir(parents=True)
    (run / "study" / "study.json").write_text(json.dumps({"folder": str(study_root)}))
    meta = {"code": {"code_root": "/opt/src/phoskintime"}, "package_version": "0.8.0",
            "resolved_config_path": str(run / "study" / "config.toml")}
    roots = portable_roots(meta, run)
    assert portable_text(f"{study_root}/data.xlsx and {run}/study/config.toml", roots) == \
        "data.xlsx and results/r1/study/config.toml"
    outside = tmp_path / "elsewhere" / "r2"
    (outside / "study").mkdir(parents=True)
    (outside / "study" / "study.json").write_text(json.dumps({"folder": str(study_root)}))
    roots = portable_roots({**meta, "resolved_config_path": str(outside / "study" / "config.toml")}, outside)
    assert portable_text(f"{study_root}/data.xlsx", roots) == "<study>/data.xlsx"


# ---- P-19: a rebuild is compared without its build time -------------------------------------------------------------------------------
def test_a_rebuilt_manifest_is_the_same_build_but_for_its_time(tmp_path):
    from phoskintime.study.folder import _same_build

    kept = json.dumps({"ptmweave_version": "0.3.1", "created": "2026-12-22T10:00:00", "counts": {"edges": 3}}).encode()
    rebuilt = tmp_path / "manifest.json"
    rebuilt.write_text(json.dumps({"ptmweave_version": "0.3.1", "created": "2026-12-24T09:00:00",
                                   "counts": {"edges": 3}}))
    sha = hashlib.sha256(kept).hexdigest()
    assert _same_build(kept, sha, rebuilt)
    assert not _same_build(kept, "0" * 64, rebuilt), "the kept manifest must be the reference's"
    rebuilt.write_text(json.dumps({"ptmweave_version": "0.3.1", "created": "x", "counts": {"edges": 4}}))
    assert not _same_build(kept, sha, rebuilt)
    assert not _same_build(None, sha, rebuilt)


def test_a_rebuild_with_a_new_build_time_is_accepted_and_stays_accepted(tmp_path):
    """P-19 end to end: the build command writes its own `created`; the copy loads after the rebuild, and again."""
    import shutil

    from phoskintime.study import load
    from phoskintime.study.materialize import materialize
    from tests.study_synthetic import write_network

    root = write_study(tmp_path / "s", network=False)
    shutil.rmtree(root / "network", ignore_errors=True)
    write_network(root / "network", csv=True)
    script = tmp_path / "build_net.py"  # stands in for `ptmweave build ... -o network`, with its build time
    script.write_text("import json, sys, time\nsys.path.insert(0, sys.argv[1])\nfrom pathlib import Path\n"
                      "from tests.study_synthetic import write_network\nwrite_network(Path('network'), csv=True)\n"
                      "m = Path('network/manifest.json'); d = json.loads(m.read_text())\n"
                      "d['created'] = repr(time.time())\nm.write_text(json.dumps(d))\n")
    build = f"{sys.executable} {script} {Path(__file__).resolve().parents[1]}"
    subprocess.run(build.split(), cwd=root, check=True)  # the folder's network, made by the same command
    cfg = root / "config.toml"
    text = cfg.read_text().replace('network = "none"\n', "")
    cfg.write_text(text.replace("[study]\n", f"[study]\nnetwork_storage = \"reference\"\n"
                                             f"network_build = {json.dumps(build)}\n", 1))
    materialize(load(root), tmp_path / "run")
    got = tmp_path / "got"
    shutil.copytree(tmp_path / "run" / "study" / "folder", got)
    first = load(got, rebuild_network=True)  # a new `created`: accepted
    assert first.network_record["storage"] == "reference"
    load(got)  # the tables are there now, and the folder still matches its reference


def test_the_kinopt_and_tfopt_comparisons_and_their_warnings_keep_only_counts():
    from phoskintime.common.bundle.build import edge_counts, metadata_warnings

    meta = {"inputs_report": {
        "tfopt_tf_edges": {"status": "mismatch_allowed", "only_tfopt": [["T1", "P2"]], "only_phoskintime": []},
        "kinopt_kinase_fallback": {"status": "mismatch_allowed", "only_kinopt": [["P3", "S_1", "K1"]],
                                   "only_phoskintime": [], "expected": [["P4", "S_2", "K2"], ["P4", "T_3", "K2"]]}}}
    out = edge_counts(meta)
    assert out["inputs_report"]["tfopt_tf_edges"]["only_tfopt"] == {"n_edges": 1, "regulators": ["T1"]}
    assert out["inputs_report"]["kinopt_kinase_fallback"]["expected"]["n_edges"] == 2
    assert meta["inputs_report"]["tfopt_tf_edges"]["only_tfopt"] == [["T1", "P2"]], "the run's record is not changed"
    text = json.dumps(metadata_warnings(out))
    assert "P2" not in text and "P3" not in text and "P4" not in text
    assert "2 kinase edge(s)" in text


def test_the_build_command_takes_the_grids_of_a_draw(tmp_path):
    from typer.testing import CliRunner

    from phoskintime.config.cli import app
    from tests.test_unfitted import VALUES, _example_edges, _mechanism

    kin, _ = _example_edges()
    kin.to_csv(tmp_path / "kin.csv", index=False)
    (tmp_path / "p.toml").write_text("provenance = \"estimate\"\n[values]\n"
                                     + "".join(f"{k} = {v}\n" for k, v in VALUES.items() if k != "A_i"))
    args = ["build", "--mechanism", str(_mechanism(tmp_path)), "--kinase-edges", str(tmp_path / "kin.csv"),
            "--parameters", str(tmp_path / "p.toml"), "--out", str(tmp_path / "m"), "--draw-from-prior", "--seed",
            "3", *[a for k, v in GRIDS.items() for a in ("--time-points", f"{k}={','.join(map(str, v))}")]]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 0, res.output
    man = json.loads((tmp_path / "m" / "manifest.json").read_text())
    assert man["parameters"]["draw"]["time_points"] == GRIDS
    res = CliRunner().invoke(app, args[:-2] + ["--time-points", "mrna=0,1"])
    assert res.exit_code == 1 and "LAYER=t1,t2" in res.output
