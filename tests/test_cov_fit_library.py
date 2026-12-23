"""The library interface (phoskintime.networkmodel.run.api), the ``phoskintime`` command line and the shared helpers (common, config,
config_loader) on synthetic inputs."""
from __future__ import annotations

from phoskintime.networkmodel.run.example import example_config_text
import io
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from phoskintime import common
import phoskintime.config.cli as cli
from phoskintime.common import results
from phoskintime.common.frechet import frechet_distance
from phoskintime.common.utils import tables
from phoskintime.config import logconf
from phoskintime.networkmodel.run import api
from phoskintime.networkmodel import sim
from phoskintime.networkmodel.sim import conformance
from tests.cov_fit_helpers import ROOT, isolated_runtime

GOLDEN = conformance.GOLDEN / "distributive.xml"


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return api.write_example(tmp_path_factory.mktemp("cov_fit_api") / "project", n_starts=1, cores=1)


# --------------------------------------------------------------------------------------------------------------- api
def test_load_config_reads_the_networkmodel_table(project):
    cfg = api.load_config(project)
    assert cfg["n_starts"] == 1 and cfg["_config_path"] == str(project)
    assert api.load_config()["_config_path"] == str(ROOT / "configs" / "config.toml")


def test_validation_of_a_good_and_of_broken_inputs(project, tmp_path):
    with isolated_runtime():
        good = api.validate_inputs(project)
        assert good.ok and not good.errors and good.counts
        missing = api.validate_inputs(project, ["--kinase-net", tmp_path / "no.csv", "--rna", tmp_path / "no_rna.csv",
                                                "--kinopt", tmp_path / "no.xlsx"])
        assert not missing.ok
        assert any(e.startswith("kinase_net: file not found") for e in missing.errors)
        assert any(e.startswith("rna: file not found") for e in missing.errors)
        assert any(w.startswith("kinopt:") and "alpha = 1.0" in w for w in missing.warnings)
        bad = tmp_path / "bad.xlsx"
        pd.DataFrame({"Gene": ["A"]}).to_excel(bad, sheet_name="Alpha Values", index=False)
        broken = api.validate_inputs(project, ["--tfopt", bad])
        assert not broken.ok and any(e.startswith("tfopt:") for e in broken.errors)
        mech = api.validate_inputs(project, ["--mechanism", tmp_path / "nothing.toml"])
        assert not mech.ok and any(e.startswith("mechanism:") for e in mech.errors)
        options = api.validate_inputs(project, ["--cores", "many"])
        assert not options.ok and options.errors[0].startswith("invalid options")
        absent = api.validate_inputs(tmp_path / "no_config.toml")
        assert not absent.ok and "no_config.toml" in absent.errors[0]
        empty_net = tmp_path / "net.csv"
        empty_net.write_text("a,b\n1,2\n")
        unbuildable = api.validate_inputs(project, ["--kinase-net", empty_net])
        assert not unbuildable.ok and unbuildable.errors[0].startswith("the network cannot be built")


def test_validation_names_a_missing_fit_engine(project):
    from phoskintime.networkmodel.fit import fit_pypesto

    if fit_pypesto.available() is None:
        pytest.skip("AMICI and pyPESTO are installed")
    with isolated_runtime():
        rep = api.validate_inputs(project, ["--fit-engine", "pypesto"])
    assert not rep.ok and any("pixi run -e amici" in e for e in rep.errors)


def test_run_calls_the_runner_and_returns_the_run_folder(project, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(api.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    out = api.run(project, tmp_path / "o", ["--seed", 4], log=tmp_path / "log.txt")
    cmd, kw = calls[0]
    assert out == (tmp_path / "o").resolve() and (tmp_path / "log.txt").is_file() and kw["check"]
    assert cmd[1:3] == ["-m", "phoskintime.networkmodel.run.runner"] and cmd[cmd.index("--seed") + 1] == "4"
    assert kw["env"]["PYTHONPATH"].startswith(str(ROOT))
    configured = project.parent / api.load_config(project)["output_dir"]  # relative to the config's folder (N37)
    assert api.run(project) == configured.resolve()
    assert "--output-dir" not in calls[1][0] and calls[1][1]["stderr"] is None
    relative = tmp_path / "rel.toml"
    relative.write_text('[networkmodel]\noutput_dir = "results_rel"\n')
    stream = io.StringIO()
    assert api.run(relative, log=stream) == (tmp_path / "results_rel").resolve()  # the config's folder (N37)
    assert calls[2][1]["stderr"] == subprocess.STDOUT


def test_simulate_takes_experiments_or_a_preset(tmp_path):
    with pytest.raises(ValueError, match="either experiments or a preset"):
        api.simulate(GOLDEN)
    with pytest.raises(ValueError, match="either experiments or a preset"):
        api.simulate(GOLDEN, sim.Experiment("t"), preset="timecourse")
    res = api.simulate(sim.load(GOLDEN), preset="knockout", target="MAPK1", times=(0, 5), out=tmp_path / "x.pke.zip")
    assert res.experiments[0].name == "knockout_MAPK1" and (tmp_path / "x.pke.zip").is_file()


# --------------------------------------------------------------------------------------------------------------- cli
def test_commands_run_their_module_in_a_subprocess(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.sp, "call", lambda cmd, cwd, env: calls.append(cmd) or 5)
    r = CliRunner()
    for argv, module in ((["prep"], ["phoskintime.processing.cleanup"]), (["run", "--x"], ["phoskintime.networkmodel.run.runner", "--x"]),
                         (["networkmodel", "--y"], ["phoskintime.networkmodel.run.runner", "--y"]),
                         (["simulate", "show", "b"], ["phoskintime.networkmodel.sim", "show", "b"]),
                         (["simulate"], ["phoskintime.networkmodel.sim", "--help"])):
        res = r.invoke(cli.app, argv)
        assert res.exit_code == 5, (argv, res.output)
        assert calls[-1][1:] == ["-m", *module]


def test_validate_command(project, monkeypatch):
    seen = {}

    def fake(conf, extra):
        seen["args"] = (Path(conf), list(extra))
        return api.ValidationReport(not extra, ["broken"] if extra else [], ["careful"], {"n": 3})

    monkeypatch.setattr(api, "validate_inputs", fake)
    r = CliRunner()
    res = r.invoke(cli.app, ["validate", "--conf", str(project), "-v"])
    assert res.exit_code == 0 and "warning: careful" in res.output and '"n": 3' in res.output
    assert res.output.strip().endswith("ok")
    res = r.invoke(cli.app, ["validate", "--conf", str(project), "--seed", "1"])
    assert res.exit_code == 1 and "INVALID" in res.output and seen["args"][1] == ["--seed", "1"]


def test_app_analyze_and_export_commands(tmp_path, monkeypatch):
    from phoskintime.networkmodel import analysis, exchange
    from phoskintime.networkmodel.app import server

    served = []
    monkeypatch.setattr(server, "serve", lambda **kw: served.append(kw) or 0)
    monkeypatch.setattr(analysis, "run_analysis", lambda name, args: 3 if (name, args) == ("summary", ["--x"]) else 9)
    monkeypatch.setattr(exchange, "run_export", lambda name, args: 4 if (name, args) == ("petab", ["--y"]) else 9)
    r = CliRunner()
    assert r.invoke(cli.app, ["app", "--port", "0", "--no-browser", "--workspace", str(tmp_path)]).exit_code == 0
    assert served == [{"port": 0, "open_browser": False, "workspace": tmp_path, "source": None}]
    run = tmp_path / "run"
    run.mkdir()
    assert r.invoke(cli.app, ["app", str(run), "--no-browser"]).exit_code == 0
    assert served[-1]["source"] == run
    monkeypatch.setattr(server, "serve", lambda **kw: 2)  # a run the app cannot open
    assert r.invoke(cli.app, ["app", str(run), "--no-browser"]).exit_code == 2
    assert r.invoke(cli.app, ["analyze", "summary", "--x"]).exit_code == 3
    assert r.invoke(cli.app, ["export", "petab", "--y"]).exit_code == 4
    res = r.invoke(cli.app, ["export", "nope"])
    assert res.exit_code == 2 and "unknown export" in res.output


def test_exchange_run_export_refuses_an_unknown_name(monkeypatch):
    from phoskintime.networkmodel import analysis, exchange

    with pytest.raises(KeyError, match="known: sbml, petab, standards"):
        exchange.run_export("nope")
    seen = []
    monkeypatch.setattr(analysis, "run_module", lambda module, argv, **kw: seen.append((module, list(argv))) or 0)
    assert exchange.run_export("sbml", ["--help"]) == 0
    assert seen == [("phoskintime.networkmodel.exchange.sbml", ["--help"])]


def test_bundle_commands(tmp_path):
    from phoskintime.common.bundle.synthetic import write_synthetic_run

    r = CliRunner()
    run = write_synthetic_run(tmp_path / "syn", git_commit="b" * 40)
    res = r.invoke(cli.app, ["bundle", "create", str(run), "--out", str(tmp_path / "b.pkt")])
    assert res.exit_code == 0 and "(ok)" in res.output, res.output
    res = r.invoke(cli.app, ["bundle", "verify", str(tmp_path / "b.pkt")])
    assert res.exit_code == 0 and res.output.strip().endswith("ok")
    res = r.invoke(cli.app, ["bundle", "inspect", str(tmp_path / "b.pkt")])
    manifest = json.loads((tmp_path / "b.pkt" / "manifest.json").read_text())
    assert res.exit_code == 0 and manifest["bundle_id"] in res.output and "table" in res.output
    for item in manifest.get("missing", []):
        assert item["artifact"] in res.output
    res = r.invoke(cli.app, ["bundle", "create", str(run), "--out", str(tmp_path / "b.pkt")])
    assert res.exit_code == 2 and "[bundle]" in res.output  # the output exists
    assert r.invoke(cli.app, ["bundle", "create"]).exit_code != 0
    (tmp_path / "b.pkt" / "extra.txt").write_text("unlisted")
    res = r.invoke(cli.app, ["bundle", "verify", str(tmp_path / "b.pkt")])
    assert res.exit_code == 1 and "INVALID" in res.output and "extra.txt" in res.output


def test_a_written_bundle_that_fails_the_check_exits_1(tmp_path, monkeypatch):
    import phoskintime.common.bundle

    monkeypatch.setattr(phoskintime.common.bundle, "make_bundle", lambda *a, **k: tmp_path / "x")
    monkeypatch.setattr(phoskintime.common.bundle, "check_bundle", lambda p: SimpleNamespace(ok=False, errors=["bad file"]))
    res = CliRunner().invoke(cli.app, ["bundle", "create", str(tmp_path)])
    assert res.exit_code == 1 and "error: bad file" in res.output


def test_synthetic_fixtures_command(tmp_path):
    res = CliRunner().invoke(cli.app, ["bundle", "create", "--synthetic-fixtures", "--out", str(tmp_path / "fx")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "fx" / "network.pkt.zip").is_file()


def test_clean_removes_caches_and_reports_what_it_cannot(tmp_path, monkeypatch):
    for rel in ("a/__pycache__/x.pyc", "a/y.nbc", "build/z", ".pixi/build/keep", "a/keep.py"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    real = cli.shutil.rmtree

    def rmtree(path):
        if Path(path).name == "build":
            raise OSError("locked")
        real(path)

    monkeypatch.setattr(cli.shutil, "rmtree", rmtree)
    res = CliRunner().invoke(cli.app, ["clean"])
    assert "Error deleting" in res.output and "locked" in res.output and "Cleaned up 2 " in res.output
    assert (tmp_path / ".pixi" / "build" / "keep").is_file() and (tmp_path / "a" / "keep.py").is_file()
    assert not (tmp_path / "a" / "__pycache__").exists() and not (tmp_path / "a" / "y.nbc").exists()


# ------------------------------------------------------------------------------------------------------------ common
@pytest.mark.parametrize("seconds, text", [(12, "12.00 sec"), (150, "2.50 min"), (4320, "1.20 hr")])
def test_format_duration(seconds, text):
    assert common.format_duration(seconds) == text


def _frechet_reference(a, b):
    from functools import lru_cache

    @lru_cache(None)
    def c(i, j):
        d = float(np.linalg.norm(a[i] - b[j]))
        if i == 0 and j == 0:
            return d
        previous = [c(i - 1, j)] if i else []
        previous += [c(i, j - 1)] if j else []
        previous += [c(i - 1, j - 1)] if i and j else []
        return max(min(previous), d)

    return c(len(a) - 1, len(b) - 1)


def test_frechet_distance_is_the_discrete_frechet_distance():
    rng = np.random.default_rng(1)
    for n, m in ((1, 1), (1, 5), (6, 4), (9, 9)):
        a, b = np.ascontiguousarray(rng.normal(size=(n, 2))), np.ascontiguousarray(rng.normal(size=(m, 2)))
        assert frechet_distance(a, b) == pytest.approx(_frechet_reference(a, b), rel=1e-12)
    line = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert frechet_distance(line, line) == 0.0
    assert frechet_distance(line, np.ascontiguousarray(line + [0.0, 3.0])) == pytest.approx(3.0)


def _kinopt_book(path, protein_column=True):
    alpha = pd.DataFrame({"Gene": ["A", "A", "A"], "Psite": ["S_1", "S_1", "S_2"], "Kinase": ["K1", "K2", "K1"],
                          "Alpha": [0.75, 0.25, 1.0]})
    if protein_column:
        alpha["Protein"] = "A"
    beta = pd.DataFrame({"Kinase": ["K1", "K1", "K2"], "Psite": ["Y_5", "T_7", "Y_9"], "Beta": [0.5, -0.5, 1.0]})
    with pd.ExcelWriter(path) as writer:
        alpha.to_excel(writer, sheet_name="Alpha Values", index=False)
        beta.to_excel(writer, sheet_name="Beta Values", index=False)
    return path


def test_kinopt_tables_per_site(tmp_path, monkeypatch, capsys):
    book = _kinopt_book(tmp_path / "kinopt.xlsx")
    made = dict(tables.generate_tables(str(book)))
    assert set(made) == {("A", "S_1"), ("A", "S_2")}
    t = made[("A", "S_1")]
    assert list(t.index.names) == ["Site"]
    assert t.loc["S\\_1", ("$\\alpha$", "K1")] == "0.75" and t.loc["S\\_1", ("$\\alpha$", "K2")] == "0.25"
    assert ("$\\beta$", "K1") in t.columns
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    assert tables.main([str(book), "--outdir", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {"A_S_1.tex", "A_S_1.csv", "A_S_2.tex", "A_S_2.csv"}
    assert "\\begin{tabular}" in (out / "A_S_1.tex").read_text()
    master = (tmp_path / "master.tex").read_text()
    assert master.index(f"{out}/A_S_1.tex") < master.index(f"{out}/A_S_2.tex")  # the files of --outdir, sorted


def test_kinopt_tables_accept_a_workbook_that_meets_the_contract(tmp_path):
    assert tables.generate_tables(str(_kinopt_book(tmp_path / "k.xlsx", protein_column=False)))


def test_kinopt_tables_command_needs_only_its_output_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()
    tables.main([str(_kinopt_book(tmp_path / "k.xlsx")), "--outdir", str(tmp_path / "out")])


def test_result_directory_helpers(tmp_path, monkeypatch):
    (tmp_path / "in.csv").write_text("abc")
    records = results.describe_inputs([None, tmp_path / "in.csv", tmp_path / "no.csv", tmp_path])
    assert [sorted(r) for r in records] == [["path", "resolved_path", "sha256", "size_bytes"], ["missing", "path"],
                                            ["path", "resolved_path"]]
    assert records[0]["size_bytes"] == 3 and records[0]["sha256"].startswith("ba7816bf")
    assert results.command_text(["a", "b c"]) == "a 'b c'"
    assert results.to_json_safe({"p": Path("x"), "a": np.arange(2), "n": np.float64(1.5)}) == \
        {"p": "x", "a": [0, 1], "n": 1.5}
    assert results.write_resolved_config(tmp_path, None) is None
    path = results.write_resolved_config(tmp_path / "r", {"a": Path("x")})
    assert path.name == "config_resolved.yaml" and "x" in path.read_text()
    with results.tee_console_log(tmp_path / "r") as log:
        print("to both")
        print("err too", file=sys.stderr)
        sys.stdout.flush()
    assert "to both" in log.read_text() and "err too" in log.read_text()
    logger = logging.getLogger("cov_fit_attach")
    try:
        first = results.attach_file_console_logger(logger, tmp_path / "r", "x.log")
        assert results.attach_file_console_logger(logger, tmp_path / "r", "x.log") == first
        assert len(logger.handlers) == 1
    finally:
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)


def test_standard_subfolders(tmp_path):
    names = {"t.csv": "tables", "f.png": "plots", "report.html": "reports", "m.pkl": "artifacts", "a.log": "logs",
             "other.bin": "artifacts"}
    for name in [*names, "metadata.json", "console.log"]:
        (tmp_path / name).write_text(name)
    results.populate_standard_subdirs(tmp_path)
    for name, folder in names.items():
        assert (tmp_path / folder / name).read_text() == name and (tmp_path / name).is_file()
    assert not (tmp_path / "tables" / "metadata.json").exists() and not (tmp_path / "logs" / "console.log").exists()
    (tmp_path / "t.csv").write_text("newer")
    (tmp_path / "new.csv").write_text("n")
    results.populate_standard_subdirs(tmp_path, copy=False)
    assert (tmp_path / "tables" / "t.csv").read_text() == "t.csv"  # an existing destination is kept
    assert (tmp_path / "t.csv").is_file() and not (tmp_path / "new.csv").exists()


def test_provenance_without_git_or_installed_package(monkeypatch, tmp_path):
    import importlib.metadata

    def _no(*a, **k):
        raise importlib.metadata.PackageNotFoundError("x")

    monkeypatch.setattr(importlib.metadata, "version", _no)
    assert results.package_version()  # from pixi.toml
    monkeypatch.setattr(results, "CODE_ROOT", tmp_path)
    assert results.package_version() is None
    assert results.git_commit() is None
    prov = results.code_provenance()
    assert prov["git_dirty"] is None and prov["code_root"] == str(tmp_path)
    (tmp_path / "phoskintime").mkdir()
    (tmp_path / "phoskintime" / "config_loader.py").write_text("a = 1\n")
    assert results.code_fingerprint() != prov["code_fingerprint"]


# ------------------------------------------------------------------------------------------------------------- config
def test_file_logs_are_redirected_and_workers_log_per_process(tmp_path, monkeypatch):
    saved = dict(logconf._LOG_DIR_REDIRECTS)
    names = ["cov_fit_rot", "cov_fit_plain", "cov_fit_worker", "cov_fit_off"]
    try:
        rot = logconf.setup_logger("cov_fit_rot", log_dir=tmp_path / "old")
        plain = logconf.setup_logger("cov_fit_plain", log_dir=tmp_path / "old", rotate=False)
        assert logconf.redirect_file_logs(tmp_path / "new", [tmp_path / "old", ""]) == str(tmp_path / "new")
        rot.info("one")
        plain.info("two")
        logs = {p.name.split("_2")[0]: p.read_text() for p in (tmp_path / "new").iterdir()}
        assert "one" in logs["cov_fit_rot"] and "two" in logs["cov_fit_plain"]
        assert not (tmp_path / "old").exists()
        import multiprocessing as mp

        monkeypatch.setattr(mp, "current_process", lambda: SimpleNamespace(name="Worker-1"))
        worker = logconf.setup_logger("cov_fit_worker", log_dir=tmp_path / "w", mp_file_logging="per_process")
        worker.info("three")
        assert [p.suffixes[-2] for p in (tmp_path / "w").iterdir()][0].startswith(".pid")
        for policy in ("main_only", "off"):
            quiet = logconf.setup_logger("cov_fit_off", log_dir=tmp_path / "q", mp_file_logging=policy)
            quiet.info("four")
        assert not (tmp_path / "q").exists()
        assert logconf.setup_logger(log_dir="").name == __name__
    finally:
        logconf._LOG_DIR_REDIRECTS.clear()
        logconf._LOG_DIR_REDIRECTS.update(saved)
        for n in names:
            for h in list(logging.getLogger(n).handlers):
                h.close()
                logging.getLogger(n).removeHandler(h)




def _config_with(tmp_path, old, new):
    text = example_config_text()
    import re

    text, n = re.subn(old, new, text, count=1, flags=re.M)
    assert n == 1, old
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("old, new, message", [
    (r"^hyperedge_discovery_threshold\s*=.*$", "hyperedge_discovery_threshold = -1.0", "must be non-negative"),
    (r"^\[networkmodel\.posterior\]$", "[networkmodel.posterior]\nnonsense = 1", "nonsense"),
])
def test_config_values_the_loader_refuses(tmp_path, old, new, message):
    from phoskintime.config_loader import load_config_toml

    with pytest.raises(ValueError, match=message):
        load_config_toml(_config_with(tmp_path, old, new))


def test_hyperedge_switches_given_as_text(tmp_path):
    from phoskintime.config_loader import load_config_toml

    conf = load_config_toml(_config_with(tmp_path, r"^enable_hyperedge_preprocessing\s*=.*$",
                                         'enable_hyperedge_preprocessing = " Yes "'))
    assert conf.enable_hyperedge_preprocessing is True
    conf = load_config_toml(_config_with(tmp_path, r"^enable_hyperedge_preprocessing\s*=.*$",
                                         "enable_hyperedge_preprocessing = 0"))
    assert conf.enable_hyperedge_preprocessing is False
