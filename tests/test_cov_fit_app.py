"""phoskintime.networkmodel.app (what tests/test_app.py leaves out): analyses and experiments started on a synthetic run folder
(their commands replaced), results and logs read from the files, the HTTP routes and their error statuses, the
validation entry point, and the server's start."""
from __future__ import annotations

import importlib
import json
import math
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.app import backend, server, validate
from phoskintime.networkmodel.app.backend import BusyError, PathError, Session
from phoskintime.networkmodel.sim import conformance

QUICK = [sys.executable, "-c", "print('done')"]
SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]


@pytest.fixture()
def session(tmp_path):
    s = Session(tmp_path / "ws", max_upload_bytes=1 << 20)
    s.create_example("ex")
    yield s
    s.stop_all()


def _run_folder(session, name="syn"):
    from phoskintime.common.bundle.synthetic import write_synthetic_run

    return write_synthetic_run(session.workspace / "ex" / "runs" / name, git_commit="a" * 40)


def _with_model(run_dir):
    (run_dir / "model").mkdir(exist_ok=True)
    (run_dir / "model" / "model.xml").write_text((conformance.GOLDEN / "distributive.xml").read_text())


@pytest.fixture()
def http(session):
    httpd = server.make_server(session, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, payload=None, method=None, headers=None, raw=None):
        data = raw if raw is not None else None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(base + path, data=data, method=method,
                                     headers={"X-PhosKinTime-Token": session.token, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read(), dict(e.headers)

    yield call
    session.stop_all()
    httpd.shutdown()
    httpd.server_close()


def _wait(session, run, name, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        st = session.job_status("ex", run, name)
        if st["state"] != "running":
            return st
        time.sleep(0.05)
    raise TimeoutError


def test_experiments_of_a_run_and_what_they_refuse(session, monkeypatch):
    run = _run_folder(session)
    info = session.experiments("ex", "syn")
    assert info["available"] is False and "<workspace>" in info["reason"]
    with pytest.raises(ValueError, match="no SBML model"):
        session.start_experiment("ex", "syn", "timecourse")
    _with_model(run)
    info = session.experiments("ex", "syn")
    assert info["available"] and "MAPK1" in info["kinases"] and "EGFR" in info["genes"] and not info["draws"]
    assert info["state"] == "not started" and info["bundles"] == []
    with pytest.raises(ValueError, match="unknown experiment"):
        session.start_experiment("ex", "syn", "explode")
    with pytest.raises(ValueError, match="knockdown needs a target gene"):
        session.start_experiment("ex", "syn", "knockdown", target="NOPE")
    with pytest.raises(ValueError, match="bands need posterior draws"):
        session.start_experiment("ex", "syn", "timecourse", bands=True)
    (run / "posterior").mkdir(exist_ok=True)
    (run / "posterior" / "posterior_samples.csv").write_text("chain,tf_scale\n0,1.0\n")
    commands = []

    def fake(module, argv):
        commands.append((module, argv))
        return SLEEPER

    monkeypatch.setattr(backend, "module_command", fake)
    started = session.start_experiment("ex", "syn", "inhibit", target="MAPK1", fraction=0.25, bands=True)
    module, argv = commands[0]
    assert module == "phoskintime.networkmodel.sim" and argv[:3] == ["run", "--model", str(run)]
    assert argv[argv.index("--target") + 1] == "MAPK1" and argv[argv.index("--fraction") + 1] == "0.25"
    assert argv[argv.index("--draws") + 1] == str(run)
    assert started["state"] == "running" and started["bundle"].startswith("inhibit_MAPK1_")
    with pytest.raises(BusyError, match="experiment is already running"):
        session.start_experiment("ex", "syn", "timecourse")
    assert session.stop("ex", "syn", backend.EXPERIMENT_JOB)["state"] == "stopped"
    with pytest.raises(KeyError, match="nothing running"):
        session.stop("ex", "syn", backend.EXPERIMENT_JOB)
    with pytest.raises(KeyError, match="no experiment bundle"):
        session.experiment_bundle("ex", "syn", "x.pke.zip")


def test_a_real_experiment_through_the_app_can_be_downloaded_over_http(session, http):
    run = _run_folder(session)
    _with_model(run)
    code, body, _ = http("/api/experiment", {"project": "ex", "run": "syn", "preset": "knockout", "target": "MAPK1"})
    assert code == 200, body
    name = json.loads(body)["bundle"]
    st = _wait(session, "syn", backend.EXPERIMENT_JOB, timeout=120)
    assert st["state"] == "finished", st["log"]
    code, body, _ = http("/api/experiments?project=ex&run=syn")
    assert json.loads(body)["bundles"] == [name]
    code, body, headers = http(f"/api/experiment-bundle?project=ex&run=syn&name={name}")
    assert code == 200 and name in headers["Content-Disposition"]
    assert body == (run / "experiments" / name).read_bytes()
    code, body, headers = http(f"/api/experiment-bundle?project=ex&run=syn&name={name}", method="HEAD")
    assert code == 200 and body == b"" and int(headers["Content-Length"]) > 0


def test_analyses_are_started_in_their_own_folder(session, monkeypatch):
    run = _run_folder(session)
    commands = []
    monkeypatch.setattr(backend, "module_command", lambda module, argv: commands.append((module, argv)) or SLEEPER)
    with pytest.raises(ValueError, match="unknown analysis"):
        session.start_analysis("ex", "syn", "counts")
    with pytest.raises(ValueError, match="needs .*posterior_samples.csv"):
        session.start_analysis("ex", "syn", "ensemble")
    with pytest.raises(KeyError, match="unknown analysis"):
        session.job_status("ex", "syn", "counts")
    st = session.start_analysis("ex", "syn", "summary")
    assert st["state"] == "running" and (run / "analysis" / "summary" / backend.CONSOLE).is_file()
    assert commands[0][0].startswith("phoskintime.networkmodel.analysis") and f"syn={run}" in commands[0][1]
    with pytest.raises(BusyError, match="summary is already running"):
        session.start_analysis("ex", "syn", "summary")
    # an app restarted while the analysis ran reads it as interrupted
    assert Session(session.workspace).job_status("ex", "syn", "summary")["state"] == "interrupted"
    session.stop_all()
    assert _wait(session, "syn", "summary")["state"] == "stopped"
    for name in backend.RUN_ANALYSES:
        argv = backend.analysis_argv(name, run, run / "analysis" / name, run / "config.toml")
        assert any(str(run) in a for a in argv), name
        assert backend._registry(name)[1]


def test_a_command_that_cannot_start_leaves_no_job(session, monkeypatch):
    run = _run_folder(session)
    monkeypatch.setattr(backend, "module_command", lambda module, argv: ["/nonexistent/python"])
    with pytest.raises(OSError):
        session.start_analysis("ex", "syn", "summary")
    assert not (run / "analysis" / "summary" / backend.JOB_RECORD).exists()


def test_results_of_a_finished_and_of_an_incomplete_run(session):
    run = _run_folder(session)
    res = session.results("ex", "syn")
    obj = pd.read_csv(run / "scalar_objective.csv")["scalar_objective"].iloc[0]
    assert res["summary"]["objective"] == pytest.approx(obj)
    labels = pd.read_csv(run / "parameter_status.csv")["label"].value_counts().to_dict()
    assert res["summary"]["labels"] == labels and res["tables"]["parameters"]["total"] == sum(labels.values())
    assert res["bundle"] is None and {a["name"] for a in res["analyses"]} == set(backend.RUN_ANALYSES)
    with pytest.raises(FileNotFoundError, match="has no bundle yet"):
        session.bundle_path("ex", "syn")
    made = session.make_bundle("ex", "syn")
    assert made["ok"] and session.bundle_path("ex", "syn").stat().st_size == made["bytes"]
    assert session.make_bundle("ex", "syn")["bundle"] == made["bundle"]  # kept, not rewritten
    empty = session.workspace / "ex" / "runs" / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="has no results"):
        session.results("ex", "empty")
    (empty / "scalar_objective.csv").write_text("a,b\n\"1,2\n")  # unreadable
    res = session.results("ex", "empty")
    assert res["summary"]["objective"] is None
    assert res["tables"]["missing"]["total"] >= 1 and "multistart" not in res["tables"]
    by = {r["run"]: r for r in session.runs("ex")}
    assert by["empty"]["state"] == "finished" and by["syn"]["bundle"]


def test_a_running_run_has_no_results(session, monkeypatch):
    monkeypatch.setattr(backend, "runner_command", lambda config, out: SLEEPER)
    st = session.start_run("ex", "r")
    assert st["state"] == "running"
    with pytest.raises(FileNotFoundError, match="still running"):
        session.results("ex", "r")
    with pytest.raises(BusyError, match="run r is still running"):
        session.start_analysis("ex", "r", "summary")


def test_the_log_tail_and_the_hidden_paths(session):
    run = session.workspace / "ex" / "runs" / "old"
    run.mkdir(parents=True)
    (run / "console.log").write_text(f"\x1b[92mone\x1b[0m\n10%\r100% {session.workspace}\n{backend.ROOT}/x\n")
    st = session.job_status("ex", "old")
    assert st["state"] == "unknown"
    assert st["log"][0] == "one" and st["log"][-2:] == ["100% <workspace>", "<repository>/x"]
    assert session.job_status("ex", "old", log_lines=1)["log"] == ["<repository>/x"]
    assert session.rel("/etc") == "/etc"
    assert session.runs("ex")[0]["objective"] is None


def test_the_log_tail_shows_only_the_last_state_of_a_progress_bar(session):
    run = session.workspace / "ex" / "runs" / "bar"
    run.mkdir(parents=True)
    (run / "console.log").write_bytes(b"10%\r55%\r100%\n")
    assert session.job_status("ex", "bar")["log"] == ["100%"]


@pytest.mark.xfail(strict=True, reason="BUG phoskintime/networkmodel/__init__.py: `app = main` hides the subpackage "
                                       "phoskintime.networkmodel.app until something has imported it")
def test_from_networkmodel_import_app_is_the_app_package():
    p = subprocess.run([sys.executable, "-c", "from phoskintime.networkmodel import app; import types; "
                        "raise SystemExit(not isinstance(app, types.ModuleType))"], cwd=backend.ROOT,
                       env=backend.subprocess_env(), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr


def test_json_safe_values():
    j = backend._jsonable
    assert j(np.float64("nan")) is None and j(float("inf")) == "inf" and j(np.int32(3)) == 3
    assert j([np.nan, (1, "a")]) == [None, [1, "a"]] and j({1: np.bool_(True)}) == {"1": True}
    assert j(pd.NA) is None and j(pd.Timestamp("2020-01-01")).startswith("2020-01-01")
    assert j(np.arange(2)) .startswith("[0 1]")
    t = backend._table(pd.DataFrame({"a": [1.0, math.nan, 3.0]}), max_rows=2)
    assert t == {"columns": ["a"], "total": 3, "rows": [[1.0], [None]]}


def test_settings_that_cannot_be_written(tmp_path):
    conf = tmp_path / "config.toml"
    conf.write_text("[other]\nx = 1\n")
    with pytest.raises(ValueError, match=r"no \[networkmodel\] table"):
        backend.write_settings(conf, {"n_starts": 2})
    conf.write_text("[other]\nn_starts = 1\n[networkmodel]\n")
    with pytest.raises(ValueError, match="would not be read as 2"):
        backend.write_settings(conf, {"n_starts": 2})
    assert conf.read_text() == "[other]\nn_starts = 1\n[networkmodel]\n"
    conf.write_text("[networkmodel]\nn_starts = 1\nbroken = [\n")
    with pytest.raises(ValueError, match="config.toml"):
        backend.write_settings(conf, {"n_starts": 2})
    with pytest.raises(ValueError, match="cannot be set from the app"):
        backend._coerce_setting({"key": "zz", "kind": "path"}, "x")


def test_the_config_cannot_point_outside_and_inputs_must_exist(session):
    with pytest.raises(ValueError, match="unknown input"):
        session.set_input("ex", "priors", "ex/config.toml")
    with pytest.raises(ValueError, match="unknown input"):
        session.create_project("p2", {"priors": "ex/config.toml"})
    with pytest.raises(PathError, match="does not exist"):
        session.set_input("ex", "ms", "ex/data/nothing.csv")
    with pytest.raises(ValueError, match="already exists"):
        session.create_example("ex")
    (session.workspace / "ex" / "runs").mkdir(exist_ok=True)
    (session.workspace / "ex" / "runs" / "link").symlink_to(session.workspace.parent)
    with pytest.raises(PathError, match="outside the workspace"):
        session.run_dir("ex", "link")


def test_http_routes_and_their_error_statuses(session, http, monkeypatch):
    run = _run_folder(session)
    for path in ("/api/project?project=ex", "/api/config?project=ex", "/api/runs?project=ex",
                 "/api/job?project=ex&run=syn&lines=5", "/api/results?project=ex&run=syn"):
        code, body, _ = http(path)
        assert code == 200, (path, body)
        json.loads(body)
    assert http("/api/nothing")[0] == 404 and http("/api/nothing", {})[0] == 404
    assert http("/api/project?project=missing")[0] == 404
    assert http("/api/bundle?project=ex&run=syn")[0] == 404  # no bundle yet
    code, body, _ = http("/api/bundle", {"project": "ex", "run": "syn"})
    assert code == 200 and json.loads(body)["ok"]
    code, body, headers = http("/api/bundle?project=ex&run=syn")
    assert code == 200 and "syn.pkt.zip" in headers["Content-Disposition"]
    assert zipfile.is_zipfile(run / "syn.pkt.zip") and len(body) == (run / "syn.pkt.zip").stat().st_size
    code, body, _ = http("/api/validate", raw=b"[1]")
    assert code == 400 and "JSON object" in json.loads(body)["error"]
    code, body, _ = http("/api/validate", raw=b"x" * 10, headers={"Content-Length": "2000000"})
    assert code == 400 and "too large" in json.loads(body)["error"]
    monkeypatch.setattr(backend, "validation_report", lambda conf: {"ok": True, "errors": [], "warnings": ["w"],
                                                                   "counts": {"n": 1}})
    code, body, _ = http("/api/validate", {"project": "ex"})
    assert code == 200 and json.loads(body)["warnings"] == ["w"]
    monkeypatch.setattr(backend, "module_command", lambda module, argv: QUICK)
    code, body, _ = http("/api/analysis", {"project": "ex", "run": "syn", "name": "summary"})
    assert code == 200, body
    _wait(session, "syn", "summary")
    monkeypatch.setattr(backend, "runner_command", lambda config, out: SLEEPER)
    assert http("/api/run", {"project": "ex", "name": "live"})[0] == 200
    assert http("/api/run", {"project": "ex", "name": "two"})[0] == 409
    code, body, _ = http("/api/stop", {"project": "ex", "run": "live"})
    assert code == 200 and json.loads(body)["state"] == "stopped"
    code, body, _ = http("/api/project/input", {"project": "ex", "role": "rna", "path": ""})
    assert code == 200 and json.loads(body)["inputs"]["rna"]["path"] == ""

    def _boom(self, project):
        raise ZeroDivisionError(f"bad in {session.workspace}")

    monkeypatch.setattr(Session, "config_text", _boom)
    code, body, _ = http("/api/config?project=ex")
    assert code == 500 and json.loads(body)["error"] == "ZeroDivisionError: bad in <workspace>"


def test_a_wrong_content_length_is_not_read(session):
    handler = server._Handler.__new__(server._Handler)
    handler.headers = {"Content-Length": "abc"}
    assert handler._length() == -1
    with pytest.raises(ValueError, match="too large"):
        handler._body_json()


def test_serve_takes_a_free_port_and_stops_everything_on_ctrl_c(tmp_path, monkeypatch, capsys):
    opened, stopped = [], []

    def interrupt(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(server.ThreadingHTTPServer, "serve_forever", interrupt)
    monkeypatch.setattr(server.webbrowser, "open", opened.append)
    monkeypatch.setattr(Session, "stop_all", lambda self: stopped.append(True))
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert server.serve(port=port, workspace=tmp_path / "ws") == 0
    out = capsys.readouterr()
    assert f"port {port} is not available" in out.err and "?token=" in out.out
    assert len(opened) == 1 and f":{port}/" not in opened[0] and stopped == [True]
    assert importlib.import_module("phoskintime.networkmodel.app").main(["--port", "0", "--workspace", str(tmp_path / "w2"), "--no-browser",
                             "--max-upload-mb", "1"]) == 0
    assert len(opened) == 1 and (tmp_path / "w2").is_dir()


def test_the_validation_entry_point_writes_the_report(tmp_path, monkeypatch, capsys):
    from phoskintime.networkmodel.run import api

    assert validate.main([]) == 2
    assert "usage" in capsys.readouterr().err
    report = SimpleNamespace(ok=False, errors=[ValueError("e")], warnings=["w"], counts={"p": tmp_path})
    monkeypatch.setattr(api, "validate_inputs", lambda conf: report)
    assert validate.main(["c.toml", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text()) == {"ok": False, "errors": ["e"], "warnings": ["w"],
                                                              "counts": {"p": str(tmp_path)}}


def test_a_validation_subprocess_that_dies_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(backend.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=9, stderr="Traceback\nboom", stdout=""))
    rep = backend.validation_report(tmp_path / "config.toml")
    assert not rep["ok"] and rep["errors"][0] == "the validation stopped (exit code 9)" and rep["errors"][-1] == "boom"
