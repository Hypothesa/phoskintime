"""phoskintime.networkmodel.app (what tests/test_app.py leaves out): the Explorer's HTTP routes on a run folder opened
from the command line and their error statuses, a wrong Content-Length, and the server's start: a free port when the
asked one is taken, the URL with the token, and exit code 2 for a run it cannot open."""
from __future__ import annotations

import importlib
import json
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request

import pytest

from phoskintime.networkmodel.app import backend, explorer, server
from phoskintime.networkmodel.app.backend import Session
from phoskintime.networkmodel.sim import conformance


@pytest.fixture()
def session(tmp_path):
    return Session(tmp_path / "ws")


def _run_folder(tmp_path, name="syn"):
    from phoskintime.common.bundle.synthetic import write_synthetic_run

    run = write_synthetic_run(tmp_path / "runs" / name, git_commit="a" * 40)
    (run / "model").mkdir(exist_ok=True)
    (run / "model" / "model.xml").write_text((conformance.GOLDEN / "distributive.xml").read_text())
    return run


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
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read(), dict(e.headers)

    yield call
    httpd.shutdown()
    httpd.server_close()
    engine = httpd.RequestHandlerClass.explorer._engine
    if engine is not None:  # the simulation process the model route warms up
        engine[0].terminate()
        engine[0].join(5)


@pytest.mark.xfail(strict=True, reason="BUG phoskintime/networkmodel/__init__.py: `app = main` hides the subpackage "
                                       "phoskintime.networkmodel.app until something has imported it")
def test_from_networkmodel_import_app_is_the_app_package():
    p = subprocess.run([sys.executable, "-c", "from phoskintime.networkmodel import app; import types; "
                        "raise SystemExit(not isinstance(app, types.ModuleType))"], cwd=backend.ROOT,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr


def test_http_routes_and_their_error_statuses(session, http, monkeypatch, tmp_path):
    run = _run_folder(tmp_path)
    name = session.open_run(run)["run"]
    code, body, _ = http(f"/api/explorer/model?run={name}")
    assert code == 200, body
    info = json.loads(body)
    assert info["run"] == name and info["bundle"] is None and info["variables"]
    assert http("/api/explorer/model?run=never-opened")[0] == 404
    assert http("/api/explorer/model?run=..%2F..%2Fetc")[0] == 400
    assert http("/api/nothing")[0] == 404 and http("/api/nothing", {})[0] == 404
    code, body, _ = http("/api/explorer/simulate", raw=b"[1]")
    assert code == 400 and "JSON object" in json.loads(body)["error"]
    code, body, _ = http("/api/explorer/simulate", raw=b"x" * 10, headers={"Content-Length": "2000000"})
    assert code == 400 and "too large" in json.loads(body)["error"]

    def _boom(self):
        raise ZeroDivisionError(f"bad in {session.workspace}")

    monkeypatch.setattr(explorer.Explorer, "status", _boom)
    code, body, _ = http("/api/explorer/status")
    assert code == 500 and json.loads(body)["error"] == "ZeroDivisionError: bad in <workspace>"


def test_a_wrong_content_length_is_not_read(session):
    handler = server._Handler.__new__(server._Handler)
    handler.headers = {"Content-Length": "abc"}
    assert handler._length() == -1
    with pytest.raises(ValueError, match="too large"):
        handler._body_json()


def test_serve_takes_a_free_port_and_opens_the_run_it_was_given(tmp_path, monkeypatch, capsys):
    opened = []

    def interrupt(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(server.ThreadingHTTPServer, "serve_forever", interrupt)
    monkeypatch.setattr(server.webbrowser, "open", opened.append)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert server.serve(port=port, workspace=tmp_path / "ws") == 0
    out = capsys.readouterr()
    assert f"port {port} is not available" in out.err and "?token=" in out.out and "no run yet" in out.out
    assert len(opened) == 1 and f":{port}/" not in opened[0]
    run = _run_folder(tmp_path)
    assert server.serve(port=0, open_browser=False, workspace=tmp_path / "ws", source=run) == 0
    assert f"run {run.resolve()}" in capsys.readouterr().out
    assert importlib.import_module("phoskintime.networkmodel.app").main(
        ["--port", "0", "--workspace", str(tmp_path / "w2"), "--no-browser"]) == 0
    assert len(opened) == 1 and (tmp_path / "w2").is_dir()


@pytest.mark.parametrize("what", ["missing", "not-a-run", "not-a-bundle"])
def test_serve_refuses_a_run_it_cannot_open(tmp_path, monkeypatch, capsys, what):
    started = []
    monkeypatch.setattr(server, "make_server", lambda *a, **k: started.append(1))
    path = {"missing": tmp_path / "nothing", "not-a-run": tmp_path, "not-a-bundle": tmp_path / "x.pkt.zip"}[what]
    if what == "not-a-bundle":
        path.write_bytes(b"not a zip")
    assert server.serve(port=0, open_browser=False, workspace=tmp_path / "ws", source=path) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"cannot open {path}") and not started
