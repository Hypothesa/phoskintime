"""The guided app (``phoskintime.networkmodel.app``, as TFOpt's tests/test_app.py): the token check, the loopback binding, path
confinement to the workspace, uploads, project creation and config editing, validation, run start/stop (with the
runner replaced by a trivial sleeper), the results summary of a synthetic run folder, analyses and the bundle download.

Only the synthetic example (``phoskintime.networkmodel.run.example``) and the synthetic run folder (``phoskintime.common.bundle.synthetic``) are
used: no real data, no network-model fit.
"""
import io
import json
import os
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest
import sbmlsim

from phoskintime.networkmodel.app import backend
from phoskintime.networkmodel.app.backend import BusyError, PathError, Session, UploadError
from phoskintime.networkmodel.app.server import make_server

SLEEPER = [sys.executable, "-c", "import time; print('sleeper started', flush=True); time.sleep(60)"]


@pytest.fixture()
def session(tmp_path):
    return Session(tmp_path / "ws", max_upload_bytes=1 << 20)


@pytest.fixture()
def example(session):
    session.create_example("ex")
    return session


@pytest.fixture()
def server(session):
    httpd = make_server(session, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield session, f"http://127.0.0.1:{httpd.server_address[1]}"
    session.stop_all()
    httpd.shutdown()
    httpd.server_close()


def _req(url, data=None, headers=None, method=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _api(base, session, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    code, body = _req(base + path, data=data, headers={"X-PhosKinTime-Token": session.token,
                                                       "Content-Type": "application/json"})
    return code, json.loads(body or b"{}")


def _wait(session, project, run, name="", timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        st = session.job_status(project, run, name)
        if st["state"] != "running":
            return st
        time.sleep(0.1)
    raise TimeoutError(session.job_status(project, run, name))


def _synthetic_run(session, project="ex", run="syn"):
    from phoskintime.common.bundle.synthetic import write_synthetic_run
    return write_synthetic_run(session.workspace / project / "runs" / run, git_commit="a" * 40)


# ------------------------------------------------------------------------------------- server and token

def test_binds_loopback_and_serves_the_page(server):
    session, base = server
    assert base.startswith("http://127.0.0.1:") and not base.endswith(":0")
    assert len(session.token) >= 32
    code, html = _req(base + f"/?token={session.token}")
    assert code == 200 and b"<title>PhosKinTime app</title>" in html
    assert b"__TOKEN__" not in html and b"__PKT_VERSION__" not in html
    assert b"phoskintime-vis" in html
    for name in ("app.js", "app.css", "favicon.svg"):
        code, body = _req(base + f"/static/{name}?token={session.token}")
        assert code == 200 and body


def test_every_request_needs_the_token_and_a_loopback_host(server):
    session, base = server
    assert _req(base + "/")[0] == 403
    assert _req(base + "/api/state?token=wrong")[0] == 403
    assert _req(base + "/static/app.js")[0] == 403
    code, _ = _req(base + "/api/project", data=json.dumps({"project": "x", "example": True}).encode(),
                   headers={"Content-Type": "application/json"})
    assert code == 403 and not (session.workspace / "x").exists()
    code, _ = _req(base + "/api/state", headers={"X-PhosKinTime-Token": session.token, "Host": "evil.example:80"})
    assert code == 403
    code, state = _api(base, session, "/api/state")
    assert code == 200 and state["workspace"] == str(session.workspace)
    keys = [s["key"] for s in state["schema"] if s["main"]]
    assert keys == list(backend.MAIN_SETTINGS)
    _, page = _req(base + f"/?token={session.token}")
    assert b"default-src" not in page  # the policy is a header
    req = urllib.request.Request(base + f"/?token={session.token}")
    with urllib.request.urlopen(req, timeout=30) as r:
        csp = r.headers["Content-Security-Policy"]
        assert "default-src 'self'" in csp
        # the Explorer's sbmlsim-web app simulates in Web Workers built from a blob URL
        assert "worker-src 'self' blob:" in csp
        # and it styles its shadow roots and paints its figures with inline styles: without this the app
        # mounts and simulates but draws no plot at all
        assert "style-src 'self' 'unsafe-inline'" in csp
        assert "frame-ancestors 'none'" in csp and "form-action 'none'" in csp
        assert r.headers["Referrer-Policy"] == "no-referrer"
        assert r.headers["X-Frame-Options"] == "DENY"


# ------------------------------------------------------------------------------------ path confinement

def test_the_web_app_opens_as_its_own_page(server):
    """The sbmlsim-web app is a page of its own, not a dialog: its px-based layout wants the window.

    The shell builds the bundle itself, so the page needs no result; its glue and the shared design tokens are
    served from this origin, because the CSP allows nothing else.
    """
    session, base = server
    code, page = _req(base + f"/webapp?token={session.token}")
    assert code == 200
    assert b"<sbmlsim" not in page or b"webapp.js" in page  # the element is created by the script, not the markup
    assert b"__TOKEN__" not in page, "the session token was not substituted into the shell"
    assert b"/static/webapp.js" in page and b"/static/sbmlsim-theme.css" in page
    code, _ = _req(base + "/webapp")  # no token
    assert code == 403
    for asset in ("/static/webapp.js", "/static/sbmlsim-theme.css"):
        code, body = _req(base + f"{asset}?token={session.token}")
        assert code == 200 and body, asset
    # the tokens the library actually reads, so a figure is drawn in this app's colours and not the library's
    code, css = _req(base + f"/static/sbmlsim-theme.css?token={session.token}")
    text = css.decode()
    for token in ("--sbmlsim-bg", "--sbmlsim-fg", "--sbmlsim-line", "--sbmlsim-accent", "--sbmlsim-font-size"):
        assert token in text, token
    # seriesColour samples the ramp, so the curve colours are these six and nothing else
    for i in range(1, 7):
        assert f"--sbmlsim-ramp-{i}" in text
    assert "[data-theme='dark']" in text, "the ramp has no dark variant; the dark stops vanish on a dark card"


def test_a_panel_of_the_shell_simulates_by_itself(server):
    """`auto` is what makes an <sbmlsim-panel> simulate once it is mounted; its default is false.

    Without it the panels mount, wait to be activated by hand and never draw, so `sbmlsim-shown` never fires
    and the parameter table waits for curves nobody computes. Nothing dynamic here can catch that -- there is
    no DOM in this suite and the elements are a vendored bundle -- so the attribute is pinned statically, in
    both of the places that matter: the shell that builds the panels and the library's own page template.
    """
    session, base = server
    code, shell = _req(base + f"/static/webapp-shell.js?token={session.token}")
    assert code == 200
    text = shell.decode()
    assert "setAttribute('auto'" in text, "the shell's panels never simulate: <sbmlsim-panel> needs `auto`"
    template = (Path(sbmlsim.__file__).parent / "resources" / "templates" / "webapp.html").read_text()
    assert "auto>" in template or "auto " in template, (
        "sbmlsim's own template no longer sets `auto`; check that the element still needs it"
    )


def test_the_shell_hands_a_page_its_layout_and_its_scan(server):
    """Two things a bare <sbmlsim-panel> only does when told, and nothing here can see it do them.

    `layout` decides whether the knobs sit beside the figure or above it; a page of one panel stacks, so the
    figure gets the width. `scan` is a page's in the declaration but an attribute of the element, and
    `<sbmlsim-app>` is what normally hands it down -- without it the dose-response page declared a scan nobody
    read and drew exactly what the inhibit page drew.
    """
    session, base = server
    code, shell = _req(base + f"/static/webapp-shell.js?token={session.token}")
    assert code == 200
    text = shell.decode()
    assert "'stacked'" in text and "'sidebar'" in text, "the shell no longer chooses a layout"
    assert "setAttribute('scan'" in text, "the page's scan never reaches the panel element"
    assert "JSON.stringify({ knob:" in text, "the scan attribute is JSON on the element"


def test_the_scenario_sbml_skips_the_unit_check(tmp_path):
    """V47: validating a scenario took about eleven minutes, all of it the unit category, which finds nothing.

    Measured on a 206-gene run (6.5 MB SBML): `LIBSBML_CAT_UNITS_CONSISTENCY` alone 650.9 s and 0 messages, every
    other category together 1.08 s and 0 messages. The scenario differs from the fitted model only in parameter
    values and event assignments, and an assignment carries the unit of the parameter it sets, so the check has
    no new unit to look at. The other categories still run, so a malformed scenario is still refused.
    """
    import inspect

    from phoskintime.networkmodel.app import explorer as ex

    src = inspect.getsource(ex.scenario_sbml)
    assert "units_consistency=False" in src, "the unit check is back: that is eleven minutes a download"
    for kept in ("log_errors=False", "modeling_practice=False"):
        assert kept in src, kept
    # the validation is still there and still raises: only one category was dropped
    assert "validate_doc" in src and "is not valid" in src


def test_the_shell_leaves_the_figure_to_the_library(server):
    """The panel draws its own figure, and the shell must not try to draw one beside or instead of it.

    sbmlsim-web has two renderers: the panel builds a `figure/1` spec and draws it with an internal SVG builder
    that reads the `--sbmlsim-*` tokens, while `plot.render`/`attachFigure` is the standalone rendering the live
    figure and the maps use. A figure of ours therefore cannot match a panel's -- it is a different renderer,
    with its own background, legend placement and readout instead of the panel's hover. The band is left to the
    panel, and the logarithmic x axis to an upstream request: `plot.wasm` accepts `x: {scale: 'log'}`, but
    `Panel` has no field for it and the builder is not exported.
    """
    session, base = server
    code, shell = _req(base + f"/static/webapp-shell.js?token={session.token}")
    assert code == 200
    text = shell.decode()
    for gone in ("attachFigure", "ownSpec", "renderOwn", "controlsInto", "shadowRoot", "scale: 'log'"):
        assert gone not in text, f"{gone} is back: the shell is drawing figures again"
    # what it does own: the page frame, the tabs, the scan switch and the quantities table
    assert "setAttribute('scan'" in text and "pkt-table" in text


def test_the_explorer_opens_the_web_app_without_crying_wolf(server):
    """window.open with 'noopener' returns null however well it worked, so a null check is not a blocked tab.

    The old check warned "the browser blocked the window" on every successful open. A link the click activates
    is also the form browsers do not treat as a pop-up, so there is nothing to warn about.
    """
    session, base = server
    code, js = _req(base + f"/static/explorer.js?token={session.token}")
    assert code == 200
    text = js.decode()
    assert "window.open(" not in text, "window.open cannot tell a blocked tab from a successful one"
    assert "'/webapp?" in text or "`/webapp?" in text, "the Explorer no longer links to the web app"


def test_paths_and_names_stay_inside_the_workspace(example, tmp_path):
    s = example
    for bad in ("../x", "/etc/passwd", "a/../../x", "", "a\\b"):
        with pytest.raises(PathError):
            s.resolve(bad)
    for bad in ("..", ".hidden", "a/b", "-x", "x" * 65, ""):
        with pytest.raises(PathError):
            s.project_dir(bad, must_exist=False)
    outside = tmp_path / "outside.csv"
    outside.write_text("Source,Target\nA,B\n")
    (s.workspace / "link.csv").symlink_to(outside)
    for rel in ("../outside.csv", "link.csv", str(outside)):
        with pytest.raises(PathError):
            s.set_input("ex", "tf_net", rel)
    with pytest.raises(PathError):
        s.run_dir("ex", "../../..")
    with pytest.raises(KeyError):
        s.project("missing")


def test_http_refuses_paths_outside_the_workspace(server):
    session, base = server
    session.create_example("ex")
    code, body = _api(base, session, "/api/project?project=..")
    assert code == 400
    code, body = _api(base, session, "/api/bundle?project=ex&run=..%2F..%2F..")
    assert code == 400
    code, body = _api(base, session, "/api/project/input", {"project": "ex", "role": "ms", "path": "../../etc/passwd"})
    assert code == 400 and "workspace" in body["error"]
    code, body = _api(base, session, "/api/settings", {"project": "ex", "settings": {"output_dir": "/tmp/x"}})
    assert code == 400 and "not editable" in body["error"]


# ---------------------------------------------------------------------------------- projects and config

def test_example_project_and_settings_edit(example):
    s = example
    info = s.project("ex")
    assert all(i["exists"] for i in info["inputs"].values())
    conf = s.workspace / "ex" / "config.toml"
    new = {"default_model": "sequential", "n_starts": 3, "cores": 2, "seed": 7,
           "profile_likelihood": True, "tf_data_drive_measurement": "protein", "observation_model": "log_fc_gaussian",
           "weight_smoothing_kin": 0.25}
    info = s.update_settings("ex", new)
    assert {k: info["settings"][k] for k in new} == new
    data = tomllib.loads(conf.read_text())  # still valid TOML
    nm = data["networkmodel"]
    assert nm["models"]["default_model"] == "sequential"
    for k in ("n_starts", "cores", "seed", "profile_likelihood", "tf_data_drive_measurement",
              "observation_model", "weight_smoothing_kin"):
        assert nm[k] == new[k], k
    assert "default_model" not in nm  # written where the loader reads it, not duplicated
    # the loader reads the file
    from phoskintime.networkmodel.run.options import parse_config
    assert parse_config(nm)["tf_data_drive_measurement"] == "protein"


@pytest.mark.parametrize("bad", [{"default_model": "random"}, {"n_starts": 0},
                                 {"n_starts": 2.5}, {"cores": True}, {"profile_likelihood": "yes"},
                                 {"tf_orphan_policy": "nope"}, {"weight_smoothing_kin": 2.0},
                                 {"prior_file": "x.toml"}, {"kinase_net": "x.csv"}, {}])
def test_invalid_settings_leave_the_config_unchanged(example, bad):
    conf = example.workspace / "ex" / "config.toml"
    before = conf.read_text()
    with pytest.raises(ValueError):
        example.update_settings("ex", bad)
    assert conf.read_text() == before


def test_own_project_inputs_paths_and_uploads(session):
    from phoskintime.networkmodel.run.example import write_inputs
    src = write_inputs(session.workspace / "mydata")
    s = session
    info = s.create_project("own", {"kinase_net": "mydata/kinase_net.csv"})
    assert info["inputs"]["kinase_net"]["exists"] and info["inputs"]["kinase_net"]["path"] == "mydata/kinase_net.csv"
    assert info["inputs"]["ms"]["path"] == "" and not info["inputs"]["ms"]["exists"]
    nm = tomllib.loads((s.workspace / "own" / "config.toml").read_text())["networkmodel"]
    assert nm["kinase_net"] == str(src["kinase_net"]) and nm["ms"] == "" and nm["kinopt"] == ""
    assert nm["output_dir"] == str(s.workspace / "own" / "results")
    assert (s.workspace / "own" / "priors_lognormal.toml").is_file()
    info = s.set_input("own", "tf_net", "mydata/tf_net.csv")
    assert info["inputs"]["tf_net"]["exists"]
    with pytest.raises(ValueError):
        s.set_input("own", "kinopt", "mydata/ms.csv")  # an .xlsx role
    info = s.save_upload("own", "ms", "measured.csv", src["ms"].read_bytes())
    assert info["inputs"]["ms"]["path"] == "own/data/ms.csv" and info["inputs"]["ms"]["exists"]
    info = s.set_input("own", "rna", "")
    assert info["inputs"]["rna"]["path"] == ""
    with pytest.raises(UploadError) as e:
        s.check_upload("own", "ms", "x.txt", 10)
    assert e.value.status == 415
    with pytest.raises(UploadError) as e:
        s.check_upload("own", "ms", "x.csv", s.max_upload_bytes + 1)
    assert e.value.status == 413
    with pytest.raises(UploadError) as e:
        s.check_upload("own", "config", "x.toml", 10)
    assert e.value.status == 400
    with pytest.raises(ValueError):
        s.create_project("own")  # exists


def test_upload_over_http(server):
    session, base = server
    session.create_project("own")
    h = {"X-PhosKinTime-Token": session.token}
    code, body = _req(base + "/api/upload?project=own&role=tf_net&filename=net.csv", data=b"Source,Target\nA,B\n",
                      headers=h)
    assert code == 200 and json.loads(body)["inputs"]["tf_net"]["exists"]
    code, _ = _req(base + "/api/upload?project=own&role=tf_net&filename=net.exe", data=b"x", headers=h)
    assert code == 415
    # too large: refused from Content-Length, before the body is sent (the server then closes the connection)
    import http.client
    conn = http.client.HTTPConnection(base.removeprefix("http://"), timeout=30)
    conn.putrequest("POST", "/api/upload?project=own&role=tf_net&filename=big.csv")
    conn.putheader("X-PhosKinTime-Token", session.token)
    conn.putheader("Content-Length", str(2 << 20))
    conn.endheaders()
    assert conn.getresponse().status == 413
    conn.close()


# ------------------------------------------------------------------------------------------- validation

def test_validation_of_the_example_project(example):
    """The real ``phoskintime.networkmodel.run.api.validate_inputs`` on the synthetic example, in its subprocess (~20 s)."""
    report = example.validate("ex")
    assert report["ok"], report["errors"]
    assert report["counts"]
    assert str(example.workspace) not in json.dumps(report)  # local paths shown as <workspace>
    assert "<workspace>/ex/data/ms.csv" in json.dumps(report["counts"])


def test_validation_reports_missing_inputs(session, monkeypatch):
    session.create_project("own")
    seen = {}

    def fake(config):
        seen["config"] = config
        return {"ok": False, "errors": [f"kinase_net: file not found in {session.workspace}"], "warnings": [],
                "counts": {}}

    monkeypatch.setattr(backend, "validation_report", fake)
    report = session.validate("own")
    assert seen["config"] == session.workspace / "own" / "config.toml"
    assert not report["ok"] and report["errors"] == ["kinase_net: file not found in <workspace>"]


# ------------------------------------------------------------------------------------------------- runs

def test_run_start_and_stop(example, monkeypatch):
    calls = []

    def fake(config, output_dir):
        calls.append((config, output_dir))
        return SLEEPER

    monkeypatch.setattr(backend, "runner_command", fake)
    s = example
    st = s.start_run("ex", "first")
    run_dir = s.workspace / "ex" / "runs" / "first"
    assert calls == [(s.workspace / "ex" / "config.toml", run_dir)]
    assert st["state"] == "running"
    with pytest.raises(BusyError):
        s.start_run("ex", "second")  # one run at a time
    end = time.time() + 20
    while "sleeper started" not in "\n".join(s.job_status("ex", "first")["log"]) and time.time() < end:
        time.sleep(0.1)
    assert "sleeper started" in "\n".join(s.job_status("ex", "first")["log"])
    pid = s._jobs["ex/first"].process.pid
    st = s.stop("ex", "first")
    assert st["state"] == "stopped" and st["exit_code"] != 0
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)  # the process group is gone
    rec = json.loads((run_dir / backend.RUN_RECORD).read_text())
    assert rec["state"] == "stopped"
    # a new session (app restarted) reads the state from the run folder
    assert Session(s.workspace).job_status("ex", "first")["state"] == "stopped"
    with pytest.raises(ValueError):
        s.start_run("ex", "first")  # the folder exists


@pytest.mark.parametrize("code,state", [(0, "finished"), (3, "failed")])
def test_run_exit_codes(example, monkeypatch, code, state):
    monkeypatch.setattr(backend, "runner_command",
                        lambda config, out: [sys.executable, "-c", f"print('hello'); raise SystemExit({code})"])
    st = example.start_run("ex")
    st = _wait(example, "ex", st["run"])
    assert st["state"] == state and st["exit_code"] == code
    assert any("hello" in line for line in st["log"])
    assert [r["state"] for r in example.runs("ex")] == [state]


def test_run_needs_the_required_inputs(session, monkeypatch):
    monkeypatch.setattr(backend, "runner_command", lambda config, out: SLEEPER)
    session.create_project("own")
    with pytest.raises(ValueError, match="kinase_net"):
        session.start_run("own")
    with pytest.raises(PathError):
        session.start_run("own", "../escape")


def test_run_over_http(server, monkeypatch):
    session, base = server
    monkeypatch.setattr(backend, "runner_command", lambda config, out: SLEEPER)
    code, info = _api(base, session, "/api/project", {"project": "ex", "example": True})
    assert code == 200 and info["project"] == "ex"
    code, info = _api(base, session, "/api/settings", {"project": "ex", "settings": {"n_starts": 2}})
    assert code == 200 and info["settings"]["n_starts"] == 2
    code, st = _api(base, session, "/api/run", {"project": "ex", "name": "r1"})
    assert code == 200 and st["state"] == "running"
    code, st = _api(base, session, "/api/run", {"project": "ex", "name": "r2"})
    assert code == 409
    code, st = _api(base, session, "/api/job?project=ex&run=r1")
    assert code == 200 and st["state"] == "running"
    code, st = _api(base, session, "/api/stop", {"project": "ex", "run": "r1"})
    assert code == 200 and st["state"] == "stopped"
    code, runs = _api(base, session, "/api/runs?project=ex")
    assert [r["run"] for r in runs["runs"]] == ["r1"]


# ---------------------------------------------------------------------------------- results and bundle

def test_results_summary_of_a_synthetic_run(example):
    _synthetic_run(example)
    r = example.results("ex", "syn")
    s = r["summary"]
    assert s["objective"] == pytest.approx(0.04)
    assert (s["starts"], s["converged"], s["near_converged"], s["accepted"]) == (3, 2, 1, 3)
    assert s["model"] == "distributive" and sum(s["labels"].values()) == r["tables"]["parameters"]["total"]
    params = r["tables"]["parameters"]
    assert {"parameter", "value", "label"} <= set(params["columns"])
    assert r["tables"]["multistart"]["total"] == 3
    assert "posterior_draws" in [row[0] for row in r["tables"]["missing"]["rows"]]
    assert r["bundle"] is None
    names = {a["name"]: a for a in r["analyses"]}
    assert set(names) == set(backend.RUN_ANALYSES)
    assert names["summary"]["available"] and not names["insights"]["available"]
    json.dumps(r, allow_nan=False)  # JSON-safe
    assert [x["state"] for x in example.runs("ex")] == ["finished"]


def test_results_refuse_unfinished_runs(example):
    (example.workspace / "ex" / "runs" / "empty").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        example.results("ex", "empty")
    with pytest.raises(FileNotFoundError):
        example.make_bundle("ex", "empty")


def test_bundle_create_check_and_download(server):
    session, base = server
    session.create_example("ex")
    run_dir = _synthetic_run(session)
    code, _ = _api(base, session, "/api/bundle?project=ex&run=syn")
    assert code == 404  # not created yet
    code, b = _api(base, session, "/api/bundle", {"project": "ex", "run": "syn"})
    assert code == 200 and b["ok"] and b["bundle"] == "syn.pkt.zip" and not b["errors"]
    from phoskintime.networkmodel.run import api
    assert api.bundle_path(run_dir) == run_dir / "syn.pkt.zip"
    code, data = _req(base + f"/api/bundle?project=ex&run=syn&token={session.token}")
    assert code == 200 and data == (run_dir / "syn.pkt.zip").read_bytes()
    with zipfile.ZipFile(run_dir / "syn.pkt.zip") as z:
        assert z.namelist()
    assert session.results("ex", "syn")["bundle"] == "syn.pkt.zip"


def test_analysis_runs_with_options_from_the_run(example, monkeypatch):
    run_dir = _synthetic_run(example)
    seen = {}

    def fake(module, argv):
        seen["module"], seen["argv"] = module, list(argv)
        return [sys.executable, "-c", "import sys; print('ARGS', *sys.argv[1:])", *argv]

    monkeypatch.setattr(backend, "module_command", fake)
    st = example.start_analysis("ex", "syn", "summary")
    assert st["name"] == "summary"
    st = _wait(example, "ex", "syn", "summary")
    out = run_dir / "analysis" / "summary"
    assert st["state"] == "finished" and st["exit_code"] == 0
    assert seen["module"] == "phoskintime.networkmodel.analysis.summary_table"
    assert seen["argv"] == ["--runs", f"syn={run_dir}", "--out", str(out / "summary")]
    assert any(line.startswith("ARGS --runs syn=<workspace>/") for line in st["log"])
    assert (out / backend.JOB_RECORD).is_file()
    example.start_analysis("ex", "syn", "petab")
    _wait(example, "ex", "syn", "petab")
    assert seen["module"] == "phoskintime.networkmodel.exchange.petab"
    assert seen["argv"] == ["--run", str(run_dir), "--out", str(run_dir / "analysis" / "petab"), "--overwrite"]
    with pytest.raises(ValueError, match="needs"):
        example.start_analysis("ex", "syn", "insights")  # fitted_params_picked.json missing
    with pytest.raises(ValueError, match="unknown"):
        example.start_analysis("ex", "syn", "rm -rf")


def test_main_parses_its_options(monkeypatch, tmp_path):
    from phoskintime.networkmodel.app import __main__ as m
    import phoskintime.networkmodel.app.server as srv
    seen = {}
    monkeypatch.setattr(srv, "serve", lambda **kw: seen.update(kw) or 0)
    assert m.main(["--port", "0", "--no-browser", "--workspace", str(tmp_path), "--max-upload-mb", "1"]) == 0
    assert seen == {"port": 0, "open_browser": False, "workspace": tmp_path, "max_upload_bytes": 1 << 20}


# ------------------------------------------------------------------------------------------ SBGN maps (Explorer)

def _tiny_sbml(n_tf=120):
    """A small model with PhosKinTime's naming: genes A and NKX3_1 (an underscore), site S_620 of A, kinase K1 scaled
    by ck_K1, TF inputs with a positive, a negative, a zero and a long sum of weights."""
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("phoskintime_distributive")
    c = m.createCompartment(); c.setId("cell"); c.setConstant(True); c.setSize(1)

    def species(i, boundary=False):
        s = m.createSpecies(); s.setId(i); s.setCompartment("cell"); s.setInitialAmount(1.0)
        s.setBoundaryCondition(boundary); s.setHasOnlySubstanceUnits(True); s.setConstant(False)

    def param(i, v=None):
        p = m.createParameter(); p.setId(i); p.setConstant(v is not None)
        if v is not None:
            p.setValue(v)

    def rule(var, formula):
        r = m.createAssignmentRule(); r.setVariable(var); r.setMath(libsbml.parseL3Formula(formula))

    def reaction(i, reactants=(), products=(), modifiers=(), law="1"):
        r = m.createReaction(); r.setId(i); r.setReversible(False)
        for s in reactants:
            x = r.createReactant(); x.setSpecies(s); x.setStoichiometry(1); x.setConstant(True)
        for s in products:
            x = r.createProduct(); x.setSpecies(s); x.setStoichiometry(1); x.setConstant(True)
        for s in modifiers:
            r.createModifier().setSpecies(s)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(law))

    tfs = [f"TFD_T{j}" for j in range(n_tf)]
    for s in ["R_A", "P_A", "X_A_S_620", "R_NKX3_1", "P_NKX3_1"]:
        species(s)
    for s in ["K_K1", "TFD_POS", "TFD_NEG", "TFD_ZERO", *tfs]:
        species(s, boundary=True)
        rule(s, "1")
    param("ck_K1", 0.5)
    for p in ("Kt_K1", "S_A_S_620", "TFinput_A", "TFinput_NKX3_1", "Ptotal_A"):
        param(p)
    rule("Kt_K1", "ck_K1 * K_K1")
    rule("S_A_S_620", "-2 * Kt_K1")
    rule("TFinput_A", "(3 * TFD_POS + -1 * TFD_NEG + 0 * TFD_ZERO) / 2")
    rule("TFinput_NKX3_1", " + ".join(f"0.01 * {t}" for t in tfs) + " + 0.5 * Ptotal_A")
    rule("Ptotal_A", "P_A + X_A_S_620")
    reaction("rx_transcription_A", products=["R_A"], modifiers=["TFD_POS", "TFD_NEG", "TFD_ZERO"])
    reaction("rx_transcription_NKX3_1", products=["R_NKX3_1"], modifiers=tfs)
    reaction("rx_translation_A", products=["P_A"], modifiers=["R_A"])
    reaction("rx_phosphorylation_A_S_620", reactants=["P_A"], products=["X_A_S_620"], modifiers=["K_K1"])
    reaction("rx_mrna_A", reactants=["R_A"])
    return libsbml.writeSBMLToString(doc)


def test_sbgn_plan_reads_genes_sites_and_signed_weights():
    from phoskintime.networkmodel.app import sbgn
    from phoskintime.networkmodel.exchange.sbgn import _terms

    plan = sbgn.plan_from_sbml(_tiny_sbml())
    assert plan.genes == ["A", "NKX3_1"] and plan.sites == {"A": ["S_620"], "NKX3_1": []}
    assert plan.kinases == ["K1"] and plan.model_code == 0
    assert _terms(plan.assignments["S_A_S_620"]) == {"K_K1": -1.0}  # -2 * ck_K1 (0.5) * K_K1
    assert _terms(plan.assignments["TFinput_A"]) == {"TFD_POS": 1.5, "TFD_NEG": -0.5}  # / 2; the exact zero left out
    long = _terms(plan.assignments["TFinput_NKX3_1"])
    assert len(long) == 121 and long["Ptotal_A"] == 0.5  # a long sum (a deep chain of +) is read whole
    with pytest.raises(ValueError):
        sbgn.plan_from_sbml("<sbml/>")


def test_sbgn_maps_are_valid_signed_and_carry_the_libsbgnpy_notice():
    import re

    from phoskintime.networkmodel.app import sbgn

    out = sbgn.maps(_tiny_sbml(), "map", note="Scenario baseline.")
    pd, af = out["pd"].decode(), out["af"].decode()
    for text in (pd, af):
        assert "Copyright (c) 2025 Matthias König" in text and "MIT License" in text and "Scenario baseline." in text
        assert re.search(r"<map [^>]*>\s*<notes>", text)  # notes first, where SBGN-ML puts them
    arcs = lambda t: re.findall(r'<arc [^>]*class="([^"]+)"', t)  # noqa: E731
    pd_arcs = arcs(pd)
    assert pd_arcs.count("catalysis") == 1 and pd_arcs.count("stimulation") >= 1
    assert pd_arcs.count("inhibition") == 1  # TFD_NEG; TFD_ZERO is modulation, not inhibition
    assert pd_arcs.count("modulation") == 1
    assert "negative influence" in arcs(af)  # K1 -> A S_620 (weight -1)
    v = out["view"]["pd"]
    assert {"glyphs", "arcs"} <= set(v) and all({"id", "c", "b"} <= set(g) for g in v["glyphs"])
    ids = {g["id"] for g in v["glyphs"]}
    assert all(a["s"] in ids and a["t"] in ids for a in v["arcs"])  # ports resolved to their process glyphs


def test_sbgn_routes_need_a_result(server):
    session, base = server
    h = {"X-PhosKinTime-Token": session.token}
    code, _ = _req(base + "/api/explorer/sbgn?key=0000000000000000&scenario=baseline&kind=pd", headers=h)
    assert code == 404
    code, _ = _req(base + "/api/explorer/sbgn_view?key=0000000000000000&scenario=baseline&kind=xx", headers=h)
    assert code in (400, 404)


def test_the_web_app_exports_itself_as_a_portable_zip(session):
    """The Export button hands back the built directory, which is already the portable copy.

    The archive must carry every file under one relative top folder and nothing above it: unpacked and served,
    it is the whole app, and a path that escaped the folder would be a write outside it.
    """
    import zipfile as zf

    from phoskintime.networkmodel.app import explorer as ex
    from phoskintime.networkmodel.sim import panels_bundle

    x = ex.Explorer(session)
    token = "0123456789ab"
    root = session.workspace / ex.WEBAPP_DIR / token / panels_bundle.MODEL_ID
    (root / "models" / "default").mkdir(parents=True)
    (root / "index.html").write_text("<!DOCTYPE html><title>x</title>", encoding="utf-8")
    (root / "README.md").write_text("python -m http.server", encoding="utf-8")
    (root / "models" / "default" / "model.wasm").write_bytes(b"\0asm")
    data, name, ctype = x.webapp_archive(token)
    assert ctype == "application/zip" and name.endswith(".zip") and token in name
    with zf.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        top = {n.split("/", 1)[0] for n in names}
        assert len(top) == 1 and top.pop() == name[:-len(".zip")]
        assert not any(n.startswith("/") or ".." in n.split("/") for n in names), names
        assert {f"{name[:-4]}/index.html", f"{name[:-4]}/models/default/model.wasm"} <= set(names)
        assert z.read(f"{name[:-4]}/index.html").startswith(b"<!DOCTYPE html>")
    with pytest.raises(FileNotFoundError):
        x.webapp_archive("ffffffffffff")


def test_sbgn_view_keeps_the_lists_and_counts_apart(monkeypatch, session):
    from phoskintime.networkmodel.app import explorer as ex
    from phoskintime.networkmodel.app import sbgn

    x = ex.Explorer(session)
    out = sbgn.maps(_tiny_sbml(), "map")
    monkeypatch.setattr(x, "_sbgn_maps", lambda key, scenario: out)
    v = x.sbgn_view("k", "baseline", "pd")
    assert isinstance(v["glyphs"], list) and isinstance(v["arcs"], list)
    assert v["n_glyphs"] == len(v["glyphs"]) and v["n_arcs"] == len(v["arcs"]) and "König" in v["notice"]


# ------------------------------------------------------------------------------- run bundle in the Explorer

_SBML = ('<?xml version="1.0" encoding="UTF-8"?>\n<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" '
         'version="2"><model id="phoskintime_distributive"/></sbml>\n')


def _bundled_run(tmp_path, draws=True):
    """A synthetic run with a model and (optionally) Laplace draws, and its bundle zip."""
    import numpy as np
    import pandas as pd

    from phoskintime.common.bundle.build import make_bundle
    from phoskintime.common.bundle.synthetic import write_synthetic_run

    run = write_synthetic_run(tmp_path / "src" / "syn-run", git_commit="a" * 40)
    (run / "model").mkdir(exist_ok=True)
    (run / "model" / "model.xml").write_text(_SBML)
    if draws:
        names = list(pd.read_csv(run / "parameter_status.csv")["parameter"])
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"chain": 0, **{n: rng.lognormal(size=12) for n in names[:-1]}})  # the last one fixed
        (run / "posterior").mkdir(exist_ok=True)
        df.to_csv(run / "posterior" / "posterior_samples.csv", index=False)
    return run, make_bundle(run, tmp_path / "syn-run.pkt.zip", zip=True)


def _open(session, zip_path, name="syn-run.pkt.zip"):
    import shutil
    up = session.bundle_upload_path()
    shutil.copy(zip_path, up)
    try:
        return session.open_bundle(up, name)
    finally:
        up.unlink()


def test_bundle_unpacks_what_the_explorer_reads_as_the_run_has_it(session, tmp_path):
    import pandas as pd

    from phoskintime.networkmodel.app.explorer import _baseline_times, _family, observed_points
    from phoskintime.networkmodel.sim.run import load_draws

    run, zip_path = _bundled_run(tmp_path)
    b = _open(session, zip_path)
    assert b["run"] == "syn-run" and b["draws"] is True and len(b["bundle"]) == 12
    folder, name = session.bundle_dir(b["bundle"])
    assert name == "syn-run" and session._inside(folder)
    assert (folder / "model" / "model.xml").read_bytes() == (run / "model" / "model.xml").read_bytes()
    assert (folder / "metadata.json").read_bytes() == (run / "metadata.json").read_bytes()
    meta = json.loads((run / "metadata.json").read_text())
    assert _baseline_times(folder) == (meta["effective_settings"].get("baseline_times") or {})
    assert _family(folder, None) == meta["effective_settings"]["model"]
    # observed points: the run's own observed values, every one of them, unchanged
    traj = pd.read_csv(run / "model_trajectories.csv")
    obs_col = next(c for c in ("value_obs", "observed", "fc_obs", "obs") if c in traj)
    n_obs = int(traj[obs_col].notna().sum())
    got = sum(len(pd.read_csv(f)) for f in (folder / "observations_scaled").glob("*.csv"))
    assert got == n_obs
    variables = [f"R_{p}" for p in pd.read_csv(folder / "observations_scaled" / "rna.csv")["protein"].unique()]
    assert observed_points(folder, variables)
    # posterior draws: the same values, rows and parameters as the run's (the fixed parameter is left out)
    dr, db = load_draws(run, n=200), load_draws(folder, n=200)
    assert sorted(dr.columns) == sorted(db.columns)
    assert dr[sorted(dr.columns)].to_numpy().tobytes() == db[sorted(dr.columns)].to_numpy().tobytes()
    # opened again: the same folder, not unpacked again
    stamp = (folder / "model" / "model.xml").stat().st_mtime_ns
    assert _open(session, zip_path) == b and (folder / "model" / "model.xml").stat().st_mtime_ns == stamp
    assert not list((session.workspace / backend.BUNDLE_DIR).glob("incoming-*"))


def test_bundle_without_draws_and_refused_bundles(session, tmp_path):
    _, zip_path = _bundled_run(tmp_path, draws=False)
    b = _open(session, zip_path)
    assert b["draws"] is False
    assert not (session.bundle_dir(b["bundle"])[0] / "posterior").exists()
    with pytest.raises(UploadError) as e:
        session.check_bundle_upload("run.tar.gz", 10)
    assert e.value.status == 415
    with pytest.raises(UploadError) as e:
        session.check_bundle_upload("run.zip", backend.DEFAULT_MAX_BUNDLE_BYTES + 1)
    assert e.value.status == 413
    junk = tmp_path / "junk.zip"
    junk.write_bytes(b"not a zip")
    with pytest.raises(UploadError) as e:
        _open(session, junk, "junk.zip")
    assert e.value.status == 422
    # a zip that is not a valid bundle (a file changed after bundling) is refused by the contract check
    changed = tmp_path / "changed.zip"
    with zipfile.ZipFile(zip_path) as zin, zipfile.ZipFile(changed, "w") as zout:
        for i in zin.infolist():
            data = zin.read(i)
            zout.writestr(i, data + b" " if i.filename.endswith("provenance/metadata.json") else data)
    with pytest.raises(UploadError) as e:
        _open(session, changed, "changed.zip")
    assert e.value.status == 422 and "sha256" in str(e.value)
    for bad in ("../x", "ABCDEF123456", "", "0123456789ab/.."):
        with pytest.raises((PathError, KeyError)):
            session.bundle_dir(bad)


def test_bundle_upload_over_http_opens_the_explorer_source(server, tmp_path):
    session, base = server
    _, zip_path = _bundled_run(tmp_path)
    h = {"X-PhosKinTime-Token": session.token}
    code, body = _req(base + "/api/explorer/bundle?filename=syn-run.pkt.zip", data=zip_path.read_bytes(), headers=h)
    assert code == 200, body
    b = json.loads(body)
    assert b["run"] == "syn-run" and b["draws"] is True
    code, _ = _req(base + "/api/explorer/bundle?filename=syn-run.pkt.zip", data=zip_path.read_bytes())
    assert code == 403  # the session token is needed
    code, _ = _req(base + "/api/explorer/bundle?filename=x.txt", data=b"x", headers=h)
    assert code == 415
    code, body = _req(base + "/api/explorer/model?bundle=0123456789ab", headers=h)
    assert code == 404


# --------------------------------------------------------------- phosphosites of sequential and combinatorial models

@pytest.mark.parametrize("code", [0, 1, 2, 4])
def test_site_carriers_are_the_fits_observables(code, tmp_path):
    """The states carrying a site are those the fit (and the PEtab export) sum for its observed fold change."""
    import re

    import phoskintime.networkmodel.exchange.sbml as ex
    from phoskintime.networkmodel.app.explorer import site_carriers
    from phoskintime.networkmodel.exchange.petab import series_formula
    from phoskintime.networkmodel.exchange.sbml_model import write_sbml
    from tests.test_export_petab import Sys

    s = Sys(code)
    plan = ex.make_plan(s, s.p, model_code=code)
    write_sbml(plan, s, tmp_path / "m.xml")
    carriers = site_carriers((tmp_path / "m.xml").read_text())
    for pi, gene in enumerate(s.idx.proteins):
        for si, site in enumerate(s.idx.sites[pi]):
            _, formula = series_formula(plan, s.idx, s.y0(), "phospho", pi, si)
            assert sorted(carriers[(gene, site)]) == sorted(set(re.findall(r"\b(?:X|M)_[A-Za-z0-9_]+", formula)))


@pytest.mark.parametrize("code", [0, 1, 2])
def test_explorer_shows_site_occupancy_and_keeps_the_dynamics(code, tmp_path):
    import phoskintime.networkmodel.exchange.sbml as ex
    from phoskintime.networkmodel.app.explorer import var_label, variables_of, with_site_occupancy
    from phoskintime.networkmodel.exchange.sbml_model import write_sbml
    from phoskintime.networkmodel.sim.model import FittedModel
    from tests.test_export_petab import Sys

    s = Sys(code)
    write_sbml(ex.make_plan(s, s.p, model_code=code), s, tmp_path / "m.xml")
    model = FittedModel.from_sbml((tmp_path / "m.xml").read_text(), "m.xml")
    out = with_site_occupancy(model)
    if code == 0:  # distributive: the site is its own state
        assert out is model
        return
    rules = out.rules()
    assert set(out.species) == set(model.species) and out.parameters == model.parameters  # nothing simulated changes
    assert {k: v for k, v in rules.items() if not k.startswith("Xsite_")} == model.rules()
    if code == 1:
        assert rules["Xsite_EGFR_T_693"].replace(" ", "") == "X_EGFR_T_693+X_EGFR_Y_1172"
    else:
        assert set(rules["Xsite_EGFR_Y_1172"].replace(" ", "").split("+")) == {"M_EGFR_2", "M_EGFR_3"}
    variables = variables_of(out)
    assert "Xsite_EGFR_T_693" in variables and var_label("Xsite_EGFR_T_693", variables) == "EGFR pT693"
    if code == 1:
        assert var_label("X_EGFR_T_693", variables) == "EGFR pT693 (chain state)"


def test_site_fold_change_uses_the_phospho_baseline():
    from phoskintime.networkmodel.app.explorer import baseline_index

    t = [0.0, 1.0, 2.0, 4.0]
    got = baseline_index(t, ["R_A", "P_A", "Xsite_A_S_1", "X_A_S_1"], {"rna": 4.0, "protein": 0.0, "phospho": 1.0})
    assert got.tolist() == [3, 0, 1, 1]
