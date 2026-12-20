"""The app (``phoskintime.networkmodel.app``, as TFOpt's tests/test_app.py): the token check, the loopback binding, the
page without a run and its list of commands, the removed panels' routes, a run folder opened from the command line,
the web app's page and shell, SBGN maps, run bundles in the Explorer and the Explorer's phosphosites.

Only synthetic run folders (``phoskintime.common.bundle.synthetic``, ``tests.test_export_petab.Sys``) are used: no real
data, no network-model fit.
"""
import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from html import escape as html_escape
from pathlib import Path

import pytest
import sbmlsim

from phoskintime.networkmodel.app import backend
from phoskintime.networkmodel.app.backend import PathError, Session, UploadError
from phoskintime.networkmodel.app.server import make_server


@pytest.fixture()
def session(tmp_path):
    return Session(tmp_path / "ws")


def _stop_engine(httpd):
    """End the Explorer's simulation process of a server, if a test started one."""
    engine = getattr(httpd.RequestHandlerClass.explorer, "_engine", None)
    if engine is not None:
        engine[0].terminate()
        engine[0].join(5)


@pytest.fixture()
def server(session):
    httpd = make_server(session, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield session, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()
    _stop_engine(httpd)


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


def _synthetic_run(folder, run="syn"):
    """A synthetic finished run folder (``write_synthetic_run``) with a model, outside the workspace."""
    from phoskintime.common.bundle.synthetic import write_synthetic_run
    from phoskintime.networkmodel.sim import conformance

    out = write_synthetic_run(Path(folder) / run, git_commit="a" * 40)
    (out / "model").mkdir(exist_ok=True)
    (out / "model" / "model.xml").write_text((conformance.GOLDEN / "distributive.xml").read_text())
    return out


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
    code, _ = _req(base + "/api/explorer/simulate", data=json.dumps({"run": "x"}).encode(),
                   headers={"Content-Type": "application/json"})
    assert code == 403
    code, _ = _req(base + "/api/state", headers={"X-PhosKinTime-Token": session.token, "Host": "evil.example:80"})
    assert code == 403
    code, state = _api(base, session, "/api/state")
    assert code == 200 and state["workspace"] == str(session.workspace)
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


# ------------------------------------------------------------------------------------ the web app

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


def test_a_run_folder_is_opened_from_the_command_line_and_named_by_the_page(session, tmp_path):
    """The browser never names a path: a run folder is opened by ``phoskintime app RUN_FOLDER`` (`open_run`), and the
    page asks for it by the name that returns. A folder that is not a finished run is refused with what it lacks."""
    run = _synthetic_run(tmp_path / "a")
    rec = session.open_run(run)
    assert rec == {"run": "syn", "path": str(run.resolve())}
    assert session.run_folder("syn") == run.resolve()
    assert session.open_run(run) == rec  # opened again: the same name
    other = _synthetic_run(tmp_path / "b")  # another folder of the same name gets a name of its own
    assert session.open_run(other)["run"] == "syn-2" and session.run_folder("syn-2") == other.resolve()
    for bad in ("../x", "/etc", "", "a/b", ".hidden"):
        with pytest.raises(PathError):
            session.run_folder(bad)
    with pytest.raises(KeyError, match="phoskintime app RUN_FOLDER"):
        session.run_folder("never-opened")
    with pytest.raises(FileNotFoundError, match="no such run folder"):
        session.open_run(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="model/model.xml and no scalar_objective.csv"):
        session.open_run(empty)
    (empty / "manifest.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="bundle create RUN_FOLDER --zip"):
        session.open_run(empty)
    (run / "model" / "model.xml").unlink()  # the run lost its model after it was opened
    with pytest.raises(FileNotFoundError, match="any more"):
        session.run_folder("syn")
    assert not any(p.name.startswith(".explorer") for p in run.iterdir())  # nothing written into the run


def test_the_page_without_a_run_says_how_to_open_one_and_lists_the_commands(server):
    """``phoskintime app`` with no run: a page that says to open a run folder or a bundle, with the command for
    everything the removed panels did."""
    session, base = server
    code, html = _req(base + f"/?token={session.token}")
    page = html.decode()
    assert code == 200 and "Open a run" in page and "__CLI_COMMANDS__" not in page
    assert "phoskintime app RUN_FOLDER" in page and "phoskintime app RUN.pkt.zip" in page
    assert 'id="bundle-file"' in page  # a bundle can be opened in the page
    for _task, command, _doc in backend.CLI_COMMANDS:
        for c in command.split(";"):
            assert html_escape(c.strip()) in page, c
    for gone in ('data-step="project"', 'data-panel="setup"', 'data-panel="validation"', 'data-panel="run"',
                 'data-panel="results"', "side-nav"):
        assert gone not in page, gone
    code, state = _api(base, session, "/api/state")
    assert code == 200 and state["source"] is None and state["workspace"] == str(session.workspace)


def test_the_commands_on_the_page_are_commands_of_the_cli():
    """Every command the page names for a removed panel is a command of ``phoskintime`` (or of its bundle group),
    and every removed panel has one: set up, validate, run, results and bundle, analyses, experiments, exports."""
    from phoskintime.config import cli

    names = {c.name or c.callback.__name__ for c in cli.app.registered_commands}
    names |= {g.name for g in cli.app.registered_groups}
    used = set()
    for _task, command, doc in backend.CLI_COMMANDS:
        assert (Path(__file__).resolve().parents[1] / "docs" / "Documentation" / doc).is_file(), doc
        for c in command.split(";"):
            words = c.split()
            assert words[0] == "phoskintime" and words[1] in names, c
            used.add(words[1])
    assert {"example", "validate", "run", "bundle", "analyze", "simulate", "export"} <= used


def test_the_removed_panels_have_no_routes(server):
    """Projects, settings, uploads, validation, runs, results, the bundle, analyses and experiments are gone from
    the server, not only from the page: their routes answer 404."""
    session, base = server
    for path in ("/api/project?project=ex", "/api/config?project=ex", "/api/runs?project=ex", "/api/job?project=ex",
                 "/api/results?project=ex&run=r", "/api/experiments?project=ex&run=r", "/api/bundle?project=ex&run=r",
                 "/api/experiment-bundle?project=ex&run=r&name=x"):
        assert _api(base, session, path)[0] == 404, path
    for path in ("/api/project", "/api/project/input", "/api/settings", "/api/validate", "/api/run", "/api/stop",
                 "/api/experiment", "/api/analysis", "/api/bundle"):
        assert _api(base, session, path, {"project": "ex"})[0] == 404, path
    code, _ = _req(base + "/api/upload?project=ex&role=ms&filename=x.csv", data=b"a,b\n",
                   headers={"X-PhosKinTime-Token": session.token})
    assert code == 404 and not (session.workspace / "ex").exists()


def test_the_page_opens_the_run_the_app_was_started_on(server, tmp_path):
    from phoskintime.networkmodel.app.server import open_source

    session, base = server
    run = _synthetic_run(tmp_path)
    assert open_source(session, run) == {"run": {"run": "syn", "path": str(run.resolve())}}
    code, state = _api(base, session, "/api/state")
    assert code == 200 and state["source"] == {"run": {"run": "syn", "path": str(run.resolve())}}
    with pytest.raises(FileNotFoundError, match="neither a run folder nor a run bundle"):
        open_source(session, tmp_path / "nothing.pkt.zip")


def test_main_parses_its_options(monkeypatch, tmp_path):
    from phoskintime.networkmodel.app import __main__ as m
    import phoskintime.networkmodel.app.server as srv
    seen = {}
    monkeypatch.setattr(srv, "serve", lambda **kw: seen.update(kw) or 0)
    assert m.main(["--port", "0", "--no-browser", "--workspace", str(tmp_path)]) == 0
    assert seen == {"port": 0, "open_browser": False, "workspace": tmp_path, "source": None}
    assert m.main([str(tmp_path / "run.pkt.zip"), "--no-browser"]) == 0
    assert seen["source"] == tmp_path / "run.pkt.zip"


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
