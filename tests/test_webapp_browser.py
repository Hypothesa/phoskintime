"""The exported web app, opened in a real browser.

Every other test of the app runs it under Node against a DOM stub, which cannot see the faults that have actually
shipped: a ``Content-Security-Policy`` without ``'unsafe-inline'`` for ``style-src`` renders the page blank,
because sbmlsim-web installs its component CSS as a ``<style>`` in each shadow root and writes every curve's paint
as a ``style=`` attribute; and a loop over an undeclared variable in the page shell threw a ``ReferenceError`` out
of ``mount`` so that no panel was ever created. Both needed a browser to see.

This runs the real thing. It serves the exported folder (``file://`` cannot work: a browser refuses ES modules,
WebAssembly instantiation and Web Workers from that origin), opens it in headless Firefox, and has the page report
what happened back to this server -- the harness fetches a ``/__result`` URL carrying the panel and curve counts
and any console error, which the server records. No browser-automation dependency: the page is the reporter.

Skipped where Firefox is not installed, so a machine or a CI runner without one is not failed by it.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

FIREFOX = shutil.which("firefox")
pytestmark = pytest.mark.skipif(FIREFOX is None, reason="no firefox: the browser check needs one installed")

#: How long the page may take to compile the model and draw. Generous: the engine and the model are WebAssembly.
TIMEOUT = 180.0

#: Loaded into the served folder; reports back to the server instead of needing a driver.
HARNESS = """<!doctype html><meta charset="utf-8"><title>phoskintime webapp check</title>
<body><iframe id="app" src="./index.html" style="width:1200px;height:900px;border:0"></iframe>
<script>
const started = Date.now(), errors = [];
addEventListener("error", e => errors.push(String(e.message || e)));
// This catches errors of the harness itself. An error thrown inside the frame does not reach this window, and
// attaching a listener to the frame instead was measured to break the reporting of a failure, so it is not done:
// "no curve was drawn" is what fails this test, and it is what caught the fault that actually shipped.
function report(fields) {
  const q = new URLSearchParams({...fields, errors: JSON.stringify(errors.slice(0, 5))});
  // a navigation the server records; keepalive so it survives the window closing
  fetch("/__result?" + q.toString(), {keepalive: true}).then(() => setTimeout(() => window.close(), 50));
}
function look() {
  const w = document.getElementById("app").contentWindow;
  let doc;
  try { doc = w.document; } catch (e) { return report({ok: 0, why: "cross-origin: " + e}); }
  // the shell's own panels, and the curves the library drew inside their shadow roots
  const panels = doc.querySelectorAll("sbmlsim-panel");
  let curves = 0, drawn = 0;
  panels.forEach(p => {
    const root = p.shadowRoot;
    if (!root) return;
    const paths = root.querySelectorAll("svg path, canvas");
    if (paths.length) { drawn += 1; curves += paths.length; }
  });
  const loading = (doc.body ? doc.body.textContent : "").includes("loading the model");
  if (drawn > 0) return report({ok: 1, panels: panels.length, drawn: drawn, curves: curves,
                                seconds: ((Date.now() - started) / 1000).toFixed(1)});
  if (Date.now() - started > %(timeout)d * 1000)
    return report({ok: 0, why: loading ? "still loading the model" : "no curve was drawn",
                   panels: panels.length, seconds: ((Date.now() - started) / 1000).toFixed(1)});
  setTimeout(look, 250);
}
addEventListener("load", () => setTimeout(look, 500));
</script></body>
"""


class _Recorder(SimpleHTTPRequestHandler):
    """Serves the exported folder and records the one ``/__result`` the harness sends."""

    result: dict = {}
    seen = threading.Event()

    def do_GET(self):  # noqa: N802 - the stdlib's name
        if urlparse(self.path).path == "/__result":
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            type(self).result = q
            type(self).seen.set()
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def log_message(self, *a):  # keep pytest's output readable
        pass


def _serve(folder: Path):
    """Serve ``folder`` on a free port; returns (port, shutdown)."""
    handler = partial(_Recorder, directory=str(folder))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd.server_address[1], httpd.shutdown


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A small exported web app: the toy model of the panel tests, not a real run."""
    from phoskintime.networkmodel.sim import panels_bundle

    tmp = tmp_path_factory.mktemp("webapp")
    from tests.test_panels import _model

    model = _model(1, tmp)
    report = panels_bundle.build(None, tmp / "export", model=model, points=20, data=False, end=10.0)
    folder = Path(report["path"])
    assert (folder / "index.html").is_file(), sorted(p.name for p in folder.iterdir())
    return folder


def test_the_exported_app_draws_in_a_real_browser(exported):
    """The page mounts, compiles its model and draws a curve, with nothing on the console.

    This is the check that the Node tests cannot make: it exercises the real CSP, the real paint and the real
    shadow DOM, which is where every browser-only fault of this app has been.
    """
    _Recorder.result, _Recorder.seen = {}, threading.Event()
    (exported / "__check.html").write_text(HARNESS % {"timeout": int(TIMEOUT - 30)}, encoding="utf-8")
    port, shutdown = _serve(exported)
    proc = None
    try:
        # A profile of this run's own, and a session of its own. Firefox is single-instance: with the user's
        # default profile a browser already running (or one a previous run leaked) takes the lock, and the new
        # launch neither loads the page nor reports -- measured, as a run that passed in 8 s and then timed out
        # at 180 s with a stale instance alive.
        profile = exported.parent / "firefox-profile"
        profile.mkdir(exist_ok=True)
        proc = subprocess.Popen(
            [FIREFOX, "--headless", "--no-remote", "--new-instance", "--profile", str(profile),
             f"http://127.0.0.1:{port}/__check.html"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        assert _Recorder.seen.wait(TIMEOUT), (
            f"the page never reported back within {TIMEOUT:g} s; it did not reach the point of drawing")
        res = _Recorder.result
    finally:
        if proc is not None:
            # the whole group: firefox forks, and terminating only the launcher leaves the browser running
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
        shutdown()

    assert res.get("ok") == "1", f"the app did not draw: {res.get('why')!r} ({res})"
    assert int(res.get("drawn", 0)) >= 1, res
    assert int(res.get("curves", 0)) >= 1, res
    # the harness's own errors; one thrown inside the frame is not visible here (see the harness)
    assert json.loads(res.get("errors", "[]")) == [], f"the page logged errors: {res['errors']}"


#: The bug path, in the browser: a link to MAPK1's experiment, then EGFR chosen from the gene list.
NAV_HARNESS = """<!doctype html><meta charset="utf-8"><title>phoskintime webapp navigation check</title>
<body><iframe id="app" src="./index.html?page=experiment&gene=MAPK1" style="width:1200px;height:900px;border:0">
</iframe>
<script>
const started = Date.now(), steps = {};
function report(fields) {
  const q = new URLSearchParams({...fields, steps: JSON.stringify(steps)});
  fetch("/__result?" + q.toString(), {keepalive: true}).then(() => setTimeout(() => window.close(), 50));
}
const doc = () => document.getElementById("app").contentWindow.document;
const panels = () => [...doc().querySelectorAll("sbmlsim-panel")];
const drawn = () => panels().some(p => p.shadowRoot && p.shadowRoot.querySelectorAll("svg path, canvas").length);
function snap() {
  const sel = (n) => doc().querySelector(`select[name="${n}"]`);
  return {panels: panels().map(p => p.getAttribute("panel")), drawn: drawn(),
          diagram: !!doc().querySelector(".pkt-figure svg"),
          gene: sel("gene") ? sel("gene").value : null, view: sel("view") ? sel("view").value : null,
          tabs: doc().querySelectorAll("button.pkt-tab:not(.pkt-export)").length};
}
function wait(cond, then, why) {
  if (cond()) return then();
  if (Date.now() - started > %(timeout)d * 1000) return report({ok: 0, why});
  setTimeout(() => wait(cond, then, why), 250);
}
addEventListener("load", () => wait(drawn, () => {
  steps.reload = snap();
  const g = doc().querySelector('select[name="gene"]');
  g.value = "EGFR";
  g.dispatchEvent(new Event("change", {bubbles: true}));
  wait(() => drawn() && panels().some(p => p.getAttribute("panel").endsWith("__EGFR")), () => {
    steps.egfr = snap();
    report({ok: 1, seconds: ((Date.now() - started) / 1000).toFixed(1)});
  }, "EGFR's experiment never drew");
}, "MAPK1's experiment never drew"));
</script></body>
"""


def test_the_experiment_view_follows_the_chosen_gene_in_a_real_browser(exported):
    """A link to one gene's experiment opens that gene's, with the diagram, and the gene list switches it.

    The fault this pins was reported from the app: a block clicked in the diagram showed the right gene, but the
    Experiment view opened the first protein, because the export carried no other gene's experiment.
    """
    _Recorder.result, _Recorder.seen = {}, threading.Event()
    (exported / "__nav.html").write_text(NAV_HARNESS % {"timeout": int(TIMEOUT - 30)}, encoding="utf-8")
    port, shutdown = _serve(exported)
    proc = None
    try:
        profile = exported.parent / "firefox-profile-nav"
        profile.mkdir(exist_ok=True)
        proc = subprocess.Popen(
            [FIREFOX, "--headless", "--no-remote", "--new-instance", "--profile", str(profile),
             f"http://127.0.0.1:{port}/__nav.html"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        assert _Recorder.seen.wait(TIMEOUT), f"the page never reported back within {TIMEOUT:g} s"
        res = _Recorder.result
    finally:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
        shutdown()

    steps = json.loads(res.get("steps", "{}"))
    assert res.get("ok") == "1", f"{res.get('why')!r}: {steps}"
    assert steps["reload"]["panels"] == ["experiment_inhibit__MAPK1"], steps
    assert steps["reload"]["gene"] == "MAPK1" and steps["reload"]["view"] == "experiment", steps
    assert steps["reload"]["diagram"] is True, "the Experiment view drew no diagram"
    assert steps["reload"]["tabs"] == 0, "the pages are still tab buttons"
    assert steps["egfr"]["panels"] == ["experiment_inhibit__EGFR"] and steps["egfr"]["drawn"], steps


@pytest.fixture(scope="module")
def exported_generated(tmp_path_factory):
    """The exported web app of a model with generated forms (models/examples/methylation_chain.toml, built without
    data): the F_<gene>_<code> species, the sites' occupancies as the sums of the forms that name them."""
    from phoskintime.networkmodel.sim import panels_bundle
    from phoskintime.networkmodel.sim.model import FittedModel
    from tests.test_bundle_1_4 import _unfitted

    tmp = tmp_path_factory.mktemp("webapp-generated")
    folder, _ = _unfitted(tmp)
    model = FittedModel.from_sbml((folder / "model.xml").read_text(), "model.xml")
    report = panels_bundle.build(None, tmp / "export", model=model, points=20, data=False, end=10.0)
    out = Path(report["path"])
    assert (out / "index.html").is_file(), sorted(p.name for p in out.iterdir())
    return out


def test_the_exported_app_of_generated_forms_draws_in_a_real_browser(exported_generated):
    """The same check as for the toy model, on a model whose forms are generated (phase 3b)."""
    test_the_exported_app_draws_in_a_real_browser(exported_generated)
