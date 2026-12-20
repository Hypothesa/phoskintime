"""The app itself, opened in a real browser: the page without a run, the Explorer on a run folder, and the web app
the Explorer's **Web app** button opens.

tests/test_webapp_browser.py opens the exported web app as a static folder; this opens the app's own server, with its
token, its Content-Security-Policy and its routes, which is where front-end glue breaks unseen (an id the page no
longer has, a query the server no longer reads). As there, no browser-automation dependency: a harness page served
by the test reports back to the server. It is served from the app's own origin by a test-only subclass of the app's
request handler (``/__check.html``, ``/__open``, ``/__result``; the app's own routes are untouched), and it opens the
app in a window of its own rather than a frame, because the app refuses to be framed (``X-Frame-Options: DENY``,
``frame-ancestors 'none'``) and the test keeps every header the app sends.

Steps, in one headless Firefox:

1. ``/`` without a run: the "Open a run" page with its table of commands, the Explorer hidden;
2. ``/__open`` opens the synthetic run folder server-side (as ``phoskintime app RUN_FOLDER``); ``/`` again: the
   Explorer loads the model, **Start** simulates the time course and uPlot draws the plots;
3. **Web app ↗**: the link it makes is followed in a window of its own, where sbmlsim-web compiles the model and
   draws curves in its panels.

Skipped where Firefox is not installed. Only a synthetic run (``tests.test_explorer_pipeline._write_run``) is used.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

FIREFOX = shutil.which("firefox")
pytestmark = pytest.mark.skipif(FIREFOX is None, reason="no firefox: the browser check needs one installed")

#: the whole run: the Explorer's first simulation and the web app's first build (it compiles the model) included
TIMEOUT = 300.0

HARNESS = """<!doctype html><meta charset="utf-8"><title>phoskintime app check</title>
<body><script>
const T = %(token)s, started = Date.now(), steps = {}, errors = [];
function report(fields) {
  const q = new URLSearchParams({...fields, steps: JSON.stringify(steps), errors: JSON.stringify(errors.slice(0, 5))});
  fetch("/__result?" + q.toString(), {keepalive: true});
}
function wait(cond, then, why) {
  let ok = false;
  try { ok = cond(); } catch (e) { ok = false; }
  if (ok) return then();
  if (Date.now() - started > %(timeout)d * 1000) return report({ok: 0, why: why + " | " + snap()});
  setTimeout(() => wait(cond, then, why), 250);
}
function watch(w, name) {  // errors and console errors of a window, from its first script on
  w.addEventListener("error", (e) => errors.push(name + ": " + (e.message || e)));
  const ce = w.console.error.bind(w.console);
  w.console.error = (...a) => { errors.push(name + ": " + a.map(String).join(" ")); ce(...a); };
}
const doc = (w) => w.document;
function snap() {  // what the app window shows, for the report of a step that did not finish
  try {
    const d = doc(w), t = (sel) => ((d.querySelector(sel) || {}).textContent || "").slice(0, 300);
    const hid = (sel) => { const e = d.querySelector(sel); return e ? String(e.hidden) : "none"; };
    return JSON.stringify({url: String(w.location), ready: d.readyState, open: hid('section[data-panel="open"]'),
      explorer: hid('section[data-panel="explorer"]'), root: t("#explorer-root"), why: t("#xp-why"),
      status: t("#xp-status"), chip: t("#xp-chip"), plots: d.querySelectorAll("#xp-plots > *").length});
  } catch (e) { return "no snapshot: " + e; }
}
// 1. the page without a run
let w = window.open("/?token=" + T, "app", "width=1300,height=1000");
w.addEventListener("DOMContentLoaded", () => watch(w, "page"));
wait(() => doc(w).readyState === "complete" && doc(w).querySelector('section[data-panel="open"]')
            && !doc(w).querySelector('section[data-panel="open"]').hidden
            && doc(w).querySelectorAll("table.cli tbody tr").length > 0, () => {
  const d = doc(w);
  steps.empty = {open: !d.querySelector('section[data-panel="open"]').hidden,
                 explorer: !d.querySelector('section[data-panel="explorer"]').hidden,
                 commands: d.querySelectorAll("table.cli tbody tr").length,
                 text: d.querySelector('section[data-panel="open"] pre').textContent};
  // 2. the run opened from the command line, and the Explorer on it
  fetch("/__open").then(() => {
    w.location.href = "/?token=" + T;
    setTimeout(() => wait(() => doc(w).readyState === "complete" && doc(w).querySelector("#xp-preset"), () => {
      const d = doc(w);
      watch(w, "explorer");
      steps.explorer = {open: !d.querySelector('section[data-panel="open"]').hidden,
                        explorer: !d.querySelector('section[data-panel="explorer"]').hidden,
                        chip: d.querySelector("#source-chip").textContent};
      // the time course as fitted, on a short grid (the form opens on a custom experiment, which needs a change)
      d.querySelector("#xp-preset").value = "timecourse";
      d.querySelector("#xp-preset").dispatchEvent(new w.Event("change", {bubbles: true}));
      d.querySelector("#xp-tend").value = "60";
      d.querySelector("#xp-n").value = "200";
      d.querySelector("#xp-n").dispatchEvent(new w.Event("input", {bubbles: true}));
      wait(() => !d.querySelector("#xp-run").disabled, () => {
      d.querySelector("#xp-run").click();
      wait(() => d.querySelectorAll("#xp-plots .uplot canvas").length > 0, () => {
        steps.explorer.plots = d.querySelectorAll("#xp-plots .uplot").length;
        steps.explorer.errorMsgs = d.querySelectorAll("#explorer-root .msg.error").length;
        // 3. the web app: the link the button makes, followed in a window of its own
        let href = null;
        const click = w.HTMLAnchorElement.prototype.click;
        w.HTMLAnchorElement.prototype.click = function () { href = this.getAttribute("href"); };
        d.querySelector("#xp-webapp-open").click();
        w.HTMLAnchorElement.prototype.click = click;
        steps.webapp = {href};
        const v = window.open(href, "webapp", "width=1300,height=1000");
        v.addEventListener("DOMContentLoaded", () => watch(v, "webapp"));
        wait(() => [...doc(v).querySelectorAll("sbmlsim-panel")].some(
                     (p) => p.shadowRoot && p.shadowRoot.querySelectorAll("svg path, canvas").length), () => {
          const panels = [...doc(v).querySelectorAll("sbmlsim-panel")];
          steps.webapp.panels = panels.length;
          steps.webapp.drawn = panels.filter((p) => p.shadowRoot
                                             && p.shadowRoot.querySelectorAll("svg path, canvas").length).length;
          steps.webapp.msg = (doc(v).querySelector("#msg") || {}).textContent || "";
          report({ok: 1, seconds: ((Date.now() - started) / 1000).toFixed(1)});
        }, "the web app drew no curve: " + ((doc(v).querySelector("#msg") || {}).textContent || ""));
      }, "the Explorer drew no plot");
      }, "Start stayed disabled for the time course");
    }, "the Explorer did not load the run"), 500);
  });
}, "the page without a run did not render");
</script></body>
"""


def _write_firefox_prefs(profile: Path) -> None:
    """Let the harness open the app's windows (no pop-up blocker) and keep Firefox quiet."""
    profile.mkdir(exist_ok=True)
    (profile / "user.js").write_text("\n".join([
        'user_pref("dom.disable_open_during_load", false);',
        'user_pref("dom.popup_maximum", -1);',
        'user_pref("browser.shell.checkDefaultBrowser", false);',
        'user_pref("datareporting.policy.dataSubmissionEnabled", false);',
        'user_pref("browser.aboutwelcome.enabled", false);']) + "\n", encoding="utf-8")


def test_the_app_renders_both_views_in_a_real_browser(tmp_path):
    from phoskintime.networkmodel.app import server
    from phoskintime.networkmodel.app.backend import Session
    from tests.test_explorer_pipeline import _write_run

    run = tmp_path / "runs" / "fit1"
    run.mkdir(parents=True)
    _write_run(run)
    session = Session(tmp_path / "ws")
    httpd = server.make_server(session, port=0)
    app_handler = httpd.RequestHandlerClass
    seen, result = threading.Event(), {}

    class Check(app_handler):
        """The app's handler, with the three routes of the harness in front of it."""

        def do_GET(self):  # noqa: N802 - the stdlib's name
            path = urlparse(self.path).path
            if path == "/__check.html":
                body = (HARNESS % {"token": json.dumps(session.token), "timeout": int(TIMEOUT - 30)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/__open":
                server.open_source(session, run)  # as phoskintime app RUN_FOLDER
                self.send_response(204)
                self.end_headers()
            elif path == "/__result":
                result.update({k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()})
                seen.set()
                self.send_response(204)
                self.end_headers()
            else:
                super().do_GET()

    httpd.RequestHandlerClass = Check
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    proc = None
    try:
        profile = tmp_path / "firefox-profile"
        _write_firefox_prefs(profile)
        proc = subprocess.Popen(
            [FIREFOX, "--headless", "--no-remote", "--new-instance", "--profile", str(profile),
             f"http://127.0.0.1:{port}/__check.html"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        assert seen.wait(TIMEOUT), f"the harness never reported back within {TIMEOUT:g} s"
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
        httpd.shutdown()
        httpd.server_close()
        engine = app_handler.explorer._engine
        if engine is not None:
            engine[0].terminate()
            engine[0].join(5)

    steps = json.loads(result.get("steps", "{}"))
    assert result.get("ok") == "1", f"{result.get('why')!r}: {steps}"
    empty, xp, web = steps["empty"], steps["explorer"], steps["webapp"]
    assert empty["open"] and not empty["explorer"], empty
    assert "phoskintime app RUN_FOLDER" in empty["text"] and empty["commands"] >= 7, empty
    assert xp["explorer"] and not xp["open"] and "run: fit1" in xp["chip"], xp
    assert xp["plots"] >= 1 and xp["errorMsgs"] == 0, xp
    assert web["href"].startswith("/webapp?") and "run=fit1" in web["href"] and "project" not in web["href"], web
    assert web["drawn"] >= 1, web
    assert json.loads(result.get("errors", "[]")) == [], f"the pages logged errors: {result['errors']}"
