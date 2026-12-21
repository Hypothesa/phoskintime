"""The app itself, opened in a real browser: a run bundle dropped on the page, and every top feature of the Explorer
and the web app on a run folder.

tests/test_webapp_browser.py opens the exported web app as a static folder; this opens the app's own server, with its
token, its Content-Security-Policy and its routes, which is where front-end glue breaks unseen (an id the page no
longer has, a query the server no longer reads). As there, no browser-automation dependency: a harness page served
by the test drives the app and reports back to the server. It is served from the app's own origin by a test-only
subclass of the app's request handler (``/__check.html``, ``/__bundle``, ``/__result``; the app's own routes are
untouched), and it opens the app in a window of its own rather than a frame, because the app refuses to be framed
(``X-Frame-Options: DENY``, ``frame-ancestors 'none'``) and the test keeps every header the app sends.

``test_a_bundle_dropped_on_the_page_opens_in_the_explorer``, without a run:

1. ``/``: the "Open a run" page with its table of commands, the Explorer hidden;
2. a file that is not a zip, dropped on the page: refused with a message;
3. a run bundle dropped on the page: real ``dragover`` and ``drop`` events (``DragEvent``) whose ``DataTransfer``
   holds the bundle as a ``File``, as the browser builds them for a file dragged from the desktop. The page takes
   the drag (``dropping``), uploads the bundle, and the Explorer opens on it and simulates it;
4. another bundle, chosen with the file chooser, replaces it.

``test_the_explorer_s_top_features_in_a_real_browser``, on a run folder opened as ``phoskintime app RUN_FOLDER``:
Ctrl+K, the time course with uncertain drives (a Gaussian-process band), changepoints (``cpdust.wasm``), a variable
added from the Variables search, observed points, a formula typeset with KaTeX and a symbol in it that adds its plot,
a plot covering the window, saving data (CSV), a figure (PDF), the SBML and an SBGN map, the SBGN map drawn in the
page, a knockout preset with the impact panels and posterior bands, the theme, and the web app (**Web app ↗**) in a
window of its own, where sbmlsim-web compiles the model and draws curves.

The formulas come from SBML2LaTeX, an external Java program that is not installed everywhere; the test replaces the
Explorer's store of formulas with one that answers at once, so what is checked is the page: KaTeX loaded under the
policy, the formula typeset, its symbols links. Skipped where Firefox is not installed. Only synthetic runs are used:
``tests.test_explorer_pipeline._write_run`` and ``phoskintime.common.bundle.synthetic.write_synthetic_run``.
"""
from __future__ import annotations

import contextlib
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

#: one test: the Explorer's simulations and the web app's first build (it compiles the model) included
TIMEOUT = 420.0

#: helpers shared by both harnesses; __TOKEN__ and __LIMIT__ are filled in by the test
COMMON = """
const T = __TOKEN__, LIMIT = __LIMIT__ * 1000, started = Date.now(), steps = {}, errors = [];
let step = "start", w = null;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const doc = (win) => win.document;
const sec = (win, name) => doc(win).querySelector(`section[data-panel="${name}"]`);
function report(fields) {
  const q = new URLSearchParams({...fields, steps: JSON.stringify(steps), errors: JSON.stringify(errors.slice(0, 8))});
  fetch("/__result?" + q.toString(), {keepalive: true});
}
async function until(cond, why) {  // wait for cond() to be truthy
  for (;;) {
    let ok = false;
    try { ok = cond(); } catch (e) { ok = false; }
    if (ok) return ok;
    if (Date.now() - started > LIMIT) throw new Error(why);
    await sleep(200);
  }
}
function watch(win, name) {  // page errors and console errors of a window
  win.addEventListener("error", (e) => errors.push(name + ": " + (e.message || e)));
  win.addEventListener("unhandledrejection", (e) => errors.push(name + ": unhandled " + (e.reason && e.reason.message || e.reason)));
  const ce = win.console.error.bind(win.console);
  win.console.error = (...a) => { errors.push(name + ": " + a.map(String).join(" ")); ce(...a); };
}
function snap() {  // what the app window shows, for the report of a step that did not finish
  try {
    const d = doc(w), t = (sel) => ((d.querySelector(sel) || {}).textContent || "").slice(0, 300);
    const hid = (name) => { const e = sec(w, name); return e ? String(e.hidden) : "none"; };
    return JSON.stringify({url: String(w.location).replace(/token=[^&]+/, "token=..."), ready: d.readyState,
      openHidden: hid("open"), explorerHidden: hid("explorer"), openMsg: t("#open-msg"), bundleMsg: t("#xp-bundle-msg"),
      why: t("#xp-why"), status: t("#xp-status"), chip: t("#xp-chip"), source: t("#source-chip"),
      plots: d.querySelectorAll("#xp-plots > *").length});
  } catch (e) { return "no snapshot: " + e; }
}
async function load(url, name) {  // the app in a window of its own, loaded, its errors watched
  const win = window.open(url, name, "width=1300,height=1000");
  await until(() => doc(win).readyState === "complete" && String(win.location) !== "about:blank",
              `${name} did not load`);
  watch(win, name);
  return win;
}
function capture(win) {  // a link the page clicks (a download, the web app): recorded, never followed
  const got = [];
  win.HTMLAnchorElement.prototype.click = function () {
    const rec = {name: this.getAttribute("download"), href: this.getAttribute("href")};
    got.push(rec);
    if (rec.href && rec.href.startsWith("blob:")) {
      win.fetch(rec.href).then((r) => r.blob()).then((b) => { rec.size = b.size; return b.slice(0, 16).text(); })
        .then((t) => { rec.text = t; }, (e) => { rec.text = "unreadable: " + e; });
    }
  };
  return got;
}
const set = (win, sel, value, ev = "change") => {
  const e = doc(win).querySelector(sel);
  e.value = value;
  e.dispatchEvent(new win.Event(ev, {bubbles: true}));
};
const key = (win, k, extra = {}) => doc(win).dispatchEvent(new win.KeyboardEvent("keydown", {key: k, bubbles: true, ...extra}));
const cards = (win) => [...doc(win).querySelectorAll("#xp-plots .xp-card")];
const drawn = (win) => doc(win).querySelectorAll("#xp-plots .uplot canvas").length;
const legends = (win) => [...doc(win).querySelectorAll("#xp-plots .u-legend")].map((l) => l.textContent).join(" | ");
async function start(win, why) {  // Start, once it is enabled, and wait for the simulation to finish
  const d = doc(win);
  await until(() => !d.querySelector("#xp-run").disabled, "Start stayed disabled: " + why);
  d.querySelector("#xp-run").click();
  const t = Date.now();  // disabled while it runs; a result already in memory comes back at once
  await until(() => d.querySelector("#xp-run").disabled || Date.now() - t > 3000, "Start did not start: " + why);
  await until(() => !d.querySelector("#xp-run").disabled && drawn(win) > 0, "the simulation drew nothing: " + why);
}
"""

DROP = COMMON + """
async function drop(target, file) {  // a file dragged onto the page and dropped, as the browser dispatches it
  const d = doc(w), dt = new w.DataTransfer();
  dt.items.add(file);
  const out = {types: [...dt.types]};
  out.overTaken = !target.dispatchEvent(new w.DragEvent("dragover", {bubbles: true, cancelable: true, dataTransfer: dt}));
  out.dropping = d.body.classList.contains("dropping");
  out.dropTaken = !target.dispatchEvent(new w.DragEvent("drop", {bubbles: true, cancelable: true, dataTransfer: dt}));
  out.after = d.body.classList.contains("dropping");
  return out;
}
(async () => {
  try {
    step = "the page without a run";
    w = await load("/?token=" + T, "app");
    const d = doc(w);
    await until(() => !sec(w, "open").hidden && d.querySelectorAll("table.cli tbody tr").length > 0,
                "the page without a run did not render");
    steps.empty = {open: !sec(w, "open").hidden, explorer: !sec(w, "explorer").hidden,
                   commands: d.querySelectorAll("table.cli tbody tr").length,
                   text: d.querySelector('section[data-panel="open"] pre').textContent};

    step = "a dropped file that is not a bundle";
    steps.notZip = await drop(d.querySelector("main"), new w.File(["not a bundle"], "notes.txt", {type: "text/plain"}));
    await until(() => (d.querySelector("#open-msg .msg.error") || {}).textContent, "no message for notes.txt");
    steps.notZip.msg = d.querySelector("#open-msg").textContent;
    steps.notZip.explorer = !sec(w, "explorer").hidden;

    step = "the run bundle dropped on the page";
    const a = await (await fetch("/__bundle?which=a")).blob();
    steps.drop = await drop(d.querySelector('section[data-panel="open"] h1'),
                            new w.File([a], "syn-a.pkt.zip", {type: "application/zip"}));
    await until(() => !sec(w, "explorer").hidden && d.querySelector("#xp-preset"),
                "the dropped bundle did not open in the Explorer");
    steps.drop.source = d.querySelector("#source-chip").textContent;
    steps.drop.open = !sec(w, "open").hidden;
    steps.drop.msg = d.querySelector("#open-msg").textContent;

    step = "the time course of the bundle";
    set(w, "#xp-preset", "timecourse");
    set(w, "#xp-tend", "60");
    set(w, "#xp-n", "200", "input");
    await start(w, "the bundle's time course");
    steps.drop.plots = d.querySelectorAll("#xp-plots .uplot").length;
    steps.drop.errorMsgs = d.querySelectorAll("#explorer-root .msg.error").length;
    const got = capture(w);
    d.querySelector("#xp-webapp-open").click();
    steps.drop.webapp = (got[0] || {}).href;

    step = "another bundle, chosen with the file chooser";
    const b = await (await fetch("/__bundle?which=b")).blob();
    const dt = new w.DataTransfer();
    dt.items.add(new w.File([b], "syn-b.pkt.zip", {type: "application/zip"}));
    const input = d.querySelector("#bundle-file-2");
    input.files = dt.files;
    input.dispatchEvent(new w.Event("change", {bubbles: true}));
    await until(() => /syn-b/.test(d.querySelector("#source-chip").textContent) && d.querySelector("#xp-preset"),
                "the chosen bundle did not replace the dropped one");
    steps.chooser = {source: d.querySelector("#source-chip").textContent,
                     run: d.querySelector("#explorer-root").dataset.run, msg: d.querySelector("#xp-bundle-msg").textContent};
    report({ok: 1, seconds: ((Date.now() - started) / 1000).toFixed(1)});
  } catch (e) { report({ok: 0, why: step + ": " + e.message + " | " + snap()}); }
})();
"""

FEATURES = COMMON + """
(async () => {
  try {
    step = "the Explorer on the run folder";
    w = await load("/?token=" + T, "app");
    const d = doc(w);
    await until(() => !sec(w, "explorer").hidden && d.querySelector("#xp-preset"), "the Explorer did not load the run");
    const got = capture(w);
    steps.explorer = {open: !sec(w, "open").hidden, source: d.querySelector("#source-chip").textContent,
                      drawer: !d.querySelector("#xp-drawer").hidden,
                      presets: [...d.querySelectorAll("#xp-preset option")].map((o) => o.value)};

    step = "Ctrl+K";
    d.querySelector("#xp-drawer .xp-close").click();
    await until(() => d.querySelector("#xp-drawer").hidden, "the panel did not close");
    key(w, "k", {ctrlKey: true});
    await until(() => !d.querySelector("#xp-drawer").hidden && !d.querySelector("#xp-panel-vars").hidden
                && d.activeElement && d.activeElement.id === "xp-search", "Ctrl+K did not open the variable search");
    steps.ctrlK = true;
    d.querySelector("#xp-tab-exp").click();

    step = "the time course with uncertain drives";
    set(w, "#xp-preset", "timecourse");
    set(w, "#xp-after", "gp");
    set(w, "#xp-draws", "20", "input");
    set(w, "#xp-tend", "240");
    set(w, "#xp-n", "200", "input");
    await start(w, "the time course with uncertain drives");
    await until(() => legends(w).includes("97.5"), "no band of the uncertain drives");
    steps.gp = {plots: cards(w).length, band: legends(w).includes("97.5"),
                errorMsgs: d.querySelectorAll("#explorer-root .msg.error").length};

    step = "changepoints";
    await until(() => !d.querySelector("#xp-cps").hidden
                && /^Changepoints/.test(d.querySelector("#xp-cps summary").textContent), "no changepoint table");
    await until(() => d.querySelectorAll("#xp-plots .xp-cpnote").length > 0, "no changepoint note on the plots");
    steps.cps = {summary: d.querySelector("#xp-cps summary").textContent,
                 notes: d.querySelectorAll("#xp-plots .xp-cpnote").length,
                 rows: d.querySelectorAll("#xp-cps .xp-cps-row").length,
                 status: d.querySelector("#xp-chip").textContent};
    const csv = d.querySelector("#xp-cps .xp-cps-actions button");
    if (csv) {
      const n = got.length;
      csv.click();
      await until(() => got.length > n && got[n].text !== undefined, "Save CSV of the changepoints wrote nothing");
      steps.cps.csv = got[n];
    }

    step = "a variable from the Variables search";
    const before = cards(w).length;
    d.querySelector("#xp-vars-btn").click();
    set(w, "#xp-search", "type:kinase_drive", "input");
    await until(() => [...d.querySelectorAll("#xp-picker .xp-var input")].some((c) => !c.checked)
                && [...d.querySelectorAll("#xp-picker summary")].every((s) => /^Kinase drive/.test(s.textContent)),
                "the search listed no kinase drive");
    const box = [...d.querySelectorAll("#xp-picker .xp-var input")].find((c) => !c.checked);
    const added = box.parentElement.textContent.trim();
    box.click();
    await until(() => cards(w).length === before + 1, "the chosen variable got no card");
    cards(w)[before].scrollIntoView();  // a plot loads when its card comes into view
    await until(() => cards(w)[before].querySelector(".uplot canvas"), "the chosen variable got no plot");
    steps.vars = {before, after: cards(w).length, added, title: cards(w)[before].querySelector("h3").textContent};
    key(w, "Escape");
    await until(() => d.querySelector("#xp-drawer").hidden, "Esc did not close the panel");

    step = "observed points";
    const observed = [...d.querySelectorAll("#xp-toolbar label")].find((l) => /observed/.test(l.textContent));
    observed.querySelector("input").click();
    await until(() => d.querySelector("#xp-q").value === "fold_change" && legends(w).includes("observed"),
                "no observed points");
    set(w, "#xp-xs", "log");
    await until(() => drawn(w) > 0 && legends(w).includes("observed"), "no plot on a log time axis");
    steps.observed = {quantity: d.querySelector("#xp-q").value, xscale: d.querySelector("#xp-xs").value,
                      nulls: /\bnull\b/.test(d.querySelector("#xp-toolbar").textContent + d.querySelector("#xp-cps").textContent)};

    step = "a formula in LaTeX";
    const def = cards(w)[0].querySelector("details.xp-def");
    def.open = true;
    await until(() => def.querySelector(".xp-tex .katex"), "the formula was not typeset: " + (def.querySelector(".xp-defmath") || {dataset: {}}).dataset.note);
    const sym = [...def.querySelectorAll(".xp-tex [data-sym]")].find((s) => !cards(w).some((c) => c.v === s.dataset.sym));
    steps.latex = {by: def.querySelector(".xp-tex-by").textContent, symbols: def.querySelectorAll(".xp-tex [data-sym]").length,
                   fonts: [...d.styleSheets].some((s) => /katex/.test(s.href || ""))};
    if (sym) {
      const n = cards(w).length;
      sym.click();
      await until(() => cards(w).length === n + 1 && cards(w).some((c) => c.v === sym.dataset.sym),
                  "a symbol of the formula added no plot");
      steps.latex.clicked = sym.dataset.sym;
    }

    step = "a plot covering the window";
    const first = cards(w)[0];
    first.querySelector(".xp-full").click();
    await until(() => first.classList.contains("xp-max") && d.body.classList.contains("xp-has-max"), "the plot did not cover the window");
    const wide = first.querySelector(".uplot").getBoundingClientRect().width;
    key(w, "Escape");
    await until(() => !first.classList.contains("xp-max") && !d.body.classList.contains("xp-has-max"), "Esc did not return the plot");
    steps.full = {wide, back: first.querySelector(".uplot").getBoundingClientRect().width};

    step = "saving data, figures, SBML and SBGN";
    const menu = d.querySelector("#xp-toolbar details.xp-menu");
    menu.open = true;
    const button = (text) => [...menu.querySelectorAll("button")].find((b) => b.textContent.trim() === text);
    const saved = async (click, why) => {
      const n = got.length;
      click();
      await until(() => got.length > n && got[n].text !== undefined, why);
      return got[n];
    };
    steps.save = {};
    steps.save.csv = await saved(() => button("CSV").click(), "Save CSV wrote nothing");
    steps.save.pdf = await saved(() => cards(w)[0].querySelector(".xp-card-head button").click(), "the plot's PDF wrote nothing");
    steps.save.sbml = await saved(() => [...menu.querySelectorAll("div")].find((x) => /^SBML of/.test(x.textContent))
                                    .querySelector("button").click(), "Save SBML wrote nothing");
    steps.save.sbgn = await saved(() => button("Process Description").click(), "Save SBGN wrote nothing");

    step = "the SBGN map in the page";
    button("View").click();
    await until(() => d.querySelectorAll("#xp-sbgn .sg-g").length > 0, "the SBGN map was not drawn");
    steps.sbgn = {glyphs: d.querySelectorAll("#xp-sbgn .sg-g").length, arcs: d.querySelectorAll("#xp-sbgn .sg-arc").length};
    key(w, "Escape");
    await until(() => !d.querySelector("#xp-sbgn"), "Esc did not close the SBGN map");

    step = "the web app of the plotted genes";
    menu.open = true;
    const nWeb = got.length;
    button("Open ↗").click();
    steps.webappGenes = (got[nWeb] || {}).href;
    menu.open = false;

    step = "a knockout with posterior bands and the impact panels";
    d.querySelector("#xp-select").click();
    set(w, "#xp-preset", "knockout");
    set(w, "#xp-after", "hold");
    set(w, "#xp-tend", "60");
    const target = d.querySelector("#xp-target").value;
    const bands = d.querySelector("#xp-bands");
    if (bands && !bands.checked) bands.click();
    await start(w, "the knockout");
    await until(() => legends(w).includes("knockout_") && !d.querySelector("#xp-impact").hidden
                && d.querySelectorAll("#xp-impact .uplot canvas").length >= 2
                && d.querySelectorAll("#xp-impact tbody tr").length > 0, "no impact panels for the knockout");
    steps.knockout = {target, bands: !!bands, band: legends(w).includes("97.5"),
                      impactRows: d.querySelectorAll("#xp-impact tbody tr").length,
                      impactPlots: d.querySelectorAll("#xp-impact .uplot").length};

    step = "a removed interaction whose row's other kinases take over its share (renormalise)";
    d.querySelector("#xp-select").click();
    set(w, "#xp-preset", "custom");
    await until(() => d.querySelector("#xp-ks"), "the custom experiment has no interaction picker");
    const bySite = {};
    for (const v of [...d.querySelectorAll("#xp-ks option")].map((o) => o.value).filter(Boolean)) {
      const site = JSON.parse(v)[1];
      (bySite[site] = bySite[site] || []).push(v);
    }
    const row = Object.values(bySite).find((vs) => vs.length >= 2);
    set(w, "#xp-ks", row[0]);
    await until(() => d.querySelector("#xp-edges li .xp-renorm"), "the removed interaction has no renormalise box");
    d.querySelector("#xp-edges li .xp-renorm").click();
    await start(w, "the renormalised removal");
    await until(() => [...d.querySelectorAll("#xp-plots .xp-caption")].some((c) => /renormalised/.test(c.textContent)),
                "no caption names the renormalised removal");
    steps.renorm = {edge: row[0], abbr: [...d.querySelectorAll("#xp-plots .xp-abbr")].map((a) => a.textContent)[0] || "",
                    plots: drawn(w)};

    step = "the theme";
    d.querySelector("#theme").click();
    await until(() => d.documentElement.dataset.theme === "dark" && drawn(w) > 0, "the dark theme did not redraw");
    steps.theme = d.documentElement.dataset.theme;

    step = "the web app";
    const nApp = got.length;
    d.querySelector("#xp-webapp-open").click();
    const href = (got[nApp] || {}).href;
    steps.webapp = {href};
    const v = await load(href, "webapp");
    await until(() => [...doc(v).querySelectorAll("sbmlsim-panel")].some(
                  (p) => p.shadowRoot && p.shadowRoot.querySelectorAll("svg path, canvas").length),
                "the web app drew no curve: " + ((doc(v).querySelector("#msg") || {}).textContent || ""));
    const panels = [...doc(v).querySelectorAll("sbmlsim-panel")];
    steps.webapp.panels = panels.length;
    steps.webapp.drawn = panels.filter((p) => p.shadowRoot && p.shadowRoot.querySelectorAll("svg path, canvas").length).length;
    report({ok: 1, seconds: ((Date.now() - started) / 1000).toFixed(1)});
  } catch (e) { report({ok: 0, why: step + ": " + e.message + " | " + snap()}); }
})();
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


class _LatexNow:
    """The Explorer's store of formulas (``latex.Store``), answering at once: each variable's rate of change reads
    two other plottable variables, linked as SBML2LaTeX's formulas are (``latex.linked``)."""

    def start(self, model_xml, sha):
        return None

    def get(self, sha, vid, plottable):
        from phoskintime.networkmodel.app.latex import linked

        others = sorted(p for p in plottable if p != vid)[:2]
        tt = lambda x: r"\mathtt{" + x.replace("_", r"\_") + "}"  # noqa: E731
        eq = rf"\frac{{\mathrm{{d}}\,{tt(vid)}}}{{\mathrm{{d}}t}} = k_1 \cdot " + r" - k_2 \cdot ".join(map(tt, others))
        return {"state": "ready", "latex": linked(eq, plottable)}


def _bundle(folder: Path, name: str) -> Path:
    """A run bundle (``.pkt.zip``) of a synthetic run with a model the Explorer simulates."""
    from phoskintime.common.bundle.build import make_bundle
    from phoskintime.common.bundle.synthetic import write_synthetic_run
    from phoskintime.networkmodel.sim import conformance

    run = write_synthetic_run(folder / "src" / name, git_commit="a" * 40)
    (run / "model").mkdir(exist_ok=True)
    (run / "model" / "model.xml").write_text((conformance.GOLDEN / "distributive.xml").read_text())
    return make_bundle(run, folder / f"{name}.pkt.zip", zip=True)


@contextlib.contextmanager
def _browser(tmp_path, session, harness, files=None):
    """Serve the app for ``session`` with the harness routes in front of it, open the harness in headless Firefox,
    and yield what it reported (``{ok, why, steps, errors}``) once it did."""
    from phoskintime.networkmodel.app import server

    httpd = server.make_server(session, port=0)
    app_handler = httpd.RequestHandlerClass
    app_handler.explorer._latex = _LatexNow()
    seen, result = threading.Event(), {}
    script = harness.replace("__TOKEN__", json.dumps(session.token)).replace("__LIMIT__", str(int(TIMEOUT - 30)))
    page = ('<!doctype html><meta charset="utf-8"><title>phoskintime app check</title><body><script>\n'
            'addEventListener("error", (e) => fetch("/__result?ok=0&why=" + encodeURIComponent("harness: " + e.message)));'
            f"\n</script><script>{script}</script></body>")

    class Check(app_handler):
        """The app's handler, with the routes of the harness in front of it."""

        def _reply(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - the stdlib's name
            parsed = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            if parsed.path == "/__check.html":
                self._reply(page.encode(), "text/html; charset=utf-8")
            elif parsed.path == "/__bundle":
                self._reply((files or {})[query["which"]].read_bytes(), "application/zip")
            elif parsed.path == "/__result":
                result.update(query)
                seen.set()
                self.send_response(204)
                self.end_headers()
            else:
                super().do_GET()

    httpd.RequestHandlerClass = Check
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    proc = None
    try:
        profile = tmp_path / "firefox-profile"
        _write_firefox_prefs(profile)
        proc = subprocess.Popen(
            [FIREFOX, "--headless", "--no-remote", "--new-instance", "--profile", str(profile),
             f"http://127.0.0.1:{httpd.server_address[1]}/__check.html"],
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
    yield {"ok": result.get("ok"), "why": result.get("why"), "steps": json.loads(result.get("steps", "{}")),
           "errors": json.loads(result.get("errors", "[]"))}


def test_a_bundle_dropped_on_the_page_opens_in_the_explorer(tmp_path):
    from phoskintime.networkmodel.app.backend import Session

    files = {"a": _bundle(tmp_path, "syn-a"), "b": _bundle(tmp_path, "syn-b")}
    with _browser(tmp_path, Session(tmp_path / "ws"), DROP, files) as got:
        steps = got["steps"]
        assert got["ok"] == "1", f"{got['why']!r}: {steps}"
    empty, bad, drop, chooser = steps["empty"], steps["notZip"], steps["drop"], steps["chooser"]
    assert empty["open"] and not empty["explorer"], empty
    assert "phoskintime app RUN_FOLDER" in empty["text"] and empty["commands"] >= 7, empty
    # a file that is not a zip: taken from the browser (not opened in place of the app), refused with a message
    assert bad["types"] == ["Files"] and bad["overTaken"] and bad["dropTaken"], bad
    assert "notes.txt" in bad["msg"] and ".zip" in bad["msg"] and not bad["explorer"], bad
    # the bundle: the drag is shown and taken, the drop opens it in the Explorer, which simulates and plots it
    assert drop["types"] == ["Files"] and drop["overTaken"] and drop["dropping"], drop
    assert drop["dropTaken"] and not drop["after"], drop
    assert not drop["open"] and drop["source"].startswith("bundle: ") and "syn-a" in drop["source"], drop
    assert drop["msg"] == "" and drop["plots"] >= 1 and drop["errorMsgs"] == 0, drop
    assert drop["webapp"].startswith("/webapp?") and "bundle=" in drop["webapp"] and "run=" not in drop["webapp"], drop
    # another bundle from the file chooser replaces it
    assert "syn-b" in chooser["source"] and chooser["run"].startswith("bundle:") and chooser["msg"] == "", chooser
    assert (tmp_path / "ws" / ".explorer_bundles").is_dir()
    assert got["errors"] == [], f"the pages logged errors: {got['errors']}"


def test_the_explorer_s_top_features_in_a_real_browser(tmp_path):
    from phoskintime.networkmodel.app import server
    from phoskintime.networkmodel.app.backend import Session
    from tests.test_explorer_pipeline import _write_run

    run = tmp_path / "runs" / "fit1"
    run.mkdir(parents=True)
    _write_run(run)
    session = Session(tmp_path / "ws")
    server.open_source(session, run)  # as phoskintime app RUN_FOLDER
    with _browser(tmp_path, session, FEATURES) as got:
        steps = got["steps"]
        assert got["ok"] == "1", f"{got['why']!r}: {steps}"
    xp = steps["explorer"]
    assert not xp["open"] and "run: fit1" in xp["source"] and xp["drawer"], xp
    assert {"timecourse", "inhibit", "knockout", "dose_response", "pulse", "knockdown", "d5"} <= set(xp["presets"])
    assert steps["ctrlK"] is True
    gp = steps["gp"]
    assert gp["plots"] >= 1 and gp["band"] and gp["errorMsgs"] == 0, gp
    cps = steps["cps"]  # the note on each plot is written only once cpdust.wasm is loaded
    assert cps["notes"] >= 1 and "changepoints unavailable" not in cps["status"], cps
    if cps["rows"]:
        assert cps["csv"]["name"].endswith("_changepoints_value.csv"), cps
        assert cps["csv"]["text"].startswith("t_min,from_min"), cps
    vs = steps["vars"]
    assert vs["after"] == vs["before"] + 1 and vs["added"] and vs["added"] in vs["title"], vs
    assert steps["observed"] == {"quantity": "fold_change", "xscale": "log", "nulls": False}
    tex = steps["latex"]
    assert tex["symbols"] >= 2 and "KaTeX" in tex["by"] and tex["fonts"] and tex.get("clicked"), tex
    full = steps["full"]
    assert full["wide"] > full["back"] > 0, full
    save = steps["save"]
    assert save["csv"]["name"].endswith(".csv") and save["csv"]["text"].startswith("scenario,time"), save["csv"]
    assert save["pdf"]["name"].endswith(".pdf") and save["pdf"]["text"].startswith("%PDF"), save["pdf"]
    assert save["sbml"]["name"].endswith(".xml") and save["sbml"]["text"].startswith("<?xml"), save["sbml"]
    assert save["sbgn"]["name"].endswith(".sbgn") and save["sbgn"]["text"].startswith("<?xml"), save["sbgn"]
    assert steps["sbgn"]["glyphs"] > 0 and steps["sbgn"]["arcs"] > 0, steps["sbgn"]
    assert steps["webappGenes"].startswith("/webapp?") and "genes=" in steps["webappGenes"], steps["webappGenes"]
    ko = steps["knockout"]
    assert ko["target"] and ko["bands"] and ko["band"] and ko["impactRows"] > 0 and ko["impactPlots"] >= 2, ko
    rn = steps["renorm"]  # the box beside a removed interaction reaches the experiment (remove_edge renormalise)
    assert rn["edge"] and rn["abbr"].strip().startswith("ΔE-") and rn["abbr"].strip().endswith("*") and rn["plots"] > 0, rn
    assert steps["theme"] == "dark"
    web = steps["webapp"]
    assert web["href"].startswith("/webapp?") and "run=fit1" in web["href"] and "project" not in web["href"], web
    assert web["drawn"] >= 1, web
    assert got["errors"] == [], f"the pages logged errors: {got['errors']}"
