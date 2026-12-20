"""docs/js/tutorial-links.js in a real browser: a link to a tutorial page opens it in a new tab, without an opener.

Two pages of a site the size of the docs, served from a temporary folder: a documentation page with a link to a
tutorial, to the tutorials overview, to another page, to an anchor, to another site and a tutorial link with a rel
of its own; and a tutorial page with a link to itself and to the next tutorial. Each page reports the links' target
and rel back to the test server. The documentation page then clicks its tutorial link: the tutorial opens in a window
of its own (it reports with ``window.opener`` null, as ``rel="noopener"`` gives) while the page stays where it was.

As tests/test_app_browser.py: headless Firefox with a profile of its own, no browser-automation dependency, skipped
where Firefox is not installed.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIREFOX = shutil.which("firefox")
pytestmark = pytest.mark.skipif(FIREFOX is None, reason="no firefox: the browser check needs one installed")
TIMEOUT = 90.0

PROBE = """<script>
function links() {
  const out = {};
  document.querySelectorAll("a[id]").forEach((a) => {
    out[a.id] = {target: a.getAttribute("target"), rel: a.getAttribute("rel")};
  });
  return out;
}
function report(page, fields) {
  const q = new URLSearchParams({page, links: JSON.stringify(links()), ...fields});
  fetch("/__result?" + q.toString(), {keepalive: true});
}
</script>"""

DOC_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>page</title>%(probe)s</head><body>
<nav><a id="nav" href="../tutorials/03_third.html">03 in the navigation</a></nav>
<a id="tutorial" href="../tutorials/01_first.html">01</a>
<a id="overview" href="../tutorials/index.html">the tutorials</a>
<a id="other" href="other.html">another page</a>
<a id="anchor" href="#below">below</a>
<a id="external" href="https://example.org/tutorials/01_first.html">elsewhere</a>
<a id="own_rel" href="../tutorials/02_second.html" rel="nofollow">02</a>
<h2 id="below">below</h2>
<script src="../js/tutorial-links.js"></script>
<script>
window.addEventListener("load", () => {
  report("doc", {});
  document.getElementById("tutorial").click();
  setTimeout(() => report("doc_after_click", {location: window.location.pathname}), 1500);
});
</script>
</body></html>"""

TUTORIAL_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>01</title>%(probe)s
<script src="../js/tutorial-links.js"></script></head><body>
<a id="self" href="01_first.html">this tutorial</a>
<a id="next" href="02_second.html">the next tutorial</a>
<script>
window.addEventListener("load", () => report("tutorial", {opener_is_null: String(window.opener === null)}));
</script>
</body></html>"""


def _site(folder: Path) -> None:
    (folder / "js").mkdir(parents=True)
    shutil.copy(ROOT / "docs" / "js" / "tutorial-links.js", folder / "js" / "tutorial-links.js")
    (folder / "Documentation").mkdir()
    (folder / "Documentation" / "page.html").write_text(DOC_PAGE % {"probe": PROBE}, encoding="utf-8")
    (folder / "tutorials").mkdir()
    (folder / "tutorials" / "01_first.html").write_text(TUTORIAL_PAGE % {"probe": PROBE}, encoding="utf-8")


def test_a_tutorial_link_opens_a_new_tab_without_an_opener(tmp_path):
    site = tmp_path / "site"
    _site(site)
    reports, lock, done = {}, threading.Lock(), threading.Event()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(site), **kw)

        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):  # noqa: N802 - the stdlib's name
            url = urlparse(self.path)
            if url.path == "/__result":
                fields = {k: v[0] for k, v in parse_qs(url.query).items()}
                with lock:
                    reports[fields["page"]] = fields
                    if {"doc", "doc_after_click", "tutorial"} <= set(reports):
                        done.set()
                self.send_response(204)
                self.end_headers()
                return
            super().do_GET()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    proc = None
    try:
        profile = tmp_path / "firefox-profile"
        profile.mkdir()
        (profile / "user.js").write_text("\n".join([
            'user_pref("dom.disable_open_during_load", false);',
            'user_pref("dom.popup_maximum", -1);',
            'user_pref("browser.shell.checkDefaultBrowser", false);',
            'user_pref("datareporting.policy.dataSubmissionEnabled", false);',
            'user_pref("browser.aboutwelcome.enabled", false);']) + "\n", encoding="utf-8")
        proc = subprocess.Popen(
            [FIREFOX, "--headless", "--no-remote", "--new-instance", "--profile", str(profile),
             f"http://127.0.0.1:{httpd.server_address[1]}/Documentation/page.html"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        assert done.wait(TIMEOUT), f"the pages did not report back within {TIMEOUT:g} s: {sorted(reports)}"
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

    doc = json.loads(reports["doc"]["links"])
    for name in ("nav", "tutorial"):
        assert doc[name] == {"target": "_blank", "rel": "noopener"}, (name, doc[name])
    assert doc["own_rel"] == {"target": "_blank", "rel": "nofollow noopener"}
    for name in ("overview", "other", "anchor", "external"):
        assert doc[name] == {"target": None, "rel": None}, (name, doc[name])
    tutorial = json.loads(reports["tutorial"]["links"])
    assert tutorial["self"] == {"target": None, "rel": None}
    assert tutorial["next"] == {"target": "_blank", "rel": "noopener"}
    # the click opened the tutorial in a window of its own, without an opener; the page stayed
    assert reports["tutorial"]["opener_is_null"] == "true"
    assert reports["doc_after_click"]["location"] == "/Documentation/page.html"
