"""The app's HTTP server: Python standard library only, loopback only, one random token per session (as TFOpt's and
KinOpt's apps).

Security (the machine may be shared with other users):

- binds 127.0.0.1 only;
- every request must carry the session token, in the URL (``?token=``) or the ``X-PhosKinTime-Token`` header; it is
  compared in constant time and requests without it get 403;
- the ``Host`` header must name the loopback address (against DNS rebinding);
- uploads: only the inputs of `backend.INPUT_ROLES` with their file type (.csv, .xlsx), at most
  ``Session.max_upload_bytes`` (checked from Content-Length before the body is read);
- names and paths from the browser are resolved inside the workspace and refused if they leave it; the output folder,
  the priors file and other paths of the config cannot be set from the browser;
- the browser never sends a command line: runs, analyses and exports are built here from fixed registries;
- responses carry ``Referrer-Policy: no-referrer`` (the token is in the URL), ``X-Content-Type-Options: nosniff``,
  ``X-Frame-Options: DENY`` and a Content-Security-Policy that allows only the app's own files.
"""
from __future__ import annotations

import hmac
import json
import re
import shutil
import sys
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from phoskintime.networkmodel.app.backend import (DEFAULT_MAX_UPLOAD_BYTES, INPUT_LABELS, INPUT_ROLES, REQUIRED_INPUTS,
                                      RUN_ANALYSES, BusyError, PathError, Session, UploadError, settings_schema)

_STATIC = {"/static/app.js": "application/javascript; charset=utf-8",
           "/static/app.css": "text/css; charset=utf-8",
           "/static/favicon.svg": "image/svg+xml",
           "/static/explorer.js": "application/javascript; charset=utf-8",
           "/static/explorer.css": "text/css; charset=utf-8",
           "/static/sbmlsim-theme.css": "text/css; charset=utf-8",
           "/static/webapp.js": "application/javascript; charset=utf-8",
           "/static/webapp-shell.js": "application/javascript; charset=utf-8",
           "/static/uPlot.iife.min.js": "application/javascript; charset=utf-8",
           "/static/uPlot.min.css": "text/css; charset=utf-8",
           "/static/cpdust.wasm": "application/wasm"}
# worker-src and blob: let the Explorer's sbmlsim-web app run its simulations: sbmlsim-core builds its Web Workers
# from a blob URL, and connect-src blob: lets a worker read the engine it was handed. Both stay inside the page.
# style-src 'unsafe-inline': sbmlsim-web cannot style itself without it. Its custom elements install their component
# stylesheets as <style> in each shadow root (Vue's _applyStyles), and every curve, band, axis and label of a figure
# carries its paint in a style= attribute written by sbmlsim-core's renderer. Both are inline styles, and CSP refuses
# both under 'self' alone: the app then mounts and simulates but draws nothing. Hashes are not an option here --
# the paint is generated per figure, and hashes do not cover style attributes without 'unsafe-hashes' anyway.
# This relaxes styling only; script-src stays strict, which is what guards the page.
_CSP = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; " \
       "style-src 'self' 'unsafe-inline'; " \
       "img-src 'self' data: blob:; connect-src 'self' blob: data:; " \
       "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
_TOKEN_HEADER = "X-PhosKinTime-Token"
_MAX_JSON_BYTES = 1_000_000
VIS_URL = "https://biovisforge.github.io/phoskintime-vis/"


def _static_bytes(name: str) -> bytes:
    return resources.files("phoskintime.networkmodel.app").joinpath("static", *name.split("/")).read_bytes()


def _katex_files() -> dict:
    """The bundled KaTeX (``static/katex``: the script, its style sheet, the woff2 fonts) as served path -> type; a
    fixed list, read once, so no other path under it can be asked for."""
    base = resources.files("phoskintime.networkmodel.app").joinpath("static", "katex")
    out = {"/static/katex/katex.min.js": "application/javascript; charset=utf-8",
           "/static/katex/katex.min.css": "text/css; charset=utf-8"}
    for f in base.joinpath("fonts").iterdir():
        if f.name.endswith(".woff2") and re.fullmatch(r"KaTeX_[A-Za-z0-9-]+\.woff2", f.name):
            out[f"/static/katex/fonts/{f.name}"] = "font/woff2"
    return out


_KATEX = _katex_files()


def _version() -> str:
    try:
        from phoskintime.common.results import package_version
        return str(package_version() or "")
    except Exception:  # noqa: BLE001
        return ""


class _Handler(BaseHTTPRequestHandler):
    server_version = "phoskintime-app"
    sys_version = ""
    session: Session = None  # set per server

    # --------------------------------------------------------------------------------------- helpers

    def log_message(self, fmt, *args):  # no access log on the console (the URLs carry the token)
        return

    def _headers(self, status, ctype, length, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", _CSP)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _send(self, status, body: bytes, ctype="application/json; charset=utf-8", extra=None):
        self._headers(status, ctype, len(body), extra)
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, obj):
        self._send(status, json.dumps(obj, default=str, allow_nan=False).encode())

    def _error(self, status, message):
        self._json(status, {"error": message})

    def _authorized(self, query) -> bool:
        token = self.headers.get(_TOKEN_HEADER) or (query.get("token") or [""])[0]
        if not hmac.compare_digest(token.encode(), self.session.token.encode()):
            return False
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in ("127.0.0.1", "localhost", "::1")

    def _length(self) -> int:
        try:
            return int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return -1

    def _body_json(self) -> dict:
        length = self._length()
        if length < 0 or length > _MAX_JSON_BYTES:
            raise ValueError("request too large")
        body = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(body, dict):
            raise ValueError("the request body must be a JSON object")
        return body

    def _route(self):
        parsed = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        if not self._authorized(query):
            length = self._length()  # drain a small body so the client sees the 403, not a reset connection
            if 0 < length <= 1 << 16:
                self.rfile.read(length)
            self.close_connection = True
            self._error(403, "missing or wrong session token: open the URL printed by phoskintime app")
            return None, None
        return parsed.path, query

    def _handle(self, fn):
        try:
            fn()
        except UploadError as exc:
            self.close_connection = True
            self._error(exc.status, str(exc))
        except BusyError as exc:
            self._error(409, str(exc))
        except KeyError as exc:
            self._error(404, str(exc).strip("'\""))
        except FileNotFoundError as exc:
            self._error(404, str(exc))
        except (PathError, ValueError, TypeError) as exc:
            self._error(400, str(exc))
        except Exception as exc:  # noqa: BLE001 (report, keep serving)
            self._error(500, f"{type(exc).__name__}: {self.session._hide(str(exc))}")

    # ------------------------------------------------------------------------------------------- GET

    def do_GET(self):  # noqa: N802
        path, query = self._route()
        if path is not None:
            self._handle(lambda: self._get(path, query))

    do_HEAD = do_GET

    def _get(self, path, query):
        s = self.session
        q = lambda k: (query.get(k) or [""])[0]  # noqa: E731
        if path in ("/", "/index.html"):
            html = (_static_bytes("index.html").replace(b"__PKT_VERSION__", _version().encode())
                    .replace(b"__TOKEN__", urllib.parse.quote(s.token).encode()))
            self._send(200, html, "text/html; charset=utf-8")
        elif path == "/webapp":
            # the Explorer's sbmlsim-web app in a window of its own: the shell, which builds the bundle itself
            html = (_static_bytes("webapp.html").replace(b"__PKT_VERSION__", _version().encode())
                    .replace(b"__TOKEN__", urllib.parse.quote(s.token).encode()))
            self._send(200, html, "text/html; charset=utf-8")
        elif path in _STATIC:
            self._send(200, _static_bytes(path.rsplit("/", 1)[1]), _STATIC[path])
        elif path in _KATEX:  # the Explorer's formulas; the style sheet's font URLs get the session token
            data = _static_bytes(path[len("/static/"):])
            if path.endswith(".css"):
                data = data.replace(b".woff2)", b".woff2?token=" + urllib.parse.quote(s.token).encode() + b")")
            self._send(200, data, _KATEX[path])
        elif path == "/api/state":
            from phoskintime.networkmodel.analysis import ANALYSES
            self._json(200, {"version": _version(), "workspace": str(s.workspace), "projects": s.projects(),
                             "schema": settings_schema(), "inputs": {r: {"suffix": INPUT_ROLES[r],
                                                                         "label": INPUT_LABELS[r],
                                                                         "required": r in REQUIRED_INPUTS}
                                                                     for r in INPUT_ROLES},
                             "max_upload_bytes": s.max_upload_bytes, "vis_url": VIS_URL,
                             "cli_only_analyses": sorted(set(ANALYSES) - set(RUN_ANALYSES))})
        elif path == "/api/project":
            self._json(200, s.project(q("project")))
        elif path == "/api/config":
            self._json(200, {"text": s.config_text(q("project"))})
        elif path == "/api/runs":
            self._json(200, {"runs": s.runs(q("project"))})
        elif path == "/api/job":
            lines = int(q("lines") or 200)
            self._json(200, s.job_status(q("project"), q("run"), q("name"), log_lines=max(0, min(lines, 2000))))
        elif path == "/api/results":
            self._json(200, s.results(q("project"), q("run")))
        elif path == "/api/experiments":
            self._json(200, s.experiments(q("project"), q("run")))
        elif path == "/api/experiment-bundle":
            bundle = s.experiment_bundle(q("project"), q("run"), q("name"))
            self._headers(200, "application/zip", bundle.stat().st_size,
                          {"Content-Disposition": f'attachment; filename="{bundle.name}"'})
            if self.command != "HEAD":
                with bundle.open("rb") as fh:
                    shutil.copyfileobj(fh, self.wfile)
        elif path.startswith("/api/explorer/"):
            self._explorer_get(path, q)
        elif path == "/api/bundle":
            bundle = s.bundle_path(q("project"), q("run"))
            size = bundle.stat().st_size
            self._headers(200, "application/zip", size,
                          {"Content-Disposition": f'attachment; filename="{bundle.name}"'})
            if self.command != "HEAD":
                with bundle.open("rb") as fh:
                    shutil.copyfileobj(fh, self.wfile)
        else:
            self._error(404, "not found")

    # -------------------------------------------------------------------------------------- explorer

    def _download(self, data: bytes, name: str, ctype: str):
        self._send(200, data, ctype, {"Content-Disposition": f'attachment; filename="{name}"'})

    def _json_gz(self, status, obj):
        """JSON, gzip-compressed when the browser accepts it (the explorer's series are large)."""
        body = json.dumps(obj, default=str, allow_nan=False, separators=(",", ":")).encode()
        if "gzip" in (self.headers.get("Accept-Encoding") or "") and len(body) > 2048:
            import gzip
            self._send(status, gzip.compress(body, compresslevel=5), extra={"Content-Encoding": "gzip"})
        else:
            self._send(status, body)

    def _binary_gz(self, body: bytes):
        """A binary message (``Explorer.plot_binary``), gzip-compressed when the browser accepts it."""
        if "gzip" in (self.headers.get("Accept-Encoding") or "") and len(body) > 2048:
            import gzip
            self._send(200, gzip.compress(body, compresslevel=3), "application/octet-stream",
                       {"Content-Encoding": "gzip"})
        else:
            self._send(200, body, "application/octet-stream")

    def _explorer_get(self, path, q):
        x = self.explorer
        names = lambda k: [v for v in q(k).split(",") if v]  # noqa: E731
        if path == "/api/explorer/model":
            self._json_gz(200, x.model_info(q("project"), q("run"), q("bundle") or None))
        elif path == "/api/explorer/latex":
            self._json(200, x.latex(q("project"), q("run"), q("id"), q("bundle") or None))
        elif path == "/api/explorer/status":
            self._json(200, x.status())
        elif path == "/api/explorer/result":
            self._json(200, x.result_info(q("key")))
        elif path == "/api/explorer/plot":
            num = lambda k: float(q(k)) if q(k) not in ("", "null", "undefined") else None  # noqa: E731
            body = x.plot_binary(q("key"), names("vars"), q("quantity") or "value", names("scenarios"), num("t0"),
                                 num("t1"), int(num("px") or 1200), observed=q("observed") == "1")
            self._binary_gz(body)
        elif path == "/api/explorer/impact":
            self._json_gz(200, x.impact_json(q("key"), q("scenario"), q("modality") or "mrna"))
        elif path == "/api/explorer/data":
            self._download(*x.export_data(q("key"), q("fmt"), names("vars") or None))
        elif path == "/api/explorer/sbml":
            self._download(*x.export_sbml(q("key"), q("scenario")))
        elif path == "/api/explorer/sbgn":
            self._download(*x.export_sbgn(q("key"), q("scenario"), q("kind") or "pd"))
        elif path == "/api/explorer/sbgn_view":
            self._json_gz(200, x.sbgn_view(q("key"), q("scenario"), q("kind") or "pd"))
        elif path == "/api/explorer/webapp":
            self._json_gz(200, x.webapp(q("project") or None, q("run"), q("bundle") or None,
                                        names("genes") or None, int(q("points") or 300)))
        elif path == "/api/explorer/webapp_archive":
            self._download(*x.webapp_archive(q("id")))
        elif path == "/api/explorer/webapp_file":
            data, ctype = x.webapp_file(q("id"), q("file"))
            self._send(200, data, ctype)
        else:
            self._error(404, "not found")

    # ------------------------------------------------------------------------------------------ POST

    def do_POST(self):  # noqa: N802
        path, query = self._route()
        if path is not None:
            self._handle(lambda: self._post(path, query))

    def _post(self, path, query):
        s = self.session
        q = lambda k: (query.get(k) or [""])[0]  # noqa: E731
        if path == "/api/upload":
            length = self._length() if self.headers.get("Content-Length") else -1
            s.check_upload(q("project"), q("role"), q("filename"), length)  # before the body is read
            data = self.rfile.read(length)
            self._json(200, s.save_upload(q("project"), q("role"), q("filename"), data))
            return
        if path == "/api/explorer/bundle":  # a run bundle dropped on the page, for the Explorer
            length = self._length() if self.headers.get("Content-Length") else -1
            s.check_bundle_upload(q("filename"), length)  # before the body is read
            target = s.bundle_upload_path()
            try:
                with target.open("wb") as fh:
                    left = length
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            raise ValueError("the upload ended early")
                        fh.write(chunk)
                        left -= len(chunk)
                self._json(200, s.open_bundle(target, q("filename")))
            finally:
                target.unlink(missing_ok=True)
            return
        body = self._body_json()
        if path == "/api/project":
            if body.get("example"):
                self._json(200, s.create_example(body.get("project")))
            else:
                self._json(200, s.create_project(body.get("project"), body.get("files") or {}))
        elif path == "/api/project/input":
            self._json(200, s.set_input(body.get("project"), body.get("role"), body.get("path") or ""))
        elif path == "/api/settings":
            self._json(200, s.update_settings(body.get("project"), body.get("settings")))
        elif path == "/api/validate":
            self._json(200, s.validate(body.get("project")))
        elif path == "/api/run":
            self._json(200, s.start_run(body.get("project"), body.get("name") or None))
        elif path == "/api/stop":
            self._json(200, s.stop(body.get("project"), body.get("run"), body.get("name") or ""))
        elif path == "/api/experiment":
            self._json(200, s.start_experiment(body.get("project"), body.get("run"), body.get("preset"),
                                               target=body.get("target"), fraction=body.get("fraction", 0.5),
                                               t_off=body.get("t_off", 30.0), bands=bool(body.get("bands"))))
        elif path == "/api/analysis":
            self._json(200, s.start_analysis(body.get("project"), body.get("run"), body.get("name")))
        elif path == "/api/bundle":
            self._json(200, s.make_bundle(body.get("project"), body.get("run")))
        elif path == "/api/explorer/simulate":
            self._json(200, self.explorer.start(body))
        elif path == "/api/explorer/stop":
            self._json(200, self.explorer.stop())
        elif path == "/api/explorer/prepare":
            self._json(200, self.explorer.prepare(body))
        elif path == "/api/explorer/figure":
            self._download(*self.explorer.export_figure(body))
        else:
            self._error(404, "not found")


def make_server(session: Session, port: int = 0) -> ThreadingHTTPServer:
    """Create the app server for a session, bound to 127.0.0.1 (port 0: a free port chosen by the system).

    Returns:
        ThreadingHTTPServer: Call ``serve_forever()``; the port is ``server.server_address[1]``.
    """
    from phoskintime.networkmodel.app.explorer import Explorer

    handler = type("PhosKinTimeHandler", (_Handler,), {"session": session, "explorer": Explorer(session)})
    httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), handler)
    httpd.daemon_threads = True
    return httpd


def url(httpd: ThreadingHTTPServer, session: Session) -> str:
    """The URL to open, with the session token."""
    return f"http://127.0.0.1:{httpd.server_address[1]}/?token={session.token}"


def serve(port: int = 8765, open_browser: bool = True, workspace=None,
          max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES) -> int:
    """Start the app for a workspace and serve until Ctrl+C (``phoskintime app``, ``python -m phoskintime.networkmodel.app``).

    Args:
        port (int): Port on 127.0.0.1; if it is taken, a free port is used. 0: a free port.
        open_browser (bool): Open the URL in the browser.
        workspace (str | Path | None): Folder for the app's projects and runs (default: the current folder).
        max_upload_bytes (int): Largest accepted upload.

    Returns:
        int: Exit status.
    """
    session = Session(Path(workspace) if workspace is not None else Path.cwd(), max_upload_bytes=max_upload_bytes)
    try:
        httpd = make_server(session, port=port)
    except OSError as exc:
        print(f"port {port} is not available ({exc}); using a free port", file=sys.stderr)
        httpd = make_server(session, port=0)
    link = url(httpd, session)
    print(f"PhosKinTime app, workspace {session.workspace}")
    print(f"Open (the link contains this session's token; do not share it): {link}")
    print("Stop with Ctrl+C (a run still running is stopped too).", flush=True)
    if open_browser:
        webbrowser.open(link)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.stop_all()
        httpd.server_close()
    return 0
