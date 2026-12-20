"""The app's HTTP server: Python standard library only, loopback only, one random token per session (as TFOpt's and
KinOpt's apps). It serves the two views of a finished run: the Experiment Explorer (``/``) and the run as a web app
(``/webapp``, sbmlsim-web).

Security (the machine may be shared with other users):

- binds 127.0.0.1 only;
- every request must carry the session token, in the URL (``?token=``) or the ``X-PhosKinTime-Token`` header; it is
  compared in constant time and requests without it get 403;
- the ``Host`` header must name the loopback address (against DNS rebinding);
- the only upload is a run bundle (``.zip``, at most ``backend.DEFAULT_MAX_BUNDLE_BYTES``, checked from
  Content-Length before the body is read), checked against its contract before anything of it is used;
- the browser never sends a path or a command line: a run folder is opened from the command line only
  (``phoskintime app RUN_FOLDER``) and named by the browser by its run name; derived files are written inside the
  workspace only;
- responses carry ``Referrer-Policy: no-referrer`` (the token is in the URL), ``X-Content-Type-Options: nosniff``,
  ``X-Frame-Options: DENY`` and a Content-Security-Policy that allows only the app's own files.
"""
from __future__ import annotations

import hmac
import html as _html
import json
import re
import sys
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from phoskintime.networkmodel.app.backend import CLI_COMMANDS, BusyError, PathError, Session, UploadError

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
#: the POST routes that take a JSON body (besides the bundle upload, /api/explorer/bundle)
_POST_JSON = ("/api/explorer/simulate", "/api/explorer/stop", "/api/explorer/prepare", "/api/explorer/figure")
_TOKEN_HEADER = "X-PhosKinTime-Token"
_MAX_JSON_BYTES = 1_000_000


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


def _cli_rows() -> bytes:
    """The rows of the page's table of what the command line does (`backend.CLI_COMMANDS`), as HTML."""
    rows = []
    for task, command, _page in CLI_COMMANDS:
        cmds = "<br>".join(f"<code>{_html.escape(c.strip())}</code>" for c in command.split(";"))
        rows.append(f"<tr><td>{_html.escape(task)}</td><td>{cmds}</td></tr>")
    return "".join(rows).encode()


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
                    .replace(b"__CLI_COMMANDS__", _cli_rows())
                    .replace(b"__TOKEN__", urllib.parse.quote(s.token).encode()))
            self._send(200, html, "text/html; charset=utf-8")
        elif path == "/webapp":
            # the run's sbmlsim-web app in a window of its own: the shell, which builds the bundle itself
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
            self._json(200, {"version": _version(), "workspace": str(s.workspace), "source": s.source})
        elif path.startswith("/api/explorer/"):
            self._explorer_get(path, q)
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
            self._json_gz(200, x.model_info(q("run"), q("bundle") or None))
        elif path == "/api/explorer/latex":
            self._json(200, x.latex(q("run"), q("id"), q("bundle") or None))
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
            self._json_gz(200, x.webapp(q("run"), q("bundle") or None, names("genes") or None,
                                        int(q("points") or 300)))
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
        if path not in _POST_JSON:  # refused before its body is read
            self.close_connection = True
            self._error(404, "not found")
            return
        body = self._body_json()
        if path == "/api/explorer/simulate":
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


def open_source(session: Session, path) -> dict:
    """Open what ``phoskintime app PATH`` names in ``session``: a run bundle (``.zip``) or a finished run folder.

    Returns:
        dict: ``{"bundle": <record>}`` or ``{"run": <record>}`` (``Session.open_bundle`` / ``Session.open_run``),
        also set as ``session.source``, the source the page opens first.

    Raises:
        FileNotFoundError: No such file or folder, or not a finished run.
        UploadError: Not a valid run bundle.
    """
    path = Path(path).expanduser()
    if path.is_file() and path.name.lower().endswith(".zip"):
        session.check_bundle_upload(path.name, path.stat().st_size)
        source = {"bundle": session.open_bundle(path, path.name)}
    elif path.is_dir():
        source = {"run": session.open_run(path)}
    else:
        raise FileNotFoundError(f"{path}: neither a run folder nor a run bundle (.pkt.zip)")
    session.source = source
    return source


def serve(port: int = 8765, open_browser: bool = True, workspace=None, source=None) -> int:
    """Start the app and serve until Ctrl+C (``phoskintime app``, ``python -m phoskintime.networkmodel.app``).

    Args:
        port (int): Port on 127.0.0.1; if it is taken, a free port is used. 0: a free port.
        open_browser (bool): Open the URL in the browser.
        workspace (str | Path | None): Folder for the app's derived files (opened bundles, built web apps;
            default: the current folder).
        source (str | Path | None): A finished run folder or a run bundle (``.pkt.zip``) to open (`open_source`);
            without one the page says how to open one.

    Returns:
        int: Exit status (2: ``source`` cannot be opened).
    """
    session = Session(Path(workspace) if workspace is not None else Path.cwd())
    if source is not None:
        try:
            open_source(session, source)
        except (FileNotFoundError, UploadError) as exc:
            print(f"cannot open {source}: {session._hide(str(exc))}", file=sys.stderr)
            return 2
    try:
        httpd = make_server(session, port=port)
    except OSError as exc:
        print(f"port {port} is not available ({exc}); using a free port", file=sys.stderr)
        httpd = make_server(session, port=0)
    link = url(httpd, session)
    opened = session.source or {}
    what = (f"run {opened['run']['path']}" if "run" in opened else
            f"bundle {opened['bundle']['file']}" if "bundle" in opened else "no run yet: drop a run bundle on the page")
    print(f"PhosKinTime app ({what}), workspace {session.workspace}")
    print(f"Open (the link contains this session's token; do not share it): {link}")
    print("Stop with Ctrl+C.", flush=True)
    if open_browser:
        webbrowser.open(link)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0
