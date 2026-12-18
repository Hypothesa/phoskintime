"""``phoskintime app``: the guided app of PhosKinTime in the browser (as TFOpt's and KinOpt's apps).

Pages: projects (from the synthetic example or your own files) → settings → validation → run (live console log, stop)
→ results (summary, parameters with labels, analyses and exports, the run bundle for phoskintime-vis). The server is
the Python standard library, the page is plain HTML/JS/CSS shipped in the package; it calls the same functions as the
command line and the library (``phoskintime.networkmodel.run.api``). Plots are not part of the app: phoskintime-vis reads the run
bundle. See ``phoskintime.networkmodel.app.server`` for the security measures.
"""
from phoskintime.networkmodel.app.backend import Session
from phoskintime.networkmodel.app.server import make_server, serve, url

__all__ = ["Session", "main", "make_server", "serve", "url"]


def main(argv=None) -> int:
    """Entry point of ``python -m phoskintime.networkmodel.app``: start the server, print the URL with the token."""
    from phoskintime.networkmodel.app.__main__ import main as _main
    return _main(argv)
