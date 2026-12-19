"""``phoskintime app``: a finished network-model run in the browser, in two views (as TFOpt's and KinOpt's apps).

- the **Experiment Explorer** (``explorer``): experiments on the run's fitted SBML model, simulated on a dense grid,
  with plots of any variable, changepoints, SBGN maps, formulas in LaTeX and exports of data, figures and SBML;
- the **web app** (``/webapp``, ``panels``): the run as an interactive sbmlsim-web app of panels, simulated in the
  page; ``phoskintime export webapp`` writes the same app as a portable folder.

The run is a run folder or a run bundle given on the command line (``phoskintime app RUN_FOLDER | RUN.pkt.zip``), or
a bundle dropped on the page. Setting up, validating and running a project, its results and bundle, the analyses and
the experiments are on the command line (``backend.CLI_COMMANDS``). The server is the Python standard library, the
page is plain HTML/JS/CSS shipped in the package. See ``phoskintime.networkmodel.app.server`` for the security
measures.
"""
from phoskintime.networkmodel.app.backend import Session
from phoskintime.networkmodel.app.server import make_server, serve, url

__all__ = ["Session", "main", "make_server", "serve", "url"]


def main(argv=None) -> int:
    """Entry point of ``python -m phoskintime.networkmodel.app``: start the server, print the URL with the token."""
    from phoskintime.networkmodel.app.__main__ import main as _main
    return _main(argv)
