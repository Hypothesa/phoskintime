"""``python -m phoskintime.networkmodel.app`` (and ``phoskintime app``): open a run in the Explorer and the web app."""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> int:
    """Start the app on a run folder or a run bundle (or on none); stop with Ctrl+C.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv[1:]``).

    Returns:
        int: Exit status (2: the run cannot be opened).
    """
    from phoskintime.networkmodel.app.server import serve

    p = argparse.ArgumentParser(prog="python -m phoskintime.networkmodel.app",
                                description="A finished PhosKinTime run in the browser: the Experiment Explorer and "
                                            "the web app (local only, 127.0.0.1).")
    p.add_argument("run", nargs="?", type=Path, default=None,
                   help="a finished run folder or a run bundle (.pkt.zip); without one, open a bundle in the page")
    p.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765; 0: a free port)")
    p.add_argument("--workspace", type=Path, default=Path.cwd(),
                   help="folder for the app's derived files (opened bundles, built web apps); nothing is written "
                        "outside it (default: here)")
    p.add_argument("--no-browser", action="store_true", help="only print the URL")
    args = p.parse_args(argv)
    return serve(port=args.port, open_browser=not args.no_browser, workspace=args.workspace, source=args.run)


if __name__ == "__main__":
    raise SystemExit(main())
