"""The run as a portable web app: a folder that opens in any browser, on any machine.

``phoskintime export webapp --run <run folder> --out <folder>`` writes the static sbmlsim-web bundle of a finished
network-model run (``sim.panels_bundle.build``) together with the page that mounts it. The folder carries the
compiled model, the solver, the panels and the user interface, so it needs no PhosKinTime, no Python and no network.

A run over several experimental conditions has one model per condition: ``--condition <id>`` exports that
condition's web app (default folder ``<run>/conditions/<id>/webapp``); without it such a run is refused, naming its
conditions.

Serve the folder over HTTP and open what it prints::

    python -m http.server

Opening ``index.html`` from disk cannot work: a ``file://`` page may not load ES modules, instantiate WebAssembly or
start Web Workers, and the solver needs all three. The page says so itself when a fetch fails, and the ``README.md``
written beside it repeats it.

The run's own ``model/model.xml`` is never read into the export: only the enriched copy is (hard rule 1).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    """Write the portable web app of a run.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` by default.

    Returns:
        int: 0 on success, 1 when the run cannot be exported.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", "--run", dest="results", required=True, type=Path,
                    help="Folder of a finished network-model run.")
    ap.add_argument("--out", type=Path, default=None,
                    help="Folder to write into (default: <run>/webapp).")
    ap.add_argument("--condition", default=None,
                    help="The experimental condition of a multi-condition run (its web app is written per condition; "
                         "default folder <run>/conditions/<id>/webapp).")
    ap.add_argument("--genes", default=None,
                    help="Comma-separated genes to give a page (default: the run's first genes).")
    ap.add_argument("--points", type=int, default=300, help="Points per curve.")
    ap.add_argument("--no-data", action="store_true", help="Leave the observed points out of the panels.")
    ap.add_argument("--no-bands", action="store_true",
                    help="Leave the uncertainty band out: do not write the run's parameter distributions into "
                         "the exported model. The band is drawn by the reader's own engine, per knob setting, "
                         "and costs it one extra simulation per draw.")
    ap.add_argument("--remove-edge", action="append", default=[], metavar="EDGE",
                    help="An interaction the app can switch off, as a structural variant of the model: "
                         "'<kinase>-><gene>_<site>' (e.g. MAPK1->EGFR_T_693) or 'tf:<tf>-><gene>'; after "
                         "'renormalise:' the other edges of its row take over its share (otherwise its "
                         "contribution is lost). Repeatable. "
                         "Each costs one more SBML and one more compiled model in the folder, and appears in the "
                         "page's Structure picker beside 'all interactions'.")
    ap.add_argument("--pulse", action="append", default=[], metavar="KINASE@T_OFF/TAU",
                    help="A withdrawn stimulus as a structural variant: '<kinase>@<t_off>/<tau>' in minutes (both "
                         "required; no time scale is built in). Repeatable; costs as much as --remove-edge.")
    args = ap.parse_args(argv)

    from phoskintime.networkmodel.sim import panels_bundle

    run_dir = args.results
    if not run_dir.is_dir():
        print(f"no such run folder: {run_dir}", file=sys.stderr)
        return 1
    from phoskintime.networkmodel.exchange.standards import ConditionError, require_condition

    try:
        condition = require_condition(run_dir, args.condition, "the web app")
    except ConditionError as exc:
        print(f"the web app could not be exported: {exc}", file=sys.stderr)
        return 1
    if args.out is not None:
        out_dir = args.out
    elif condition is not None:
        from phoskintime.networkmodel.run.conditions_run import condition_dir

        out_dir = condition_dir(run_dir, condition) / "webapp"
    else:
        out_dir = run_dir / "webapp"
    genes = [g.strip() for g in args.genes.split(",") if g.strip()] if args.genes else None
    # the variants the reader switches between; none named here leaves it to the environment
    # (``PHOSKINTIME_WEBAPP_VARIANTS``), which is what the app's own build reads
    asked = [*args.remove_edge, *(f"pulse:{p}" for p in args.pulse)]
    try:
        structural = panels_bundle.structural_spec(",".join(asked)) if asked else None
    except ValueError as exc:
        print(f"the variant cannot be read: {exc}", file=sys.stderr)
        return 1

    try:
        info = panels_bundle.build(run_dir, out_dir, genes=genes, points=int(args.points), data=not args.no_data,
                                   bands=not args.no_bands, structural=structural,
                                   **({"condition": condition} if condition is not None else {}))
    except (OSError, ValueError, KeyError) as exc:
        print(f"the web app could not be exported: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    where = Path(info["path"])
    print(f"web app written to {where}")
    print(f"  {info['pages']} pages, {info['panels']} panels, {info['bytes'] / 1e6:.1f} MB, {info['contract']}")
    if len(info.get("variants") or []) > 1:
        print(f"  structure: {', '.join(info['variants'])} (the page's Structure picker switches between them)")
    print(f"  open it with:  cd {where} && python -m http.server")
    print("  (opening index.html from disk cannot work: see README.md beside it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
