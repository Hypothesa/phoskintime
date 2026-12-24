"""The ``phoskintime`` command line (``pixi run phoskintime <command>``, i.e. ``python -m phoskintime.config.cli``).

PhosKinTime is used three ways: this command line, the app (``phoskintime app``: the Experiment Explorer and the
web app of a finished run) and the library
(``phoskintime.networkmodel.run.api``). KinOpt and TFOpt are separate tools; their result workbooks are inputs here (see the External
tools page).

    phoskintime example my-project                  # a synthetic example project (config.toml, inputs, workbooks)
    phoskintime validate --conf my-project/config.toml
    phoskintime run --conf my-project/config.toml   # one network-model run (any runner option after it)
    phoskintime bundle inspect <run>/<run>.pkt.zip  # the run bundle for phoskintime-vis (create / verify / inspect)
    phoskintime analyze --list                      # post-run analyses: summary, profiles, design, ensemble, ...
    phoskintime export sbml|petab ...               # exchange formats
    phoskintime mechanism convert old.toml -o new.toml  # a format-1 mechanism file as format 2
    phoskintime convert-times old.csv --times 0,0.5,4 -o new.csv  # x1, x2, ... columns named by their time (N37)
    phoskintime build --mechanism m.toml --kinase-edges e.csv --parameters p.toml --out model/  # no data
    phoskintime app <run> | <run>.pkt.zip           # the Explorer and the web app of a run, in the browser
    phoskintime clean                               # caches and build artifacts

The commands are functions of the typer application ``app`` (``bundle`` is the sub-application ``bundle_app``);
their docstrings are the ``--help`` texts, cut at the form feed before their ``Args`` sections. ``clean_targets``
lists what ``clean`` removes.
"""
import os
import shutil
import subprocess as sp
import sys
from pathlib import Path

import typer

# the folder holding the phoskintime package: the repository root in a clone
ROOT = Path(__file__).resolve().parents[2]
# current venv's python
PY = sys.executable
#: Options that pass every further argument through to the underlying module.
PASS_THROUGH = {"allow_extra_args": True, "ignore_unknown_options": True, "help_option_names": []}


def _run(cmd: list[str]) -> int:
    """Echo and run ``python -m <cmd>`` from the repository root; returns its exit code.

    The repository root is prepended to ``PYTHONPATH``.

    Args:
        cmd (list[str]): Module name followed by its arguments.

    Returns:
        int: Exit code of the subprocess.
    """
    typer.echo(f"$ {' '.join(cmd)}")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    return sp.call([PY, "-m", *cmd], cwd=ROOT, env=env)


app = typer.Typer(help="PhosKinTime: signalling and gene-regulation network model (command line).",
                  no_args_is_help=True)


@app.command(context_settings=PASS_THROUGH)
def run(ctx: typer.Context):
    """Run the network model: phoskintime run --conf config.toml <runner options>. Every option goes to
    python -m phoskintime.networkmodel.run.runner (phoskintime run --help lists them). The run ends by writing its bundle
    <run>/<run name>.pkt.zip (--no-bundle skips it).\f

    Args:
        ctx (typer.Context): Holds the runner arguments (``ctx.args``).

    Raises:
        typer.Exit: With the runner's exit code.
    """
    raise typer.Exit(code=_run(["phoskintime.networkmodel.run.runner", *ctx.args]))


@app.command(context_settings=PASS_THROUGH, hidden=True)
def networkmodel(ctx: typer.Context):
    """Former name of run.\f

    Args:
        ctx (typer.Context): Holds the runner arguments (``ctx.args``).

    Raises:
        typer.Exit: With the runner's exit code.
    """
    raise typer.Exit(code=_run(["phoskintime.networkmodel.run.runner", *ctx.args]))


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def validate(ctx: typer.Context,
             conf: Path = typer.Option(ROOT / "configs" / "config.toml", "--conf", exists=True, dir_okay=False,
                                       help="config.toml of the run."),
             verbose: bool = typer.Option(False, "--verbose", "-v", help="Also print what was read.")):
    """Check what a run with this config would read, without fitting: input files, the KinOpt/TFOpt file contract,
    time columns, and that the network can be built. Further runner options override the config.\f

    Prints warnings, errors, (with ``--verbose``) the counts and ``ok`` or ``INVALID``.

    Args:
        ctx (typer.Context): Further runner options (``ctx.args``).
        conf (Path): config.toml of the run.
        verbose (bool): Also print what was read.

    Raises:
        typer.Exit: With code 1 if the inputs are invalid.
    """
    import json

    from phoskintime.networkmodel.run.api import validate_inputs

    res = validate_inputs(conf, ctx.args)
    for w in res.warnings:
        typer.echo(f"warning: {w}")
    for e in res.errors:
        typer.echo(f"error: {e}", err=True)
    if verbose and res.counts:
        typer.echo(json.dumps(res.counts, indent=2, default=str))
    typer.echo("ok" if res.ok else "INVALID")
    if not res.ok:
        raise typer.Exit(code=1)


@app.command()
def example(folder: Path = typer.Argument(..., help="New (or empty) project folder."),
            n_starts: int = typer.Option(4, "--n-starts", help="Multistart starts of the example run."),
            cores: int | None = typer.Option(None, "--cores", help="Cores for the run (default: up to 4).")):
    """Write a synthetic example project: data/ (inputs and KinOpt/TFOpt workbooks, invented curves), config.toml
    and README.md. Then: phoskintime validate --conf <folder>/config.toml and phoskintime run --conf ....\f

    Args:
        folder (Path): New (or empty) project folder.
        n_starts (int): Multistart starts of the example run.
        cores (int | None): Cores for the run (None: up to 4).

    Raises:
        typer.Exit: With code 2 if ``write_example_project`` refuses the folder (``FileExistsError``).
    """
    from phoskintime.networkmodel.run.example import write_example_project

    try:
        conf = write_example_project(folder, n_starts=n_starts, cores=cores)
    except FileExistsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2)
    typer.echo(f"wrote {conf.parent} (config: {conf})")


@app.command(name="convert-times")
def convert_times(
        file: Path = typer.Argument(..., exists=True, dir_okay=False,
                                    help="A wide MS or RNA file with time columns x1, x2, ... (up to v0.7.2)."),
        times: str = typer.Option("", "--times",
                                  help="The time of each x column, in order, comma-separated (e.g. 0,0.5,4,960)."),
        grid: str = typer.Option("", "--grid", help="Take the times from a list of \\[networkmodel.timepoints] of "
                                                    "--conf instead: protein, phospho_protein or rna."),
        conf: Path = typer.Option(ROOT / "configs" / "config.toml", "--conf", dir_okay=False,
                                  help="config.toml for --grid."),
        out: Path | None = typer.Option(None, "--out", "-o", help="The new file (default: <name>_times.csv)."),
        overwrite: bool = typer.Option(False, "--overwrite", help="Replace --out if it exists."),
        check: bool = typer.Option(False, "--check", help="Dry run: convert in memory, write nothing, and verify that "
                                                          "every value is identical before and after (exit 2 if not).")):
    """Convert a positional time-series file (columns x1, x2, ...) into one whose time columns are named by their
    time (KNOWN_ISSUES N37). Column x<i> becomes the i-th time; values and other columns are copied as written. Give
    the times in the unit the config's time_unit declares (no unit is assumed). --check verifies the conversion
    without writing.\f

    Args:
        file (Path): The old file.
        times (str): Comma-separated times, one per x column.
        grid (str): A list of ``[networkmodel.timepoints]`` in ``conf`` to use instead.
        conf (Path): The config for ``grid``.
        out (Path | None): The new file.
        overwrite (bool): Replace ``out``.
        check (bool): Only verify the conversion (``time_columns.check_conversion``); nothing is written.

    Raises:
        typer.Exit: With code 2 when the times are missing or do not fit the file, or ``out`` exists.
    """
    from phoskintime.networkmodel.data.time_columns import (InputError, check_conversion, convert_file, format_times,
                                                            grid_times, parse_times)

    try:
        if bool(times) == bool(grid):
            raise InputError("give either --times or --grid")
        if grid:
            import tomllib

            with open(conf, "rb") as fh:
                tp = ((tomllib.load(fh).get("networkmodel") or {}).get("timepoints") or {})
            values = grid_times(tp, grid)
        else:
            values = parse_times(times)
        if check:
            report = check_conversion(file, values)
        else:
            new = convert_file(file, values, out, overwrite=overwrite)
    except (InputError, FileExistsError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2)
    if check:
        cols = ", ".join(f"{k}->{v}" for k, v in report["columns"].items())
        typer.echo(f"check {file}: {report['rows']} rows, {report['values_compared']} values compared, columns {cols}")
        for line in report["differences"]:
            typer.echo(f"  DIFFERENT: {line}", err=True)
        typer.echo("identical: the conversion changes only the headers" if report["identical"]
                   else "NOT identical: nothing was written")
        if not report["identical"]:
            raise typer.Exit(code=2)
        return
    typer.echo(f"wrote {new} (times {format_times(values)}); point the config at it and declare time_unit (the "
               "times' unit; no unit is assumed)")


@app.command(name="app")
def app_command(run: Path | None = typer.Argument(None, exists=True, file_okay=True, dir_okay=True,
                                                help="A finished run folder or a run bundle (.pkt.zip)."),
                port: int = typer.Option(8765, "--port", help="Port on 127.0.0.1."),
                no_browser: bool = typer.Option(False, "--no-browser", help="Do not open a browser."),
                workspace: Path = typer.Option(Path.cwd(), "--workspace",
                                               help="Folder for the app's derived files: opened bundles and built "
                                                    "web apps (default: here).")):
    """A finished run in the browser: the Experiment Explorer (experiments on the fitted model, plots of any
    variable) and the run as a web app (sbmlsim-web). Local only (127.0.0.1). Without a run the page says how to open
    one; setting up, validating and running a project, the bundle, the analyses and the experiments are the
    commands example, validate, run, bundle, analyze and simulate.\f

    Args:
        run (Path | None): A finished run folder or a run bundle (``.pkt.zip``); None: open a bundle in the page.
        port (int): Port on 127.0.0.1.
        no_browser (bool): Do not open a browser.
        workspace (Path): Folder for the app's derived files (default: the current directory).

    Raises:
        typer.Exit: With code 2 if the run cannot be opened.
    """
    from phoskintime.networkmodel.app.server import serve

    code = serve(port=port, open_browser=not no_browser, workspace=workspace, source=run)
    if code:
        raise typer.Exit(code=code)


@app.command(context_settings=PASS_THROUGH)
def analyze(ctx: typer.Context):
    """Post-run analyses: phoskintime analyze <name> <options>; phoskintime analyze --list lists them and
    phoskintime analyze <name> --help shows an analysis's options.\f

    Args:
        ctx (typer.Context): The analysis name followed by its options (``ctx.args``).

    Raises:
        typer.Exit: With code 2 for an unknown analysis, else with the analysis's exit code.
    """
    from phoskintime.networkmodel.analysis import ANALYSES, run_analysis

    args = list(ctx.args)
    if not args or args[0] in ("--list", "-l", "--help", "-h", "list"):
        typer.echo("phoskintime analyze <name> <options>   (<name> --help for its options)\n")
        for name, (_, desc) in ANALYSES.items():
            typer.echo(f"  {name:<16} {desc}")
        return
    if args[0] not in ANALYSES:
        typer.echo(f"unknown analysis {args[0]!r}; phoskintime analyze --list", err=True)
        raise typer.Exit(code=2)
    raise typer.Exit(code=run_analysis(args[0], args[1:]))


@app.command(context_settings={**PASS_THROUGH, "help_option_names": []})
def simulate(ctx: typer.Context):
    """In-silico experiments on a fitted model: phoskintime simulate run|show|web|conformance <options>.\f

    Args:
        ctx (typer.Context): The arguments of ``python -m phoskintime.networkmodel.sim``.

    Raises:
        typer.Exit: With the command's exit code.
    """
    raise typer.Exit(code=_run(["phoskintime.networkmodel.sim", *(ctx.args or ["--help"])]))


@app.command(context_settings=PASS_THROUGH)
def export(ctx: typer.Context):
    """Exports of a finished run: phoskintime export sbml|petab <options> (<format> --help).\f

    Args:
        ctx (typer.Context): The export format followed by its options (``ctx.args``).

    Raises:
        typer.Exit: With code 2 for an unknown format, else with the export's exit code.
    """
    from phoskintime.networkmodel.exchange import EXPORTS, run_export

    args = list(ctx.args)
    if not args or args[0] in ("--list", "-l", "--help", "-h", "list"):
        typer.echo("phoskintime export <format> <options>   (<format> --help for its options)\n")
        for name, (_, desc) in EXPORTS.items():
            typer.echo(f"  {name:<8} {desc}")
        return
    if args[0] not in EXPORTS:
        typer.echo(f"unknown export {args[0]!r}; phoskintime export --list", err=True)
        raise typer.Exit(code=2)
    raise typer.Exit(code=run_export(args[0], args[1:]))


@app.command()
def build(
        mechanism: Path = typer.Option(..., "--mechanism", exists=True, dir_okay=False,
                                       help="Mechanism file with a prescribed [[inputs]] kinase_drive."),
        kinase_edges: Path = typer.Option(..., "--kinase-edges", exists=True, dir_okay=False,
                                          help="CSV: protein, psite, kinase, alpha (the edge weight)."),
        parameters: Path = typer.Option(..., "--parameters", exists=True, dir_okay=False,
                                        help="TOML: [values] per group, [provenance] per group."),
        out: Path = typer.Option(..., "--out", help="Folder for model.xml, parameters.tsv and manifest.json."),
        tf_edges: Path = typer.Option(None, "--tf-edges", exists=True, dir_okay=False,
                                      help="CSV: tf, target, alpha (optional sign)."),
        kinase_source: str = typer.Option("user", "--kinase-source", help="literature | uniform | user"),
        tf_source: str = typer.Option("user", "--tf-source", help="literature | uniform | user"),
        initial_state: str = typer.Option("model_defaults", "--initial-state", help="model_defaults | steady_state"),
        draw_from_prior: bool = typer.Option(False, "--draw-from-prior",
                                             help="Draw every group without a value from its prior (prior_draw)."),
        seed: int = typer.Option(None, "--seed", help="Seed of --draw-from-prior (required with it)."),
        priors: Path = typer.Option(None, "--priors", exists=True, dir_okay=False,
                                    help="Priors file of the shipped groups for --draw-from-prior "
                                         "(default configs/priors_lognormal.toml)."),
        time_points: list[str] = typer.Option(None, "--time-points",
                                              help="A planned observation grid of --draw-from-prior, minutes: "
                                                   "LAYER=t1,t2,... for protein, rna and phospho (give all three; "
                                                   "default the selected config's [networkmodel.timepoints])."),
):
    """Build a model without data: mechanism file + network + parameter values -> SBML (no ms.csv, no KinOpt/TFOpt).

    With --draw-from-prior --seed N, the groups the parameters file gives no value are drawn from their prior,
    truncated to their bounds without data; their provenance is prior_draw (a file cannot give that label).

    Simulate it with ``phoskintime simulate run <out>/model.xml``. The fit, profiles and posterior need data.
    """
    import os

    from phoskintime.config_loader import find_config

    # No data and no project: the model layer's settings module reads a config.toml at import; without one in the
    # working folder, PhosKinTime's own (none of its data or fit settings are used here).
    if not os.environ.get("PHOSKINTIME_NETWORKMODEL_CONFIG") and find_config(Path()) is None:
        from phoskintime.networkmodel.run.api import default_config

        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(default_config())
    from phoskintime.networkmodel.model.mechanism import MechanismError
    from phoskintime.networkmodel.fit.priors import PriorSpecError
    from phoskintime.networkmodel.model.unfitted import Draw, UnfittedError, build as _build, read_parameters

    if draw_from_prior and seed is None:
        typer.echo("error: --draw-from-prior needs --seed (the draw is recorded with its seed)", err=True)
        raise typer.Exit(1)
    if not draw_from_prior and (seed is not None or priors is not None or time_points):
        typer.echo("error: --seed, --priors and --time-points are options of --draw-from-prior", err=True)
        raise typer.Exit(1)
    grids = None
    if time_points:
        grids = {}
        for item in time_points:
            layer, sep, values_ = item.partition("=")
            try:
                if not sep or layer.strip() not in ("protein", "rna", "phospho"):
                    raise ValueError
                grids[layer.strip()] = [float(t) for t in values_.split(",") if t.strip()]
            except ValueError:
                typer.echo(f"error: --time-points {item!r}: LAYER=t1,t2,... with LAYER protein, rna or phospho",
                           err=True)
                raise typer.Exit(1) from None
    try:
        values, prov = read_parameters(parameters)
        model = _build(mechanism, kinase_edges, tf_edges, parameters=values, provenance=prov,
                       kinase_source=kinase_source, tf_source=tf_source, initial_state=initial_state,
                       draw=Draw(seed=seed, priors=priors, time_points=grids) if draw_from_prior else None)
        xml = model.write(out)
    except (UnfittedError, MechanismError, PriorSpecError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"wrote {xml} (not fitted; parameter provenance in {out / 'manifest.json'})")


mechanism_app = typer.Typer(help="Mechanism files (models/*.toml): the reactions, forms and parameters of a model.")
app.add_typer(mechanism_app, name="mechanism")


@mechanism_app.command("convert")
def mechanism_convert(
        src: Path = typer.Argument(..., exists=True, dir_okay=False, help="A phoskintime-mechanism/1 file."),
        out: Path = typer.Option(None, "--out", "-o", help="Where to write the format-2 file (default: in place)."),
        overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing file (needed in place)."),
):
    """Rewrite a format-1 mechanism file as phoskintime-mechanism/2 (comments kept; [forms] added from its family)."""
    from phoskintime.networkmodel.model.mechanism import MechanismError, convert

    try:
        written = convert(src, out, overwrite=overwrite)
    except MechanismError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"wrote {written}")


@mechanism_app.command("check")
def mechanism_check(
        file: Path = typer.Argument(..., exists=True, dir_okay=False, help="A mechanism file (models/*.toml)."),
        strict: bool = typer.Option(False, "--strict", help="Exit 1 on warnings too."),
):
    """Load a mechanism file as a run would and list what is wrong (file:line, what, how to fix) and the warnings a
    run would log (parameter groups no rate law reads, derived or held groups). Exit 1 on an error."""
    from phoskintime.networkmodel.model.explain import check

    mech, found = check(file)
    for f in found:
        typer.echo(str(f), err=f.level == "error")
    if mech is None:
        raise typer.Exit(1)
    warnings = sum(f.level == "warning" for f in found)
    typer.echo(f"{file}: ok ({len(mech.reactions)} reactions, {warnings} warning(s))")
    if strict and warnings:
        raise typer.Exit(1)


@mechanism_app.command("explain")
def mechanism_explain(
        file: Path = typer.Argument(..., exists=True, dir_okay=False, help="A mechanism file (models/*.toml)."),
):
    """Describe a mechanism file: the states of a protein, the reactions and rate laws, the parameters with bounds,
    where their values come from and whether they are fitted, the layers and observables, the inputs and the
    experimental conditions."""
    from phoskintime.networkmodel.model.explain import explain
    from phoskintime.networkmodel.model.mechanism import MechanismError

    try:
        typer.echo(explain(file))
    except MechanismError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)


bounds_app = typer.Typer(help="Parameter bounds: the bound rules, [[bounds]] and the bounds_table, resolved.")
app.add_typer(bounds_app, name="bounds")


@bounds_app.command("show")
def bounds_show(
        config: Path = typer.Argument(..., exists=True, dir_okay=False, help="The run's config.toml."),
        mechanism: str = typer.Option("", "--mechanism", help="Mechanism file (overrides the config's)."),
        bounds_table: str = typer.Option("", "--bounds-table", help="Bounds table (overrides the config's)."),
        out: Path = typer.Option(None, "--out", "-o", help="Also write the table as CSV."),
        changed: bool = typer.Option(False, "--changed", help="Only the parameters [[bounds]] or the table change."),
):
    """The resolved bounds of every parameter (parameter, lower, upper, fixed, level, source), without fitting.

    Builds the run's problem as `phoskintime run` does up to the fit (phoskintime.networkmodel.run.api.problem); a
    config with network preprocessing is refused there.
    """
    import tempfile

    import pandas as pd

    from phoskintime.networkmodel.model.bound_select import BoundSelectError
    from phoskintime.networkmodel.run import api

    extra = [*(["--mechanism", mechanism] if mechanism else []), *(["--bounds-table", bounds_table] if bounds_table
                                                                   else [])]
    try:
        with tempfile.TemporaryDirectory() as work:
            prob = api.problem(str(config), extra, work_dir=work)
    except (BoundSelectError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    rows = [r for r in prob.bound_rows if not changed or r["level"] != "rule"]
    df = pd.DataFrame(rows, columns=["parameter", "lower", "upper", "fixed", "level", "source", "reason"])
    df["fixed"] = df["fixed"].map(lambda v: "" if v is None or v != v else f"{v:g}")
    if out is not None:
        df.to_csv(out, index=False)
    with pd.option_context("display.max_rows", None, "display.max_colwidth", 60, "display.width", 200):
        typer.echo(df.to_string(index=False) if len(df) else "no parameter is changed by [[bounds]] or the table")
    if out is not None:
        typer.echo(f"wrote {out}")


@app.command()
def compare(
        runs: list[Path] = typer.Argument(..., exists=True, file_okay=False, help="Finished run folders."),
        out: Path = typer.Option(None, "--out", "-o", help="Also write the table as CSV."),
):
    """AIC, AICc and BIC of finished runs on the same data (observation_model log_fc_gaussian), from each run's
    model_spec/ (phoskintime.networkmodel.analysis.compare): n, k, nll, the criteria, their Δ and the Akaike weights.
    """
    import pandas as pd

    from phoskintime.networkmodel.analysis.compare import CompareError, compare as _compare

    try:
        df = _compare(runs)
    except CompareError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    if out is not None:
        df.to_csv(out, index=False)
    with pd.option_context("display.max_colwidth", 60, "display.width", 200, "display.float_format", "{:.4g}".format):
        typer.echo(df.to_string(index=False))
    if out is not None:
        typer.echo(f"wrote {out}")


study_app = typer.Typer(help="Study folders: config, mechanism, data (xlsx or ptmcurve bundles) and a ptmweave network "
                               "in one folder (phoskintime.study).")
app.add_typer(study_app, name="study")


@study_app.command("init")
def study_init(folder: Path = typer.Argument(..., help="The new study folder (created; must be empty or new)."),
               no_network: bool = typer.Option(False, "--no-network",
                                               help="A study without a network: the mechanism writes constant "
                                                    "synthesis and the basal site inflow."),
               name: str = typer.Option("", help="The study's name (default: the folder's name).")):
    """Write a new study folder from the templates.\f

    Args:
        folder (Path): The folder.
        no_network (bool): A study without a network.
        name (str): The study's name.
    """
    from phoskintime.study import init

    conf = init(folder, network=not no_network, name=name or None)
    typer.echo(f"wrote {conf.parent} (fill data.xlsx{'' if no_network else ', put the ptmweave network in network/'}; "
               f"then: phoskintime study check {conf.parent})")


@study_app.command("map")
def study_map(folder: Path = typer.Argument(..., exists=True, help="The study folder."),
              ptmweave: str = typer.Option("", help="The ptmweave command (default: [study] ptmweave, $PTMWEAVE "
                                                     "or ptmweave)."),
              mapping: str = typer.Option("", help="An identifier mapping table instead of ptmweave's cached "
                                                   "UniProt table."),
              offline: bool = typer.Option(False, help="ptmweave uses only its cached files.")):
    """Map the study's entities to canonical ids with ptmweave map (ids_input.csv -> ids.csv in the folder).\f

    Args:
        folder (Path): The study folder.
        ptmweave (str): The ptmweave command.
        mapping (str): A mapping table.
        offline (bool): Cached files only.

    Raises:
        typer.Exit: With code 1 if the entities cannot be collected or ptmweave fails.
    """
    from phoskintime.study import StudyError, map_ids

    try:
        rec = map_ids(folder, command=ptmweave or None, mapping_table=mapping or None, offline=offline)
    except StudyError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"{rec['entities']} entities: {rec['ok']} mapped"
               + "".join(f", {n} {k}" for k, n in rec["not_ok"].items()) + f" (ids.csv in {folder})")


@study_app.command("check")
def study_check(folder: Path = typer.Argument(..., exists=True, help="The study folder."),
                json_out: bool = typer.Option(False, "--json", help="Print the full report as JSON."),
                allow_network_mismatch: bool = typer.Option(
                    False, "--allow-network-mismatch",
                    help="Accept a KinOpt/TFOpt result fitted on another network than the study's (as study run).")):
    """Read a study folder, write the engine's inputs to a temporary folder and validate them as the run will.\f

    Args:
        folder (Path): The study folder.
        json_out (bool): Print the report as JSON.
        allow_network_mismatch (bool): Accept a KinOpt/TFOpt result fitted on another network.

    Raises:
        typer.Exit: With code 1 if the study cannot be read or its inputs do not validate.
    """
    import json as _json

    from phoskintime.study import StudyError, check

    try:
        rep = check(folder, allow_network_mismatch=allow_network_mismatch)
    except StudyError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from None
    if json_out:
        typer.echo(_json.dumps(rep, indent=1, default=str))
    else:
        st = rep["study"]
        typer.echo(f"study {st['name']} ({st['label']})")
        for k, v in st["layers"].items():
            typer.echo(f"  {k}: {v['source']} {v['from']}, {v['rows']} rows, {v['entities']} entities, "
                       f"conditions {v['conditions']}, replicates {v['replicates'] or ['-']}; "
                       f"{'; '.join(v['conversion']['conversion'])}")
        for w in st["warnings"] + rep["validation"]["warnings"]:
            typer.echo(f"warning: {w}")
        for e in rep["validation"]["errors"]:
            typer.echo(f"error: {e}", err=True)
    typer.echo("ok" if rep["ok"] else "INVALID")
    if not rep["ok"]:
        raise typer.Exit(code=1)


@study_app.command("run")
def study_run(folder: Path = typer.Argument(..., exists=True, help="The study folder."),
              output_dir: Path = typer.Option(None, help="The run folder (default: <study>/results)."),
              rebuild_network: bool = typer.Option(False, "--rebuild-network",
                                                   help="Build a network stored by reference with its recorded "
                                                        "command (network_reference.json) when its tables are absent."),
              allow_network_mismatch: bool = typer.Option(
                  False, "--allow-network-mismatch",
                  help="Use a KinOpt/TFOpt result fitted on another network than the study's (recorded in the run; "
                       "refused by default).")):
    """Run a study folder; the run's bundle carries the folder with the sha256 of each file.\f

    Args:
        folder (Path): The study folder.
        output_dir (Path | None): The run folder.
        rebuild_network (bool): Run the network's recorded build command.
        allow_network_mismatch (bool): Use a KinOpt/TFOpt result fitted on another network.

    Raises:
        typer.Exit: With code 1 if the study cannot be read.
    """
    from phoskintime.study import StudyError, run

    try:
        out = run(folder, output_dir=output_dir, rebuild_network=rebuild_network,
                  allow_network_mismatch=allow_network_mismatch)
    except StudyError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(str(out))


bundle_app = typer.Typer(help="Run bundles (<run>.pkt / .pkt.zip): the versioned, checksummed export of a "
                                "network-model run that phoskintime-vis reads (contract: contracts/phoskintime/1.0).")
app.add_typer(bundle_app, name="bundle")


@bundle_app.command("create")
def bundle_create(
        run_dir: Path | None = typer.Argument(None, exists=True, file_okay=False, dir_okay=True,
                                              help="Folder of a finished network-model run."),
        out: Path | None = typer.Option(None, "--out", help="Bundle folder or, with --zip, zip file "
                                        "(default: <run>/<run name>.pkt[.zip]); with --synthetic-fixtures the folder "
                                        "for network.pkt, network.pkt.zip and network_multicondition.pkt."),
        as_zip: bool = typer.Option(False, "--zip", help="Write <name>.pkt.zip instead of a folder."),
        max_input_mb: float = typer.Option(50.0, "--max-input-mb", help="Copy inputs up to this size; larger ones "
                                           "are referenced by sha256."),
        synthetic_fixtures: bool = typer.Option(False, "--synthetic-fixtures", help="Write bundles of a small "
                                                "synthetic run (no data; test fixtures for phoskintime-vis)."),
):
    """Write the bundle of a finished network-model run (the run folder is not modified).\f

    Every written bundle is checked with ``check_bundle``.

    Args:
        run_dir (Path | None): Folder of a finished network-model run.
        out (Path | None): Bundle folder or zip (default ``<run>/<run name>.pkt[.zip]``); with
            ``synthetic_fixtures`` the folder for the fixtures (default ``bundle_fixtures``).
        as_zip (bool): Write a zip instead of a folder.
        max_input_mb (float): Copy inputs up to this size; larger ones are referenced by sha256.
        synthetic_fixtures (bool): Write the bundles of the synthetic run instead.

    Raises:
        typer.BadParameter: If neither a run folder nor ``--synthetic-fixtures`` is given.
        typer.Exit: With code 2 on a ``BundleError``, 1 if a written bundle fails the check.
    """
    from phoskintime.common.bundle import BundleError, check_bundle, make_bundle

    try:
        if synthetic_fixtures:
            from phoskintime.common.bundle.synthetic import write_synthetic_fixtures
            paths = write_synthetic_fixtures(out or Path("bundle_fixtures"))
        elif run_dir is None:
            raise typer.BadParameter("give a run folder (or --synthetic-fixtures)")
        else:
            paths = [make_bundle(run_dir, out, zip=as_zip, max_input_mb=max_input_mb)]
    except BundleError as exc:
        typer.echo(f"[bundle] {exc}", err=True)
        raise typer.Exit(code=2)
    for p in paths:
        res = check_bundle(p)
        typer.echo(f"[bundle] wrote {p} ({'ok' if res.ok else 'INVALID'})")
        if not res.ok:
            for e in res.errors:
                typer.echo(f"  error: {e}", err=True)
            raise typer.Exit(code=1)


@bundle_app.command("verify")
def bundle_verify(bundle: Path = typer.Argument(..., exists=True, help="Bundle folder or .pkt.zip.")):
    """Check a bundle against the contract: manifest schema, sha256 and size of every file, no unlisted files, table
    columns and dtypes, every contract table present or declared missing, order hashes, copied inputs.\f

    Args:
        bundle (Path): Bundle folder or ``.pkt.zip``.

    Raises:
        typer.Exit: With code 1 if the bundle is invalid.
    """
    from phoskintime.common.bundle import check_bundle

    res = check_bundle(bundle)
    for w in res.warnings:
        typer.echo(f"warning: {w}")
    for e in res.errors:
        typer.echo(f"error: {e}", err=True)
    typer.echo("ok" if res.ok else "INVALID")
    if not res.ok:
        raise typer.Exit(code=1)


@bundle_app.command("inspect")
def bundle_inspect(bundle: Path = typer.Argument(..., exists=True, help="Bundle folder or .pkt.zip.")):
    """Summarise a bundle: producer, model, tables (rows), arrays (shapes), missing and skipped artifacts.\f

    Args:
        bundle (Path): Bundle folder or ``.pkt.zip``.
    """
    import json

    from phoskintime.common.bundle.contract import BundleSource

    m = json.loads(BundleSource(bundle).read("manifest.json"))
    pr = m.get("producer", {})
    typer.echo(f"{m.get('bundle_id')}  schema {m.get('bundle_schema')}  created {m.get('created_utc')}")
    typer.echo(f"producer: phoskintime {pr.get('phoskintime_version')} @ {pr.get('git_commit')}; "
               f"model {m.get('model', {}).get('model_id')} ({', '.join(m.get('workflows', []))})")
    for f in m.get("files", []):
        if f.get("kind") == "table":
            typer.echo(f"  table  {f['table']:<22} {f.get('rows')} rows")
        elif f.get("kind") == "array":
            typer.echo(f"  array  {f['array']['name']:<22} shape {f['array'].get('shape')}")
    for key in ("missing", "skipped"):
        for item in m.get(key, []):
            typer.echo(f"  {key:<8} {item.get('artifact'):<22} {item.get('reason')}")
    for w in m.get("warnings", []):
        typer.echo(f"  warning {w.get('code', '')}: {w.get('message')}")


# Caches removed anywhere in the repository (except inside SKIP_DIRS).
CLEAN_RECURSIVE_DIRS = ("__pycache__", ".pytest_cache", ".mypy_cache")
CLEAN_RECURSIVE_FILE_SUFFIXES = (".pyc", ".pyo", ".nbc")  # .nbc: Numba cache
# Build artifacts removed only at the repository top level.
CLEAN_TOPLEVEL_GLOBS = ("build", "dist", "*.egg-info")
# Never descend into these: the pixi environments and git metadata contain
# directories named build/, dist/ and *.egg-info that belong to them.
CLEAN_SKIP_DIRS = (".pixi", ".git")


def clean_targets(root: Path) -> list[Path]:
    """Return the paths `clean` removes under *root*.

    Caches are matched at any depth; build/, dist/ and *.egg-info only at the top
    level of *root*. Nothing inside .pixi/ or .git/ is ever matched.

    Args:
        root (Path): Folder to scan.

    Returns:
        list[Path]: Sorted, de-duplicated paths (cache directories, cache files and top-level build artifacts).
    """
    root = Path(root)
    targets: list[Path] = []
    for pattern in CLEAN_TOPLEVEL_GLOBS:
        targets.extend(p for p in root.glob(pattern) if p.name not in CLEAN_SKIP_DIRS)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        # Prune skipped directories and directories that are removed as a whole.
        keep = []
        for d in dirnames:
            if d in CLEAN_SKIP_DIRS:
                continue
            if d in CLEAN_RECURSIVE_DIRS:
                targets.append(Path(dirpath) / d)
                continue
            keep.append(d)
        dirnames[:] = keep
        targets.extend(Path(dirpath) / f for f in filenames if f.endswith(CLEAN_RECURSIVE_FILE_SUFFIXES))
    return sorted(set(targets))


@app.command()
def clean():
    """
    Remove Python/Numba caches recursively, and build/, dist/ and *.egg-info at
    the repository top level. Never touches .pixi/ or .git/.
    """
    count = 0
    for path in clean_targets(ROOT):
        if not path.exists():  # already removed with a parent directory
            continue
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
            count += 1
        except Exception as e:
            typer.echo(f"Error deleting {path}: {e}")

    typer.echo(f"Cleaned up {count} cached files and directories.")


if __name__ == "__main__":
    # Allow `python phoskintime ...`
    app()
