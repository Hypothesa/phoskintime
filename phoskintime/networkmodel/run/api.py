"""The PhosKinTime library interface (the third way to use PhosKinTime, next to the command line and the app).

    from phoskintime.networkmodel.run import api

    conf = api.write_example("my-project")          # or your own config.toml
    report = api.validate_inputs(conf)               # what a run would read, checked without fitting
    prob = api.problem(conf)                         # the model and the objective a run fits, built here
    run_dir = api.run(conf)                          # one network-model run (a subprocess, as the CLI runs it)
    results = api.read_results(run_dir)              # the run's tables (the run bundle's tables, as DataFrames)
    check = api.check_bundle(api.bundle_path(run_dir))

Every function works on files: a config.toml and a run folder. Nothing here changes the model or its numbers.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from phoskintime.config_loader import _code_root

#: The stable surface: these names keep their module and signature within a minor series. A name that moves keeps an
#: alias here, with a DeprecationWarning, for one minor release (tests/test_stable_api.py pins the list).
__all__ = ["ValidationReport", "bundle_path", "check_bundle", "default_config", "load_config", "make_bundle",
           "problem", "read_results", "run", "simulate", "validate_inputs", "write_example"]

#: The folder holding the ``phoskintime`` package (the repository root in a clone): the working directory and the
#: PYTHONPATH of every subprocess a run starts. ``_code_root()``, not ``parents[n]`` of this file, so that moving
#: this module inside the package cannot change it.
ROOT = _code_root()

def default_config() -> Path:
    """PhosKinTime's own config.toml: ``configs/`` of a clone, ``share/phoskintime`` of an installed package."""
    from phoskintime.config_loader import shipped_file

    return shipped_file("config.toml")


def load_config(path=None) -> dict:
    """Read the ``[networkmodel]`` table of a config.toml (default: the repository's config.toml).

    Args:
        path (str | Path | None): Config file; ``None`` uses ``configs/config.toml`` of the repository.

    Returns:
        dict: the table, plus ``_config_path`` (the resolved file).
    """
    p = Path(path).expanduser().resolve() if path else default_config()
    with p.open("rb") as fh:
        raw = tomllib.load(fh)
    return {**(raw.get("networkmodel") or {}), "_config_path": str(p)}


@dataclass
class ValidationReport:
    """Result of `validate_inputs`.

    Attributes:
        ok (bool): True if a run can build its network from these inputs.
        errors (list[str]): Why not.
        warnings (list[str]): Things a run would warn about (missing optional files, defaults used).
        counts (dict): What was read, dropped or defaulted (the run's ``inputs_report``).
    """

    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def _runtime_args(config, extra_args=(), output_dir=None):
    """Parse runner options for ``config`` exactly as the runner would (`phoskintime.networkmodel.run.runner.parse_runtime_args`).

    Args:
        config (str | Path): config.toml passed as ``--conf``.
        extra_args (Iterable): Further runner options, converted to strings.
        output_dir (str | Path | None): If given, passed as ``--output-dir``.

    Returns:
        argparse.Namespace: The parsed runtime arguments.
    """
    from phoskintime.networkmodel.run.runner import parse_runtime_args

    argv = ["--conf", str(config)] + [str(a) for a in extra_args]
    if output_dir is not None:
        argv += ["--output-dir", str(output_dir)]
    args, _ = parse_runtime_args(argv)
    return args


def validate_inputs(config=None, extra_args=()) -> ValidationReport:
    """Check what a run with this config would read, without fitting.

    Checks that the input files exist and parse, that the KinOpt and TFOpt workbooks meet the file contract, and that
    the network can be built (the same function every run uses, ``PosteriorObjective.build_run_system``). A missing
    KinOpt/TFOpt workbook is a warning (a run uses alpha = 1.0 and no priors for those edges); a workbook that breaks
    the contract is an error. Runner options are parsed with a temporary output folder. The input rules of
    DATA_SCHEMA.md are reported too: their counts under ``counts["validation_rules"]``, and every error- and
    warning-level finding as a warning line (with ``input_strictness = "strict"`` an error-level rule makes
    the network unbuildable, so the check fails).

    Args:
        config (str | Path | None): config.toml (default: the repository's configs/config.toml). The runner starts
            in the code root (``ROOT``), so relative input paths and ``output_dir`` in it are taken from there, while
            ``mechanism`` and ``prior_file`` are taken from the config's folder first; use absolute paths in a
            project of your own (docs: Configuration reference, "How relative paths are resolved").
        extra_args (Iterable): Command-line options of the run that override the config (e.g. ``["--kinopt", path]``).

    Returns:
        ValidationReport: ``ok`` is False if the options do not parse, a required input file is missing, a workbook
            breaks the contract, or the network cannot be built.
    """
    config = Path(config).expanduser().resolve() if config else default_config()
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(config)  # read when phoskintime.networkmodel.run.config is first imported
    try:  # the import reads the config: removed keys and TOML errors are reported, not raised
        import phoskintime.networkmodel.data.io as nm_io
    except Exception as exc:  # noqa: BLE001
        return ValidationReport(False, [f"{config}: {exc}"])
    from phoskintime.common.external_results import KINOPT, TFOPT, ExternalResultsError, ExternalResultsMissing, \
        read_external_results

    errors, warnings = [], []
    with tempfile.TemporaryDirectory(prefix="phoskintime-validate-") as tmp:
        try:
            args = _runtime_args(config, extra_args, output_dir=tmp)
        except SystemExit as exc:
            return ValidationReport(False, [f"invalid options ({exc})"])
        except Exception as exc:  # noqa: BLE001
            return ValidationReport(False, [f"{config}: {exc}"])
        for key in ("kinase_net", "tf_net", "ms"):
            p = getattr(args, key, None)
            if not p or not Path(p).is_file():
                errors.append(f"{key}: file not found ({p!r})")
        if str(getattr(args, "fit_engine", "sbmlsim")) == "pypesto":
            from phoskintime.networkmodel.fit.fit_pypesto import available

            reason = available()
            if reason:
                errors.append(reason)
        if getattr(args, "mechanism", ""):
            from phoskintime.networkmodel.model import mechanism as _mechanism

            try:
                # the path as a run uses it: relative to the config file's folder
                args.mechanism = _mechanism.resolve_path(args.mechanism, getattr(args, "resolved_config_path", None))
                _mechanism.for_run(args.mechanism, int(args.model_code))
            except _mechanism.MechanismError as exc:
                errors.append(f"mechanism: {exc}")
        if getattr(args, "bounds_table", ""):
            from phoskintime.networkmodel.model import bound_select as _bs
            from phoskintime.networkmodel.model import mechanism as _mechanism

            try:
                args.bounds_table = _mechanism.resolve_file(args.bounds_table,
                                                            getattr(args, "resolved_config_path", None),
                                                            what="bounds_table")
                _bs.read_table(args.bounds_table)
            except (_mechanism.MechanismError, _bs.BoundSelectError) as exc:
                errors.append(f"bounds_table: {exc}")
        rna = getattr(args, "rna", None)
        if rna and not Path(rna).is_file():
            errors.append(f"rna: file not found ({rna!r})")
        for key, contract, sheets in (("kinopt", KINOPT, ("Alpha Values", "Beta Values")),
                                      ("tfopt", TFOPT, ("Alpha Values", "Beta Values"))):
            p = getattr(args, key, None)
            try:
                read_external_results(p, contract, sheets=sheets)
            except ExternalResultsMissing as exc:
                warnings.append(f"{key}: {exc} (a run uses alpha = 1.0 and no priors for these edges)")
            except ExternalResultsError as exc:
                errors.append(f"{key}: {exc}")
        if errors:
            return ValidationReport(False, errors, warnings)
        try:
            from phoskintime.networkmodel.fit.posterior_objective import build_run_system, live_settings

            net = build_run_system(args, {}, live_settings(args))
            counts = {**dict(nm_io.INPUT_REPORT), **(net.report or {})}
            if nm_io.LAST_DATASET is not None:  # the input rules of DATA_SCHEMA.md (S7)
                report = nm_io.LAST_DATASET.report
                counts["validation_rules"] = report.counts()
                warnings.extend(f"{f.rule} ({f.count}): {f.detail}" for f in report.errors + report.warnings)
            for what, grid in (("ms", "time_points_protein"), ("rna", "time_points_rna")):
                have = (nm_io.INPUT_REPORT.get(what) or {}).get("time_columns")
                want = len(getattr(args, grid, ()))
                if have is not None and have < want:
                    warnings.append(f"{what}: {have} time columns for a time grid of {want} points; the later "
                                    "points have no data")
        except Exception as exc:  # noqa: BLE001
            return ValidationReport(False, [f"the network cannot be built: {exc}"], warnings)
    return ValidationReport(True, [], warnings, counts)


def problem(config=None, extra_args=(), *, work_dir=None):
    """Build the estimation problem a run with this config fits, in this process and without fitting.

    The same steps as the start of ``phoskintime run``: the network and the System
    (``PosteriorObjective.build_run_system``), with the model's reactions from its mechanism file
    (``phoskintime.networkmodel.model.mechanism``; ``[networkmodel] mechanism`` or the built-in file of the model), then the loss data,
    the bounds, the start θ and the parameter names (``phoskintime.networkmodel.fit.problem.build_problem``) and the resolved prior
    (``phoskintime.networkmodel.fit.problem.fit_prior``). The result's objective (``Problem.value``, ``Problem.terms``,
    ``Problem.numpy_objective()``) is the one the fit minimises, evaluated on the run's SBML model in roadrunner
    (``phoskintime.networkmodel.sim.simulate_sbml.model_of(problem.sys)`` holds that model, with its SBML text in ``.sbml``).

    ``phoskintime.networkmodel.run.config`` reads its settings (model family, solver tolerances) from the config file named here only
    when it is first imported in the process, as for `validate_inputs`. For a finished run, rebuild its own problem
    with ``phoskintime.networkmodel.fit.problem.load_problem(run_dir)`` instead.

    Args:
        config (str | Path | None): config.toml (default: the repository's configs/config.toml). The runner starts
            in the code root (``ROOT``), so relative input paths and ``output_dir`` in it are taken from there, while
            ``mechanism`` and ``prior_file`` are taken from the config's folder first; use absolute paths in a
            project of your own (docs: Configuration reference, "How relative paths are resolved").
        extra_args (Iterable): Command-line options of the run that override the config (e.g.
            ``["--mechanism", path]``).
        work_dir (str | Path | None): Folder for the files the prior resolution writes (``priors_resolved.csv``,
            ``metadata.json``); default: a new temporary folder.

    Returns:
        phoskintime.networkmodel.fit.problem.Problem: The finalised problem (prior resolved, θ layout fixed).

    Raises:
        ValueError: If the config enables network preprocessing (the pruned network is written by a run; rebuild a
            finished run with ``load_problem`` instead).
    """
    import logging

    config = Path(config).expanduser().resolve() if config else default_config()
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(config)  # read when phoskintime.networkmodel.run.config is first imported
    from phoskintime.networkmodel.fit import problem as pm
    from phoskintime.networkmodel.fit.posterior_objective import build_run_system, live_settings

    work = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="phoskintime-problem-"))
    work.mkdir(parents=True, exist_ok=True)
    args = _runtime_args(config, extra_args, output_dir=work)
    if getattr(args, "enable_network_preprocessing", False):
        raise ValueError("api.problem does not run the network preprocessing; rebuild a finished run's problem with "
                         "phoskintime.networkmodel.fit.problem.load_problem(run_dir)")
    if getattr(args, "mechanism", ""):  # an absolute path, as the runner records it
        from phoskintime.networkmodel.model.mechanism import resolve_path

        args.mechanism = resolve_path(args.mechanism, getattr(args, "resolved_config_path", None))
    if getattr(args, "bounds_table", ""):  # an absolute path, as the run records it (model.bound_select)
        from phoskintime.networkmodel.model.mechanism import resolve_file

        args.bounds_table = resolve_file(args.bounds_table, getattr(args, "resolved_config_path", None),
                                         what="bounds_table")
    log = logging.getLogger("phoskintime.networkmodel.run.api")
    settings = live_settings(args)
    net = build_run_system(args, {}, settings, log=log)
    lambdas = {"protein": args.lambda_protein, "rna": args.lambda_rna, "phospho": args.lambda_phospho,
               "prior": args.lambda_prior}
    prob = pm.build_problem(net, settings, lambdas=lambdas, optimizer="sbmlsim least_squares", max_iter=0, tol=1e-6,
                            seed=args.seed, log=log)
    pm.fit_prior(prob, args, output_dir=work, log=log)
    return prob


def run(config=None, output_dir=None, extra_args=(), *, log=None) -> Path:
    """Run one network-model fit, as ``phoskintime run`` runs it.

    Runs ``python -m phoskintime.networkmodel.run.runner`` in a subprocess (with the repository root on ``PYTHONPATH``), so its worker
    processes and solver state stay out of the caller.

    Args:
        config (str | Path | None): config.toml (default: the repository's configs/config.toml). The runner starts
            in the code root (``ROOT``), so relative input paths and ``output_dir`` in it are taken from there, while
            ``mechanism`` and ``prior_file`` are taken from the config's folder first; use absolute paths in a
            project of your own (docs: Configuration reference, "How relative paths are resolved").
        output_dir (str | Path | None): Run folder (default: the config's ``output_dir``, else ``results``, relative
            paths taken from the repository root).
        extra_args (Iterable): Further runner options (``python -m phoskintime.networkmodel.run.runner --help``).
        log (str | Path | TextIO | None): A path or open text file for the run's console output (stdout and stderr);
            default: inherit the caller's.

    Returns:
        Path: the run folder.

    Raises:
        subprocess.CalledProcessError: the run failed.
    """
    config = Path(config).expanduser().resolve() if config else default_config()
    cmd = [sys.executable, "-m", "phoskintime.networkmodel.run.runner", "--conf", str(config), *[str(a) for a in extra_args]]
    if output_dir is not None:
        cmd += ["--output-dir", str(output_dir)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    if isinstance(log, (str, Path)):
        with open(log, "w", encoding="utf-8") as fh:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT if log else None, check=True)
    if output_dir is None:
        output_dir = load_config(config).get("output_dir") or "results"
        output_dir = Path(output_dir) if Path(output_dir).is_absolute() else ROOT / output_dir
    return Path(output_dir).resolve()


def read_results(run_dir) -> dict:
    """Read the tables of a finished run as pandas DataFrames, without writing a bundle.

    These are the run bundle's tables (``trajectories``, ``parameters``, ``metrics``, ``multistart``,
    ``profile_likelihood``, ``kinase_activity``, ...), built by `phoskintime.common.bundle.build_tables`.

    Args:
        run_dir (str | Path): The run folder.

    A run with a conditions table (issue #82) has a ``condition`` column in ``trajectories``,
    ``trajectories_dense`` and ``metrics`` (null for a run without one; in ``metrics`` also for the pooled and the
    run-level rows), and ``conditions`` lists the declared conditions as the manifest does.

    Returns:
        dict: table name -> DataFrame, plus ``missing`` (table -> reason, for missing and skipped tables) and
        ``conditions`` (the run's conditions, ``[{"id", ...}]``; empty for one implicit condition).
    """
    import json

    from phoskintime.common.bundle import build_tables

    built = build_tables(run_dir)
    meta = Path(run_dir) / "metadata.json"
    conditions = json.loads(meta.read_text(encoding="utf-8")).get("conditions") if meta.is_file() else None
    return {**built.tables, "missing": {m["artifact"]: m["reason"] for m in built.missing + built.skipped},
            "conditions": list(conditions or [])}


def simulate(model, experiments=None, *, preset: str | None = None, draws=None, out=None, **preset_options):
    """Run in-silico experiments on a fitted model, as ``phoskintime simulate run`` does (``phoskintime.networkmodel.sim``).

    Args:
        model: A run folder, run bundle, COMBINE archive, SBML file or ``phoskintime.networkmodel.sim.FittedModel``.
        experiments: ``phoskintime.networkmodel.sim.Experiment`` or a list; or give ``preset``.
        preset (str | None): A built-in experiment (``phoskintime.networkmodel.sim.preset``), with ``preset_options``
            (``target``, ``fraction``, ``times``, ``t_off``, ``tau``).
        draws: Posterior draws for bands (``phoskintime.networkmodel.sim.load_draws``) or None.
        out (str | Path | None): Also write the experiment bundle here (a folder or ``.pke.zip``).

    Returns:
        phoskintime.networkmodel.sim.Result: Trajectories (and bands).

    Raises:
        ValueError: Without experiments or a preset, or an experiment the model cannot run.
    """
    from phoskintime.networkmodel import sim

    fitted = model if isinstance(model, sim.FittedModel) else sim.load(model)
    if (experiments is None) == (preset is None):
        raise ValueError("give either experiments or a preset")
    if preset is not None:
        experiments = sim.preset(preset, fitted, **preset_options)
    result = sim.simulate(fitted, experiments, draws=draws)
    if out is not None:
        from phoskintime.networkmodel.sim.bundle import write_bundle

        write_bundle(result, out)
    return result


def bundle_path(run_dir) -> Path:
    """Return where a run writes its bundle (``<run>/<run name>.pkt.zip``).

    Args:
        run_dir (str | Path): The run folder.

    Returns:
        Path: The zipped bundle path (`phoskintime.common.bundle.default_output` with ``zip=True``).
    """
    from phoskintime.common.bundle import default_output

    return default_output(run_dir, zip=True)


def write_example(folder, **kwargs) -> Path:
    """Write a synthetic example project (`phoskintime.networkmodel.run.example.write_example_project`).

    Args:
        folder (str | Path): Folder to write the project into.
        **kwargs (Any): Passed on to `phoskintime.networkmodel.run.example.write_example_project` (``n_starts``, ``cores``).

    Returns:
        Path: The project's config.toml.
    """
    from phoskintime.networkmodel.run.example import write_example_project

    return write_example_project(folder, **kwargs)


def make_bundle(run_dir, out=None, zip: bool = False, max_input_mb: float = 50.0, *,  # noqa: A002
                portable: bool | None = None) -> Path:
    """Write a run bundle (`phoskintime.common.bundle.make_bundle`).

    Args:
        run_dir (str | Path): The run folder.
        out (str | Path | None): Bundle folder or, with ``zip``, zip file (default: `phoskintime.common.bundle.default_output`).
        zip (bool): Write ``<name>.pkt.zip`` instead of a folder.
        max_input_mb (float): Inputs up to this size (MB) are copied into the bundle; larger ones are referenced.
        portable (bool | None): Portable paths (relative to the project folder; see the ``portable_paths`` config key).
            ``None`` takes the run's own setting.

    Returns:
        Path: the bundle folder or zip; `phoskintime.common.bundle.make_bundle` raises ``BundleError`` if ``run_dir`` is not a
            finished run, no git commit is recorded, or the output exists.
    """
    from phoskintime.common.bundle import make_bundle as _make

    return _make(run_dir, out, zip=zip, max_input_mb=max_input_mb, portable=portable)


def check_bundle(path):
    """Check a run bundle (`phoskintime.common.bundle.check_bundle`).

    Args:
        path (str | Path): Bundle folder or ``.zip`` file.

    Returns:
        BundleCheck: ``ok`` with the errors and warnings found.
    """
    from phoskintime.common.bundle import check_bundle as _check

    return _check(path)
