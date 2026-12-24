"""The PhosKinTime library interface (the third way to use PhosKinTime, next to the command line and the app).

    from phoskintime.networkmodel.run import api

    conf = api.write_example("my-project")          # or your own config.toml
    report = api.validate_inputs(conf)               # what a run would read, checked without fitting
    prob = api.problem(conf)                         # the model and the objective a run fits, built here
    run_dir = api.run(conf)                          # one network-model run (a subprocess, as the CLI runs it)
    results = api.read_results(run_dir)              # the run's tables (the run bundle's tables, as DataFrames)
    check = api.check_bundle(api.bundle_path(run_dir))

Every function works on files: a config.toml and a run folder. Nothing here changes the model or its numbers.

The same module is the interface of a project kit or model registry (phoskintime-models): every function below wraps
the one the command line uses, and none of them needs ``data/``.

- mechanism files: `load_mechanism`, `check_mechanism`, `explain_mechanism`, `convert_mechanism` (format 1 -> 2),
  `parameter_table` (groups, units, tags; per parameter with a network), `presets`, `skeleton_presets`;
- models without data (``phoskintime build``): `build_model` (also ``draw_from_prior``), `read_parameter_values`,
  `model_parameters`;
- problems and fits: `validate_inputs`, `problem`, `run` (the fit), `load_problem`, `read_results`;
- simulation and experiments: `load_model`, `simulate`, `experiment_preset`, `read_experiments`,
  `write_experiments`;
- exports: `export_sbml`, `export_petab` (a run folder or a problem; one or several conditions);
- bundles: `make_bundle`, `check_bundle`, `bundle_path`, `read_bundle`, `inspect_bundle`, `parameter_provenance`,
  `bundle_contract` (schemas 1.0-1.4);
- θ of v0.7.x runs and bundles: `theta_v07_names`, `remap_theta`;
- the rest of the command line: `resolved_bounds` (``bounds show``), `compare_runs` (``compare``), `analyses` and
  `analyze` (``analyze``), `exports`, `export` and `export_standards` (``export``), `load_draws`,
  `read_experiment_bundle`, `compile_web` and `conformance` (``simulate``), `write_synthetic_bundles`
  (``bundle create --synthetic-fixtures``).

`CLI_EQUIVALENTS` maps every command of the command line to its function here, or records why it has none (``app``
serves a page, ``prep`` is the owner's preprocessing script, ``clean`` deletes caches of the checkout);
tests/test_cli_equivalence.py checks that the table is complete and that a command and its function give the same
output.
"""
from __future__ import annotations

import logging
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
__all__ = ["CLI_EQUIVALENTS", "CliEquivalent", "MechanismCheck", "ValidationReport", "analyses", "analyze",
           "build_model", "bundle_contract", "bundle_path", "check_bundle", "check_mechanism", "compare_runs",
           "compile_web", "conformance", "convert_mechanism", "convert_times", "default_config", "experiment_preset",
           "explain_mechanism", "export", "export_petab", "export_sbml", "export_standards", "exports",
           "inspect_bundle", "load_config", "load_draws", "load_mechanism", "load_model", "load_problem",
           "make_bundle", "model_parameters", "parameter_provenance", "parameter_table", "presets", "problem",
           "read_bundle", "read_experiment_bundle", "read_experiments", "read_parameter_values", "read_results",
           "remap_theta", "resolved_bounds", "run", "simulate", "skeleton_presets", "theta_v07_names",
           "validate_inputs", "write_example", "write_experiments", "write_synthetic_bundles"]

#: The folder holding the ``phoskintime`` package (the repository root in a clone): the working directory and the
#: PYTHONPATH of every subprocess a run starts. ``_code_root()``, not ``parents[n]`` of this file, so that moving
#: this module inside the package cannot change it.
ROOT = _code_root()

def default_config() -> Path:
    """PhosKinTime's own config.toml: ``configs/`` of a clone, ``share/phoskintime`` of an installed package.

    Returns:
        Path: The file (`phoskintime.config_loader.shipped_file`).
    """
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
    args, _ = parse_runtime_args(argv, export_env=False)  # this process only; the environment stays (issue #115)
    return args


def validate_inputs(config=None, extra_args=()) -> ValidationReport:
    """Check what a run with this config would read, without fitting.

    Checks that the input files exist and parse, that the KinOpt and TFOpt workbooks meet the file contract, and that
    the network can be built (the same function every run uses, ``PosteriorObjective.build_run_system``). A KinOpt/TFOpt
    workbook that is named but missing is a warning (a run uses alpha = 1.0 and no priors for those edges), one not named
    is not checked (they are optional); a workbook that breaks
    the contract is an error. Runner options are parsed with a temporary output folder. The input rules of
    DATA_SCHEMA.md are reported too: their counts under ``counts["validation_rules"]``, and every error- and
    warning-level finding as a warning line (with ``input_strictness = "strict"`` an error-level rule makes
    the network unbuildable, so the check fails).

    Args:
        config (str | Path | None): config.toml (default: the repository's configs/config.toml). Relative paths in it
            (inputs, ``output_dir``, ``mechanism``, ``prior_file``) resolve against the config file's folder (N37;
            docs: Configuration reference, "How relative paths are resolved").
        extra_args (Iterable): Command-line options of the run that override the config (e.g. ``["--kinopt", path]``).

    Returns:
        ValidationReport: ``ok`` is False if the options do not parse, a required input file is missing, a workbook
            breaks the contract, or the network cannot be built.
    """
    config = Path(config).expanduser().resolve() if config else default_config()
    from phoskintime.networkmodel.run import config as _run_config

    try:  # the config of this check, in this process only (issue #115): a missing file, removed keys and TOML errors
        _run_config.use(config)  # are reported, not raised
        import phoskintime.networkmodel.data.io as nm_io
    except Exception as exc:  # noqa: BLE001
        return ValidationReport(False, [f"{config}: {exc}"])
    from phoskintime.common.external_results import KINOPT, TFOPT, ExternalResultsError, ExternalResultsMissing, \
        bundle_contract_for, read_external_bundle, read_external_results

    errors, warnings = [], []
    with tempfile.TemporaryDirectory(prefix="phoskintime-validate-") as tmp:
        try:
            args = _runtime_args(config, extra_args, output_dir=tmp)
        except SystemExit as exc:
            return ValidationReport(False, [f"invalid options ({exc})"])
        except Exception as exc:  # noqa: BLE001
            return ValidationReport(False, [f"{config}: {exc}"])
        manifest = getattr(args, "dataset_manifest", "") or ""
        if manifest:  # the input set comes from the manifest: its files and their sha256 are what a run reads
            from phoskintime.networkmodel.data.dataset import spec_from_manifest

            try:
                spec_from_manifest(manifest, verify=True)
            except Exception as exc:  # noqa: BLE001  (InputError, a manifest that does not parse)
                errors.append(f"dataset_manifest: {exc}")
        else:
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
        if rna and not manifest and not Path(rna).is_file():
            errors.append(f"rna: file not found ({rna!r})")
        for key, contract, sheets in (("kinopt", KINOPT, ("Alpha Values", "Beta Values")),
                                      ("tfopt", TFOPT, ("Alpha Values", "Beta Values"))):
            p = getattr(args, key, None)
            if p is None or not str(p).strip():  # not named: the inputs are optional, nothing to check (P-15)
                continue
            try:
                # a run bundle (*.kinopt.zip / *.tfopt.zip) is read as the run reads it (data/io.py
                # _sheets_from_bundle): its two weight tables, each member checked against its sha256
                bundle = bundle_contract_for(p)
                if bundle is not None:
                    read_external_bundle(p, bundle, ("edge_weights", "regulator_weights"))
                else:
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
            from phoskintime.config_loader import stimulus_time_of

            stimulus = stimulus_time_of(vars(args))
            for what, grid in (("ms", "time_points_protein"), ("rna", "time_points_rna")):
                have = (nm_io.INPUT_REPORT.get(what) or {}).get("time_columns")
                times = [float(t) for t in getattr(args, grid, ())]
                want = len([t for t in times if stimulus is None or t != stimulus])  # #112: not a sample
                if have is not None and have < want:
                    warnings.append(f"{what}: {have} time columns for a time grid of {want} points; the later "
                                    "points have no data")
            firsts = {g: float(min(list(getattr(args, f"time_points_{g}", ())) or [0.0]))
                      for g in ("protein", "rna", "phospho")}
            if stimulus is None and any(t > 0 for t in firsts.values()):  # #112
                late = ", ".join(f"{g} {t:g}" for g, t in firsts.items() if t > 0)
                warnings.append(f"no sample at time 0 ({late} min) and no stimulus_time: the first sample of each "
                                "layer is its reference and the model's start, so its measured change is lost. For "
                                "fold changes against a time-matched control set [networkmodel] stimulus_time (with "
                                "observable_reference = \"control\"); baseline_time with fc_start cannot recover a "
                                "missing baseline")
        except Exception as exc:  # noqa: BLE001
            return ValidationReport(False, [f"the network cannot be built: {exc}"], warnings)
        # the problem and its prior, as a run builds them (owner decision 2026-12-22): a prior that cannot be resolved
        # for these bounds (PriorSpecError, e.g. too little mass inside them) stops the check, not the run
        try:
            from phoskintime.networkmodel.fit import problem as pm

            lambdas = {"protein": args.lambda_protein, "rna": args.lambda_rna, "phospho": args.lambda_phospho,
                       "prior": args.lambda_prior}
            log = logging.getLogger("phoskintime.networkmodel.run.api")
            prob = pm.build_problem(net, live_settings(args), lambdas=lambdas, optimizer="sbmlsim least_squares",
                                    max_iter=0, tol=1e-6, seed=args.seed, log=log)
            with tempfile.TemporaryDirectory(prefix="phoskintime-validate-") as work:
                pm.fit_prior(prob, args, output_dir=work, log=log)
            clamped = (prob.bound_record or {}).get("start_clamped") or []
            if clamped:  # owner decision 2026-12-22: moved, not refused
                counts["start_clamped"] = clamped
                warnings.append(f"start_values_clamped ({len(clamped)}): start values outside their bounds are moved "
                                "to the nearer edge, e.g. " + ", ".join(
                                    f"{c['parameter']} {c['old']:g} -> {c['new']:g}" for c in clamped[:5]))
        except Exception as exc:  # noqa: BLE001
            return ValidationReport(False, [f"the problem or its prior cannot be built: {exc}"], warnings, counts)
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
        config (str | Path | None): config.toml (default: the repository's configs/config.toml). Relative paths in it
            (inputs, ``output_dir``, ``mechanism``, ``prior_file``) resolve against the config file's folder (N37;
            docs: Configuration reference, "How relative paths are resolved").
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
    from phoskintime.networkmodel.run import config as _run_config

    _run_config.use(config)  # in this process only (issue #115); the problem's System keeps it (``run_config``)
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
        from phoskintime.networkmodel.run.runner import apply_declared_policy

        apply_declared_policy(args)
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
        config (str | Path | None): config.toml (default: the repository's configs/config.toml). Relative paths in it
            (inputs, ``output_dir``, ``mechanism``, ``prior_file``) resolve against the config file's folder (N37;
            docs: Configuration reference, "How relative paths are resolved").
        output_dir (str | Path | None): Run folder (default: the config's ``output_dir``, else ``results``; a
            relative path in the config is relative to the config file's folder, one passed here to the working
            directory).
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
    if output_dir is not None:  # the caller's working directory, not the subprocess's (ROOT)
        output_dir = Path(output_dir).expanduser().resolve()
        cmd += ["--output-dir", str(output_dir)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    if isinstance(log, (str, Path)):
        with open(log, "w", encoding="utf-8") as fh:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT if log else None, check=True)
    if output_dir is None:
        from phoskintime.config_loader import _resolve_config_relative

        # N37: a relative output_dir is relative to the config file's folder, as the runner reads it
        output_dir = _resolve_config_relative(load_config(config).get("output_dir") or "results", config.parent)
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


# ---- mechanism files --------------------------------------------------------------------------------------------------
@dataclass
class MechanismCheck:
    """Result of `check_mechanism` (the findings of ``phoskintime mechanism check``).

    Attributes:
        ok (bool): True if the file loads as a run would load it (warnings and notes do not change this).
        mechanism (phoskintime.networkmodel.model.mechanism.Mechanism | None): The loaded mechanism, or None.
        findings (list): Every finding (``phoskintime.networkmodel.model.explain.Finding``: ``level``, ``where``
            as ``file:line``, ``message``, ``fix``), an error first when the file does not load.
    """

    ok: bool
    mechanism: object = None
    findings: list = field(default_factory=list)

    @property
    def errors(self) -> list:
        """The findings of level ``error``.

        Returns:
            list: The error findings, in order.
        """
        return [f for f in self.findings if f.level == "error"]

    @property
    def warnings(self) -> list:
        """The findings of level ``warning`` (``phoskintime mechanism check --strict`` fails on these).

        Returns:
            list: The warning findings, in order.
        """
        return [f for f in self.findings if f.level == "warning"]


def load_mechanism(path):
    """Load and validate a mechanism file, as a run loads it (`phoskintime.networkmodel.model.mechanism.load`).

    Args:
        path (str | Path): A ``phoskintime-mechanism/2`` file (``models/*.toml``, ``models/examples/*.toml`` or your
            own).

    Returns:
        phoskintime.networkmodel.model.mechanism.Mechanism: The mechanism (reactions, forms, parameter groups,
            inputs, observables, ...).

    Raises:
        phoskintime.networkmodel.model.mechanism.MechanismError: An invalid file; the message starts with
            ``file:line:`` when the entry is found. A format-1 file is refused (convert it with
            `convert_mechanism`).

    Example:
        >>> from phoskintime.networkmodel.run import api
        >>> api.load_mechanism(api.presets()["distributive"]).family
        'distributive'
    """
    from phoskintime.networkmodel.model.mechanism import load

    return load(path)


def check_mechanism(path) -> MechanismCheck:
    """Check a mechanism file as ``phoskintime mechanism check`` does (`phoskintime.networkmodel.model.explain.check`).

    The file is loaded as a run would load it; the warnings a run would log later are added (parameter groups no
    rate law reads, groups the file derives or holds). Nothing raises: an invalid file gives ``ok`` False and the
    error as the first finding.

    Args:
        path (str | Path): The mechanism file.

    Returns:
        MechanismCheck: ``ok``, the mechanism (or None) and the findings.
    """
    from phoskintime.networkmodel.model.explain import check

    mech, found = check(path)
    return MechanismCheck(ok=mech is not None, mechanism=mech, findings=list(found))


def explain_mechanism(path) -> str:
    """Describe a mechanism file in words, as ``phoskintime mechanism explain`` does
    (`phoskintime.networkmodel.model.explain.explain`).

    Args:
        path (str | Path): The mechanism file.

    Returns:
        str: The states of a protein, the reactions and rate laws, the parameters with bounds and the source of their
            values, the layers and observables, the inputs and the experimental conditions.

    Raises:
        phoskintime.networkmodel.model.mechanism.MechanismError: The file does not load.
    """
    from phoskintime.networkmodel.model.explain import explain

    return explain(path)


def convert_mechanism(src, out=None, *, overwrite: bool = False) -> Path:
    """Rewrite a ``phoskintime-mechanism/1`` file as format 2, as ``phoskintime mechanism convert`` does
    (`phoskintime.networkmodel.model.mechanism.convert`; comments kept, ``[forms]`` and, if absent, the
    ``[[parameters]]`` of the file's family added; the result is loaded).

    Args:
        src (str | Path): The format-1 file.
        out (str | Path | None): Where to write; default ``src`` itself (then ``overwrite`` must be True).
        overwrite (bool): Replace an existing file.

    Returns:
        Path: The written format-2 file.

    Raises:
        phoskintime.networkmodel.model.mechanism.MechanismError: ``src`` is not a format-1 file, its family is
            unknown, or ``out`` exists without ``overwrite``.
    """
    from phoskintime.networkmodel.model.mechanism import convert

    return convert(src, out, overwrite=overwrite)


def convert_times(src, times, out=None, *, overwrite: bool = False) -> Path:
    """Convert a time-series file with positional time columns (x1, x2, ..., the layout up to v0.7.2) into one whose
    time columns are named by their time, as ``phoskintime convert-times`` does (KNOWN_ISSUES N37;
    `phoskintime.networkmodel.data.time_columns.convert_file`). Values and other columns are copied as written.

    Args:
        src (str | Path): The old MS or RNA file.
        times (Sequence[float]): The time of each x column, in order, in the unit the config's ``time_unit`` declares.
        out (str | Path | None): The new file; default ``<stem>_times<suffix>`` next to ``src``.
        overwrite (bool): Replace an existing ``out``.

    Returns:
        Path: The written file.

    Raises:
        phoskintime.networkmodel.data.time_columns.InputError: The times do not fit the file's x columns.
        FileExistsError: ``out`` exists without ``overwrite``.
    """
    from phoskintime.networkmodel.data.time_columns import convert_file

    return convert_file(src, times, out, overwrite=overwrite)


def presets() -> dict:
    """The shipped model families, which are presets of the mechanism-file format (``models/<family>.toml``).

    Returns:
        dict: family name -> mechanism file (``distributive``, ``sequential``, ``combinatorial``, ``saturation``),
            in the order of their v0.7.x model codes.
    """
    from phoskintime.networkmodel.model.mechanism import MODEL_CODES, MODELS_DIR

    return {family: MODELS_DIR / f"{family}.toml" for family in sorted(MODEL_CODES, key=MODEL_CODES.get)}


def skeleton_presets() -> dict:
    """The skeleton presets a mechanism file can name with ``skeleton = "<name>"`` (``models/skeletons/<name>.toml``).

    Returns:
        dict: preset name -> file (``mrna_protein``: transcription, mRNA decay, translation and protein decay with
            the groups ``A_i``, ``B_i``, ``C_i``, ``D_i``).
    """
    from phoskintime.networkmodel.model import mechanism as M

    return {name: M.skeletons_dir() / f"{name}.toml" for name in M.skeleton_presets()}


def _edge_frame(edges, columns, what: str):
    """``edges`` (a DataFrame, a CSV path or None) as a DataFrame with ``columns`` (``alpha`` 1.0 when absent)."""
    import pandas as pd

    if edges is None:
        return None
    df = pd.read_csv(edges) if isinstance(edges, (str, Path)) else pd.DataFrame(edges).copy()
    if "alpha" in columns and "alpha" not in df:
        df["alpha"] = 1.0
    missing = [c for c in columns if c not in df]
    if missing:
        raise ValueError(f"{what}: missing column(s) {missing}; needs {list(columns)}")
    return df


def parameter_table(mechanism, kinase_edges=None, tf_edges=None):
    """The parameter table of a mechanism: its groups in θ order, or with a network one row per parameter.

    Without edges, one row per group (`phoskintime.networkmodel.model.parameter_table.ParameterTable.of`). With the
    kinase edges (and, optionally, the TF edges), one row per parameter of that network, in θ order, with its name
    (``group[entity]``) and SBML id. Groups per edge (λ option 4, ``[[edges]] weights = "dirichlet"``) have their
    entities only once a run sets up the edge set, so they have no per-parameter rows here.

    Args:
        mechanism (str | Path | Mechanism): A mechanism file or a loaded mechanism.
        kinase_edges (str | Path | pandas.DataFrame | None): ``protein``, ``psite``, ``kinase`` (``alpha`` optional).
        tf_edges (str | Path | pandas.DataFrame | None): ``tf``, ``target`` (``alpha`` optional).

    Returns:
        pandas.DataFrame: Per group: ``group``, ``per`` (protein, site, kinase, global, edge), ``sbml`` (the rate-law
            symbol), ``unit``, ``tags`` (comma-separated), ``label``, ``where`` (kinase/tf/no_kinase restriction),
            ``parameterisation`` ("" = the run's), ``interval`` (logit). With edges, also ``parameter``,
            ``protein``, ``psite``, ``kinase`` and ``sbml_id``, one row per parameter.

    Raises:
        phoskintime.networkmodel.model.mechanism.MechanismError: The file does not load.
        ValueError: An edge table lacks a column.

    Example:
        >>> from phoskintime.networkmodel.run import api
        >>> list(api.parameter_table(api.presets()["distributive"])["group"])
        ['A_i', 'B_i', 'C_i', 'D_i', 'E_i', 'c_k', 'tf_scale', 'Dp_i', 'k_basal']
    """
    import pandas as pd

    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    mech = mechanism if isinstance(mechanism, M.Mechanism) else M.load(mechanism)
    table = ParameterTable.of(mech)

    def group_row(g):
        return {"group": g.id, "per": g.per, "sbml": g.sbml, "unit": g.unit, "tags": ",".join(g.tags),
                "label": g.label, "where": g.where, "parameterisation": g.parameterisation,
                "interval": tuple(g.interval)}

    if kinase_edges is None:
        return pd.DataFrame([group_row(g) for g in table.groups])
    _default_model_config()
    from phoskintime.networkmodel.model.network import Index

    df_kin = _edge_frame(kinase_edges, ("protein", "psite", "kinase", "alpha"), "kinase edges")
    df_tf = _edge_frame(tf_edges, ("tf", "target", "alpha"), "TF edges")
    idx = Index(df_kin, tf_interactions=df_tf, forms=mech.forms)
    ids = table.sbml_ids(idx)
    rows = []
    for g in table.groups:
        for name in table.names_of(g, idx):
            e = table.entity(name)
            rows.append({"parameter": name, **group_row(g), "protein": e["protein"], "psite": e["psite"],
                         "kinase": e["kinase"], "sbml_id": ids.get(name)})
    return pd.DataFrame(rows)


# ---- models without data ----------------------------------------------------------------------------------------------
def read_parameter_values(path) -> tuple:
    """Read a parameter-values TOML file, the ``--parameters`` file of ``phoskintime build``
    (`phoskintime.networkmodel.model.unfitted.read_parameters`).

    Args:
        path (str | Path): ``[values]`` group = number | list | {entity = value}; ``[provenance]`` group = label |
            list | {entity = label}, or one top-level ``provenance = "<label>"`` for every group.

    Returns:
        tuple: ``(values, provenance)``, two dicts keyed by parameter group, as `build_model` takes them.
    """
    from phoskintime.networkmodel.model.unfitted import read_parameters

    return read_parameters(path)


def build_model(mechanism, kinase_edges, tf_edges=None, *, parameters: dict, provenance: dict,
                kinase_source: str = "user", tf_source: str = "user", initial_state: str = "model_defaults",
                draw_from_prior: bool = False, seed: int | None = None, priors=None, time_points=None, out=None):
    """Build a model without data, as ``phoskintime build`` does (`phoskintime.networkmodel.model.unfitted.build`).

    Mechanism file + network + parameter values -> the model's System and its SBML model; no measurements and no
    KinOpt/TFOpt workbooks are read. The mechanism must prescribe its kinase drive (``[[inputs]] id =
    "kinase_drive"`` of kind ``expr``, ``table`` or ``pchip``).

    Args:
        mechanism (str | Path | Mechanism): The mechanism file (or a loaded mechanism).
        kinase_edges (str | Path | pandas.DataFrame): ``protein``, ``psite``, ``kinase``, ``alpha``.
        tf_edges (str | Path | pandas.DataFrame | None): ``tf``, ``target``, ``alpha`` (optional ``sign``).
        parameters (dict): group -> number | list in entity order | {entity: value}. With ``draw_from_prior`` the
            groups left out are drawn.
        provenance (dict): group -> label (``from_tool``, ``from_run``, ``literature``, ``estimate``,
            ``placeholder``), per group, per entity, or a table with ``label`` and its fields (``reference``, ...).
        kinase_source (str): Where the kinase edge weights come from: ``literature``, ``uniform`` or ``user``.
        tf_source (str): The same for the TF edges.
        initial_state (str): ``model_defaults`` (mRNA and the unmodified form 1, other forms 0.01) or
            ``steady_state`` (the rest point under the input's first value).
        draw_from_prior (bool): Draw every group without a value from its prior, truncated to its bounds without
            data (``phoskintime build --draw-from-prior``); their provenance is ``prior_draw``.
        seed (int | None): The seed of the draw (required with ``draw_from_prior``, recorded in the manifest).
        priors (str | Path | None): The priors file of the shipped groups for the draw (default
            ``configs/priors_lognormal.toml``); a file's own groups use the mechanism file's prior.
        time_points (dict | None): The planned observation grids ``protein``, ``rna``, ``phospho`` (minutes) that set
            the rate bounds of the draw; default: the selected config's ``[networkmodel.timepoints]`` (PhosKinTime's
            own config.toml has none, so a draw without a config of its own needs them).
        out (str | Path | None): If given, also write the model there (``Unfitted.write``: ``model.xml``,
            ``parameters.tsv``, ``parameter_provenance.csv``, ``manifest.json`` and the files `make_bundle` reads).

    Returns:
        phoskintime.networkmodel.model.unfitted.Unfitted: The model (``sys``, ``plan``, ``parameters``,
            ``provenance``, ``manifest``); ``model.write(folder)`` writes it.

    Raises:
        ValueError: ``seed``, ``priors`` or ``time_points`` without ``draw_from_prior``, or ``draw_from_prior``
            without ``seed``.
        phoskintime.networkmodel.model.unfitted.UnfittedError: A missing input, edge weight, parameter value or
            provenance, a drive that reads data, or edge weights the file fits (λ option 4).
        phoskintime.networkmodel.model.mechanism.MechanismError: The mechanism file does not load.
        phoskintime.networkmodel.fit.priors.PriorSpecError: An invalid priors file for the draw.
    """
    from phoskintime.networkmodel.model import unfitted as U

    if draw_from_prior and seed is None:
        raise ValueError("draw_from_prior needs a seed (the draw is recorded with its seed)")
    if not draw_from_prior and (seed is not None or priors is not None or time_points is not None):
        raise ValueError("seed, priors and time_points are options of draw_from_prior")
    _default_model_config()
    model = U.build(mechanism, kinase_edges, tf_edges, parameters=parameters, provenance=provenance,
                    kinase_source=kinase_source, tf_source=tf_source, initial_state=initial_state,
                    draw=U.Draw(seed=int(seed), priors=priors, time_points=time_points) if draw_from_prior else None)
    if out is not None:
        model.write(out)
    return model


def _default_model_config() -> None:
    """As ``phoskintime build``: without a config.toml set or in the working folder, the model layer reads
    PhosKinTime's own config.toml (none of its data or fit settings are used by a model without data); selected in
    this process only, without touching the environment (issue #115)."""
    from phoskintime.config_loader import find_config
    from phoskintime.networkmodel.run import config as _run_config

    if _run_config.selected() is None and not os.environ.get(_run_config.CONFIG_ENV_VAR) and find_config(Path()) is None:
        _run_config.use(default_config())


def model_parameters(model):
    """The parameters of a model without data, one row each (`phoskintime.networkmodel.model.unfitted.parameter_rows`).

    Args:
        model (phoskintime.networkmodel.model.unfitted.Unfitted): A model from `build_model`.

    Returns:
        pandas.DataFrame: ``parameter``, ``group``, ``per``, ``protein``, ``psite``, ``kinase``, ``sbml_id``,
            ``unit``, ``value``, ``provenance`` (the table written as ``parameters.tsv``).
    """
    from phoskintime.networkmodel.model.unfitted import parameter_rows

    return parameter_rows(model)


# ---- problems, fitted models and experiments --------------------------------------------------------------------------
def load_problem(run_dir):
    """Rebuild the estimation problem of a finished run from its model specification
    (`phoskintime.networkmodel.fit.problem.load_problem`; the rebuilt objective at θ̂ is checked against the fit's).

    Args:
        run_dir (str | Path): The run folder (with ``model_spec/``).

    Returns:
        phoskintime.networkmodel.fit.problem.Problem: The problem, with ``theta_hat`` once the fit has finished.

    Raises:
        phoskintime.networkmodel.fit.problem.ModelSpecError: The run has no usable model specification.
    """
    from phoskintime.networkmodel.fit.problem import load_problem as _load

    return _load(run_dir)


def load_model(source):
    """Load a model for simulation (`phoskintime.networkmodel.sim.load`).

    Args:
        source (str | Path): A run folder, a run bundle (folder or ``.pkt.zip``), a COMBINE archive, an SBML file,
            or the folder of a model without data (`build_model`).

    Returns:
        phoskintime.networkmodel.sim.FittedModel: The model (its SBML, genes, kinases, parameters).

    Raises:
        phoskintime.networkmodel.sim.model.ModelError: The source holds no model.
    """
    from phoskintime.networkmodel import sim

    return sim.load(source)


def experiment_preset(name: str, model, **options) -> list:
    """A built-in in-silico experiment (`phoskintime.networkmodel.sim.preset`).

    Args:
        name (str): ``timecourse``, ``d5`` (every kinase inhibited to 50 %, every gene's transcription halved),
            ``knockout``, ``inhibit``, ``knockdown``, ``dose_response`` or ``pulse``.
        model (str | Path | FittedModel): The model (`load_model` is applied to a path).
        **options: ``target``, ``fraction``, ``times``, ``t_off``, ``tau``.

    Returns:
        list[phoskintime.networkmodel.sim.Experiment]: The experiments, for `simulate`.

    Raises:
        phoskintime.networkmodel.sim.experiments.SpecError: Unknown preset or a missing target.
    """
    from phoskintime.networkmodel import sim

    fitted = model if isinstance(model, sim.FittedModel) else sim.load(model)
    return sim.preset(name, fitted, **options)


def read_experiments(path) -> list:
    """Read an experiment specification file (``phoskintime.experiment/1``; `phoskintime.networkmodel.sim.read_spec`).

    Args:
        path (str | Path): The JSON file.

    Returns:
        list[phoskintime.networkmodel.sim.Experiment]: The experiments.
    """
    from phoskintime.networkmodel import sim

    return sim.read_spec(path)


def write_experiments(experiments, path) -> Path:
    """Write experiments as a specification file (`phoskintime.networkmodel.sim.write_spec`).

    Args:
        experiments (Experiment | list): The experiments.
        path (str | Path): The JSON file.

    Returns:
        Path: The written file.
    """
    from phoskintime.networkmodel import sim

    return sim.write_spec(experiments, path)


# ---- exports ------------------------------------------------------------------------------------------------------------
def _is_problem(source) -> bool:
    return hasattr(source, "numpy_objective") and hasattr(source, "theta_start")


def _problem_settings(problem) -> dict:
    """The effective settings an export of an in-process problem reads (as the run records them)."""
    return {**dict(problem.settings), "baseline_times": dict(problem.sys.baseline_times)}


#: the configs `open_run_config` selected for a run (a config the caller selected is never replaced)
_OPENED_RUN_CONFIGS: set = set()


def open_run_config(run):
    """Select the config a finished run was made with, so it can be read again in a fresh process (P-21).

    The run's own config is the ``--conf`` of its ``command.txt`` (`phoskintime.networkmodel.analysis.run_config`,
    as ``phoskintime analyze`` uses it). It is selected in this process (``run.config.use``) unless the caller chose
    one: ``$PHOSKINTIME_NETWORKMODEL_CONFIG`` is set, or a config is selected that this function did not select for
    an earlier run. Nothing is written to the environment.

    Args:
        run (str | Path): The run folder.

    Returns:
        RunConfig | None: The config selected now, or None (the caller's choice stands, or the run names no config).
    """
    from phoskintime.networkmodel.analysis import run_config as _of_run
    from phoskintime.networkmodel.run import config as _run_config

    if os.environ.get(_run_config.CONFIG_ENV_VAR):
        return None
    cur = _run_config.selected()
    if cur is not None and cur.path not in _OPENED_RUN_CONFIGS:
        return None
    conf = _of_run(run)
    if conf is None:
        return None
    if cur is not None and Path(cur.path).resolve() == conf.resolve():
        return cur
    _OPENED_RUN_CONFIGS.add(str(conf))
    return _run_config.use(str(conf))


def export_sbml(source, out, *, theta=None, overwrite: bool = False) -> Path:
    """Write the SBML Level 3 model of a finished run or of a problem.

    A run folder is exported as ``phoskintime export sbml`` does (`phoskintime.networkmodel.exchange.sbml.main`:
    rebuilt from its model specification at θ̂, checked against the reaction plan, written to
    ``<out>/networkmodel_reactions.xml`` with its manifest and reaction graph). A problem (`problem`,
    `load_problem`) is written at ``theta`` to ``<out>/model.xml`` as the run's fitted model is
    (`phoskintime.networkmodel.exchange.sbml.plan_at` and ``sbml_model.write_sbml``, validated by libsbml).

    Args:
        source (str | Path | Problem): A finished run folder, or a problem.
        out (str | Path): The output folder (created).
        theta (array-like | None): A problem only: the raw θ (default: ``theta_hat`` if set, else
            ``theta_start``).
        overwrite (bool): Replace an existing model file.

    Returns:
        Path: The SBML file.

    Raises:
        FileExistsError: The model file exists without ``overwrite``.
        ValueError: The written model has SBML errors (a problem), or ``theta`` given with a run folder.
        SystemExit: The run folder's export fails (as the command line).
    """
    import numpy as np

    out = Path(out)
    if not _is_problem(source):
        if theta is not None:
            raise ValueError("theta is for a problem; a run folder is exported at its θ̂")
        xml = out / "networkmodel_reactions.xml"
        if xml.exists() and not overwrite:
            raise FileExistsError(f"{xml} exists; pass overwrite=True")
        from phoskintime.networkmodel.exchange import sbml

        open_run_config(source)
        sbml.main(["--run", str(source), "--out", str(out), *(["--overwrite"] if overwrite else [])])
        return xml
    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime.networkmodel.exchange.sbml import plan_at, write_form_table

    xml = out / "model.xml"
    if xml.exists() and not overwrite:
        raise FileExistsError(f"{xml} exists; pass overwrite=True")
    if theta is None:
        theta = source.theta_hat if source.theta_hat is not None else source.theta_start
    plan, start, _ = plan_at(source, np.asarray(theta, dtype=float), _problem_settings(source))
    out.mkdir(parents=True, exist_ok=True)
    result = sm.write_sbml(plan, start, xml)
    if result["errors"]:
        raise ValueError(f"{xml}: {result['errors']} SBML errors")
    write_form_table(plan, out)  # generated forms only (bundle schema 1.4)
    return xml


def export_petab(source, out, *, theta=None, overwrite: bool = False, log_parameters: bool = False) -> dict:
    """Write the PEtab v1 problem of a finished run or of a problem, with one or several conditions.

    A run folder is exported as ``phoskintime export petab`` does (`phoskintime.networkmodel.exchange.petab.export`,
    at θ̂). A problem (`problem`, `load_problem`) is exported at ``theta``
    (`phoskintime.networkmodel.exchange.petab.export_problem`); a problem with several experimental conditions is
    written as one PEtab condition each (`phoskintime.networkmodel.exchange.petab_conditions.export_conditions`).
    Both check the written observables against PhosKinTime's predictions and raise if they differ.

    Args:
        source (str | Path | Problem): A finished run folder, or a problem.
        out (str | Path): The output folder (created).
        theta (array-like | None): A problem only: the raw θ, the parameter table's nominal values (default:
            ``theta_hat`` if set, else ``theta_start``).
        overwrite (bool): Replace an existing ``problem.yaml``.
        log_parameters (bool): A problem only: estimate ln θ instead of θ for every log-scale parameter (as the
            sbmlsim fit exports it).

    Returns:
        dict: The content of ``phoskintime_reference.json``: the objective at θ term by term, the settings, the
            self-check; with several conditions also ``per_condition``.

    Raises:
        FileExistsError: ``problem.yaml`` exists without ``overwrite``.
        ValueError: ``theta`` or ``log_parameters`` given with a run folder.
        SystemExit: A setting the export refuses, or a failed self-check
            (`phoskintime.networkmodel.exchange.petab_conditions.ConditionExportError` with several conditions).
    """
    import numpy as np

    out = Path(out)
    if (out / "problem.yaml").exists() and not overwrite:
        raise FileExistsError(f"{out / 'problem.yaml'} exists; pass overwrite=True")
    from phoskintime.networkmodel.exchange import petab

    if not _is_problem(source):
        if theta is not None or log_parameters:
            raise ValueError("theta and log_parameters are for a problem; a run folder is exported at its θ̂")
        open_run_config(source)
        return petab.export(Path(source), out, overwrite=True)
    if theta is None:
        theta = source.theta_hat if source.theta_hat is not None else source.theta_start
    return petab.export_problem(source, np.asarray(theta, dtype=float), out, eff=_problem_settings(source),
                                label="phoskintime.networkmodel.run.api", log_parameters=log_parameters)


# ---- bundles ------------------------------------------------------------------------------------------------------------
def bundle_contract(version: str | None = None) -> dict:
    """The bundle contract of a schema version (`phoskintime.common.bundle.load_contract`).

    ``make_bundle`` writes schema 1.3, or 1.4 for a model with generated forms or State series; ``check_bundle``
    checks 1.0 to 1.4.

    Args:
        version (str | None): ``"1.0"`` ... ``"1.4"``; default the schema ``make_bundle`` writes for a model of
            the shipped form sets (1.3).

    Returns:
        dict: The contract: ``tables`` (columns, dtypes, nullability), ``arrays``, ``dtypes``, ``rules`` and
            ``manifest_schema``.

    Raises:
        FileNotFoundError: Unknown version.
    """
    from phoskintime.common.bundle.contract import BUNDLE_SCHEMA, load_contract

    return load_contract(version or BUNDLE_SCHEMA)


def read_bundle(path) -> dict:
    """Read a run bundle (folder or ``.pkt.zip``): its manifest, tables and arrays.

    Args:
        path (str | Path): The bundle.

    Returns:
        dict: ``manifest`` (dict), ``schema`` (its ``bundle_schema``), ``tables`` (name -> pandas.DataFrame, e.g.
            ``parameters``, ``trajectories``, ``parameter_provenance``) and ``arrays`` (name -> numpy array).

    Raises:
        FileNotFoundError: No ``manifest.json``: not a run bundle.
    """
    import io
    import json

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from phoskintime.common.bundle.contract import BundleSource

    src = BundleSource(path)
    manifest = json.loads(src.read("manifest.json"))
    tables, arrays = {}, {}
    for f in manifest.get("files", []):
        if f.get("kind") == "table":
            # no pyarrow thread pool on in-memory reads (as check_bundle: pyarrow 24.0.0 aborts at exit otherwise)
            tables[f["table"]] = pq.read_table(pa.BufferReader(src.read(f["path"])), use_threads=False).to_pandas()
        elif f.get("kind") == "array":
            arrays[f["array"]["name"]] = np.load(io.BytesIO(src.read(f["path"])), allow_pickle=False)
    return {"manifest": manifest, "schema": manifest.get("bundle_schema"), "tables": tables, "arrays": arrays}


def inspect_bundle(path) -> dict:
    """Summarise a run bundle, as ``phoskintime bundle inspect`` prints it.

    Args:
        path (str | Path): The bundle (folder or ``.pkt.zip``).

    Returns:
        dict: ``bundle_id``, ``schema``, ``created_utc``, ``producer`` (version, commit), ``model``, ``workflows``,
            ``fitted``, ``observations``, ``value_provenance`` (counts per label, or None), ``tables`` (name ->
            rows), ``arrays`` (name -> shape), ``missing``, ``skipped`` and ``warnings``.

    Raises:
        FileNotFoundError: No ``manifest.json``: not a run bundle.
    """
    import json

    from phoskintime.common.bundle.contract import BundleSource

    m = json.loads(BundleSource(path).read("manifest.json"))
    files = m.get("files", [])
    return {"bundle_id": m.get("bundle_id"), "schema": m.get("bundle_schema"), "created_utc": m.get("created_utc"),
            "producer": m.get("producer", {}), "model": m.get("model", {}), "workflows": m.get("workflows", []),
            "fitted": m.get("fitted", True), "observations": m.get("observations"),
            "value_provenance": m.get("value_provenance"),
            "tables": {f["table"]: f.get("rows") for f in files if f.get("kind") == "table"},
            "arrays": {f["array"]["name"]: f["array"].get("shape") for f in files if f.get("kind") == "array"},
            "missing": m.get("missing", []), "skipped": m.get("skipped", []), "warnings": m.get("warnings", [])}


def parameter_provenance(source):
    """Where every parameter value comes from: the table ``parameter_provenance`` (bundle schema 1.3 and later).

    Args:
        source (str | Path): A run bundle (folder or ``.pkt.zip``), or a run folder or model folder with
            ``parameter_provenance.csv`` (written by `build_model` and by runs since the table exists).

    Returns:
        pandas.DataFrame: One row per parameter: ``parameter``, ``provenance`` (``fitted``, ``from_tool``,
            ``from_run``, ``literature``, ``estimate``, ``placeholder``, ``prior_draw``, ``derived``) and the
            label's fields (``reference``, ``seed``, ``draw_index``, ``prior``, ...).

    Raises:
        FileNotFoundError: The source has no provenance record (a bundle that declares the table missing, or a
            folder without ``parameter_provenance.csv``).
    """
    import pandas as pd

    p = Path(source)
    if p.is_dir():  # a run or model folder holds the csv; a bundle folder holds the table (tables/*.parquet)
        for rel in ("parameter_provenance.csv", "tables/parameter_provenance.csv"):
            if (p / rel).is_file():
                return pd.read_csv(p / rel, dtype=str, keep_default_na=False)
        if not (p / "tables").is_dir():
            raise FileNotFoundError(f"{p}: no parameter_provenance.csv")
    tables = read_bundle(p)["tables"]
    if "parameter_provenance" not in tables:
        raise FileNotFoundError(f"{p}: the bundle has no table parameter_provenance (see its manifest's missing)")
    return tables["parameter_provenance"]


# ---- θ of v0.7.x runs and bundles -----------------------------------------------------------------------------------------
def theta_v07_names(proteins, sites, kinases, *, lambdas=()) -> list:
    """The parameter names of a v0.7.x θ, in its order (`phoskintime.networkmodel.model.theta_v07.names`).

    v0.7.x had eight groups in a fixed order (``A_i``, ``B_i``, ``C_i``, ``D_i``, ``E_i``, ``c_k``, ``tf_scale``,
    ``Dp_i``, then the fitted λ); today θ is ordered by the model's parameter table. Use these names for a θ saved
    without them (every v0.7.x run also recorded them in ``model_spec/spec.json``).

    Args:
        proteins (Sequence[str]): The network's proteins, in index order.
        sites (Sequence[Sequence[str]]): Each protein's sites, in index order.
        kinases (Sequence[str]): The network's kinases, in index order.
        lambdas (Iterable[str]): The fitted λ groups the run had (``lambda_kin``, ``lambda_tf``).

    Returns:
        list[str]: ``A_i[P]`` ... ``Dp_i[P_S]``, then the λ.

    Raises:
        phoskintime.networkmodel.model.theta_v07.ThetaMapError: A λ group that v0.7.x did not have.

    Example:
        >>> from phoskintime.networkmodel.run import api
        >>> api.theta_v07_names(["A"], [["S_1"]], ["K1"])
        ['A_i[A]', 'B_i[A]', 'C_i[A]', 'D_i[A]', 'E_i[A]', 'c_k[K1]', 'tf_scale', 'Dp_i[A_S_1]']
    """
    from phoskintime.networkmodel.model.theta_v07 import names

    return names(proteins, sites, kinases, lambdas=lambdas)


def remap_theta(theta, old_names, new_names, *, fill=None):
    """Move an old θ (or a stack of them, one per row) to the order of ``new_names``, by name
    (`phoskintime.networkmodel.model.theta_v07.remap`).

    Args:
        theta (array-like): One θ of length ``len(old_names)``, or rows of that length (multistart solutions).
        old_names (Sequence[str]): The names of the old θ, in its order (`theta_v07_names` or the run's spec).
        new_names (Sequence[str]): Today's names, in θ order (``Problem.parameter_names``).
        fill (float | array-like | None): Values of new names the old θ lacks (an array: one per new name); None:
            a missing name is an error.

    Returns:
        phoskintime.networkmodel.model.theta_v07.Mapped: ``theta`` in the new order, ``dropped`` (old names the
            new model does not have, such as T3's ``tf_scale``) and ``missing`` (new names filled with ``fill``).

    Raises:
        phoskintime.networkmodel.model.theta_v07.ThetaMapError: Lengths that do not match, repeated names, or a
            missing name without ``fill``.
    """
    from phoskintime.networkmodel.model.theta_v07 import remap

    return remap(theta, old_names, new_names, fill=fill)


# ---- the rest of the command line -------------------------------------------------------------------------------------
def resolved_bounds(config=None, extra_args=(), *, mechanism=None, bounds_table=None, changed: bool = False):
    """The resolved bounds of every parameter of a run's problem, without fitting, as ``phoskintime bounds show``
    prints them.

    The problem is built as `problem` builds it (in a temporary folder); its ``bound_rows`` are the bound rules of
    the mechanism file, its ``[[bounds]]`` entries and the run's ``bounds_table``, resolved.

    Args:
        config (str | Path | None): The run's config.toml (default: the repository's configs/config.toml).
        extra_args (Iterable): Further runner options, as for `problem`.
        mechanism (str | Path | None): Mechanism file (overrides the config's; ``--mechanism``).
        bounds_table (str | Path | None): Bounds table (overrides the config's; ``--bounds-table``).
        changed (bool): Only the parameters ``[[bounds]]`` or the table change (``--changed``): the rows whose
            ``level`` is not ``rule``.

    Returns:
        pandas.DataFrame: ``parameter``, ``lower``, ``upper``, ``fixed`` (the held value, NaN if free), ``level``,
            ``source``, ``reason``, in θ order. The command line prints ``fixed`` with ``:g`` and "" for NaN.

    Raises:
        phoskintime.networkmodel.model.bound_select.BoundSelectError: An invalid bounds table or ``[[bounds]]``.
        ValueError: As `problem` (a config with network preprocessing).
    """
    import pandas as pd

    extra = [*(["--mechanism", str(mechanism)] if mechanism else []),
             *(["--bounds-table", str(bounds_table)] if bounds_table else [])]
    with tempfile.TemporaryDirectory(prefix="phoskintime-bounds-") as work:
        prob = problem(config, [*[str(a) for a in extra_args], *extra], work_dir=work)
    rows = [r for r in prob.bound_rows if not changed or r["level"] != "rule"]
    df = pd.DataFrame(rows, columns=["parameter", "lower", "upper", "fixed", "level", "source", "reason"])
    df["fixed"] = pd.to_numeric(df["fixed"], errors="coerce")
    return df


def compare_runs(runs):
    """AIC, AICc and BIC of finished runs on the same data, as ``phoskintime compare`` prints them
    (`phoskintime.networkmodel.analysis.compare.compare`).

    Args:
        runs (Iterable[str | Path]): Finished run folders, each fitted with ``observation_model =
            "log_fc_gaussian"`` (their ``model_spec/``).

    Returns:
        pandas.DataFrame: One row per run, sorted by AIC: ``n``, ``k``, ``nll``, the criteria, ``dAIC``, ``dBIC``
            and ``akaike_weight``.

    Raises:
        phoskintime.networkmodel.analysis.compare.CompareError: A run without the likelihood record, or runs on
            different data.
    """
    from phoskintime.networkmodel.analysis.compare import compare

    return compare([Path(r) for r in runs])


def write_synthetic_bundles(out=None) -> list:
    """Write the run bundles of a small synthetic run (no data, no fit; the fixtures phoskintime-vis tests with), as
    ``phoskintime bundle create --synthetic-fixtures`` does (`phoskintime.common.bundle.synthetic.write_synthetic_fixtures`).

    Args:
        out (str | Path | None): The folder (default ``bundle_fixtures``).

    Returns:
        list[Path]: ``network.pkt``, ``network.pkt.zip`` and ``network_multicondition.pkt``, each checked with
            `check_bundle` by the command line.
    """
    from phoskintime.common.bundle.synthetic import write_synthetic_fixtures

    return list(write_synthetic_fixtures(Path(out) if out is not None else Path("bundle_fixtures")))


def analyses() -> dict:
    """The post-run analyses, as ``phoskintime analyze --list`` lists them
    (`phoskintime.networkmodel.analysis.ANALYSES`).

    Returns:
        dict: name -> one-line description.
    """
    from phoskintime.networkmodel.analysis import ANALYSES

    return {name: desc for name, (_, desc) in ANALYSES.items()}


def analyze(name: str, args=(), **kwargs) -> int:
    """Run a post-run analysis with its command-line options, as ``phoskintime analyze <name> <options>`` does
    (`phoskintime.networkmodel.analysis.run_analysis`: ``python -m <module>`` in a subprocess, with the repository
    root on ``PYTHONPATH``).

    Args:
        name (str): A name of `analyses` (``summary``, ``profiles``, ``design``, ``insights``, ...).
        args (Iterable): The analysis's options (``phoskintime analyze <name> --help``).
        **kwargs: ``cwd`` (default: the current folder) and further ``subprocess.run`` options (e.g. ``stdout``).

    Returns:
        int: The analysis's exit code.

    Raises:
        KeyError: An unknown analysis.
    """
    from phoskintime.networkmodel.analysis import run_analysis

    return run_analysis(name, [str(a) for a in args], **kwargs)


def exports() -> dict:
    """The exports of a finished run, as ``phoskintime export --list`` lists them
    (`phoskintime.networkmodel.exchange.EXPORTS`).

    Returns:
        dict: name -> one-line description (``sbml``, ``petab``, ``standards``, ``webapp``).
    """
    from phoskintime.networkmodel.exchange import EXPORTS

    return {name: desc for name, (_, desc) in EXPORTS.items()}


def export(name: str, args=(), **kwargs) -> int:
    """Run an export with its command-line options, as ``phoskintime export <name> <options>`` does
    (`phoskintime.networkmodel.exchange.run_export`, a subprocess). `export_sbml`, `export_petab` and
    `export_standards` are the same exports as functions that return their result; ``webapp`` has only this form.

    Args:
        name (str): A name of `exports`.
        args (Iterable): The export's options (``phoskintime export <name> --help``).
        **kwargs: ``cwd`` and further ``subprocess.run`` options.

    Returns:
        int: The export's exit code.

    Raises:
        KeyError: An unknown export.
    """
    from phoskintime.networkmodel.exchange import run_export

    return run_export(name, [str(a) for a in args], **kwargs)


def export_standards(run_dir, out, *, sensitivity: str = "morris", sensitivity_n: int = 16, petab: bool = True,
                     overwrite: bool = False, uniprot: bool = True, gene_ontology: bool = True) -> dict:
    """Write the COMBINE archive of a finished run (SBML, equations, SBGN, CellML, sbmlsim and SED-ML experiments,
    sensitivity, PEtab), as ``phoskintime export standards`` does (`phoskintime.networkmodel.exchange.standards.export`).

    Args:
        run_dir (str | Path): The run folder.
        out (str | Path): The output folder.
        sensitivity (str): ``morris``, ``sobol`` or ``none``.
        sensitivity_n (int): Morris trajectories, or the Sobol base sample (a power of two).
        petab (bool): Include the PEtab problem (with the measurements); ``--no-petab`` is False.
        overwrite (bool): Replace an existing archive.
        uniprot (bool): Look the proteins' UniProt accessions up (network access); ``--no-uniprot`` is False.
        gene_ontology (bool): Check the GO terms against the Gene Ontology (network access).

    Returns:
        dict: ``archive`` (its path), ``ok`` and ``checks`` (per check, with ``ok``).

    Raises:
        SystemExit: The archive exists without ``overwrite``.
    """
    from phoskintime.networkmodel.exchange.standards import export as _export

    open_run_config(run_dir)

    return _export(Path(run_dir), Path(out), sensitivity=sensitivity, sensitivity_n=sensitivity_n, petab=petab,
                   overwrite=overwrite, uniprot=uniprot, gene_ontology=gene_ontology)


def load_draws(run_dir, source: str = "laplace", *, n: int = 200, seed: int = 0, protein: str | None = None):
    """Posterior draws of a run for the bands of `simulate`, as ``phoskintime simulate run --draws`` reads them
    (`phoskintime.networkmodel.sim.load_draws`).

    Args:
        run_dir (str | Path): The run folder.
        source (str): ``laplace`` (``posterior/posterior_samples.csv``) or ``mcmc``.
        n (int): Draws picked without replacement (``--n-draws``).
        seed (int): Seed of the pick.
        protein (str | None): ``mcmc``: the protein job (default: the network job).

    Returns:
        pandas.DataFrame: One row per draw, one column per SBML parameter.

    Raises:
        phoskintime.networkmodel.sim.experiments.SpecError: The run has no such draws.
    """
    from phoskintime.networkmodel import sim

    return sim.load_draws(run_dir, source, n=n, seed=seed, protein=protein)


def read_experiment_bundle(path) -> dict:
    """Read and check an experiment bundle (``.pke`` folder or ``.pke.zip``), as ``phoskintime simulate show`` does
    (`phoskintime.networkmodel.sim.bundle.read_bundle`).

    Args:
        path (str | Path): The experiment bundle.

    Returns:
        dict: ``manifest``, ``experiments``, ``results`` (DataFrame), ``bands`` and ``model``. The command line prints
            the manifest's ``format``, ``created_utc``, ``lineage``, ``engine``, ``draws`` and ``scenarios``.

    Raises:
        phoskintime.networkmodel.sim.bundle.ExperimentBundleError: Wrong format, a missing file or a changed one.
    """
    from phoskintime.networkmodel.sim.bundle import read_bundle as _read

    return _read(path)


def compile_web(model, out, *, check: bool = False) -> dict:
    """Compile a model for the browser engine (WebAssembly), as ``phoskintime simulate web`` does
    (`phoskintime.networkmodel.sim.web.compile_web`).

    Args:
        model (str | Path | FittedModel): A run folder, bundle, COMBINE archive, SBML file or loaded model.
        out (str | Path): The output folder.
        check (bool): Also run the go/no-go check (size, speed and agreement; needs Node.js) and write
            ``go_no_go.json`` (``--check``).

    Returns:
        dict: ``out`` (the folder) and ``go_no_go`` (the check's report, or None without ``check``).

    Raises:
        phoskintime.networkmodel.sim.web.WebError: The browser engine cannot compile the model.
    """
    import json

    from phoskintime.networkmodel.sim.web import compile_web as _compile, go_no_go

    folder = _compile(model, out)
    report = None
    if check:
        report = go_no_go(model)
        (folder / "go_no_go.json").write_text(json.dumps(report, indent=2) + "\n")
    return {"out": folder, "go_no_go": report}


def conformance(runtimes=("roadrunner", "sbmlsim", "browser")):
    """Check that every runtime reproduces the golden trajectories, as ``phoskintime simulate conformance`` does
    (`phoskintime.networkmodel.sim.conformance.run`).

    Args:
        runtimes (Iterable[str]): ``roadrunner``, ``sbmlsim`` and ``browser`` (the browser engine needs Node.js;
            without it its rows are skipped, ``ok`` None).

    Returns:
        pandas.DataFrame: One row per runtime, model and scenario: ``max_rel_diff``, ``ok`` and ``note``. The command
            line exits 1 if a row has ``ok`` False.
    """
    from phoskintime.networkmodel.sim.conformance import run as _run

    return _run(runtimes=tuple(runtimes))


@dataclass(frozen=True)
class CliEquivalent:
    """The library function of one command of the command line, or why it has none (`CLI_EQUIVALENTS`).

    Attributes:
        function (str | None): The name of the function in this module.
        reason (str): Why there is no function (``function`` None), or how the function differs from the command.
    """

    function: str | None
    reason: str = ""


#: Every command of the ``phoskintime`` command line, visible or hidden, with its function here or the reason it has
#: none. A key is the command as typed after ``phoskintime``; ``analyze``, ``export`` and ``simulate`` pass their
#: arguments on, so each of their analyses, formats and subcommands has an entry of its own.
#: tests/test_cli_equivalence.py fails when a command of the typer app, of ``ANALYSES``, ``EXPORTS`` or of
#: ``phoskintime simulate`` is missing here, and compares the outputs of a command and its function.
CLI_EQUIVALENTS: dict = {
    "example": CliEquivalent("write_example"),
    "validate": CliEquivalent("validate_inputs", "the command prints the report's warnings, errors and ok/INVALID"),
    "run": CliEquivalent("run"),
    "networkmodel": CliEquivalent("run", "networkmodel is the former, hidden name of run"),
    "build": CliEquivalent("build_model"),
    "mechanism check": CliEquivalent("check_mechanism"),
    "mechanism explain": CliEquivalent("explain_mechanism"),
    "mechanism convert": CliEquivalent("convert_mechanism"),
    "convert-times": CliEquivalent("convert_times", "--grid takes the times from a list of the config's "
                                                    "[networkmodel.timepoints]"),
    "bounds show": CliEquivalent("resolved_bounds"),
    "compare": CliEquivalent("compare_runs"),
    "study init": CliEquivalent(None, "the study folders' own package: phoskintime.study.init(path, network=...) "
                                      "writes the folder and returns its config.toml"),
    "study map": CliEquivalent(None, "the study folders' own package: phoskintime.study.map_ids(path) runs ptmweave "
                                     "map and returns the counts the command prints"),
    "study check": CliEquivalent(None, "the study folders' own package: phoskintime.study.check(path) returns the "
                                       "report the command prints (study record, validation)"),
    "study run": CliEquivalent(None, "the study folders' own package: phoskintime.study.run(path) writes the inputs "
                                     "and calls run; it returns the run folder"),
    "bundle create": CliEquivalent("make_bundle", "--synthetic-fixtures is write_synthetic_bundles"),
    "bundle verify": CliEquivalent("check_bundle"),
    "bundle inspect": CliEquivalent("inspect_bundle", "the command prints the summary; the function returns it"),
    "analyze": CliEquivalent("analyses", "analyze --list"),
    "analyze summary": CliEquivalent("analyze"),
    "analyze profiles": CliEquivalent("analyze"),
    "analyze design": CliEquivalent("analyze"),
    "analyze insights": CliEquivalent("analyze"),
    "analyze temporal": CliEquivalent("analyze"),
    "analyze ensemble": CliEquivalent("analyze"),
    "analyze kinopt-ensemble": CliEquivalent("analyze"),
    "analyze counts": CliEquivalent("analyze"),
    "analyze similarity": CliEquivalent("analyze"),
    "analyze kinopt-tables": CliEquivalent("analyze"),
    "analyze subnetworks": CliEquivalent("analyze"),
    "analyze accumulators": CliEquivalent("analyze"),
    "export": CliEquivalent("exports", "export --list"),
    "export sbml": CliEquivalent("export_sbml"),
    "export petab": CliEquivalent("export_petab"),
    "export standards": CliEquivalent("export_standards"),
    "export webapp": CliEquivalent("export", "the web app export is a command only: export('webapp', [...])"),
    "simulate run": CliEquivalent("simulate", "--draws is load_draws, --write-spec is write_experiments"),
    "simulate show": CliEquivalent("read_experiment_bundle"),
    "simulate web": CliEquivalent("compile_web"),
    "simulate conformance": CliEquivalent("conformance"),
    "app": CliEquivalent(None, "starts a local web server (127.0.0.1) and a browser and serves until stopped: a "
                               "program, not a function. What it shows is here: load_model and simulate (the "
                               "Explorer's experiments), export('webapp', ...) (the web app)."),
    "clean": CliEquivalent(None, "deletes Python and Numba caches and build artifacts of the repository checkout "
                                 "(developer housekeeping, not part of a model's workflow); "
                                 "phoskintime.config.cli.clean_targets(root) lists what it would remove."),
}
