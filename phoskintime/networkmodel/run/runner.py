#! usr/bin/python

"""Run the command-line networkmodel workflow: load data, build topology, optimize parameters, write outputs.

Entry point: ``main`` (``pixi run networkmodel``). ``parse_runtime_args`` reads ``--conf`` first, loads that config
(``load_networkmodel_config``) and builds the full parser from its values (``build_parser``);
``initialize_run_contract`` creates the result directory and its provenance files. ``main`` then builds the network
and System (``PosteriorObjective.build_run_system``), the bounds and the prior (``phoskintime.networkmodel.fit.problem``), fits the run's
PEtab problem in sbmlsim (``phoskintime.networkmodel.fit.fit_sbmlsim``; optional empirical-Bayes pooling around it), runs the optional
profile likelihoods (``profiles_sbmlsim``), Laplace posterior (``posterior_sbmlsim``) and sensitivity analysis, and
exports the picked solution; every trajectory comes from the run's SBML model (``phoskintime.networkmodel.sim.simulate_sbml``). The networkmodel runtime
modules are imported only after the config is selected (``_import_runtime_dependencies``); importing this module runs
no workflow.
"""

import os

if __name__ == "__main__":  # a run's own process (python -m ...runner), before numpy loads; a library import of this
    from phoskintime.common.workers import THREAD_VARS  # module leaves the caller's environment alone (issue #115)

    for _var in THREAD_VARS:
        os.environ.setdefault(_var, "1")


import argparse
import atexit
import json
import logging
import sys
import multiprocessing as mp
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

from sbmlsim.progress import activity as _activity


def _shipped_config() -> Path:
    """configs/config.toml of a clone, share/phoskintime/config.toml of an installed package."""
    from phoskintime.config_loader import shipped_file

    return shipped_file("config.toml")


DEFAULT_CONFIG_PATH = _shipped_config()
NETWORKMODEL_CONFIG_ENV = "PHOSKINTIME_NETWORKMODEL_CONFIG"

logger = logging.getLogger(__name__)
global problem


@atexit.register
def _close_log_handlers():
    """Flush and close every handler of the root logger (registered with atexit); errors are ignored."""
    lg = logging.getLogger()
    for h in list(lg.handlers):
        try:
            h.flush()
            h.close()
        except Exception:
            pass


def _jsonable_runtime(value: Any) -> Any:
    """Convert runtime configuration values to JSON/YAML-safe primitives."""
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _jsonable_runtime(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable_runtime(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable_runtime(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def _as_bool(value: Any) -> bool:
    """A bool as is; a string is True for 1/true/yes/y/on (case-insensitive); anything else by ``bool()``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _default_config_path() -> Path:
    """The repository's configs/config.toml (``DEFAULT_CONFIG_PATH``)."""
    return DEFAULT_CONFIG_PATH


def parse_config_path(argv: list[str] | None = None) -> Path | None:
    """Parse only --conf so selected config is known before defaults are resolved.

    Args:
        argv (list[str] | None): Command-line arguments; None reads ``sys.argv``.

    Returns:
        Path | None: The ``--conf`` path (user-expanded), or None when not given.
    """
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--conf", default=None)
    known, _ = pre_parser.parse_known_args(argv)
    return Path(known.conf).expanduser() if known.conf else None


def _resolve_config_path(conf_path: Path | None) -> Path:
    """The absolute config path: ``conf_path``, or the default config when None."""
    return (conf_path or _default_config_path()).expanduser().resolve()


def load_networkmodel_config(conf_path: Path | None, *, export_env: bool = True):
    """Load the selected networkmodel config and make it the current one (`phoskintime.networkmodel.run.config`).

    A run (``export_env`` True, the runner's own process) also sets ``PHOSKINTIME_NETWORKMODEL_CONFIG``, so the
    processes it starts read the same file. The library (`phoskintime.networkmodel.run.api`, ``export_env`` False)
    selects the config in this process only and leaves the environment as it was (issue #115).

    Args:
        conf_path (Path | None): The selected config file; None uses the default config.toml.
        export_env (bool): Also set the environment variable (a process PhosKinTime owns).

    Returns:
        The config object of ``phoskintime.config_loader.load_config_toml``.
    """
    from phoskintime.networkmodel.run import config as _run_config

    resolved = _resolve_config_path(conf_path)
    if export_env:
        os.environ[NETWORKMODEL_CONFIG_ENV] = str(resolved)
    return _run_config.use(resolved).cfg


def _model_code(model: Any) -> int:
    """Model code of a model name or code (``model.families.model_code``: distributive 0, sequential/successive 1,
    combinatorial 2, saturation/saturating 4); an unknown name or code raises ValueError."""
    from phoskintime.networkmodel.model.families import model_code

    return model_code(model)


def _config_defaults(config: Any, resolved_config_path: Path, supplied_conf_path: Path | None) -> dict[str, Any]:
    """The parser defaults and config-only settings taken from the loaded config (plus config-path provenance)."""
    from phoskintime.config_loader import project_info as _project_info
    from phoskintime.networkmodel.model.mechanism import MODEL_CODES as _FAMILIES

    default_path = _default_config_path().resolve()
    return {
        "conf": str(supplied_conf_path) if supplied_conf_path is not None else None,
        "resolved_config_path": str(resolved_config_path),
        "config_source": "custom" if supplied_conf_path is not None and resolved_config_path != default_path else "default",
        "kinase_net": config.kinase_net,
        "tf_net": config.tf_net,
        "ms": config.ms_data,
        "rna": config.rna_data,
        "kinopt": config.kinopt_results,
        "tfopt": config.tfopt_results,
        "output_dir": config.results_dir,
        "cores": config.cores,
        "seed": config.seed,
        "lambda_prior": config.regularization_lambda,
        "parameterisation": getattr(config, "parameterisation", "softplus"),
        "initial_condition_policy": getattr(config, "initial_condition_policy", "data"),
        "steady_state_tol": getattr(config, "steady_state_tol", 1e-8),
        **dict(getattr(config, "options", {}) or {}),  # phoskintime.networkmodel.run.options registry (validated by the loader)
        "prior_file": getattr(config, "prior_file", ""),
        "lambda_protein": config.regularization_protein,
        "lambda_rna": config.regularization_rna,
        "lambda_phospho": config.regularization_phospho,
        "normalize_fc_steady": _as_bool(config.normalize_fc_steady),
        "sensitivity": _as_bool(config.sensitivity_analysis),
        **_project_info(),  # name, version, citation, DOI, URLs: from the package and CITATION.cff (no config keys)
        "available_models": tuple(_FAMILIES),
        "model": getattr(config, "model", "combinatorial"),
        "model_code": _model_code(getattr(config, "model", "distributive")),
        "time_points_protein": config.time_points_prot,
        "time_points_rna": config.time_points_rna,
        "time_points_phospho": config.time_points_phospho,
        "sensitivity_metric": getattr(config, "sensitivity_metric", "total_signal"),
        "n_starts": int(getattr(config, "n_starts", 1)),
        "profile_likelihood": _as_bool(getattr(config, "profile_likelihood", False)),
        "profile_indices": str(getattr(config, "profile_indices", "")),
        # [networkmodel.posterior] and [networkmodel.posterior.mcmc] (phoskintime.networkmodel.run.sections)
        "posterior": dict((getattr(config, "sections", {}) or {}).get("posterior") or {}),
        "mcmc": dict((getattr(config, "sections", {}) or {}).get("mcmc") or {}),
        "posterior_method": str(((getattr(config, "sections", {}) or {}).get("posterior") or {}).get("method", "none")),
        "enable_hyperedge_preprocessing": _as_bool(getattr(config, "enable_hyperedge_preprocessing", False)),
        "hyperedge_preprocessing_output_subdir": str(
            getattr(config, "hyperedge_preprocessing_output_subdir", "network_preprocessing")),
        "hyperedge_discovery_threshold": float(getattr(config, "hyperedge_discovery_threshold", 0.0)),
        "hyperedge_pruning_threshold": float(getattr(config, "hyperedge_pruning_threshold", 0.0)),
        "hyperedge_motif_detection": _as_bool(getattr(config, "hyperedge_motif_detection", True)),
        "hyperedge_sparse_tensor_export": _as_bool(getattr(config, "hyperedge_sparse_tensor_export", True)),
        "hyperedge_identifiability_preprocessing": _as_bool(
            getattr(config, "hyperedge_identifiability_preprocessing", True)),
        "hyperedge_max_triplets": getattr(config, "hyperedge_max_triplets", None),
        "hyperedge_batch_size": int(getattr(config, "hyperedge_batch_size", 65536)),
        "hyperedge_plot_generation": _as_bool(getattr(config, "hyperedge_plot_generation", True)),
        "hyperedge_csv_export": _as_bool(getattr(config, "hyperedge_csv_export", True)),
        "raw_config": config,
    }


def build_parser(config_defaults: dict[str, Any]) -> argparse.ArgumentParser:
    """Build the full parser after config-backed defaults are known.

    Includes one flag per registered run option (``phoskintime.networkmodel.run.options.add_arguments``).

    Args:
        config_defaults (dict[str, Any]): Defaults from the selected config.

    Returns:
        argparse.ArgumentParser: The parser.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", default=config_defaults["conf"],
                        help="Path to TOML config used for networkmodel defaults.")
    parser.add_argument("--kinase-net", default=config_defaults["kinase_net"])
    parser.add_argument("--tf-net", default=config_defaults["tf_net"])
    parser.add_argument("--ms", default=config_defaults["ms"])
    parser.add_argument("--rna", default=config_defaults["rna"])
    parser.add_argument("--kinopt", default=config_defaults["kinopt"])
    parser.add_argument("--tfopt", default=config_defaults["tfopt"])
    parser.add_argument("--output-dir", "--outdir", dest="output_dir", default=config_defaults["output_dir"])
    parser.add_argument("--cores", type=int, default=config_defaults["cores"])
    parser.add_argument("--seed", type=int, default=config_defaults["seed"])
    parser.add_argument("--lambda-prior", type=float, default=config_defaults["lambda_prior"])
    parser.add_argument("--parameterisation", choices=["softplus", "log"],
                        default=config_defaults.get("parameterisation", "softplus"),
                        help="Optimizer coordinate of the positive parameters: softplus (default) or log (T1.1).")
    parser.add_argument("--initial-condition-policy",
                        choices=["per_layer", "data", "steady_state_all", "model_defaults"],
                        default=config_defaults.get("initial_condition_policy", DEFAULT_INITIAL_CONDITION_POLICY),
                        help="Initial state: per_layer (default: a layer measured at the first time starts there, "
                             "the others at their steady state; N18), data (the first measurement of each layer), "
                             "steady_state_all (every state at rest under the pre-stimulus drive, T1.2) or "
                             "model_defaults.")
    parser.add_argument("--steady-state-tol", type=float,
                        default=config_defaults.get("steady_state_tol", 1e-8),
                        help="Accepted max |dy/dt| of the steady state (steady_state_all).")
    from phoskintime.networkmodel.run.options import add_arguments as _add_option_arguments

    _add_option_arguments(parser, config_defaults)  # every registered run option (phoskintime.networkmodel.run.options)
    parser.add_argument("--prior-file", default=config_defaults.get("prior_file", ""),
                        help="Priors file (PRIOR-A, phoskintime/networkmodel/fit/priors.py); relative paths are resolved against the "
                             "config file's folder. Default: priors_lognormal.toml (PRIOR-B).")
    parser.add_argument("--lambda-protein", type=float, default=config_defaults["lambda_protein"])
    parser.add_argument("--lambda-rna", type=float, default=config_defaults["lambda_rna"])
    parser.add_argument("--lambda-phospho", type=float, default=config_defaults["lambda_phospho"])
    parser.add_argument("--normalize-fc-steady", action="store_true", default=config_defaults["normalize_fc_steady"])
    parser.add_argument("--posterior-method", choices=["none", "laplace", "mcmc"],
                        default=config_defaults.get("posterior_method", "none"),
                        help="Posterior after the fit ([networkmodel.posterior] method): none | laplace (sbmlsim) | "
                             "mcmc (zeus, from the Laplace posterior; [networkmodel.posterior.mcmc]).")
    parser.set_defaults(posterior=dict(config_defaults.get("posterior") or {}),
                        mcmc=dict(config_defaults.get("mcmc") or {}))
    parser.add_argument("--sensitivity", action="store_true", help="Run a sensitivity analysis after optimization.",
                        default=config_defaults["sensitivity"])
    parser.add_argument("--enable-network-preprocessing", "--enable-hyperedge-preprocessing",
                        dest="enable_network_preprocessing", action="store_true",
                        default=config_defaults["enable_hyperedge_preprocessing"],
                        help="Enable optional hyperedge/network preprocessing (numpy) before model construction.")
    parser.add_argument("--network-preprocessing-output-subdir",
                        default=config_defaults["hyperedge_preprocessing_output_subdir"],
                        help="Output subdirectory for optional network preprocessing tables and plots.")
    parser.add_argument("--network-preprocessing-discovery-threshold", type=float,
                        default=config_defaults["hyperedge_discovery_threshold"],
                        help="Minimum hyperedge discovery score considered by preprocessing.")
    parser.add_argument("--network-preprocessing-min-score", "--network-preprocessing-pruning-threshold",
                        dest="network_preprocessing_min_score", type=float,
                        default=config_defaults["hyperedge_pruning_threshold"],
                        help="Minimum hyperedge score retained when network preprocessing is enabled.")
    parser.add_argument("--network-preprocessing-min-support", type=int, default=1,
                        help="Minimum duplicate/source support retained when network preprocessing is enabled.")
    parser.add_argument("--network-preprocessing-max-triplets", type=int,
                        default=config_defaults["hyperedge_max_triplets"],
                        help="Optional maximum retained triplet count when network preprocessing is enabled.")
    parser.add_argument("--network-preprocessing-batch-size", type=int, default=config_defaults["hyperedge_batch_size"],
                        help="Batch size for optional preprocessing kernels.")
    parser.add_argument("--disable-network-preprocessing-motifs", dest="network_preprocessing_enable_motifs",
                        action="store_false", default=config_defaults["hyperedge_motif_detection"],
                        help="Disable motif detection in optional network preprocessing.")
    parser.add_argument("--disable-network-preprocessing-identifiability",
                        dest="network_preprocessing_enable_identifiability",
                        action="store_false", default=config_defaults["hyperedge_identifiability_preprocessing"],
                        help="Disable identifiability preprocessing diagnostics.")
    parser.add_argument("--disable-network-preprocessing-sparse-export",
                        dest="network_preprocessing_export_sparse_tensor",
                        action="store_false", default=config_defaults["hyperedge_sparse_tensor_export"],
                        help="Disable sparse tensor CSV/NPZ export.")
    parser.add_argument("--disable-network-preprocessing-plots", dest="network_preprocessing_generate_plots",
                        action="store_false", default=config_defaults["hyperedge_plot_generation"],
                        help="Disable preprocessing plot generation.")
    parser.add_argument("--disable-network-preprocessing-csv", dest="network_preprocessing_export_csv",
                        action="store_false", default=config_defaults["hyperedge_csv_export"],
                        help="Disable preprocessing CSV/JSON export.")
    parser.add_argument("--network-preprocessing-prune-missing-observations", action="store_true", default=False,
                        help="Prune triplets missing phosphosite or kinase observation support when preprocessing is enabled.")
    parser.add_argument("--network-preprocessing-keep-self-loops", action="store_true", default=False,
                        help="Keep kinase self-loop triplets during optional network preprocessing.")
    parser.add_argument("--export-time-resolved", action="store_true", default=False,
                        help="Also write <output-dir>/time_resolved/: every model quantity at the knot times and on a "
                             "continuous grid (phoskintime.networkmodel.sim.time_resolved; off by default).")
    parser.add_argument("--export-fluxes", action="store_true", default=False,
                        help="With --export-time-resolved: also write the per-transition fluxes.")
    parser.add_argument("--no-bundle", dest="bundle", action="store_false", default=True,
                        help="Do not write the run bundle <run>/<run name>.pkt.zip at the end of the run "
                             "(phoskintime-vis reads it; write it later with `phoskintime bundle create <run>`).")
    return parser


def resolve_runtime_config(args: argparse.Namespace, config_defaults: dict[str, Any]) -> argparse.Namespace:
    """Attach selected-config metadata and config-only defaults to parsed args.

    Args:
        args (argparse.Namespace): The parsed arguments (modified in place).
        config_defaults (dict[str, Any]): Defaults from the selected config; keys absent from ``args`` are set.

    Returns:
        argparse.Namespace: ``args``.
    """
    for key, value in config_defaults.items():
        if key not in vars(args):
            setattr(args, key, value)
    # initial state from the data unless initial_condition_policy is "model_defaults" (the fixed default state; the
    # former key use_initial_condition_from_data = false)
    args.use_initial_condition_from_data = str(getattr(args, "initial_condition_policy", "data")) != "model_defaults"
    if hasattr(args, "cores") and int(args.cores) <= 0:  # 0: scaled to the machine
        from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import resolve_cores

        args.cores = resolve_cores(None)
    return args


def parse_runtime_args(argv: list[str] | None = None, *,
                       export_env: bool = True) -> tuple[argparse.Namespace, dict[str, Any]]:
    """Parse --conf first, load that config, then parse all args with selected defaults.

    Args:
        argv (list[str] | None): Command-line arguments; None reads ``sys.argv``.
        export_env (bool): Also set ``PHOSKINTIME_NETWORKMODEL_CONFIG`` (`load_networkmodel_config`); the library
            passes False.

    Returns:
        tuple[argparse.Namespace, dict[str, Any]]: The arguments (with the config-only defaults attached) and the
        config defaults.
    """
    supplied_conf_path = parse_config_path(argv)
    resolved_config_path = _resolve_config_path(supplied_conf_path)
    config = load_networkmodel_config(supplied_conf_path, export_env=export_env)
    defaults = _config_defaults(config, resolved_config_path, supplied_conf_path)
    parser = build_parser(defaults)
    args = parser.parse_args(argv)
    args = resolve_runtime_config(args, defaults)
    args.initial_condition_policy_explicit = _policy_explicit(argv, resolved_config_path)
    return args, defaults


#: initial_condition_policy when the run does not choose one (KNOWN_ISSUES N18)
DEFAULT_INITIAL_CONDITION_POLICY = "per_layer"


def apply_declared_policy(args, log=None) -> None:
    """Round 4: a mechanism file's ``[mechanism] initial_condition_policy`` (the start its formulas need) is used when
    the run leaves the policy at its default; a run that sets the policy keeps its own. Changes ``args`` in place."""
    from phoskintime.networkmodel.model.mechanism import declared_policy

    declared = declared_policy(getattr(args, "mechanism", "") or None)
    if declared and not getattr(args, "initial_condition_policy_explicit", True) \
            and declared != args.initial_condition_policy:
        (log or logger).info("[Model] initial_condition_policy %s, declared by the mechanism file %s (the run leaves "
                             "the policy at its default, %s)", declared, args.mechanism, args.initial_condition_policy)
        args.initial_condition_policy = declared
        args.initial_condition_policy_source = "mechanism file"
        args.use_initial_condition_from_data = declared != "model_defaults"


def _policy_explicit(argv, config_path) -> bool:
    """Whether the run chooses initial_condition_policy itself: on the command line, or in its config with a value
    other than the default (the shipped config.toml writes the default, per_layer, out; that is not a choice)."""
    import tomllib

    words = list(sys.argv[1:] if argv is None else argv)
    if any(str(w).startswith("--initial-condition-policy") for w in words):
        return True
    try:
        with open(config_path, "rb") as fh:
            value = (tomllib.load(fh).get("networkmodel") or {}).get("initial_condition_policy")
    except (OSError, TypeError, ValueError):
        return False
    return value is not None and value != DEFAULT_INITIAL_CONDITION_POLICY


def config_provenance(config_path) -> dict | None:
    """The ``[provenance]`` table of a config file, as written, or None when it has none.

    The table is the study's own record (a study key, its source and URL, the sha256 of the fetched records, a licence,
    an attribution: whatever the author puts there). PhosKinTime does not interpret it; it is copied unchanged into
    metadata.json and from there into the bundle manifest (``provenance``).

    Args:
        config_path (str | Path | None): The run's config.toml.

    Returns:
        dict | None: The table, or None (no file, no table, or a ``provenance`` key that is not a table).
    """
    import tomllib

    try:
        with open(config_path, "rb") as fh:
            table = tomllib.load(fh).get("provenance")
    except (OSError, TypeError, tomllib.TOMLDecodeError):
        return None
    return table if isinstance(table, dict) else None


def declared_conditions(path) -> list | None:
    """The conditions table of a run as manifest entries: ``[{"id", "stimulus", "perturbation", "dose",
    "description", ...}]`` in the table's order (empty cells left out), or None without a table.

    Args:
        path (str | Path | None): The ``conditions`` option.

    Returns:
        list | None: The entries.
    """
    import pandas as pd

    if not path or not Path(path).is_file():
        return None
    out = []
    for row in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"):
        entry = {"id": str(row.pop("condition", "")).strip()}
        entry.update({str(k): str(v).strip() for k, v in row.items() if str(v).strip()})
        if "dose" in entry:
            try:
                entry["dose"] = float(entry["dose"])
            except ValueError:
                pass
        out.append(entry)
    return out


def _runtime_metadata_extra(args: argparse.Namespace) -> dict[str, Any]:
    """Config provenance, effective inputs and requested settings of the run for metadata.json."""
    study = config_provenance(getattr(args, "resolved_config_path", None))
    declared = declared_conditions(getattr(args, "conditions", ""))
    return {
        **({"provenance": study} if study is not None else {}),
        **({"conditions": declared} if declared else {}),
        "supplied_config_path": args.conf,
        "resolved_config_path": args.resolved_config_path,
        "config_source": args.config_source,
        "effective_inputs": {
            "kinase_net": args.kinase_net,
            "tf_net": args.tf_net,
            "ms": args.ms,
            "rna": args.rna,
            "kinopt": args.kinopt,
            "tfopt": args.tfopt,
        },
        "effective_settings": {
            "output_dir": args.output_dir,
            "cores": args.cores,
            "seed": args.seed,
            "lambda_prior": args.lambda_prior,
            "lambda_protein": args.lambda_protein,
            "lambda_rna": args.lambda_rna,
            "lambda_phospho": args.lambda_phospho,
            "normalize_fc_steady": args.normalize_fc_steady,
            "use_initial_condition_from_data": args.use_initial_condition_from_data,
            "sensitivity": args.sensitivity,
            "model": args.model,
            "model_code": args.model_code,
            "time_points_protein": args.time_points_protein,
            "time_points_rna": args.time_points_rna,
            "time_points_phospho": args.time_points_phospho,
            "stimulus": _stimulus_record(args),
            "n_starts": args.n_starts,
            "fit_engine": str(getattr(args, "fit_engine", "sbmlsim")),
            "optimizer": ENGINE_TEXT[str(getattr(args, "fit_engine", "sbmlsim"))]["algorithm"],
            "profile_likelihood": args.profile_likelihood,
            "posterior": {**dict(getattr(args, "posterior", {}) or {}), "method": args.posterior_method},
            "mcmc": dict(getattr(args, "mcmc", {}) or {}),
            "enable_hyperedge_preprocessing": args.enable_network_preprocessing,
            "hyperedge_preprocessing_output_subdir": args.network_preprocessing_output_subdir,
            "hyperedge_discovery_threshold": args.network_preprocessing_discovery_threshold,
            "hyperedge_pruning_threshold": args.network_preprocessing_min_score,
            "hyperedge_motif_detection": args.network_preprocessing_enable_motifs,
            "hyperedge_sparse_tensor_export": args.network_preprocessing_export_sparse_tensor,
            "hyperedge_identifiability_preprocessing": args.network_preprocessing_enable_identifiability,
            "hyperedge_max_triplets": args.network_preprocessing_max_triplets,
            "hyperedge_batch_size": args.network_preprocessing_batch_size,
            "hyperedge_plot_generation": args.network_preprocessing_generate_plots,
            "hyperedge_csv_export": args.network_preprocessing_export_csv,
        },
    }


def _record_effective_settings(args, custom_bounds, slices, xl, xu, weight_cfg) -> None:
    """Write the settings this run actually uses into ``metadata.json["effective_settings"]`` (META).

    These are the values in force in the code path, not the requested config values (those are in
    config_resolved.yaml).
    """

    import numpy as np

    from phoskintime.common.results import update_metadata
    from phoskintime.networkmodel.run.config import SCALING_METHOD
    import phoskintime.networkmodel.run.config as _nmc
    from phoskintime.networkmodel.data.baselines import DATA_BASELINE_NEAR_ZERO
    from phoskintime.networkmodel.uncertainty.steady_state_analysis import STEADY_STATE_SOLVER_SETTINGS
    from phoskintime.networkmodel.sim.trajectory import EXPORT_SOLVER_SETTINGS

    bounds = {}
    for name, sl in slices.items():
        if isinstance(sl, slice) and sl.stop > sl.start:
            entry = {"raw_lower_min": float(np.min(xl[sl])), "raw_upper_max": float(np.max(xu[sl]))}
            if name in custom_bounds:
                lo, hi = custom_bounds[name]
                entry.update({"physical_lower": float(lo), "physical_upper": float(hi)})
            bounds[name] = entry
    # Merge into the existing effective_settings block (written by initialize_run_contract), never replace it.
    import json as _json
    from pathlib import Path as _Path

    _meta_path = _Path(args.output_dir) / "metadata.json"
    _existing = {}
    if _meta_path.is_file():
        _existing = dict(_json.loads(_meta_path.read_text(encoding="utf-8")).get("effective_settings") or {})
    update_metadata(args.output_dir, {"effective_settings": _existing | {
        "loss_function": ("weighted mean squared error per modality (protein, RNA, phospho) + lambda_prior * prior "
                          "penalty (phoskintime.networkmodel.fit.objective_np on the run's SBML model)"
                          if getattr(args, "observation_model", "linear_fc_mse") == "linear_fc_mse" else
                          "-log likelihood of each layer's PEtab noise model (observation_model likelihood, "
                          "phoskintime.networkmodel.fit.noise.LayerNoise), sigma_m "
                          f"{getattr(args, 'noise_sigma', 'estimated')} + the priors file's -log density (mode "
                          "'likelihood') + the sigma_m prior when estimated"
                          if getattr(args, "observation_model", "linear_fc_mse") == "likelihood" else
                          "-log likelihood of ln fold changes, z ~ N(z_hat, sigma_m^2) per modality, sigma_m "
                          f"{getattr(args, 'noise_sigma', 'estimated')} (phoskintime.networkmodel.fit.noise; "
                          "phoskintime.networkmodel.fit.objective_np.log_fc_gaussian) + the priors file's -log density (mode "
                          "'likelihood') + the sigma_m prior when estimated; LK-1"),
        "lambdas": {"protein": float(args.lambda_protein), "rna": float(args.lambda_rna),
                    "phospho": float(args.lambda_phospho), "prior": float(args.lambda_prior)},
        # the fit's ODE solver: the run's SBML model in sbmlsim / roadrunner with the [networkmodel.solver] tolerances
        "solver_fit": dict(EXPORT_SOLVER_SETTINGS),
        "solver_export_observation_times": dict(EXPORT_SOLVER_SETTINGS),
        "solver_steady_state": dict(STEADY_STATE_SOLVER_SETTINGS),
        "bounds_source": "the mechanism file's bound rules (utils.mechanism_bounds; data-derived)",
        "bounds": bounds,
        "weighting": {"protein": str(weight_cfg.get("protein")), "rna": str(weight_cfg.get("rna"))},
        "scaling_method": str(SCALING_METHOD),
        "fc_baseline_near_zero": float(DATA_BASELINE_NEAR_ZERO),
        "time_points": {layer: [float(x) for x in getattr(args, f"time_points_{layer}", default)]
                        for layer, default in (("protein", _nmc.TIME_POINTS_PROTEIN), ("rna", _nmc.TIME_POINTS_RNA),
                                               ("phospho", _nmc.TIME_POINTS_PHOSPHO))},
        "baseline_times": {k: float(v) for k, v in (getattr(args, "baseline_times", None) or __import__(
            "phoskintime.networkmodel.data.baselines", fromlist=["x"]).BASELINE_TIMES).items()},
        "kinase_drive": "monotone cubic Hermite (PCHIP, Fritsch-Carlson) through the kinase knots, shared by fit and "
                        "export (phoskintime.networkmodel.model.kinase_drive); first value held before the first knot; no jump_ts",
        "drive_extrapolation": str(_nmc.DRIVE_EXTRAPOLATION),
        "drive_baseline_tau": float(_nmc.DRIVE_BASELINE_TAU),
        "parameterisation": str(getattr(args, "parameterisation", "softplus")),
        # recorded only when not the default (a missing key means "data"; T1.2)
        **({} if getattr(args, "initial_condition_policy", "data") == "data" else
           {"initial_condition_policy": str(args.initial_condition_policy),
            "steady_state_tol": float(args.steady_state_tol)}),
        **({"initial_condition_policy_source": str(args.initial_condition_policy_source)}
           if getattr(args, "initial_condition_policy_source", None) else {}),
        "tf_orphan_policy": str(getattr(args, "tf_orphan_policy", "data_drive")),
        "tf_data_drive_measurement": str(getattr(args, "tf_data_drive_measurement", "mrna")),
        "data_drive_fallback": str(getattr(args, "data_drive_fallback", "drop")),
        "weight_smoothing_kin": float(getattr(args, "weight_smoothing_kin", 0.0)),
        "weight_smoothing_tf": float(getattr(args, "weight_smoothing_tf", 0.0)),
        # every registered run option as the run uses it (phoskintime.networkmodel.run.options); rebuilds read them from here
        "options": __import__("phoskintime.networkmodel.run.options", fromlist=["x"]).effective(args),
        "seeds": {"seed": int(args.seed)},
        "optimizer": "sbmlsim least_squares (phoskintime.networkmodel.fit.fit_sbmlsim)",
        "model_code": int(args.model_code) if hasattr(args, "model_code") else None,
    }})


POSTERIOR_DISABLED_MESSAGE = (
    "Posterior sampling needs observation_model = 'log_fc_gaussian' (LK-2): the legacy data term (sum of modality "
    "MSEs) is not a normalized likelihood (one shared sigma, no N*log(sigma) term; see KNOWN_ISSUES.md N6), so its "
    "samples would not be a posterior. Set observation_model = 'log_fc_gaussian' with a priors file in mode "
    "'likelihood' (priors_likelihood.toml), or [networkmodel.posterior] method = \"none\"."
)


def check_posterior_disabled(args: argparse.Namespace) -> None:
    """N6: refuse posterior sampling before any work is done unless the run uses the LK-1 likelihood (LK-2).

    Args:
        args (argparse.Namespace): The run's arguments (posterior_method, observation_model).

    Raises:
        ValueError: If posterior sampling is requested with an observation model other than "log_fc_gaussian".
    """
    from phoskintime.networkmodel.fit.noise import is_likelihood

    if str(getattr(args, "posterior_method", "none")) != "none" and \
            not is_likelihood(getattr(args, "observation_model", "linear_fc_mse")):
        raise ValueError(POSTERIOR_DISABLED_MESSAGE)


def _empirical_bayes_pooling_sbmlsim(args, problem_def, theta0):
    """The empirical-Bayes outer loop with sbmlsim fits (phoskintime.networkmodel.uncertainty.empirical_bayes_sbmlsim); records metadata
    "pooling" and returns (prior at the final mu, tau; warm start of the final fit). The problem's prior is left at
    the final pool values."""
    from phoskintime.common.results import update_metadata
    from phoskintime.networkmodel.uncertainty.empirical_bayes import EmpiricalBayesError
    from phoskintime.networkmodel.uncertainty.empirical_bayes_sbmlsim import fit_pools_sbmlsim
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    try:
        result = fit_pools_sbmlsim(problem_def, theta0=theta0, output_dir=args.output_dir,
                                   eff=load_run_settings(args.output_dir), cores=int(args.cores), logger=logger,
                                   on_iteration=lambda rec: update_metadata(args.output_dir, {"pooling": rec}))
    except EmpiricalBayesError as exc:  # recorded, then the run fails
        if exc.record is not None:
            update_metadata(args.output_dir, {"pooling": exc.record})
        raise
    record = result["record"]
    update_metadata(args.output_dir, {"pooling": record})
    for flag in record["flags"]:
        logger.warning("[EmpiricalBayes] %s", flag)
    log = logger.info if record["converged"] else logger.warning
    log("[EmpiricalBayes] %s after %d iterations (sbmlsim): %s", record["status"], record["iterations"],
        "; ".join(f"{g}: mu {v['mu']:.4f}, tau {v['tau']:.4f}" for g, v in record["pools"].items()))
    return result["prior"], result["theta"]


def _stimulus_record(args) -> dict | None:
    """#112: the stimulus time at the head of the grids and the assumption it brings, or None without one."""
    from phoskintime.config_loader import stimulus_time_of

    stimulus = stimulus_time_of(vars(args))
    if stimulus is None:
        return None
    return {"time": stimulus, "drive_before": 1.0,
            "assumption": "the cells were at rest before the stimulus, and every data drive (kinase and TF) is the "
                          "control's fold change 1 at the stimulus time; not data, and not an observation",
            "rule": "[networkmodel] stimulus_time: the solver starts there from the steady state "
                    "(steady_state_all); the drives have a knot of 1 there; the model is divided by that state "
                    "(observable_reference = control)"}


def _record_pre_equilibration(output_dir, sys, idx, *, csv_dir=None, write_metadata=True):
    """T1.2: write the fitted steady state and how far it and the data-built state are from rest (metadata
    "pre_equilibration"; initial_conditions_steady_state.csv). ``sys`` holds the picked parameters.

    Args:
        output_dir (str): The run folder (its metadata.json).
        sys (System): The System at the picked parameters.
        idx (Index): The network index.
        csv_dir (str | Path | None): Where initial_conditions_steady_state.csv goes (None: ``output_dir``; with
            several conditions each condition's folder, KNOWN_ISSUES V62).
        write_metadata (bool): Write the record into metadata.json (False: only return it).

    Returns:
        dict: The "pre_equilibration" record.
    """
    from phoskintime.common.results import update_metadata
    from phoskintime.networkmodel.sim.simulate_sbml import model_of, rest_report

    rest, data = sys.y0(), sys.data_y0()
    method = dict(model_of(sys).last_steady_state)  # how the rest point was computed (sim.steady; V57)
    t0 = float(sys.kin.grid[0])
    at_rest, at_data = rest_report(sys, t0, rest), rest_report(sys, t0, data)
    record = {"policy": "steady_state_all", "tolerance": float(sys.steady_state_tol), "drive_time": t0,
              "steady_state": method, "at_steady_state": at_rest, "at_data_state": at_data}
    if write_metadata:
        update_metadata(output_dir, {"pre_equilibration": record})
    from phoskintime.networkmodel.model.templates import blocks_end, extras_of

    rows = []
    end = blocks_end(idx) if extras_of(idx) else rest.size
    for i, protein in enumerate(idx.proteins):
        start = int(idx.offset_y[i])
        stop = int(idx.offset_y[i + 1]) if i + 1 < len(idx.proteins) else end
        for k in range(start, stop):
            rows.append({"protein": protein, "state_index": k, "block_position": k - start,
                         "data_y0": float(data[k]), "steady_state_y0": float(rest[k])})
    for n, e in enumerate(extras_of(idx)):  # the species templates' states after the blocks (model.templates)
        k = end + n
        rows.append({"protein": idx.proteins[e.protein] if e.protein >= 0 else e.kinase, "state_index": k,
                     "block_position": -1, "data_y0": float(data[k]), "steady_state_y0": float(rest[k])})
    pd.DataFrame(rows).to_csv(os.path.join(str(csv_dir or output_dir), "initial_conditions_steady_state.csv"),
                              index=False)
    _lam = at_rest["max_real_eigenvalue"]
    logger.info("[Model] Pre-equilibration at the fitted parameters (%s): max |dy/dt| %.3g (data-built state: %.3g), "
                "largest real eigenvalue %s.", method.get("method_label", "?"), at_rest["max_abs_rate"],
                at_data["max_abs_rate"], f"{_lam:.3g}" if _lam is not None else at_rest.get("eigenvalues"))
    return record


def _record_pre_equilibration_conditions(output_dir, problem_def, theta, idx) -> dict:
    """KNOWN_ISSUES V62: each condition's rest point at the picked parameters (its own drive held at t0, its
    perturbations applied), ``conditions/<id>/initial_conditions_steady_state.csv`` and metadata
    "pre_equilibration" with one record per condition (``conditions``)."""
    from phoskintime.common.results import update_metadata
    from phoskintime.networkmodel.run import conditions_run as _conds

    per = {}
    for cond, part, _overrides in _conds.parts(problem_def):
        sys_c = _conds.system_at(part, theta)
        logger.info("[Model] Condition %s:", cond.id)
        per[str(cond.id)] = _record_pre_equilibration(output_dir, sys_c, idx, write_metadata=False,
                                                      csv_dir=_conds.condition_dir(output_dir, cond.id))
    update_metadata(output_dir, {"pre_equilibration": {"policy": "steady_state_all", "conditions": per}})
    return per


def _sensitivity_by_observable(args, sys, idx, output_dir=None) -> None:
    """The opt-in second Morris analysis, per parameter **and observable** (``sensitivity_by_observable``).

    `phoskintime.networkmodel.uncertainty.sensitivity` reduces every simulation to one number before SALib analyses it, so its
    sensitivity_indices.csv has one row per parameter; that file is this run's contract artifact and nothing here
    touches it. This writes sensitivity_indices_by_observable.csv beside it: the same kind of Morris indices, but
    of every observable of the model on its own (`phoskintime.networkmodel.sim.sensitivity.by_observable`). The
    two cannot be one table: an elementary effect is linear in the observable, so mu adds under a weighted sum of
    observables, but mu_star only obeys a triangle inequality and sigma would need the covariance across them.

    It costs a second set of simulations (SENSITIVITY_TRAJECTORIES * (parameters + 1)), which is why the option is
    off by default. Varied: the kinase scales ``ck_*`` and ``tf_scale``, log-uniform within the run's own
    SENSITIVITY_PERTURBATION of the fitted value (a parameter whose fitted value is not positive has no
    log-uniform range and is left out). Observables: the time-weighted mean of every state of the model over the
    run's observation window. A failure is logged and does not stop the run: the file is an addition, nothing
    reads it.

    Args:
        args (argparse.Namespace): The run's arguments (output_dir, seed, time points, backend, progress).
        sys (System): The fitted System, with the picked parameters.
        idx (Index): Network index (its kinases name the varied parameters).
        output_dir (str | None): Where the file goes; None: the run folder (with several conditions each
            condition's folder, KNOWN_ISSUES V58).
    """
    import tempfile

    import phoskintime.networkmodel.run.config as _nmc
    from phoskintime.networkmodel.exchange import sbml as _ex
    from phoskintime.networkmodel.exchange import sbml_model as _sm
    from phoskintime.networkmodel.sim import sensitivity as _sens
    from phoskintime.networkmodel.sim.model import load as _load_model
    from phoskintime.networkmodel.sim.simulate_sbml import _DataStart, _RestStart, _parameters

    times = np.concatenate([np.asarray(getattr(args, f"time_points_{layer}", default), dtype=float).reshape(-1)
                            for layer, default in (("protein", _nmc.TIME_POINTS_PROTEIN),
                                                   ("rna", _nmc.TIME_POINTS_RNA),
                                                   ("phospho", _nmc.TIME_POINTS_PHOSPHO))])
    with tempfile.TemporaryDirectory(prefix="phoskintime_sensitivity_") as tmp:
        # the model at the picked parameters, written for this analysis only (the run's own model/model.xml is
        # written by `phoskintime export sbml` and is not touched here). Its initial amounts are the run's start
        # state at θ̂ (phoskintime.networkmodel.exchange.sbml.plan_at), which every sample of the design starts
        # from: the scan varies the parameters, not the initial state.
        rest = str(getattr(sys, "ic_policy", "data")) == "steady_state_all"
        start = _RestStart(sys) if rest else _DataStart(sys)
        plan = _ex.make_plan(start, _parameters(sys), model_code=int(_nmc.MODEL),
                             drive_extrapolation=_nmc.DRIVE_EXTRAPOLATION,
                             drive_baseline_tau=_nmc.DRIVE_BASELINE_TAU)
        xml = Path(tmp) / "model.xml"
        res = _sm.write_sbml(plan, start, xml)
        if res["errors"]:
            raise RuntimeError(f"the SBML model of the fitted System has {res['errors']} errors: {res['messages']}")
        model = _load_model(xml)
        perturbation = float(_nmc.SENSITIVITY_PERTURBATION)
        names, dropped = [], []
        from phoskintime.networkmodel.model.parameter_table import table_of

        # the gains: per kinase (tag kinase_gain, ck_ in the presets) and global (tag tf_gain, tf_scale)
        _gains = table_of(sys).tagged("kinase_gain") + [g for g in table_of(sys).tagged("tf_gain") if g.per == "global"]
        for pid in [x for g in _gains for x in ([f"{g.sbml}_{k}" for k in map(str, idx.kinases)]
                                                    if g.per == "kinase" else [g.sbml])]:
            value = float(model.parameters.get(pid, 0.0)) if pid in model.parameters else None
            if value is None:
                continue
            (names if value > 0.0 else dropped).append(pid)
        if not names:
            logger.warning("[Sensitivity] By observable: no parameter with a positive fitted value; skipped.")
            return
        if dropped:
            logger.info("[Sensitivity] By observable: %d parameter(s) left out (a log-uniform range needs a "
                        "positive fitted value): %s", len(dropped), ", ".join(dropped))
        trajectories = int(_nmc.SENSITIVITY_TRAJECTORIES)
        logger.info("[Sensitivity] By observable: Morris over %d parameters, %d trajectories "
                    "(%d simulations), %d observables.", len(names), trajectories,
                    trajectories * (len(names) + 1), len(model.species))
        table, _result = _sens.by_observable(
            xml, names,
            lower={p: float(model.parameters[p]) * (1.0 - perturbation) for p in names},
            upper={p: float(model.parameters[p]) * (1.0 + perturbation) for p in names},
            trajectories=trajectories, levels=int(_nmc.SENSITIVITY_LEVELS), seed=int(args.seed),
            start=float(np.min(times)), end=float(np.max(times)),
            backend=(getattr(args, "simulator_backend", "") or None), progress=getattr(args, "progress", None),
        )
    path = _sens.write_by_observable(table, args.output_dir if output_dir is None else output_dir)
    logger.info("[Sensitivity] By observable: %d rows (parameter x observable) saved to %s", len(table), path)


def _record_study(output_dir) -> None:
    """A run of a study folder (``phoskintime.study.run``): its record (``study/study.json`` in the run folder, written
    before the run) goes into metadata.json ``study``, with the label "no network" when the study has none."""
    from phoskintime.common.results import update_metadata

    path = Path(output_dir) / "study" / "study.json"
    if path.is_file():
        rec = json.loads(path.read_text(encoding="utf-8"))
        update_metadata(output_dir, {"study": rec, "run_label": rec.get("label")})
        logger.info("[Study] %s (%s): the run of a study folder", rec.get("name"), rec.get("label"))
        for tool, t in (rec.get("tool_networks") or {}).items():  # study.tool_network (owner decision 2026-12-22)
            if t.get("status") == "match":
                logger.info("[Study] %s result: fitted on the study's network (edges_sha256 of %s)", tool,
                            t.get("study_edges_file"))
            elif t.get("status") in ("mismatch_allowed", "not_compared"):
                logger.warning("[Study] %s result: %s (study.json tool_networks)", tool,
                               "fitted on ANOTHER network, used because allow_network_mismatch is set"
                               if t["status"] == "mismatch_allowed" else "no network edges_sha256 recorded, not compared")


def initialize_run_contract(args: argparse.Namespace) -> argparse.Namespace:
    """Create output/provenance files after config and CLI precedence are resolved.

    Creates the result directory, redirects module file logs to it, attaches the run logger, and writes the command,
    the resolved config and metadata.json (inputs include the CollecTRI file when ``tf_sign_source`` is "network").

    Args:
        args (argparse.Namespace): The run's arguments; ``output_dir`` is replaced by the resolved result root.

    Returns:
        argparse.Namespace: ``args``.
    """
    from phoskintime.common.results import attach_file_console_logger, ensure_result_dir, write_command, write_metadata, \
        write_resolved_config
    from phoskintime.config.logconf import setup_logger

    global logger
    from phoskintime.config.logconf import redirect_file_logs
    from phoskintime.networkmodel.run.config import RESULTS_DIR

    args.output_dir = str(ensure_result_dir(args.output_dir)["root"])
    if getattr(args, "mechanism", ""):  # an absolute path, recorded as the run uses it (phoskintime.networkmodel.model.mechanism)
        from phoskintime.networkmodel.model.mechanism import resolve_path

        args.mechanism = resolve_path(args.mechanism, getattr(args, "resolved_config_path", None))
        apply_declared_policy(args)
    if getattr(args, "bounds_table", ""):  # an absolute path, as the run records it (model.bound_select)
        from phoskintime.networkmodel.model.mechanism import resolve_file

        args.bounds_table = resolve_file(args.bounds_table, getattr(args, "resolved_config_path", None),
                                         what="bounds_table")
    # Module file logs (setup_logger()) go next to this run's own log,
    # not to the configured default folder (X11). A no-op when --output-dir is the default.
    redirect_file_logs(args.output_dir, [RESULTS_DIR])
    logger = setup_logger(log_dir=args.output_dir)
    attach_file_console_logger(logger, args.output_dir)
    write_command(args.output_dir)
    write_resolved_config(args.output_dir, _jsonable_runtime(vars(args)))
    write_metadata(
        args.output_dir,
        workflow="networkmodel.runner",
        args=args,
        inputs=[args.kinase_net, args.tf_net, args.ms, args.rna, args.kinopt, args.tfopt,
                *([args.collectri] if getattr(args, "tf_sign_source", "beta") == "network" else []),
                *([args.conditions] if getattr(args, "conditions", "") else [])],
        extra=_runtime_metadata_extra(args),
    )
    return args


def dense_grid(args, n: int):
    """``n`` evenly spaced times from the first to the last observation time, with the observation times."""
    import numpy as np

    obs = np.concatenate([np.asarray(getattr(args, k), float) for k in
                          ("time_points_protein", "time_points_rna", "time_points_phospho")])
    return np.unique(np.concatenate([np.linspace(obs.min(), obs.max(), int(n)), obs]))


def dense_trajectory_table(sys, idx, args, n: int):
    """The rows of ``model_trajectories_dense.csv``: the fitted model's fold changes on `dense_grid` (no
    observations), from the same simulation and measurement as model_trajectories.csv
    (``sim.trajectory.simulate_and_measure``, at the export solver settings and the run's baseline times). Columns:
    type, protein, psite, time, fc_pred.

    Args:
        sys: The fitted System.
        idx: Its index.
        args: The run's arguments (time grids).
        n (int): Evenly spaced points (``dense_trajectory_points``).

    Returns:
        tuple: ``(table, grid)``.
    """
    import pandas as pd

    from phoskintime.networkmodel.sim.trajectory import simulate_and_measure

    grid = dense_grid(args, n)
    dp, dr, dph = simulate_and_measure(sys, idx, grid, grid, grid)
    parts = []
    for df, kind in ((dp, "Protein"), (dr, "RNA"), (dph, "Phosphorylation")):
        df = df.rename(columns={"pred_fc": "fc_pred"}).copy()
        df["type"] = kind
        if "psite" not in df.columns:
            df["psite"] = None
        parts.append(df[["type", "protein", "psite", "time", "fc_pred"]])
    out = pd.concat(parts, ignore_index=True).sort_values(["type", "protein", "psite", "time"], na_position="first")
    return out, grid


def write_dense_trajectory(sys, idx, args, n: int):
    """Write ``model_trajectories_dense.csv`` (``dense_trajectory_table``) to the run folder.

    Args:
        sys: The fitted System.
        idx: Its index.
        args: The run's arguments (time grids, output_dir).
        n (int): Evenly spaced points (``dense_trajectory_points``).

    Returns:
        Path: The written file.
    """
    out, grid = dense_trajectory_table(sys, idx, args, n)
    path = Path(args.output_dir) / "model_trajectories_dense.csv"
    out.to_csv(path, index=False)
    logger.info("[Output] Dense trajectory: %d times, %d rows -> %s", len(grid), len(out), path)
    return path


def frechet_by_series(observed, predicted) -> dict:
    """The Fréchet distance of every observed series to its prediction, per layer: ``{"prot"|"rna"|"phospho":
    {protein or site: distance}}`` (series with fewer than two points on either side are left out).

    Args:
        observed (tuple): The protein, RNA and phospho observations (``fc``).
        predicted (tuple): The predictions (``pred_fc``) in the same order; None for a layer without one.

    Returns:
        dict: The distances.
    """
    import numpy as np

    from phoskintime.common.frechet import frechet_distance

    out = {"prot": {}, "rna": {}, "phospho": {}}
    for key, obs_df, pred_df, col in zip(("prot", "rna", "phospho"), observed, predicted,
                                         ("protein", "protein", "psite")):
        if pred_df is None or len(obs_df) == 0:
            continue
        for name in obs_df[col].unique():
            obs = obs_df[obs_df[col] == name][['time', 'fc']].values
            pred = pred_df[pred_df[col] == name][['time', 'pred_fc']].values
            obs = obs[np.argsort(obs[:, 0])]
            pred = pred[np.argsort(pred[:, 0])]
            if len(obs) > 1 and len(pred) > 1:
                out[key][name] = frechet_distance(np.ascontiguousarray(obs), np.ascontiguousarray(pred))
    return out


def observed_rows(df, layer: str, prescribed: set):
    """``df`` without the rows ``prescribed`` names for ``layer`` (``options.prescribed_keys``).

    Args:
        df (pd.DataFrame | None): Observations of one layer (``protein``; ``psite`` for phospho).
        layer (str): "protein", "rna" or "phospho".
        prescribed (set): ``{(layer, gene, site or None)}``.

    Returns:
        pd.DataFrame | None: The observed rows (``df`` itself when none is prescribed).
    """
    if df is None or df.empty or not any(k[0] == layer for k in prescribed):
        return df
    if layer == "phospho":
        keys = [(layer, g, s) for g, s in zip(df["protein"].astype(str), df["psite"].astype(str))]
    else:
        keys = [(layer, g, None) for g in df["protein"].astype(str)]
    return df[[k not in prescribed for k in keys]]


def _import_runtime_dependencies() -> None:
    """Import networkmodel runtime modules only after --conf selected the config file."""
    global np, pd, run_sensitivity_analysis
    global _dump_y0, build_W_parallel, build_tf_matrix, prepare_fast_loss_data, load_data
    global Index, KinaseInput, System
    global init_raw_params, unpack_params, simulate_and_measure, normalize_fc_to_t0, _base_idx
    global get_optimized_sets, plot_goodness_of_fit
    global export_results, export_S_rates, plot_s_rates_report
    global export_kinase_activities, export_residuals
    global simulate_until_steady, plot_steady_state_all, steady_state_tail_report, detect_data_mode
    global write_scalar_result_tables, frechet_distance, populate_standard_subdirs
    global run_network_diagnostics, run_parameter_diagnostics, run_trajectory_feature_export

    import numpy as np
    import pandas as pd
    from phoskintime.common.frechet import frechet_distance
    from phoskintime.common.results import populate_standard_subdirs
    from phoskintime.networkmodel.model.build_matrix import build_W_parallel, build_tf_matrix
    from phoskintime.networkmodel.model.initial_conditions import _dump_y0
    from phoskintime.networkmodel.uncertainty.steady_state_analysis import simulate_until_steady, plot_steady_state_all, steady_state_tail_report
    from phoskintime.networkmodel.model.backend import detect_data_mode
    from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
    from phoskintime.networkmodel.run.export import (
        export_S_rates,
        export_kinase_activities,
        export_residuals,
        export_results,
        plot_goodness_of_fit,
        plot_s_rates_report,
    )
    from phoskintime.networkmodel.data.io import load_data
    from phoskintime.networkmodel.run.mode_outputs import write_scalar_result_tables
    from phoskintime.networkmodel.model.network import Index, KinaseInput, System
    from phoskintime.networkmodel.model.params import init_raw_params, unpack_params
    from phoskintime.networkmodel.uncertainty.sensitivity import run_sensitivity_analysis
    from phoskintime.networkmodel.sim.trajectory import simulate_and_measure
    from phoskintime.networkmodel.utils import _base_idx, get_optimized_sets, normalize_fc_to_t0
    from phoskintime.networkmodel.insights import (
        run_network_diagnostics,
        run_parameter_diagnostics,
        run_trajectory_feature_export,
    )

@dataclass
class FitResult:
    """The fit's kept result (the start fit_sbmlsim / fit_pypesto keep), in memory only.

    Attributes:
        X (np.ndarray): The kept parameter vector (raw θ), one row.
        F (np.ndarray): Its objective, one row.
        objective_value (float): The objective.
        params (np.ndarray): The kept parameter vector.
        data_mode (DataMode): The fitted layers.
        loss_breakdown (dict): The objective's terms at the kept vector (Problem.terms).
        optimizer (str): The fit.
    """
    X: object
    F: object
    objective_value: float
    params: object
    data_mode: object
    loss_breakdown: dict
    optimizer: str = "sbmlsim least_squares (phoskintime.networkmodel.fit.fit_sbmlsim)"


ENGINE_TEXT = {
    "sbmlsim": {"algorithm": "sbmlsim least_squares (trust region reflective, sbmlsim-core Jacobian)",
                "start_rule": "log-uniform Latin hypercube in the bounds of ln θ (sbmlsim SamplingType.LOGUNIFORM_LHS), "
                              "seeded with seed",
                "acceptance_rule": "sbmlsim reports success and a finite cost"},
    "scipy": {"algorithm": "SciPy least_squares (trust region reflective, LAPACK) on sbmlsim's residuals and "
                           "sbmlsim-core Jacobian (#109)",
              "start_rule": "sbmlsim's start values: log-uniform Latin hypercube in the bounds of ln θ "
                            "(the sbmlsim problem's start_values), seeded with seed: start k as in the sbmlsim engine",
              "acceptance_rule": "SciPy status > 0 and a finite cost"},
    "pypesto": {"algorithm": "pyPESTO fides (trust region) with AMICI forward/adjoint sensitivities",
                "start_rule": "Latin hypercube in the bounds of ln θ (log-uniform θ), seeded with seed "
                              "(phoskintime.networkmodel.fit.fit_pypesto.starts)",
                "acceptance_rule": "fides exit flag >= 0 and a finite cost"},
}


def _run_fit_sbmlsim(problem_def, theta_start, args) -> dict:
    """The main fit with the run's engine (``fit_engine``: ``phoskintime.networkmodel.fit.fit_sbmlsim`` or
    ``phoskintime.networkmodel.fit.fit_pypesto``), recorded in ``metadata.json["multistart"]``.

    The repeats are resumable (``optimization/<engine>_runs``); a failed fit is recorded (``status`` "failed") and
    re-raised, without a fallback to the other engine.

    Returns:
        dict: The result of the engine's ``fit``.
    """
    from phoskintime.common.results import update_metadata
    from phoskintime.networkmodel.fit import engine as engine_module, fit_sbmlsim
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    engine = str(getattr(args, "fit_engine", "sbmlsim"))
    module = engine_module(engine)
    eff = load_run_settings(args.output_dir)
    base = {"engine": engine, "n_starts": int(args.n_starts), "seed": int(args.seed),
            "requested": int(args.n_starts), "runs_dir": module.RUNS_DIR}
    try:
        ms = module.fit(problem_def, theta_start, output_dir=Path(args.output_dir), eff=eff,
                        n_starts=int(args.n_starts), seed=int(args.seed), cores=int(args.cores))
    except BaseException as exc:
        update_metadata(args.output_dir, {"multistart": {**base, "status": "failed",
                                                         "error": f"{type(exc).__name__}: {exc}"}})
        logger.error("[Fit] %s failed (%s: %s); finished repeats are kept in %s for a rerun.", engine,
                     type(exc).__name__, exc, module.RUNS_DIR)
        raise
    s = ms["summary"]
    n_ok = int(s["success"].astype(bool).sum())
    cols = ["start_id", "convergence_status", "final_objective", f"{engine}_cost", "selected_best",
            "optimizer_success", "accepted", "runtime_seconds", "stop_reason"]
    update_metadata(args.output_dir, {"multistart": {
        **base, "status": "complete", "completed": n_ok, "failed": int(len(s) - n_ok),
        "resumed": len(ms["resumed"]), "resumed_start_ids": [int(i) for i in ms["resumed"]],
        "objective": ms["objective"], "petab": f"{fit_sbmlsim.PETAB_V2}/problem.yaml",
        "tolerances": ms["tolerances"], "versions": ms["versions"],
        "algorithm": ENGINE_TEXT[engine]["algorithm"], "start_rule": ENGINE_TEXT[engine]["start_rule"],
        "best_start_id": int(ms["best_start_id"]), "starts": s.reindex(columns=cols).to_dict(orient="records"),
        "selection_rule": ms["selection_rule"], "parallel": ms["parallel"],
        "accepted_starts": n_ok, "acceptance_rule": ENGINE_TEXT[engine]["acceptance_rule"],
        "constant_offset": f"{engine}_cost - final_objective is the engine's normalisation constant of the likelihood "
                           "and the prior (for sbmlsim: problem/petab_v1/phoskintime_reference.json)",
        "status_counts": s["convergence_status"].value_counts().to_dict(),
        "budget_exhausted": int(ms.get("n_budget_exhausted", 0)),
        "evaluation_budget": ms.get("evaluation_budget")}})
    return ms



def _write_dropped_edges(output_dir, tf_info: dict, model_proteins: set) -> None:
    """V29 (owner decision, round-4 review): every TF edge the regulators lost, with its reason, in
    ``regulators_dropped_edges.csv`` (tf, target, reason, tf_dropped: the TF is not a protein of the model); written
    whenever the run has a TF network, empty when nothing was dropped. The same list is metadata
    ``regulators.dropped_edges``."""
    import pandas as pd

    rows = [{"tf": tf, "target": target, "reason": reason} for tf, target, reason in tf_info.get("dropped_edges") or []]
    frame = pd.DataFrame(rows, columns=["tf", "target", "reason"])
    frame["tf_dropped"] = ~frame["tf"].isin(model_proteins) if len(frame) else pd.Series(dtype=bool)
    frame.to_csv(os.path.join(output_dir, "regulators_dropped_edges.csv"), index=False)
    kwd = tf_info.get("kinases_without_data") or {}
    if kwd.get("kinases") or kwd.get("kinases_sites_only"):  # their lost edges (owner decisions 2026-12-22)
        from phoskintime.networkmodel.data.tf_orphans import NO_DATA_REASON, SITES_ONLY_REASON

        k = pd.DataFrame(kwd["dropped_edges"], columns=["protein", "psite", "kinase"])
        orphan = {tuple(x) for x in kwd.get("sites_without_any_kinase") or ()}
        only = set(kwd.get("kinases_sites_only") or ())
        k["reason"] = [SITES_ONLY_REASON if x in only else NO_DATA_REASON for x in k["kinase"]]
        k["site_without_any_kinase"] = [(p, s_) in orphan for p, s_ in zip(k["protein"], k["psite"])]
        k.to_csv(os.path.join(output_dir, "kinases_dropped_edges.csv"), index=False)
    gone = sorted(set(frame.loc[frame["tf_dropped"], "tf"])) if len(frame) else []
    if len(frame):
        logger.warning("[TF] %d TF edge(s) dropped, %d TF(s) without any edge left%s (regulators_dropped_edges.csv)",
                       len(frame), len(gone), f": {', '.join(gone)}" if gone else "")


#: V29: a parameter is flat from the start when moving it from θ0 to either bound changes the data-only objective by
#: no more than this, relative to max(1, |f(θ0)|) (the ODE solver's own noise is ~1e-10 relative)
FLAT_START_REL = 1e-9


def _fix_flat_unobserved(args, problem_def, net, theta0) -> list:
    """V29 (owner decision, round-4 review): the parameters of the TFs without data (state fallback) that are flat
    from the start are fixed at their start values, not fitted.

    Flat from the start: the data-only objective at θ0 and with the parameter alone moved to its lower and to its
    upper bound differ by at most ``FLAT_START_REL`` × max(1, |f(θ0)|). The fixed parameters join the zero-influence
    record (``zero_influence["unobserved_flat"]``, the fixed mask written to model_spec/), so parameter_status and
    value_provenance show them as held at their start values, and metadata "unobserved" lists them.

    Returns:
        list[str]: The names fixed (empty when there is no such TF or parameter).
    """
    import numpy as np

    from phoskintime.common.results import update_metadata
    from phoskintime.networkmodel.fit import unobserved as U

    tfs = set(U.unobserved_tfs(getattr(net, "tf_info", None), list(net.idx.proteins)))
    if not tfs:
        return []
    names = list(problem_def.parameter_names)
    n = int(problem_def.n_model)
    th0 = np.asarray(theta0, dtype=np.float64)
    f0 = float(problem_def.value(th0, prior_off=True))
    scale = FLAT_START_REL * max(1.0, abs(f0))
    flat = []
    for j in range(n):
        if problem_def.fixed_mask[j] or U._entity(names[j])[1] not in tfs:
            continue
        moved = []
        for edge in (problem_def.lower[j], problem_def.upper[j]):
            th = th0.copy()
            th[j] = edge
            moved.append(abs(float(problem_def.value(th, prior_off=True)) - f0))
        if max(moved) <= scale:
            flat.append(j)
    if not flat:
        return []
    for j in flat:
        problem_def.lower[j] = problem_def.upper[j] = th0[j]
        problem_def.fixed_mask[j] = True
    fixed = [names[j] for j in flat]
    zi = problem_def.zero_influence
    zi["unobserved_flat"] = fixed
    zi["names"] = list(zi.get("names") or []) + fixed
    update_metadata(args.output_dir, {"unobserved_flat": {"parameters": fixed, "rule": (
        f"data-only objective moved by <= {FLAT_START_REL:g} x max(1, |f(θ0)|) when the parameter alone goes from "
        "θ0 to either bound: fixed at θ0, not fitted (V29)"), "objective_at_start": f0}})
    logger.warning("[Unobserved] %d parameter(s) of the TFs without data are flat from the start and fixed at their "
                   "start values (V29): %s", len(fixed), ", ".join(fixed))
    return fixed


def _unobserved_rate_prior(args, problem_def, net, theta0):
    """V29 (owner decision 2026-12-21): the A–D prior of the TFs without data from the measured proteins' fitted
    rates (phoskintime.networkmodel.fit.unobserved). A pilot fit with the run's prior in ``unobserved_pilot/``; the
    problem's prior is replaced and metadata "unobserved" recorded. Returns (prior, warm start) or None (no such TF,
    or ``unobserved_rate_prior = "file"``)."""
    from phoskintime.common.results import update_metadata
    from phoskintime.networkmodel.fit import unobserved as U
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    tfs = U.unobserved_tfs(getattr(net, "tf_info", None), list(net.idx.proteins))
    if not tfs:
        return None
    names = list(problem_def.parameter_names)
    record = {"proteins": tfs, "label": U.LABEL, "rate_prior": str(getattr(args, "unobserved_rate_prior", "measured")),
              "parameters": [n for n in names if U._entity(n)[1] in set(tfs)]}
    if record["rate_prior"] != "measured":
        update_metadata(args.output_dir, {"unobserved": record})
        return None
    from phoskintime.networkmodel.fit import engine as engine_module

    module = engine_module(str(getattr(args, "fit_engine", "sbmlsim")))
    folder = Path(args.output_dir) / "unobserved_pilot"
    logger.info("[Unobserved] %d TF(s) without data in their own state (%s): pilot fit for the A-D prior from the "
                "measured proteins (V29)", len(tfs), ", ".join(tfs))
    ms = module.fit(problem_def, theta0, output_dir=folder, eff=load_run_settings(args.output_dir),
                    n_starts=int(args.n_starts), seed=int(args.seed) + 1, cores=int(args.cores))
    best = ms["best"][names].iloc[0].to_numpy(dtype=np.float64)
    phys = np.asarray(P.to_physical_np(best, "logaddexp"), float)  # as parameter_status reads θ
    rule = U.measured_rate_prior(names, phys, tfs, exclude=set((net.tf_info or {}).get("driven") or {}))
    prior = U.with_measured_prior(problem_def.prior, rule["parameters"])
    problem_def.set_prior(prior)
    pilot_f = float(ms["summary"].loc[ms["summary"]["selected_best"], "final_objective"].iloc[0])
    record.update(pilot={"folder": "unobserved_pilot", "objective": pilot_f, "n_starts": int(args.n_starts)},
        rule=f"per group of A_i..D_i: lognormal(exp(mean ln θ̂), max(sd ln θ̂, {U.SD_FLOOR:g})) over the proteins "
             "with data, from the pilot fit; the main fit starts at the pilot's optimum",
        groups=rule["groups"], priors={k: {"centre": c, "width": w} for k, (c, w) in rule["parameters"].items()})
    update_metadata(args.output_dir, {"unobserved": record})
    for g, v in rule["groups"].items():
        logger.info("[Unobserved] %s: ln centre %.4f, sd %.4f from %d measured protein(s)", g, v["mu"], v["sd"],
                    v["n_measured"])
    return prior, best


def _run_exports(args) -> list[tuple[str, str]]:
    """The exports a finished run writes, as ``(format, label)`` (the run option ``exports``).

    ``sbml`` and ``petab`` are not here: the run writes ``model/model.xml`` itself and the fit writes the PEtab
    problems, so asking for those formats again would only rewrite them.

    Args:
        args (argparse.Namespace): The run's settings.

    Returns:
        list[tuple[str, str]]: The format and a human label, in the order they are written.
    """
    wanted = str(getattr(args, "exports", "all") or "all").strip().lower()
    if wanted in ("", "none", "off"):
        return []
    known = [("standards", "COMBINE archive"), ("webapp", "portable web app")]
    if wanted == "all":
        return known
    chosen = {w.strip() for w in wanted.split(",") if w.strip()}
    return [(n, label) for n, label in known if n in chosen]


def _export_after_run(name: str, args, condition=None) -> str:
    """Write one export of the finished run and return where it went.

    Args:
        name (str): The export format (``phoskintime export --list``).
        args (argparse.Namespace): The run's settings.
        condition (str | None): A multi-condition run's condition: the export of that condition's model, into
            ``conditions/<id>/<format>/`` (KNOWN_ISSUES V58). None: the run's one model, into ``<format>/``.

    Returns:
        str: The path the export wrote.

    Raises:
        RuntimeError: The export reported a failure.
    """
    from pathlib import Path as _P

    # resolved: panels_bundle.build joins the run folder again internally, so a relative output_dir produced
    # .../webapp/sbml/<run>/webapp/sbml/model.xml and a FileNotFoundError. standards.export resolves its own.
    out = _P(args.output_dir).resolve()
    if condition is not None:
        from phoskintime.networkmodel.run.conditions_run import condition_dir

        where, extra = condition_dir(out, condition).resolve(), {"condition": condition}
    else:
        where, extra = out, {}
    if name == "standards":
        from phoskintime.networkmodel.exchange.standards import export as _standards

        res = _standards(out, where / "standards", overwrite=True, **extra)
        # write_bundle reports a failure instead of raising ({"error": ..., "ok": False}), so a bad archive would
        # otherwise be logged as a success. Its own checks also set ok=False for an invalid OMEX.
        if res.get("ok") is False:
            raise RuntimeError(res.get("error") or "the archive did not pass its own checks")
        return str(res.get("archive", where / "standards"))
    if name == "webapp":
        # `build`, not `export`: it exports the bundle and verifies it, and returns the report the CLI prints.
        # exchange/webapp.py is the command line around this; it has no function of its own to call.
        from phoskintime.networkmodel.sim.panels_bundle import build as _webapp

        report = _webapp(out, where / "webapp", **extra)
        return str(report.get("path", where / "webapp"))
    raise RuntimeError(f"no such export: {name}")


def _drive_outputs(sys, idx, df_prot, df_rna, df_pho, output_dir) -> None:
    """The outputs of one fitted System's drive and trajectory: kinase activities, the dense diagnostics, the
    residuals and the phosphorylation rates with their report, into ``output_dir`` (the run folder, or with several
    conditions a condition's folder)."""
    # 1. Export Dynamic Kinase Activities (Mechanism check)
    export_kinase_activities(sys, idx, output_dir)
    logger.info("[Output] Saved dynamic kinase activities.")
    from phoskintime.networkmodel.run.export import export_dense_diagnostics
    export_dense_diagnostics(sys, idx, output_dir)

    # 3. Residuals (Check for systematic bias in best solution)
    export_residuals(sys, idx, df_prot, df_rna, df_pho, output_dir)
    logger.info("[Output] Saved residual analysis.")

    # Save the phosphorylation rates
    export_S_rates(sys, idx, output_dir, filename="S_rates_picked.csv", long=True)
    logger.info("[Output] Saved phosphorylation rates for picked solution.")

    plot_s_rates_report(
        f"{output_dir}/S_rates_picked.csv",
        f"{output_dir}/S_rates_report.pdf",
        top_k_sites_per_protein=24,
        max_sites_per_page=12,
        ncols=3,
        normalize_per_site=False,
        heatmap_per_protein=True,
        heatmap_cap_sites=80,
    )

    logger.info(
        f"[Output] Saved phosphorylation rates report for picked solution {output_dir}/S_rates_report.pdf.")


def _goodness_of_fit(args, observed, predicted, output_dir) -> None:
    """The goodness-of-fit plots of one trajectory into ``output_dir``; the rows the user prescribes (config key
    ``prescribed``) are model inputs, not observations, and are not in R² (the fit is unchanged)."""
    from phoskintime.networkmodel.run.options import prescribed_keys as _prescribed_keys
    _given = _prescribed_keys(getattr(args, "prescribed", ""))
    _gof = tuple(observed)
    if _given:
        _gof = tuple(observed_rows(d, layer, _given) for d, layer in zip(_gof, ("protein", "rna", "phospho")))
    dfp, dfr, dfph = predicted
    plot_goodness_of_fit(_gof[0], dfp, _gof[1], dfr, _gof[2], dfph, output_dir=output_dir)
    logger.info("[Done] Goodness of Fit plot saved.")


def _steady_state_outputs(sys, idx, output_dir) -> None:
    """Fourteen days of one fitted System's dynamics: ``steady_state_summary/`` of ``output_dir`` (the run folder,
    or with several conditions a condition's folder)."""
    # 1. Simulate to see long-term behavior
    with _activity("steady state", "14 days of dynamics, to see where the fit settles"):
        t_check, Y_check = simulate_until_steady(
            sys,
            t_max=24 * 14 * 60,
        )

        # Whether each protein approximately reached steady state (N11: Y_check is (n_times, n_states); the
        # check uses the protein's own states over the last 10 time points). This used to be one log line per
        # protein, 206 of them on a 206-gene run, and it was the only place the numbers existed. They go to a table
        # beside the other steady-state tables now, and the log keeps the part worth acting on: how many
        # settled, and which did not.
        _report = steady_state_tail_report(Y_check, idx, window=10, tol=1e-4)
        _summary_dir = Path(output_dir) / "steady_state_summary"
        _summary_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(_report).to_csv(_summary_dir / "steady_state_convergence.csv", index=False)
        _unsettled = [r["protein"] for r in _report if not r["reached"]]
        logger.info("[Simulate] Steady state reached by %d of %d proteins (steady_state_convergence.csv)%s",
                    len(_report) - len(_unsettled), len(_report),
                    "" if not _unsettled else f"; not reached: {', '.join(map(str, _unsettled[:20]))}"
                    + (f" and {len(_unsettled) - 20} more" if len(_unsettled) > 20 else ""))

        # 2. The steady-state tables (no per-protein figure since v0.7.1; the Explorer draws any protein)
        plot_steady_state_all(
            t_check,
            Y_check,
            sys,
            idx,
            output_dir=output_dir,
        )


def _condition_inputs(args, problem_def, net) -> None:
    """Before the fit of a multi-condition run: each condition's drive knots (network_kinase_inputs.csv), initial
    state (initial_conditions_y0.csv) and network diagnostics, in ``conditions/<id>/`` (issue #82)."""
    from phoskintime.networkmodel.run import conditions_run as _conds

    for cond, part, _ov in _conds.parts(problem_def):
        out = _conds.condition_dir(args.output_dir, cond.id)
        sys_c = part.sys
        kin = sys_c.kin
        pd.DataFrame(np.asarray(sys_c.kin_Kmat), index=sys_c.idx.kinases,
                     columns=[f"t_{t}" for t in np.asarray(sys_c.kin_grid)]).to_csv(out / "network_kinase_inputs.csv")
        if args.use_initial_condition_from_data:
            _dump_y0(sys_c, str(out))
        prot, rna, pho = _conds.frames(cond.id, net.df_prot, net.df_rna, net.df_pho)
        run_network_diagnostics(idx=net.idx, W_global=sys_c.W_global, tf_mat=sys_c.tf_mat, kin_input=kin,
                                df_kin=net.df_kin, df_tf=net.df_tf_model, df_prot=prot, df_pho=pho, df_rna=rna,
                                output_dir=str(out), logger=logger)
    logger.info("[Conditions] Drive knots, initial states and network diagnostics of %d conditions in %s/",
                len(problem_def.conditions), _conds.FOLDER)


def _condition_outputs(args, problem_def, theta, df_prot, df_rna, df_pho, df_pho_states) -> dict:
    """After the fit of a multi-condition run: every output of one trajectory, per condition, from the condition's
    own System at θ̂ (its drive, initial state and declared perturbations; ``conditions_run.system_at``), into
    ``conditions/<id>/`` (issue #82).

    Returns:
        dict: ``trajectories`` (the rows of model_trajectories.csv, one block per condition with its ``condition``),
        ``dense`` (model_trajectories_dense.csv likewise, or None), ``frechet`` (every condition's series, keyed
        ``<condition>/<series>``, for the run's selection row) and ``frechet_by_condition``.
    """
    from phoskintime.common.results import update_metadata
    from phoskintime.networkmodel.run import conditions_run as _conds
    from phoskintime.networkmodel.run.export import trajectory_table
    from phoskintime.networkmodel.sim.trajectory import simulate_state_series

    idx = problem_def.idx
    traj, dense, by_cond, written = [], [], {}, {}
    pooled = {"prot": {}, "rna": {}, "phospho": {}}
    n_dense = int(getattr(args, "dense_trajectory_points", 0) or 0)
    for cond, part, _ov in _conds.parts(problem_def):
        out = _conds.condition_dir(args.output_dir, cond.id)
        written[str(cond.id)] = str(out.relative_to(Path(args.output_dir)))
        prot, rna, pho, pho_states = _conds.frames(cond.id, df_prot, df_rna, df_pho, df_pho_states)
        sys_c = _conds.system_at(part, theta)
        # the condition's own time axis (the times it observed, with the baselines), as its objective solves it
        grids = _conds.condition_times((args.time_points_protein, args.time_points_rna, args.time_points_phospho),
                                       (prot, rna, pho), getattr(sys_c, "baseline_times", None))
        with sys_c.hold():
            dfp, dfr, dfph = simulate_and_measure(sys_c, idx, *grids)
        br = frechet_by_series((prot, rna, pho), (dfp, dfr, dfph))
        by_cond[str(cond.id)] = br
        for key, scores in br.items():
            pooled[key].update({f"{cond.id}/{name}": v for name, v in scores.items()})
        _drive_outputs(sys_c, idx, prot, rna, pho, str(out))
        run_trajectory_feature_export(df_prot_pred=dfp, df_rna_pred=dfr, df_pho_pred=dfph, df_prot_obs=prot,
                                      df_rna_obs=rna, df_pho_obs=pho, output_dir=str(out), logger=logger)
        _goodness_of_fit(args, (prot, rna, pho), (dfp, dfr, dfph), str(out))
        _steady_state_outputs(sys_c, idx, str(out))
        states = simulate_state_series(sys_c, idx, pho_states, *grids)
        traj.append(_conds.with_condition(trajectory_table(prot, rna, pho, dfp, dfr, dfph, state_series=states),
                                          cond.id))
        if n_dense > 0:
            table, _grid = dense_trajectory_table(sys_c, idx, args, n_dense)
            dense.append(_conds.with_condition(table, cond.id))
        terms = part.terms(theta)
        (out / "picked_objectives.json").write_text(json.dumps(
            {"condition": str(cond.id), "data_term": float(terms["data_term"]),
             **{k: float(v) for k, v in terms["breakdown"].items()}}, indent=2), encoding="utf-8")
        logger.info("[Conditions] %s: data term %.10g at θ̂; outputs in %s", cond.id, float(terms["data_term"]), out)
    update_metadata(args.output_dir, {"conditions_run": _conds.record(problem_def, theta, written)})
    return {"trajectories": pd.concat(traj, ignore_index=True), "frechet": pooled, "frechet_by_condition": by_cond,
            "dense": pd.concat(dense, ignore_index=True) if dense else None}


def main():
    """Run the networkmodel entry point.

    Parses the command line (``parse_runtime_args``), sets the parameterisation, checks that posterior sampling is
    allowed, creates the result directory, then loads the inputs, builds the System, bounds and prior, fits in sbmlsim,
    runs the requested profile likelihoods, Laplace posterior and sensitivity analysis, and exports the picked
    solution and its diagnostics to ``args.output_dir``.

    Raises:
        ValueError: When inputs are inconsistent or unsupported (e.g. an unknown model code, posterior sampling
            without the log_fc_gaussian observation model, mismatched bound shapes).
    """
    args, config_defaults = parse_runtime_args()
    from phoskintime.networkmodel.model import parameterisation as _param_mode

    _param_mode.set_mode(str(getattr(args, "parameterisation", "softplus")))  # T1.1, before any raw-coordinate use
    check_posterior_disabled(args)
    if str(getattr(args, "fit_engine", "sbmlsim")) == "pypesto":  # before any work: the engine must be installed
        from phoskintime.networkmodel.fit.fit_pypesto import available as _pypesto_available

        _reason = _pypesto_available()
        if _reason:
            raise SystemExit(_reason)
    args = initialize_run_contract(args)
    _record_study(args.output_dir)
    _import_runtime_dependencies()

    # The monitoring of the run: one sbmlsim reporter for every activity below this point (the fit's own repeats
    # included) and the events as progress.jsonl in the run directory, which something outside the process can
    # follow while it works. Entered here, once the run directory exists, rather than wrapped around the body,
    # which is one long sequence; its exit is registered with atexit like _close_log_handlers, and later than it,
    # so it runs first and the logging streams are unwrapped before the handlers close.
    from phoskintime.config.progress import monitoring as _monitoring

    _monitor = _monitoring(args.output_dir, value=getattr(args, "progress", None), log=logger)
    _monitor.__enter__()
    atexit.register(_monitor.__exit__, None, None, None)

    # logger.info Arguments
    logger.info("============================================================")
    logger.info("PhosKinTime Global Model")
    logger.info("------------------------------------------------------------")
    logger.info(f"Application        : {args.app_name}")
    logger.info(f"Version            : {args.version}")
    logger.info(f"Available Models   : {args.available_models}")
    logger.info("------------------------------------------------------------")
    logger.info(f"Parent Package     : {args.parent_package}")
    logger.info(f"Citation           : {args.citation}")
    logger.info(f"DOI                : {args.doi}")
    logger.info(f"Source Code        : {args.github_url}")
    logger.info(f"Documentation      : {args.docs_url}")
    logger.info("============================================================")

    logger.info("[Solver] Using the SBML model with libroadrunner (CVODE)")

    from phoskintime.networkmodel.model import mechanism as _mechanism_log

    if args.model_code not in _mechanism_log.MODEL_CODES.values():
        raise ValueError(f"Unknown MODEL value in config file: {args.model_code}")
    _mech_log = _mechanism_log.for_run(str(getattr(args, "mechanism", "") or ""), int(args.model_code))
    logger.info("[Model] Mechanism %s (family %s, forms %s): %s", _mech_log.name, _mech_log.family,
                _mech_log.forms.sets, _mech_log.path)
    _drive_in = (getattr(_mech_log, "inputs", None) or {}).get("kinase_drive")
    if _drive_in is not None and getattr(_drive_in, "origin", None):  # T2.2: a prescribed curve (ptmcurve), recorded
        from phoskintime.common.results import update_metadata as _um
        from phoskintime.networkmodel.model.inputs import record as _input_record

        _um(args.output_dir, {"kinase_drive_input": _input_record(_drive_in)})
        logger.info("[Model] Kinase drive: %s curves (%s %s) of the bundle %s for %s; a prescribed input, not data",
                    _drive_in.origin["curve"], _drive_in.origin["package"], _drive_in.origin["version"],
                    _drive_in.origin["bundle"], ", ".join(_drive_in.origin["series"]))

    logger.info(f"[Args] Output directory: {args.output_dir}")
    logger.info(f"[Args] Number of cores: {args.cores}")
    logger.info(f"[Args] Seed: {args.seed}")
    logger.info(f"[Args] Lambda prior: {args.lambda_prior}")
    logger.info(f"[Args] Lambda protein: {args.lambda_protein}")
    logger.info(f"[Args] Lambda RNA: {args.lambda_rna}")
    logger.info(f"[Args] Lambda phospho: {args.lambda_phospho}")
    logger.info(f"[Args] Network preprocessing enabled: {args.enable_network_preprocessing}")

    # 1) Inputs → network → System: the one path shared with the rebuild (PosteriorObjective.build_run_system).
    from phoskintime.common.results import update_metadata
    import phoskintime.networkmodel.data.io as _nm_io
    from phoskintime.networkmodel.fit.posterior_objective import build_run_system, live_settings
    from phoskintime.networkmodel.data.tf_orphans import run_record

    def _preprocess(df_kin, df_tf, df_prot, df_pho, df_rna):
        """Network preprocessing (``networkpruning``) of the kinase network; returns the pruned kinase table."""
        from phoskintime.networkpruning import NetworkPreprocessingConfig, preprocess_networkmodel_frames
        import dataclasses as _dc

        prep_config = NetworkPreprocessingConfig.from_args(args)
        if getattr(args, "network_preprocessing_keep_self_loops", False):
            prep_config = _dc.replace(prep_config, prune_self_loops=False)
        n_kin_before = len(df_kin)
        df_kin, _ = preprocess_networkmodel_frames(df_kin, df_tf, df_prot, df_pho, df_rna, config=prep_config,
                                                   output_dir=args.output_dir, logger=logger)
        worker_net_dir = Path(args.output_dir) / "networkpruning"
        worker_net_dir.mkdir(parents=True, exist_ok=True)
        worker_net_path = worker_net_dir / "pruned_network_for_workers.csv"
        df_kin.to_csv(worker_net_path, index=False)
        args.preprocessed_kinase_net = str(worker_net_path)
        logger.info("[NetworkPreprocessing] Kinase triplets retained: %d → %d", n_kin_before, len(df_kin))
        return df_kin

    net = build_run_system(args, {}, live_settings(args),
                           preprocess=_preprocess if args.enable_network_preprocessing else None, log=logger)
    # Provenance of the external KinOpt/TFOpt (and CollecTRI) files (sha256, workbook summary, per-start ensemble, or
    # "priors: none" when absent; phoskintime/common/external_results.py), the input counts (N37) and the scaling (N7).
    update_metadata(args.output_dir, {"external_results": list(_nm_io.EXTERNAL_RESULTS_PROVENANCE),
                                      "inputs_report": {**dict(_nm_io.INPUT_REPORT), **net.report},
                                      "scaling": {k: dict(v) for k, v in _nm_io.SCALING_REPORT.items()},
                                      "regulators": run_record(net.tf_info)})
    # S7 (issue #79): the input set's own records -- inputs/dataset_manifest.json (every file with its sha256, the
    # time grids, the tools) and inputs/validation_report.json (the rules of DATA_SCHEMA.md) -- with the manifest's
    # hash in metadata.json "dataset", so two runs are compared by one hash.
    if _nm_io.LAST_DATASET is not None:
        from phoskintime.networkmodel.data.dataset import write_input_records

        update_metadata(args.output_dir, {"dataset": write_input_records(args.output_dir, _nm_io.LAST_DATASET)})
    idx, df_kin, df_tf_model = net.idx, net.df_kin, net.df_tf_model
    df_prot, df_rna, df_pho, kin_in = net.df_prot, net.df_rna, net.df_pho, net.kin_in
    W_global, tf_mat, sys = net.W_global, net.tf_mat, net.sys
    weight_cfg = net.weight_cfg
    # Several experimental conditions (issue #82, V49): the shared System holds the first condition's drive and
    # initial state, so every output of one drive or one trajectory is written per condition instead
    # (phoskintime.networkmodel.run.conditions_run); with one condition `_multi` is False and nothing changes.
    _multi = len(tuple(getattr(net, "conditions", ()) or ())) > 1

    # N7: the scaled observations used by the fit are saved with the run (raw input files are untouched).
    _obs_dir = os.path.join(args.output_dir, "observations_scaled")
    os.makedirs(_obs_dir, exist_ok=True)
    for _name, _df in (("protein", df_prot), ("rna", df_rna), ("phospho", df_pho)):
        _df.drop(columns=["w"], errors="ignore").to_csv(os.path.join(_obs_dir, f"{_name}.csv"), index=False)

    observed_kinases = set(net.df_prot_raw.loc[net.df_prot_raw["protein"].isin(idx.kinases), "protein"].unique())
    missing_kinases = [k for k in idx.kinases if k not in observed_kinases]
    logger.info(f"[KinaseInput] Initialized with {len(idx.kinases)} kinases | "
                f"Observed trajectories: {len(idx.kinases) - len(missing_kinases)} / {len(idx.kinases)}")
    if missing_kinases:
        logger.warning(f"[KinaseInput] {len(missing_kinases)} kinases have NO observed protein FC "
                       f"(defaulting to 1.0 driver): {missing_kinases[:25]}"
                       + (" ..." if len(missing_kinases) > 25 else ""))
    logger.info(f"[Index] Model proteins: {len(idx.proteins)} | Kinases: {len(idx.kinases)} | "
                f"Total sites: {idx.total_sites}")
    logger.info("[Weights] Protein weighting scheme: %s", weight_cfg["protein"])
    logger.info("[Weights] RNA weighting scheme: %s", weight_cfg["rna"])

    if not _multi:  # several conditions: per condition, once the problem is built (_condition_inputs)
        run_network_diagnostics(idx=idx, W_global=W_global, tf_mat=tf_mat, kin_input=kin_in, df_kin=df_kin,
                                df_tf=df_tf_model, df_prot=df_prot, df_pho=df_pho, df_rna=df_rna,
                                output_dir=args.output_dir, logger=logger)

    # Network matrices with labels: W (site × kinase), the TF matrix (target × TF), the kinase drive knots.
    site_labels_arr = np.array([f"{p}_{s}" for i, p in enumerate(idx.proteins) for s in idx.sites[i]])
    w_coo = W_global.tocoo()
    pd.DataFrame({"Site": site_labels_arr[w_coo.row], "Kinase": np.array(idx.kinases)[w_coo.col],
                  "Weight": w_coo.data}).to_csv(os.path.join(args.output_dir, "network_W_global.csv"), index=False)
    tf_coo = tf_mat.tocoo()
    protein_labels_arr = np.array(idx.proteins)
    pd.DataFrame({"Target": protein_labels_arr[tf_coo.row], "Source_TF": protein_labels_arr[tf_coo.col],
                  "Weight": tf_coo.data}).to_csv(os.path.join(args.output_dir, "network_tf_mat.csv"), index=False)
    _write_dropped_edges(args.output_dir, getattr(net, "tf_info", None) or {}, set(idx.proteins))
    if not _multi:  # several conditions: each condition's own drive knots (_condition_inputs)
        pd.DataFrame(kin_in.Kmat, index=idx.kinases, columns=[f"t_{t}" for t in kin_in.grid]).to_csv(
            os.path.join(args.output_dir, "network_kinase_inputs.csv"))
    logger.info("[Output] Exporting network matrices with labels.")

    if args.use_initial_condition_from_data and not _multi:  # several conditions: per condition (_condition_inputs)
        _dump_y0(sys, args.output_dir)
        logger.info("[Model] Initial conditions set from data.")
    if sys.ic_policy == "steady_state_all":
        logger.info("[Model] initial_condition_policy %s: the fit starts every solve at the steady state of its "
                    "parameters (tolerance %g).", sys.ic_policy, sys.steady_state_tol)

    # 2) The problem (phoskintime.networkmodel.fit.problem.build_problem, the builder every rebuild uses too): loss data on the solver
    # time grid with its baselines, the design bounds, the zero-influence mask (N24), the start θ and the names.
    from phoskintime.networkmodel.fit import problem as _pm

    lambdas = {
        "protein": args.lambda_protein,
        "rna": args.lambda_rna,
        "phospho": args.lambda_phospho,
        "prior": args.lambda_prior
    }
    logger.info(f"[Scan] Using lambdas: {lambdas}")
    problem_def = _pm.build_problem(net, live_settings(args), lambdas=lambdas,
                                    optimizer="sbmlsim least_squares", max_iter=0, tol=1e-6, seed=args.seed, log=logger)
    loss_data, mode = problem_def.loss_data, problem_def.data_mode
    slices, custom_bounds = problem_def.layout, problem_def.custom_bounds
    args.baseline_times = dict(sys.baseline_times)  # recorded in effective_settings (rebuilds read the run's own)
    logger.info(
        "[GlobalObjective] Loss data mapped with %s state layout; phospho rows=%d; lambda_phospho=%g",
        loss_data.get("state_layout", "standard"),
        int(loss_data.get("n_ph", 0)),
        float(args.lambda_phospho),
    )
    if float(args.lambda_phospho) == 0.0 and int(loss_data.get("n_ph", 0)) > 0:
        logger.warning("[GlobalObjective] Phospho data are present but --lambda-phospho is zero.")

    from phoskintime.networkmodel.utils import WEIGHT_SET_NOTE, ZERO_INFLUENCE_LABEL

    _zi, _zi_names = problem_def.zero_influence, problem_def.zero_influence["names"]
    _unused = tuple(_zi.get("unused_by_mechanism") or ())
    _held = tuple(_zi.get("held_by_mechanism") or ())
    _derived = tuple(_zi.get("derived_by_mechanism") or ())
    for _n in _zi_names:
        _why = (f"all edge weights <= {_zi['threshold']:g}" if _n.startswith("c_k[")
                else "read by no formula of the mechanism file" if _n.split("[")[0] in _unused
                else "computed at t0 by the mechanism file (initial = ...)" if _n.split("[")[0] in _derived
                else "protein without phosphosites; E_i acts only on site states")
        if _n.startswith("c_k[") and _n[4:-1] in _zi["c_k_weight_set"]:
            _why += f"; {WEIGHT_SET_NOTE}"
        logger.warning("[Identifiability] %s: %s (%s; fixed at its start value).", _n, ZERO_INFLUENCE_LABEL, _why)
    _basal = [f"{p}_{s}" for p, s in (getattr(idx, "no_kinase_sites", None) or ())]
    for _s in _zi["sites_without_kinase_inflow"]:
        if _s in _basal:
            logger.warning("[Identifiability] site %s has no kinase inflow (all edge weights <= %g): its inflow is "
                           "a fitted basal rate of an unknown kinase, k_basal[%s] (sites_without_kinase = 'basal', "
                           "N32).", _s, _zi["threshold"], _s)
        else:
            logger.warning("[Identifiability] site %s has no kinase inflow (all edge weights <= %g); its Dp_i only "
                           "sets the decay of its initial value (N24).", _s, _zi["threshold"])
    from phoskintime.common.results import update_metadata as _upd_meta

    _upd_meta(args.output_dir, {"zero_influence": {
        "threshold": _zi["threshold"], "rule": "c_k: |W| <= threshold * max(1, max|W|) counts as no edge and no TF output "
                                          "via the driver map; E_i: protein without phosphosites",
        "label": ZERO_INFLUENCE_LABEL, "fixed_parameters": _zi_names,
        "set_by_kinopt_weight": [f"c_k[{k}]" for k in _zi["c_k_weight_set"]], "set_by_kinopt_weight_note": WEIGHT_SET_NOTE,
        "sites_without_kinase_inflow": _zi["sites_without_kinase_inflow"],
        "sites_with_basal_rate": _basal,  # N32: k_basal[<site>], the basal rate of an unknown kinase
        "unused_by_mechanism": list(_unused), "held_by_mechanism": list(_held),
        "derived_by_mechanism": list(_derived)}})
    # where each parameter's value comes from (owner decision Q7): parameter_provenance.csv (the bundle's table
    # parameter_provenance) and the counts per label
    from phoskintime.networkmodel.fit.problem import value_provenance as _value_provenance
    from phoskintime.networkmodel.model import provenance as _prov

    _prov_rows = _value_provenance(problem_def)
    _prov.frame(_prov_rows).to_csv(Path(args.output_dir) / _prov.FILE, index=False)
    _upd_meta(args.output_dir, {"value_provenance": _prov.counts(_prov_rows)})
    _smooth = getattr(getattr(problem_def.sys, "kin", None), "smoothing", None)
    if _smooth:  # λ option 2: the λ chosen per kinase (GCV or fixed), its edf and number of points
        _upd_meta(args.output_dir, {"kinase_drive_smoothing": _smooth})
    # [[bounds]] / bounds_table (model.bound_select): what each entry matched, and the parameters it changed
    _clamped = (problem_def.bound_record or {}).get("start_clamped")
    if _clamped:  # owner decision 2026-12-22: starts outside their bounds, moved to the nearer edge
        _upd_meta(args.output_dir, {"start_clamped": _clamped})
    _ov = (problem_def.bound_record or {}).get("overrides")
    if _ov is not None:
        _upd_meta(args.output_dir, {"bounds_overrides": _ov})
        for _n in _zi.get("fixed_by_bounds") or ():
            logger.info("[Bounds] %s: fixed by [[bounds]] / bounds_table (not estimated).", _n)
    # the model's conservation laws (left null space of the stoichiometry; model.conservation): the steady-state
    # method follows them (sim.simulate_sbml.SbmlModel.steady_state)
    from phoskintime.networkmodel.sim.simulate_sbml import model_of as _model_of
    from phoskintime.networkmodel.sim.steady import SteadyStateOptions as _SSO, label as _ss_label

    _laws = _model_of(problem_def.sys).conservation_laws
    _upd_meta(args.output_dir, {"model": {"conservation_laws": _laws, "steady_state_method": _ss_label(
        _SSO.of(problem_def.sys).method, len(_laws))}})
    logger.info("[Model] %d conservation law(s)%s", len(_laws),
                "; steady states keep the totals of the initial state" if _laws else "")

    _removed = dict(getattr(problem_def.sys, "removed_groups", None) or {})
    if _removed:  # V73 (2): groups with no structural effect in this network, not in θ (absent otherwise)
        import numpy as _np

        _upd_meta(args.output_dir, {"removed_parameters": {
            g: {"reason": why, "estimated": False,
                "value": [float(v) for v in _np.atleast_1d(getattr(problem_def.sys, g, []))] or None}
            for g, why in _removed.items()}})
    theta0, xl, xu = problem_def.theta_start, problem_def.lower, problem_def.upper
    _record_effective_settings(args, custom_bounds, slices, xl, xu, weight_cfg)

    logger.info("[Optimizer] theta0.shape=%s xl.shape=%s xu.shape=%s", theta0.shape, xl.shape, xu.shape)
    if theta0.shape != xl.shape or theta0.shape != xu.shape:
        raise ValueError(f"theta0/xl/xu shape mismatch: {theta0.shape}, {xl.shape}, {xu.shape}")
    for _name, _sl in slices.items():
        logger.info("[Optimizer] theta group %-8s slice=(%d,%d) size=%d", _name, _sl.start, _sl.stop,
                    _sl.stop - _sl.start)

    opt_proteins, opt_sites, opt_kinases = get_optimized_sets(idx, slices, xl, xu)

    logger.info(f"[Optimized] Proteins with free vars: {len(opt_proteins)} / {idx.N}")
    logger.info(f"[Optimized] Sites with free Dp_i:  {len(opt_sites)} / {idx.total_sites}")
    logger.info(f"[Optimized] Kinases with free c_k: {len(opt_kinases)} / {len(idx.kinases)}")

    # PRIOR-A: the objective prior from the priors file, resolved per parameter against the design bounds and written
    # to priors_resolved.csv (phoskintime.networkmodel.fit.problem.fit_prior); it completes the θ layout (fitted hyperparameters).
    nm_prior = _pm.fit_prior(problem_def, args, output_dir=args.output_dir, log=logger)
    from phoskintime.networkmodel.model import parameterisation as _param

    theta0, xl, xu = problem_def.theta_start, problem_def.lower, problem_def.upper
    parameter_names = problem_def.parameter_names
    _n_obs = problem_def.prior_record["n_obs"]

    def _simulate_current(theta):
        """Measured output tables at the current parameters."""
        return simulate_and_measure(
            sys,
            idx,
            args.time_points_protein,
            args.time_points_rna,
            args.time_points_phospho,
        )

    n_protein_obs = int(loss_data.get("n_p", 0))
    n_rna_obs = int(loss_data.get("n_r", 0))
    n_phospho_obs = int(loss_data.get("n_ph", 0))
    n_total_obs = n_protein_obs + n_rna_obs + n_phospho_obs

    n_protein_entities = int(df_prot["protein"].nunique()) if "protein" in df_prot.columns else 0
    n_rna_entities = int(df_rna["protein"].nunique()) if "protein" in df_rna.columns else 0

    if {"protein", "psite"}.issubset(df_pho.columns):
        n_phospho_sites = int(df_pho[["protein", "psite"]].drop_duplicates().shape[0])
    elif "psite" in df_pho.columns:
        n_phospho_sites = int(df_pho["psite"].nunique())
    else:
        n_phospho_sites = 0

    n_protein_times = int(df_prot["time"].nunique()) if "time" in df_prot.columns else 0
    n_rna_times = int(df_rna["time"].nunique()) if "time" in df_rna.columns else 0
    n_phospho_times = int(df_pho["time"].nunique()) if "time" in df_pho.columns else 0

    logger.info(
        "[Data] Loss observations: "
        "%d protein rows, %d RNA rows, %d phospho rows | Total %d observation rows",
        n_protein_obs,
        n_rna_obs,
        n_phospho_obs,
        n_total_obs,
    )

    logger.info(
        "[Data] Loss entities: "
        "%d protein entities × %d time points, "
        "%d RNA entities × %d time points, "
        "%d phosphosites × %d time points",
        n_protein_entities,
        n_protein_times,
        n_rna_entities,
        n_rna_times,
        n_phospho_sites,
        n_phospho_times,
    )


    if _multi:
        # issue #82: the steps that read one trajectory are refused before any fit, naming the setting to turn off
        from phoskintime.networkmodel.run import conditions_run as _conds

        _refused = _conds.refused_steps(args, problem_def, nm_prior)
        if _refused:
            raise SystemExit(f"This run has {len(problem_def.conditions)} experimental conditions "
                             f"({', '.join(str(c.id) for c in problem_def.conditions)}), and these settings cannot "
                             "run per condition: " + "; ".join(_refused) + ".")
        _condition_inputs(args, problem_def, net)

    # The fit (PHASE_FINAL_ADD4/ADD6): the run's PEtab problem fitted in sbmlsim (networkmodel.fit.fit_sbmlsim);
    # what has no PEtab form is refused before any fit, the V29 pilot's included.
    from phoskintime.networkmodel.fit import engine as _engine
    from phoskintime.networkmodel.run.run_settings import load_run_settings as _lrs

    _fs = _engine(str(getattr(args, "fit_engine", "sbmlsim")))
    _why = _fs.unsupported(problem_def, _lrs(args.output_dir))
    if _why:
        raise SystemExit("This run cannot be fitted: " + "; ".join(_why) + " has no form in the run's PEtab problem.")

    theta_start = theta0  # first start of the fit
    _fix_flat_unobserved(args, problem_def, net, theta0)  # V29: flat from the start: fixed, not fitted
    _unobs = _unobserved_rate_prior(args, problem_def, net, theta0)  # V29
    if _unobs is not None:
        nm_prior, theta_start = _unobs
        _pm.write_resolved_prior(problem_def, args.output_dir, with_centre=False)
    if nm_prior.pools("empirical_bayes"):
        # PHASE_FINAL_ADD7 item 6: the outer loop around sbmlsim fits and sbmlsim's Laplace variances
        nm_prior, theta_start = _empirical_bayes_pooling_sbmlsim(args, problem_def, theta0)
        _pm.write_resolved_prior(problem_def, args.output_dir, with_centre=False)
    problem_def.theta_start = np.asarray(theta_start, dtype=np.float64)

    # The model specification (model_spec/), written once before the fit: what every rebuild needs (the inputs with
    # sha256, the recorded settings, bounds, mask, names, θ_start). Process-parallel multistart workers rebuild from it
    # and check the objective at θ_start.
    from phoskintime.networkmodel.run.run_settings import load_run_settings as _load_run_settings

    _inputs = {k: getattr(args, k, "") for k in _pm.INPUT_KEYS
               if k != "collectri" or getattr(args, "tf_sign_source", "beta") == "network"}
    _spec_dir = _pm.write_model_spec(
        problem_def, args.output_dir, inputs=_inputs, settings=_load_run_settings(args.output_dir),
        switches={"normalize_fc_steady": args.normalize_fc_steady,
                  "use_initial_condition_from_data": args.use_initial_condition_from_data},
        preprocessed_kinase_net=getattr(args, "preprocessed_kinase_net", "") or None,
        prior_file=problem_def.prior_file, cores=int(args.cores),
        objective_at_start=None)
    logger.info("[Output] Model specification: %s", _spec_dir)

    ms = _run_fit_sbmlsim(problem_def, theta_start, args)
    _names = list(problem_def.parameter_names)
    best_x = ms["best"][_names].iloc[0].to_numpy(dtype=np.float64)
    best_f = float(ms["summary"].loc[ms["summary"]["selected_best"], "final_objective"].iloc[0])
    # DECISIONS_C1_FINAL item 2: the best kept repeats (up to 5, by objective) seed the data-only profile reference
    _ok = ms["summary"][ms["summary"]["success"].astype(bool)].sort_values("final_objective")
    _pars = ms["parameters"].set_index("start_id")[_names]
    _ms_solutions = np.asarray([_pars.loc[int(_sid)].to_numpy(dtype=np.float64) for _sid in _ok["start_id"].head(5)],
                               dtype=np.float64)
    loss_breakdown = dict(problem_def.terms(best_x)["breakdown"])
    from phoskintime.common.results import update_metadata as _update_metadata

    res = FitResult(X=np.asarray([best_x], dtype=float), F=np.asarray([[best_f]], dtype=float),
                    objective_value=float(best_f), params=np.asarray(best_x, dtype=float), data_mode=mode,
                    loss_breakdown=loss_breakdown)
    # θ̂ and the objective, data term and prior term at θ̂ (model_spec/theta_hat.npy, fit.json), written once; every
    # rebuild checks its objective against them (P2).
    _pm.write_fit(problem_def, args.output_dir, best_x, solutions=_ms_solutions)

    profile_summary = None  # pre-merge item 5: profile results feed the identifiability labels
    profile_reference = None  # DECISIONS_C1 item 1: data-only reference optimum and threshold
    profile_refinement = None  # DECISIONS_C1_REFINE A: reference refinement rounds
    if args.profile_likelihood and args.profile_indices.strip():
        try:
            logger.info("[Profile] Profile likelihood requested for indices: %s", args.profile_indices)

            if args.profile_indices.strip().lower() == "all":  # every free parameter
                from phoskintime.networkmodel.analysis.milestone_profiles import free_indices

                profile_indices = free_indices(Path(args.output_dir))
            else:
                profile_indices = [int(x) for x in args.profile_indices.split(",") if x.strip()]

            # PHASE_FINAL_ADD4: the profiles in sbmlsim (adaptive walk, PhosKinTime's reference, threshold and
            # refinement rules; phoskintime.networkmodel.uncertainty.profiles_sbmlsim); sbmlsim's walk chooses its own steps.
            from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import run_profiles as _run_profiles_sbmlsim

            with _activity("profiles", f"profile likelihood, {len(profile_indices)} parameters",
                           total=len(profile_indices), workers=int(args.cores)):
                profile_result = _run_profiles_sbmlsim(args.output_dir, profile_indices, cores=int(args.cores))
            _update_metadata(args.output_dir, {"profiles": {
                "engine": "sbmlsim", **profile_result["walk"],
                "refinement_rounds": profile_result["refinement"]["rounds"]}})

            logger.info(
                "[Profile] Profile likelihood complete | rows=%d | output_dir=%s",
                len(profile_result["summary"]),
                profile_result["output_dir"],
            )
            profile_summary = profile_result["summary"]
            profile_reference = profile_result.get("reference")
            profile_refinement = profile_result.get("refinement")

        except Exception:
            logger.exception("[Profile] Profile likelihood failed.")

    laplace_ok = False
    if args.posterior_method in ("laplace", "mcmc"):  # the Laplace posterior in sbmlsim (gate checked at start)
        try:
            from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import run_posterior as _laplace

            _draws = int(args.posterior.get("laplace_draws", 1000))
            logger.info("[Posterior] Laplace approximation in sbmlsim (%d draws).", _draws)
            with _activity("posterior", f"Laplace posterior, {_draws} draws", workers=int(args.cores)):
                posterior_result = _laplace(args.output_dir, Path(args.output_dir) / "posterior", draws=_draws,
                                            seed=int(args.seed), cores=int(args.cores))
            laplace_ok = True
            _update_metadata(args.output_dir, {"posterior": posterior_result["diagnostics"]})
            logger.info("[Posterior] Laplace: clean %s; contraction labels %s",
                        posterior_result["diagnostics"]["clean"],
                        posterior_result["summary"]["identifiability"].value_counts().to_dict())
        except Exception:
            logger.exception("[Posterior] Laplace posterior failed.")
    if args.posterior_method == "mcmc":  # zeus from the Laplace posterior (phoskintime.networkmodel.uncertainty.posterior_zeus), in-process
        if not laplace_ok:
            logger.error("[Posterior] MCMC skipped: it starts from the Laplace posterior, which failed.")
        else:
            try:
                from phoskintime.networkmodel.uncertainty.posterior_zeus import run_mcmc

                mcmc = run_mcmc(args.output_dir, dict(args.mcmc), log=logger)
                _update_metadata(args.output_dir, {"posterior_mcmc": mcmc})
            except Exception:
                logger.exception("[Posterior] MCMC failed.")

    # 10) The objective of the kept fit, with the data mode (scalar_objective.csv, mode_metadata.json).
    X = res.X
    F = res.F
    write_scalar_result_tables(args.output_dir, mode, F.reshape(-1),
                               objective_backend="sbmlsim least_squares (phoskintime.networkmodel.fit.fit_sbmlsim)")
    logger.info("[Output] Saved the scalar objective table.")

    # Rows of one state (the MS input's State column, data.io) are fitted against their pattern (data.cache) and are
    # in the objective's residual table; the per-series outputs below pair an observation with the site's marginal
    # prediction by (protein, psite, time), so they read the marginal rows only (state series: bundle contract 1.4).
    # model_trajectories.csv carries them as series of their own (sim.trajectory.measure_state_series, the objective's
    # arithmetic; the column state_pattern), after the marginal rows, which are unchanged.
    df_pho_states = df_pho.iloc[0:0]
    if "state" in df_pho.columns:
        _state_rows = df_pho["state"].fillna("").astype(str).str.strip().ne("")
        if _state_rows.any():
            logger.warning("[Output] %d phospho rows with a State are fitted; the residuals, the Fréchet distances and "
                           "the goodness of fit cover the site marginals only (model_trajectories.csv has the State "
                           "series too, with their state_pattern).", int(_state_rows.sum()))
        df_pho_states = df_pho[_state_rows].reset_index(drop=True)
        df_pho = df_pho[~_state_rows].drop(columns=["state"]).reset_index(drop=True)

    # 11) Fréchet distances of the kept fit (fit_sbmlsim keeps the start with the lowest PhosKinTime objective; there
    # is one kept vector): per layer, weighted by the lambdas into the total (optimization/frechet_selection.csv).
    theta_kept = X[0].astype(float)
    if _multi:
        # issue #82: every output of one trajectory, per condition, from the condition's own System at θ̂
        # (conditions/<id>/); the Fréchet distances of all conditions' series are listed together below
        _cond_out = _condition_outputs(args, problem_def, theta_kept, df_prot, df_rna, df_pho, df_pho_states)
        frechet_breakdown = _cond_out["frechet"]
    else:
        with sys.hold():  # the update and the simulation that reads it are one critical section (`System.hold`)
            sys.update(**unpack_params(theta_kept, slices))
            dfp_temp, dfr_temp, dfph_temp = _simulate_current(theta_kept)
        frechet_breakdown = frechet_by_series((df_prot, df_rna, df_pho), (dfp_temp, dfr_temp, dfph_temp))
    frechet_total = (args.lambda_protein * sum(frechet_breakdown["prot"].values())
                     + args.lambda_rna * sum(frechet_breakdown["rna"].values())
                     + args.lambda_phospho * sum(frechet_breakdown["phospho"].values()))

    logger.info("=" * 60)
    logger.info("FRECHET DISTANCE BREAKDOWN OF THE FIT")
    logger.info("=" * 60)
    logger.info(f"{'Modality':<10} | {'Protein/Site':<20} | {'Fréchet Dist':<12}")
    logger.info("-" * 60)
    for modality, scores in frechet_breakdown.items():
        # Sort by worst fit first to spot "ballooning" or "flat" issues
        for name, val in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"{modality:<10} | {name:<20} | {val:>12.6f}")
    logger.info("-" * 60)
    logger.info(f"TOTAL WEIGHTED FRECHET SCORE: {frechet_total:.6f}")
    logger.info("=" * 60)

    theta_best = theta_kept
    if nm_prior.n_hyper:
        _upd_meta(args.output_dir, {"priors_fitted_hyperparameters": {
            h["parameter"]: float(_param.to_physical_np(theta_best[problem_def.n_model + j], "logaddexp",
                                                        index=problem_def.n_model + j))
            for j, h in enumerate(nm_prior.hyper_rows)}})
    params = unpack_params(theta_best[: max(sl.stop for sl in slices.values())], slices)

    with sys.hold():      # the update and what reads the System after it are one critical section
        sys.update(**params)

        if getattr(sys, "ic_policy", "data") == "steady_state_all" and not _multi:
            _record_pre_equilibration(args.output_dir, sys, idx)
    if getattr(sys, "ic_policy", "data") == "steady_state_all" and _multi:  # each condition's own (V62)
        _record_pre_equilibration_conditions(args.output_dir, problem_def, theta_best, idx)

    if args.sensitivity and _multi:
        # KNOWN_ISSUES V58: one analysis per condition, each on the condition's own System, into conditions/<id>/
        def _by_observable(sys_c, folder):
            try:
                _sensitivity_by_observable(args, sys_c, idx, output_dir=folder)
            except Exception as exc:  # noqa: BLE001 - an addition: it never stops a run
                logger.error("[Sensitivity] By observable (%s): not written (%s: %s)", folder, type(exc).__name__,
                             exc)

        _conds.sensitivity(args, problem_def, theta_best, params, run=run_sensitivity_analysis,
                           by_observable=(_by_observable if _as_bool(getattr(args, "sensitivity_by_observable",
                                                                             False)) else None))
    elif args.sensitivity:
        run_sensitivity_analysis(
            sys=sys,
            idx=idx,
            fitted_params=params,
            output_dir=args.output_dir,
            metric=args.sensitivity_metric,
            seed=args.seed,
        )
        # the opt-in second analysis, per parameter and observable; it adds a file and changes none
        if _as_bool(getattr(args, "sensitivity_by_observable", False)):
            try:
                _sensitivity_by_observable(args, sys, idx)
            except Exception as exc:  # noqa: BLE001 - an addition: it never stops a run
                logger.error("[Sensitivity] By observable: not written (%s: %s)", type(exc).__name__, exc)

    if not _multi:  # several conditions: written per condition above (_condition_outputs)
        _drive_outputs(sys, idx, df_prot, df_rna, df_pho, args.output_dir)
        logger.info("[Model] System updated with optimized parameters.")
        # 12) Export picked solution
        dfp, dfr, dfph = _simulate_current(theta_best)

    p_out = {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in params.items()}
    with open(os.path.join(args.output_dir, "fitted_params_picked.json"), "w") as f:
        json.dump(p_out, f, indent=2)

    # N22 (P3 decision 5): parameters at a sampling-design bound are labelled, not reported as point estimates.
    from phoskintime.networkmodel.utils import design_rate_bounds, parameter_status

    _design_info = design_rate_bounds({"protein": args.time_points_protein, "rna": args.time_points_rna,
                                       "phospho": args.time_points_phospho})
    # Pre-merge item 5: identifiability from profile likelihoods when they were run, else "not assessed".
    # P1: one report (labels with the unstable-reference override, intervals, rebuild check, fit-inside verdict),
    # shared with the milestone profiles (phoskintime.networkmodel.analysis.milestone_profiles).
    from phoskintime.networkmodel.utils import identifiability_report

    # Review m3: the worker rebuilds the objective; its data-only value at theta-hat must equal the fit's data
    # terms (total - prior). A mismatch means the rebuild differs from the fit (then the labels are not trusted).
    _bd = getattr(res, "loss_breakdown", {}) or {}
    _ident_rep = identifiability_report(profile_summary, profile_reference, profile_refinement, parameter_names,
                                        theta_best, xl, xu, data_fit=float(best_f) - float(_bd.get("prior", 0.0)),
                                        n_obs_incl_baseline=n_total_obs)
    _ident, _ident_meta = _ident_rep["labels"], _ident_rep["meta"]
    _profile_info, _fit_gap = _ident_rep["profile_info"], _ident_rep["fit_gap"]
    for _bp in _ident_rep["better"]:
        logger.warning("[Identifiability] profile point beats the data-only reference: %s = %.6g (side %s), "
                       "objective %.10g, delta %.3g (not refitted)", _bp["parameter"],
                       _bp["grid_value_physical"], _bp["side"], _bp["objective"], _bp["delta"])
    if _ident_rep["rebuild_check"] is not None and not _ident_rep["rebuild_check"]["ok"]:
        logger.warning("[Identifiability] profile rebuild mismatch: data terms at theta-hat %.12g (fit) vs %.12g "
                       "(rebuild); every label set to 'not assessed'", _ident_rep["rebuild_check"]["data_terms_fit"],
                       _ident_rep["rebuild_check"]["data_terms_rebuild"])
    if len(_ident_rep["table"]):  # the same table as the milestone profiles' <run>_labels.csv
        os.makedirs(os.path.join(args.output_dir, "profiles"), exist_ok=True)
        _ident_rep["table"].to_csv(os.path.join(args.output_dir, "profiles", "identifiability_report.csv"),
                                   index=False)
    if getattr(problem_def.sys, "tf_latent_spec", None):  # V71: the latent TFs' curves, bands and knot labels
        from phoskintime.networkmodel.model import parameterisation as _Pl
        from phoskintime.networkmodel.run import latent_outputs as _lat_out
        from phoskintime.networkmodel.run.config import DRIVE_BASELINE_TAU, DRIVE_EXTRAPOLATION

        try:
            _lat_rec = _lat_out.write(args.output_dir, problem_def.sys, parameter_names,
                                      _Pl.to_physical_np(np.asarray(theta_best, float), "logaddexp"),
                                      labels=_ident, profile_info=_profile_info,
                                      extrapolation=DRIVE_EXTRAPOLATION, tau=float(DRIVE_BASELINE_TAU))
            if _lat_rec:
                _upd_meta(args.output_dir, {"latent_tfs": {**problem_def.sys.tf_latent_spec_record, **_lat_rec}
                                            if getattr(problem_def.sys, "tf_latent_spec_record", None)
                                            else _lat_rec})
                logger.info("[TF] latent TFs (unobserved): curves and knots in latent_tfs/ (band: %s)",
                            ", ".join(_lat_rec["bands"]) or "none")
        except Exception:
            logger.exception("[TF] latent TF outputs failed.")
    from phoskintime.networkmodel.fit import unobserved as _U

    _unobs_tfs = set(_U.unobserved_tfs(getattr(net, "tf_info", None), list(idx.proteins)))
    _unobs_names = [n for n in parameter_names if _U._entity(n)[1] in _unobs_tfs]
    param_status = parameter_status(parameter_names, theta_best, xl, xu, slices, _design_info,
                                    fixed_names=_zi_names, identifiability=_ident, profile_info=_profile_info,
                                    fit_gap=_fit_gap,
                                    fixed_notes={f"c_k[{k}]": WEIGHT_SET_NOTE for k in _zi["c_k_weight_set"]},
                                    unobserved=_unobs_names)
    if _unobs_names:  # V29: their profile widths (ln upper/lower; None: not profiled)
        import json as _json

        _meta_now = _json.loads((Path(args.output_dir) / "metadata.json").read_text(encoding="utf-8"))
        _upd_meta(args.output_dir, {"unobserved": {**(_meta_now.get("unobserved") or {}),
                                                   "profile_widths": _U.profile_widths(param_status, _unobs_names)}})
    if _ident_meta.get("profiles_run"):
        _fi = param_status[param_status["fit_inside_interval"].notna()]
        _ident_meta["fit_inside_interval"] = {
            "rule": "exact: (data-only objective at theta-hat_fit - f_ref) <= threshold, one verdict for every "
                    "free parameter (a profile is a minimum over the other parameters); false -> status/label "
                    "'; fitted value set by the prior', not a point estimate (DECISIONS_S3 item 1; KNOWN_ISSUES N30)",
            "data_fit_minus_f_ref": (None if _fit_gap is None else _fit_gap["data_fit"] - _fit_gap["f_ref"]),
            "n_evaluated": int(len(_fi)), "n_false": int((_fi["fit_inside_interval"] == False).sum()),  # noqa: E712
            "false": [r.parameter for r in _fi.itertuples() if r.fit_inside_interval is False]}
    for _r in param_status.itertuples():
        if _r.status != "interior" or _r.identifiability != "not assessed":
            logger.warning("[Identifiability] %s = %.4g: %s", _r.parameter, _r.value, _r.label)
    logger.info("[Identifiability] labels: %s", param_status["label"].value_counts().to_dict())
    _upd_meta(args.output_dir, {"parameter_status": {
        "rule": f"within {100 * 0.01:g} % (physical) of a bound; design bounds: k_min = -ln(1-delta)/T, "
                "k_max = -ln(delta)/dt_min; interior parameters: profile label or 'not assessed'",
        "design": _design_info,
        "counts": param_status["status"].value_counts().to_dict(),
        "label_counts": param_status["label"].value_counts().to_dict(),
        "identifiability": _ident_meta,
        "point_estimates": [r.parameter for r in param_status.itertuples() if r.is_estimate],
        "not_point_estimates": {r.parameter: r.label for r in param_status.itertuples() if not r.is_estimate},
        "table": "parameter_status.csv"}})

    run_parameter_diagnostics(
        params=params,
        idx=idx,
        slices=slices,
        theta=theta_best,
        lower=xl,
        upper=xu,
        output_dir=args.output_dir,
        logger=logger,
    )

    if not _multi:  # several conditions: per condition (_condition_outputs)
        run_trajectory_feature_export(
            df_prot_pred=dfp,
            df_rna_pred=dfr,
            df_pho_pred=dfph,
            df_prot_obs=df_prot,
            df_rna_obs=df_rna,
            df_pho_obs=df_pho,
            output_dir=args.output_dir,
            logger=logger,
        )

    # Write picked objective values. The fit returns a scalar F with
    # per-modality components captured from the scalar objective breakdown.
    scalar_score = float(np.asarray(F[0]).reshape(-1)[0])
    picked = {"scalar_score": scalar_score}
    picked.update({k: float(v) for k, v in getattr(res, "loss_breakdown", {}).items()})
    with open(os.path.join(args.output_dir, "picked_objectives.json"), "w") as f:
        json.dump(picked, f, indent=2)

    logger.info("[Loss] Picked scalar objective breakdown: %s", picked)

    if not _multi:  # several conditions: per condition (_condition_outputs)
        _goodness_of_fit(args, (df_prot, df_rna, df_pho), (dfp, dfr, dfph), args.output_dir)

    # No per-gene time-course figures. There was one per protein under timeseries_plots/ -- 206 of them on a
    # 206-gene benchmark run -- and nothing read them: not the run bundle, not the app, not the result-directory contract,
    # which names no figure. The Explorer and phoskintime-vis draw the same curves for any gene, with the
    # observed points and a hover, from model_trajectories.csv and the run's observations. The goodness-of-fit
    # figures, which the docs show and `plots/` carries, are written above.

    if not _multi:  # several conditions: per condition (_condition_outputs)
        _steady_state_outputs(sys, idx, args.output_dir)

    if _multi:
        # the parameter tables of the shared θ̂; model_trajectories.csv is the conditions' blocks, each with its
        # condition (bundle trajectories), and model_trajectories_dense.csv likewise (trajectories_dense)
        export_results(sys, idx, None, None, df_pho, None, None, None, args.output_dir, param_status=param_status,
                       trajectories=_cond_out["trajectories"])
        if _cond_out["dense"] is not None:
            _cond_out["dense"].to_csv(Path(args.output_dir) / "model_trajectories_dense.csv", index=False)
            logger.info("[Output] Dense trajectory of %d conditions: %d rows", len(problem_def.conditions),
                        len(_cond_out["dense"]))
    elif dfp is not None and dfr is not None and dfph is not None:
        from phoskintime.networkmodel.sim.trajectory import simulate_state_series

        state_series = simulate_state_series(sys, idx, df_pho_states, args.time_points_protein,
                                             args.time_points_rna, args.time_points_phospho)
        export_results(sys, idx, df_prot, df_rna, df_pho, dfp, dfr, dfph, args.output_dir,
                       param_status=param_status, state_series=state_series)
    if int(getattr(args, "dense_trajectory_points", 0) or 0) > 0 and not _multi:
        write_dense_trajectory(sys, idx, args, int(args.dense_trajectory_points))
    # the data the data-driven TFs read, beside the drive's value: not observations (they left the loss), so not in
    # model_trajectories.csv, whose readers score fc_obs against fc_pred
    if getattr(net, "driven_inputs", None) is not None:
        net.driven_inputs.to_csv(os.path.join(args.output_dir, "model_inputs.csv"), index=False)

    logger.info("[Done] Exported results saved.")

    # Display all parameters from the selected configuration class
    global_config = args.raw_config
    logger.info("=" * 80)
    logger.info("GLOBAL MODEL CONFIGURATION")
    logger.info("=" * 80)
    for key in dir(global_config):
        if not key.startswith('_'):  # Skip private/magic attributes
            value = getattr(global_config, key)
            logger.info(f"  {key:<40} = {value}")
    logger.info("=" * 80)

    # Display all parameters structured by type
    logger.info("=" * 80)
    logger.info("OPTIMIZED NETWORK PARAMETERS FOR PICKED SOLUTION")
    logger.info("=" * 80)

    # 1. Kinase Activities
    if 'c_k' in params:
        logger.info("Kinase Activities (c_k) [Fold-Change vs Prior]:")
        logger.info("-" * 80)
        for i, k_name in enumerate(sys.idx.kinases):
            val = params['c_k'][i]
            logger.info(f"  {k_name:<40} = {val:>12.6g}")

    # 2. Protein-Specific Rates
    rate_labels = {
        'A_i': 'Transcription Rates (A)',
        'B_i': 'RNA Degradation Rates (B)',
        'C_i': 'Translation Rates (C)',
        'D_i': 'Protein Degradation Rates (D, every state)',
        'E_i': 'Dephosphorylation Rates (E, one per protein, shared by its sites)'
    }

    for p_key, p_desc in rate_labels.items():
        if p_key in params:
            logger.info(f"{p_desc}:")
            logger.info("-" * 80)
            for i, p_name in enumerate(sys.idx.proteins):
                val = params[p_key][i]
                logger.info(f"  {p_name:<40} = {val:>12.6g}")

    # 3. Phosphatase Rates
    if 'Dp_i' in params:
        logger.info("Phospho-form Loss Rates (Dp, per site; does not return to the unphosphorylated pool):")
        logger.info("-" * 80)
        flat_idx = 0
        for i, p_name in enumerate(sys.idx.proteins):
            sites = sys.idx.sites[i]
            if not sites:
                continue
            for s_name in sites:
                val = params['Dp_i'][flat_idx]
                label = f"{p_name}_{s_name}"
                logger.info(f"  {label:<40} = {val:>12.6g}")
                flat_idx += 1

    # 4. Global Scalars
    if 'tf_scale' in params:
        logger.info("Global Parameters:")
        logger.info("-" * 80)
        val = float(params['tf_scale'])
        logger.info(f"  {'TF Saturation Scale':<40} = {val:>12.6g}")

    # 5. The mechanism file's own groups (named parameters), by the names of the parameter table
    from phoskintime.networkmodel.model.mechanism import PARAMETER_GROUPS
    from phoskintime.networkmodel.model.parameter_table import table_of

    _table = table_of(sys)
    for g in _table.groups:
        if g.id in params and g.id not in PARAMETER_GROUPS:
            logger.info(f"{g.label or g.id} ({g.id}, per {g.per}):")
            logger.info("-" * 80)
            values = np.atleast_1d(np.asarray(params[g.id], dtype=float))
            labels = [g.id] if g.per == "global" else ["_".join(map(str, e)) if isinstance(e, tuple) else str(e)
                                                      for e in _table.entities(g, sys.idx)]
            for label, val in zip(labels, values):
                logger.info(f"  {str(label):<40} = {float(val):>12.6g}")

    # The Fréchet distances of the fit by layer (weighted by the lambdas into the total) and its objective; the
    # columns are the bundle's (phoskintime/common/bundle/build.py reads the row with selected = True).
    _sel = pd.DataFrame({
        "candidate": [0],
        "frechet_total": [float(frechet_total)],
        **{f"frechet_{name}": [float(sum(frechet_breakdown[key].values()))]
           for name, key in (("protein", "prot"), ("rna", "rna"), ("phospho", "phospho"))},
        "objective": [float(np.asarray(F, dtype=float).reshape(-1)[0])],
        "selected": [True]})
    os.makedirs(os.path.join(args.output_dir, "optimization"), exist_ok=True)
    _sel.to_csv(os.path.join(args.output_dir, "optimization", "frechet_selection.csv"), index=False)
    if _multi:  # the selection row above is the sum over the conditions; each condition's own distances
        _conds.frechet_table(_cond_out["frechet_by_condition"], {
            "protein": args.lambda_protein, "rna": args.lambda_rna, "phospho": args.lambda_phospho}).to_csv(
            Path(args.output_dir) / _conds.FOLDER / _conds.FRECHET_FILE, index=False)
    logger.info("[Output] Saved the Fréchet distances of the fit: optimization/frechet_selection.csv")

    if getattr(args, "export_fluxes", False) and not getattr(args, "export_time_resolved", False):
        logger.warning("[Output] --export-fluxes has no effect without --export-time-resolved.")
    if getattr(args, "export_time_resolved", False):
        # TIME_RESOLVED_EXPORT: the same code path as the standalone entry point (rebuild from this run's files).
        from phoskintime.networkmodel.sim.time_resolved import export_time_resolved

        _tr = export_time_resolved(args.output_dir, export_fluxes=bool(getattr(args, "export_fluxes", False)))
        logger.info(f"[Output] Saved time-resolved export: {_tr}")

    # The fitted model (SBML at θ̂): what experiments (phoskintime.networkmodel.sim) and the run bundle start from; a failure here
    # never fails the run.
    try:
        from phoskintime.networkmodel.exchange.sbml import write_fitted_model

        _write_model = _conds.write_fitted_model if _multi else write_fitted_model
        logger.info(f"[Output] Saved the fitted model: {_write_model(problem_def, best_x, args.output_dir)}")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[Output] Fitted model not written: {exc}")

    # Finalize logging
    populate_standard_subdirs(args.output_dir)
    if getattr(args, "bundle", True):
        # The run bundle (contracts/phoskintime/1.1) for phoskintime-vis; a failure here never fails the run.
        try:
            from phoskintime.common.bundle import check_bundle, default_output, make_bundle

            with _activity("bundle", "run bundle"):
                _bundle = make_bundle(args.output_dir, default_output(args.output_dir, zip=True), zip=True)
            _check = check_bundle(_bundle)
            logger.info(f"[Bundle] Saved run bundle: {_bundle} ({'ok' if _check.ok else 'INVALID'})")
            for _e in _check.errors:
                logger.warning(f"[Bundle] {_e}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[Bundle] Run bundle not written: {exc}")

    # Every remaining export of the run (`phoskintime export --list`), written here so a finished run carries all
    # of them without a second command. `sbml` and `petab` are already written above and by the fit; these are the
    # two that used to need `phoskintime export <format>` by hand. Each is guarded exactly like the bundle: an
    # export that fails is reported and never fails the run, because the fit and its tables are the result and
    # these are derived from them.
    # With several conditions each export is written once per condition, of that condition's model (KNOWN_ISSUES V58).
    _export_conditions = [str(c.id) for c in problem_def.conditions] if _multi else [None]
    for _name, _label in _run_exports(args):
        for _cid in _export_conditions:
            _what = _label if _cid is None else f"{_label} ({_cid})"
            try:
                with _activity("export", _what):
                    _written = _export_after_run(_name, args, condition=_cid)
                logger.info("[Export] %s: %s", _what, _written)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Export] %s not written: %s", _what, exc)
    logger.info(f"[Complete] All results saved to: {args.output_dir}")


if __name__ == "__main__":
    try:
        mp.set_start_method("fork", force=True)
    except RuntimeError:  # the context is already in use: keep it
        pass
    main()
