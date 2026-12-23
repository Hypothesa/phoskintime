"""Loader of ``config.toml``, the single configuration file of all PhosKinTime workflows (``configs/config.toml`` in a
clone, ``config.toml`` in a project folder of your own).

``load`` returns one table (with its ``modes`` overrides merged) plus the ``[paths]`` table and the project root;
``phoskintime.config.constants`` uses it. ``load_config_toml`` parses and validates the `[networkmodel]` table into a
``PhosKinConfig``; ``phoskintime.networkmodel.run.config`` uses it.

Relative paths in a config.toml resolve against the folder of that config file, not the working directory (owner
decision N37, 2026-12-21): ``load_config_toml`` makes every key of ``CONFIG_RELATIVE_KEYS`` absolute, given or
default, so a config file names its inputs relative to its own folder (``ms = "data/ms.csv"``). Absolute paths and the markers of an absent input
("", "NA", "-", ...) are kept. ``mechanism``, ``bounds_table`` and ``prior_file`` keep their own lookup, which already
starts in the config file's folder (then PhosKinTime's own files). Paths given on the command line stay relative to
the working directory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

try:
    import tomllib  # py>=3.11
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # py<3.11


#: The stable surface of this module (see `phoskintime.networkmodel.run.api`); tests/test_stable_api.py pins it.
__all__ = ["INITIAL_CONDITION_POLICIES", "PhosKinConfig", "check_retired_keys", "find_config", "load",
           "load_config_toml", "project_info", "shipped_file"]



def stimulus_time_of(cfg: dict) -> float | None:
    """``[networkmodel] stimulus_time`` (#112, owner decision 2026-12-23): the time of the stimulus (minutes, the
    grids' unit) when the data start after it, e.g. fold changes against a time-matched control without a t = 0
    sample. Empty (default): None, the first time of each grid is the start (today's behaviour).

    Raises:
        ValueError: Not a number >= 0 (a PEtab problem starts at 0), or set without ``observable_reference =
            "control"`` (only data that are fold changes against a control have a known value before the stimulus:
            1).
    """
    raw = cfg.get("stimulus_time", "")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"[networkmodel] stimulus_time = {raw!r}: a time in minutes, or empty") from None
    if not np.isfinite(value) or value < 0:
        # a PEtab problem simulates from t = 0: a stimulus before 0 has no form there
        raise ValueError(f"[networkmodel] stimulus_time = {raw!r}: a time >= 0 in minutes, or empty")
    if str(cfg.get("observable_reference", "baseline_time")) != "control":
        raise ValueError("[networkmodel] stimulus_time needs observable_reference = \"control\": the model starts at "
                         "the stimulus from its rest state and every data drive is 1 there, which holds for fold "
                         "changes against an unstimulated control only")
    return value


def stimulus_grids(stimulus_time: float | None, *grids: np.ndarray) -> tuple[np.ndarray, ...]:
    """Each time grid with the stimulus time in front (#112): the drives get a knot there (fold change 1, the
    control's), the steady state, the baselines and the solver start move there, and no observation is added (the
    data have no rows at that time). A grid that already starts there is unchanged; an empty grid stays empty.

    Raises:
        ValueError: The stimulus time is after the first time of a grid.
    """
    if stimulus_time is None:
        return grids
    out = []
    for grid in grids:
        if grid.size and float(grid.min()) < stimulus_time:
            raise ValueError(f"[networkmodel] stimulus_time = {stimulus_time:g} is after the first measured time "
                             f"{float(grid.min()):g}: it must come before every sample")
        out.append(grid if not grid.size or float(grid.min()) == stimulus_time
                   else np.concatenate(([stimulus_time], grid)))
    return tuple(out)

def find_config(folder: Path) -> Path | None:
    """The configuration file of the project folder ``folder``: ``configs/config.toml`` (a clone of PhosKinTime), else
    ``config.toml`` (a project of your own, e.g. from ``phoskintime example``).

    Args:
        folder (Path): A candidate project root.

    Returns:
        Path | None: The file, or None if the folder has neither.
    """
    for rel in ("configs/config.toml", "config.toml"):
        if (folder / rel).is_file():
            return folder / rel
    return None


def _project_root() -> Path:
    """
    Find the project root: the folder with ``configs/config.toml`` or ``config.toml`` (``find_config``).

    Order: the folder above the package and its parents (a clone: its ``configs/config.toml`` is the project's); else
    the working directory and its parents (an installed wheel has no config.toml next to the code); else the working
    directory.

    Returns:
        The root directory of the project.
    """
    start = _code_root()
    for p in [start, *start.parents]:
        if (p / "configs" / "config.toml").is_file():
            return p
    cwd = Path.cwd().resolve()
    for p in [cwd, *cwd.parents]:
        if find_config(p):
            return p
    return cwd


def _code_root() -> Path:
    """The folder holding the ``phoskintime`` package: the repository root in a clone, site-packages in an installed
    wheel."""
    return Path(__file__).resolve().parents[1]


#: initial state of a run: from the data, the pre-stimulus steady state, or the fixed default state
INITIAL_CONDITION_POLICIES = ("per_layer", "data", "steady_state_all", "model_defaults")

#: the project's concept DOI (all versions, Zenodo); the same constant as the run bundle's (phoskintime.common.bundle.build)
PROJECT_DOI = "10.5281/zenodo.15334702"


@lru_cache(maxsize=1)
def project_info() -> dict[str, str]:
    """PhosKinTime's own metadata for run records and logs: name, version, citation, DOI and URLs.

    The version is the installed package's (else ``pyproject.toml``); the citation, repository and documentation URLs
    come from CITATION.cff. These were config keys (``app_name``, ``version``, ``citation``, ...) until v0.7.0.

    Returns:
        dict[str, str]: ``app_name``, ``version``, ``parent_package``, ``citation``, ``doi``, ``github_url``,
        ``docs_url``.
    """
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _version

    try:
        ver = _version("phoskintime")
    except PackageNotFoundError:
        pyproject = _code_root() / "pyproject.toml"
        ver = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {}).get("version", "") \
            if pyproject.is_file() else ""
    cff = {}
    path = _code_root() / "CITATION.cff"
    if path.is_file():
        import yaml

        cff = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    authors = ", ".join(f"{a.get('family-names', '')}, {a.get('given-names', '')}".strip(", ")
                        for a in cff.get("authors", []))
    year = str(cff.get("date-released", ""))[:4]
    title = cff.get("title", "phoskintime")
    citation = f"{authors} ({year}). {title} (version {ver}). Zenodo. https://doi.org/{PROJECT_DOI}".strip()
    return {"app_name": "PhosKinTime", "version": str(ver), "parent_package": "phoskintime", "citation": citation,
            "doi": f"https://doi.org/{PROJECT_DOI}", "github_url": str(cff.get("repository-code", "")),
            "docs_url": str(cff.get("url", ""))}


def shipped_file(name: str) -> Path:
    """A default file shipped with PhosKinTime: ``config.toml`` and the ``priors_*.toml`` files.

    In a clone they sit in ``configs/``; an installed wheel carries them in ``<prefix>/share/phoskintime/``
    (``[tool.setuptools.data-files]`` in pyproject.toml).

    Args:
        name (str): The file name.

    Returns:
        Path: The file.

    Raises:
        FileNotFoundError: Neither place has it.
    """
    import sysconfig

    for folder in (_code_root() / "configs", Path(sysconfig.get_path("data")) / "share" / "phoskintime"):
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"{name} is neither in the configs/ folder next to the code nor in the installed "
                            "share/phoskintime folder")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Recursively merge two dictionaries, with override taking precedence.

    Args:
        base (dict[str, Any]): The base dictionary to merge into.
        override (dict[str, Any]): The dictionary containing overrides.

    Returns:
        dict[str, Any]: The merged dictionary.
    """
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@lru_cache(maxsize=8)
def load(mode: str, section: str) -> dict[str, Any]:
    """
    Load configuration for a specific mode and section.

    Reads the configuration file of the project root (``_project_root``, ``find_config``; none: empty tables), takes the table ``section``, merges
    ``<section>.modes.<mode>`` over it (recursively) and adds ``_paths`` (the ``[paths]`` table), ``_root`` (the
    project root as a string) and ``_config_dir`` (the config file's folder, against which its relative paths
    resolve). Results are cached per (mode, section).

    Args:
        mode (str): The mode to load configuration for.
        section (str): The section to load configuration for.

    Returns:
        dict[str, Any]: The loaded configuration.
    """
    root = _project_root()
    config = find_config(root)
    raw = {}
    if config:  # an installed package without a project (phoskintime example, --help) has none
        with config.open("rb") as f:
            raw = tomllib.load(f)

    base = raw.get(section, {}) or {}
    modes = (base.get("modes", {}) or {})
    merged = _deep_merge(base, modes.get(mode, {}))

    merged["_paths"] = raw.get("paths", {}) or {}
    merged["_root"] = str(root)
    merged["_config_dir"] = str(config.resolve().parent) if config else str(root)

    return merged


#: Path keys of ``[networkmodel]`` that ``load_config_toml`` resolves against the config file's folder (N37): the
#: inputs, the output folder and the path options of the run-option registry. ``mechanism``, ``bounds_table`` and
#: ``prior_file`` are looked up by their own readers (the config file's folder first).
CONFIG_RELATIVE_KEYS = ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt", "output_dir", "collectri", "conditions",
                        "dataset_manifest", "kinopt_run_dir")
#: Values of a path key that mean "no file" (as ``phoskintime.networkmodel.data.io`` reads them); kept as written.
_ABSENT_PATH_VALUES = {"", "none", "null", "na", "n/a", "nan", "-"}


def _resolve_config_relative(value, base: Path):
    """``value`` as an absolute path: a relative path joined to ``base`` (the config file's folder) and normalised;
    an absolute path (after ``~`` expansion) as it is; None and the absent markers unchanged."""
    import os

    if value is None or str(value).strip().lower() in _ABSENT_PATH_VALUES:
        return value
    p = Path(str(value).strip()).expanduser()
    return str(p) if p.is_absolute() else os.path.normpath(str(base / p))


# Phokintime Global Config
# sync with phoskintime/networkmodel/run/config.py
# TODO: Both phoskintime/config_loader.py and phoskintime/networkmodel/run/config.py load overlapping configuration
# surfaces from config.toml. They should be unified in a future refactor so that
# phoskintime/networkmodel/run/config.py imports from phoskintime/config_loader.py rather than duplicating logic.
# See: https://github.com/bibymaths/phoskintime/issues (technical debt)

@dataclass(frozen=True)
class PhosKinConfig:
    """Parsed and validated `[networkmodel]` table of config.toml (built by ``load_config_toml``).

    Field names mostly follow the TOML keys; the exceptions are listed here. The paths of ``CONFIG_RELATIVE_KEYS`` are
    absolute: a relative one was resolved against the config file's folder (N37).

    Attributes:
        kinase_net (str | Path): Kinase network file (key ``kinase_net``).
        tf_net (str | Path): TF network file (key ``tf_net``).
        ms_data (str | Path): Protein/phosphosite data file (key ``ms``).
        rna_data (str | Path): mRNA data file (key ``rna``).
        kinopt_results (str | Path): KinOpt result workbook (key ``kinopt``).
        tfopt_results (str | Path): TFOpt result workbook (key ``tfopt``).
        time_points_prot (np.ndarray): Protein times (``[networkmodel.timepoints] protein``).
        time_points_rna (np.ndarray): mRNA times (``timepoints.rna``).
        time_points_phospho (np.ndarray): Phosphosite times (``timepoints.phospho_protein``; the protein times if
            empty).
        stimulus_time (float | None): ``stimulus_time`` (#112): the time of the stimulus, before the first sample;
            it heads every time grid (``stimulus_grids``). None: the first time of each grid (today's behaviour).
        bounds_config (dict[str, tuple[float, float]]): Always empty (the table ``[networkmodel.bounds]`` is refused;
            KNOWN_ISSUES N2).
        model (str): ``[networkmodel.models] default_model``, else key ``model``.
        ode_abs_tol (float): ``[networkmodel.solver] absolute_tolerance``.
        ode_rel_tol (float): ``solver.relative_tolerance``.
        ode_max_steps (int): ``solver.max_timesteps``.
        regularization_lambda (float): Key ``lambda_prior`` (or ``regularization.lambda``).
        regularization_protein (float): Key ``lambda_protein`` (or ``regularization.protein``).
        regularization_rna (float): Key ``lambda_rna`` (or ``regularization.rna``).
        regularization_phospho (float): Key ``lambda_phospho`` (or ``regularization.phospho``).
        results_dir (str | Path): Key ``output_dir`` (or ``output_directory``).
        options (dict): Registered run options (``phoskintime.networkmodel.run.options.parse_config``); ``tf_orphan_policy``,
            ``tf_data_drive_measurement``, ``data_drive_fallback``, ``weight_smoothing_kin`` and
            ``weight_smoothing_tf`` are copies of its entries.
        enable_hyperedge_preprocessing (bool): The ``hyperedge_*`` fields come from
            ``[networkmodel.hyperedge_preprocessing]`` (see ``_parse_hyperedge_preprocessing_config``); its output
            folder, batch size, plots and tables are code constants (``HYPEREDGE_CONSTANTS``).
        use_initial_condition_from_data (bool): Derived from ``initial_condition_policy`` (False only for
            ``"model_defaults"``); the former key of that name was merged into the policy in v0.7.0.
    """
    kinase_net: str | Path
    tf_net: str | Path
    ms_data: str | Path
    rna_data: str | Path
    kinopt_results: str | Path
    tfopt_results: str | Path

    normalize_fc_steady: bool

    time_points_prot: np.ndarray
    time_points_rna: np.ndarray
    time_points_phospho: np.ndarray
    stimulus_time: float | None

    bounds_config: dict[str, tuple[float, float]]
    model: str

    ode_abs_tol: float
    ode_rel_tol: float
    ode_max_steps: int

    seed: int
    cores: int

    regularization_rna: float
    regularization_lambda: float
    prior_file: str
    regularization_phospho: float
    regularization_protein: float

    results_dir: str | Path


    # Inference / post-optimization analyses
    n_starts: int = 5
    profile_likelihood: bool = False
    profile_indices: str = ""
    # [networkmodel.posterior], [networkmodel.posterior.mcmc], [analysis.ensemble], [analysis.cbc_dec_26]
    # (phoskintime.networkmodel.run.sections; validated, defaults filled in)
    sections: dict = field(default_factory=dict)

    # Data scaling & weighting
    scaling_method: str = "none"
    drive_extrapolation: str = "hold"
    drive_baseline_tau: float = 60.0
    parameterisation: str = "softplus"  # T1.1: optimizer coordinate "softplus" | "log"
    initial_condition_policy: str = "per_layer"  # N18 | "data" | "steady_state_all" | "model_defaults"
    use_initial_condition_from_data: bool = True  # derived: initial_condition_policy != "model_defaults"
    steady_state_tol: float = 1e-8  # max |dy/dt| accepted for "steady_state_all"
    tf_orphan_policy: str = "data_drive"  # N31: the only policy since v0.7.0
    tf_data_drive_measurement: str = "mrna"  # N31 data_drive: "mrna" | "protein" | "phospho"
    data_drive_fallback: str = "drop"  # V29 round 4: TFs without the chosen data: "drop" (default) | "state"
    weight_smoothing_kin: float = 0.0  # N32: λ of the kinase-site weights
    weight_smoothing_tf: float = 0.0  # N32: λ of the TF-target weights
    # Registered run options (phoskintime.networkmodel.run.options.OPTIONS), validated; the five fields above are copies kept for
    # phoskintime.networkmodel.run.config constants.
    options: dict = field(default_factory=dict)

    # Sensitivity analysis
    sensitivity_analysis: bool = False
    sensitivity_perturbation: float = 0.2
    sensitivity_trajectories: int = 1000
    sensitivity_levels: int = 400
    sensitivity_metric: str = "total_signal"

    # Optional hyperedge/network preprocessing (numpy; networkpruning)
    enable_hyperedge_preprocessing: bool = False
    hyperedge_preprocessing_output_subdir: str = "network_preprocessing"
    hyperedge_discovery_threshold: float = 0.0
    hyperedge_pruning_threshold: float = 0.0
    hyperedge_motif_detection: bool = True
    hyperedge_sparse_tensor_export: bool = True
    hyperedge_identifiability_preprocessing: bool = True
    hyperedge_max_triplets: int | None = None
    hyperedge_batch_size: int = 65536
    hyperedge_plot_generation: bool = True
    hyperedge_csv_export: bool = True


#: settings of the optional network preprocessing that are not configurable (their config keys were removed in v0.7.0;
#: the values are those config.toml set)
HYPEREDGE_CONSTANTS = {"hyperedge_preprocessing_output_subdir": "network_preprocessing", "hyperedge_batch_size": 65536,
                       "hyperedge_plot_generation": True, "hyperedge_csv_export": True}


def _parse_hyperedge_preprocessing_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Parse and validate optional hyperedge preprocessing settings (numpy; networkpruning).

    Reads ``[networkmodel.hyperedge_preprocessing]``. Booleans may be given as strings (``1``, ``true``, ``yes``,
    ``y``, ``on``); ``max_triplets`` 0 or missing means no limit.

    Args:
        cfg (dict[str, Any]): The `[networkmodel]` table.

    Returns:
        dict[str, Any]: The ``enable_hyperedge_preprocessing`` and ``hyperedge_*`` fields of ``PhosKinConfig``.

    Raises:
        ValueError: On negative thresholds or ``max_triplets``, a non-positive ``batch_size`` or an empty
            ``output_subdir``.
    """
    prep = cfg.get("hyperedge_preprocessing", {}) or {}

    def _bool(name: str, default: bool) -> bool:
        raw = prep.get(name, default)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            return raw.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(raw)

    def _float_nonnegative(name: str, default: float) -> float:
        value = float(prep.get(name, default))
        if value < 0.0:
            raise ValueError(f"networkmodel.hyperedge_preprocessing.{name} must be non-negative, got {value}")
        return value

    def _nonnegative_int_cap(name: str, default: int | None) -> int | None:
        raw = prep.get(name, default)
        if raw is None:
            return None
        value = int(raw)
        if value < 0:
            raise ValueError(f"networkmodel.hyperedge_preprocessing.{name} must be non-negative, got {value}")
        return None if value == 0 else value

    def _positive_int(name: str, default: int) -> int:
        value = int(prep.get(name, default))
        if value <= 0:
            raise ValueError(f"networkmodel.hyperedge_preprocessing.{name} must be positive, got {value}")
        return value

    return {
        **HYPEREDGE_CONSTANTS,
        "enable_hyperedge_preprocessing": _bool("enable_hyperedge_preprocessing", False),
        "hyperedge_discovery_threshold": _float_nonnegative("hyperedge_discovery_threshold", 0.0),
        "hyperedge_pruning_threshold": _float_nonnegative("hyperedge_pruning_threshold", 0.0),
        "hyperedge_motif_detection": _bool("motif_detection", True),
        "hyperedge_sparse_tensor_export": _bool("sparse_tensor_export", True),
        "hyperedge_identifiability_preprocessing": _bool("identifiability_preprocessing", True),
        "hyperedge_max_triplets": _nonnegative_int_cap("max_triplets", 0),
    }


# Keys load_config_toml reads directly from the [networkmodel] table (X8).
_NETWORKMODEL_TOP_LEVEL_KEYS = frozenset({
    "cores", "seed",
    "kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt", "output_dir", "output_directory",
    "normalize_fc_steady", "n_starts",
    "profile_likelihood", "profile_indices", "scaling_method", "sensitivity_analysis", "sensitivity_levels",
    "sensitivity_metric", "sensitivity_perturbation", "sensitivity_trajectories",
    "lambda_prior", "lambda_protein", "lambda_rna", "lambda_phospho", "prior_file", "parameterisation",
    "initial_condition_policy", "steady_state_tol",
}) | frozenset(__import__("phoskintime.networkmodel.run.options", fromlist=["OPTIONS"]).BY_KEY)


# [networkmodel] keys removed in v0.7.0: a config that still sets one is refused with the reason (owner decisions
# PHASE_FINAL_ADD5/ADD6 D: the JAX backend and its options went; 2026-12-02: observable scaling T1.3 dropped).
_JAX_FIT = "the fit runs in sbmlsim (least squares on the run's PEtab problem; phoskintime.networkmodel.fit.fit_sbmlsim)"
_NUTS = "the posterior is sbmlsim's Laplace approximation (phoskintime.networkmodel.uncertainty.posterior_sbmlsim)"
RETIRED_KEYS = {
    "optimizer": _JAX_FIT,
    **{f"lbfgsb_{k}": _JAX_FIT for k in ("maxiter", "maxfun", "ftol", "pgtol", "maxcor", "maxls")},
    "slsqp_maxiter": _JAX_FIT,
    "slsqp_ftol": _JAX_FIT,
    "kkt_stationarity_tol": _JAX_FIT,
    "max_iter": _JAX_FIT + "; its iteration limit is sbmlsim's",
    "n_gen": _JAX_FIT + "; its iteration limit is sbmlsim's",
    "multistart_parallel": "sbmlsim runs the repeats on `cores` threads",
    "hyperparam_scan": "the hyperparameter scan was removed (PHASE_FINAL_ADD7 item 8)",
    "posterior_num_warmup": _NUTS + " (no warm-up)",
    "posterior_sampling": "use [networkmodel.posterior] method = \"laplace\" | \"mcmc\" (removed in v0.7.0)",
    "posterior_num_samples": "use [networkmodel.posterior] laplace_draws (removed in v0.7.0)",
    "bayes_chains": "Laplace draws are independent: [networkmodel.posterior] laplace_draws; the MCMC chains are "
                    "[networkmodel.posterior.mcmc] chains (removed in v0.7.0)",
    "bayes_sigma_prior_sd": "renamed sigma_prior_sd (same meaning and value) in v0.7.0",
    "bayes_pooling": _NUTS + "; hierarchical pooling has no Laplace form (PHASE_FINAL_ADD7 item 7)",
    "bayes_tau_scale": _NUTS + "; hierarchical pooling has no Laplace form (PHASE_FINAL_ADD7 item 7)",
    "bayes_target_accept": _NUTS + " (no sampler)",
    "bayes_max_tree_depth": _NUTS + " (no sampler)",
    "profile_method": "profiles are sbmlsim's profile likelihood (phoskintime.networkmodel.uncertainty.profiles_sbmlsim)",
    "profile_stop_after": "profiles are sbmlsim's profile likelihood (phoskintime.networkmodel.uncertainty.profiles_sbmlsim)",
    "profile_grid_size": "profiles are sbmlsim's profile likelihood, which chooses its own steps",
    "observable_scaling": "observable scaling (T1.3) was dropped (owner decision 2026-12-02); the observable is the "
                          "fold change",
}


def check_retired_keys(cfg: dict) -> None:
    """Refuse a ``[networkmodel]`` table that sets a key removed in v0.7.0 (``RETIRED_KEYS``).

    Args:
        cfg (dict): The ``[networkmodel]`` table.

    Raises:
        ValueError: Naming every retired key present and why it was removed; delete them from the config file.
    """
    if str(cfg.get("fit_engine", "")).strip().lower() == "jax":
        raise ValueError("[networkmodel] fit_engine = \"jax\" was removed in v0.7.0 (the JAX backend went): use "
                         "\"sbmlsim\" (default) or \"pypesto\" (AMICI sensitivities; the amici environment).")
    found = [k for k in cfg if k in RETIRED_KEYS]
    if found:
        lines = "\n".join(f"  - {k}: {RETIRED_KEYS[k]}" for k in found)
        raise ValueError(f"[networkmodel] sets options removed in v0.7.0; delete them from the config file:\n{lines}")


def _warn_misplaced_networkmodel_keys(cfg: dict) -> None:
    """Warn when a known `[networkmodel]` key sits in a sub-table, where the loader never reads it (X8).

    Args:
        cfg (dict): The `[networkmodel]` table; one ``UserWarning`` is issued per sub-table with misplaced keys.
    """
    import warnings

    for sub_name, sub in cfg.items():
        if not isinstance(sub, dict):
            continue
        # "rna"/"phospho"/"protein" are also legitimate time-grid names in [networkmodel.timepoints].
        legit = {"rna", "phospho", "protein"} if sub_name == "timepoints" else set()
        misplaced = sorted(k for k in sub if k in _NETWORKMODEL_TOP_LEVEL_KEYS and k not in legit)
        if misplaced:
            warnings.warn(
                f"config: {misplaced} sit under [networkmodel.{sub_name}] but are read from [networkmodel]; "
                "they are ignored there (see KNOWN_ISSUES.md X8).",
                UserWarning, stacklevel=3,
            )


# Every key and sub-table the [networkmodel] table may hold (round 4: an unknown or misplaced key is an error under
# input_strictness = "strict"). [networkmodel.posterior] is checked by phoskintime.networkmodel.run.sections.
_NETWORKMODEL_SUBTABLES = {
    "timepoints": frozenset({"protein", "rna", "phospho_protein"}),
    "solver": frozenset({"absolute_tolerance", "relative_tolerance", "max_timesteps"}),
    "regularization": frozenset({"lambda", "protein", "rna", "phospho"}),
    "models": frozenset({"default_model"}),
    "hyperedge_preprocessing": frozenset({"enable_hyperedge_preprocessing", "hyperedge_discovery_threshold",
                                          "hyperedge_pruning_threshold", "identifiability_preprocessing",
                                          "max_triplets", "motif_detection", "sparse_tensor_export"}),
    "posterior": None,
}
_NETWORKMODEL_KNOWN_KEYS = _NETWORKMODEL_TOP_LEVEL_KEYS | {"model", "phospho", "lambda", "solver", "bounds",
                                                          "drive_extrapolation", "drive_baseline_tau", "fit_engine",
                                                          "regularization"} | frozenset(_NETWORKMODEL_SUBTABLES)


def check_config_keys(cfg: dict, strictness: str | None = None) -> list[str]:
    """Unknown and misplaced keys of the ``[networkmodel]`` table (round 4).

    Args:
        cfg (dict): The ``[networkmodel]`` table.
        strictness (str | None): The run's ``input_strictness``; None: the table's own (default "strict").

    Returns:
        list[str]: One line per problem (with ``strictness`` "lenient": also issued as a ``UserWarning``).

    Raises:
        ValueError: Under "strict", naming every unknown or misplaced key.
    """
    import difflib
    import warnings

    strictness = str(strictness or cfg.get("input_strictness", "strict") or "strict").strip().lower()
    problems = []
    for key, value in cfg.items():
        if key.startswith("_"):
            continue
        if key in _NETWORKMODEL_SUBTABLES and isinstance(value, dict):
            allowed = _NETWORKMODEL_SUBTABLES[key]
            if allowed is None:
                continue
            for sub in value:
                if sub in allowed:
                    continue
                where = ("it is read from [networkmodel]" if sub in _NETWORKMODEL_TOP_LEVEL_KEYS
                         else f"allowed: {sorted(allowed)}")
                problems.append(f"[networkmodel.{key}] {sub}: not a key of this table ({where})")
        elif key not in _NETWORKMODEL_KNOWN_KEYS:
            near = difflib.get_close_matches(key, sorted(_NETWORKMODEL_KNOWN_KEYS), n=1)
            hint = f"; did you mean {near[0]!r}?" if near else ""
            problems.append(f"[networkmodel] {key}: unknown key{hint}")
    if problems and strictness == "strict":
        raise ValueError("config: unknown or misplaced keys (input_strictness = \"strict\"; each would be ignored):\n"
                         + "\n".join(f"  - {p}" for p in problems))
    for line in problems:
        warnings.warn(f"config: {line}; ignored", UserWarning, stacklevel=3)
    return problems


def _model_of_mechanism(cfg: dict, models_cfg: dict, model: str, path) -> str:
    """The run's model family when ``[networkmodel] mechanism`` names a file (v0.7.4): the file is the model.

    ``default_model`` only chooses PhosKinTime's own file when ``mechanism`` is empty. A file with a shipped family
    label (distributive, sequential, combinatorial, saturation) sets the run's family (its model code, a record); a
    ``default_model`` that names another family is ignored with a warning. A file with a family label of its own keeps
    the run's family as the record (``default_model``; it chooses no file). A file that cannot be read is reported
    later, by the run's checks (``phoskintime validate``).
    """
    value = str(cfg.get("mechanism", "") or "")
    if not value:
        return model
    from phoskintime.networkmodel.model import mechanism as _mechanism

    try:
        mech = _mechanism.load(_mechanism.resolve_path(value, path))
    except _mechanism.MechanismError:
        return model
    if mech.model_code is None or mech.family == model:
        return model
    if "default_model" in models_cfg:
        import warnings

        warnings.warn(f"{path}: [networkmodel.models] default_model = {models_cfg['default_model']!r} is ignored: the "
                      f"mechanism file {value!r} is the model (family {mech.family!r})", UserWarning, stacklevel=3)
    return mech.family


def load_config_toml(path: str | Path) -> PhosKinConfig:
    """Parse and validate the `[networkmodel]` table of a config.toml.

    Missing keys take the defaults of the code; an input file has none (an absent input key is ``""``, and the
    required ones -- kinase_net, tf_net, ms -- are refused when the inputs are read). Relative paths
    of ``CONFIG_RELATIVE_KEYS``, given or default, resolve against the config file's folder (N37). The deprecated
    key ``phospho`` gives a ``FutureWarning``; known keys in a sub-table give a ``UserWarning``; keys removed in v0.7.0
    (``RETIRED_KEYS``) are refused.

    Args:
        path (str | Path): The config.toml file.

    Returns:
        PhosKinConfig: The parsed configuration.

    Raises:
        ValueError: On unsupported or invalid settings (a retired key; a ``[networkmodel.bounds]`` table; invalid
            parameterisation, initial-condition policy, run options, ``steady_state_tol``, drive extrapolation;
            invalid hyperedge settings).
    """
    path = Path(path)

    with path.open("rb") as f:
        full_cfg = tomllib.load(f)
    base = path.expanduser().resolve().parent  # N37: relative paths resolve against the config file's folder

    def _here(value):
        return _resolve_config_relative(value, base)

    cfg = (full_cfg or {}).get("networkmodel", {}) or {}
    if "paths" in (full_cfg or {}):
        import warnings

        # v0.7.4: [paths] data_dir named the checkout's data/ folder (phoskintime.config.constants, removed)
        warnings.warn(f"{path}: the [paths] table is not read any more (v0.7.4); every input path is a key of "
                      "[networkmodel], relative to this file's folder. Remove [paths].", FutureWarning, stacklevel=2)
    check_retired_keys(cfg)
    if str(cfg.get("input_strictness", "strict") or "strict").strip().lower() == "strict":
        check_config_keys(cfg, "strict")  # round 4: an unknown or misplaced key is an error
    else:
        _warn_misplaced_networkmodel_keys(cfg)
        check_config_keys(cfg)

    # -------------------------
    # 0) Metadata
    # -------------------------

    # -------------------------
    # 1) Inputs
    # -------------------------
    # No input has a default file: a key that is absent is "" (not given). kinase_net, tf_net and ms are required
    # when the inputs are read (phoskintime.networkmodel.data.dataset.load_dataset); rna, kinopt and tfopt are
    # optional. A study folder sets them all (phoskintime.study.materialize).
    kinase_net = _here(cfg.get("kinase_net", ""))
    tf_net = _here(cfg.get("tf_net", ""))
    ms_data = _here(cfg.get("ms", ""))
    rna_data = _here(cfg.get("rna", ""))

    if "phospho" in cfg:
        import warnings

        # A1 (final phase): the separate phospho input was never read (phospho rows come from the MS file, `ms`).
        warnings.warn("[networkmodel] phospho is not an input any more and is ignored: phosphosite rows are read from "
                      "the MS file (ms); remove the key.", FutureWarning, stacklevel=2)

    kinopt_res = _here(cfg.get("kinopt", ""))
    tfopt_res = _here(cfg.get("tfopt", ""))

    # -------------------------
    # 2) Output & Run Settings
    # -------------------------
    res_dir = _here(cfg.get("output_dir", cfg.get("output_directory", "results")))
    cores = int(cfg.get("cores", 0))
    seed = int(cfg.get("seed", 42))

    # -------------------------
    # 3) Data inference flags
    # -------------------------
    normalize_fc_steady = bool(cfg.get("normalize_fc_steady", False))

    # -------------------------
    # 4) Timepoints
    # -------------------------
    tp_cfg = cfg.get("timepoints", {}) or {}
    tp_prot = tp_cfg.get("protein", []) or []
    tp_rna = tp_cfg.get("rna", []) or []
    tp_phospho = tp_cfg.get("phospho_protein", None)

    # If phospho timepoints are missing, fall back to protein timepoints (sane default)
    if not tp_phospho:
        tp_phospho = tp_prot

    time_points_prot = np.asarray(tp_prot, dtype=float)
    time_points_rna = np.asarray(tp_rna, dtype=float)
    time_points_phospho = np.asarray(tp_phospho, dtype=float)
    stimulus_time = stimulus_time_of(cfg)
    time_points_prot, time_points_rna, time_points_phospho = stimulus_grids(
        stimulus_time, time_points_prot, time_points_rna, time_points_phospho)

    # -------------------------
    # 5) Model(s)
    # -------------------------
    models_cfg = cfg.get("models", {}) or {}
    model = models_cfg.get("default_model", cfg.get("model", "distributive"))
    from phoskintime.networkmodel.model.families import family as _family

    try:
        model = _family(model)  # an unknown name is refused, never replaced by another family
    except ValueError as exc:
        raise ValueError(f"{path} [networkmodel.models] default_model: {exc}") from exc
    model = _model_of_mechanism(cfg, models_cfg, model, path)

    # -------------------------
    # 6) Fit and post-fit analyses
    # -------------------------
    # Inference / post-optimization analyses
    n_starts = int(cfg.get("n_starts", 5))
    profile_likelihood = bool(cfg.get("profile_likelihood", False))
    profile_indices = str(cfg.get("profile_indices", ""))
    from phoskintime.networkmodel.run.sections import SectionError, from_toml

    try:
        sections = from_toml(full_cfg)
    except SectionError as exc:
        raise ValueError(str(exc)) from exc

    # -------------------------
    # 7) Regularization (loss weights)
    # -------------------------
    # Support both the new flat keys and any legacy nested dicts if they exist.
    reg_cfg = cfg.get("regularization", {}) or {}
    reg_lambda = float(cfg.get("lambda_prior", reg_cfg.get("lambda", 0.01)))
    prior_file = str(cfg.get("prior_file", "") or "")
    reg_protein = float(cfg.get("lambda_protein", reg_cfg.get("protein", 1.0)))
    reg_rna = float(cfg.get("lambda_rna", reg_cfg.get("rna", 1.0)))
    reg_phospho = float(cfg.get("lambda_phospho", reg_cfg.get("phospho", 1.0)))

    # -------------------------
    # 8) Solver
    # -------------------------
    sol_cfg = cfg.get("solver", {}) or {}
    ode_abs_tol = float(sol_cfg.get("absolute_tolerance", 1e-8))
    ode_rel_tol = float(sol_cfg.get("relative_tolerance", 1e-8))
    ode_max_steps = int(sol_cfg.get("max_timesteps", 200000))

    # -------------------------
    # 9) Bounds
    # -------------------------
    if cfg.get("bounds"):
        raise ValueError(
            "[networkmodel.bounds] is not used: the optimizer bounds are computed from the data by "
            "the bound rules of the mechanism file (utils.mechanism_bounds; logged at run start, recorded in metadata.json). "
            "Remove the [networkmodel.bounds] table; see KNOWN_ISSUES.md N2."
        )
    bounds_config: dict[str, tuple[float, float]] = {}

    # -------------------------
    # 10) Scaling & weighting
    # -------------------------
    scaling_method = str(cfg.get("scaling_method", "none"))
    drive_extrapolation = str(cfg.get("drive_extrapolation", "hold"))
    drive_baseline_tau = float(cfg.get("drive_baseline_tau", 60.0))
    parameterisation = str(cfg.get("parameterisation", "softplus"))
    if parameterisation not in ("softplus", "log"):
        raise ValueError(f"[networkmodel] parameterisation must be 'softplus' or 'log', got {parameterisation!r}.")
    initial_condition_policy = str(cfg.get("initial_condition_policy", "per_layer"))
    if initial_condition_policy not in INITIAL_CONDITION_POLICIES:
        raise ValueError(f"[networkmodel] initial_condition_policy must be one of {INITIAL_CONDITION_POLICIES}, got "
                         f"{initial_condition_policy!r}.")
    # "model_defaults": the fixed default state (mRNA and the unmodified protein 1.0, every other state 0.01) instead
    # of the data; formerly use_initial_condition_from_data = false
    use_initial_condition_from_data = initial_condition_policy != "model_defaults"
    from phoskintime.networkmodel.run.options import OptionError, check_combinations, parse_config

    try:
        options = parse_config(cfg)
        check_combinations(options, scaling_method=scaling_method, initial_condition_policy=initial_condition_policy)
    except OptionError as exc:
        raise ValueError(str(exc)) from exc
    options.update({k: _here(options[k]) for k in CONFIG_RELATIVE_KEYS if k in options})
    tf_orphan_policy = options["tf_orphan_policy"]
    tf_data_drive_measurement = options["tf_data_drive_measurement"]
    data_drive_fallback = options["data_drive_fallback"]
    weight_smoothing_kin = options["weight_smoothing_kin"]
    weight_smoothing_tf = options["weight_smoothing_tf"]
    steady_state_tol = float(cfg.get("steady_state_tol", 1e-8))
    if not steady_state_tol > 0.0:
        raise ValueError(f"[networkmodel] steady_state_tol must be > 0, got {steady_state_tol!r}.")
    if drive_extrapolation not in ("hold", "baseline"):
        raise ValueError(f"[networkmodel] drive_extrapolation must be 'hold' or 'baseline', got {drive_extrapolation!r}.")
    if drive_extrapolation == "baseline" and not drive_baseline_tau > 0.0:
        raise ValueError(f"[networkmodel] drive_baseline_tau must be > 0, got {drive_baseline_tau}.")

    # -------------------------
    # 11) Sensitivity analysis
    # -------------------------
    sensitivity_analysis = bool(cfg.get("sensitivity_analysis", False))
    sensitivity_perturbation = float(cfg.get("sensitivity_perturbation", 0.2))
    sensitivity_trajectories = int(cfg.get("sensitivity_trajectories", 1000))
    sensitivity_levels = int(cfg.get("sensitivity_levels", 400))
    sensitivity_metric = str(cfg.get("sensitivity_metric", "total_signal"))

    # -------------------------
    # 12) Optional hyperedge/network preprocessing
    # -------------------------
    hyperedge_cfg = _parse_hyperedge_preprocessing_config(cfg)

    # -------------------------

    return PhosKinConfig(
        kinase_net=kinase_net,
        tf_net=tf_net,

        ms_data=ms_data,
        rna_data=rna_data,

        kinopt_results=kinopt_res,
        tfopt_results=tfopt_res,

        normalize_fc_steady=normalize_fc_steady,
        use_initial_condition_from_data=use_initial_condition_from_data,

        time_points_prot=time_points_prot,
        time_points_rna=time_points_rna,
        time_points_phospho=time_points_phospho,
        stimulus_time=stimulus_time,

        bounds_config=bounds_config,

        model=model,

        ode_abs_tol=ode_abs_tol,
        ode_rel_tol=ode_rel_tol,
        ode_max_steps=ode_max_steps,


        seed=seed,
        cores=cores,

        regularization_rna=reg_rna,
        regularization_lambda=reg_lambda,
        prior_file=prior_file,
        regularization_phospho=reg_phospho,
        regularization_protein=reg_protein,

        results_dir=res_dir,



        n_starts=n_starts,
        profile_likelihood=profile_likelihood,
        profile_indices=profile_indices,
        sections=sections,

        scaling_method=scaling_method,
        drive_extrapolation=drive_extrapolation,
        drive_baseline_tau=drive_baseline_tau,
        parameterisation=parameterisation,
        initial_condition_policy=initial_condition_policy,
        steady_state_tol=steady_state_tol,
        tf_orphan_policy=tf_orphan_policy,
        tf_data_drive_measurement=tf_data_drive_measurement,
        data_drive_fallback=data_drive_fallback,
        weight_smoothing_kin=weight_smoothing_kin,
        weight_smoothing_tf=weight_smoothing_tf,
        options=options,

        sensitivity_analysis=sensitivity_analysis,
        sensitivity_perturbation=sensitivity_perturbation,
        sensitivity_trajectories=sensitivity_trajectories,
        sensitivity_levels=sensitivity_levels,
        sensitivity_metric=sensitivity_metric,



        **hyperedge_cfg,
    )
