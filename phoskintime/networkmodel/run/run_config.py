"""The settings of one config.toml (`RunConfig`), apart from `phoskintime.networkmodel.run.config` (issue #115).

The class lives in its own module so that ``importlib.reload`` of ``run.config`` (which forgets the current config)
does not redefine it: a Problem built before a reload keeps a `RunConfig` that `run.config.of` still recognises.
"""
import os
from types import MappingProxyType

from phoskintime.config_loader import load_config_toml
from phoskintime.networkmodel.model.families import model_code as _model_code


def _as_bool(x):
    """Convert a config value to bool: strings "1", "true", "yes", "on" (any case) are True, other strings False, other
    values by ``bool()``.
    """
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        return x.lower() in {"1", "true", "yes", "on"}
    return bool(x)


def _settings(cfg) -> dict:
    """Every setting of the loaded config ``cfg`` (a `phoskintime.config_loader.PhosKinConfig`), by its name."""
    # KINASE_NET_FILE: str | Path; default cfg.kinase_net from networkmodel.kinase_net; controls kinase-substrate input path.
    KINASE_NET_FILE = cfg.kinase_net
    # TF_NET_FILE: str | Path; default cfg.tf_net from networkmodel.tf_net; controls transcription-factor network input path.
    TF_NET_FILE = cfg.tf_net
    # MS_DATA_FILE: str | Path; default cfg.ms_data from networkmodel.ms; controls protein mass-spectrometry input path.
    MS_DATA_FILE = cfg.ms_data
    # RNA_DATA_FILE: str | Path; default cfg.rna_data from networkmodel.rna; controls RNA input path.
    RNA_DATA_FILE = cfg.rna_data

    # KINOPT_RESULTS_FILE: str | Path; default cfg.kinopt_results from networkmodel.kinopt; controls kinase prior-result input path.
    KINOPT_RESULTS_FILE = cfg.kinopt_results
    # TFOPT_RESULTS_FILE: str | Path; default cfg.tfopt_results from networkmodel.tfopt; controls transcription-factor prior-result input path.
    TFOPT_RESULTS_FILE = cfg.tfopt_results

    # NORMALIZE_FC_STEADY: bool; default cfg.normalize_fc_steady; controls baseline fold-change normalization.
    NORMALIZE_FC_STEADY = _as_bool(cfg.normalize_fc_steady)

    # TIME_POINTS_PROTEIN: np.ndarray; default cfg.time_points_prot; controls protein observation times in minutes.
    TIME_POINTS_PROTEIN = cfg.time_points_prot
    # TIME_POINTS_RNA: np.ndarray; default cfg.time_points_rna; controls RNA observation times in minutes.
    TIME_POINTS_RNA = cfg.time_points_rna
    # TIME_POINTS_PHOSPHO: np.ndarray; default cfg.time_points_phospho; controls phospho observation times in minutes.
    TIME_POINTS_PHOSPHO = cfg.time_points_phospho


    # MODEL: int; default derived from cfg.model; controls internal topology code where 0 distributive, 1 sequential, 2 combinatorial, and 4 saturation.
    MODEL = _model_code(cfg.model)  # an unknown name was refused by load_config_toml

    # ODE_ABS_TOL: float; default cfg.ode_abs_tol; absolute tolerance of every simulation (roadrunner / sbmlsim).
    ODE_ABS_TOL = cfg.ode_abs_tol
    # ODE_REL_TOL: float; default cfg.ode_rel_tol; relative tolerance of every simulation (roadrunner / sbmlsim).
    ODE_REL_TOL = cfg.ode_rel_tol
    # ODE_MAX_STEPS: int; default cfg.ode_max_steps; maximum integrator steps.
    ODE_MAX_STEPS = cfg.ode_max_steps

    # SEED: int; default cfg.seed; controls random initialization and inference seeds.
    SEED = cfg.seed
    # CORES: int; default cfg.cores; controls requested worker count.
    CORES = cfg.cores

    # REGULARIZATION_RNA: float; default cfg.regularization_rna; controls RNA loss weight.
    REGULARIZATION_RNA = cfg.regularization_rna
    # REGULARIZATION_LAMBDA: float; default cfg.regularization_lambda; controls prior-adherence loss weight.
    REGULARIZATION_LAMBDA = cfg.regularization_lambda
    # REGULARIZATION_PHOSPHO: float; default cfg.regularization_phospho; controls phospho loss weight.
    REGULARIZATION_PHOSPHO = cfg.regularization_phospho
    # REGULARIZATION_PROTEIN: float; default cfg.regularization_protein; controls protein loss weight.
    REGULARIZATION_PROTEIN = cfg.regularization_protein

    # RESULTS_DIR: str | Path; default cfg.results_dir; controls output directory.
    RESULTS_DIR = cfg.results_dir


    # N_STARTS: int; default 5 (P3 decision 6); repeats of the sbmlsim fit (phoskintime.networkmodel.fit.fit_sbmlsim).
    N_STARTS = int(getattr(cfg, "n_starts", 5))
    # PROFILE_LIKELIHOOD: bool; default False; controls profile-likelihood execution.
    PROFILE_LIKELIHOOD = _as_bool(getattr(cfg, "profile_likelihood", False))
    # PROFILE_INDICES: str; default ""; controls comma-separated raw parameter indices for profiling.
    PROFILE_INDICES = str(getattr(cfg, "profile_indices", ""))
    # SECTIONS: [networkmodel.posterior], [networkmodel.posterior.mcmc], [analysis.ensemble], [analysis.cbc_dec_26]
    # (phoskintime.networkmodel.run.sections). POSTERIOR_METHOD: "none" | "laplace" | "mcmc".
    SECTIONS = dict(getattr(cfg, "sections", {}) or {})
    POSTERIOR_METHOD = str(SECTIONS.get("posterior", {}).get("method", "none"))

    # SCALING_METHOD: str; default "none"; controls raw-data scaling before loss preparation.
    SCALING_METHOD = getattr(cfg, "scaling_method", "none")
    # DRIVE_EXTRAPOLATION: "hold" | "baseline"; DRIVE_BASELINE_TAU: minutes (kinase drive after the last knot; N17).
    DRIVE_EXTRAPOLATION = str(getattr(cfg, "drive_extrapolation", "hold"))
    DRIVE_BASELINE_TAU = float(getattr(cfg, "drive_baseline_tau", 60.0))
    # PARAMETERISATION: optimizer coordinate of the positive parameters, "softplus" (default) | "log" (T1.1).
    PARAMETERISATION = str(getattr(cfg, "parameterisation", "softplus"))
    # INITIAL_CONDITION_POLICY: "per_layer" (default, N18) | "data" | "steady_state_all" (T1.2) | "model_defaults"
    # (the fixed default state);
    # STEADY_STATE_TOL: accepted max |dy/dt|.
    INITIAL_CONDITION_POLICY = str(getattr(cfg, "initial_condition_policy", "per_layer"))
    STEADY_STATE_TOL = float(getattr(cfg, "steady_state_tol", 1e-8))
    # TF regulators (N31) and weight smoothing (N32).
    TF_ORPHAN_POLICY = str(getattr(cfg, "tf_orphan_policy", "data_drive"))
    TF_DATA_DRIVE_MEASUREMENT = str(getattr(cfg, "tf_data_drive_measurement", "mrna"))
    DATA_DRIVE_FALLBACK = str(getattr(cfg, "data_drive_fallback", "state"))  # DECISIONS_S6 3b
    WEIGHT_SMOOTHING_KIN = float(getattr(cfg, "weight_smoothing_kin", 0.0))
    WEIGHT_SMOOTHING_TF = float(getattr(cfg, "weight_smoothing_tf", 0.0))
    # OPTIONS: every registered run option (phoskintime.networkmodel.run.options.OPTIONS), validated by the config loader.
    OPTIONS = dict(getattr(cfg, "options", {}) or {})

    # SENSITIVITY_ANALYSIS: bool; default False; controls sensitivity-analysis execution.
    SENSITIVITY_ANALYSIS = _as_bool(getattr(cfg, "sensitivity_analysis", False))
    # SENSITIVITY_PERTURBATION: float; default 0.2; controls relative parameter perturbation size.
    SENSITIVITY_PERTURBATION = getattr(cfg, "sensitivity_perturbation", 0.2)
    # SENSITIVITY_TRAJECTORIES: int; default 1000; controls number of sensitivity trajectories.
    SENSITIVITY_TRAJECTORIES = getattr(cfg, "sensitivity_trajectories", 1000)
    # SENSITIVITY_LEVELS: int; default 400; controls number of sensitivity grid levels.
    SENSITIVITY_LEVELS = getattr(cfg, "sensitivity_levels", 400)
    # SENSITIVITY_TOP_CURVES: number of strongest sensitivity curves plotted (a code constant since v0.7.0).
    SENSITIVITY_TOP_CURVES = 20
    # SENSITIVITY_METRIC: str; default "total_signal"; controls scalar metric for sensitivity ranking.
    SENSITIVITY_METRIC = getattr(cfg, "sensitivity_metric", "total_signal")

    # ENABLE_HYPEREDGE_PREPROCESSING: bool; default False; enables optional hyperedge/network preprocessing (numpy) before model construction.
    ENABLE_HYPEREDGE_PREPROCESSING = _as_bool(getattr(cfg, "enable_hyperedge_preprocessing", False))
    # HYPEREDGE_PREPROCESSING_OUTPUT_SUBDIR: str; output subdirectory for preprocessing tables/plots under standard result folders.
    HYPEREDGE_PREPROCESSING_OUTPUT_SUBDIR = str(getattr(cfg, "hyperedge_preprocessing_output_subdir", "network_preprocessing"))
    # HYPEREDGE_DISCOVERY_THRESHOLD: float; minimum score threshold used for discovered hyperedges.
    HYPEREDGE_DISCOVERY_THRESHOLD = float(getattr(cfg, "hyperedge_discovery_threshold", 0.0))
    # HYPEREDGE_PRUNING_THRESHOLD: float; minimum score threshold used when pruning retained triplets.
    HYPEREDGE_PRUNING_THRESHOLD = float(getattr(cfg, "hyperedge_pruning_threshold", 0.0))
    # HYPEREDGE_MOTIF_DETECTION: bool; controls optional motif detection during preprocessing.
    HYPEREDGE_MOTIF_DETECTION = _as_bool(getattr(cfg, "hyperedge_motif_detection", True))
    # HYPEREDGE_SPARSE_TENSOR_EXPORT: bool; controls sparse tensor CSV/NPZ export.
    HYPEREDGE_SPARSE_TENSOR_EXPORT = _as_bool(getattr(cfg, "hyperedge_sparse_tensor_export", True))
    # HYPEREDGE_IDENTIFIABILITY_PREPROCESSING: bool; controls optional identifiability diagnostics.
    HYPEREDGE_IDENTIFIABILITY_PREPROCESSING = _as_bool(getattr(cfg, "hyperedge_identifiability_preprocessing", True))
    # HYPEREDGE_MAX_TRIPLETS: int | None; optional maximum retained triplets for memory safety.
    HYPEREDGE_MAX_TRIPLETS = getattr(cfg, "hyperedge_max_triplets", None)
    # HYPEREDGE_BATCH_SIZE: int; batch size used by preprocessing kernels/adapters.
    HYPEREDGE_BATCH_SIZE = int(getattr(cfg, "hyperedge_batch_size", 65536))
    # HYPEREDGE_PLOT_GENERATION: bool; controls preprocessing diagnostic plot generation.
    HYPEREDGE_PLOT_GENERATION = _as_bool(getattr(cfg, "hyperedge_plot_generation", True))
    # HYPEREDGE_CSV_EXPORT: bool; controls preprocessing CSV/JSON table export.
    HYPEREDGE_CSV_EXPORT = _as_bool(getattr(cfg, "hyperedge_csv_export", True))
    return {"KINASE_NET_FILE": KINASE_NET_FILE, "TF_NET_FILE": TF_NET_FILE, "MS_DATA_FILE": MS_DATA_FILE, "RNA_DATA_FILE": RNA_DATA_FILE, "KINOPT_RESULTS_FILE": KINOPT_RESULTS_FILE, "TFOPT_RESULTS_FILE": TFOPT_RESULTS_FILE, "NORMALIZE_FC_STEADY": NORMALIZE_FC_STEADY, "TIME_POINTS_PROTEIN": TIME_POINTS_PROTEIN, "TIME_POINTS_RNA": TIME_POINTS_RNA, "TIME_POINTS_PHOSPHO": TIME_POINTS_PHOSPHO, "MODEL": MODEL, "ODE_ABS_TOL": ODE_ABS_TOL, "ODE_REL_TOL": ODE_REL_TOL, "ODE_MAX_STEPS": ODE_MAX_STEPS, "SEED": SEED, "CORES": CORES, "REGULARIZATION_RNA": REGULARIZATION_RNA, "REGULARIZATION_LAMBDA": REGULARIZATION_LAMBDA, "REGULARIZATION_PHOSPHO": REGULARIZATION_PHOSPHO, "REGULARIZATION_PROTEIN": REGULARIZATION_PROTEIN, "RESULTS_DIR": RESULTS_DIR, "N_STARTS": N_STARTS, "PROFILE_LIKELIHOOD": PROFILE_LIKELIHOOD, "PROFILE_INDICES": PROFILE_INDICES, "SECTIONS": SECTIONS, "POSTERIOR_METHOD": POSTERIOR_METHOD, "SCALING_METHOD": SCALING_METHOD, "DRIVE_EXTRAPOLATION": DRIVE_EXTRAPOLATION, "DRIVE_BASELINE_TAU": DRIVE_BASELINE_TAU, "PARAMETERISATION": PARAMETERISATION, "INITIAL_CONDITION_POLICY": INITIAL_CONDITION_POLICY, "STEADY_STATE_TOL": STEADY_STATE_TOL, "TF_ORPHAN_POLICY": TF_ORPHAN_POLICY, "TF_DATA_DRIVE_MEASUREMENT": TF_DATA_DRIVE_MEASUREMENT, "DATA_DRIVE_FALLBACK": DATA_DRIVE_FALLBACK, "WEIGHT_SMOOTHING_KIN": WEIGHT_SMOOTHING_KIN, "WEIGHT_SMOOTHING_TF": WEIGHT_SMOOTHING_TF, "OPTIONS": OPTIONS, "SENSITIVITY_ANALYSIS": SENSITIVITY_ANALYSIS, "SENSITIVITY_PERTURBATION": SENSITIVITY_PERTURBATION, "SENSITIVITY_TRAJECTORIES": SENSITIVITY_TRAJECTORIES, "SENSITIVITY_LEVELS": SENSITIVITY_LEVELS, "SENSITIVITY_TOP_CURVES": SENSITIVITY_TOP_CURVES, "SENSITIVITY_METRIC": SENSITIVITY_METRIC, "ENABLE_HYPEREDGE_PREPROCESSING": ENABLE_HYPEREDGE_PREPROCESSING, "HYPEREDGE_PREPROCESSING_OUTPUT_SUBDIR": HYPEREDGE_PREPROCESSING_OUTPUT_SUBDIR, "HYPEREDGE_DISCOVERY_THRESHOLD": HYPEREDGE_DISCOVERY_THRESHOLD, "HYPEREDGE_PRUNING_THRESHOLD": HYPEREDGE_PRUNING_THRESHOLD, "HYPEREDGE_MOTIF_DETECTION": HYPEREDGE_MOTIF_DETECTION, "HYPEREDGE_SPARSE_TENSOR_EXPORT": HYPEREDGE_SPARSE_TENSOR_EXPORT, "HYPEREDGE_IDENTIFIABILITY_PREPROCESSING": HYPEREDGE_IDENTIFIABILITY_PREPROCESSING, "HYPEREDGE_MAX_TRIPLETS": HYPEREDGE_MAX_TRIPLETS, "HYPEREDGE_BATCH_SIZE": HYPEREDGE_BATCH_SIZE, "HYPEREDGE_PLOT_GENERATION": HYPEREDGE_PLOT_GENERATION, "HYPEREDGE_CSV_EXPORT": HYPEREDGE_CSV_EXPORT}


#: The names of the settings (the module's names and the attributes of a RunConfig).
NAMES = tuple(['KINASE_NET_FILE', 'TF_NET_FILE', 'MS_DATA_FILE', 'RNA_DATA_FILE', 'KINOPT_RESULTS_FILE', 'TFOPT_RESULTS_FILE', 'NORMALIZE_FC_STEADY', 'TIME_POINTS_PROTEIN', 'TIME_POINTS_RNA', 'TIME_POINTS_PHOSPHO', 'MODEL', 'ODE_ABS_TOL', 'ODE_REL_TOL', 'ODE_MAX_STEPS', 'SEED', 'CORES', 'REGULARIZATION_RNA', 'REGULARIZATION_LAMBDA', 'REGULARIZATION_PHOSPHO', 'REGULARIZATION_PROTEIN', 'RESULTS_DIR', 'N_STARTS', 'PROFILE_LIKELIHOOD', 'PROFILE_INDICES', 'SECTIONS', 'POSTERIOR_METHOD', 'SCALING_METHOD', 'DRIVE_EXTRAPOLATION', 'DRIVE_BASELINE_TAU', 'PARAMETERISATION', 'INITIAL_CONDITION_POLICY', 'STEADY_STATE_TOL', 'TF_ORPHAN_POLICY', 'TF_DATA_DRIVE_MEASUREMENT', 'DATA_DRIVE_FALLBACK', 'WEIGHT_SMOOTHING_KIN', 'WEIGHT_SMOOTHING_TF', 'OPTIONS', 'SENSITIVITY_ANALYSIS', 'SENSITIVITY_PERTURBATION', 'SENSITIVITY_TRAJECTORIES', 'SENSITIVITY_LEVELS', 'SENSITIVITY_TOP_CURVES', 'SENSITIVITY_METRIC', 'ENABLE_HYPEREDGE_PREPROCESSING', 'HYPEREDGE_PREPROCESSING_OUTPUT_SUBDIR', 'HYPEREDGE_DISCOVERY_THRESHOLD', 'HYPEREDGE_PRUNING_THRESHOLD', 'HYPEREDGE_MOTIF_DETECTION', 'HYPEREDGE_SPARSE_TENSOR_EXPORT', 'HYPEREDGE_IDENTIFIABILITY_PREPROCESSING', 'HYPEREDGE_MAX_TRIPLETS', 'HYPEREDGE_BATCH_SIZE', 'HYPEREDGE_PLOT_GENERATION', 'HYPEREDGE_CSV_EXPORT'])


class RunConfig:
    """The settings of one config file: ``path``, the loaded ``cfg`` and every name of `NAMES` as an attribute.

    Read-only; build one with `from_path`.
    """

    __slots__ = ("path", "cfg", "_values")

    def __init__(self, path, cfg):
        object.__setattr__(self, "path", str(path))
        object.__setattr__(self, "cfg", cfg)
        object.__setattr__(self, "_values", MappingProxyType(_settings(cfg)))

    @classmethod
    def from_path(cls, path) -> "RunConfig":
        """The settings of the config file ``path``.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not os.path.exists(str(path)):
            raise FileNotFoundError(f"networkmodel config not found: {path}")
        return cls(path, load_config_toml(path))

    def __getattr__(self, name):
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(f"RunConfig has no setting {name!r}") from None

    def __setattr__(self, name, value):
        raise AttributeError("RunConfig is read-only")

    def __reduce__(self):  # pickling (a System sent to a worker): rebuilt from the path and the loaded config
        return (RunConfig, (self.path, self.cfg))

    def __repr__(self):
        return f"RunConfig({self.path!r})"
