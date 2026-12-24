"""One registry of the networkmodel run options added or cleaned up for v0.7.0 (final phase, A1).

Every option is declared once, here: its config key (``[networkmodel]`` table), type, allowed values, the default (the
legacy behaviour until the v0.7.0 freeze decision), the value a rebuild assumes when a finished run did not record the
option (runs made before the option existed), and a one-line help text. The config loader, the runner's command line,
metadata.json ("effective_settings") and the rebuild of a finished run (phoskintime.networkmodel.run.run_settings) all read this table,
so an option cannot be parsed in one place and forgotten in another.

The command-line flag of an option is ``--<key with _ replaced by ->``.

Options that live elsewhere (lambdas, time grids, solver tolerances, parameterisation, initial_condition_policy) keep
their own parsing; they predate this registry. Keys removed in v0.7.0 are listed in phoskintime.config_loader.RETIRED_KEYS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Option:
    """One registered run option.

    Attributes:
        key (str): The config key in the ``[networkmodel]`` table (also the argparse destination).
        kind (str): "choice", "float", "int", "bool", "path" or "table".
        default (Any): The value when neither the config nor the command line sets it.
        help (str): One-line help text (also the command-line help).
        choices (tuple): Allowed values of a "choice" option.
        low (float | None): Inclusive lower bound of a "float" or "int" option.
        high (float | None): Inclusive upper bound of a "float" or "int" option.
        run_default (Any): The value assumed for a finished run that did not record the option (when
            ``run_default_set``).
        run_default_set (bool): Whether ``run_default`` was given; otherwise old runs assume ``default``.
    """

    key: str
    kind: str  # "choice" | "float" | "int" | "bool" | "path" | "table"
    default: Any
    help: str
    choices: tuple = ()
    low: float | None = None  # inclusive bounds for "float" / "int"
    high: float | None = None
    run_default: Any = field(default=None)  # value assumed for a finished run that did not record the option
    run_default_set: bool = False

    @property
    def flag(self) -> str:
        """The command-line flag, ``--<key with _ replaced by ->``."""
        return "--" + self.key.replace("_", "-")

    def assumed_for_old_runs(self):
        """The value assumed for a finished run that did not record the option: ``run_default`` if set, else
        ``default``."""
        return self.run_default if self.run_default_set else self.default


def _opt(key, kind, default, help, *, choices=(), low=None, high=None, **kw):
    """Build an ``Option``; passing ``run_default=...`` sets ``run_default`` and ``run_default_set``."""
    if "run_default" in kw:
        return Option(key, kind, default, help, tuple(choices), low, high, kw["run_default"], True)
    return Option(key, kind, default, help, tuple(choices), low, high)


NOISE_MODALITIES = ("protein", "mrna", "phospho")

OPTIONS: tuple[Option, ...] = (
    # --- the fit engine (owner decision, AMICI_PYPESTO_WIRING) --------------------------------------------------
    _opt("fit_engine", "choice", "sbmlsim",
         "Engine of the main fit: sbmlsim (least squares on the run's PEtab problem; phoskintime.networkmodel.fit.fit_sbmlsim) | "
         "pypesto (AMICI forward/adjoint sensitivities with fides; phoskintime.networkmodel.fit.fit_pypesto; the amici environment) | "
         "scipy (SciPy's least squares, trf, on the sbmlsim problem's residuals and Jacobian; phoskintime.networkmodel.fit.fit_scipy; #109). "
         "Profiles, the posterior and empirical Bayes run in sbmlsim either way.", choices=("sbmlsim", "pypesto", "scipy"),
         run_default="sbmlsim"),
    # --- the model's reactions (phoskintime.networkmodel.model.mechanism; PHASE_FINAL_ADD5) ---------------------------------------
    _opt("fit_tolerance", "float", 1e-12,
         "ftol, xtol and gtol of sbmlsim's least squares in every PhosKinTime fit (the main fit, the profiles' "
         "reference refits, empirical Bayes); sbmlsim's own default is max(relative_tolerance, 1e-8), which stops "
         "above the minimum (Part E, owner decision 2026-12-02). Runs made before the option used sbmlsim's default.",
         low=0.0, run_default=1e-8),
    # --- what sbmlsim's own fit offers, exposed rather than hard-coded ------------------------------------------
    _opt("fit_algorithm", "choice", "least_square",
         "Optimizer of sbmlsim's fit (`sbmlsim.fit.options.OptimizationAlgorithmType`): least_square (trust-region "
         "reflective, the default) | differential_evolution (a global optimizer, worth trying when many repeats "
         "do not converge).", choices=("least_square", "differential_evolution"), run_default="least_square"),
    _opt("fit_sampling", "choice", "loguniform_lhs",
         "How the starts are drawn (`sbmlsim.fit.options.SamplingType`): loguniform_lhs (a log-uniform Latin "
         "hypercube in the bounds, the default) | loguniform | uniform | uniform_lhs | start (every repeat from "
         "the nominal values). sbmlsim draws them; PhosKinTime no longer draws its own.",
         choices=("loguniform", "uniform", "loguniform_lhs", "uniform_lhs", "start"), run_default="loguniform_lhs"),
    _opt("fit_timeout", "float", 0.0,
         "Seconds one repeat may run, 0 for no limit (`run_optimization(timeout=)`). A repeat out of time keeps "
         "the parameters it reached and is recorded as not converged, which bounds the long tail of a multistart "
         "instead of cutting the number of repeats.", low=0.0, run_default=0.0),
    _opt("fit_max_evaluations", "int", 0,
         "A fixed number of model evaluations one least-squares fit may take (`max_nfev` of sbmlsim's least squares, "
         "in the main fit, the profiles' refits and empirical Bayes); 0 (default): the budget scales with the "
         "parameters, fit_evaluations_per_parameter x the estimated parameters. A start that reaches it has the "
         "status budget_exhausted (\"budget exhausted, not converged\") in multistart_summary.csv, metadata.json "
         "and the console, and is never selected as a fit.", low=0, run_default=0),
    _opt("fit_evaluations_per_parameter", "int", 100,
         "The evaluation budget per estimated parameter when fit_max_evaluations is 0 (100: sbmlsim's own rule, "
         "the budget runs had before the option).", low=1, run_default=100),
    _opt("unobserved_rate_prior", "choice", "measured",
         "The A-D prior of a TF without data in its own state (data_drive_fallback = \"state\"; KNOWN_ISSUES V29): "
         "measured (default: lognormal from the measured proteins' fitted rates, via a pilot fit; recorded in "
         "metadata unobserved) | file (the priors file's, as before v0.7.2).", choices=("measured", "file"),
         run_default="file"),
    _opt("empirical_bayes_acceleration", "choice", "none",
         "Acceleration of the empirical-Bayes outer loop (pooling = \"empirical_bayes\"): none (plain EM-style "
         "updates, the default) | squarem (Varadhan & Roland 2008, scheme S3: the same fixed point in fewer inner "
         "fits; KNOWN_ISSUES N33).", choices=("none", "squarem"), run_default="none"),
    _opt("empirical_bayes_max_iter", "int", 50,
         "Inner fits the empirical-Bayes outer loop may take before it stops as not converged (flagged).", low=1,
         run_default=50),
    _opt("empirical_bayes_tol", "float", 1e-3,
         "Stop rule of the empirical-Bayes outer loop: mu and tau change by less than this (relative; mu absolute "
         "while |mu| < 1) in two consecutive iterations (KNOWN_ISSUES N33; 1e-3 as before).", low=0.0,
         run_default=1e-3),
    _opt("fit_serial", "bool", False,
         "Run the repeats on one thread whatever `cores` says (`run_optimization(serial=)`), for a reproducible "
         "trace or a shared machine. The result of a seed does not depend on the number of threads either way.",
         run_default=False),
    _opt("fit_loss", "choice", "linear",
         "Loss applied to the squared residuals (`sbmlsim.fit.options.LossFunctionType`): linear (the default) | "
         "soft_l1 | cauchy | arctan. The robust losses down-weight outlying points, which matters where a single "
         "phosphosite measurement is far from the rest.",
         choices=("linear", "soft_l1", "cauchy", "arctan"), run_default="linear"),
    _opt("fit_residual", "choice", "absolute",
         "How a residual is formed (`sbmlsim.fit.options.ResidualType`): absolute (the default) | normalized | "
         "absolute_to_baseline | normalized_to_baseline. The baseline forms divide by the curve's own first "
         "point, which is what a fold change already does.",
         choices=("absolute", "normalized", "absolute_to_baseline", "normalized_to_baseline"),
         run_default="absolute"),
    _opt("simulator_backend", "choice", "",
         "Backend sbmlsim-core compiles a model with (`sbmlsim.simulator.Simulator(backend=)`): empty for its own "
         "default (native-jit) | native-jit | native-c | native-tiered. Only the speed of a simulation changes.",
         choices=("", "native-jit", "native-c", "native-tiered"), run_default=""),
    _opt("sensitivity_by_observable", "bool", False,
         "With sensitivity_analysis: also run sbmlsim's own Morris design over the kinase scales and write "
         "sensitivity_indices_by_observable.csv (a row per parameter and observable with mu, mu_star, sigma and "
         "mu_star_conf; phoskintime.networkmodel.sim.sensitivity). An addition beside sensitivity_indices.csv, "
         "which keeps its one row per parameter and is not changed: per-observable indices cannot be collapsed "
         "into it (mu adds over observables, mu_star and sigma do not). It is a second set of simulations, so it "
         "is off by default.", run_default=False),
    _opt("exports", "str", "all",
         "Which exports a finished run writes after its bundle, comma separated: all (default: the COMBINE "
         "archive and the portable web app) | standards | webapp | none. The fitted SBML (model/model.xml) and "
         "the PEtab problems are written by the run itself whatever this says. An export that fails is reported "
         "and never fails the run. The archive computes a global sensitivity of its own (owner decision, "
         "2026-12-18: it is self-describing and pays for it), which is the slowest part of an export and is "
         "independent of the run's own sensitivity_analysis; `phoskintime export standards --sensitivity none` "
         "writes an archive without it.",
         run_default="none"),
    _opt("progress", "choice", "auto",
         "What a run shows while it works (`sbmlsim.progress.resolve`, overridden by the SBMLSIM_PROGRESS "
         "environment variable): auto (bars on a console, a line per activity without one) | bar | log | none. "
         "The events are recorded as progress.jsonl in the run directory whatever is chosen.",
         choices=("auto", "bar", "log", "none"), run_default="auto"),
    _opt("tf_kinase_input", "choice", "drive",
         "How a TF that is itself a kinase enters its targets' TF input: drive (default since v0.7.0: "
         "its dimensionless drive K, without c_k) | activity (former: its kinase activity c_k*K on a 1-min time "
         "scale, tf_activity_time); KNOWN_ISSUES V33.", choices=("activity", "drive"), run_default="activity"),
    _opt("mechanism", "path", "",
         "Mechanism file of the model's reactions (models/*.toml format; relative to the config file's folder, then "
         "the repository); empty = PhosKinTime's own file of default_model (models/<default_model>.toml)."),
    _opt("bounds_table", "path", "",
         "CSV of per-parameter bounds and fixed values over the mechanism file's (columns id, lower, upper, fix, "
         "reason; phoskintime.networkmodel.model.bound_select): an exact id is one parameter, a glob or re:<regex> "
         "selects by SBML id; at equal level a row wins over the file's [[bounds]]. Relative to the config file's "
         "folder. Empty: none."),
    # --- regulators (N31, N32), moved here from config_loader / runner (same keys and defaults) -------------------
    # run_default "proxy": a finished run that did not record the option used the former default, which was removed
    # in v0.7.0; its rebuild stops with that message (phoskintime.networkmodel.data.tf_orphans) instead of silently using data_drive
    _opt("tf_orphan_policy", "choice", "data_drive",
         "TFs that are not proteins with phosphosites: data_drive (driven by the TF's own measurement, "
         "tf_data_drive_measurement; the only policy since v0.7.0: proxy, state and drop were removed, N31).",
         choices=("data_drive",), run_default="proxy"),
    _opt("tf_data_drive_measurement", "choice", "mrna",
         "data_drive: the TF's own measurement that drives it.", choices=("mrna", "protein", "phospho")),
    _opt("tf_data_drive_site", "table", {},
         "data_drive with tf_data_drive_measurement = \"phospho\": the phosphosite that drives a TF, per TF (#85), "
         "e.g. [networkmodel.tf_data_drive_site] SMAD3 = \"S_423\" in the study's config.toml, or on the command "
         "line SMAD3:S_423,JUN:S_63. A TF not listed is driven by the mean over its measured sites, as before. A site "
         "the TF has no data for, or a TF that is not driven by its phospho data, is refused."),
    _opt("data_drive_fallback", "choice", "drop",
         "data_drive: a TF without the chosen data loses its edges (drop, the default since round 4; every dropped "
         "edge is listed in regulators_dropped_edges.csv) or becomes its own state (state: only for a TF with at "
         "least one regulating edge, else the run is refused; KNOWN_ISSUES V29) or a fitted curve (latent, opt-in, "
         "V71: PCHIP through knots at its targets' measured times, labelled unobserved (latent)).",
         choices=("state", "drop", "latent"), run_default="drop"),  # runs before DECISIONS_S6 3b dropped them
    # V71 (owner decision 2026-12-22): the latent curve of data_drive_fallback = "latent" (model.latent_tf). Read only
    # with "latent"; a run before V71 never had one, so the defaults are what it assumes.
    _opt("latent_tf_max_knots", "int", 6,
         "latent: the most knots of a latent TF's curve (t0, fixed at 1, included); from its targets' measured times.",
         low=2, high=50),
    _opt("latent_tf_smoothness", "float", 10.0,
         "latent: s, the precision of the second-order random walk on the ln knot values (RW2, truncated to the "
         "knot bounds); recorded in the manifest.", low=1e-9),
    _opt("latent_tf_knot_lower", "float", 0.01, "latent: lower bound of a knot value (fold change, < 1).",
         low=1e-12, high=1.0),
    _opt("latent_tf_knot_upper", "float", 100.0, "latent: upper bound of a knot value (fold change, > 1).",
         low=1.0),
    _opt("latent_shared_across_conditions", "bool", False,
         "latent: one curve for all conditions (true) instead of one per condition (false, the default)."),
    _opt("weight_smoothing_kin", "float", 0.0,
         "λ in [0, 1]: smoothing of the kinase-site weights over each site's edges (N32).", low=0.0, high=1.0),
    _opt("weight_smoothing_tf", "float", 0.0,
         "λ in [0, 1]: smoothing of the TF weights over each target's edges (N32).", low=0.0, high=1.0),
    _opt("weight_smoothing_signed", "choice", "groups",
         "Rows with a negative weight: groups (default since N32, owner decision 2026-12-21: activators are smoothed "
         "toward the activators' mean |w|, repressors toward the repressors'; signs never flip) | exclude (former "
         "default: left unsmoothed) | magnitude (smooth |w| over the row, keep each edge's sign; LK-1).",
         choices=("groups", "exclude", "magnitude"), run_default="exclude"),
    _opt("weight_smoothing_estimate", "bool", False,
         "Estimate λ_kin and λ_tf as two fitted parameters (one per matrix; LK-1); the configured λ is the start.",),
    _opt("weight_smoothing_kin_source", "choice", "fixed",
         "λ of the kinase-site rows: fixed (weight_smoothing_kin, one λ) | data (opt-in, N32: λ_r per site from the "
         "spread of KinOpt's α across its starts, λ_r = v_r / (v_r + d_r); needs kinopt_run_dir, "
         "weight_smoothing_kin = 0 and no weight_smoothing_estimate).", choices=("fixed", "data")),
    _opt("weight_smoothing_tf_source", "choice", "fixed",
         "λ of the TF-target rows: fixed (weight_smoothing_tf) | data (refused: TFOpt publishes no per-start "
         "results that PhosKinTime reads).", choices=("fixed", "data")),
    _opt("negative_kinase_weights", "choice", "drop",
         "A negative kinase→site weight (never a negative phosphorylation flux; N32): drop (default: the edge is "
         "removed and listed in metadata.json regulators.negative_kinase_weights) | inhibit (kept as an inhibitor "
         "that divides the site's drive; needs a mechanism whose S is sum(w > 0) / (1 + sum(w < 0)), as T2 "
         "models/examples/saturating_drive.toml) | keep (the former behaviour: it subtracts from S; runs made "
         "before the option).", choices=("drop", "inhibit", "keep"), run_default="keep"),
    _opt("entities_from", "choice", "network",
         "Where the model's proteins and sites come from: network (default: the kinase and TF edges; an entity "
         "only in the data is dropped and counted) | data (also every protein and site of the observations, "
         "e.g. a study without a network: a site without a kinase edge then needs the mechanism file's group "
         "tagged basal_inflow and sites_without_kinase = \"basal\"; nothing is added silently).",
         choices=("network", "data"), run_default="network"),
    _opt("allow_network_mismatch", "bool", False,
         "Use a KinOpt run bundle whose recorded kinase_data_fallback dropped another set of kinases than this run, or "
         "a TFOpt run bundle that fitted other TF edges than this run keeps (owner decisions 2026-12-22, issue #107: "
         "refused by default; recorded in metadata.json inputs_report.kinopt_kinase_fallback and tfopt_tf_edges, and "
         "the bundle warnings). A study folder sets it from [study] allow_network_mismatch, which also covers a "
         "result fitted on another network (phoskintime.study.tool_network)."),
    _opt("use_kinopt_weights_with_declared_drives", "bool", False,
         "A site with a kinase that the mechanism's [[inputs]] kinase_drive declares and that KinOpt did not fit "
         "(owner decision 2026-12-22): KinOpt's α of that site leave the kinase out, so by default the site's edges "
         "take PhosKinTime's default weights (α = 1.0, as without a KinOpt result), listed in metadata.json "
         "inputs_report.declared_drive_sites and the bundle warnings. true uses KinOpt's α as they are (recorded; "
         "runs made before the option rebuild with it).", run_default=True),
    _opt("kinase_has_data", "choice", "protein_or_sites",
         "Which kinase has data (owner decision 2026-12-22, the ecosystem definition, KinOpt's): protein_or_sites "
         "(default: its protein or any of its phosphosites is measured; a kinase with only phosphosites measured is "
         "driven by KinOpt's β-weighted mean of its own sites, as the kinopt_activity input does, or, without "
         "KinOpt's site β, dropped with the reason \"phosphosite data only; no drive\") | protein (only its protein "
         "counts; runs made before the option rebuild with it).",
         choices=("protein_or_sites", "protein"), run_default="protein"),
    _opt("kinase_data_fallback", "choice", "drop",
         "A kinase of the network with neither protein data nor a declared [[inputs]] kinase_drive (owner decision "
         "2026-12-22, the rule of V29 for kinases): drop (default: its edges leave the network, listed in "
         "kinases_dropped_edges.csv and metadata.json regulators.kinases_without_data; a site that loses all its "
         "kinases falls back to the basal rate of sites_without_kinase) | error (the run stops; runs made before the "
         "option rebuild with it). A declared drive always keeps the kinase.",
         choices=("drop", "error"), run_default="error"),
    _opt("sites_without_kinase", "choice", "basal",
         "A site whose kinase weights are all zero (N32): basal (default: a fitted basal rate of an unknown kinase, "
         "the mechanism file's group tagged basal_inflow, added to its S; flagged in metadata.json) | exclude (the "
         "site and its observations leave the model, listed in metadata.json regulators.sites_without_kinase) | "
         "keep (the former behaviour: no inflow, uniform weights under weight_smoothing_kin > 0; runs made before "
         "the option).", choices=("basal", "exclude", "keep"), run_default="keep"),
    # --- ingestion (A1) -------------------------------------------------------------------------------------------
    _opt("missing_alpha_policy", "choice", "row_mean",
         "Network edges without a KinOpt/TFOpt α: row_mean (default, the mean α of the row's covered edges: a "
         "site's kinase edges, a target's TF edges -- a typical share of its row) | one (the earlier default, "
         "α = 1.0, which stands above every estimated weight in the row) | drop (edge removed).",
         choices=("row_mean", "one", "drop"), run_default="one"),
    _opt("input_strictness", "choice", "strict",
         "What the input rules of DATA_SCHEMA.md do when they fire (phoskintime.networkmodel.data.dataset): strict "
         "(default, owner decision N37: a rule of level error stops the run; DECISIONS_IO 3.9) | lenient (the rows "
         "an error-level rule names are dropped and counted). Every finding is written to "
         "inputs/validation_report.json. legacy (count only, the default up to v0.7.2) is refused for a new run; "
         "runs made with v0.7.1 or earlier are rebuilt with it.",
         choices=("strict", "lenient"), run_default="legacy"),
    _opt("time_unit", "choice", "unset",
         "Unit of the time headers of the MS and RNA files (ms, rna): min | h | s; no unit is assumed (round 4): "
         "under input_strictness = \"strict\" a run whose unit is unset stops with an error, under \"lenient\" it "
         "is read as min and the assumption is written to the validation report. Each time column is "
         "named by its time (0, 0.5, 4, 960), converted to minutes and matched to its grid in "
         "[networkmodel.timepoints], which is always in minutes, the model's unit (N37; "
         "phoskintime.networkmodel.data.time_columns). Columns x1, x2, ... are refused: convert such a file once "
         "with phoskintime convert-times.",
         choices=("unset", "min", "h", "s"), run_default="min"),
    _opt("noise", "choice", "uniform",
         "The weight of each observation in the loss (V73 (4), owner decision 2026-12-22): uniform (default: every "
         "row weighs 1, as before) | data (w ∝ 1/sd² from the data's own sd -- a study's ptmcurve noise_sd or "
         "xlsx sd column, in noise_sd_file -- on the scale of the residual: linear fold change for "
         "linear_fc_mse, ln fold change for the likelihood; normalised to mean 1 per layer; a row without sd is an "
         "error).", choices=("uniform", "data")),
    _opt("noise_sd_file", "path", "",
         "The observations' sd for noise = \"data\": a long table (layer, protein, psite, condition, replicate, "
         "time in minutes, sd on the linear fold-change scale); written by phoskintime.study."),
    _opt("dataset_manifest", "path", "",
         "A dataset manifest (inputs/dataset_manifest.json of an earlier run, or one written by "
         "phoskintime.networkmodel.data.dataset.dataset_manifest) to read the input set from instead of the six input "
         "keys: every file is checked against its sha256, relative paths resolve against the manifest's own folder, "
         "and the run records the manifest's hash (metadata.json inputs.dataset_manifest_sha256)."),
    _opt("ck_prior_centre", "choice", "kinopt_beta",
         "Centre of the c_k prior and c_k's starting value: kinopt_beta (legacy; KinOpt's kinase-level β, a share "
         "inside KinOpt's activity mixture, not a scale; N38) | design (geometric middle of the c_k design box).",
         choices=("kinopt_beta", "design")),
    _opt("tf_sign_source", "choice", "beta",
         "Sign of a TF edge: beta (legacy; the sign of TFOpt's TF-level β) | network (CollecTRI mode of regulation, "
         "is_stimulation / is_inhibition) | none (every edge activating). Magnitude α·|β| unless beta.",
         choices=("beta", "network", "none")),
    _opt("tf_sign_policy_missing", "choice", "activating",
         "tf_sign_source = network: an edge without a CollecTRI sign is activating | dropped | an error.",
         choices=("activating", "drop", "error")),
    _opt("collectri", "path", "processing/raw/CollecTRI.csv",
         "CollecTRI file with source_genesymbol, target_genesymbol, is_stimulation, is_inhibition (signs for "
         "tf_sign_source = network); its sha256 is recorded."),
    _opt("conditions", "path", "",
         "Conditions table of a multi-condition input set (issue #82): condition, stimulus, perturbation, dose, "
         "description, and any further column. Empty (the default) means the observations form one implicit "
         "condition and every table is exactly what it was. The observation files name their condition in a "
         "Condition column; a condition's perturbation is written in the vocabulary of "
         "phoskintime.networkmodel.sim.experiments (see phoskintime.networkmodel.data.conditions)."),
    _opt("kinopt_alpha_source", "choice", "workbook",
         "KinOpt α: workbook (the selected start, legacy) | ensemble_mean (mean α over the accepted KinOpt starts "
         "within kinopt_ensemble_tol of the best; needs kinopt_run_dir) | ensemble_member (one start, "
         "kinopt_ensemble_member; the ensemble driver script runs every member).",
         choices=("workbook", "ensemble_mean", "ensemble_member")),
    _opt("kinopt_run_dir", "path", "",
         "KinOpt run folder holding General/multistart_params.npz and General/multistart_summary.csv (per start)."),
    _opt("kinopt_ensemble_tol", "float", 0.01,
         "Relative objective window of the KinOpt ensemble: accepted starts with fun <= best·(1 + tol).", low=0.0),
    _opt("kinopt_ensemble_member", "int", -1, "KinOpt start_id used by kinopt_alpha_source = ensemble_member.",
         low=-1),
    # --- likelihood (LK-1) ----------------------------------------------------------------------------------------
    _opt("observation_model", "choice", "linear_fc_mse",
         "Data term: linear_fc_mse (legacy: Σ_m λ_m MSE_m on fold changes) | log_fc_gaussian (−log likelihood of ln "
         "fold changes, z ~ N(ẑ, σ_m²), per-modality σ_m; LK-1) | likelihood (each layer's PEtab noise model: "
         "noise_distribution on noise_transformation, or its [[observables]] entry's noise / transformation; the "
         "defaults are log_fc_gaussian's; phoskintime.networkmodel.fit.noise).",
         choices=("linear_fc_mse", "log_fc_gaussian", "likelihood")),
    _opt("noise_distribution", "choice", "normal",
         "observation_model = likelihood: the noise distribution of a layer whose [[observables]] entry sets none: "
         "normal | laplace (σ_m is the Laplace scale b).", choices=("normal", "laplace")),
    _opt("noise_transformation", "choice", "log",
         "observation_model = likelihood: the transformation the noise is on, for a layer whose [[observables]] "
         "entry sets none: log (default, log_fc_gaussian's) | log10 | lin.", choices=("log", "log10", "lin")),
    _opt("noise_sigma", "choice", "estimated",
         "log_fc_gaussian: estimated (σ_m a parameter of the problem with LK-2's prior ln σ_m ~ N(ln δ_m, "
         "sigma_prior_sd), optimised with θ in the fit and the profiles; phoskintime.networkmodel.fit.noise) | fixed at "
         "noise_delta_<m>.", choices=("estimated", "fixed")),
    _opt("noise_delta_protein", "float", 0.1, "Per-modality δ (sd of ln FC) for protein: fixed σ and LK-2 σ prior.",
         low=0.0),
    _opt("noise_delta_mrna", "float", 0.1, "Per-modality δ (sd of ln FC) for mRNA.", low=0.0),
    _opt("noise_delta_phospho", "float", 0.1, "Per-modality δ (sd of ln FC) for phosphosites.", low=0.0),
    _opt("profile_walk", "choice", "restarts",
         "Walk of the profile likelihoods: restarts (every step re-optimised from the previous point and from "
         "profile_restarts jittered copies of it; phoskintime.networkmodel.uncertainty.profile_walk, KNOWN_ISSUES V44) | legacy (sbmlsim's "
         "walk, previous point only: its intervals can be too narrow; for reproducing earlier results).",
         choices=("restarts", "legacy")),
    _opt("profile_restarts", "int", 8, "Jittered restarts at every step of profile_walk = restarts.", low=0),
    _opt("n_eff_rule", "choice", "rows",
         "Effective sample size behind the profile threshold: rows (legacy) | autocorrelation (per series, from the "
         "lag-1 autocorrelation of the residuals: n·(1−ρ)/(1+ρ); N36, GP-smoothed data).",
         choices=("rows", "autocorrelation")),
    _opt("observable_reference", "choice", "baseline_time",
         "Fold-change reference: baseline_time (legacy: data scaled to their first time, model divided by its value "
         "there) | control (data are FC vs the unstimulated control as given; model divided by its pre-stimulus steady "
         "state; needs initial_condition_policy steady_state_all and scaling_method none).",
         choices=("baseline_time", "control")),
    _opt("stimulus_time", "str", "",
         "Time (min) of the stimulus when the data start after it (#112), e.g. fold changes against a time-matched "
         "control without a t = 0 sample. It heads every time grid: the solver starts there from the steady state, "
         "every data drive is 1 there (the control's fold change, an assumption, not data) and no observation is "
         "added. Empty (default): the first time of each grid. Needs observable_reference = control."),
    # --- the fold change (no-hardcoding phase 2; today's values are the defaults) ---------------------------------
    _opt("fc_floor", "float", 1e-12,
         "Floor of every model fold change: max(x, fc_floor) / max(x_ref, fc_floor), and of the predictions under "
         "a log transformation (phoskintime.networkmodel.data.baselines; 1e-12 since N7).", low=1e-300),
    _opt("rna_reference_time", "str", "",
         "Time (min) the model's mRNA fold change is taken against. Empty (default): the first RNA time (the first "
         "protein time under observable_reference = control). A number must be a time of the observation grids; "
         "with scaling_method = fc_start it must be the first RNA time (the data are scaled to it)."),
    # --- posterior (Laplace in sbmlsim) and the σ prior -------------------------------------------------------
    _opt("max_pho_frac", "float", 0.3,
         "initial_condition_policy = data: the largest phosphorylated fraction of a protein at the start; the "
         "sites' starting values are scaled so their sum is at most max_pho_frac of the protein "
         "(model.initial_conditions.build_y0_from_data). 0.3 (legacy) limits one site's fold change to about "
         "1/0.3 = 3.3.", low=1e-6, high=1.0),
    # --- how a steady state is computed (KNOWN_ISSUES V57, owner decision 2026-12-20; sim.steady) ---------------
    _opt("steady_state_method", "choice", "simulation",
         "How a steady state is computed (initial_condition_policy steady_state_all, a model without data that "
         "starts at its steady state): simulation (default; the model held at t0 integrated until max |dy/dt| <= "
         "steady_state_tol) | simulation+newton (then a Newton polish, kept only if it lowers max |dy/dt|). newton "
         "(roadrunner's Newton solver alone, v0.7.x) is refused for a new run; runs made before the option are "
         "rebuilt with it (V65).",
         choices=("simulation", "simulation+newton"), run_default="newton"),
    _opt("steady_state_max_time", "float", 1e7,
         "Simulated-time limit of a steady-state simulation, minutes of model time after t0; past it the steady "
         "state is refused with an error naming the time reached and the last max |dy/dt|.", low=1e-12),
    _opt("steady_state_wall_time", "float", 60.0,
         "Wall-time limit of one steady state, seconds (the simulation, the Newton polish and the stability "
         "check); past it the steady state is refused with an error instead of a stall.", low=1e-12),
    # --- what a run records (bundle schema 1.2)-------------------------------------------------------------------
    _opt("prescribed", "str", "",
         "Rows that are model inputs the user prescribes, not observations: comma-separated protein:<gene>, "
         "rna:<gene> or phospho:<gene>:<site>. They are still read as they always were (the fit is unchanged); the "
         "bundle marks them role = prescribed in trajectories and leaves them out of its metrics, and the "
         "goodness-of-fit R² leaves them out. Empty (the default): every row is observed."),
    _opt("dense_trajectory_points", "int", 0,
         "0 (default): no dense trajectory. N > 0: the run also simulates the fitted model on N evenly spaced times "
         "from the first to the last observation time, plus the observation times, and writes "
         "model_trajectories_dense.csv (the bundle's trajectories_dense table), so a peak between observations "
         "shows.", low=0, high=100000),
    _opt("portable_paths", "bool", False,
         "Bundle paths: false (legacy) writes the run's paths as they are, absolute; true writes paths under the "
         "project folder relative to it, the code folder as phoskintime==<version> and the home folder as ~, so a "
         "published bundle does not show the machine's folder names (manifest portable_paths)."),
    _opt("sigma_prior_sd", "float", 1.0, "sd of ln σ_m ~ N(ln δ_m, sd): the σ_m prior of log_fc_gaussian (fit, "
         "profiles, PEtab and the posterior; formerly bayes_sigma_prior_sd).", low=0.0),
)

BY_KEY = {o.key: o for o in OPTIONS}
# options renamed in v0.7.0: new key -> the key older runs recorded
RENAMED = {"sigma_prior_sd": "bayes_sigma_prior_sd"}


def _removed_choices() -> dict:
    """{option key: {value: message}}: values a finished run may hold (its rebuild uses them) but a new run cannot
    select; the config key and the command-line flag refuse them with the message."""
    from phoskintime.networkmodel.sim.steady import LEGACY_METHOD, LEGACY_REFUSAL

    from phoskintime.networkmodel.data.dataset import LEGACY_REFUSAL as STRICTNESS_REFUSAL, REBUILD_ONLY

    return {"steady_state_method": {LEGACY_METHOD: LEGACY_REFUSAL},
            "input_strictness": {REBUILD_ONLY: STRICTNESS_REFUSAL}}


class OptionError(ValueError):
    """An option value or a combination of option values that cannot be used."""

    pass


def coerce(opt: Option, value):
    """Validated value of one option (raises OptionError with the key and the allowed values).

    "choice" values are stripped and lower-cased; "bool" accepts booleans, 0/1 and the strings 1/true/yes/on and
    0/false/no/off; "float" and "int" are converted and checked against ``low`` and ``high``; "path" is stripped;
    other kinds are returned unchanged.

    Args:
        opt (Option): The option.
        value (Any): The raw value; None gives the option's default.

    Returns:
        Any: The validated value.

    Raises:
        OptionError: If the value is not allowed for the option.
    """
    if value is None:
        return opt.default
    if opt.kind == "choice":
        v = str(value).strip().lower()
        removed = _removed_choices().get(opt.key, {})
        if v in removed:
            raise OptionError(f"[networkmodel] {removed[v]}")
        if v not in opt.choices:
            raise OptionError(f"[networkmodel] {opt.key} must be one of {opt.choices}, got {value!r}.")
        return v
    if opt.kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
            return value.strip().lower() in {"1", "true", "yes", "on"}
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        raise OptionError(f"[networkmodel] {opt.key} must be true or false, got {value!r}.")
    if opt.kind in ("float", "int"):
        try:
            v = float(value) if opt.kind == "float" else int(value)
        except (TypeError, ValueError) as exc:
            raise OptionError(f"[networkmodel] {opt.key} must be a number, got {value!r}.") from exc
        if opt.low is not None and v < opt.low or opt.high is not None and v > opt.high:
            raise OptionError(f"[networkmodel] {opt.key} must be in [{opt.low}, {opt.high}], got {value!r}.")
        return v
    if opt.kind == "path":
        return str(value).strip()
    if opt.kind == "table":
        return _table(opt, value)
    return value


def _table(opt: Option, value) -> dict:
    """A "table" option: {name: text}, from a TOML table or from ``name:text, name:text`` (the command line)."""
    if isinstance(value, str):
        pairs = {}
        for item in (x.strip() for x in value.split(",")):
            if not item:
                continue
            name, sep, text = item.partition(":")
            if not sep or not name.strip() or not text.strip():
                raise OptionError(f"[networkmodel] {opt.key}: each entry is <name>:<value>, got {item!r}.")
            if name.strip() in pairs:
                raise OptionError(f"[networkmodel] {opt.key}: {name.strip()!r} is given twice.")
            pairs[name.strip()] = text.strip()
        return pairs
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, str) and v.strip()
                                              for k, v in value.items()):
        raise OptionError(f"[networkmodel] {opt.key} must be a table of names to text values "
                          f"(e.g. SMAD3 = \"S_423\"), got {value!r}.")
    return {k.strip(): v.strip() for k, v in value.items()}


PRESCRIBED_LAYERS = ("protein", "rna", "phospho")


def prescribed_keys(text) -> set:
    """The rows ``prescribed`` names: ``{(layer, gene, site or None)}``.

    Args:
        text (str | None): The option value, e.g. ``"protein:EGFR, phospho:EGFR:Y_1068"``.

    Returns:
        set: One tuple per entry; an empty set for an empty value.

    Raises:
        OptionError: An entry with an unknown layer, or a site where none belongs (or none where one does).
    """
    out = set()
    for raw in str(text or "").split(","):
        item = raw.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(":")]
        layer = parts[0].lower()
        ok = (layer in ("protein", "rna") and len(parts) == 2) or (layer == "phospho" and len(parts) == 3)
        if not ok or not all(parts[1:]):
            raise OptionError(f"[networkmodel] prescribed: {item!r} is not protein:<gene>, rna:<gene> or "
                              "phospho:<gene>:<site>.")
        out.add((layer, parts[1], parts[2] if layer == "phospho" else None))
    return out


def parse_config(cfg: dict) -> dict:
    """All registered options from the ``[networkmodel]`` table (defaults where absent), validated.

    Args:
        cfg (dict): The ``[networkmodel]`` config table.

    Returns:
        dict: {option key: validated value} for every option in ``OPTIONS``.

    Raises:
        OptionError: If a value is invalid or a combination cannot work (``check_combinations``).
    """
    out = {o.key: coerce(o, cfg.get(o.key)) for o in OPTIONS}
    check_combinations(out)
    return out


def check_combinations(values: dict, *, scaling_method: str | None = None,
                       initial_condition_policy: str | None = None) -> None:
    """Combinations that cannot work (raised before any fit).

    Checks: a ``kinopt_alpha_source`` other than "workbook" needs ``kinopt_run_dir``; "ensemble_member" needs
    ``kinopt_ensemble_member >= 0``; ``observable_reference = "control"`` needs ``initial_condition_policy =
    "steady_state_all"`` and ``scaling_method`` "none" (or "raw"), each checked only when given;
    ``weight_smoothing_kin_source = "data"`` needs ``kinopt_run_dir``, ``weight_smoothing_kin = 0`` and no
    ``weight_smoothing_estimate``; ``weight_smoothing_tf_source = "data"`` is refused (TFOpt has no per-start results).

    Args:
        values (dict): {option key: value}.
        scaling_method (str | None): The run's scaling method, or None to skip that check.
        initial_condition_policy (str | None): The run's initial-condition policy, or None to skip that check.

    Raises:
        OptionError: If a combination cannot work.
    """
    if values.get("kinopt_alpha_source", "workbook") != "workbook" and not values.get("kinopt_run_dir"):
        raise OptionError("[networkmodel] kinopt_alpha_source other than 'workbook' needs kinopt_run_dir (the KinOpt "
                          "run folder with General/multistart_params.npz).")
    if values.get("kinopt_alpha_source") == "ensemble_member" and int(values.get("kinopt_ensemble_member", -1)) < 0:
        raise OptionError("[networkmodel] kinopt_alpha_source = 'ensemble_member' needs kinopt_ensemble_member >= 0.")
    prescribed_keys(values.get("prescribed", ""))
    if values.get("observable_reference") == "control":
        if initial_condition_policy is not None and initial_condition_policy != "steady_state_all":
            raise OptionError("[networkmodel] observable_reference = 'control' needs initial_condition_policy = "
                              "'steady_state_all' (the model's control is its pre-stimulus steady state).")
        if scaling_method is not None and str(scaling_method) not in ("none", "raw"):
            raise OptionError("[networkmodel] observable_reference = 'control' needs scaling_method = 'none' (the data "
                              "are already fold changes against the control).")
    if values.get("weight_smoothing_estimate") and values.get("weight_smoothing_signed") == "exclude":
        # an estimated λ needs a defined target for every row (the excluded rows would have none)
        pass
    if values.get("weight_smoothing_tf_source", "fixed") == "data":
        raise OptionError("[networkmodel] weight_smoothing_tf_source = 'data' needs TFOpt's per-start weights; TFOpt "
                          "publishes no per-start results that PhosKinTime reads (only the selected start's α and "
                          "β, in the workbook or the run bundle). Use weight_smoothing_tf_source = 'fixed' with "
                          "weight_smoothing_tf.")
    if values.get("weight_smoothing_kin_source", "fixed") == "data":
        if not values.get("kinopt_run_dir"):
            raise OptionError("[networkmodel] weight_smoothing_kin_source = 'data' needs kinopt_run_dir (the KinOpt "
                              "run folder with General/multistart_params.npz): λ per site comes from the spread of "
                              "KinOpt's α across its starts.")
        if float(values.get("weight_smoothing_kin", 0.0) or 0.0) != 0.0:
            raise OptionError("[networkmodel] weight_smoothing_kin_source = 'data' sets λ per site from KinOpt's "
                              "starts; leave weight_smoothing_kin at 0 (it would be ignored).")
        if values.get("weight_smoothing_estimate"):
            raise OptionError("[networkmodel] weight_smoothing_kin_source = 'data' and weight_smoothing_estimate "
                              "both set λ_kin; choose one.")


def add_arguments(parser, defaults: dict) -> None:
    """One command-line flag per option (default: the config value in ``defaults``).

    Args:
        parser (argparse.ArgumentParser): The parser to extend.
        defaults (dict): {option key: default value}; absent keys take the option's default.
    """
    for o in OPTIONS:
        d = defaults.get(o.key, o.default)
        if o.kind == "choice" and o.key in _removed_choices():  # a removed value: refused with its message
            parser.add_argument(o.flag, dest=o.key, default=d, type=lambda s, _o=o: _choice_flag(_o, s),
                                metavar="{" + ",".join(o.choices) + "}", help=o.help)
        elif o.kind == "choice":
            parser.add_argument(o.flag, dest=o.key, choices=list(o.choices), default=d, help=o.help)
        elif o.kind == "bool":
            parser.add_argument(o.flag, dest=o.key, default=d, type=lambda s, _o=o: coerce(_o, s), help=o.help)
        elif o.kind == "float":
            parser.add_argument(o.flag, dest=o.key, default=d, type=lambda s, _o=o: coerce(_o, s), help=o.help)
        elif o.kind == "int":
            parser.add_argument(o.flag, dest=o.key, default=d, type=lambda s, _o=o: coerce(_o, s), help=o.help)
        elif o.kind == "table":
            parser.add_argument(o.flag, dest=o.key, default=d, type=lambda s, _o=o: coerce(_o, s), help=o.help,
                                metavar="NAME:VALUE,...")
        else:
            parser.add_argument(o.flag, dest=o.key, default=d, help=o.help)


def _choice_flag(opt: Option, value):
    """A choice flag's value, refused (argparse's error, with ``coerce``'s message) when not allowed."""
    import argparse

    try:
        return coerce(opt, value)
    except OptionError as err:
        raise argparse.ArgumentTypeError(str(err)) from None


def effective(args) -> dict:
    """The options as a run uses them (for metadata.json ``effective_settings["options"]``).

    Args:
        args (argparse.Namespace): The parsed command line.

    Returns:
        dict: {option key: value}; the option's default where ``args`` lacks the key.
    """
    out = {o.key: getattr(args, o.key, o.default) for o in OPTIONS}
    for key, removed in _removed_choices().items():  # a live run with a removed value (V65)
        if str(out.get(key, "")).strip().lower() in removed:
            raise OptionError(f"[networkmodel] {removed[str(out[key]).strip().lower()]}")
    return out


def from_run(eff: dict) -> dict:
    """Options of a finished run (its effective_settings). Recorded values win; older runs recorded the regulator
    options at the top level of effective_settings; anything not recorded takes the value assumed for old runs.

    Args:
        eff (dict): The run's ``effective_settings`` from metadata.json.

    Returns:
        dict: {option key: value} for every option in ``OPTIONS``.
    """
    recorded = dict(eff.get("options") or {})
    out = {}
    for o in OPTIONS:
        old = RENAMED.get(o.key)
        if o.key in recorded:
            out[o.key] = recorded[o.key]
        elif o.key in eff:
            out[o.key] = eff[o.key]
        elif old is not None and old in recorded:  # recorded under its former name
            out[o.key] = recorded[old]
        else:
            out[o.key] = o.assumed_for_old_runs()
    return out


def noise_delta(values: dict) -> dict:
    """{modality: δ_m} from the per-modality keys.

    Args:
        values (dict): Option values with ``noise_delta_<modality>`` keys.

    Returns:
        dict: {modality: δ as float} for protein, mrna and phospho; 0.1 for an absent key.
    """
    return {m: float(values.get(f"noise_delta_{m}", 0.1)) for m in NOISE_MODALITIES}
