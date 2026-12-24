"""The network and ``System`` of a run, from its inputs and settings.

Main entry points: ``build_run_system`` (the one path from the inputs and a run's settings to the network and
``System``), ``live_settings`` (a live run's settings in the recorded form) and ``load_run_system`` (the fitted System of
a finished run). The estimation problem built on top (loss data, bounds, prior, objective) and its rebuild from the
run's model specification are ``phoskintime.networkmodel.fit.problem``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from phoskintime.networkmodel.model.build_matrix import build_W_parallel, build_tf_matrix
from phoskintime.networkmodel.data.io import load_data
from phoskintime.networkmodel.model.network import KinaseInput, System
from phoskintime.networkmodel.utils import mechanism_bounds, normalize_fc_to_t0

from phoskintime.config.logconf import setup_logger

logger = setup_logger()


def live_settings(args) -> dict:
    """The settings ``build_run_system`` reads, from a live run's arguments (the runner): the same keys a finished run
    records in metadata.json effective_settings (phoskintime.networkmodel.run.run_settings).

    Args:
        args (argparse.Namespace): The runner's parsed arguments.

    Returns:
        dict: scaling_method, time_points (protein, rna, phospho), parameterisation, model_code,
        initial_condition_policy, steady_state_tol and options.
    """
    from phoskintime.networkmodel.run import options as _options
    from phoskintime.networkmodel.run.config import MODEL, SCALING_METHOD

    return {"scaling_method": getattr(args, "scaling_method", None) or SCALING_METHOD,
            "time_points": {"protein": [float(x) for x in args.time_points_protein],
                            "rna": [float(x) for x in args.time_points_rna],
                            "phospho": [float(x) for x in args.time_points_phospho]},
            "parameterisation": str(getattr(args, "parameterisation", "softplus")),
            "model_code": int(getattr(args, "model_code", MODEL)),
            "initial_condition_policy": str(getattr(args, "initial_condition_policy", "data")),
            "steady_state_tol": float(getattr(args, "steady_state_tol", 1e-8)),
            "options": _options.effective(args)}


def kinase_network_for_rebuild(df_kin, cfg: dict):
    """The kinase network a rebuild uses: the pruned network the fit saved (``cfg["preprocessed_kinase_net"]``, when the
    fit ran network preprocessing), else ``df_kin``.

    Args:
        df_kin (pd.DataFrame): The kinase network from the inputs.
        cfg (dict): The run configuration.

    Returns:
        pd.DataFrame: The kinase network to use.

    Raises:
        FileNotFoundError: If the saved pruned network is named but missing.
    """
    pruned = (cfg or {}).get("preprocessed_kinase_net")
    if not pruned:
        return df_kin
    path = Path(pruned)
    if not path.is_file():
        raise FileNotFoundError(f"preprocessed kinase network not found: {path}")
    return pd.read_csv(path)


def dirichlet_rows(mechanism, idx, W_global, *, weight_smoothing: bool = False, tf_mat=None) -> dict:
    """λ option 4 (``fit.dirichlet``): edge set -> its fitted rows (``fit.dirichlet.prepare``), and the edge entities
    of the parameter table on ``idx.edge_entities``. {} when the mechanism fits no network weights.

    The built-in sets take ``weights = "dirichlet"``: ``site_kinases`` (the kinase network W: rows the sites, entities
    (``<protein>_<site>``, kinase)) and ``regulators`` (the TF network ``tf_mat``: rows the target proteins, entities
    (target, TF); the shares are of |w|, each edge keeps the sign of the given weight). A file's own sets are refused
    (open item of phase 4), as is weight_smoothing_estimate (λ option 1 fits the same weights another way).

    Args:
        mechanism: The run's Mechanism.
        idx: The network index (``proteins``, ``sites``, ``kinases``); ``edge_entities`` is set on it.
        W_global: The kinase network (sites × kinases).
        weight_smoothing (bool): weight_smoothing_estimate is on (refused with λ option 4).
        tf_mat: The TF network (targets × TFs, both indexed like ``idx.proteins``); needed for ``regulators``.

    Returns:
        dict: edge set -> ``fit.dirichlet.prepare``'s result.

    Raises:
        ValueError: A file's own set, weight_smoothing_estimate, or ``regulators`` without ``tf_mat``.
    """
    from phoskintime.networkmodel.fit.dirichlet import prepare
    from phoskintime.networkmodel.model import edges as _edges

    sets = _edges.estimated(mechanism)
    idx.edge_entities = {}
    if not sets:
        return {}
    other = [s.id for s in sets if s.id not in ("site_kinases", "regulators")]
    if other:
        raise ValueError(f"weights = \"dirichlet\" (λ option 4) on {other}: a run fits the weights of the built-in "
                         "sets site_kinases (the kinase network) and regulators (the TF network) only, so far")
    if weight_smoothing:
        raise ValueError("weights = \"dirichlet\" (λ option 4) and weight_smoothing_estimate (λ option 1) both fit "
                         "the network weights: use one")
    out = {}
    for s in sets:
        if s.id == "site_kinases":
            rows = []
            for i, p in enumerate(idx.proteins):
                rows.extend(f"{p}_{site}" for site in idx.sites[i])
            kinases = list(idx.kinases)
            prep = prepare(W_global, lambda r, c: (rows[r], str(kinases[c])), s.dirichlet.floor)
        else:  # regulators: targets × TFs, both in the order of idx.proteins (model.build_matrix.build_tf_matrix)
            if tf_mat is None:
                raise ValueError("weights = \"dirichlet\" (λ option 4) on regulators needs the TF network")
            proteins = [str(p) for p in idx.proteins]
            prep = prepare(tf_mat, lambda r, c: (proteins[r], proteins[c]), s.dirichlet.floor)
        out[s.id] = prep
    idx.edge_entities = {eid: list(prep["entities"]) for eid, prep in out.items()}
    return out


#: value source -> (the tool's name, its [networkmodel] key, the adapter's edge set, the source's kind)
BETA_SOURCES = {"kinopt_beta": ("KinOpt", "kinopt", "site_kinases", "kinase"),
                "tfopt_beta": ("TFOpt", "tfopt", "regulators", "TF")}


def declared_from_tool(g, entities, source_beta: dict, site_beta: dict, *, held: bool, source: str = "kinopt_beta",
                       log=None) -> np.ndarray:
    """The values of a file's own group with ``value = "kinopt_beta"`` or ``"tfopt_beta"`` (model.mechanism
    VALUE_SOURCES; ``BETA_SOURCES``): the tool's β of each entity: per protein or kinase the source-level β (``Beta
    Values`` rows without a Psite: a kinase's, or a TF's), per site the β of the source's own phosphosite (rows with
    one; 0 for a site without a row). A held group (``estimate = false``) takes them as they are (signed: the β of one
    source sum to 1 and may be negative); a fitted group starts at max(|β|, ``model.mechanism.VALUE_FLOOR``), its θ
    coordinate being log / softplus (positive).

    Raises:
        ValueError: No workbook of the tool (no β at all).
    """
    from phoskintime.networkmodel.model.mechanism import VALUE_FLOOR

    tool, key, _, _ = BETA_SOURCES[source]
    if not source_beta and not site_beta:
        raise ValueError(f"the mechanism file's group {g.id} takes value = \"{source}\", but the run has no {tool} "
                         f"workbook ([networkmodel] {key}): give the workbook, or a number")
    if g.per == "site":
        vals = [float(site_beta.get((str(p), str(s)), 0.0)) for p, s in entities]
    else:
        vals = [float(source_beta.get(str(e), 0.0)) for e in entities]
    arr = np.asarray(vals, dtype=float)
    if held:
        return arr
    negative, floored = int((arr < 0).sum()), int((np.abs(arr) < VALUE_FLOOR).sum())
    if (negative or floored) and log is not None:
        log.warning(f"[Model] {g.id} is fitted from {tool}'s β: {negative} of {arr.size} are negative (started at "
                    f"their magnitude; a fitted group is positive) and {floored} are below {VALUE_FLOOR:g} (0 for an "
                    f"entity without a row; started at {VALUE_FLOOR:g})")
    return np.maximum(np.abs(arr), VALUE_FLOOR)


def _reference_time(opts, args) -> float:
    """The run's reference time, where a declared TF drive is 1 (TFOpt#31): its ``stimulus_time`` when set, else the
    first time of its grids (as a latent TF's first knot, model.latent_tf)."""
    from phoskintime.config_loader import stimulus_time_of

    st = stimulus_time_of(opts)
    if st is not None:
        return float(st)
    return float(min(np.min(args.time_points_protein), np.min(args.time_points_rna), np.min(args.time_points_phospho)))


def build_run_system(args, cfg: dict, run_eff: dict, *, preprocess=None, log=None, finished_run: bool = False):
    """The run's network and System, built from its inputs and settings: the ONE path from the inputs to the model,
    used by the fit (runner), the posterior/profile/multistart-worker rebuild and the analysis scripts (DECISIONS_S6
    3c), so all of them use the same network.

    Steps: data loading and scaling (phoskintime.networkmodel.data.io.load_data, with the run's options), normalize_fc_steady, the
    mechanistic site filter (phospho rows of (protein, site) pairs without a kinase edge), optional network
    preprocessing (``preprocess``: the runner's hyperedge pruning; a rebuild passes the pruned network the fit saved,
    ``cfg["preprocessed_kinase_net"]``), the regulators (tf_orphan_policy, weight smoothing; N31, N32), the
    observation filters, W and the TF matrix, the kinase/TF drives, the defaults (c_k start per ck_prior_centre) and
    the initial conditions.

    ``args``: inputs (kinase_net, tf_net, ms, rna, kinopt, tfopt), cores, normalize_fc_steady,
    use_initial_condition_from_data; ``run_eff``: load_run_settings(run) for a rebuild, live_settings(args) for the
    fit. Returns a SimpleNamespace (idx, df_kin, df_tf_model, tf_info, df_prot, df_rna, df_pho, df_prot_raw, kin_in,
    W_global, tf_mat, tf_deg, defaults, sys, kin_beta_map, tf_beta_map, options, report).

    The run's options are set on ``args`` (they drive ``load_data``), as are its scaling method and time grids.

    Args:
        args (argparse.Namespace | SimpleNamespace): Inputs and switches as above; modified in place.
        cfg (dict): The run configuration (``preprocessed_kinase_net`` for a rebuild).
        run_eff (dict): The run's settings.
        preprocess (Callable | None): The runner's network preprocessing, or None.
        log (logging.Logger | None): Logger; None uses this module's logger.
        finished_run (bool): The rebuild of a finished run (``load_run_system``, ``fit.problem.load_problem``):
            rules for new runs only (V29's refusal of "state" for an unregulated TF) let it rebuild as it ran.

    Returns:
        SimpleNamespace: The fields listed above, plus weight_cfg.

    Raises:
        ValueError: If the run's model code differs from the loaded configuration's model.
    """
    from phoskintime.networkmodel.run import options as _options
    from phoskintime.networkmodel.model import parameterisation as _param_mode

    log = log or logger
    _param_mode.set_mode(str(run_eff.get("parameterisation", "softplus")))  # T1.1: the run's own coordinate
    from phoskintime.networkmodel.run.config import MODEL as _current_model

    if run_eff.get("model_code") is not None and int(run_eff["model_code"]) != int(_current_model):
        raise ValueError(
            f"The run used model {run_eff['model_code']} but the loaded configuration selects model {_current_model}; "
            "rebuild with the run's configuration (--conf / PHOSKINTIME_NETWORKMODEL_CONFIG) (N7, 6a)."
        )
    from phoskintime.config_loader import stimulus_time_of

    opts = _options.from_run(run_eff)
    for key, value in opts.items():  # the run's options drive load_data (missing_alpha_policy, signs, KinOpt α)
        setattr(args, key, value)
    args.scaling_method = run_eff["scaling_method"]
    args.time_points_protein = np.asarray(run_eff["time_points"]["protein"], dtype=float)
    args.time_points_rna = np.asarray(run_eff["time_points"]["rna"], dtype=float)
    args.time_points_phospho = np.asarray(run_eff["time_points"]["phospho"], dtype=float)
    report = {}

    df_kin, df_tf, df_prot, df_pho, df_rna, kin_beta_map, tf_beta_map = load_data(args)
    # replicates (study inputs): the pipeline below works on the replicate means (data.replicates); the loss gets
    # every replicate row back at the end. Without a replicate column this changes nothing.
    from phoskintime.networkmodel.data import replicates as _replicates

    _full = {"prot": df_prot, "pho": df_pho, "rna": df_rna}
    df_prot, df_pho, df_rna = (_replicates.means(df_prot), _replicates.means(df_pho), _replicates.means(df_rna))
    if any(_replicates.has(v) for v in _full.values()):
        report["replicates"] = {k: _replicates.counts(v) for k, v in _full.items()}
    from phoskintime.networkmodel.data import weight_adapter as _weights
    from phoskintime.networkmodel.data import io as _nm_io

    # the one adapter between the external network-weight results and the model (data.weight_adapter): per built-in
    # edge set its β (and the provenance of values read from them)
    weights = _weights.from_load(args, source_beta={"site_kinases": kin_beta_map, "regulators": tf_beta_map},
                                 site_beta={"site_kinases": dict(_nm_io.KINOPT_SITE_BETA),
                                            "regulators": dict(_nm_io.TFOPT_SITE_BETA)})
    # Issue #82: the conditions of this input set. Without a conditions table and without a Condition column in the
    # observation files this is the one implicit condition "default" and nothing below changes.
    from phoskintime.networkmodel.data import conditions as _conditions

    _table = getattr(_nm_io.LAST_DATASET, "conditions", None)
    _observed = [c for df in (df_prot, df_pho, df_rna) if df is not None and "condition" in getattr(df, "columns", ())
                 for c in df["condition"].astype(str).unique()]
    conditions = _conditions.conditions_of(_table, observed=_observed)
    report["conditions"] = {"n": len(conditions), "ids": [c.id for c in conditions],
                            "declared": _table is not None,
                            "perturbations": {c.id: [p.kind for p in c.perturbations] for c in conditions
                                              if c.perturbations}}
    if len(conditions) > 1:
        log.info("[Conditions] %d conditions: %s (issue #82: the kinetic parameters are shared; each condition has "
                 "its own data, drive, initial state and declared perturbations)", len(conditions),
                 ", ".join(c.id for c in conditions))

    if args.normalize_fc_steady:
        if len(conditions) > 1:  # each condition's series by its own t = 0 value (KNOWN_ISSUES V58)
            df_prot = _conditions.per_condition(df_prot, normalize_fc_to_t0)
            df_pho = _conditions.per_condition(df_pho, normalize_fc_to_t0)
            _full = {k: (_conditions.per_condition(v, normalize_fc_to_t0) if k != "rna" and _replicates.has(v)
                         else v) for k, v in _full.items()}
            log.info("[Data] Normalized protein and phospho FC to t=0, per condition (%d conditions).",
                     len(conditions))
        else:
            df_prot = normalize_fc_to_t0(df_prot)
            df_pho = normalize_fc_to_t0(df_pho)
            _full = {k: (normalize_fc_to_t0(v) if k != "rna" and _replicates.has(v) else v)
                     for k, v in _full.items()}
            log.info("[Data] Normalized protein and phospho FC to t=0.")

    df_prot_raw = df_prot.copy()

    for _df in (df_kin, df_pho):
        _df["protein"] = _df["protein"].astype(str).str.strip()
    df_kin["psite"] = df_kin["psite"].astype(str).str.strip()
    df_pho["psite"] = df_pho["psite"].astype(str).str.strip()

    # Mechanistic site filter: phospho rows only for (protein, site) pairs with a kinase edge -- or, under
    # entities_from = "data", every measured site (it then gets the mechanism file's basal inflow, checked below).
    kin_site_pairs = set(zip(df_kin["protein"].values, df_kin["psite"].values))
    data_entities = None
    if str(opts.get("entities_from", "network")) == "data":
        data_entities = {"proteins": sorted({str(p) for d in (df_prot, df_rna, df_pho) if d is not None
                                             for p in d["protein"].astype(str)}),
                         "sites": sorted({(str(p), str(s)) for p, s in zip(df_pho["protein"], df_pho["psite"])})}
        kin_site_pairs |= set(data_entities["sites"])
    df_pho_unfiltered = df_pho.copy()  # orphan TFs' own sites, for tf_data_drive_measurement = "phospho" (N31)
    n_before = len(df_pho)
    pairs = list(zip(df_pho["protein"].values, df_pho["psite"].values))
    keep = np.fromiter(((p, s) in kin_site_pairs for (p, s) in pairs), dtype=bool, count=len(pairs))
    df_pho = df_pho.loc[keep].copy()
    report["phospho_site_filter"] = {"rows_before": int(n_before), "rows_after": int(len(df_pho))}
    log.info(f"[Phospho] Mechanistic site filter: {n_before} → {len(df_pho)} (dropped {n_before - len(df_pho)})")

    if preprocess is not None:
        df_kin = preprocess(df_kin, df_tf, df_prot, df_pho, df_rna)
    else:
        df_kin = kinase_network_for_rebuild(df_kin, cfg)

    # the reactions, forms and bound rules of the model (phoskintime.networkmodel.model.mechanism): the run's file or
    # PhosKinTime's own file of the model; the Index takes its [forms], the start values read its bound rules
    from phoskintime.networkmodel.model import mechanism as _mechanism
    from phoskintime.networkmodel.run.config import MODEL as _MODEL

    mechanism = _mechanism.for_run(str(opts.get("mechanism", "") or ""), int(run_eff.get("model_code", _MODEL)))

    # N31, N32: the run's own regulator settings.
    from phoskintime.networkmodel.data.tf_orphans import attach_tf_drive, drop_driven_observations, prepare_regulators

    # N32 (owner decision 2026-12-21): negative kinase weights, sites without kinase weight, the data-driven λ
    _options.check_combinations(opts)
    negative_kinase = str(opts["negative_kinase_weights"])
    if negative_kinase == "inhibit":
        from phoskintime.networkmodel.data.tf_orphans import check_inhibit_mechanism

        try:
            check_inhibit_mechanism(mechanism)
        except ValueError as err:
            raise _options.OptionError(f"[networkmodel] {err}") from None
    no_kinase = str(opts["sites_without_kinase"])
    kin_starts = None
    if str(opts["weight_smoothing_kin_source"]) == "data":
        start_edges, start_alpha, start_rec = _nm_io.kinopt_start_alpha(
            getattr(args, "kinopt", None), opts["kinopt_run_dir"], float(opts["kinopt_ensemble_tol"]))
        kin_starts = (start_edges, start_alpha)
        report["kinopt_starts_for_lambda"] = start_rec
    from phoskintime.networkmodel.data.tf_orphans import declared_drive_sites, declared_kinases

    # owner decision 2026-12-22: KinOpt's α of a site leave out a kinase with a declared drive it did not fit
    df_kin, _dds = declared_drive_sites(df_kin, mechanism.inputs.get("kinase_drive"), set(_nm_io.KINOPT_FITTED_EDGES),
                                        use_kinopt=bool(opts["use_kinopt_weights_with_declared_drives"]), log=log)
    if _dds["sites"] or _dds["not_fitted"]:
        report["declared_drive_sites"] = _dds
    _declared = declared_kinases(df_kin, mechanism.inputs.get("kinase_drive"))
    df_kin, df_tf_model, idx, tf_info = prepare_regulators(
        df_kin, df_tf, df_prot, df_pho, df_rna, drive_pho=df_pho_unfiltered, kin_beta_map=kin_beta_map,
        tf_beta_map=tf_beta_map, policy=str(opts["tf_orphan_policy"]),
        measurement=str(opts["tf_data_drive_measurement"]), fallback=str(opts["data_drive_fallback"]),
        lambda_kin=float(opts["weight_smoothing_kin"]), lambda_tf=float(opts["weight_smoothing_tf"]),
        signed=str(opts["weight_smoothing_signed"]), estimate=bool(opts["weight_smoothing_estimate"]), log=log,
        forms=mechanism.forms, negative_kinase=negative_kinase, no_kinase=no_kinase, kin_starts=kin_starts,
        entities=data_entities, kinase_fallback=str(opts["kinase_data_fallback"]),
        kinase_input=mechanism.inputs.get("kinase_drive"), finished_run=finished_run,
        kinase_has_data=str(opts["kinase_has_data"]), site_beta=dict(_nm_io.KINOPT_SITE_BETA),
        stimulus_time=stimulus_time_of(opts), tf_sites=dict(opts.get("tf_data_drive_site") or {}),
        tf_input=mechanism.inputs.get("tf_drive"), reference_time=_reference_time(opts, args))
    _kwd = tf_info.get("kinases_without_data") or {}
    if any(_kwd.get(k) for k in ("kinases", "kinases_sites_only", "sites_driven")):  # owner decisions 2026-12-22
        report["kinases_without_data"] = _kwd
    idx.site_driven_kinases = tuple(_kwd.get("sites_driven") or ())  # network.KinaseInput (and each condition's)
    _kin_in = _nm_io.INPUT_REPORT.get("kinopt") or {}
    if _kin_in.get("form") == "bundle" and not finished_run:  # owner decision 2026-12-22: the same kinase edges
        from phoskintime.networkmodel.data.tf_orphans import compare_kinopt_fallback

        try:
            report["kinopt_kinase_fallback"] = compare_kinopt_fallback(
                _kin_in.get("kinase_data"), {"mode": str(opts["kinase_data_fallback"]), **_kwd},
                set(_nm_io.KINOPT_FITTED_SITES), allow=bool(opts["allow_network_mismatch"]), log=log,
                declared=_declared)
        except ValueError as err:
            raise _options.OptionError(f"[networkmodel] kinopt = {getattr(args, 'kinopt', '')!r}: {err}") from None
    _tf_in = _nm_io.INPUT_REPORT.get("tfopt") or {}
    if _tf_in.get("form") == "bundle" and not finished_run:  # issue #107 (owner decision 2026-12-22): the same TF edges
        from phoskintime.networkmodel.data.tf_orphans import compare_tfopt_edges

        try:
            report["tfopt_tf_edges"] = compare_tfopt_edges(
                zip(df_tf["tf"], df_tf["target"]), set(_nm_io.TFOPT_FITTED_EDGES), tf_info.get("dropped_edges") or (),
                allow=bool(opts["allow_network_mismatch"]), log=log)
        except ValueError as err:
            raise _options.OptionError(f"[networkmodel] tfopt = {getattr(args, 'tfopt', '')!r}: {err}") from None
    if data_entities is not None and tf_info.get("entities_from_data", {}).get("sites_without_kinase_edge"):
        from phoskintime.networkmodel.model.parameter_table import ParameterTable

        if not any("basal_inflow" in g.tags for g in ParameterTable.of(mechanism).groups):
            bare = tf_info["entities_from_data"]["sites_without_kinase_edge"]
            raise _options.OptionError(
                f"[networkmodel] entities_from = \"data\": {len(bare)} site(s) have no kinase edge (e.g. {bare[0]}), "
                f"and the mechanism file {mechanism.path} declares no group tagged basal_inflow: write their inflow "
                "in the mechanism file (a per-site group, where = \"no_kinase\", tags = [\"basal_inflow\"]; "
                "phoskintime study init writes it)")
    if idx.no_kinase_sites and basal_group(mechanism) is None:
        raise _options.OptionError(
            f"[networkmodel] sites_without_kinase = 'basal': the sites {[f'{p}_{s}' for p, s in idx.no_kinase_sites]} "
            f"have all kinase weights zero and get a basal rate of an unknown kinase, but the mechanism "
            f"{mechanism.name!r} ({mechanism.path}) declares no parameter group tagged 'basal_inflow' (per = 'site', "
            "where = 'no_kinase'; copy k_basal from models/distributive.toml); or set sites_without_kinase = "
            "'exclude' (or 'keep').")
    if tf_info["sites_without_kinase"]["mode"] == "exclude" and tf_info["sites_without_kinase"]["sites"]:
        excluded = {tuple(p) for p in tf_info["sites_without_kinase"]["pairs"]}
        n_before = len(df_pho)
        df_pho = df_pho.loc[[(str(p), str(s)) not in excluded
                             for p, s in zip(df_pho["protein"], df_pho["psite"])]].copy()
        report["sites_without_kinase_excluded"] = {
            "sites": tf_info["sites_without_kinase"]["sites"],
            "observation_rows": tf_info["sites_without_kinase"]["observation_rows"],
            "phospho_rows_removed": int(n_before - len(df_pho))}
    from phoskintime.networkmodel.data.tf_orphans import driven_inputs

    # model_inputs.csv: what the driven TFs read -- for "phospho" the sites before the mechanistic site filter, which
    # drops an orphan TF's own sites (not in the kinase network) but is not what the drive is built from (drive_pho)
    inputs = driven_inputs(tf_info, df_prot, df_rna, df_pho_unfiltered)
    tf_drives = {}
    if len(conditions) > 1 and tf_info.get("driven"):
        # KNOWN_ISSUES V58: with several conditions each condition's data-driven TFs follow that condition's own data
        # (the same rule on its own rows); pooled, every condition would read the mean over all of them
        inputs = _condition_tf_drives(tf_info, conditions, df_prot, df_rna, df_pho_unfiltered, tf_drives)
    df_prot, df_rna, df_pho = drop_driven_observations(tf_info, df_prot, df_rna, df_pho, log=log)

    n_counts = (len(df_prot), len(df_rna), len(df_pho))
    df_prot = df_prot[df_prot["protein"].isin(idx.proteins)].copy()
    df_rna = df_rna[df_rna["protein"].isin(idx.proteins)].copy()
    df_pho = df_pho[df_pho["protein"].isin(idx.proteins)].copy()
    site_ok = np.fromiter((s in set(idx.sites[idx.p2i[p]]) for p, s in zip(df_pho["protein"], df_pho["psite"])),
                          dtype=bool, count=len(df_pho))
    report["observations_in_model"] = {
        "protein": [int(n_counts[0]), int(len(df_prot))], "rna": [int(n_counts[1]), int(len(df_rna))],
        "phospho": [int(n_counts[2]), int(len(df_pho))],
        "phospho_rows_of_sites_not_in_the_model": int((~site_ok).sum()),  # ignored by the loss (N18)
        "note": "[before, after] the restriction to the model's proteins"}
    log.info(f"[Data] Observation filtering by model index | Protein: {n_counts[0]} → {len(df_prot)}, "
             f"RNA: {n_counts[1]} → {len(df_rna)}, Phospho: {n_counts[2]} → {len(df_pho)}")

    # V71 (owner decision 2026-12-22): data_drive_fallback = "latent": the knots of each latent TF from the measured
    # times of its targets in the data the fit reads, after the refusals (model.latent_tf.plan)
    latent_spec = None
    if tf_info.get("latent"):
        import dataclasses

        from phoskintime.networkmodel.model import latent_tf as _latent

        t_start = float(min(np.min(args.time_points_protein), np.min(args.time_points_rna),
                            np.min(args.time_points_phospho)))
        try:
            latent_spec = _latent.plan(
                df_tf_model, tf_info["latent"], {"protein": df_prot, "mrna": df_rna, "phospho": df_pho}, t0=t_start,
                cap=int(opts["latent_tf_max_knots"]), conditions=[c.id for c in conditions],
                shared=bool(opts["latent_shared_across_conditions"]), smoothness=float(opts["latent_tf_smoothness"]),
                bounds=(float(opts["latent_tf_knot_lower"]), float(opts["latent_tf_knot_upper"])))
        except _latent.LatentTFError as err:
            raise _options.OptionError(f"[networkmodel] {err}") from None
        tf_info["latent_spec"] = _latent.manifest_record(latent_spec)
        idx.latent_entities = _latent.entities(latent_spec)
        idx.latent_bounds = tuple(latent_spec["bounds"])
        mechanism = dataclasses.replace(mechanism, latent_tf=True)  # the run's copy: its table has tf_latent
        report["latent_tfs"] = tf_info["latent_spec"]
        for tf, v in latent_spec["tfs"].items():
            log.warning("[TF] %s is %s: a fitted PCHIP curve through %d knots at %s (t0 fixed at 1), informed only "
                        "by its %d target(s) with data (%s)", tf, _latent.LABEL, len(v["knots"]), v["knots"],
                        len(v["targets"]), ", ".join(v["targets"][:10]))

    # The shared System's drive is the first condition's (with one condition: all of the data, as before); every
    # condition builds its own drive from its own rows (phoskintime.networkmodel.data.conditions.condition_system).
    df_prot_kin = _conditions.split(df_prot_raw, conditions[0].id)
    df_prot_kin = df_prot_kin[df_prot_kin["protein"].isin(idx.kinases)].copy()
    kin_in = KinaseInput(idx.kinases, df_prot_kin, grid=args.time_points_protein,
                         inputs=mechanism.inputs.get("kinase_drive"),
                         sites=_conditions.split(df_pho_unfiltered, conditions[0].id),
                         kinase_beta=weights.source_beta("site_kinases"), site_beta=weights.site_beta("site_kinases"),
                         proteins=idx.proteins, log=log, site_driven=getattr(idx, "site_driven_kinases", ()))

    weight_cfg = build_weight_functions(
        method_protein="uniform",  # the only time-point weighting (KNOWN_ISSUES N4)
        method_rna="uniform",
        time_grid=args.time_points_protein,
    )
    df_prot["w"] = 1.0  # the scalar objective uses global lambdas: uniform per-row weights
    df_rna["w"] = 1.0

    W_global = build_W_parallel(df_kin, idx, n_cores=int(args.cores))
    tf_mat = build_tf_matrix(df_tf_model, idx, tf_beta_map=tf_beta_map)
    tf_deg = np.asarray(np.abs(tf_mat).sum(axis=1)).ravel().astype(np.float64)
    tf_deg[tf_deg < 1e-12] = 1.0

    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    _table = ParameterTable.of(mechanism)
    # the start values of the eight groups: the mechanism file's ``value`` (or its family's shipped file's;
    # model.mechanism.start_values_of), for the groups the model has
    from phoskintime.networkmodel.model.mechanism import KINASE_START_FLOOR, start_values_of

    kinase_beta = weights.source_beta("site_kinases")  # the kinase set's source-level β (data.weight_adapter)
    _starts = start_values_of(mechanism)
    _design = {}  # value = "design_geomean": the groups' design bounds, evaluated once

    def _geomean(gid):
        if not _design:
            _design.update(mechanism_bounds(mechanism, idx, df_prot, df_rna, tf_mat, kin_in, time_points={
                "protein": args.time_points_protein, "rna": args.time_points_rna,
                "phospho": args.time_points_phospho}, log=log)[0])
        lo, hi = _design[gid]
        return float(np.sqrt(lo * hi))
    _size = {"protein": idx.N, "site": idx.total_sites, "kinase": len(idx.kinases)}

    def _start(g):
        s = _starts[g.id]
        if s["source"] == "kinopt_beta_or_one":
            return np.array([max(KINASE_START_FLOOR, float(kinase_beta.get(k, 1.0))) for k in idx.kinases])
        v = _geomean(g.id) if s["source"] == "design_geomean" else s["value"]
        return float(v) if g.per == "global" else np.full(_size[g.per], float(v))
    defaults = {g.id: _start(g) for g in _table.groups if g.id in _starts}
    # the run's mechanism (loaded before the network, whose state layout is the file's [forms])
    if opts["ck_prior_centre"] == "design" and len(idx.kinases) and "c_k" in defaults:
        # c_k starts at the geometric middle of its design box (N38: KinOpt's β is a share, not a scale).
        defaults["c_k"] = np.full(len(idx.kinases), _geomean("c_k"))
    held = {}  # estimate = false: model constants, not in θ (signed values allowed: KinOpt's β)
    empty = {}  # a where = "no_kinase" group without a flagged site (N32): an empty attribute of the System
    for gid, d in (getattr(mechanism, "declared", None) or {}).items():  # the file's own groups: its start value
        g = next(x for x in _table.groups if x.id == gid)
        ents = _table.entities(g, idx)
        if getattr(g, "where", "") == "no_kinase" and not ents:  # N32: no site without kinase weight: not in θ
            empty[gid] = np.zeros(0)
            continue
        if d.get("source") in BETA_SOURCES:
            edge_set = BETA_SOURCES[d["source"]][2]
            level = kinase_beta if edge_set == "site_kinases" else weights.source_beta(edge_set)
            vals = declared_from_tool(g, ents, level, weights.site_beta(edge_set), held=not d["estimate"],
                                      source=d["source"], log=log)
        elif d.get("source") == "design_geomean":
            vals = np.full(len(ents), _geomean(gid))
        else:
            vals = np.full(len(ents), float(d["value"]))
        if d.get("estimate", True):
            defaults[gid] = vals
        else:
            held[gid] = vals
    # V73 (2), owner decision 2026-12-22: a group with no structural effect in this network has no parameter in θ
    # (ParameterTable.entities: c_k without kinases, a tf_gain group such as tf_scale without TF edges). A global one
    # stays in the model as a constant at its start value, where it multiplies an input that is zero.
    removed = {}
    for g in _table.groups:
        if g.id in defaults and not _table.entities(g, idx):
            removed[g.id] = "no kinase" if g.per == "kinase" else "no TF edge" if "tf_gain" in g.tags \
                else "no entity"
            if g.per == "global":
                held[g.id] = np.atleast_1d(np.asarray(defaults.pop(g.id), dtype=float))
    if removed:
        log.info("[Model] parameters without a structural effect, not estimated: %s",
                 ", ".join(f"{k} ({v})" for k, v in removed.items()))
    if latent_spec is not None:  # V71: every knot starts at rest (fold change 1)
        from phoskintime.networkmodel.model.latent_tf import GROUP as _LGROUP

        defaults[_LGROUP] = np.ones(len(idx.latent_entities))
    if opts["weight_smoothing_estimate"]:
        defaults["lambda_kin"] = max(float(opts["weight_smoothing_kin"]), LAMBDA_START_MIN)
        defaults["lambda_tf"] = max(float(opts["weight_smoothing_tf"]), LAMBDA_START_MIN)

    dirichlet = dirichlet_rows(mechanism, idx, W_global, weight_smoothing=bool(opts["weight_smoothing_estimate"]),
                               tf_mat=tf_mat)
    for eid, prep in dirichlet.items():  # λ option 4: v starts at the centre shares, κ at the file's start
        from phoskintime.networkmodel.model import edges as _edges

        es = _edges.get(mechanism, eid)
        defaults[es.weight_group] = prep["start"]
        defaults[es.kappa_group] = float(es.dirichlet.kappa_start)
        log.info("[Model] λ option 4 on %s: %d edges in %d rows fitted on a simplex per row (Dirichlet prior, κ "
                 "start %g)", eid, len(prep["entities"]), len(prep["rows"]), es.dirichlet.kappa_start)

    sys_obj = System(idx, W_global, tf_mat, kin_in, defaults, tf_deg)
    sys_obj.dirichlet = dirichlet  # λ option 4 (fit.dirichlet): the fitted rows; System.update rebuilds W from v
    sys_obj.held_groups = dict(held)  # the mechanism file's held groups (model constants; exchange.sbml.make_plan)
    sys_obj.removed_groups = removed  # V73 (2): group -> why it has no parameter (metadata, bundle manifest)
    # where a kinopt_beta / tfopt_beta group's values come from (fit.problem.value_provenance: from_tool)
    sys_obj.value_tools = {}
    for source, (_, _, edge_set, _) in BETA_SOURCES.items():
        if any(d.get("source") == source for d in (getattr(mechanism, "declared", None) or {}).values()) \
                and weights.provenance(edge_set) is not None:
            sys_obj.value_tools[source] = weights.provenance(edge_set)
    for gid, vals in {**empty, **held}.items():
        setattr(sys_obj, gid, vals)
    # the shared System's drives are the first condition's (kinase and TF alike); with one condition all of the data
    attach_tf_drive(sys_obj, idx, tf_drives.get(conditions[0].id, tf_info))
    if latent_spec is not None:  # V71: the latent curves; the first condition's on the shared System
        from phoskintime.networkmodel.model.latent_tf import for_condition as _latent_for

        sys_obj.tf_latent_spec = latent_spec
        sys_obj.tf_latent_drive = _latent_for(latent_spec, conditions[0].id)
        sys_obj.tf_latent_spec_record = tf_info["latent_spec"]  # model.latent_tf.manifest_record
    if opts["weight_smoothing_estimate"]:  # LK-1: W(λ), TF(λ) blended in the RHS
        tg = tf_info["smoothing"]["targets"]
        sys_obj.smoothing_targets = {
            "W0": W_global.copy(), "TF0": tf_mat.copy(),
            "W1": build_W_parallel(df_kin.assign(alpha=tg["kin_alpha"]), idx, n_cores=int(args.cores)),
            "TF1": build_tf_matrix(df_tf_model.assign(alpha=tg["tf_alpha"]), idx, tf_beta_map=tf_beta_map)
            if df_tf_model is not None and len(df_tf_model) else tf_mat * 0.0}

    # T1.2: the run's own initial-condition policy (missing = "data").
    sys_obj.mechanism = mechanism
    from phoskintime.networkmodel.model.observables import Observables

    idx.observables = Observables.of(mechanism)  # [[observables]]: read by the loss data (data.cache)
    if idx.observables.scale_offset_groups:  # their groups' per (the objective maps a group's values to the rows)
        from phoskintime.networkmodel.model.parameter_table import ParameterTable

        _table = ParameterTable.of(mechanism)
        idx.observable_groups = {g: _table.group(g).per for g in idx.observables.scale_offset_groups}
        idx.observable_sbml = {g: _table.group(g).sbml for g in idx.observables.scale_offset_groups}
    sys_obj.tf_kinase_input = str(opts["tf_kinase_input"])  # V33: activity (c_k*K x 1 min) | drive (K)
    # "model_defaults" starts from the fixed default state but solves like "data" (no pre-equilibration)
    # a run that did not record the policy (made before T1.2) used "data"; "per_layer" since N18 (2026-12-21)
    _policy = str(run_eff.get("initial_condition_policy") or "data")
    sys_obj.ic_policy = _policy if _policy in ("steady_state_all", "per_layer") else "data"
    sys_obj.steady_state_tol = float(run_eff.get("steady_state_tol", 1e-8))
    # how its steady states are computed (sim.steady; a run made before these options: roadrunner's Newton solver,
    # which only a finished run's rebuild may use: a live run's options passed run.options.effective, which refuses it)
    sys_obj.steady_state_options = {k: opts[k] for k in ("steady_state_method", "steady_state_max_time",
                                                         "steady_state_wall_time")}
    sys_obj.steady_state_options["finished_run"] = str(opts["steady_state_method"]) == "newton"
    sys_obj.observable_reference = str(opts["observable_reference"])
    _options.check_combinations(opts, scaling_method=run_eff["scaling_method"],
                                initial_condition_policy=sys_obj.ic_policy)
    from phoskintime.networkmodel.data.baselines import baseline_times_for, observable_baselines, rna_reference_time_of

    try:  # the run setting rna_reference_time (empty: today's rule)
        rna_ref = rna_reference_time_of(opts.get("rna_reference_time", ""), run_eff["time_points"],
                                        run_eff.get("scaling_method"))
    except ValueError as err:
        raise _options.OptionError(f"[networkmodel] {err}") from None
    sys_obj.baseline_times = baseline_times_for(sys_obj.observable_reference, run_eff["time_points"],
                                                run_eff.get("baseline_times"), rna_reference_time=rna_ref)
    absolute = [o.layer for o in idx.observables.entries if o.normalise == "absolute"]
    if absolute and str(run_eff.get("scaling_method")) not in ("none", "raw"):
        raise _options.OptionError(f"[[observables]] {absolute}: normalise = 'absolute' compares the model's values "
                                   "with the data as given; the run scales its data (scaling_method = "
                                   f"{run_eff.get('scaling_method')!r}): use scaling_method = 'none'")
    if not run_eff.get("baseline_times"):  # [[observables]] baseline: a layer's own fold-change time (a rebuild
        # reads the recorded times, which include it)
        try:
            sys_obj.baseline_times = observable_baselines(idx.observables, sys_obj.baseline_times,
                                                          run_eff["time_points"], run_eff.get("scaling_method"))
        except ValueError as err:
            raise _options.OptionError(str(err)) from None
    # the run setting fc_floor: the floor of every model fold change (data.baselines; default FC_FLOOR)
    sys_obj.fc_floor = float(opts.get("fc_floor", 1e-12))
    idx.fc_floor = sys_obj.fc_floor  # read by the loss data (data.cache), as idx.observables
    # LK-1: the data term (backend.make_simple_objective reads these from the System).
    sys_obj.observation_model = str(opts["observation_model"])
    sys_obj.noise_sigma = str(opts["noise_sigma"])
    sys_obj.noise_delta = _options.noise_delta(opts)
    sys_obj.max_pho_frac = float(opts["max_pho_frac"])  # the starting phosphorylated fraction (default 0.3)

    if args.use_initial_condition_from_data:
        # With several conditions this System's initial state is the first condition's: every condition builds its
        # own (phoskintime.networkmodel.data.conditions.condition_system), and this one is the fallback the shared
        # System keeps for the pooled views (bounds, exports).
        first = conditions[0].id
        sys_obj.attach_initial_condition_data(df_prot=_conditions.split(df_prot, first),
                                             df_rna=_conditions.split(df_rna, first),
                                             df_pho=_conditions.split(df_pho, first))
        sys_obj.set_initial_conditions()

    if any(_replicates.has(v) for v in _full.values()):  # the loss: every replicate of the keys kept above
        df_prot = _replicates.restore(df_prot, _full["prot"])
        df_rna = _replicates.restore(df_rna, _full["rna"])
        df_pho = _replicates.restore(df_pho, _full["pho"])
        log.info("[Data] Replicates: the loss uses %s protein, %s RNA and %s phospho rows (every replicate); the "
                 "initial state, drives and bounds use their means", len(df_prot), len(df_rna), len(df_pho))
    if opts["noise"] == "data":  # V73 (4): w ∝ 1/sd² from the data's own sd (data.noise_weights)
        from phoskintime.networkmodel.data import noise_weights as _nw

        try:
            _sd = _nw.read(opts["noise_sd_file"])
            _scale = "linear" if getattr(args, "observation_model", "linear_fc_mse") == "linear_fc_mse" else "log"
            df_prot, rec_p = _nw.apply(df_prot, _sd, "protein", scale=_scale)
            df_rna, rec_r = _nw.apply(df_rna, _sd, "mrna", scale=_scale)
            df_pho, rec_s = _nw.apply(df_pho, _sd, "phospho", scale=_scale)
        except _nw.NoiseWeightError as err:
            raise _options.OptionError(str(err)) from None
        report["noise_weights"] = {"protein": rec_p, "mrna": rec_r, "phospho": rec_s}
        log.info("[Data] noise = data: rows weighed by 1/sd² (%s; mean 1 per layer)", rec_p.get("scale", ""))
    return SimpleNamespace(idx=idx, df_kin=df_kin, df_tf_model=df_tf_model, tf_info=tf_info, df_prot=df_prot,
                           df_rna=df_rna, df_pho=df_pho, df_prot_raw=df_prot_raw,
                           df_pho_raw=df_pho_unfiltered, kin_in=kin_in, W_global=W_global,
                           tf_mat=tf_mat, tf_deg=tf_deg, defaults=defaults, sys=sys_obj, kin_beta_map=kin_beta_map,
                           tf_beta_map=tf_beta_map, options=opts, report=report, weight_cfg=weight_cfg,
                           conditions=conditions, driven_inputs=inputs, weights=weights,
                           **({"tf_drives": tf_drives} if tf_drives else {}))


def _condition_tf_drives(tf_info, conditions, df_prot, df_rna, df_pho, out: dict):
    """Every condition's drive of the data-driven TFs (``data.tf_orphans.condition_drive``) into ``out`` (condition
    id -> info), and the rows of ``model_inputs.csv`` with a last column ``condition``.

    Args:
        tf_info (dict): ``prepare_regulators``' info (which TFs are driven, from which layer).
        conditions (tuple): The run's conditions.
        df_prot, df_rna, df_pho (pd.DataFrame): The observations before ``drop_driven_observations`` (phospho before
            the kinase-net site filter).
        out (dict): Filled in place.

    Returns:
        pd.DataFrame | None: The rows of every condition.

    Raises:
        ValueError: A condition without the data of a driven TF.
    """
    import pandas as pd

    from phoskintime.networkmodel.data.conditions import split
    from phoskintime.networkmodel.data.tf_orphans import condition_drive, driven_inputs

    rows = []
    for cond in conditions:
        own = {"protein": split(df_prot, cond.id), "mrna": split(df_rna, cond.id), "phospho": split(df_pho, cond.id)}
        out[cond.id] = condition_drive(tf_info, own, condition=cond.id)
        r = driven_inputs(out[cond.id], own["protein"], own["mrna"], own["phospho"])
        if r is not None:
            rows.append(r.assign(condition=cond.id))
    return pd.concat(rows, ignore_index=True) if rows else None


def basal_group(mechanism):
    """The mechanism's group tagged ``basal_inflow`` (sites_without_kinase = "basal", N32), or None."""
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    return next((g for g in ParameterTable.of(mechanism).groups if "basal_inflow" in g.tags), None)


LAMBDA_START_MIN = 1e-3  # weight_smoothing_estimate: λ starts at max(configured λ, 1e-3) (positive coordinate)


def load_run_system(run_dir, *, params_file: str = "fitted_params_picked.json", cores: int = 1):
    """The fitted System of a finished run (its network per build_run_system, its fitted parameters), from the run's
    metadata.json (command_arguments) and recorded settings. Input paths are the run's; relative ones resolve against
    the working directory, as in the run (KNOWN_ISSUES N37).

    The pruned network ``networkpruning/pruned_network_for_workers.csv`` is used when the run enabled network
    preprocessing and the file exists.

    Args:
        run_dir (str | Path): The finished run's output folder.
        params_file (str): JSON file of fitted parameters in ``run_dir``; keys that are defaults of the system are
            applied.
        cores (int): Cores for the rebuild.

    Returns:
        SimpleNamespace: The ``build_run_system`` result with the fitted parameters applied to ``sys`` and
        ``run_settings`` set.
    """
    import json as _json

    from phoskintime.networkmodel.run.run_settings import load_run_settings

    run_dir = Path(run_dir)
    meta = _json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    ca = meta["command_arguments"]
    run_eff = load_run_settings(run_dir)
    args = SimpleNamespace(**{k: ca.get(k) for k in ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt",
                                                     "collectri")},
                           output_dir=str(run_dir), cores=int(cores),
                           normalize_fc_steady=bool(ca.get("normalize_fc_steady", False)),
                           use_initial_condition_from_data=bool(ca.get("use_initial_condition_from_data", False)))
    cfg = {}
    pruned = run_dir / "networkpruning" / "pruned_network_for_workers.csv"
    if ca.get("enable_network_preprocessing") and pruned.is_file():
        cfg["preprocessed_kinase_net"] = str(pruned)
    net = build_run_system(args, cfg, run_eff, finished_run=True)
    fitted = _json.loads((run_dir / params_file).read_text(encoding="utf-8"))
    # by group name: a group of the old run the model no longer has (a placeholder of v0.7.x, T3's tf_scale) is
    # dropped; the scalar groups are those of the System (tf_scale) and the fitted λ
    scalars = set(getattr(net.sys, "scalar_groups", ())) | {"lambda_kin", "lambda_tf"}
    net.sys.update(**{k: (np.asarray(v, dtype=np.float64) if k not in scalars else float(np.ravel(v)[0]))
                      for k, v in fitted.items() if k in net.defaults})
    net.run_settings = run_eff
    return net


def build_weight_functions(method_protein="uniform", method_rna="uniform", time_grid=None):
    """Validate the weighting methods: only uniform weighting is implemented (KNOWN_ISSUES.md N4).

    Args:
        method_protein (str): Weighting method for protein observations; must be "uniform".
        method_rna (str): Weighting method for RNA observations; must be "uniform".
        time_grid (array-like | None): Time grid, returned unchanged.

    Returns:
        dict: {"protein": method_protein, "rna": method_rna, "time_grid": time_grid}.

    Raises:
        ValueError: If a method is not "uniform".
    """
    for name, method in (("protein", method_protein), ("rna", method_rna)):
        if method != "uniform":
            raise ValueError(f"Weighting method {method!r} for {name} is not supported: only 'uniform' weighting is "
                             "implemented (see KNOWN_ISSUES.md N4).")
    return {"protein": method_protein, "rna": method_rna, "time_grid": time_grid}
