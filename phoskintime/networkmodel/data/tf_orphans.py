"""How TFs are turned into model regulators (KNOWN_ISSUES N31, N32): the one implementation the runner and the
profile/posterior rebuild share.

An "orphan" TF is a TF of the TF network that is not a protein with phosphosites in the kinase network.
``[networkmodel] tf_orphan_policy`` has one value, "data_drive" (owner decision 2026-12-02; the former "proxy", "state"
and "drop" were removed for now, KNOWN_ISSUES N31): the orphan's activity is a monotone-cubic drive through its own
measured data (tf_data_drive_measurement: "mrna" (default) | "protein" | "phospho"). Assumptions (DECISIONS_S6 3b):
mRNA is the default source (TFOpt builds a TF's activity from its mRNA; .mx/reports/ALPHA_BETA_review.md); "phospho"
is the mean over the TF's measured sites, or the one site ``tf_data_drive_site`` names for it (#85). An orphan without
that measurement falls
back (data_drive_fallback): "drop" (default since round 4; it loses its edges, each listed in the run's
regulators_dropped_edges.csv and metadata ``regulators.dropped_edges``) or "state" (it keeps its name and becomes its own
mRNA + protein state, its activity the simulated protein; only for a TF with at least one regulating edge, else the
run is refused: an unregulated state starts at rest and stays a constant, KNOWN_ISSUES V29) or "latent" (opt-in, V71,
owner decision 2026-12-22: it keeps its edges and its activity is a fitted PCHIP curve through knots at its targets'
measured times, ``model.latent_tf``; labelled "unobserved (latent)"); one warning per fallback. A driven TF's data leave the loss and
its own rates are fixed (no circular use of data) and outside the prior term; once interaction data for those TFs are
fed into the network they enter the model as modelled proteins.

A declared TF drive (``[[inputs]] tf_drive`` of the mechanism file, model.inputs; TFOpt#31, owner decision
2026-12-24) takes the place of the fallback for the TFs it covers that have no data of the chosen measurement: such a
TF keeps its edges and its activity is the declared curve, divided by its value at the run's reference time so that
it is 1 there (``regulators.declared_drive``). It is exclusive: a TF the input names must be an orphan without that
data (a TF with its own data drive, or a modelled protein, is refused); without ``tfs`` or a table it covers every
orphan without data, and a TF with data keeps its data drive.

Weight smoothing (weight_smoothing_kin, weight_smoothing_tf; λ in ``[0, 1]``, default 0): per row (a phosphosite in W,
a target gene in the TF matrix), over all edges of the row including zero-weight ones,
w' = (1 − λ) w + λ · (row sum / number of edges). With λ > 0 a row whose weights are all zero gets uniform weights 1/n,
and a row with a negative weight is left unsmoothed (DECISIONS_S6 3d) unless weight_smoothing_signed = "magnitude"
(LK-1: |w| smoothed, each edge keeps its sign); one warning per row. weight_smoothing_estimate fits λ_kin and λ_tf
(the model blends W(λ) = (1 − λ)·W0 + λ·W1 at every evaluation; smooth_networks returns the targets W1).
Every dropped orphan or edge is a warning.

N32 (owner decision 2026-12-21): ``weight_smoothing_signed = "groups"`` (the default of new runs) smooths a row within
its sign groups (activators toward the activators' mean |w|, repressors toward the repressors'; signs never flip);
``weight_smoothing_kin_source = "data"`` sets λ per site from the spread of KinOpt's α across its starts
(``row_lambdas``); ``negative_kinase_weights`` drops a negative kinase weight (default), keeps it as an inhibitor
(the mechanism's S divides by it) or keeps the former behaviour; ``sites_without_kinase`` gives a site whose kinase
weights are all zero a fitted basal rate (default), excludes it, or keeps the former behaviour; and every zero-weight
edge is listed (``zero_weight_edges``).

Entry points: `prepare_regulators`, `drop_driven_observations`, `attach_tf_drive` and `run_record`; the steps
`apply_orphan_policy`, `negative_kinase_weights`, `sites_without_kinase`, `row_lambdas`, `smooth_networks`,
`smooth_rows`, `row_targets` and `zero_weight_edges`.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

POLICIES = ("data_drive",)
FALLBACKS = ("state", "drop", "latent")
#: Test-only (tests/golden/capture.py, pre_v29): set to "1", the V29 refusal below is lifted so that the golden
#: record of the behaviour before V29 stays checkable (owner decision 2026-12-22). Not a setting: no config key reads
#: it, and it is not documented for users.
PRE_V29_ENV = "PHOSKINTIME_TEST_PRE_V29"


def _regulated(model, tf: str) -> bool:
    """Whether a TF-network edge of the model targets ``tf`` with a weight that is not zero."""
    rows = model[model["target"] == tf]
    if "alpha" in rows.columns:
        rows = rows[np.abs(pd.to_numeric(rows["alpha"], errors="coerce").fillna(1.0)) > 0.0]
    return not rows.empty
MEASUREMENTS = ("mrna", "protein", "phospho")
ZERO = 1e-12  # |weight| at or below this counts as no edge (the zero-influence threshold)


def apply_orphan_policy(df_tf, df_kin, df_prot, df_pho, df_rna, *, policy: str = "data_drive", kin_beta_map=None,
                        tf_beta_map=None, measurement: str = "mrna", fallback: str = "drop", drive_pho=None,
                        log=None, finished_run: bool = False, stimulus_time: float | None = None,
                        sites: dict | None = None, declared=None, reference_time: float | None = None):
    """Apply ``tf_orphan_policy`` to the TF network (``stimulus_time``: the run's, #112: a knot of 1 there).

    ``finished_run``: the rebuild of a finished run (fit.problem.load_problem, posterior_objective.load_run_system).
    The V29 refusal of "state" for an unregulated TF is a rule for new runs; a run made before it rebuilds as it ran,
    with a warning (owner decision 2026-12-22, as for steady_state_method = "newton" and input_strictness =
    "legacy").

    Returns (TF edges of the model: columns tf, target and, if present, alpha and sign; info). info: policy, orphans,
    proxy_map (always empty; kept in the run record), dropped_edges ``[(tf, target, reason)]``, driven {tf:
    {"measurement", "psites"}}, drive_grid,
    drive_values {tf: array}, fallback {tf: "state" | "drop"} (data_drive: orphans without the chosen data). Edges whose
    target is in none of the kinase network or data frames are dropped first. Under "data_drive" each driven TF's
    data (mean fc per time) are linearly interpolated onto the union of the driven TFs' times and floored at 1e-6.

    ``drive_pho``: the phospho data before the kinase-net site filter, the only place an orphan's own sites are
    (default: df_pho). It is used for driving only.

    Args:
        df_tf (pd.DataFrame): TF edges (``tf``, ``target``, optional ``alpha``, ``sign``).
        df_kin (pd.DataFrame): Kinase-site edges (``protein``, ``kinase``, ...).
        df_prot (pd.DataFrame): Protein data (``protein``, ``time``, ``fc``).
        df_pho (pd.DataFrame): Phospho data (``protein``, ``psite``, ``time``, ``fc``).
        df_rna (pd.DataFrame): RNA data (``protein``, ``time``, ``fc``).
        policy (str): One of ``POLICIES``.
        kin_beta_map (dict | None): Kinase -> β (not used; kept for the callers' signature).
        tf_beta_map (dict | None): TF -> β (not used; kept for the callers' signature).
        measurement (str): One of ``MEASUREMENTS`` (data_drive source).
        fallback (str): One of ``FALLBACKS``.
        drive_pho (pd.DataFrame | None): Phospho data for driving.
        log (logging.Logger | None): Logger (default: the module logger).
        sites (dict | None): tf_data_drive_site (#85): TF -> the phosphosite that drives it (measurement "phospho");
            a TF not in it is driven by the mean over its sites. ``driven[tf]["site"]`` records the choice.
        declared (model.inputs.Input | None): The mechanism file's ``[[inputs]] tf_drive``: the TFs it covers that
            have no data of ``measurement`` follow it (info ``declared``, ``declared_input``: the input scaled to 1
            at ``reference_time``) and keep their edges.
        reference_time (float | None): The run's reference time (``stimulus_time``, else its first time point),
            where a declared TF drive is 1. Needed with ``declared``.

    Returns:
        tuple: (pd.DataFrame, dict) as described above.

    Raises:
        ValueError: Unknown policy, measurement or fallback, or the TF net lacks ``tf``/``target``.
    """
    log = log or logger
    if policy not in POLICIES:
        raise ValueError(f"tf_orphan_policy must be one of {POLICIES}, got {policy!r} (proxy, state and drop were "
                         "removed in v0.7.0; KNOWN_ISSUES N31)")
    if measurement not in MEASUREMENTS:
        raise ValueError(f"tf_data_drive_measurement must be one of {MEASUREMENTS}, got {measurement!r}")
    if fallback not in FALLBACKS:
        raise ValueError(f"data_drive_fallback must be one of {FALLBACKS}, got {fallback!r}")
    missing = {"tf", "target"} - set(df_tf.columns)
    if missing:
        raise ValueError(f"TF net missing columns: {missing}. Found columns: {list(df_tf.columns)}")
    proteins_with_sites = set(df_kin["protein"].unique())
    kinases = set(df_kin["kinase"].unique())
    universe = proteins_with_sites | kinases
    for frame in (df_prot, df_rna, df_pho):
        universe |= set(frame["protein"].unique())

    dropped = []

    def _drop(rows, reason):
        for tf, target in zip(rows["tf"], rows["target"]):
            dropped.append((str(tf), str(target), reason))
            log.warning("[TF] edge %s -> %s dropped: %s", tf, target, reason)

    _drop(df_tf[~df_tf["target"].isin(universe)], TARGET_NOT_IN_MODEL)
    model = df_tf[df_tf["target"].isin(universe)].copy()
    orphans = sorted(set(model["tf"].unique()) - proteins_with_sites)
    proxy_map, driven, grid, values, fell_back, dec = {}, {}, np.zeros(0), {}, {}, {}

    sites = dict(sites or {})
    if sites and (policy != "data_drive" or measurement != "phospho"):
        raise ValueError(f"tf_data_drive_site names the site that drives a TF by its phospho data; it needs "
                         f"tf_data_drive_measurement = \"phospho\", got {measurement!r} (TFs: {sorted(sites)})")
    if policy == "data_drive":
        source = {"mrna": df_rna, "protein": df_prot,
                  "phospho": df_pho if drive_pho is None else drive_pho}[measurement]
        named = set()
        if declared is not None:
            named = set(declared.scope or ()) | (set(declared.values) if isinstance(declared.values, dict) else set())
            _check_declared(named, df_tf, model, proteins_with_sites)
        not_orphans = sorted(set(sites) - set(orphans))
        if not_orphans:
            raise ValueError(f"tf_data_drive_site: {', '.join(not_orphans)} "
                             f"{'is' if len(not_orphans) == 1 else 'are'} not a TF driven by its own data (a TF of "
                             "the TF network that is not a protein with phosphosites in the kinase network); "
                             f"driven TFs here: {orphans}")
        series = {}
        for tf in orphans:
            sub = source[source["protein"] == tf].dropna(subset=["time", "fc"])
            if tf in sites:  # a named site must have data: no fallback for a TF the user chose a site of
                have = sorted(sub["psite"].astype(str).unique())
                if sites[tf] not in have:
                    raise ValueError(f"tf_data_drive_site: {tf} has no phospho data for {sites[tf]!r}; its measured "
                                     f"sites are {have}")
                sub = sub[sub["psite"].astype(str) == sites[tf]]
            if declared is not None and declared.covers(tf):
                if not sub.empty and tf in named:
                    raise ValueError(f"[[inputs]] tf_drive names {tf}, which has {measurement} data that drive it "
                                     "(tf_data_drive_measurement): a TF follows its data or a declared drive, not both. "
                                     f"Leave {tf} out of the tf_drive, or drive it by its data only")
                if sub.empty:
                    dec[tf] = {"measurement": measurement}
                    continue
            if sub.empty:
                fell_back[tf] = fallback
                log.warning("[TF] orphan TF %s has no %s data to drive it: fallback %s (data_drive_fallback)", tf,
                            measurement, {"state": "its own state", "drop": "its edges are dropped",
                                          "latent": "a fitted latent curve, unobserved (latent)"}[fallback])
                continue
            series[tf] = sub.groupby("time")["fc"].mean().sort_index()
            driven[tf] = {"measurement": measurement,
                          "psites": sorted(sub["psite"].astype(str).unique()) if measurement == "phospho" else [],
                          **({"site": sites[tf]} if tf in sites else {})}
        # V29 (owner decision, round-4 review): "state" only for a TF that something regulates. A TF without data and
        # without a regulating edge starts at rest and stays there: a constant input whose rates the data cannot see.
        unregulated = sorted(tf for tf, how in fell_back.items() if how == "state"
                             and not _regulated(model, tf))
        if unregulated and finished_run:
            log.warning("[TF] rebuild of a finished run: %s in its own state without a regulating edge (allowed for "
                        "this run; a new run refuses it, KNOWN_ISSUES V29)", ", ".join(unregulated))
        elif unregulated and os.environ.get(PRE_V29_ENV) != "1":
            raise ValueError(
                f"data_drive_fallback = \"state\" needs each TF without {measurement} data to have at least one "
                f"regulating edge (a TF-network edge that targets it); {', '.join(unregulated)} "
                f"{'has' if len(unregulated) == 1 else 'have'} none, so its state would stay at rest: a constant whose "
                "rates no data can see (KNOWN_ISSUES V29). Use data_drive_fallback = \"drop\" (the default), give the "
                "TF data, or add a regulator.")
        without = [tf for tf in orphans if tf not in series and fell_back.get(tf) == "drop"]
        _drop(model[model["tf"].isin(without)], f"orphan TF without {measurement} data (tf_orphan_policy data_drive, "
                                                "data_drive_fallback drop)")
        model = model[~model["tf"].isin(without)].copy()
        driven = {tf: v for tf, v in driven.items() if tf in set(model["tf"])}
        if driven:
            grid, values = drive_knots({tf: series[tf] for tf in driven}, stimulus_time)
        if declared is not None and not dec:
            log.warning("[TF] [[inputs]] tf_drive drives no TF: every TF it covers has %s data or is a modelled "
                        "protein", measurement)

    keep = [c for c in model.columns if c in ("tf", "target", "alpha", "sign")]  # sign: tf_sign_source network/none
    model = model[keep].drop_duplicates()
    declared_input = None
    if dec:
        declared_input = declared.scaled(_reference_values(declared, sorted(dec), reference_time))
        for tf in dec:
            dec[tf]["value_at_reference"] = declared_input.divisors[tf]
            log.warning("[TF] %s has no %s data: its activity is the declared tf_drive (%s), divided by %g, its value "
                        "at the reference time t = %g; its edges stay", tf, measurement, declared.kind,
                        declared_input.divisors[tf], reference_time)
    info = {"policy": policy, "orphans": orphans, "proxy_map": proxy_map, "dropped_edges": dropped, "driven": driven,
            "drive_grid": grid, "drive_values": values, "fallback": fell_back, "stimulus_time": stimulus_time,
            # TFOpt#31 (owner decision 2026-12-24): the TFs a declared tf_drive drives, and the scaled input
            "declared": dec, "declared_input": declared_input, "reference_time": reference_time,
            # V71: the orphans whose activity is a fitted latent curve (model.latent_tf; the knots come later, from
            # the data the fit reads)
            "latent": sorted(tf for tf, how in fell_back.items() if how == "latent" and tf in set(model["tf"]))}
    log.info("[TF] tf_orphan_policy %s: %d edges in, %d in the model; %d orphan TFs %s; %d edges dropped", policy,
             len(df_tf), len(model), len(orphans), orphans, len(dropped))
    return model, info


def _check_declared(named: set, df_tf, model, proteins_with_sites) -> None:
    """The TFs a ``tf_drive`` names must be orphans of the model's TF network (a modelled protein's activity is its
    simulated protein; a name outside the network drives nothing)."""
    unknown = sorted(named - set(df_tf["tf"].astype(str)))
    if unknown:
        raise ValueError(f"[[inputs]] tf_drive names {unknown}, which {'is' if len(unknown) == 1 else 'are'} not a TF of "
                         "the TF network (a source of a TF edge)")
    modelled = sorted(named & {str(p) for p in proteins_with_sites})
    if modelled:
        raise ValueError(f"[[inputs]] tf_drive names {modelled}: a protein with phosphosites in the kinase network is a "
                         "modelled protein, whose activity is its simulated protein; a declared drive is for a TF "
                         "without data")
    outside = sorted(named - set(model["tf"].astype(str)))
    if outside:
        raise ValueError(f"[[inputs]] tf_drive names {outside}: none of {'its' if len(outside) == 1 else 'their'} "
                         "edges targets a gene of the model")


def _reference_values(inp, tfs: list, reference_time) -> dict:
    """The declared TF drive's value at the reference time, per TF: what it is divided by (above 0, or an error)."""
    from phoskintime.networkmodel.model.inputs import levels

    if reference_time is None or not np.isfinite(float(reference_time)):
        raise ValueError("[[inputs]] tf_drive: the run's reference time is needed to scale the drive to 1 there")
    out = {}
    for tf in tfs:
        u = float(levels(inp, tf, np.asarray([float(reference_time)]))[0])
        if not np.isfinite(u) or u <= ZERO:
            raise ValueError(f"[[inputs]] tf_drive: the curve of {tf} is {u:g} at the reference time "
                             f"t = {float(reference_time):g}; a TF drive is scaled to 1 there, so it must be above 0")
        out[tf] = u
    return out


def drive_knots(series: dict, stimulus_time: float | None = None):
    """The knots of the data drives: the union of the series' times, each series (mean fc per time) linearly
    interpolated onto it and floored at 1e-6 (``apply_orphan_policy``). With a stimulus time before the data (#112),
    every series gets the knot (stimulus_time, 1): the control's fold change, an assumption, not data.

    Args:
        series (dict): TF -> pd.Series of fc indexed by time (sorted).
        stimulus_time (float | None): The run's ``[networkmodel] stimulus_time`` (None: none).

    Returns:
        tuple: ``(grid, {TF: values})``.
    """
    if stimulus_time is not None:
        series = {tf: (s if float(s.index.min()) <= stimulus_time
                       else pd.concat([pd.Series([1.0], index=[float(stimulus_time)]), s.astype(float)]))
                  for tf, s in series.items()}
    grid = np.unique(np.concatenate([s.index.to_numpy(float) for s in series.values()]))
    values = {tf: np.maximum(np.interp(grid, s.index.to_numpy(float), s.to_numpy(float)), 1e-6)
              for tf, s in series.items()}
    return grid, values


def condition_drive(info, frames: dict, *, condition: str) -> dict:
    """The drive of the data-driven TFs in one experimental condition: the same rule as ``apply_orphan_policy``
    (mean fc per time, the union of the times, linear interpolation, floor 1e-6) on that condition's own rows
    (KNOWN_ISSUES V58: pooled, the drive averaged every condition's data at each time).

    Args:
        info (dict): Info from `prepare_regulators` (``driven``: which TFs, from which layer and sites).
        frames (dict): The condition's rows before `drop_driven_observations`: ``mrna``, ``protein``, ``phospho``
            (the phospho rows before the kinase-net site filter).
        condition (str): The condition, named in the error.

    Returns:
        dict: ``info`` with ``drive_grid`` and ``drive_values`` of the condition.

    Raises:
        ValueError: A driven TF without data of its layer in this condition (its drive would be undefined there).
    """
    series = {}
    for tf, how in sorted((info.get("driven") or {}).items()):
        source = frames.get(how["measurement"])
        sub = source[source["protein"] == tf].dropna(subset=["time", "fc"]) if source is not None else None
        if sub is None or sub.empty:
            raise ValueError(f"condition {condition!r}: the data-driven TF {tf} (tf_orphan_policy = \"data_drive\") "
                             f"has no {how['measurement']} data in this condition, so its drive is undefined there; "
                             "give the condition that TF's data, or give the TF a protein with phosphosites in the "
                             "network")
        if how.get("site"):  # tf_data_drive_site (#85): the chosen site, in every condition
            sub = sub[sub["psite"].astype(str) == how["site"]]
            if sub.empty:
                raise ValueError(f"condition {condition!r}: the data-driven TF {tf} has no phospho data for its "
                                 f"chosen site {how['site']!r} (tf_data_drive_site) in this condition")
        series[tf] = sub.groupby("time")["fc"].mean().sort_index()
    if not series:
        return dict(info)
    grid, values = drive_knots(series, info.get("stimulus_time"))
    return {**info, "drive_grid": grid, "drive_values": values}


SIGNED_MODES = ("exclude", "magnitude", "groups")
#: negative_kinase_weights (N32, owner decision 2026-12-21): what a negative kinase→site weight does. "drop" (default):
#: the edge is removed and reported; "inhibit": it is kept and the mechanism's S divides the site's drive by it (T2's
#: Σ₊/(1 + Σ₋)); "keep": the former behaviour (it subtracts from S), assumed for runs made before the option.
NEGATIVE_KINASE_MODES = ("drop", "inhibit", "keep")
#: sites_without_kinase (N32): a site whose kinase weights are all zero. "basal" (default): a fitted basal rate of an
#: unknown kinase (the mechanism file's group tagged ``basal_inflow``); "exclude": the site and its observations are
#: left out, reported; "keep": the former behaviour (no inflow; uniform weights under a fixed λ_kin > 0).
NO_KINASE_MODES = ("basal", "exclude", "keep")


def _row_signs(w, es):
    """The sign group of each edge of a row: sign(w) for a non-zero weight, the edge's own sign for a zero one."""
    return np.where(np.abs(w) > ZERO, np.sign(w), es)


def row_targets(weights, rows, *, signed: str = "exclude", edge_signs=None, zero_rows: str = "uniform"):
    """Return the smoothing target u per edge and the row classes (N32; signed smoothing: LK-1).

    Per row (all edges of a site in W, of a target in the TF matrix, zero-weight edges included):

    - all weights zero: u = 1/n (uniform; with edge signs, sign_e/n) under ``zero_rows`` "uniform"; u = 0 (the row
      stays zero) under "keep";
    - a negative weight and ``signed`` "exclude" (legacy): u = w (the row is not smoothed);
    - a negative weight and ``signed`` "magnitude": u_e = s_e·Σ|w|/n, s_e = sign(w_e), or for a zero weight the edge's
      own sign (``edge_signs``, e.g. CollecTRI) else +1; Σ|w| is preserved when no sign flips;
    - ``signed`` "groups" (owner decision 2026-12-21): the edges form two sign groups, activators (s_e = +1) and
      repressors (s_e = −1), s_e as under "magnitude"; u_e = s_e · mean of |w| over the edge's group. Each group's sum
      is preserved and no sign flips; a row without a negative weight is the "regular" row;
    - otherwise: u = row mean (row sum preserved).

    Weights with ``|w| <= ZERO`` count as zero.

    Args:
        weights (array-like): Edge weights.
        rows (array-like): Row key per edge.
        signed (str): "exclude", "magnitude" or "groups".
        edge_signs (array-like | None): Sign per edge (negative values mean −1).
        zero_rows (str): "uniform" or "keep" (all-zero rows).

    Returns:
        tuple: (u, classes) with ``classes[row]`` in {"all_zero", "negative_excluded", "negative_signed",
            "sign_groups", "regular"}.

    Raises:
        ValueError: Unknown ``signed``.
    """
    if signed not in SIGNED_MODES:
        raise ValueError(f"weight_smoothing_signed must be one of {SIGNED_MODES}, got {signed!r}")
    w = np.asarray(weights, dtype=np.float64)
    rows = np.asarray(rows)
    es = np.ones(w.size) if edge_signs is None else np.where(np.asarray(edge_signs, float) < 0.0, -1.0, 1.0)
    u = w.copy()
    classes = {}
    for r in np.unique(rows):
        k = np.flatnonzero(rows == r)
        row = w[k]
        if bool(np.all(np.abs(row) <= ZERO)):
            classes[r] = "all_zero"
            if zero_rows == "uniform":
                u[k] = es[k] / k.size
        elif signed == "groups":
            s = _row_signs(row, es[k])
            classes[r] = "sign_groups" if bool(np.any(s < 0.0)) else "regular"
            for sign in (1.0, -1.0):
                g = s == sign
                if g.any():
                    u[k[g]] = sign * np.abs(row[g]).mean()
        elif bool(np.any(row < 0.0)):
            if signed == "exclude":
                classes[r] = "negative_excluded"
            else:
                classes[r] = "negative_signed"
                s = _row_signs(row, es[k])
                u[k] = s * (np.abs(row).sum() / k.size)
        else:
            classes[r] = "regular"
            u[k] = row.sum() / k.size
    return u, classes


def _row_lambda(lam, r) -> float:
    """λ of row ``r``: the fixed λ, or the row's own (a mapping row -> λ; 0 for a row it does not name)."""
    return float(lam.get(r, 0.0)) if isinstance(lam, dict) else float(lam)


def smooth_rows(weights, rows, lam, *, zero_rows: str, what: str, log=None, signed: str = "exclude",
                edge_signs=None):
    """Return a smoothed copy and stats of edge weights grouped by ``rows``.

    w' = (1 − λ) w + λ u with u from row_targets.
    zero_rows "keep": a row of zeros stays zero; "uniform": it gets u (1/n) when λ > 0 (not blended: the legacy rule).
    A row with a negative weight is left unchanged under ``signed`` "exclude" (DECISIONS_S6 3d), smoothed on |w|
    under "magnitude", and smoothed within its sign groups under "groups". With λ = 0 the weights are returned
    unchanged. ``lam`` is one λ for every row, or per row (a dict row -> λ_r: the data-driven λ, ``row_lambdas``).

    Args:
        weights (array-like): Edge weights.
        rows (array-like): Row key per edge.
        lam (float | dict): λ in ``[0, 1]``, or {row: λ_r}.
        zero_rows (str): "keep" or "uniform".
        what (str): Label for the log messages.
        log (logging.Logger | None): Logger (default: the module logger).
        signed (str): "exclude", "magnitude" or "groups".
        edge_signs (array-like | None): Sign per edge.

    Returns:
        tuple: (np.ndarray, dict): the weights and counts of edges, zero weights before/after, all-zero rows and rows
            with a negative weight.

    Raises:
        ValueError: λ outside ``[0, 1]`` or unknown ``signed``.
    """
    log = log or logger
    lams = list(lam.values()) if isinstance(lam, dict) else [lam]
    for value in lams:
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"weight smoothing λ must be in [0, 1], got {value!r}")
    w = np.array(weights, dtype=np.float64, copy=True)
    rows = np.asarray(rows)
    u, classes = row_targets(w, rows, signed=signed, edge_signs=edge_signs, zero_rows=zero_rows)
    stats = {"edges": int(w.size), "zero_before": int(np.sum(np.abs(w) <= ZERO)),
             "rows_all_zero": sum(c == "all_zero" for c in classes.values()),
             "rows_negative": sum(c.startswith("negative") or c == "sign_groups" for c in classes.values()),
             "rows_negative_smoothed": sum(c in ("negative_signed", "sign_groups") for c in classes.values()),
             "signed": signed}
    if any(float(v) != 0.0 for v in lams):
        for r, cls in classes.items():
            lam_r = _row_lambda(lam, r)
            if lam_r == 0.0:
                continue
            k = np.flatnonzero(rows == r)
            row = w[k]
            if cls == "negative_excluded":
                log.warning("[Weights] %s row %s has a negative weight: left unsmoothed", what, r)
            elif cls == "all_zero":
                if zero_rows == "uniform":
                    log.warning("[Weights] %s row %s has all weights zero: uniform weights", what, r)
                    w[k] = u[k]
            elif cls in ("negative_signed", "sign_groups"):
                log.warning("[Weights] %s row %s has a negative weight: smoothed on |w| %s, signs kept", what, r,
                            "within its sign groups" if cls == "sign_groups" else "over the row")
                w[k] = (1.0 - lam_r) * row + lam_r * u[k]
            elif signed == "groups":
                w[k] = (1.0 - lam_r) * row + lam_r * u[k]
            else:
                w[k] = (1.0 - lam_r) * row + lam_r * (row.sum() / k.size)
    stats["zero_after"] = int(np.sum(np.abs(w) <= ZERO))
    log.info("[Weights] %s: %d edges, %d with zero weight before smoothing, %d after (λ = %s)", what, stats["edges"],
             stats["zero_before"], stats["zero_after"], "per row (data)" if isinstance(lam, dict) else f"{lam:g}")
    return w, stats


def row_lambdas(rows, starts) -> dict:
    """The data-driven λ per row (N32, owner decision 2026-12-21; ``weight_smoothing_kin_source = "data"``): from the
    spread of KinOpt's weights across its starts.

    For row r with edges e and starts s (w_es: edge e's weight in start s; w̄_e its mean over the starts, w̄_r the mean
    of the w̄_e of the row):

        v_r = mean_e Var_s(w_es)          (the within-start noise: how much a start changes the weights)
        d_r = mean_e (w̄_e − w̄_r)²         (the between-edge signal: how different the edges' mean weights are)
        λ_r = v_r / (v_r + d_r)           (0 when v_r + d_r = 0, and for a row with one edge)

    Var is the population variance (ddof 0). A row whose starts agree (v_r ≈ 0) keeps its weights (λ_r ≈ 0); a row
    whose weights are noise around a common mean (d_r ≈ 0) is shrunk to the row mean (λ_r ≈ 1). This is the
    shrinkage weight of a random-effects mean: the share of the observed spread that is noise.

    Args:
        rows (array-like): Row key per edge.
        starts (array-like): Weights ``[n_starts, n_edges]`` (column order of ``rows``).

    Returns:
        dict: {row: λ_r in [0, 1]}.

    Raises:
        ValueError: ``starts`` is not ``[n_starts, len(rows)]``, or not finite.
    """
    x = np.asarray(starts, dtype=np.float64)
    rows = np.asarray(rows)
    if x.ndim != 2 or x.shape[1] != rows.size:
        raise ValueError(f"per-start weights of shape {x.shape}; expected [n_starts, {rows.size}]")
    if not np.all(np.isfinite(x)):
        raise ValueError("per-start weights must be finite")
    out = {}
    for r in np.unique(rows):
        k = np.flatnonzero(rows == r)
        if k.size < 2 or x.shape[0] < 1:
            out[r] = 0.0
            continue
        sub = x[:, k]
        mean_e = sub.mean(axis=0)
        v = float(sub.var(axis=0).mean())
        d = float(((mean_e - mean_e.mean()) ** 2).mean())
        out[r] = 0.0 if v + d <= 0.0 else float(v / (v + d))
    return out


def _site_rows(df_kin):
    """The row key of each kinase edge: ``<protein>|<psite>``."""
    return (df_kin["protein"].astype(str) + "|" + df_kin["psite"].astype(str)).to_numpy()


def _site_name(row: str) -> str:
    """``<protein>|<psite>`` as the run's site name ``<protein>_<psite>``."""
    return row.replace("|", "_", 1)


def negative_kinase_weights(df_kin, mode: str = "drop", *, log=None):
    """Apply ``negative_kinase_weights`` (N32, owner decision 2026-12-21) to the kinase edges.

    A kinase weight α < 0 (|α| > ZERO) would make a negative phosphorylation flux. "drop" (default): the edge is
    removed, and listed (site, kinase, α); a site whose every edge is negative keeps its edges at α = 0 (so it stays in
    the model as a site without kinase inflow, ``sites_without_kinase``), and a tiny negative weight (|α| <= ZERO) is
    set to 0. "inhibit": the edges are kept, and the mechanism's S must divide the site's drive by the inhibitors' sum
    (checked by the caller, ``check_inhibit_mechanism``). "keep": unchanged (the former behaviour).

    Args:
        df_kin (pd.DataFrame): Kinase edges (``protein``, ``psite``, ``kinase``, optional ``alpha``).
        mode (str): One of ``NEGATIVE_KINASE_MODES``.
        log (logging.Logger | None): Logger.

    Returns:
        tuple: (pd.DataFrame, dict): the edges, and the record {mode, edges: [[site, kinase, α]], kept_at_zero:
            [[site, kinase, α]]}.

    Raises:
        ValueError: Unknown mode.
    """
    log = log or logger
    if mode not in NEGATIVE_KINASE_MODES:
        raise ValueError(f"negative_kinase_weights must be one of {NEGATIVE_KINASE_MODES}, got {mode!r}")
    rec = {"mode": mode, "edges": [], "kept_at_zero": []}
    if "alpha" not in df_kin.columns or df_kin.empty:
        return df_kin, rec
    a = df_kin["alpha"].to_numpy(float)
    neg = (a < 0.0) & (np.abs(a) > ZERO)
    rows = _site_rows(df_kin)
    rec["edges"] = [[_site_name(r), str(k), float(v)] for r, k, v, n in zip(rows, df_kin["kinase"], a, neg) if n]
    if mode == "keep" or (not neg.any() and not np.any(a < 0.0)):
        if neg.any():
            log.warning("[Weights] %d negative kinase weights kept as they are (negative_kinase_weights = %r): %s",
                        int(neg.sum()), mode, rec["edges"][:10])
        return df_kin, rec
    if mode == "inhibit":
        if neg.any():
            log.warning("[Weights] %d negative kinase weights act as inhibitors (negative_kinase_weights = "
                        "'inhibit'): they divide the site's drive: %s", int(neg.sum()), rec["edges"][:10])
        return df_kin, rec
    out = df_kin.copy()
    out["alpha"] = np.where((a < 0.0) & ~neg, 0.0, a)  # a tiny negative weight is a zero edge
    all_neg = {r for r in np.unique(rows[neg]) if bool(np.all(neg[rows == r]))}
    keep_zero = neg & np.isin(rows, list(all_neg))
    out.loc[keep_zero, "alpha"] = 0.0
    edges_all = [[_site_name(r), str(k), float(v)] for r, k, v in zip(rows, df_kin["kinase"], a)]
    rec["kept_at_zero"] = [e for e, z in zip(edges_all, keep_zero) if z]
    out = out.loc[~(neg & ~keep_zero)].copy()
    if neg.any():
        log.warning("[Weights] %d negative kinase weights dropped (negative_kinase_weights = 'drop': a kinase weight "
                    "never makes a negative phosphorylation flux): %s%s", int(neg.sum()), rec["edges"][:10],
                    f"; sites left without an edge keep theirs at 0: {sorted(all_neg)}" if all_neg else "")
    return out, rec


def sites_without_kinase(df_kin, mode: str = "basal", *, df_pho=None, log=None):
    """Apply ``sites_without_kinase`` (N32, owner decision 2026-12-21): the sites whose kinase weights are all zero
    (|α| <= ZERO; e.g. KinOpt vertex weights, or a subnetwork without the site's kinases).

    "basal" (default): the sites stay, and each gets a fitted basal rate of an unknown kinase (the mechanism file's
    group tagged ``basal_inflow``, added to its S); their weights stay zero (not uniform). "exclude": their edges are
    removed, so the sites leave the model; the record lists them with their observation rows (``df_pho``). "keep":
    unchanged (the former behaviour).

    Args:
        df_kin (pd.DataFrame): Kinase edges.
        mode (str): One of ``NO_KINASE_MODES``.
        df_pho (pd.DataFrame | None): Phospho observations (``protein``, ``psite``), for the counts of "exclude".
        log (logging.Logger | None): Logger.

    Returns:
        tuple: (pd.DataFrame, dict): the edges, and the record {mode, sites: [site names], pairs: [[protein, psite]],
            observation_rows: {site: n} (exclude)}.

    Raises:
        ValueError: Unknown mode.
    """
    log = log or logger
    if mode not in NO_KINASE_MODES:
        raise ValueError(f"sites_without_kinase must be one of {NO_KINASE_MODES}, got {mode!r}")
    rec = {"mode": mode, "sites": [], "pairs": []}
    if df_kin.empty:
        return df_kin, rec
    a = df_kin["alpha"].to_numpy(float) if "alpha" in df_kin.columns else np.ones(len(df_kin))
    rows = _site_rows(df_kin)
    zero = np.abs(a) <= ZERO
    flagged = [r for r in dict.fromkeys(rows) if bool(np.all(zero[rows == r]))]
    rec["sites"] = [_site_name(r) for r in flagged]
    rec["pairs"] = [r.split("|", 1) for r in flagged]
    if not flagged:
        return df_kin, rec
    if mode == "exclude":
        counts = {}
        for p, s in rec["pairs"]:
            n = 0 if df_pho is None or df_pho.empty else int(((df_pho["protein"].astype(str) == p)
                                                              & (df_pho["psite"].astype(str) == s)).sum())
            counts[f"{p}_{s}"] = n
        rec["observation_rows"] = counts
        log.warning("[Weights] %d sites have all kinase weights zero: excluded with their observations "
                    "(sites_without_kinase = 'exclude'): %s", len(flagged), counts)
        return df_kin.loc[~np.isin(rows, flagged)].copy(), rec
    if mode == "basal":
        log.warning("[Weights] %d sites have all kinase weights zero: each gets a fitted basal rate of an unknown "
                    "kinase (sites_without_kinase = 'basal'): %s", len(flagged), rec["sites"])
    else:
        log.warning("[Weights] %d sites have all kinase weights zero and no kinase inflow (sites_without_kinase = "
                    "'keep'): %s", len(flagged), rec["sites"])
    return df_kin, rec


def zero_weight_edges(df_kin, df_tf_model, tf_beta_map) -> dict:
    """Every edge of the model's matrices whose weight is zero (|w| <= ZERO), with its row (N32, owner decision
    2026-12-21: listed in the outputs, ``metadata.json`` ``regulators.zero_weight_edges``).

    Returns:
        dict: {"threshold", "kinase": [[site, kinase, weight]], "tf": [[target, tf, weight]]}.
    """
    out = {"threshold": ZERO, "kinase": [], "tf": []}
    if df_kin is not None and len(df_kin):
        a = df_kin["alpha"].to_numpy(float) if "alpha" in df_kin.columns else np.ones(len(df_kin))
        out["kinase"] = [[_site_name(r), str(k), float(v)] for r, k, v in zip(_site_rows(df_kin), df_kin["kinase"], a)
                         if abs(v) <= ZERO]
    if df_tf_model is not None and len(df_tf_model):
        weight, _ = _tf_weights_and_scale(df_tf_model, tf_beta_map)
        out["tf"] = [[str(t), str(s), float(v)] for t, s, v in zip(df_tf_model["target"], df_tf_model["tf"], weight)
                     if abs(v) <= ZERO]
    return out


def _tf_weights_and_scale(df_tf_model, tf_beta_map):
    """Return (edge weights, the factor f with weight = α·f) of the TF edges (BuildMatrix.tf_edge_weights)."""
    from phoskintime.networkmodel.model.build_matrix import tf_edge_weights

    beta = np.array([float((tf_beta_map or {}).get(t, 1.0)) for t in df_tf_model["tf"]])
    factor = df_tf_model["sign"].to_numpy(float) * np.abs(beta) if "sign" in df_tf_model.columns else beta
    return tf_edge_weights(df_tf_model, tf_beta_map), factor


def smooth_networks(df_kin, df_tf_model, tf_beta_map, *, lambda_kin=0.0, lambda_tf: float = 0.0, log=None,
                    signed: str = "exclude", estimate: bool = False, zero_rows_kin: str = "uniform"):
    """Return (kinase edges, TF edges, record) with the weights of the model's matrices smoothed.

    Kinase edges: α per (protein, psite) row. TF edges: their weight (BuildMatrix.tf_edge_weights) per target, written
    back as α = smoothed weight / factor, so build_tf_matrix gives the smoothed weight. With λ = 0 the frames are
    returned unchanged (only the zero-weight edges are counted).

    ``lambda_kin`` is one λ or {row ``<protein>|<psite>``: λ_r} (the data-driven λ, ``row_lambdas``).
    ``zero_rows_kin``: "uniform" (legacy: an all-zero site row gets uniform weights at λ_kin > 0) or "keep" (it stays
    zero: ``sites_without_kinase`` "basal" / "exclude", owner decision 2026-12-21).

    ``signed`` "groups": a TF edge's sign group is the sign of its weight, for a zero weight the sign of its factor
    (the TF's β under tf_sign_source = "beta", the network sign under "network"; + under "none" or for β = 0).

    ``estimate`` (weight_smoothing_estimate; λ fitted): the frames are returned UNSMOOTHED and the record carries the
    targets ("targets": kinase-edge α at λ = 1 and TF-edge α at λ = 1, row order of the frames), from which the model
    blends W(λ) = (1 − λ)·W0 + λ·W1 at every evaluation (all-zero rows blended too under ``zero_rows_kin`` "uniform",
    unlike the fixed-λ rule).

    Args:
        df_kin (pd.DataFrame): Kinase-site edges (``protein``, ``psite``, optional ``alpha``).
        df_tf_model (pd.DataFrame | None): TF edges of the model.
        tf_beta_map (dict | None): TF -> β.
        lambda_kin (float | dict): λ of the kinase rows.
        lambda_tf (float): λ of the TF rows.
        log (logging.Logger | None): Logger.
        signed (str): "exclude", "magnitude" or "groups".
        estimate (bool): Return the targets instead of smoothing.
        zero_rows_kin (str): "uniform" or "keep".

    Returns:
        tuple: (pd.DataFrame, pd.DataFrame | None, dict).

    Raises:
        ValueError: A TF with β = 0 would need a smoothed weight.
    """
    log = log or logger
    kin = df_kin
    alpha = df_kin["alpha"].to_numpy(float) if "alpha" in df_kin.columns else np.ones(len(df_kin))
    rows = _site_rows(df_kin)
    per_row = isinstance(lambda_kin, dict)
    on_kin = (any(v > 0.0 for v in lambda_kin.values()) if per_row else lambda_kin > 0.0)
    # DECISIONS_S6 3d: an all-zero site row gets uniform weights when λ_kin > 0, as an all-zero TF row does (legacy);
    # N32 (2026-12-21): it stays zero when the site gets a basal rate or is excluded.
    new, kin_stats = smooth_rows(alpha, rows, 0.0 if estimate else lambda_kin, zero_rows=zero_rows_kin,
                                 what="kinase-site", log=log, signed=signed)
    if on_kin and not estimate:
        kin = df_kin.assign(alpha=new)
    targets = {}
    if estimate:
        targets["kin_alpha"] = row_targets(alpha, rows, signed=signed, zero_rows=zero_rows_kin)[0]
    tf, tf_stats = df_tf_model, {}
    if df_tf_model is not None and not df_tf_model.empty:
        a = df_tf_model["alpha"].to_numpy(float) if "alpha" in df_tf_model.columns else np.ones(len(df_tf_model))
        weight, factor = _tf_weights_and_scale(df_tf_model, tf_beta_map)
        edge_signs = df_tf_model["sign"].to_numpy(float) if "sign" in df_tf_model.columns else None
        if signed == "groups" and edge_signs is None:  # a zero-weight edge's group: the sign of its factor (β)
            edge_signs = np.where(factor < 0.0, -1.0, 1.0)
        trows = df_tf_model["target"].astype(str).to_numpy()
        new, tf_stats = smooth_rows(weight, trows, 0.0 if estimate else lambda_tf, zero_rows="uniform",
                                    what="TF-target", log=log, signed=signed, edge_signs=edge_signs)
        if lambda_tf > 0.0 and not estimate:
            changed = new != weight
            if np.any(changed & (factor == 0.0)):
                raise ValueError("weight_smoothing_tf: a TF with β = 0 cannot carry a smoothed weight")
            tf = df_tf_model.assign(alpha=np.where(changed, new / np.where(factor == 0.0, 1.0, factor), a))
        if estimate:
            u = row_targets(weight, trows, signed=signed, edge_signs=edge_signs)[0]
            if np.any((u != weight) & (factor == 0.0)):
                raise ValueError("weight_smoothing_estimate: a TF with β = 0 cannot carry a smoothed weight")
            targets["tf_alpha"] = np.where(u != weight, u / np.where(factor == 0.0, 1.0, factor), a)
    rec = {"lambda_kin": "data" if per_row else float(lambda_kin), "lambda_tf": float(lambda_tf), "kin": kin_stats,
           "tf": tf_stats, "signed": signed, "estimate": bool(estimate)}
    if per_row:
        rec["lambda_kin_rows"] = {_site_name(str(r)): float(v) for r, v in lambda_kin.items()}
    if estimate:
        rec["targets"] = targets
    return kin, tf, rec


def check_inhibit_mechanism(mechanism) -> None:
    """``negative_kinase_weights = "inhibit"`` needs a mechanism whose site inflow S divides the drive by the
    inhibitors' sum instead of subtracting it (T2, ``models/examples/saturating_drive.toml``:
    ``sum(site_kinases[w > 0], ...) / (1 + sum(site_kinases[w < 0], ...))``), so that no flux is negative.

    Raises:
        ValueError: The mechanism's S has no ``site_kinases[w < 0]`` term, or sums over all edges with ``{w}``.
    """
    assigns = getattr(mechanism, "assignments", None) or ()
    s = next((a for a in assigns if a.id == "S"), None)
    text = "".join(str(getattr(s, "formula", "")).split())
    if "site_kinases[w<0]" not in text or "site_kinases," in text:
        raise ValueError("negative_kinase_weights = 'inhibit' keeps the negative kinase weights as inhibitors: the "
                         f"mechanism's S must divide the site's drive by their sum (mechanism "
                         f"{getattr(mechanism, 'name', '?')!r} has S = {getattr(s, 'formula', None)!r}). Use a "
                         "mechanism such as models/examples/saturating_drive.toml (T2: S = sum(site_kinases[w > 0], "
                         "({w}) * {K}) / (1 + sum(site_kinases[w < 0], ({abs_w}) * {K}))), or "
                         "negative_kinase_weights = 'drop'.")


def kinases_without_data(df_kin, df_prot, mode: str = "error", *, kinase_input=None, log=None, sites=None,
                         site_beta=None, has_data: str = "protein"):
    """The kinases of the network with neither protein data nor a declared drive (owner decision 2026-12-22, the
    rule of V29 for kinases).

    "drop" (default of a run): their edges leave the network, each listed with its reason (metadata
    ``regulators.kinases_without_data``, ``kinases_dropped_edges.csv``); a site that loses all its kinases falls back
    to the basal "unknown kinase" rate (N32, ``sites_without_kinase``). "error": the run stops (V52, the former
    behaviour). A kinase that the mechanism file's ``[[inputs]] kinase_drive`` covers keeps its edges: its drive is
    declared.

    Args:
        df_kin (pd.DataFrame): Kinase edges (``protein``, ``psite``, ``kinase``, ...).
        df_prot (pd.DataFrame): Protein data (``protein``).
        mode (str): kinase_data_fallback: ``drop`` or ``error``.
        kinase_input: The mechanism file's ``kinase_drive`` input (``covers(kinase)``), or None.
        log (logging.Logger | None): Logger.
        sites (pd.DataFrame | None): Phospho data (``protein``, ``psite``), before the site filters.
        site_beta (dict | None): KinOpt's own-site β ((kinase, psite) -> β).
        has_data (str): ``kinase_has_data``: "protein_or_sites" (the ecosystem definition, owner decision 2026-12-22)
            or "protein". Under "protein_or_sites" a kinase without protein data but with a measured own site that
            has KinOpt's β keeps its edges and is driven by its sites (``sites_driven``; network.KinaseInput); one
            without such β loses them, listed apart (``kinases_sites_only``, reason "phosphosite data only; no
            drive").

    Returns:
        tuple: (the edges kept, the record ``{mode, kinases, kinases_sites_only, sites_driven, dropped_edges:
            [[protein, psite, kinase]], sites_without_any_kinase: [[protein, psite]]}``; ``kinases``: the kinases
            without any data).

    Raises:
        ValueError: ``mode`` "error" and a kinase without data, or an unknown mode.
    """

    log = log or logger
    if mode not in ("drop", "error"):
        raise ValueError(f"kinase_data_fallback must be 'drop' or 'error', got {mode!r}")
    if has_data not in ("protein_or_sites", "protein"):
        raise ValueError(f"kinase_has_data must be 'protein_or_sites' or 'protein', got {has_data!r}")
    rec = {"mode": mode, "kinases": [], "kinases_sites_only": [], "sites_driven": [], "dropped_edges": [],
           "sites_without_any_kinase": []}
    if df_kin is None or df_kin.empty:
        return df_kin, rec
    measured = set(df_prot["protein"].astype(str)) if df_prot is not None and len(df_prot) else set()
    from phoskintime.networkmodel.model.inputs import FROM_DATA

    declared = kinase_input if kinase_input is not None and kinase_input.kind not in FROM_DATA else None
    # kinopt_activity may build a drive from the kinase's own sites (KinaseInput); the other data inputs need its protein
    data_input = kinase_input if kinase_input is not None and kinase_input.kind == "kinopt_activity" else None
    missing = sorted(k for k in set(df_kin["kinase"].astype(str))
                     if k not in measured and not (declared is not None and declared.covers(k))
                     and not (data_input is not None and data_input.covers(k)))
    sites_only = []
    if has_data == "protein_or_sites" and missing and sites is not None and len(sites):
        own_sites = {}
        for p, q in zip(sites["protein"].astype(str), sites["psite"].astype(str).str.strip()):
            own_sites.setdefault(p, set()).add(q)
        beta = {(str(k), str(q).strip()) for k, q in (site_beta or {})}
        with_sites = [k for k in missing if own_sites.get(k)]
        rec["sites_driven"] = sorted(k for k in with_sites if any((k, q) in beta for q in own_sites[k]))
        sites_only = sorted(set(with_sites) - set(rec["sites_driven"]))
        missing = [k for k in missing if k not in rec["sites_driven"]]
        if rec["sites_driven"]:
            log.info("[Kinase] %d kinase(s) with phosphosite data only are driven by KinOpt's β-weighted mean of "
                     "their own sites (kinase_has_data = \"protein_or_sites\"): %s", len(rec["sites_driven"]),
                     ", ".join(rec["sites_driven"][:10]))
    if not missing:
        return df_kin, rec
    if mode == "error":
        return df_kin, rec  # KinaseInput raises KinaseDataError, with its message (V52)
    gone = df_kin["kinase"].astype(str).isin(missing)
    before = set(zip(df_kin["protein"].astype(str), df_kin["psite"].astype(str)))
    kept = df_kin.loc[~gone].reset_index(drop=True)
    after = set(zip(kept["protein"].astype(str), kept["psite"].astype(str)))
    rec["kinases"] = sorted(set(missing) - set(sites_only))
    rec["kinases_sites_only"] = sites_only
    rec["dropped_edges"] = [[str(p), str(s), str(k)] for p, s, k in
                            df_kin.loc[gone, ["protein", "psite", "kinase"]].itertuples(index=False)]
    rec["sites_without_any_kinase"] = [list(x) for x in sorted(before - after)]
    log.warning("[Kinase] %d kinase(s) without protein data or a declared drive lose their %d edge(s) "
                "(kinase_data_fallback = \"drop\"): %s; %d site(s) without any kinase left (kinases_dropped_edges.csv)",
                len(missing), int(gone.sum()), ", ".join(missing[:10]), len(rec["sites_without_any_kinase"]))
    if sites_only:
        log.warning("[Kinase] of them, %d have phosphosite data only and no KinOpt site β to drive them (%s): %s",
                    len(sites_only), SITES_ONLY_REASON, ", ".join(sites_only[:10]))
    return kept, rec


#: the reason of a kinase dropped because only its phosphosites are measured and no drive can be built from them
SITES_ONLY_REASON = "phosphosite data only; no drive"
#: the reason of a kinase dropped because neither its protein nor any of its sites is measured
NO_DATA_REASON = "kinase without protein data or a declared drive (kinase_data_fallback = drop)"


#: how a kinase with a declared drive that KinOpt did not fit is listed (compare_kinopt_fallback, declared_drive_sites)
DECLARED_REASON = "declared drive; not in KinOpt"


def declared_kinases(df_kin, kinase_input) -> list:
    """The kinases of ``df_kin`` that the mechanism's ``[[inputs]] kinase_drive`` declares (not built from data)."""
    from phoskintime.networkmodel.model.inputs import FROM_DATA

    if df_kin is None or df_kin.empty or kinase_input is None or kinase_input.kind in FROM_DATA:
        return []
    return sorted(k for k in set(df_kin["kinase"].astype(str)) if kinase_input.covers(k))


def declared_drive_sites(df_kin, kinase_input, kinopt_edges, *, use_kinopt: bool = False, log=None):
    """The sites whose KinOpt α leave out a kinase with a declared drive (owner decision 2026-12-22).

    KinOpt fits a site's α over the kinases it has data for; a kinase that the mechanism's ``[[inputs]] kinase_drive``
    declares, without data, is not among them, so the α of such a site do not include it. Unless ``use_kinopt``
    (``use_kinopt_weights_with_declared_drives``), every edge of such a site takes PhosKinTime's default weight,
    α = 1.0 (as without a KinOpt result). Only a site KinOpt fitted (an edge of it in ``kinopt_edges``) is concerned.

    Args:
        df_kin (pd.DataFrame): Kinase edges with ``alpha`` (``protein``, ``psite``, ``kinase``).
        kinase_input: The mechanism's ``kinase_drive`` input, or None.
        kinopt_edges (set): (protein, psite, kinase) of KinOpt's α table (empty: no KinOpt result).
        use_kinopt (bool): Keep KinOpt's α as they are (recorded).
        log (logging.Logger | None): Logger.

    Returns:
        tuple: (the edges, the record ``{kinases, sites: [[protein, psite]], weights, not_fitted: [[protein, psite]]}``;
        ``sites``: the sites whose α were reset (or kept, ``weights = "kinopt"``); ``not_fitted``: the other sites of
        the declared-drive kinases KinOpt did not fit, which KinOpt did not fit at all (no α to reset); empty lists
        when none).
    """
    log = log or logger
    rec = {"kinases": [], "sites": [], "weights": "kinopt" if use_kinopt else "default", "not_fitted": []}
    declared = set(declared_kinases(df_kin, kinase_input))
    if not declared or not kinopt_edges:
        return df_kin, rec
    fitted = {(p, q) for p, q, _ in kinopt_edges}
    key = list(zip(df_kin["protein"].astype(str), df_kin["psite"].astype(str), df_kin["kinase"].astype(str)))
    rec["not_fitted"] = [list(x) for x in sorted({(p, q) for p, q, k in key if k in declared and (p, q) not in fitted})]
    lacking = {(p, q) for p, q, k in key if k in declared and (p, q) in fitted and (p, q, k) not in kinopt_edges}
    rec["kinases"] = sorted({k for p, q, k in key if k in declared and (p, q, k) not in kinopt_edges})
    if rec["not_fitted"]:
        log.warning("[Kinase] %d site(s) of the kinase(s) with a declared drive were not fitted by KinOpt (%s): %s",
                    len(rec["not_fitted"]), DECLARED_REASON, ", ".join(f"{p} {q}" for p, q in rec["not_fitted"][:10]))
    if not lacking:
        return df_kin, rec
    rec["sites"] = [list(x) for x in sorted(lacking)]
    if use_kinopt:
        log.warning("[Kinase] %d site(s) have a kinase with a declared drive that KinOpt did not fit (%s); KinOpt's "
                    "α are used as they are (use_kinopt_weights_with_declared_drives = true)", len(lacking),
                    ", ".join(rec["kinases"][:10]))
        return df_kin, rec
    out = df_kin.copy()
    out.loc[[(p, q) in lacking for p, q, _ in key], "alpha"] = 1.0
    log.warning("[Kinase] %d site(s) have a kinase with a declared drive that KinOpt did not fit (%s: %s); their "
                "edges take the default weight α = 1.0, not KinOpt's (use_kinopt_weights_with_declared_drives = "
                "true keeps KinOpt's)", len(lacking), DECLARED_REASON, ", ".join(rec["kinases"][:10]))
    return out, rec


def compare_kinopt_fallback(kinopt_record, own: dict, kinopt_sites, *, allow: bool = False, log=None,
                            declared=()) -> dict:
    """Does KinOpt fit the same kinase edges as this run? (owner decision 2026-12-22).

    A KinOpt run bundle (contract 1.1, KinOpt be8c749) records in its manifest ``kinase_data``: the ``fallback``, and
    the kinase-site edges it left out, ``dropped_edges`` [{source_id, target_id}] in study ids. On the sites KinOpt
    fitted (``kinopt_sites``: its edge_weights, with the sites of its dropped edges), the edges this run dropped
    (``own["dropped_edges"]``, [protein, psite, kinase]) must be KinOpt's. Both use the same definition of a kinase
    with data (its protein or any of its phosphosites; option ``kinase_has_data``). An edge this run dropped for
    "phosphosite data only; no drive" (``own["kinases_sites_only"]``) is an expected difference, reported and not
    refused. A site KinOpt did not fit is not compared.

    Args:
        kinopt_record: The bundle's ``kinase_data`` (None: the bundle records none).
        own (dict): This run's ``kinases_without_data`` record.
        kinopt_sites (set): (protein, psite) of the sites in KinOpt's edge_weights.
        allow (bool): ``allow_network_mismatch``: use a bundle with other edges, recorded.
        log (logging.Logger | None): Logger.
        declared (iterable): The kinases with a declared ``kinase_drive``: exempt from the comparison; those KinOpt
            dropped are listed as "declared drive; not in KinOpt" (``declared_drive``).

    Returns:
        dict: ``status`` (``match``, ``mismatch_allowed`` or ``not_compared``), KinOpt's ``fallback``, the edges
        dropped only by KinOpt (``only_kinopt``) or only by this run (``only_phoskintime``), ``expected``, the
        edges of the kinases this run dropped for "phosphosite data only; no drive", and ``declared_drive``.

    Raises:
        ValueError: The record is not of that form, or the edges differ and ``allow`` is false.
    """
    from phoskintime.study import ids

    log = log or logger
    if kinopt_record is None:
        log.warning("[Kinase] the KinOpt run bundle records no kinase_data: its kinase edges were not compared with "
                    "this run's (an older bundle)")
        return {"status": "not_compared"}
    edges = kinopt_record.get("dropped_edges") if isinstance(kinopt_record, dict) else None
    if not isinstance(edges, list) or not isinstance(kinopt_record.get("fallback"), str) \
            or not all(isinstance(e, dict) and isinstance(e.get("source_id"), str)
                       and isinstance(e.get("target_id"), str) for e in edges):
        raise ValueError(f"the KinOpt run bundle's kinase_data {str(kinopt_record)[:200]!r} is not "
                         "{\"fallback\": <str>, \"dropped_edges\": [{\"source_id\", \"target_id\"}, ...]}")
    theirs = set()
    for e in edges:
        try:
            prot, psite = ids.to_engine(e["target_id"])
            kin = ids.parse(e["source_id"])["protein"]
        except ids.IdError as err:
            raise ValueError(f"the KinOpt run bundle's kinase_data.dropped_edges {e}: {err}") from None
        theirs.add((str(prot).strip().upper(), str(psite).strip(), str(kin).strip().upper()))
    fitted = {(str(p).strip().upper(), str(q).strip()) for p, q in kinopt_sites} | {(p, q) for p, q, _ in theirs}
    declared = {str(k).strip().upper() for k in declared}
    exempt = {e for e in theirs if e[2] in declared}
    theirs -= exempt
    sites_only = set(map(str, own.get("kinases_sites_only") or ()))
    ours, expected = set(), set()
    for p, q, k in own.get("dropped_edges") or ():
        e = (str(p).strip().upper(), str(q).strip(), str(k).strip().upper())
        if (e[0], e[1]) not in fitted:
            continue  # a site KinOpt did not fit
        (expected if str(k) in sites_only else ours).add(e)
    only_k = sorted(theirs - ours - expected)
    only_p = sorted(ours - theirs)
    out = {"fallback": kinopt_record["fallback"], "only_kinopt": [list(e) for e in only_k],
           "only_phoskintime": [list(e) for e in only_p], "expected": [list(e) for e in sorted(expected - theirs)],
           "declared_drive": sorted({e[2] for e in exempt})}
    if out["declared_drive"]:
        log.warning("[Kinase] KinOpt dropped the kinase(s) %s, which the mechanism drives (%s); not compared",
                    ", ".join(out["declared_drive"][:10]), DECLARED_REASON)
    if out["expected"]:
        log.warning("[Kinase] %d kinase edge(s) KinOpt fitted are dropped here (%s: %s); an expected difference",
                    len(out["expected"]), SITES_ONLY_REASON, ", ".join(sorted(sites_only)[:10]))
    if not only_k and not only_p:
        return {"status": "match", **out}
    what = (f"KinOpt (kinase_data_fallback = {kinopt_record['fallback']!r}) and this run (kinase_data_fallback = "
            f"{own.get('mode')!r}) fit different kinase edges: dropped only by KinOpt {out['only_kinopt'][:10]}, only "
            f"by PhosKinTime {out['only_phoskintime'][:10]} ([protein, psite, kinase])")
    if not allow:
        raise ValueError(f"{what}. Refit KinOpt with the same rule, or set allow_network_mismatch = true ([study] "
                         "allow_network_mismatch, study run --allow-network-mismatch) to use it anyway (recorded)")
    log.warning("[Kinase] %s; used because allow_network_mismatch is set", what)
    return {"status": "mismatch_allowed", **out}


#: the reason of an edge whose target this run does not model: not a TF edge left out, so not compared with TFOpt
TARGET_NOT_IN_MODEL = "target not in the model"


def compare_tfopt_edges(network_edges, tfopt_fitted, own_dropped, *, allow: bool = False, log=None) -> dict:
    """Does TFOpt fit the same TF edges as this run? (issue #107, owner decision 2026-12-22).

    TFOpt's run bundle (contract 1.1) lists in edge_weights the TF -> target edges it fitted. On those targets, the
    network's TF edges that TFOpt did not fit are the ones TFOpt left out; they must be the edges this run dropped
    on the same targets (``own_dropped``, from prepare_regulators). An edge whose target this run does not model
    (TARGET_NOT_IN_MODEL) is not compared, nor is a target TFOpt did not fit, nor an edge both leave out.

    Args:
        network_edges (iterable): (tf, target) of the run's TF network.
        tfopt_fitted (iterable): (target, tf) of the edges in TFOpt's edge_weights (io.TFOPT_FITTED_EDGES).
        own_dropped (iterable): (tf, target, reason) of the TF edges this run dropped.
        allow (bool): ``allow_network_mismatch``: use a bundle with other edges, recorded.
        log (logging.Logger | None): Logger.

    Returns:
        dict: ``status`` (``match`` or ``mismatch_allowed``), the number of targets compared (``targets``), and the
        edges left out only by TFOpt (``only_tfopt``) or only by this run (``only_phoskintime``), as [tf, target].

    Raises:
        ValueError: The edges differ and ``allow`` is false.
    """
    log = log or logger

    def norm(tf, target):
        return str(tf).strip().upper(), str(target).strip().upper()

    fitted = {norm(tf, target) for target, tf in tfopt_fitted}
    targets = {target for _, target in fitted}
    theirs = {e for e in (norm(tf, t) for tf, t in network_edges) if e[1] in targets} - fitted
    ours = {e for e in (norm(tf, t) for tf, t, reason in own_dropped if str(reason) != TARGET_NOT_IN_MODEL)
            if e[1] in targets}
    out = {"targets": len(targets), "only_tfopt": [list(e) for e in sorted(theirs - ours)],
           "only_phoskintime": [list(e) for e in sorted(ours - theirs)]}
    if not out["only_tfopt"] and not out["only_phoskintime"]:
        return {"status": "match", **out}
    what = (f"TFOpt and this run fit different TF edges: left out only by TFOpt {out['only_tfopt'][:10]}, only by "
            f"PhosKinTime {out['only_phoskintime'][:10]} ([tf, target]; on the {len(targets)} target(s) TFOpt fitted)")
    if not allow:
        raise ValueError(f"{what}. Refit TFOpt with the same TFs, change this run's TF settings (tf_orphan_policy, "
                         "tf_data_drive_measurement, data_drive_fallback), or set allow_network_mismatch = true "
                         "([study] allow_network_mismatch, study run --allow-network-mismatch) to use it anyway "
                         "(recorded)")
    log.warning("[TF] %s; used because allow_network_mismatch is set", what)
    return {"status": "mismatch_allowed", **out}


def prepare_regulators(df_kin, df_tf, df_prot, df_pho, df_rna, *, kin_beta_map=None, tf_beta_map=None,
                       policy: str = "data_drive", measurement: str = "mrna", fallback: str = "drop",
                       lambda_kin=0.0, lambda_tf: float = 0.0, drive_pho=None, log=None,
                       signed: str = "exclude", estimate: bool = False, forms=None,
                       negative_kinase: str = "keep", no_kinase: str = "keep", kin_starts=None, entities=None,
                       kinase_fallback: str = "error", kinase_input=None, finished_run: bool = False,
                       kinase_has_data: str = "protein", site_beta=None, stimulus_time: float | None = None,
                       tf_sites: dict | None = None, tf_input=None, reference_time: float | None = None):
    """Build the model's regulators for a run: (kinase edges, TF edges, Index, info) (``stimulus_time``: #112;
    ``tf_sites``: tf_data_drive_site, #85; ``tf_input``: the mechanism file's ``[[inputs]] tf_drive`` and
    ``reference_time`` the run's, TFOpt#31).

    ``forms``: the mechanism file's ``[forms]`` (model.forms) for the Index; None: the run's configured mechanism's.

    Used by the runner and the rebuild.
    info adds "smoothing" (smooth_networks record), "negative_kinase_weights" (``negative_kinase_weights``),
    "sites_without_kinase" (``sites_without_kinase``) and "zero_weight_edges" (``zero_weight_edges``) to
    apply_orphan_policy's info. The order: the orphan policy, the negative kinase weights, the sites without kinase
    weight, the data-driven λ (``kin_starts``), the smoothing, the Index. Under ``no_kinase`` "basal" the Index carries
    the flagged sites (``idx.no_kinase_sites``: (protein, psite) pairs; the mechanism's ``where = "no_kinase"``
    group). Observations of data-driven TFs are NOT removed here: see ``drop_driven_observations``. An empty or
    missing TF net gives an Index without TF edges. The defaults of ``negative_kinase`` and ``no_kinase`` ("keep") are
    the former behaviour; a run passes its options (run.options).

    Args:
        df_kin (pd.DataFrame): Kinase-site edges.
        df_tf (pd.DataFrame | None): TF edges.
        df_prot (pd.DataFrame): Protein data.
        df_pho (pd.DataFrame): Phospho data.
        df_rna (pd.DataFrame): RNA data.
        kin_beta_map (dict | None): Kinase -> β.
        tf_beta_map (dict | None): TF -> β.
        policy (str): tf_orphan_policy.
        measurement (str): tf_data_drive_measurement.
        fallback (str): data_drive_fallback.
        lambda_kin (float): weight_smoothing_kin (ignored when ``kin_starts`` is given).
        lambda_tf (float): weight_smoothing_tf.
        drive_pho (pd.DataFrame | None): Phospho data for driving.
        log (logging.Logger | None): Logger.
        signed (str): weight_smoothing_signed.
        estimate (bool): weight_smoothing_estimate.
        negative_kinase (str): negative_kinase_weights.
        no_kinase (str): sites_without_kinase.
        kinase_fallback (str): kinase_data_fallback (``kinases_without_data``; "error", the default here, is the
            former behaviour).
        kinase_input: The mechanism file's ``[[inputs]] kinase_drive``, or None.
        kinase_has_data (str): kinase_has_data (``kinases_without_data``; "protein", the default here, is the former
            behaviour).
        site_beta (dict | None): KinOpt's own-site β ((kinase, psite) -> β), for ``kinase_has_data``.
        kin_starts (tuple | None): (edges ``[protein, psite, kinase]``, per-start α ``[n_starts, n_edges]``) of the
            KinOpt run (``weight_smoothing_kin_source = "data"``): λ_r per row from ``row_lambdas`` over the model's
            edges that the starts cover.

    Returns:
        tuple: (pd.DataFrame, pd.DataFrame | None, Index, dict).
    """
    from phoskintime.networkmodel.model.network import Index

    log = log or logger
    if df_tf is None or df_tf.empty:
        df_tf_model = df_tf
        info = {"policy": policy, "orphans": [], "proxy_map": {}, "dropped_edges": [], "driven": {},
                "drive_grid": np.zeros(0), "drive_values": {}, "fallback": {}, "latent": [], "declared": {},
                "declared_input": None, "reference_time": reference_time}
        log.info("[TF] TF net empty; building Index without TF edges.")
    else:
        df_tf_model, info = apply_orphan_policy(df_tf, df_kin, df_prot, df_pho, df_rna, policy=policy,
                                                kin_beta_map=kin_beta_map, tf_beta_map=tf_beta_map,
                                                measurement=measurement, fallback=fallback, drive_pho=drive_pho,
                                                log=log, finished_run=finished_run, stimulus_time=stimulus_time,
                                                sites=tf_sites, declared=tf_input,
                                                reference_time=reference_time)
    df_kin, info["kinases_without_data"] = kinases_without_data(df_kin, df_prot, kinase_fallback,
                                                                kinase_input=kinase_input, log=log, sites=drive_pho,
                                                                site_beta=site_beta, has_data=kinase_has_data)
    orphaned = [tuple(x) for x in info["kinases_without_data"]["sites_without_any_kinase"]]
    df_kin, info["negative_kinase_weights"] = negative_kinase_weights(df_kin, negative_kinase, log=log)
    df_kin, info["sites_without_kinase"] = sites_without_kinase(df_kin, no_kinase, df_pho=df_pho, log=log)
    if kin_starts is not None:
        lambda_kin = starts_lambdas(df_kin, *kin_starts)
        log.info("[Weights] data-driven λ_kin per site (weight_smoothing_kin_source = 'data'): %s",
                 {_site_name(r): round(v, 4) for r, v in list(lambda_kin.items())[:20]})
    df_kin, df_tf_model, info["smoothing"] = smooth_networks(
        df_kin, df_tf_model, tf_beta_map, lambda_kin=lambda_kin, lambda_tf=lambda_tf, log=log, signed=signed,
        estimate=estimate, zero_rows_kin="uniform" if no_kinase == "keep" else "keep")
    info["zero_weight_edges"] = zero_weight_edges(df_kin, df_tf_model, tf_beta_map)
    n_zero = len(info["zero_weight_edges"]["kinase"]) + len(info["zero_weight_edges"]["tf"])
    if n_zero:
        log.info("[Weights] %d zero-weight edges in the model (kinase %s; TF %s): listed in metadata.json "
                 "regulators.zero_weight_edges", n_zero, info["zero_weight_edges"]["kinase"][:10],
                 info["zero_weight_edges"]["tf"][:10])
    if orphaned and no_kinase == "basal":  # sites that lost all their kinases: the basal rate (N32), in the model
        ent = dict(entities or {})
        ent["sites"] = list(dict.fromkeys([*map(tuple, ent.get("sites", ())), *orphaned]))
        ent.setdefault("proteins", [])
        entities_idx = ent
    else:  # "exclude" (and the former "keep"): they leave the model, listed in kinases_without_data
        entities_idx = entities
    idx = Index(df_kin, tf_interactions=df_tf_model, kin_beta_map=kin_beta_map, tf_beta_map=tf_beta_map,
                forms=forms, entities=entities_idx)
    idx.no_kinase_sites = tuple((p, s) for p, s in info["sites_without_kinase"]["pairs"]) if no_kinase == "basal" \
        else ()
    if orphaned and no_kinase == "basal":
        idx.no_kinase_sites = tuple(dict.fromkeys([*idx.no_kinase_sites, *orphaned]))
    if entities is not None:  # entities_from = "data": the data's sites without a kinase edge (no silent fallback)
        edged = set(zip(df_kin["protein"].astype(str), df_kin["psite"].astype(str))) if not df_kin.empty else set()
        bare = sorted({(str(p), str(s)) for p, s in entities.get("sites", ())} - edged)
        info["entities_from_data"] = {
            "proteins_added": sorted(set(idx.proteins) - set(df_kin["protein"].astype(str))
                                     - set(df_tf_model["tf"].astype(str) if "tf" in df_tf_model else ())
                                     - set(df_tf_model["target"].astype(str) if "target" in df_tf_model else ())),
            "sites_without_kinase_edge": [f"{p}_{s}" for p, s in bare]}
        if bare:
            if no_kinase != "basal":
                raise ValueError(f"entities_from = \"data\": {len(bare)} site(s) have no kinase edge (e.g. "
                                 f"{bare[0][0]}_{bare[0][1]}); their inflow must be the mechanism file's basal rate: "
                                 "set sites_without_kinase = \"basal\"")
            idx.no_kinase_sites = tuple(dict.fromkeys([*idx.no_kinase_sites, *bare]))
    return df_kin, df_tf_model, idx, info


def starts_lambdas(df_kin, start_edges, start_alpha) -> dict:
    """λ_r (``row_lambdas``) of the model's kinase rows from KinOpt's per-start α: over each row's edges that the
    starts cover (joined on protein, psite, kinase); a row with fewer than two covered edges gets 0.

    Args:
        df_kin (pd.DataFrame): The model's kinase edges.
        start_edges (pd.DataFrame): The starts' edges (``protein``, ``psite``, ``kinase``), column order of
            ``start_alpha``.
        start_alpha (np.ndarray): ``[n_starts, n_edges]``.

    Returns:
        dict: {``<protein>|<psite>``: λ_r} for every row of ``df_kin``.
    """
    key = list(zip(start_edges["protein"].astype(str), start_edges["psite"].astype(str),
                   start_edges["kinase"].astype(str)))
    col = {k: j for j, k in enumerate(key)}
    model_keys = list(zip(df_kin["protein"].astype(str), df_kin["psite"].astype(str), df_kin["kinase"].astype(str)))
    rows = _site_rows(df_kin)
    covered = [i for i, k in enumerate(model_keys) if k in col]
    out = {r: 0.0 for r in rows}
    if covered:
        x = np.asarray(start_alpha, dtype=np.float64)[:, [col[model_keys[i]] for i in covered]]
        out.update(row_lambdas(rows[covered], x))
    return out


def drop_driven_observations(info, *frames, log=None):
    """Return the frames without the rows of data-driven TFs: their data are the model's input, not observations, and
    their own states influence nothing.

    Args:
        info (dict): Info from `prepare_regulators` / `apply_orphan_policy`.
        *frames (pd.DataFrame): Data frames with a ``protein`` column.
        log (logging.Logger | None): Logger.

    Returns:
        tuple: The filtered frames (the inputs unchanged if no TF is driven).
    """
    log = log or logger
    driven = set(info.get("driven", {}))
    if not driven:
        return frames
    out = tuple(f[~f["protein"].isin(driven)].copy() for f in frames)
    log.warning("[TF] observations of data-driven TFs %s are inputs: %d rows removed from the loss", sorted(driven),
                sum(len(a) - len(b) for a, b in zip(frames, out)))
    return out


def driven_inputs(info, df_prot, df_rna, df_pho):
    """The data each data-driven TF is driven by, beside the value the model uses: ``model_inputs.csv``.

    One row per measured point of the drive's layer (``tf_data_drive_measurement``; for ``phospho`` each listed
    site): ``type``, ``protein``, ``psite``, ``time``, ``fc_obs`` (the measured fold change) and ``fc_input`` (the
    drive's knot at that time: the data averaged over the TF's rows at that time, floored at 1e-6, as
    ``prepare_regulators`` builds it). The model reads ``fc_input``; nothing here is a prediction.

    Args:
        info (dict): Info from `prepare_regulators`.
        df_prot, df_rna, df_pho (pd.DataFrame): The observations BEFORE `drop_driven_observations`.

    Returns:
        pd.DataFrame | None: The rows, or None when no TF is driven.
    """
    import pandas as pd

    driven = info.get("driven") or {}
    grid = np.asarray(info.get("drive_grid", ()), float)
    if not driven or not len(grid):
        return None
    frames = {"mrna": (df_rna, "RNA"), "protein": (df_prot, "Protein"), "phospho": (df_pho, "Phosphorylation")}
    rows = []
    for tf, how in driven.items():
        frame, typ = frames[how["measurement"]]
        if frame is None or frame.empty:
            continue
        sub = frame[frame["protein"] == tf].dropna(subset=["time", "fc"])
        knots = dict(zip(grid, np.asarray(info["drive_values"][tf], float)))
        for r in sub.itertuples(index=False):
            t = float(r.time)
            rows.append({"type": typ, "protein": tf,
                         "psite": getattr(r, "psite", np.nan) if typ == "Phosphorylation" else np.nan,
                         "time": t, "fc_obs": float(r.fc), "fc_input": float(knots.get(t, np.nan))})
    return pd.DataFrame(rows, columns=["type", "protein", "psite", "time", "fc_obs", "fc_input"]) if rows else None


def attach_tf_drive(sys, idx, info) -> None:
    """Set sys.tf_drive (driven proteins' activity = PCHIP drive through their data) when the policy asks for it.

    Args:
        sys (System): The model system; gets ``tf_drive`` (protein_index, names, grid, values) if any TF is driven.
        idx (Index): The network Index (``p2i``).
        info (dict): Info from `prepare_regulators`.
    """
    from types import SimpleNamespace

    names = sorted(info.get("driven", {}))
    if names:
        sys.tf_drive = SimpleNamespace(protein_index=np.array([idx.p2i[n] for n in names], dtype=np.int64),
                                       names=names, grid=np.asarray(info["drive_grid"], float),
                                       values=np.stack([info["drive_values"][n] for n in names]))
    declared = sorted(info.get("declared") or {})
    if declared:  # TFOpt#31: the declared tf_drive (exchange.sbml.make_plan writes its formula as TFD_<tf>)
        sys.tf_declared_drive = SimpleNamespace(names=declared, input=info["declared_input"])


def declared_record(info) -> dict:
    """The record of a declared TF drive (metadata ``regulators.declared_drive``): the TFs, the reference time and
    each TF's value there (what its curve is divided by), and the input as the file declares it."""
    from phoskintime.networkmodel.model.inputs import record

    return {"tfs": {tf: dict(v) for tf, v in sorted(info["declared"].items())},
            "reference_time": info.get("reference_time"), "input": record(info["declared_input"])}


def run_record(info) -> dict:
    """Return the JSON record of how the run's regulators were built (metadata "regulators").

    Args:
        info (dict): Info from `prepare_regulators`.

    Returns:
        dict: Policy, orphan TFs, proxy map, dropped edges, data-driven TFs, fallbacks, the smoothing record
            (without the targets), and (N32) the negative kinase weights, the sites without kinase weight and the
            zero-weight edges.
    """
    return {"policy": info["policy"], "orphan_tfs": info["orphans"], "proxy_map": info["proxy_map"],
            "dropped_edges": [list(e) for e in info["dropped_edges"]], "data_driven": info["driven"],
            "data_drive_fallback": info.get("fallback", {}),
            # TFOpt#31 (owner decision 2026-12-24): only when a declared tf_drive drives a TF
            **({"declared_drive": declared_record(info)} if info.get("declared") else {}),
            # V71 (owner decision 2026-12-22): only when a TF has a latent curve (model.latent_tf.manifest_record)
            **({"latent_tfs": info["latent_spec"]} if info.get("latent_spec") else {}),
            "weight_smoothing": {k: v for k, v in info["smoothing"].items() if k != "targets"},
            # N32 (owner decision 2026-12-21)
            **{k: info[k] for k in ("negative_kinase_weights", "sites_without_kinase", "zero_weight_edges")
               if k in info},
            # kinases without data (owner decision 2026-12-22): only when some were dropped
            **({"kinases_without_data": info["kinases_without_data"]}
               if any((info.get("kinases_without_data") or {}).get(k)
                      for k in ("kinases", "kinases_sites_only", "sites_driven")) else {})}
