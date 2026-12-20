"""How TFs are turned into model regulators (KNOWN_ISSUES N31, N32): the one implementation the runner and the
profile/posterior rebuild share.

An "orphan" TF is a TF of the TF network that is not a protein with phosphosites in the kinase network.
``[networkmodel] tf_orphan_policy`` has one value, "data_drive" (owner decision 2026-12-02; the former "proxy", "state"
and "drop" were removed for now, KNOWN_ISSUES N31): the orphan's activity is a monotone-cubic drive through its own
measured data (tf_data_drive_measurement: "mrna" (default) | "protein" | "phospho"). Assumptions (DECISIONS_S6 3b):
mRNA is the default source (TFOpt builds a TF's activity from its mRNA; .mx/reports/ALPHA_BETA_review.md); "phospho"
is the mean over the TF's measured sites (choosing a site per TF: "Later"). An orphan without that measurement falls
back (data_drive_fallback): "state" (default; it keeps its name and becomes its own mRNA + protein state, its activity
the simulated protein) or "drop" (it loses its edges); one warning per fallback. A driven TF's data leave the loss and
its own rates are fixed (no circular use of data) and outside the prior term; once interaction data for those TFs are
fed into the network they enter the model as modelled proteins.

Weight smoothing (weight_smoothing_kin, weight_smoothing_tf; λ in ``[0, 1]``, default 0): per row (a phosphosite in W,
a target gene in the TF matrix), over all edges of the row including zero-weight ones,
w' = (1 − λ) w + λ · (row sum / number of edges). With λ > 0 a row whose weights are all zero gets uniform weights 1/n,
and a row with a negative weight is left unsmoothed (DECISIONS_S6 3d) unless weight_smoothing_signed = "magnitude"
(LK-1: |w| smoothed, each edge keeps its sign); one warning per row. weight_smoothing_estimate fits λ_kin and λ_tf
(the model blends W(λ) = (1 − λ)·W0 + λ·W1 at every evaluation; smooth_networks returns the targets W1).
Every dropped orphan or edge is a warning.

Entry points: `prepare_regulators`, `drop_driven_observations`, `attach_tf_drive` and `run_record`; the steps
`apply_orphan_policy`, `smooth_networks`, `smooth_rows` and `row_targets`.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

POLICIES = ("data_drive",)
FALLBACKS = ("state", "drop")
MEASUREMENTS = ("mrna", "protein", "phospho")
ZERO = 1e-12  # |weight| at or below this counts as no edge (the zero-influence threshold)


def apply_orphan_policy(df_tf, df_kin, df_prot, df_pho, df_rna, *, policy: str = "data_drive", kin_beta_map=None,
                        tf_beta_map=None, measurement: str = "mrna", fallback: str = "state", drive_pho=None,
                        log=None):
    """Apply ``tf_orphan_policy`` to the TF network.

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

    _drop(df_tf[~df_tf["target"].isin(universe)], "target not in the model")
    model = df_tf[df_tf["target"].isin(universe)].copy()
    orphans = sorted(set(model["tf"].unique()) - proteins_with_sites)
    proxy_map, driven, grid, values, fell_back = {}, {}, np.zeros(0), {}, {}

    if policy == "data_drive":
        source = {"mrna": df_rna, "protein": df_prot,
                  "phospho": df_pho if drive_pho is None else drive_pho}[measurement]
        series = {}
        for tf in orphans:
            sub = source[source["protein"] == tf].dropna(subset=["time", "fc"])
            if sub.empty:
                fell_back[tf] = fallback
                log.warning("[TF] orphan TF %s has no %s data to drive it: fallback %s (data_drive_fallback)", tf,
                            measurement, "its own state" if fallback == "state" else "its edges are dropped")
                continue
            series[tf] = sub.groupby("time")["fc"].mean().sort_index()
            driven[tf] = {"measurement": measurement,
                          "psites": sorted(sub["psite"].astype(str).unique()) if measurement == "phospho" else []}
        without = [tf for tf in orphans if tf not in series and fell_back.get(tf) == "drop"]
        _drop(model[model["tf"].isin(without)], f"orphan TF without {measurement} data (tf_orphan_policy data_drive, "
                                                "data_drive_fallback drop)")
        model = model[~model["tf"].isin(without)].copy()
        driven = {tf: v for tf, v in driven.items() if tf in set(model["tf"])}
        if driven:
            grid, values = drive_knots({tf: series[tf] for tf in driven})

    keep = [c for c in model.columns if c in ("tf", "target", "alpha", "sign")]  # sign: tf_sign_source network/none
    model = model[keep].drop_duplicates()
    info = {"policy": policy, "orphans": orphans, "proxy_map": proxy_map, "dropped_edges": dropped, "driven": driven,
            "drive_grid": grid, "drive_values": values, "fallback": fell_back}
    log.info("[TF] tf_orphan_policy %s: %d edges in, %d in the model; %d orphan TFs %s; %d edges dropped", policy,
             len(df_tf), len(model), len(orphans), orphans, len(dropped))
    return model, info


def drive_knots(series: dict):
    """The knots of the data drives: the union of the series' times, each series (mean fc per time) linearly
    interpolated onto it and floored at 1e-6 (``apply_orphan_policy``).

    Args:
        series (dict): TF -> pd.Series of fc indexed by time (sorted).

    Returns:
        tuple: ``(grid, {TF: values})``.
    """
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
        series[tf] = sub.groupby("time")["fc"].mean().sort_index()
    if not series:
        return dict(info)
    grid, values = drive_knots(series)
    return {**info, "drive_grid": grid, "drive_values": values}


SIGNED_MODES = ("exclude", "magnitude")


def row_targets(weights, rows, *, signed: str = "exclude", edge_signs=None):
    """Return the smoothing target u per edge and the row classes (N32; signed smoothing: LK-1).

    Per row (all edges of a site in W, of a target in the TF matrix, zero-weight edges included):

    - all weights zero: u = 1/n (uniform; with edge signs, sign_e/n);
    - a negative weight and ``signed`` "exclude" (legacy): u = w (the row is not smoothed);
    - a negative weight and ``signed`` "magnitude": u_e = s_e·Σ|w|/n, s_e = sign(w_e), or for a zero weight the edge's
      own sign (``edge_signs``, e.g. CollecTRI) else +1; Σ|w| is preserved when no sign flips;
    - otherwise: u = row mean (row sum preserved).

    Weights with ``|w| <= ZERO`` count as zero.

    Args:
        weights (array-like): Edge weights.
        rows (array-like): Row key per edge.
        signed (str): "exclude" or "magnitude".
        edge_signs (array-like | None): Sign per edge (negative values mean −1).

    Returns:
        tuple: (u, classes) with ``classes[row]`` in {"all_zero", "negative_excluded", "negative_signed", "regular"}.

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
            u[k] = es[k] / k.size
        elif bool(np.any(row < 0.0)):
            if signed == "exclude":
                classes[r] = "negative_excluded"
            else:
                classes[r] = "negative_signed"
                s = np.where(np.abs(row) > ZERO, np.sign(row), es[k])
                u[k] = s * (np.abs(row).sum() / k.size)
        else:
            classes[r] = "regular"
            u[k] = row.sum() / k.size
    return u, classes


def smooth_rows(weights, rows, lam: float, *, zero_rows: str, what: str, log=None, signed: str = "exclude",
                edge_signs=None):
    """Return a smoothed copy and stats of edge weights grouped by ``rows``.

    w' = (1 − λ) w + λ u with u from row_targets.
    zero_rows "keep": a row of zeros stays zero; "uniform": it gets u (1/n) when λ > 0 (not blended: the legacy rule).
    A row with a negative weight is left unchanged under ``signed`` "exclude" (DECISIONS_S6 3d) and smoothed on |w|
    under "magnitude". With λ = 0 the weights are returned unchanged.

    Args:
        weights (array-like): Edge weights.
        rows (array-like): Row key per edge.
        lam (float): λ in ``[0, 1]``.
        zero_rows (str): "keep" or "uniform".
        what (str): Label for the log messages.
        log (logging.Logger | None): Logger (default: the module logger).
        signed (str): "exclude" or "magnitude".
        edge_signs (array-like | None): Sign per edge.

    Returns:
        tuple: (np.ndarray, dict): the weights and counts of edges, zero weights before/after, all-zero rows and rows
            with a negative weight.

    Raises:
        ValueError: λ outside ``[0, 1]`` or unknown ``signed``.
    """
    log = log or logger
    if not 0.0 <= float(lam) <= 1.0:
        raise ValueError(f"weight smoothing λ must be in [0, 1], got {lam!r}")
    w = np.array(weights, dtype=np.float64, copy=True)
    rows = np.asarray(rows)
    u, classes = row_targets(w, rows, signed=signed, edge_signs=edge_signs)
    stats = {"edges": int(w.size), "zero_before": int(np.sum(np.abs(w) <= ZERO)),
             "rows_all_zero": sum(c == "all_zero" for c in classes.values()),
             "rows_negative": sum(c.startswith("negative") for c in classes.values()),
             "rows_negative_smoothed": sum(c == "negative_signed" for c in classes.values()), "signed": signed}
    if float(lam) != 0.0:
        for r, cls in classes.items():
            k = np.flatnonzero(rows == r)
            row = w[k]
            if cls == "negative_excluded":
                log.warning("[Weights] %s row %s has a negative weight: left unsmoothed", what, r)
            elif cls == "all_zero":
                if zero_rows == "uniform":
                    log.warning("[Weights] %s row %s has all weights zero: uniform weights", what, r)
                    w[k] = u[k]
            elif cls == "negative_signed":
                log.warning("[Weights] %s row %s has a negative weight: smoothed on |w|, signs kept", what, r)
                w[k] = (1.0 - lam) * row + lam * u[k]
            else:
                w[k] = (1.0 - lam) * row + lam * (row.sum() / k.size)
    stats["zero_after"] = int(np.sum(np.abs(w) <= ZERO))
    log.info("[Weights] %s: %d edges, %d with zero weight before smoothing, %d after (λ = %g)", what, stats["edges"],
             stats["zero_before"], stats["zero_after"], lam)
    return w, stats


def _tf_weights_and_scale(df_tf_model, tf_beta_map):
    """Return (edge weights, the factor f with weight = α·f) of the TF edges (BuildMatrix.tf_edge_weights)."""
    from phoskintime.networkmodel.model.build_matrix import tf_edge_weights

    beta = np.array([float((tf_beta_map or {}).get(t, 1.0)) for t in df_tf_model["tf"]])
    factor = df_tf_model["sign"].to_numpy(float) * np.abs(beta) if "sign" in df_tf_model.columns else beta
    return tf_edge_weights(df_tf_model, tf_beta_map), factor


def smooth_networks(df_kin, df_tf_model, tf_beta_map, *, lambda_kin: float = 0.0, lambda_tf: float = 0.0, log=None,
                    signed: str = "exclude", estimate: bool = False):
    """Return (kinase edges, TF edges, record) with the weights of the model's matrices smoothed.

    Kinase edges: α per (protein, psite) row. TF edges: their weight (BuildMatrix.tf_edge_weights) per target, written
    back as α = smoothed weight / factor, so build_tf_matrix gives the smoothed weight. With λ = 0 the frames are
    returned unchanged (only the zero-weight edges are counted).

    ``estimate`` (weight_smoothing_estimate; λ fitted): the frames are returned UNSMOOTHED and the record carries the
    targets ("targets": kinase-edge α at λ = 1 and TF-edge α at λ = 1, row order of the frames), from which the model
    blends W(λ) = (1 − λ)·W0 + λ·W1 at every evaluation (all-zero rows blended too, unlike the fixed-λ rule).

    Args:
        df_kin (pd.DataFrame): Kinase-site edges (``protein``, ``psite``, optional ``alpha``).
        df_tf_model (pd.DataFrame | None): TF edges of the model.
        tf_beta_map (dict | None): TF -> β.
        lambda_kin (float): λ of the kinase rows.
        lambda_tf (float): λ of the TF rows.
        log (logging.Logger | None): Logger.
        signed (str): "exclude" or "magnitude".
        estimate (bool): Return the targets instead of smoothing.

    Returns:
        tuple: (pd.DataFrame, pd.DataFrame | None, dict).

    Raises:
        ValueError: A TF with β = 0 would need a smoothed weight.
    """
    log = log or logger
    kin = df_kin
    alpha = df_kin["alpha"].to_numpy(float) if "alpha" in df_kin.columns else np.ones(len(df_kin))
    rows = (df_kin["protein"].astype(str) + "|" + df_kin["psite"].astype(str)).to_numpy()
    # DECISIONS_S6 3d: an all-zero site row gets uniform weights when λ_kin > 0, as an all-zero TF row does.
    new, kin_stats = smooth_rows(alpha, rows, 0.0 if estimate else lambda_kin, zero_rows="uniform",
                                 what="kinase-site", log=log, signed=signed)
    if lambda_kin > 0.0 and not estimate:
        kin = df_kin.assign(alpha=new)
    targets = {}
    if estimate:
        targets["kin_alpha"] = row_targets(alpha, rows, signed=signed)[0]
    tf, tf_stats = df_tf_model, {}
    if df_tf_model is not None and not df_tf_model.empty:
        a = df_tf_model["alpha"].to_numpy(float) if "alpha" in df_tf_model.columns else np.ones(len(df_tf_model))
        weight, factor = _tf_weights_and_scale(df_tf_model, tf_beta_map)
        edge_signs = df_tf_model["sign"].to_numpy(float) if "sign" in df_tf_model.columns else None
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
    rec = {"lambda_kin": float(lambda_kin), "lambda_tf": float(lambda_tf), "kin": kin_stats, "tf": tf_stats,
           "signed": signed, "estimate": bool(estimate)}
    if estimate:
        rec["targets"] = targets
    return kin, tf, rec


def prepare_regulators(df_kin, df_tf, df_prot, df_pho, df_rna, *, kin_beta_map=None, tf_beta_map=None,
                       policy: str = "data_drive", measurement: str = "mrna", fallback: str = "state",
                       lambda_kin: float = 0.0, lambda_tf: float = 0.0, drive_pho=None, log=None,
                       signed: str = "exclude", estimate: bool = False, forms=None):
    """Build the model's regulators for a run: (kinase edges, TF edges, Index, info).

    ``forms``: the mechanism file's ``[forms]`` (model.forms) for the Index; None: the run's configured mechanism's.

    Used by the runner and the rebuild.
    info adds "smoothing" (smooth_networks record) to apply_orphan_policy's info. Observations of data-driven TFs are
    NOT removed here: see ``drop_driven_observations``. An empty or missing TF net gives an Index without TF edges.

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
        lambda_kin (float): weight_smoothing_kin.
        lambda_tf (float): weight_smoothing_tf.
        drive_pho (pd.DataFrame | None): Phospho data for driving.
        log (logging.Logger | None): Logger.
        signed (str): weight_smoothing_signed.
        estimate (bool): weight_smoothing_estimate.

    Returns:
        tuple: (pd.DataFrame, pd.DataFrame | None, Index, dict).
    """
    from phoskintime.networkmodel.model.network import Index

    log = log or logger
    if df_tf is None or df_tf.empty:
        df_tf_model = df_tf
        info = {"policy": policy, "orphans": [], "proxy_map": {}, "dropped_edges": [], "driven": {},
                "drive_grid": np.zeros(0), "drive_values": {}, "fallback": {}}
        log.info("[TF] TF net empty; building Index without TF edges.")
    else:
        df_tf_model, info = apply_orphan_policy(df_tf, df_kin, df_prot, df_pho, df_rna, policy=policy,
                                                kin_beta_map=kin_beta_map, tf_beta_map=tf_beta_map,
                                                measurement=measurement, fallback=fallback, drive_pho=drive_pho,
                                                log=log)
    df_kin, df_tf_model, info["smoothing"] = smooth_networks(df_kin, df_tf_model, tf_beta_map, lambda_kin=lambda_kin,
                                                             lambda_tf=lambda_tf, log=log, signed=signed,
                                                             estimate=estimate)
    idx = Index(df_kin, tf_interactions=df_tf_model, kin_beta_map=kin_beta_map, tf_beta_map=tf_beta_map,
                forms=forms)
    return df_kin, df_tf_model, idx, info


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


def run_record(info) -> dict:
    """Return the JSON record of how the run's regulators were built (metadata "regulators").

    Args:
        info (dict): Info from `prepare_regulators`.

    Returns:
        dict: Policy, orphan TFs, proxy map, dropped edges, data-driven TFs, fallbacks and the smoothing record
            (without the targets).
    """
    return {"policy": info["policy"], "orphan_tfs": info["orphans"], "proxy_map": info["proxy_map"],
            "dropped_edges": [list(e) for e in info["dropped_edges"]], "data_driven": info["driven"],
            "data_drive_fallback": info.get("fallback", {}),
            "weight_smoothing": {k: v for k, v in info["smoothing"].items() if k != "targets"}}
