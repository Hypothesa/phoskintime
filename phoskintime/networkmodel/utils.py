"""Normalize input data, transform positive parameters, and compute optimization bounds.

Helpers of the networkmodel fit: input scaling (``process_and_scale_raw_data``, ``normalize_fc_to_t0``), the softplus
transform (``softplus``, ``inv_softplus``), the physical optimizer bounds (``design_rate_bounds``,
``calculate_bio_bounds``), the zero-influence mask (``zero_influence_parameters``, ``apply_zero_influence_mask``), the
data-only profile-likelihood rules (``profile_threshold``, ``n_eff_*``, ``profile_grid_physical``,
``identifiability_from_profile``, ``parameter_status``) and ``get_optimized_sets``. Importing the module runs no
optimization; it depends on ``phoskintime.networkmodel.run.config``.

See Also:
    - [Numba](https://github.com/numba/numba) ([Lam et al. 2015](https://doi.org/10.1145/2833157.2833162)):
      [docs](https://numba.readthedocs.io/en/stable/), [tutorial](https://numba.readthedocs.io/en/stable/user/5minguide.html)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from phoskintime.config.logconf import setup_logger
from phoskintime.networkmodel.run.config import MODEL, RESULTS_DIR

logger = setup_logger(log_dir=RESULTS_DIR)


def _normcols(df):
    """A copy of ``df`` with column labels stripped, lower-cased and spaces replaced by underscores."""
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _base_idx(times, t0):
    """Index (int32) of the entry of ``times`` nearest ``t0``."""
    return np.int32(int(np.argmin(np.abs(times - float(t0)))))


def _find_col(df, cands):
    """The first of ``cands`` that is a column of ``df``, or None."""
    for c in cands:
        if c in df.columns:
            return c
    return None


def normcols(df):
    """Normalize column labels.

    Args:
        df (pd.DataFrame): The table.

    Returns:
        pd.DataFrame: A copy with labels stripped, lower-cased and spaces replaced by underscores.
    """
    return _normcols(df)


def find_col(df, cands):
    """Find the first matching column name.

    Args:
        df (pd.DataFrame): The table.
        cands (Iterable[str]): Candidate column names, in order of preference.

    Returns:
        str | None: The first candidate that is a column of ``df``, or None.
    """
    return _find_col(df, cands)


def normalize_fc_to_t0(df):
    """Normalize fold-change values to the value at time 0.

    Each series (protein, or (protein, psite) when the table has a psite column) is divided by its fc at time exactly
    0.0 (the last such row when duplicated). Rows with a non-numeric time or fc, and rows of series without a finite,
    non-zero value at time 0, are dropped.

    Args:
        df (pd.DataFrame): Tidy table with columns protein, time, fc and optionally psite.

    Returns:
        pd.DataFrame: The normalized table.
    """
    df = df.copy()

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["fc"] = pd.to_numeric(df["fc"], errors="coerce")
    df = df.dropna(subset=["time", "fc"])

    has_psite = "psite" in df.columns
    if has_psite:
        df["psite"] = (
            df["psite"]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace({"nan": "", "NaN": ""})
        )

    # a replicate is a series of its own (study inputs): divided by its own t = 0 value
    keys = ["protein"] + (["psite"] if has_psite else []) + (["replicate"] if "replicate" in df.columns else [])

    t0 = (
        df.loc[df["time"].eq(0.0), keys + ["fc"]]
        .drop_duplicates(subset=keys, keep="last")
        .set_index(keys)["fc"]
    )

    def _norm_row(r):
        """fc of row ``r`` divided by its series' fc at time 0 (NaN without a finite non-zero base)."""
        k = (r["protein"], r["psite"]) if has_psite else r["protein"]
        base = t0.get(k, np.nan)
        if not np.isfinite(base) or base == 0.0:
            return np.nan
        return r["fc"] / base

    df["fc"] = df.apply(_norm_row, axis=1)
    return df.dropna(subset=["fc"])


def process_and_scale_raw_data(df, time_points, id_cols, scale_method='fc_start', epsilon=1e-3, report=None, *,
                                time_unit='min', positional_ok=False, what='input', path=None, header=None):
    """Convert wide raw data into scaled tidy time-series data.

    The time columns are named by their time (KNOWN_ISSUES N37; ``phoskintime.networkmodel.data.time_columns``): each
    header, in ``time_unit``, is matched to its point of ``time_points`` (minutes), and the value's time is that grid
    point. Columns x1, x2, ... (by position) raise ``InputError`` naming the conversion command, unless
    ``positional_ok`` (the rebuild of a run made with v0.7.2 or earlier). The values are scaled per row and melted to one row
    per value, in the order of the grid. Scale methods: "raw"/"none" (unchanged); "fc_start" (divided by the value at the first
    time; series with a zero, near-zero or non-finite first value are skipped and counted, N7); "robust_fc" (divided by
    the first value + ``epsilon``); "max_scale", "mean_scale", "l2_norm" (divided by the row's maximum, mean or L2 norm,
    ``epsilon`` where that is 0). Rows with a missing value or time are dropped; protein identifiers are upper-cased
    and stripped, psite stripped.

    Args:
        df (pd.DataFrame): Wide table with ``id_cols`` and one column per time, named by the time.
        time_points (array-like): The time grid, minutes.
        id_cols (list[str]): Identifier columns kept (those present in ``df``).
        scale_method (str): One of the methods above.
        epsilon (float): Offset or replacement for a zero denominator (see above).
        report (dict | None): For "fc_start", filled with the scale method, baseline time and series counts.
        time_unit (str): Unit of the headers: "min" (default), "h" or "s".
        positional_ok (bool): Accept x1, x2, ... mapped by position.
        what (str): The file's name in messages.
        path: The file, for messages.
        header (Sequence[str] | None): The file's header line as written (repeated time headers are an error).

    Returns:
        pd.DataFrame: Columns ``id_cols`` (present ones), time, fc. An empty frame with these columns for an empty
        input, and an empty frame without columns when there are no time columns.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=id_cols + ['time', 'fc'])

    # --- A. The time columns, matched to the grid (N37) ---
    from phoskintime.networkmodel.data.time_columns import time_columns

    t_map = time_columns(list(df.columns), time_points, time_unit=time_unit, what=what, path=path,
                         scale_method=scale_method, positional_ok=positional_ok, header=header)
    x_cols = list(t_map)

    if not x_cols:
        logger.warning("No time columns found. Returning empty.")
        return pd.DataFrame()

    # --- B. Scale Data (Non-Negative Matrix Operations) ---
    df_work = df.copy()

    # Ensure numeric
    for c in x_cols:
        df_work[c] = pd.to_numeric(df_work[c], errors='coerce')

    # 0. Raw / None (Just formatting)
    if scale_method in ['raw', 'none']:
        pass  # Do nothing to values

    # 1. Standard Fold-Change (x / x0): divide by the series' own value at the baseline time (the first time
    #    point of this grid; phoskintime.networkmodel.data.baselines.BASELINE_TIMES). Zero, near-zero or non-finite baselines are
    #    never divided by: those series are skipped and counted (N7).
    elif scale_method == 'fc_start':
        from phoskintime.networkmodel.data.baselines import DATA_BASELINE_NEAR_ZERO

        start_vals = df_work[x_cols[0]]
        bad = ~np.isfinite(start_vals.to_numpy(dtype=float)) | (np.abs(start_vals.to_numpy(dtype=float))
                                                                 < DATA_BASELINE_NEAR_ZERO)
        n_bad = int(bad.sum())
        if n_bad:
            logger.warning(f"[Scaled] fc_start: {n_bad} of {len(df_work)} series have a zero, near-zero or missing "
                           f"baseline at t={t_map[x_cols[0]]} and are skipped (N7).")
        df_work = df_work.loc[~bad].copy()
        start_vals = start_vals.loc[~bad]
        df_work[x_cols] = df_work[x_cols].div(start_vals, axis=0)
        if report is not None:
            report.update({"scale_method": "fc_start", "baseline_time": float(t_map[x_cols[0]]),
                           "series_total": int(len(bad)), "skipped_series": n_bad})

    # 2. Robust Fold-Change
    elif scale_method == 'robust_fc':
        baseline = df_work[x_cols[0]] + epsilon
        df_work[x_cols] = df_work[x_cols].div(baseline, axis=0)

    # 3. Max Scaling (Peak Normalization)
    elif scale_method == 'max_scale':
        peaks = df_work[x_cols].max(axis=1).replace(0, epsilon)
        df_work[x_cols] = df_work[x_cols].div(peaks, axis=0)

    # 4. Mean Scaling
    elif scale_method == 'mean_scale':
        means = df_work[x_cols].mean(axis=1).replace(0, epsilon)
        df_work[x_cols] = df_work[x_cols].div(means, axis=0)

    # 5. L2 Norm Scaling
    elif scale_method == 'l2_norm':
        l2 = np.sqrt(np.square(df_work[x_cols]).sum(axis=1)).replace(0, epsilon)
        df_work[x_cols] = df_work[x_cols].div(l2, axis=0)

    # --- C. Melt to Tidy Format ---
    valid_ids = [c for c in id_cols if c in df_work.columns]

    melted = df_work[valid_ids + x_cols].melt(
        id_vars=valid_ids,
        value_vars=x_cols,
        var_name="xcol",
        value_name="fc"
    )

    melted["time"] = melted["xcol"].map(t_map)
    melted = melted.dropna(subset=["fc", "time"])

    # Text normalization
    if "protein" in melted.columns:
        melted["protein"] = melted["protein"].astype(str).str.strip().str.upper()
    if "psite" in melted.columns:
        melted["psite"] = melted["psite"].fillna("").astype(str).str.strip()

    logger.info(f"[Scaled] Processed {len(melted)} rows with {len(valid_ids)} IDs and {len(x_cols)} time points.")
    logger.info(f"[Scaled] Scaling method: {scale_method}")

    return melted[valid_ids + ["time", "fc"]]


@njit(cache=True, nogil=True)
def softplus(x):
    """Apply a numerically stable softplus transform.

    log1p(exp(x)) elementwise; x itself where x > 20. Compiled with numba.

    Args:
        x (np.ndarray): 1-D array of raw values.

    Returns:
        np.ndarray: The physical values.
    """
    out = np.empty_like(x)
    for i in range(x.size):
        xi = x[i]
        if xi > 20.0:
            out[i] = xi
        else:
            out[i] = np.log1p(np.exp(xi))
    return out


@njit(cache=True, nogil=True)
def inv_softplus(y):
    """Apply the inverse softplus transform.

    log(expm1(y)) elementwise, with y floored at 1e-12. Compiled with numba.

    Args:
        y (np.ndarray): 1-D array of physical (positive) values.

    Returns:
        np.ndarray: The raw values.
    """
    out = np.empty_like(y)
    for i in range(y.size):
        yi = y[i]
        if yi < 1e-12:
            yi = 1e-12
        out[i] = np.log(np.expm1(yi))
    return out


# Pre-merge item 3: model-specific c_k upper limits, each with its reason. Empty: one rule for all models
# (clip(0.1 / var(Kmat), 5, 15)). Entry format: MODEL id -> {"max": float, "reason": str}.
CK_MODEL_LIMITS: dict = {}

# N22 (P3 decision 1): the first-order rate constants (unit 1/min) and the observation grid that resolves each.
#   B_i  mRNA degradation                      -> RNA grid
#   D_i  protein degradation                   -> protein grid
#   E_i  dephosphorylation (site -> unphospho) -> phospho grid
#   Dp_i extra decay of a phosphorylated state -> phospho grid
#   c_k  phosphorylation rate per unit kinase drive (K(0) = 1 since N7) -> phospho grid (lower bound only; the
#        upper bound is the c_k rule below, decision 3)
# Not rates of this kind: A_i (zero-order mRNA synthesis, FC/min), C_i (translation, coupled to R; decision 2),
# tf_scale (dimensionless gain).
DESIGN_RATE_GRIDS = {"B_i": "rna", "D_i": "protein", "E_i": "phospho", "Dp_i": "phospho", "c_k": "phospho"}
# delta: the smallest change the data resolve, as a fraction. Owner rule: the median relative SD across replicates if
# replicate data exist; the networkmodel inputs carry no replicates, so delta = 0.1 is an ASSUMPTION.
DESIGN_DELTA_ASSUMED = 0.1


def design_rate_bounds(time_points=None, delta=None):
    """Sampling-design bounds for first-order rate constants (N22, P3 decision 1).

    A rate k is resolvable if its process completes at least delta of its course over the observed span T
    (k >= -ln(1 - delta) / T) and at most 1 - delta within the shortest sampling interval dt_min
    (k <= -ln(delta) / dt_min). T = max(t) - min(t) and dt_min = min(diff(t)) of the configured observation grid of
    the modality that sees the rate (DESIGN_RATE_GRIDS).

    Args:
        time_points: dict with "protein", "rna", "phospho" grids (minutes); default: phoskintime.networkmodel.run.config grids.
        delta: resolution fraction; default DESIGN_DELTA_ASSUMED (assumption: no replicate data).

    Returns:
        dict with delta, delta_source, per-grid T/dt_min/k_min/k_max and per-group bounds and half-lives (minutes).
    """
    if time_points is None:
        from phoskintime.networkmodel.run.config import TIME_POINTS_PHOSPHO, TIME_POINTS_PROTEIN, TIME_POINTS_RNA

        time_points = {"protein": TIME_POINTS_PROTEIN, "rna": TIME_POINTS_RNA, "phospho": TIME_POINTS_PHOSPHO}
    if delta is None:
        delta, source = DESIGN_DELTA_ASSUMED, "assumption: no replicate data in the networkmodel inputs"
    else:
        source = "given"
    delta = float(delta)
    if not 0.0 < delta < 0.5:
        raise ValueError(f"design delta must lie in (0, 0.5), got {delta}")
    grids = {}
    for name in ("protein", "rna", "phospho"):
        t = np.unique(np.asarray(time_points[name], dtype=float))
        if t.size < 2:
            raise ValueError(f"time grid {name!r} needs at least two distinct points for the design bounds")
        T, dt = float(t.max() - t.min()), float(np.min(np.diff(t)))
        grids[name] = {"T_min": T, "dt_min_min": dt, "k_min": float(-np.log1p(-delta) / T),
                       "k_max": float(-np.log(delta) / dt)}
    groups = {}
    for g, grid in DESIGN_RATE_GRIDS.items():
        k_lo, k_hi = grids[grid]["k_min"], grids[grid]["k_max"]
        groups[g] = {"grid": grid, "k_min": k_lo, "k_max": k_hi, "half_life_max_min": float(np.log(2) / k_lo),
                     "half_life_min_min": float(np.log(2) / k_hi)}
    return {"delta": delta, "delta_source": source, "grids": grids, "groups": groups,
            "formula": "k_min = -ln(1-delta)/T, k_max = -ln(delta)/dt_min"}


def calculate_bio_bounds(idx, df_prot, df_rna, tf_mat, kin_in, *, time_points=None, delta=None):
    """Calculate the optimizer bounds (physical) of every parameter group.

    Rate constants (DESIGN_RATE_GRIDS) take the sampling-design bounds of design_rate_bounds (N22).

    Args:
        idx: network index (idx.N).
        df_prot: protein data (column fc) of the model proteins.
        df_rna: RNA data (column fc) of the model proteins.
        tf_mat: TF matrix (sparse).
        kin_in: kinase drive (Kmat).
        time_points: observation grids for the design bounds (default: phoskintime.networkmodel.run.config).
        delta: design resolution fraction (default: DESIGN_DELTA_ASSUMED).

    Returns:
        dict group -> (min, max), physical.
    """
    _design_info = design_rate_bounds(time_points, delta)
    design = _design_info["groups"]
    logger.info("=" * 60)
    logger.info("[Bounds] CALCULATION: Performing Topological & Kinetic Analysis")

    # 1. DATA RANGE (fold changes of the model proteins), widened by s = 1.5 on each side; always contains 1.
    # Empty modality: range [1/5, 5] (former fallback of 5.0).
    s_buf = 1.5

    def _fc_range(df):
        if df is None or df.empty:
            return 1.0 / 5.0, 5.0
        fc = np.asarray(df["fc"], dtype=float)
        fc = fc[np.isfinite(fc) & (fc > 0)]
        if fc.size == 0:
            return 1.0 / 5.0, 5.0
        return min(1.0, float(fc.min())) / s_buf, max(1.0, float(fc.max())) * s_buf

    r_lo, r_hi = _fc_range(df_rna)
    p_lo, p_hi = _fc_range(df_prot)

    # 2./3. Rates B_i, D_i: sampling design. A_i and C_i are set after the model adjustments (below), because their
    # coupling uses the final tf_scale and Dp_i bounds (pre-merge item 2).
    b_min, b_max = design["B_i"]["k_min"], design["B_i"]["k_max"]
    d_min, d_max = design["D_i"]["k_min"], design["D_i"]["k_max"]

    # 4. TOPOLOGICAL SENSITIVITY (tf_scale; E_i is a rate since N22)
    # For large networks (200+ nodes), additive inputs can be huge.
    n_edges = tf_mat.nnz
    avg_density = n_edges / max(1, idx.N)

    if avg_density < 2.0:
        # Sparse (Sub-network): Allow higher gain
        tf_scale_min, tf_scale_max = 0.5, 5.0
    else:
        # Dense (Global): Clamp gain hard to prevent feedback explosions
        tf_scale_min, tf_scale_max = 0.1, 2.5  # Reduced from 10.0

    # 5. SIGNALING VELOCITY (c_k, Dp_i)
    # Phospho is working well, keep these bounds wide to maintain signal fit.
    dp_min, dp_max = design["Dp_i"]["k_min"], design["Dp_i"]["k_max"]  # sampling design (N22)

    # c_k upper bound: continuous rule clip(0.1 / var(Kmat), 5, 15) (N25/N23, P3 decision 3). It replaces the step
    # 15 if var < 0.02 else 5, which jumped at the threshold (N7 moved the ABL2 data across it); the end points and
    # the threshold value (0.1 / 0.02 = 5) are kept. Flatter drives allow a larger gain.
    kin_variance = float(np.var(kin_in.Kmat))
    ck_max = 15.0 if kin_variance <= 0.0 else float(np.clip(0.1 / kin_variance, 5.0, 15.0))

    bounds_dict = {
        "c_k": (design["c_k"]["k_min"], ck_max),  # lower: sampling design (N22)
        "A_i": (np.nan, np.nan),  # set below (coupled)
        "B_i": (b_min, b_max),
        "C_i": (np.nan, np.nan),  # set below (coupled)
        "D_i": (d_min, d_max),
        "Dp_i": (dp_min, dp_max),
        "E_i": (design["E_i"]["k_min"], design["E_i"]["k_max"]),  # sampling design (N22)
        "tf_scale": (tf_scale_min, tf_scale_max)
    }

    # c_k upper bound: one rule for every model (pre-merge item 3). A model gets its own limit only as an entry of
    # CK_MODEL_LIMITS, with the reason; the former undocumented overrides (sequential max(3, 0.75 hi), combinatorial
    # min(2.5, hi), saturating min(10, 1.5 hi)) are removed.
    if MODEL in CK_MODEL_LIMITS:
        ck_lo, ck_hi = bounds_dict["c_k"]
        bounds_dict["c_k"] = (ck_lo, min(ck_hi, CK_MODEL_LIMITS[MODEL]["max"]))
        logger.info("[Bounds] c_k upper limited to %g for MODEL %d: %s", CK_MODEL_LIMITS[MODEL]["max"], MODEL,
                    CK_MODEL_LIMITS[MODEL]["reason"])

    # tf_scale: one rule for every model (DECISIONS_C1 item 5). The former saturating-model override
    # (max(tf_hi, 6) / max(tf_hi, 10), added in 1f48b59 as "bounded forward flux allows more ... TF scale") is removed:
    # saturation acts on translation (C R/(1+R)), not on the TF modulation of mRNA synthesis, so it gives no reason
    # for a larger TF gain; through tf_max it also widened the A_i box (x11 instead of x6).

    # A_i, C_i coupled to the rate bounds and the data range (N22 decision 2; pre-merge item 2).
    # mRNA: R_ss = A f / B, f the TF modulation of backend._synth: u = u_raw/(1+|u_raw|) in (-1, 1); activation
    # f = 1 + tf u/(1+u) in [1, 1 + tf/2), repression f = 1/(1 + tf |u|) in (1/(1 + tf), 1]. With tf_max the final
    # tf_scale upper bound and any TF edge: A_i = [B_min R_lo / (1 + tf_max/2), B_max R_hi (1 + tf_max)]; without TF
    # edges f = 1 and A_i = [B_min R_lo, B_max R_hi].
    tf_max = float(bounds_dict["tf_scale"][1])
    f_hi, f_lo = (1.0 + tf_max / 2.0, 1.0 / (1.0 + tf_max)) if tf_mat.nnz > 0 else (1.0, 1.0)
    bounds_dict["A_i"] = (b_min * r_lo / f_hi, b_max * r_hi / f_lo)
    # Protein: the observable is the total T over all states; dT/dt = trans - D T - sum_j Dp_j x_j. E_i moves a
    # site back to the unphosphorylated pool inside T, so it has no net term in T (it is not an outflux of the
    # observable). T_ss = trans / (D + Dp_eff), 0 <= Dp_eff <= kappa Dp_max: kappa = 1 for models 0, 1, 4 (one Dp per
    # state, the states sum to T), kappa = max sites per protein for model 2 (a state decays D + sum of its Dp).
    # C_i = [D_min P_lo / R_hi, (D_max + kappa Dp_max) P_hi / R_lo]; saturating model (translation C R/(1+R)): the
    # same times (1 + R_hi) and (1 + R_lo).
    dp_hi = float(bounds_dict["Dp_i"][1])
    if MODEL == 2 and getattr(idx, "n_sites", None) is None:  # review m1: no silent kappa = 1
        raise ValueError("calculate_bio_bounds: the combinatorial model (MODEL 2) needs idx.n_sites for the C_i bound.")
    kappa = max([int(x) for x in idx.n_sites] + [1]) if MODEL == 2 else 1
    c_min, c_max = d_min * p_lo / r_hi, (d_max + kappa * dp_hi) * p_hi / r_lo
    if MODEL == 4:
        c_min, c_max = c_min * (1.0 + r_hi), c_max * (1.0 + r_lo)
    bounds_dict["C_i"] = (c_min, c_max)

    # Log the final bounds of all eight groups (after model-specific adjustments) (N2).
    logger.info("-" * 60)
    logger.info(f"{'Param':<10} | {'Min':<10} | {'Max':<10}")
    logger.info("-" * 60)
    for name in ("A_i", "B_i", "C_i", "D_i", "E_i", "c_k", "tf_scale", "Dp_i"):
        lo, hi = bounds_dict[name]
        logger.info(f"{name:<10} | {lo:<10.4g} | {hi:<10.4g}")
    logger.info("[Bounds] Rate constants (1/min) from the sampling design (N22): delta=%g (%s); %s",
                _design_info["delta"], _design_info["delta_source"], _design_info["formula"])
    for name, g in design.items():
        logger.info("[Bounds]   %-5s grid=%-7s k=[%.4g, %.4g] half-life=[%.4g, %.4g] min", name, g["grid"],
                    g["k_min"], g["k_max"], g["half_life_min_min"], g["half_life_max_min"])
    logger.info("=" * 60)

    return bounds_dict



def mechanism_bounds(mech, idx, df_prot, df_rna, tf_mat, kin_in, *, time_points=None, delta=None, log=None,
                     check: bool = True):
    """The physical bounds of every parameter group from the mechanism file's ``[[parameters]]`` rules (mechanism v2,
    step 3; ``phoskintime.networkmodel.model.bound_rules``).

    With ``check`` (the default), the result is compared with v0.7.1's `calculate_bio_bounds` on the same inputs and
    every difference is logged as a warning and recorded (``record["check"]``): the built-in rules reproduce it exactly
    (``tests/test_bound_rules.py``), so a difference means a file with other rules -- or a case the parity tests did
    not cover, which the owner checks on the real inputs (B4–B7) before `calculate_bio_bounds` is removed.

    Args:
        mech: The run's Mechanism (``model.mechanism``).
        idx, df_prot, df_rna, tf_mat, kin_in, time_points, delta: As `calculate_bio_bounds`.
        log: Logger (default: this module's).
        check (bool): Compare with `calculate_bio_bounds`.

    Returns:
        (dict, dict): group -> (lower, upper), and the record (``groups``: per group the rule texts and values;
        ``mechanism``: the file; ``check``: ``{"reference": "calculate_bio_bounds", "differences": {...}}``).
    """
    from phoskintime.networkmodel.model import bound_rules as br
    from phoskintime.networkmodel.model.mechanism import bound_rules_of

    log = log or logger
    rules = bound_rules_of(mech, log=log)
    q = br.quantities(idx, tf_mat=tf_mat, kin_in=kin_in, df_prot=df_prot, df_rna=df_rna, time_points=time_points,
                      delta=delta)
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    try:
        bounds, groups = br.evaluate(rules, q)
    except br.BoundRuleError:
        # a group without a parameter in this network (no kinase: no c_k; a study without a network, phoskintime.study)
        # has no bounds; its rule may not evaluate (var() of no kinase drive). Only then are the rules evaluated
        # without those groups, so a run whose rules evaluate keeps exactly its bounds.
        empty = {g.id for g in ParameterTable.of(mech).groups if not ParameterTable.entities(g, idx)}
        if not empty & set(rules):
            raise
        log.info("[Bounds] groups without a parameter in this network, no bounds: %s", sorted(empty & set(rules)))
        bounds, groups = br.evaluate({k: v for k, v in rules.items() if k not in empty}, q)

    # a group of the basal rate (where = "no_kinase", N32) without a flagged site has no parameter: no bounds either,
    # so a network without such a site records exactly what it did before the group existed
    for g in ParameterTable.of(mech).groups:
        if getattr(g, "where", "") == "no_kinase" and not ParameterTable.entities(g, idx):
            bounds.pop(g.id, None)
            groups.pop(g.id, None)
    from phoskintime.networkmodel.model import edges as _edges

    for es in _edges.estimated(mech):  # λ option 4: the boxes the [[edges]] entry declares (fit.dirichlet)
        d = es.dirichlet
        bounds[es.weight_group] = (float(d.weight_bounds[0]), float(d.weight_bounds[1]))
        bounds[es.kappa_group] = (float(d.kappa_lower), float(d.kappa_upper))
        for gid in (es.weight_group, es.kappa_group):
            groups[gid] = {"lower": bounds[gid][0], "upper": bounds[gid][1], "data": "no data",
                           "lower_rule": f"[[edges]] {es.id}", "upper_rule": f"[[edges]] {es.id}",
                           "doc": f"λ option 4 on {es.id}"}
    from phoskintime.networkmodel.model.mechanism import MODELS_DIR

    def shown(path):  # a built-in file relative to the code root: no absolute path of this machine in a run
        try:
            return Path(path).resolve().relative_to(MODELS_DIR.resolve().parent).as_posix()
        except ValueError:
            return str(path)

    record = {"mechanism": {"path": shown(mech.path), "sha256": mech.sha256,
                            "rules_from": shown(mech.path) if mech.bounds else f"built-in {mech.family} file",
                            **({"skeleton": dict(mech.skeleton)} if getattr(mech, "skeleton", None) else {})},
              "groups": groups}
    if check:
        ref = calculate_bio_bounds(idx, df_prot, df_rna, tf_mat, kin_in, time_points=time_points, delta=delta)
        diff = {g: {"file": list(bounds[g]), "calculate_bio_bounds": [float(ref[g][0]), float(ref[g][1])]}
                for g in bounds if g in ref and (bounds[g][0] != float(ref[g][0]) or bounds[g][1] != float(ref[g][1]))}
        record["check"] = {"reference": "utils.calculate_bio_bounds", "differences": diff}
        for g, d in diff.items():
            log.warning("[Bounds] %s: the mechanism file's rule gives %s, v0.7.1's calculate_bio_bounds %s.",
                        g, d["file"], d["calculate_bio_bounds"])
        if not diff:
            log.info("[Bounds] The mechanism file's bound rules equal calculate_bio_bounds for every group.")
    return bounds, record

# N24 (P3 decision 4): an edge weight counts as absent if |W| <= ZERO_INFLUENCE_THRESHOLD * max(1, max |W|).
ZERO_INFLUENCE_THRESHOLD = 1e-12
ZERO_INFLUENCE_LABEL = "not identifiable: no data influence"
# DECISIONS_S6 3e: appended when the missing influence comes from near-zero KinOpt weights (vertex solutions, N32)
WEIGHT_SET_NOTE = "set by the KinOpt weight (N32)"


def zero_influence_parameters(idx, W_global, tf_mat, threshold=ZERO_INFLUENCE_THRESHOLD, edge_kinases=None):
    """Detect parameters without data influence at network construction (N24, P3 decision 4).

    ``c_k[k]`` enters the model only through S = W @ (c_k * K) and, when kinase k drives a model protein (driver map:
    the protein itself), through that protein's TF output. It has no data influence if every
    edge of k is absent (|W| <= threshold * max(1, max |W|)) and no protein it drives has a TF edge.
    A site whose edges are all absent has no kinase inflow (KinOpt alpha = 0); it is reported, not masked: its Dp_i
    still sets the decay of the site's initial value.

    ``edge_kinases``: the kinases with at least one edge in the model's kinase network; a zero-influence c_k among
    them has edges whose KinOpt weights are all ~0, so its label says so (c_k_weight_set; DECISIONS_S6 3e, N32).

    Args:
        idx (Index): The network index (proteins, sites, kinases and their positions).
        W_global: Kinase-site weight matrix (sites x kinases; dense or scipy sparse).
        tf_mat: TF weight matrix (targets x TF proteins; dense or scipy sparse).
        threshold (float): Relative size below which an edge counts as absent (default ZERO_INFLUENCE_THRESHOLD).
        edge_kinases: Kinases with at least one edge in the model's kinase network, or None.

    Returns:
        dict: threshold, c_k (kinase names, in idx.kinases order), c_k_weight_set, E_i, sites_without_kinase_inflow
        (protein_site names).
    """
    W = W_global.toarray() if hasattr(W_global, "toarray") else np.asarray(W_global, dtype=float)
    W = np.abs(np.asarray(W, dtype=float))
    tol = float(threshold) * max(1.0, float(W.max()) if W.size else 0.0)
    present = W > tol
    TF = tf_mat.toarray() if hasattr(tf_mat, "toarray") else np.asarray(tf_mat, dtype=float)
    tf_out = np.abs(np.asarray(TF, dtype=float)).sum(axis=0) > 0  # column i: protein i regulates someone
    drives_tf = np.zeros(len(idx.kinases), dtype=bool)
    drivers = {}
    for k_name in idx.kinases:
        if k_name in idx.p2i:
            drivers[idx.p2i[k_name]] = idx.k2i[k_name]
    for p_i, k_i in drivers.items():
        if p_i < tf_out.size and tf_out[p_i]:
            drives_tf[k_i] = True
    has_edge = present.any(axis=0) if present.size else np.zeros(len(idx.kinases), dtype=bool)
    ck = [k for j, k in enumerate(idx.kinases) if not has_edge[j] and not drives_tf[j]]
    site_names = [f"{p}_{s}" for p, sites in zip(idx.proteins, idx.sites) for s in sites]
    inflow = present.any(axis=1) if present.size else np.zeros(len(site_names), dtype=bool)
    no_inflow = [n for n, ok in zip(site_names, inflow) if not ok]
    # E_i of a protein without phosphosites: E_i acts only on site states (every model), so its data gradient is 0.
    n_sites = getattr(idx, "n_sites", None)
    e_i = [] if n_sites is None else [p for p, ns in zip(idx.proteins, n_sites) if int(ns) == 0]
    weight_set = [k for k in ck if edge_kinases is not None and k in set(edge_kinases)]
    return {"threshold": float(threshold), "c_k": ck, "c_k_weight_set": weight_set, "E_i": e_i,
            "sites_without_kinase_inflow": no_inflow}


def apply_zero_influence_mask(zero_influence, idx, slices, theta0, xl, xu):
    """Fix the zero-influence c_k and E_i at their start values (lower = upper = theta0; N24, P3 decision 4).

    Args:
        zero_influence (dict): The result of `zero_influence_parameters` (plus ``data_driven``: proteins whose own
            states are replaced by data, N31).
        idx (Index): The network index.
        slices (dict): Parameter group -> slice of theta.
        theta0 (array): Start values (raw coordinates).
        xl (array): Lower bounds (raw coordinates).
        xu (array): Upper bounds (raw coordinates).

    Returns:
        (xl, xu, mask, names): new bound arrays (inputs untouched), the boolean mask over theta and parameter names.
    """
    xl, xu = np.array(xl, dtype=float, copy=True), np.array(xu, dtype=float, copy=True)
    mask = np.zeros(np.asarray(theta0).shape[0], dtype=bool)
    names = []
    # the groups by tag (model.params.Layout): a protein's own rates (A..E of the presets), the kinase gain (c_k),
    # the dephosphorylation rate (E_i); a plain dict (an older caller) by v0.7.x's names. A group θ lacks is skipped.
    if getattr(slices, "groups", None):
        own_rates = [g for g in slices.tagged("rate") if slices.groups[g].per == "protein"]
        gain, dephos = slices.one("kinase_gain"), slices.one("dephosphorylation")
    else:
        own_rates = [g for g in ("A_i", "B_i", "C_i", "D_i", "E_i") if g in slices]
        gain = "c_k" if "c_k" in slices else None
        dephos = "E_i" if "E_i" in slices else None
    for p_name in zero_influence.get("data_driven", []):  # N31: a data-driven TF's own states influence nothing
        i = list(idx.proteins).index(p_name)
        for group in own_rates:
            j = slices[group].start + i
            if not mask[j]:
                mask[j] = True
                names.append(f"{group}[{p_name}]")
    zero_influence = {**zero_influence,
                      "E_i": [p for p in zero_influence.get("E_i", []) if p not in zero_influence.get("data_driven", [])]}
    if gain is not None:
        sl = slices[gain]
        for k_name in zero_influence["c_k"]:
            j = sl.start + idx.k2i[k_name]
            mask[j] = True
            names.append(f"{gain}[{k_name}]")
    if dephos is not None:
        for p_name in zero_influence.get("E_i", []):
            j = slices[dephos].start + list(idx.proteins).index(p_name)
            mask[j] = True
            names.append(f"{dephos}[{p_name}]")
    xl[mask] = np.asarray(theta0, dtype=float)[mask]
    xu[mask] = np.asarray(theta0, dtype=float)[mask]
    return xl, xu, mask, names


# N22 (P3 decision 5): a value within this relative distance (physical) of a bound is not a point estimate.
BOUND_PROXIMITY_REL = 0.01


def _fmt_half_life(minutes):
    """Half-life in readable units: seconds below 2 min, minutes below 2 h, hours otherwise."""
    if minutes < 2.0:
        return f"{minutes * 60.0:.1f} s"
    if minutes < 120.0:
        return f"{minutes:.1f} min"
    return f"{minutes / 60.0:.1f} h"


# Pre-merge item 5 / DECISIONS_C1 items 1-2: identifiability labels from data-only profile likelihoods.
PROFILE_CHI2_95 = 3.841458820694124  # chi-square quantile, 1 degree of freedom, 0.95
IDENTIFIABILITY_LABELS = ("estimate (two-sided)", "upper limit only", "lower limit only", "not identifiable (flat)",
                          "upper limit only (lower side not assessed)", "lower limit only (upper side not assessed)")
NOT_ASSESSED = "not assessed"
PROFILE_RULE = (
    "data-only profiles (prior off for the reference and every refit; reference = data-only refit from theta-hat); "
    "threshold = chi2(1, 0.95) x f_ref / n_eff, Gaussian approximation with one variance estimated from the data "
    "residuals; the objective sum_m lambda_m MSE_m implies a residual variance sigma^2 x n_m / lambda_m for "
    "modality m (n_m its residual count), so sigma^2-hat = f_ref / n_eff with n_eff the number of residuals "
    "(baseline rows with residual 0 by construction excluded); approximate; no proper likelihood yet (N6)")


PROFILE_RULE_LIKELIHOOD = (
    "data-only profiles of the -log likelihood (observation_model log_fc_gaussian, LK-1; sigma_m profiled at every "
    "point; prior off for the reference and every refit); exact likelihood-ratio threshold chi2(1, 0.95) / 2 = 1.9207 "
    "nats; with n_eff_rule 'autocorrelation' multiplied by n / n_eff (residuals correlated in time, e.g. GP-smoothed "
    "MS means, N36: n_eff from the lag-1 autocorrelation of the residuals at the reference)")


def profile_threshold(f_ref, n_eff, *, observation_model: str = "linear_fc_mse", inflation: float = 1.0):
    """Profile threshold on the data-only objective.

    observation_model "linear_fc_mse" (DECISIONS_C1 item 1): chi2(1, 0.95) x f_ref / n_eff, a Gaussian approximation
    (PROFILE_RULE); with n_eff_rule "autocorrelation" ``n_eff`` is the autocorrelation-adjusted count.
    "log_fc_gaussian" (LK-1): the exact likelihood-ratio threshold chi2(1, 0.95)/2 nats, times ``inflation`` = n / n_eff
    under n_eff_rule "autocorrelation" (1 otherwise). NaN propagates.

    Args:
        f_ref (float): Data-only reference objective (the data-only optimum).
        n_eff (float): Effective number of residuals (used by "linear_fc_mse").
        observation_model (str): "linear_fc_mse" or "log_fc_gaussian".
        inflation (float): n / n_eff under n_eff_rule "autocorrelation" (used by "log_fc_gaussian").

    Returns:
        float: The threshold on the data-only objective (NaN for a non-finite ``f_ref``).
    """
    f_ref = float(f_ref)
    if not np.isfinite(f_ref):
        return float("nan")
    from phoskintime.networkmodel.fit.noise import is_likelihood

    if is_likelihood(observation_model):  # log_fc_gaussian or likelihood: a −log likelihood in nats
        return 0.5 * PROFILE_CHI2_95 * float(inflation)
    return PROFILE_CHI2_95 * max(f_ref, 0.0) / max(float(n_eff), 1.0)


def lag1_autocorrelation(series) -> float:
    """Pooled lag-1 autocorrelation of residual series (each a 1-D array in time order):
    ρ = Σ_s Σ_t e_t e_(t+1) / Σ_s Σ_t e_t² (residuals not demeaned: they are deviations from the model). NaN when there
    is no pair. The time grids are irregular; ρ is per step of the grid, an approximation (AR(1) on the index).

    Args:
        series: Iterable of 1-D residual arrays, each in time order (non-finite entries are dropped).

    Returns:
        float: The pooled lag-1 autocorrelation, or NaN.
    """
    num = den = 0.0
    pairs = 0
    for e in series:
        e = np.asarray(e, dtype=float)
        e = e[np.isfinite(e)]
        if e.size >= 2:
            num += float(np.sum(e[:-1] * e[1:]))
            den += float(np.sum(e * e))
            pairs += e.size - 1
    return float(num / den) if pairs and den > 0 else float("nan")


def n_eff_autocorrelation(residuals_by_modality: dict) -> dict:
    """N36: effective sample size per modality from the residual autocorrelation (AR(1) rule).

    ``residuals_by_modality``: {modality: list of residual series in time order, one per observed series}. Per
    modality n = number of residuals, ρ = lag1_autocorrelation, n_eff = n (1 − ρ)/(1 + ρ) for ρ > 0, clipped to
    ``[1, n]``; ρ <= 0 or undefined gives n_eff = n (never more information than rows). Returns
    {modality: {"n", "rho", "n_eff"}} and "total": {"n", "n_eff", "inflation" = n / n_eff}.

    Args:
        residuals_by_modality (dict): Modality -> list of residual series in time order.

    Returns:
        dict: Per modality {"n", "rho", "n_eff"}, and "total": {"n", "n_eff", "inflation"}.
    """
    out, n_all, ne_all = {}, 0, 0.0
    for m, series in residuals_by_modality.items():
        n = int(sum(np.isfinite(np.asarray(e, dtype=float)).sum() for e in series))
        if n == 0:
            continue
        rho = lag1_autocorrelation(series)
        ne = n * (1.0 - rho) / (1.0 + rho) if np.isfinite(rho) and rho > 0.0 else float(n)
        ne = float(min(max(ne, 1.0), n))
        out[m] = {"n": n, "rho": rho, "n_eff": ne}
        n_all += n
        ne_all += ne
    out["total"] = {"n": n_all, "n_eff": ne_all, "inflation": (n_all / ne_all) if ne_all > 0 else 1.0}
    return out


def n_eff_from_loss_data(loss_data, mode, weights=None):
    """Number of residuals that enter the active data terms (positive weight), without baseline rows whose observed
    fold change is exactly 1 (the model observable is 1 there by construction, so the residual is identically 0).
    ``weights``: the objective's modality weights (lambda_protein / lambda_rna / lambda_phospho); a modality with
    weight 0 does not enter the objective, so its residuals are not counted (C1 review MJ-1).

    Args:
        loss_data (dict): The prepared loss data (times, observations, weights and baseline indices per modality).
        mode (DataMode): Which modalities are fitted.
        weights (dict | None): Modality weights (``protein``, ``rna``, ``phospho``); a missing key counts as 1.

    Returns:
        int: The number of residuals that enter the active data terms.
    """
    return int(sum(n_eff_per_modality(loss_data, mode, weights).values()))


def n_eff_per_modality(loss_data, mode, weights=None):
    """n_eff per modality ("protein", "mrna", "phospho"); 0 for an inactive modality or one with weight 0
    (same rule as n_eff_from_loss_data, which is their sum).

    Args:
        loss_data (dict): The prepared loss data (see `n_eff_from_loss_data`).
        mode (DataMode): Which modalities are fitted.
        weights (dict | None): Modality weights; a modality with weight 0 counts 0.

    Returns:
        dict: "protein", "mrna", "phospho" -> number of counted residuals.
    """
    weights = weights or {}
    out = {}
    for flag, key, base, wkey, name in (("fit_protein", "prot", "prot_base_idx", "protein", "protein"),
                                        ("fit_mrna", "rna", "rna_base_idx", "rna", "mrna"),
                                        ("fit_phospho", "pho", "pho_base_idx", "phospho", "phospho")):
        if not getattr(mode, flag, False) or float(weights.get(wkey, 1.0)) == 0.0:
            out[name] = 0
            continue
        t = np.asarray(loss_data[f"t_{key}"])
        obs = np.asarray(loss_data[f"obs_{key}"], dtype=float)
        w = np.asarray(loss_data.get(f"w_{key}", np.ones_like(obs)), dtype=float)
        zero = (t == int(loss_data.get(base, 0))) & (obs == 1.0)
        out[name] = int(np.sum((w > 0) & ~zero))
    return out


def profile_grid_physical(v, lo, hi, n_per_side, decade_points=3):
    """Profile grid in physical space (DECISIONS_C1 item 2): log-spaced, centred on ``v`` (the data-only optimum),
    out to both bounds. Each side is ordered outward from ``v`` and ends at its bound. A side that spans more than one
    decade gets ``decade_points`` points within the first decade (log steps of 1/decade_points decade) and the rest
    evenly log-spaced from one decade out to the bound; a side within one decade is evenly log-spaced. A side is empty
    when ``v`` sits at that bound.

    Args:
        v (float): Centre of the grid (the data-only optimum, physical).
        lo (float): Lower bound (physical).
        hi (float): Upper bound (physical).
        n_per_side (int): Points per side (at least ``decade_points + 1``).
        decade_points (int): Points within the first decade of a side that spans more than one decade.

    Returns:
        (below, above): two float arrays, physical values.
    """
    v, lo, hi = float(v), float(lo), float(hi)
    n = max(int(n_per_side), decade_points + 1)

    def side(bound):
        if not (np.isfinite(bound) and bound > 0 and v > 0) or np.isclose(bound, v, rtol=1e-12, atol=0.0):
            return np.zeros(0)
        span = np.log10(bound / v)
        if abs(span) <= 1.0:
            offs = span * np.arange(1, n + 1) / n
        else:
            sgn = np.sign(span)
            first = sgn * np.arange(1, decade_points + 1) / decade_points
            rest = sgn + (span - sgn) * np.arange(1, n - decade_points + 1) / (n - decade_points)
            offs = np.concatenate([first, rest])
        pts = v * 10.0 ** offs
        pts[-1] = bound
        return np.clip(pts, min(lo, v), max(hi, v))

    return side(lo), side(hi)


REFERENCE_BEAT_TOL = 1e-5  # DECISIONS_C1_REFINE A: a profile point beats the reference by more than the N26 noise
REFINE_MAX_ROUNDS = 3
UNSTABLE_REFERENCE_LABEL = "not assessed (reference unstable)"


def points_beating_reference(summary, f_ref, tol=REFERENCE_BEAT_TOL):
    """Finite profile points with objective < f_ref - tol (any status), lowest objective first.

    Args:
        summary (DataFrame): Profile points with an ``objective_value`` column.
        f_ref (float): Data-only reference objective.
        tol (float): Margin a point must beat ``f_ref`` by (default REFERENCE_BEAT_TOL).

    Returns:
        DataFrame: The rows of ``summary`` below ``f_ref - tol``, lowest objective first.
    """
    obj = summary["objective_value"].astype(float)
    m = np.isfinite(obj) & (obj < float(f_ref) - float(tol))
    return summary[m].sort_values("objective_value", kind="stable")


USABLE_STATUSES = ("converged", "near_converged")  # DECISIONS_C1_FINAL item 2: KKT <= 1e-6 or <= 1e-5 (N26 noise)
APPROXIMATE_SUFFIX = " (approximate: near-converged)"


def _usable_mask(profile):
    """Usable refits: finite objective and status converged or near_converged (column convergence_status); without
    that column, the boolean column ``converged``."""
    fin = np.isfinite(profile["objective_value"].astype(float)).to_numpy()
    if "convergence_status" in profile:
        st = profile["convergence_status"].astype(str)
        return fin & st.isin(USABLE_STATUSES).to_numpy(), (st == "near_converged").to_numpy()
    return fin & profile["converged"].astype(bool).to_numpy(), np.zeros(len(profile), dtype=bool)


# a profile point within this log distance (relative 1e-6) of the box bound counts as reaching the bound
BOUND_TOUCH_LOG = 1e-6


def _on_bound(value, bound):
    """Whether physical ``value`` (scalar or array) lies on the box bound (log distance <= BOUND_TOUCH_LOG)."""
    if value is None or bound is None or not (np.isfinite(bound) and bound > 0):
        return False
    v = np.asarray(value, dtype=float)
    return np.abs(np.log(np.maximum(v, 1e-300) / bound)) <= BOUND_TOUCH_LOG


def identifiability_from_profile(profile, f_ref, threshold, min_points=2, *, reference_status="converged",
                                 center_physical=None, bounds_physical=None):
    """Label one parameter from its data-only profile (DECISIONS_C1 items 1-2; DECISIONS_C1_FINAL items 2-3).

    ``profile`` columns: side ("below"/"above" the reference value), objective_value (data-only), convergence_status
    (or a boolean ``converged``), grid_value_physical, parameter_name. Usable points: finite and converged or
    near_converged. Per side: a usable point with objective >= f_ref + threshold -> "bounded" (with >= ``min_points`` usable points,
    else "not assessed"); every usable point below the threshold -> "flat" (unbounded) only if one of them reaches the
    box bound (``bounds_physical``; without bounds: >= ``min_points`` usable points), else "not assessed"; a side
    whose centre (``center_physical``) sits on its bound has no room and is "flat".
    Labels: both bounded -> "estimate (two-sided)"; bounded above + flat below -> "upper limit only" (and the
    mirror); both flat -> "not identifiable (flat)"; bounded on one side, the other not assessed -> "... (other side
    not assessed)"; otherwise "not assessed". A non-finite reference or threshold -> "not assessed". If an assessed
    side uses a near-converged point, or the reference is near-converged, the label gets " (approximate:
    near-converged)".
    Interval (with ``center_physical``): per side, the first threshold crossing walking outward from the centre
    (objective 0 above f_ref at the centre), interpolated linearly in log10 of the physical value between usable
    points; a flat side extends to its bound (``bounds_physical``, else the outermost usable point); a side not
    assessed gives NaN.
    Finite points below f_ref (any status) are reported in ``better_points``; they are not refitted.

    Args:
        profile (DataFrame): The profile points of one parameter (columns above).
        f_ref (float): Data-only reference objective.
        threshold (float): Profile threshold (`profile_threshold`).
        min_points (int): Usable points a side needs to be assessed.
        reference_status (str): Convergence status of the reference ("near_converged" marks labels approximate).
        center_physical (float | None): Centre of the interval (the data-only value, physical); None: no interval.
        bounds_physical (tuple | None): (lower, upper) bounds (physical) a flat side extends to.

    Returns:
        dict: label, sides, n_usable, n_converged, approximate {below, above}, interval (lower, upper),
        better_points.
    """
    out = {"label": NOT_ASSESSED, "sides": {"below": NOT_ASSESSED, "above": NOT_ASSESSED},
           "n_usable": {"below": 0, "above": 0}, "n_converged": {"below": 0, "above": 0},
           "approximate": {"below": False, "above": False}, "interval": (float("nan"), float("nan")),
           "better_points": []}
    f_ref, threshold = float(f_ref), float(threshold)
    if not (np.isfinite(f_ref) and np.isfinite(threshold)):
        return out
    usable, near = _usable_mask(profile)
    interval = {}
    for k, side in enumerate(("below", "above")):
        m = usable & (profile["side"] == side).to_numpy()
        sub = profile[m]
        d = sub["objective_value"].to_numpy(dtype=float) - f_ref
        g = sub["grid_value_physical"].to_numpy(dtype=float)
        out["n_usable"][side] = int(d.size)
        out["n_converged"][side] = int(np.sum(m & ~near))
        out["approximate"][side] = bool(np.any(near[m]))
        interval[side] = float("nan")
        bound = None if bounds_physical is None else float(bounds_physical[k])
        if _on_bound(center_physical, bound) and not np.any(d >= threshold):
            # no room on this side (the reference sits on the box bound): unbounded within the box
            out["sides"][side] = "flat"
            interval[side] = bound
            continue
        reaches = bool(np.any(_on_bound(g, bound))) if d.size else False
        if np.any(d >= threshold):
            if d.size < int(min_points):
                continue
            out["sides"][side] = "bounded"
        elif reaches or (bound is None and d.size >= int(min_points)):
            # sbmlsim's adaptive walk reaches the bound in one step when the profile is flat, so one point suffices; a
            # walk that stops short of the bound (e.g. on a failed refit) shows nothing beyond its last point
            out["sides"][side] = "flat"
        else:
            continue
        if center_physical is None or not np.isfinite(float(center_physical)) or float(center_physical) <= 0:
            continue
        c = float(center_physical)
        order = np.argsort(np.abs(np.log10(g / c)))
        g, d = g[order], d[order]
        if out["sides"][side] == "bounded":
            lg_prev, d_prev = np.log10(c), 0.0
            for gi, di in zip(g, d):
                if di >= threshold:
                    t = (threshold - d_prev) / (di - d_prev) if di != d_prev else 1.0
                    interval[side] = float(10.0 ** (lg_prev + t * (np.log10(gi) - lg_prev)))
                    break
                lg_prev, d_prev = np.log10(gi), di
        else:
            interval[side] = float(bounds_physical[k]) if bounds_physical is not None else float(g[-1])
    out["interval"] = (interval.get("below", float("nan")), interval.get("above", float("nan")))
    fin = profile[np.isfinite(profile["objective_value"].astype(float))]
    for r in fin[fin["objective_value"].astype(float) < f_ref].itertuples():
        st = str(getattr(r, "convergence_status", "converged" if bool(getattr(r, "converged", False)) else ""))
        out["better_points"].append({"parameter": str(getattr(r, "parameter_name", "")), "side": str(r.side),
                                     "grid_value_physical": float(r.grid_value_physical),
                                     "objective": float(r.objective_value), "delta": float(r.objective_value) - f_ref,
                                     "converged": st == "converged", "status": st})
    lo, up = out["sides"]["below"], out["sides"]["above"]
    if lo == "bounded" and up == "bounded":
        out["label"] = IDENTIFIABILITY_LABELS[0]
    elif up == "bounded" and lo == "flat":
        out["label"] = IDENTIFIABILITY_LABELS[1]
    elif lo == "bounded" and up == "flat":
        out["label"] = IDENTIFIABILITY_LABELS[2]
    elif lo == "flat" and up == "flat":
        out["label"] = IDENTIFIABILITY_LABELS[3]
    elif up == "bounded":
        out["label"] = IDENTIFIABILITY_LABELS[4]
    elif lo == "bounded":
        out["label"] = IDENTIFIABILITY_LABELS[5]
    assessed = [s for s in ("below", "above") if out["sides"][s] != NOT_ASSESSED]
    if out["label"] != NOT_ASSESSED and (str(reference_status) == "near_converged"
                                         or any(out["approximate"][s] for s in assessed)):
        out["label"] += APPROXIMATE_SUFFIX
    return out


REBUILD_TOLERANCE_REL = 1e-8  # Review m3: rebuild data term at theta-hat vs the fit's, relative (max(1, |fit|))
REBUILD_TOLERANCE_TEXT = "1e-8 relative"
NO_REFERENCE_ERROR = "no data-only reference; every label 'not assessed'"
PROFILE_LABEL_RULE = (PROFILE_RULE + "; a side is bounded if a converged refit rises >= threshold above f_ref (with "
                      ">= 2 converged refits), flat if the converged refits stay below it and reach the box bound, or if "
                      "the reference sits on that bound; else 'not assessed'")


def identifiability_report(summary, reference, refinement, parameter_names, theta_fit, xl, xu, data_fit, *,
                           data_rebuild=None, n_obs_incl_baseline=None):
    """One identifiability report of a profiled fit (P1): used by the runner and by the milestone profiles.

    Per profiled parameter the label from ``identifiability_from_profile`` against the data-only reference, centred
    on the reference's data-only value; parameters listed in ``refinement["unstable_parameters"]`` get
    UNSTABLE_REFERENCE_LABEL and no interval (DECISIONS_C1_REFINE A). With a usable reference (``usable``, else
    ``converged``) every parameter gets its data-only value and the profiled ones their interval (DECISIONS_C1_FINAL
    item 3). Rebuild check (review m3): the data term at theta-hat from the rebuild (``data_rebuild``, default
    ``reference["f_at_theta_hat"]``) must equal the fit's (``data_fit`` = total - prior) within
    REBUILD_TOLERANCE_REL * max(1, |data_fit|); a mismatch (or a non-finite value) sets every label to "not
    assessed" and drops the intervals. The fit-inside-interval verdict (DECISIONS_S3 item 1, exact:
    data_fit - f_ref <= threshold) is evaluated only with a passing rebuild check and a usable reference, else None.

    Args:
        summary (DataFrame | None): Profile points (column ``parameter_name``; see ``identifiability_from_profile``).
        reference (dict | None): Data-only reference (``f_ref``, ``threshold``; optional ``status``, ``usable``,
            ``converged``, ``theta_ref``, ``f_at_theta_hat``, ``n_eff``, ``reference_start``, ``starts``).
        refinement (dict | None): Refinement record (``unstable_parameters``), as in
            ``profiles/profile_reference_refinement.json``.
        parameter_names (list[str]): Parameter names in theta order.
        theta_fit (array): Fitted parameters (raw); the centre if the reference has no ``theta_ref``.
        xl (array): Lower bounds (raw).
        xu (array): Upper bounds (raw).
        data_fit (float): Data term of the fit at theta-hat (objective minus prior term).
        data_rebuild (float | None): Data term at theta-hat from the rebuilt objective; None: the reference's
            ``f_at_theta_hat``.
        n_obs_incl_baseline (int | None): Observation count recorded in the metadata (omitted when None).

    Returns:
        dict: labels (name -> label), profile_info (name -> value_data_only, lower, upper; for
        ``parameter_status``), fit_gap ({data_fit, f_ref, threshold} or None), fit_inside_interval (bool | None),
        rebuild_check, unstable (list), better (points below f_ref), note (why labels or the verdict are not
        assessed; "" otherwise), meta (the ``identifiability`` block of metadata.json) and table (one row per profiled
        parameter: parameter, label, value_fit, value_data_only, lower, upper, n_usable_below, n_usable_above,
        fit_inside_interval, better_points, reference_status, reference_usable, rebuild_ok, note).
    """
    from phoskintime.networkmodel.model import parameterisation as _P

    names = list(parameter_names)
    out = {"labels": {}, "profile_info": {}, "fit_gap": None, "fit_inside_interval": None, "rebuild_check": None,
           "unstable": [], "better": [], "note": "", "meta": {"profiles_run": False}}
    cols = ["parameter", "label", "value_fit", "value_data_only", "lower", "upper", "n_usable_below",
            "n_usable_above", "fit_inside_interval", "better_points", "reference_status", "reference_usable",
            "rebuild_ok", "note"]
    if summary is None or not len(summary):
        out["table"] = pd.DataFrame(columns=cols)
        return out
    if reference is None:
        out["meta"] = {"profiles_run": True, "error": NO_REFERENCE_ERROR}
        out["note"] = NO_REFERENCE_ERROR
        out["table"] = pd.DataFrame(columns=cols)
        return out

    sp = lambda x, j: _P.to_physical_np(x, "logaddexp", index=j)  # noqa: E731  raw θ_j -> physical (T1.1-aware)
    f_ref, thr = float(reference["f_ref"]), float(reference["threshold"])
    ref_status = str(reference.get("status", ""))
    usable = bool(reference.get("usable", reference.get("converged", False)))
    th_fit = np.asarray(theta_fit, dtype=float)
    th_ref = np.asarray(reference.get("theta_ref", th_fit), dtype=float)
    ident, details, better, n_better, profile_info = {}, {}, [], {}, {}
    if usable:
        profile_info = {n: {"value_data_only": float(sp(th_ref[k], k))} for k, n in enumerate(names)}
    for pname, pdf in summary.groupby("parameter_name"):
        j = names.index(pname)
        r = identifiability_from_profile(pdf, f_ref=f_ref, threshold=thr, reference_status=ref_status,
                                         center_physical=float(sp(th_ref[j], j)),
                                         bounds_physical=(float(sp(xl[j], j)), float(sp(xu[j], j))))
        ident[pname] = r["label"]
        details[pname] = {"sides": r["sides"], "n_usable": r["n_usable"], "n_converged": r["n_converged"],
                          "approximate": r["approximate"], "interval": list(r["interval"])}
        if pname in profile_info:
            profile_info[pname].update(lower=r["interval"][0], upper=r["interval"][1])
        better += r["better_points"]
        n_better[pname] = len(r["better_points"])
    unstable = [p for p in (refinement or {}).get("unstable_parameters", []) if p in ident]
    for pname in unstable:
        ident[pname] = UNSTABLE_REFERENCE_LABEL
        if pname in profile_info:
            profile_info[pname].update(lower=float("nan"), upper=float("nan"))
    data_fit = float(data_fit)
    data_rebuild = float(reference.get("f_at_theta_hat", float("nan")) if data_rebuild is None else data_rebuild)
    rebuild_ok = bool(np.isfinite(data_rebuild)
                      and abs(data_rebuild - data_fit) <= REBUILD_TOLERANCE_REL * max(1.0, abs(data_fit)))
    fit_gap, note = None, ""
    if not rebuild_ok:
        ident = {k: NOT_ASSESSED for k in ident}
        profile_info = {}
        note = (f"rebuild check failed: data term at theta-hat {data_fit:.12g} (fit) vs {data_rebuild:.12g} "
                f"(rebuild), tolerance {REBUILD_TOLERANCE_TEXT}; every label 'not assessed'")
    elif usable:
        fit_gap = {"data_fit": data_fit, "f_ref": f_ref, "threshold": thr}  # DECISIONS_S3 item 1
    else:
        note = f"reference not usable (status {ref_status or 'unknown'}); fit inside interval not evaluated"
    inside = None
    if fit_gap is not None and all(np.isfinite([data_fit, f_ref, thr])):
        inside = bool(data_fit - f_ref <= thr)
    rebuild_check = {"data_terms_fit": data_fit, "data_terms_rebuild": data_rebuild, "ok": rebuild_ok,
                     "tolerance": REBUILD_TOLERANCE_TEXT}
    meta = {"profiles_run": True, "threshold": thr, "f_ref": f_ref, "reference_refinement": refinement,
            "rebuild_check": rebuild_check,
            "f_at_theta_hat_data_only": float(reference.get("f_at_theta_hat", float("nan"))),
            "reference_status": reference.get("status"),
            "reference_converged": bool(reference.get("converged", False)),
            "reference_usable": usable,
            "reference_start": reference.get("reference_start"),
            "reference_starts": reference.get("starts"),
            "n_eff": int(reference.get("n_eff", 0))}
    if n_obs_incl_baseline is not None:
        meta["n_obs_incl_baseline"] = int(n_obs_incl_baseline)
    meta.update({"rule": PROFILE_LABEL_RULE, "labels": ident, "sides": details, "better_than_reference": better})
    nan = float("nan")
    rows = [{"parameter": p, "label": ident[p], "value_fit": float(sp(th_fit[names.index(p)], names.index(p))),
             "value_data_only": profile_info.get(p, {}).get("value_data_only", nan),
             "lower": profile_info.get(p, {}).get("lower", nan), "upper": profile_info.get(p, {}).get("upper", nan),
             "n_usable_below": details[p]["n_usable"]["below"], "n_usable_above": details[p]["n_usable"]["above"],
             "better_points": n_better[p], "fit_inside_interval": inside, "reference_status": reference.get("status"),
             "reference_usable": usable, "rebuild_ok": rebuild_ok, "note": note} for p in ident]
    out.update(labels=ident, profile_info=profile_info, fit_gap=fit_gap, fit_inside_interval=inside,
               rebuild_check=rebuild_check, unstable=unstable, better=better, note=note, meta=meta,
               table=pd.DataFrame(rows, columns=cols))
    return out


PRIOR_SET_NOTE = "fitted value set by the prior"


def parameter_status(parameter_names, theta_raw, xl, xu, slices, design_info, fixed_names=(),
                     rel=BOUND_PROXIMITY_REL, identifiability=None, profile_info=None, fit_gap=None, fixed_notes=None,
                     unobserved=()):
    """Status of every fitted parameter (N22, P3 decision 5).

    status: "interior"; "below_resolvable_rate" / "above_resolvable_rate" (within rel of a sampling-design bound:
    label "below resolvable rate (half-life > X)" / "above resolvable rate (half-life < X)"); "at_bound" (within rel
    of a bound that is not a design bound); "fixed_no_data_influence" (masked, N24). Only "estimate (two-sided)" is a point
    estimate. Physical values (softplus of raw).
    Interior parameters (pre-merge item 5): label = the profile result from ``identifiability`` (name -> one of
    IDENTIFIABILITY_LABELS) or "not assessed" without a profile; is_estimate only for "estimate (two-sided)". The
    ``identifiability`` column holds the profile result (or "not assessed") for every parameter.

    DECISIONS_C1_FINAL item 3: ``profile_info`` (name -> value_data_only, lower, upper: the data-only optimum and the
    profile interval, physical) adds value_fit (= value), value_data_only, profile_lower and profile_upper
    (information only).
    fit_inside_interval (DECISIONS_S3 item 1, KNOWN_ISSUES N30), exact and without the profiles: ``fit_gap`` =
    {data_fit, f_ref, threshold} (data-only objective at theta-hat_fit, the data-only reference, the profile
    threshold) gives fit_inside_interval = (data_fit - f_ref) <= threshold for every parameter that is not fixed.
    Since a profile is a minimum over the other parameters, True proves each fitted value lies inside its exact
    likelihood-ratio interval; False means the prior holds the fit beyond the data-supported region. None without
    ``fit_gap`` (or with a non-finite entry) and for fixed parameters. A fit not inside gets
    "; fitted value set by the prior" in status and label and is not a point estimate. An "estimate (two-sided)
    (approximate: near-converged)" label counts as a point estimate.

    Args:
        parameter_names (list[str]): Names of the parameters, in theta order.
        theta_raw (array): Fitted values (raw coordinates).
        xl (array): Lower bounds (raw coordinates).
        xu (array): Upper bounds (raw coordinates).
        slices (dict): Parameter group -> slice of theta.
        design_info (dict | None): Sampling-design bounds per group (``groups``), from the bounds of the run.
        fixed_names (Iterable[str]): Parameters fixed for lack of data influence (N24).
        rel (float): Relative distance to a bound that counts as "at" the bound (default BOUND_PROXIMITY_REL).
        identifiability (dict | None): Parameter name -> profile label.
        profile_info (dict | None): Parameter name -> value_data_only, lower, upper (physical).
        fit_gap (dict | None): {data_fit, f_ref, threshold} for fit_inside_interval.
        fixed_notes (dict | None): Parameter name -> note appended to the label of a fixed parameter.
        unobserved (Iterable[str]): Parameters of a TF without data in its own state (V29): "; unobserved ..."
            is appended to their status and label, and they are not point estimates.

    Returns:
        DataFrame: parameter, group, value, lower, upper, status, label, identifiability, is_estimate, value_fit,
        value_data_only, profile_lower, profile_upper, fit_inside_interval.
    """
    th = np.asarray(theta_raw, dtype=float)
    from phoskintime.networkmodel.model import parameterisation as _P

    lo = _P.to_physical_np(xl, "logaddexp")  # as the model uses it (softplus, or exp under "log")
    hi = _P.to_physical_np(xu, "logaddexp")
    val = _P.to_physical_np(th, "logaddexp")
    group_of = {}
    for g, sl in slices.items():
        for j in range(sl.start, sl.stop):
            group_of[j] = g
    design = design_info["groups"] if design_info else {}
    fixed = set(fixed_names)
    run_inside = None  # DECISIONS_S3 item 1: one exact verdict for the whole fit
    if fit_gap is not None:
        _g = [float(fit_gap.get(k, float("nan"))) for k in ("data_fit", "f_ref", "threshold")]
        if all(np.isfinite(_g)):
            run_inside = bool(_g[0] - _g[1] <= _g[2])
    rows = []
    for j, name in enumerate(parameter_names):
        g = group_of.get(j, "")
        v, a, b = float(val[j]), float(lo[j]), float(hi[j])
        ident = (identifiability or {}).get(name, NOT_ASSESSED)
        status, label = "interior", ident
        if name in fixed:
            status, label = "fixed_no_data_influence", ZERO_INFLUENCE_LABEL
            if (fixed_notes or {}).get(name):  # DECISIONS_S6 3e: why there is no influence
                label = f"{label}; {fixed_notes[name]}"
        else:
            near_lo = abs(v - a) <= rel * max(abs(a), 1e-300)
            near_hi = b > a and abs(b - v) <= rel * abs(b)
            dg = design.get(g)
            design_lo = dg is not None and np.isclose(a, dg["k_min"], rtol=1e-9)
            design_hi = dg is not None and g != "c_k" and np.isclose(b, dg["k_max"], rtol=1e-9)
            if near_lo and design_lo and g == "c_k":
                # c_k is a gain on a production rate (S = sum_k W c_k K), not a decay: state its time constant
                status = "below_resolvable_rate"
                label = (f"below resolvable rate (time constant 1/c_k > {_fmt_half_life(1.0 / dg['k_min'])} "
                         "at unit drive and weight)")
            elif near_lo and design_lo:
                status = "below_resolvable_rate"
                label = f"below resolvable rate (half-life > {_fmt_half_life(dg['half_life_max_min'])})"
            elif near_hi and design_hi:
                status = "above_resolvable_rate"
                label = f"above resolvable rate (half-life < {_fmt_half_life(dg['half_life_min_min'])})"
            elif near_lo or near_hi:
                status = "at_bound"
                label = f"at optimizer bound ({'lower' if near_lo else 'upper'}; not a design bound)"
        # DECISIONS_C1_FINAL item 3: data-only value, profile interval, and whether the fitted value lies in it.
        pi = (profile_info or {}).get(name, {})
        v_do = float(pi.get("value_data_only", float("nan")))
        p_lo, p_hi = float(pi.get("lower", float("nan"))), float(pi.get("upper", float("nan")))
        inside = None if name in fixed else run_inside
        is_est = status == "interior" and str(ident).startswith(IDENTIFIABILITY_LABELS[0])
        if inside is False and name not in fixed:
            status, label, is_est = f"{status}; {PRIOR_SET_NOTE}", f"{label}; {PRIOR_SET_NOTE}", False
        if name in set(unobserved):  # V29: a TF without data in its own state
            from phoskintime.networkmodel.fit.unobserved import LABEL as _UNOBSERVED

            status, label, is_est = f"{status}; unobserved", f"{label}; {_UNOBSERVED}", False
        rows.append({"parameter": name, "group": g, "value": v, "lower": a, "upper": b, "status": status,
                     "label": label, "identifiability": ident, "is_estimate": is_est,
                     "value_fit": v, "value_data_only": v_do, "profile_lower": p_lo, "profile_upper": p_hi,
                     "fit_inside_interval": inside})
    return pd.DataFrame(rows)


def _nondegenerate(mask_xl, mask_xu, eps=1e-14):
    """True where the box is wider than ``eps`` (the coordinate is free)."""
    return (mask_xu - mask_xl) > eps


def get_optimized_sets(idx, slices, xl, xu, eps=1e-14):
    """Report which proteins, sites and kinases have free (non-degenerate) parameters.

    A protein is optimized when any of its A_i, B_i, C_i, D_i, E_i has a box wider than ``eps``; a site when its Dp_i
    does; a kinase when its c_k does. Groups absent from ``slices`` are skipped.

    Args:
        idx: The network index (N, proteins, sites, kinases).
        slices (dict): {parameter group: slice of θ}.
        xl (array-like): Lower bounds of θ.
        xu (array-like): Upper bounds of θ.
        eps (float): Minimum box width of a free coordinate.

    Returns:
        tuple[set, set, set]: (proteins, sites as "protein_site", kinases) with free parameters.

    Raises:
        ValueError: If a protein-level slice does not have ``idx.N`` entries or the Dp_i slice does not match the
            number of sites.
    """
    xl = np.asarray(xl, dtype=float)
    xu = np.asarray(xu, dtype=float)

    N = idx.N

    # Protein-level params (length N each)
    protein_free = np.zeros(N, dtype=bool)
    for key in ("A_i", "B_i", "C_i", "D_i", "E_i"):
        if key not in slices:
            continue
        sl = slices[key]  # slice in theta
        free = _nondegenerate(xl[sl], xu[sl], eps=eps)
        if free.size != N:
            raise ValueError(f"{key} slice size {free.size} != idx.N {N}")
        protein_free |= free

    opt_proteins = set(np.array(idx.proteins)[protein_free].tolist())

    # Kinase activities c_k (length nK)
    opt_kinases = set()
    if "c_k" in slices:
        sl = slices["c_k"]
        free = _nondegenerate(xl[sl], xu[sl], eps=eps)
        opt_kinases = set(np.array(idx.kinases)[free].tolist())

    # Site-level params Dp_i (length total_sites)
    opt_sites = set()
    if "Dp_i" in slices:
        sl = slices["Dp_i"]
        free = _nondegenerate(xl[sl], xu[sl], eps=eps)

        # Build flattened site labels in the same order as Dp_i indexing
        flat_labels = []
        for i, p in enumerate(idx.proteins):
            for s in idx.sites[i]:
                flat_labels.append(f"{p}_{s}")
        flat_labels = np.array(flat_labels)

        if free.size != flat_labels.size:
            raise ValueError(f"Dp_i slice size {free.size} != total_sites {flat_labels.size}")

        opt_sites = set(flat_labels[free].tolist())

    return opt_proteins, opt_sites, opt_kinases
