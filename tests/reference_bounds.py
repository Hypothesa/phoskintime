"""v0.7.1's optimizer bounds (``calculate_bio_bounds``), kept as the tests' parity reference.

Until v0.7.3 every run compared the mechanism file's bound rules (``utils.mechanism_bounds``) with this function and
logged the differences. v0.7.4 (owner decision 2026-12-23) moved it here: the run uses the rules of its mechanism
file only, and the tests check that the shipped files' rules still give exactly these bounds (tests/test_bound_rules.py
and the rule tests). ``MODEL`` is the model code the function branches on (set it with monkeypatch).
"""
from __future__ import annotations

import logging

import numpy as np

from phoskintime.networkmodel.utils import DESIGN_DELTA_ASSUMED, DESIGN_RATE_GRIDS, design_rate_bounds  # noqa: F401

logger = logging.getLogger(__name__)

#: the model code the reference branches on (0 distributive, 1 sequential, 2 combinatorial, 4 saturation)
MODEL = 0

# Pre-merge item 3: model-specific c_k upper limits, each with its reason. Empty: one rule for all models
# (clip(0.1 / var(Kmat), 5, 15)). Entry format: MODEL id -> {"max": float, "reason": str}.
CK_MODEL_LIMITS: dict = {}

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
