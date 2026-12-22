"""The outputs of a run's latent TFs (V71, owner decision 2026-12-22; ``model.latent_tf``).

``latent_tfs/knots.csv``: one row per knot of each curve (tf, condition, knot, time, value, fixed, lower, upper,
band, identifiability). The t₀ knot is fixed at 1. A fitted knot's interval and label come from the posterior draws
when the run has them (``posterior/posterior_samples.csv``: the 2.5 and 97.5 % quantiles, the contraction label),
else from its profile likelihood (the profile interval and the profile's identifiability label), else none.

``latent_tfs/curves.csv``: the curve on a fine grid (tf, condition, time, value, lower, upper, band):
- posterior: the pointwise 2.5 / 97.5 % quantiles of the curves of the draws (exact for the draws);
- profile: the curves through the knots' profile bounds, pointwise min and max (an approximation: a profile interval
  is per knot, the knots' joint uncertainty is not in it);
- none: the fitted curve only.

Every row names the TF "unobserved (latent)": it has no data of its own and is identifiable only through its targets.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.networkmodel.model import latent_tf as L

#: points of the fine grid per curve
GRID_POINTS = 241


def _condition(c):
    return "all" if c is None else str(c)


def write(run_dir, sys_obj, parameter_names, theta_physical, *, labels=None, profile_info=None,
          extrapolation: str = "hold", tau: float = 60.0) -> dict | None:
    """Write ``latent_tfs/knots.csv`` and ``latent_tfs/curves.csv``; return their record (None without latent TFs).

    Args:
        run_dir (str | Path): The run folder.
        sys_obj: The run's System (``tf_latent_spec``).
        parameter_names (list[str]): θ's names.
        theta_physical (array-like): The fitted values (physical).
        labels (dict | None): Profile identifiability label per parameter name.
        profile_info (dict | None): Parameter name -> {lower, upper} of its profile (physical).
        extrapolation (str): The drive's extrapolation after the last knot.
        tau (float): Its time constant.
    """
    spec = getattr(sys_obj, "tf_latent_spec", None)
    if not spec or not spec.get("tfs"):
        return None
    run_dir = Path(run_dir)
    out = run_dir / "latent_tfs"
    out.mkdir(parents=True, exist_ok=True)
    pos = {str(n): k for k, n in enumerate(parameter_names)}
    theta = np.asarray(theta_physical, dtype=float)
    draws = None
    samples = run_dir / "posterior" / "posterior_samples.csv"
    summary = run_dir / "posterior" / "posterior_summary.csv"
    post_labels = {}
    if samples.is_file():
        draws = pd.read_csv(samples)
        if summary.is_file():
            s = pd.read_csv(summary)
            post_labels = dict(zip(s["parameter"].astype(str), s["identifiability"].astype(str)))
    labels, profile_info = dict(labels or {}), dict(profile_info or {})
    knot_rows, curve_rows = [], []
    for tf, cond in L._curves(spec):
        knots = np.asarray(spec["tfs"][tf]["knots"], dtype=float)
        names = [f"{L.GROUP}[{L.entity(tf, cond, k)}]" for k in range(1, knots.size)]
        fitted = np.concatenate([[1.0], [theta[pos[n]] for n in names]])
        grid = np.linspace(knots[0], knots[-1], GRID_POINTS)
        value = L.curve(knots, fitted, grid, extrapolation=extrapolation, tau=tau)
        band, lo_c, hi_c = "none", np.full(grid.size, np.nan), np.full(grid.size, np.nan)
        lo_k, hi_k, ident = [np.nan] * len(names), [np.nan] * len(names), ["not assessed"] * len(names)
        if draws is not None and all(n in draws.columns for n in names):
            band = "posterior"
            K = draws[names].to_numpy(float)
            lo_k = list(np.quantile(K, 0.025, axis=0))
            hi_k = list(np.quantile(K, 0.975, axis=0))
            ident = [post_labels.get(n, "not assessed") for n in names]
            curves = np.stack([L.curve(knots, np.concatenate([[1.0], row]), grid, extrapolation=extrapolation,
                                       tau=tau) for row in K])
            lo_c, hi_c = np.quantile(curves, 0.025, axis=0), np.quantile(curves, 0.975, axis=0)
        elif all(n in profile_info and np.isfinite(profile_info[n].get("lower", np.nan))
                 and np.isfinite(profile_info[n].get("upper", np.nan)) for n in names):
            band = "profile"
            lo_k = [float(profile_info[n]["lower"]) for n in names]
            hi_k = [float(profile_info[n]["upper"]) for n in names]
            ident = [labels.get(n, "not assessed") for n in names]
            c_lo = L.curve(knots, np.concatenate([[1.0], lo_k]), grid, extrapolation=extrapolation, tau=tau)
            c_hi = L.curve(knots, np.concatenate([[1.0], hi_k]), grid, extrapolation=extrapolation, tau=tau)
            lo_c, hi_c = np.minimum(c_lo, c_hi), np.maximum(c_lo, c_hi)
        else:
            ident = [labels.get(n, "not assessed") for n in names]
        knot_rows.append({"tf": tf, "condition": _condition(cond), "label": L.LABEL, "knot": 0, "time": knots[0],
                          "value": 1.0, "fixed": True, "lower": 1.0, "upper": 1.0, "band": "fixed",
                          "identifiability": "fixed at rest (t0)", "parameter": ""})
        for k, n in enumerate(names, start=1):
            knot_rows.append({"tf": tf, "condition": _condition(cond), "label": L.LABEL, "knot": k,
                              "time": knots[k], "value": float(fitted[k]), "fixed": False, "lower": lo_k[k - 1],
                              "upper": hi_k[k - 1], "band": band, "identifiability": ident[k - 1], "parameter": n})
        for t, v, a, b in zip(grid, value, lo_c, hi_c):
            curve_rows.append({"tf": tf, "condition": _condition(cond), "label": L.LABEL, "time": float(t),
                               "value": float(v), "lower": float(a), "upper": float(b), "band": band})
    knots_df, curves_df = pd.DataFrame(knot_rows), pd.DataFrame(curve_rows)
    knots_df.to_csv(out / "knots.csv", index=False)
    curves_df.to_csv(out / "curves.csv", index=False)
    return {"files": ["latent_tfs/knots.csv", "latent_tfs/curves.csv"], "label": L.LABEL,
            "bands": sorted(set(knots_df.loc[~knots_df["fixed"], "band"])),
            "identifiability": {f"{r.tf}|{r.condition}|k{r.knot}": r.identifiability
                                for r in knots_df.itertuples() if not r.fixed}}
