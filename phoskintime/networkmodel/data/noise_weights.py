"""Observation weights from the data's own sd (option ``noise = "data"``; V73 (4), owner decision 2026-12-22).

The default (``noise = "uniform"``) leaves every row's weight at 1, as before. Under ``noise = "data"`` the loss weighs
each observation by its precision, ``w ∝ 1 / sd²``, with ``sd`` on the scale of the residual the observation model
uses:

- ``linear_fc_mse``: the linear fold change, ``sd`` as given;
- ``likelihood``: the ln fold change, ``sd / fc`` (first-order delta method).

The weights are normalised to mean 1 per layer, so they are relative precisions: the layer's λ (or its σ under the
likelihood) keeps its meaning, and the weighted mean square error is a weighted mean.

The sd come from ``noise_sd_file``, which ``phoskintime.study`` writes from a ptmcurve bundle's ``noise_sd`` or an xlsx
sheet's ``sd`` column: a long table ``layer, protein, psite, condition, replicate, state, time, sd`` (minutes, linear
fold change). A fitted row without a finite, positive sd is an error: no row is weighed silently by a default.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LAYERS = {"prot": "protein", "rna": "mrna", "pho": "phospho"}


class NoiseWeightError(ValueError):
    """``noise = "data"`` without the sd it needs."""


def read(path) -> pd.DataFrame:
    """The sd table of ``noise_sd_file``.

    Raises:
        NoiseWeightError: No file, or not the table's columns.
    """
    if not path:
        raise NoiseWeightError('noise = "data" needs noise_sd_file (the observations\' sd; a study writes it from a '
                               "ptmcurve bundle's noise_sd or an xlsx sd column)")
    p = Path(str(path)).expanduser()
    if not p.is_file():
        raise NoiseWeightError(f"noise_sd_file {p} not found")
    df = pd.read_csv(p, dtype={"protein": str, "psite": str, "condition": str, "replicate": str, "state": str},
                     keep_default_na=False)
    need = {"layer", "protein", "time", "sd"}
    if need - set(df.columns):
        raise NoiseWeightError(f"{p}: columns {sorted(need - set(df.columns))} missing")
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["sd"] = pd.to_numeric(df["sd"], errors="coerce")
    return df


def apply(df: pd.DataFrame, table: pd.DataFrame, layer: str, *, scale: str) -> tuple[pd.DataFrame, dict]:
    """``df`` with ``w`` from the sd of its rows.

    Args:
        df (pd.DataFrame): An observation table of the loss (``protein``, ``time``, ``fc``; ``psite``, ``condition``,
            ``replicate``, ``state`` when present).
        table (pd.DataFrame): ``read``'s result.
        layer (str): ``protein``, ``mrna`` or ``phospho``.
        scale (str): ``linear`` (linear_fc_mse) or ``log`` (likelihood on ln fold changes).

    Returns:
        tuple: (the table with ``w``, the record ``{rows, scale, sd_min, sd_max, w_min, w_max}``).

    Raises:
        NoiseWeightError: A row without a finite, positive sd.
    """
    if df is None or not len(df):
        return df, {"rows": 0}
    t = table[table["layer"] == layer]
    keys = [c for c in ("protein", "psite", "condition", "replicate", "state") if c in df.columns and c in t.columns]
    left = df.drop(columns=[c for c in ("w", "sd") if c in df.columns]).reset_index(drop=True)
    left["_t"] = left["time"].astype(float).round(9)
    right = t[keys + ["time", "sd"]].assign(_t=t["time"].astype(float).round(9)).drop(columns="time")
    for c in keys:
        left[c] = left[c].astype(str)
        right[c] = right[c].astype(str)
    if right.duplicated(subset=keys + ["_t"]).any():
        raise NoiseWeightError(f"noise_sd_file: {layer} has two sd for one observation")
    out = left.merge(right, on=keys + ["_t"], how="left", sort=False, validate="many_to_one")
    sd = out["sd"].to_numpy(float)
    bad = ~(np.isfinite(sd) & (sd > 0))
    if bad.any():
        r = out.loc[bad].iloc[0]
        raise NoiseWeightError(f'noise = "data": {int(bad.sum())} {layer} rows have no positive sd (e.g. '
                               f"{r['protein']}{' ' + str(r['psite']) if 'psite' in out else ''} at {r['time']} min)")
    if scale == "log":
        fc = out["fc"].to_numpy(float)
        sd = sd / np.maximum(fc, 1e-12)
    w = 1.0 / sd ** 2
    w = w / w.mean()
    out = out.drop(columns=["_t", "sd"]).assign(w=w)
    for c in keys:  # the original dtypes
        if c in df.columns:
            out[c] = out[c].astype(df[c].dtype)
    rec = {"rows": int(len(out)), "scale": "ln fold change" if scale == "log" else "linear fold change",
           "sd_min": float(np.min(sd)), "sd_max": float(np.max(sd)), "w_min": float(w.min()), "w_max": float(w.max())}
    return out, rec
