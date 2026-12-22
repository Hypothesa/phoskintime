"""Value and time conversions of study data; every one is recorded (owner decision 2026-12-21).

The data describe themselves: each sheet or bundle declares its ``time_unit`` and ``value_type`` (the xlsx ``meta``
sheet, a ptmcurve bundle's ``metadata.json``, or the study config). Declarations that differ are an error; a source
without one is an error. The engine receives minutes and linear fold changes:

=================  ============================================================================================
value_type         conversion
=================  ============================================================================================
``linear_fc``      none
``log2_fc``        ``2 ** v``
``intensity``      ``v / v(baseline)`` per series (entity, site, condition, replicate); needs ``baseline``
``log2_intensity`` ``2 ** v`` then as ``intensity``
=================  ============================================================================================

``baseline`` is a time in the source's own unit (``0``) or ``"first"`` (each series' earliest time). A series
without a finite, non-zero value at its baseline is dropped, and the record lists it.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from phoskintime.networkmodel.data.time_columns import unit_factor

logger = logging.getLogger(__name__)

VALUE_TYPES = ("linear_fc", "log2_fc", "intensity", "log2_intensity")
#: spellings of the value types (lower-cased), e.g. ptmcurve's ``log2_intensity``
_ALIASES = {"linear_fc": "linear_fc", "fc": "linear_fc", "fold_change": "linear_fc", "linear": "linear_fc",
            "log2_fc": "log2_fc", "log2fc": "log2_fc", "log2_fold_change": "log2_fc", "log2_ratio": "log2_fc",
            "intensity": "intensity", "linear_intensity": "intensity",
            "log2_intensity": "log2_intensity", "log2intensity": "log2_intensity"}
TIME_UNITS = ("s", "min", "h")
_UNIT_ALIASES = {"s": "s", "sec": "s", "second": "s", "seconds": "s", "min": "min", "minute": "min",
                 "minutes": "min", "h": "h", "hr": "h", "hour": "h", "hours": "h"}


class ConvertError(ValueError):
    """A missing, unknown or conflicting declaration."""


def value_type(text, where: str) -> str:
    """The canonical value type of a spelling."""
    v = _ALIASES.get(str(text).strip().lower())
    if v is None:
        raise ConvertError(f"{where}: unknown value_type {text!r}; one of {list(VALUE_TYPES)}")
    return v


def time_unit(text, where: str) -> str:
    """The canonical time unit of a spelling."""
    v = _UNIT_ALIASES.get(str(text).strip().lower())
    if v is None:
        raise ConvertError(f"{where}: unknown time_unit {text!r}; one of {list(TIME_UNITS)}")
    return v


def resolve(where: str, **declared) -> dict:
    """One declaration from several places (``source=value`` pairs, ``None`` where a place says nothing).

    Args:
        where (str): The source, for messages (``data.xlsx sheet phospho``).
        **declared: Per place (``meta``, ``config``, ``metadata``) a dict ``{time_unit, value_type, baseline}``
            or None.

    Returns:
        dict: ``{time_unit, value_type, baseline, declared_by: {key: [places]}}``.

    Raises:
        ConvertError: Places that disagree, or no place for ``time_unit`` / ``value_type``.
    """
    out, by = {}, {}
    norm = {"time_unit": time_unit, "value_type": value_type, "baseline": lambda v, w: _baseline(v, w)}
    for place, decl in declared.items():
        for key, value in (decl or {}).items():
            if key not in norm or value is None or (isinstance(value, float) and np.isnan(value)) \
                    or str(value).strip() == "":
                continue
            v = norm[key](value, f"{where} ({place})")
            if key in out and out[key] != v:
                raise ConvertError(f"{where}: {key} is {out[key]!r} in {by[key][0]} and {v!r} in {place}")
            out[key] = v
            by.setdefault(key, []).append(place)
    for key in ("time_unit", "value_type"):
        if key not in out:
            raise ConvertError(f"{where}: no {key} declared (the xlsx meta sheet, the bundle's metadata.json or "
                               "[study.sources] in config.toml)")
    if out["value_type"] in ("intensity", "log2_intensity") and "baseline" not in out:
        raise ConvertError(f"{where}: value_type {out['value_type']!r} needs a baseline (a time, or \"first\")")
    out.setdefault("baseline", None)
    out["declared_by"] = by
    return out


def _baseline(value, where):
    if isinstance(value, dict):  # per series (a ptmcurve bundle's contrasts.csv): {(id, condition): time}
        return {k: float(v) for k, v in value.items()}
    if str(value).strip().lower() == "first":
        return "first"
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ConvertError(f"{where}: baseline {value!r} is not a time or \"first\"") from None


def apply(df: pd.DataFrame, decl: dict, where: str) -> tuple[pd.DataFrame, dict]:
    """Convert a long table (``id``, ``condition``, ``replicate``, ``time``, ``value``) to minutes and linear FC.

    Args:
        df (pd.DataFrame): The source's rows, times in its own unit.
        decl (dict): ``resolve``'s result.
        where (str): The source, for the record.

    Returns:
        tuple: (the converted table, the record ``{source, time_unit, time_factor, value_type, conversion,
            baseline, rows_in, rows_out, series_without_baseline}``).
    """
    out = df.copy()
    log2_sd = None
    factor = float(unit_factor(decl["time_unit"]))
    out["time"] = pd.to_numeric(out["time"], errors="coerce") * factor
    v = pd.to_numeric(out["value"], errors="coerce").to_numpy(float)
    vt = decl["value_type"]
    steps = []
    has_sd = "sd" in out.columns and bool(np.isfinite(pd.to_numeric(out["sd"], errors="coerce")).any())
    sd = pd.to_numeric(out["sd"], errors="coerce").to_numpy(float) if has_sd else None
    if vt in ("log2_fc", "log2_intensity"):
        v = np.power(2.0, v)
        steps.append("2 ** value")
        if has_sd:  # first-order delta method: sd(2**x) = ln 2 * 2**x * sd(x) (owner decision 2026-12-22: kept)
            log2_sd = sd.copy()
            sd = np.log(2.0) * v * sd
    out["value"] = v
    if has_sd:
        out["sd"] = sd
    dropped = []
    if vt in ("intensity", "log2_intensity"):
        keys = [c for c in ("id", "condition", "replicate") if c in out.columns]
        base = decl["baseline"]
        at_text = ("the first time" if base == "first" else "each series' reference time" if isinstance(base, dict)
                   else f"time {base} {decl['time_unit']}")
        steps.append(f"value / value at {at_text}, per series (entity, condition, replicate), raw observations")
        parts = []
        for key, g in out.groupby(keys, sort=False, dropna=False):
            g = g.sort_values("time", kind="stable")
            ref = base.get((str(g["id"].iloc[0]), str(g["condition"].iloc[0]))) if isinstance(base, dict) else base
            at = g.iloc[:0] if ref is None else g.iloc[:1] if ref == "first" else \
                g.loc[np.isclose(g["time"], float(ref) * factor)]
            b = float(at["value"].iloc[0]) if len(at) else np.nan
            if not np.isfinite(b) or b == 0.0:
                dropped.append(list(map(str, key if isinstance(key, tuple) else (key,))))
                continue
            parts.append(g.assign(value=g["value"] / b, **({"sd": g["sd"] / b} if has_sd else {})))
        out = pd.concat(parts, ignore_index=True) if parts else out.iloc[:0]
    n_in = len(out)
    out = out[np.isfinite(out["value"].to_numpy(float)) & np.isfinite(out["time"].to_numpy(float))]
    shown = ({f"{k[0]}|{k[1]}": v for k, v in decl["baseline"].items()} if isinstance(decl["baseline"], dict)
             else decl["baseline"])
    rec = {"source": where, "time_unit": decl["time_unit"], "time_factor_to_min": factor, "value_type": vt,
           "conversion": steps or ["none"], "baseline": shown, "declared_by": decl["declared_by"],
           "rows_in": int(len(df)), "rows_out": int(len(out)), "non_finite_dropped": int(n_in - len(out)),
           "series_without_baseline": dropped,
           "sd": None if not has_sd else {
               "rows": int(np.isfinite(out["sd"].to_numpy(float)).sum()),
               "conversion": {"linear_fc": "none", "log2_fc": "ln 2 * fc * sd (first-order delta method)",
                              "intensity": "sd / the series' reference value (its own sd not propagated)",
                              "log2_intensity": "ln 2 * fc * sd, first-order delta method (the reference "
                                                "value's own sd not propagated)",
                              }.get(vt, "none"),
               "scale": "linear fold change"}}
    if log2_sd is not None:
        big = np.isfinite(log2_sd) & (log2_sd > DELTA_SD_LIMIT)
        rec["sd"]["log2_sd_max"] = float(np.nanmax(log2_sd)) if np.isfinite(log2_sd).any() else None
        rec["sd"]["rows_log2_sd_above_limit"] = int(big.sum())
        if big.any():
            rec["sd"]["warning"] = delta_warning(where, int(big.sum()), float(np.nanmax(log2_sd)))
            logger.warning(rec["sd"]["warning"])
    return out.reset_index(drop=True), rec


#: Above this sd on the log2 scale the first-order delta method (sd(2**x) = ln 2 * 2**x * sd(x)) is a poor
#: approximation (owner decision 2026-12-22: kept, documented, warned above 0.5).
DELTA_SD_LIMIT = 0.5


def delta_warning(where: str, n: int, worst: float) -> str:
    """The warning for rows whose log2 sd exceeds ``DELTA_SD_LIMIT``."""
    return (f"{where}: {n} row(s) have an sd above {DELTA_SD_LIMIT} on the log2 scale (largest {worst:.3g}); the "
            "first-order delta method that carries it to the fold-change scale (ln 2 * fc * sd) is a poor "
            "approximation there. Consider fitting in log space instead: observation_model = \"likelihood\" with "
            "the layer's [[observables]] transformation = \"log\" (docs: Mechanism files, observation noise)")
