"""Baseline (fold-change reference) times and the one fold-change function shared by the fit, the export and the
posterior/profile rebuild (KNOWN_ISSUES N7).

Baseline times are defined once: t = 0 (the first protein / phospho time) for protein and phospho, and the first RNA
time for RNA. Data are scaled to their own value at these times when scaling_method = "fc_start"
(phoskintime.networkmodel.utils.process_and_scale_raw_data); model trajectories are divided by their own value at the same times.
Main entry points: `baseline_times_for`, `baseline_index`, `model_fold_change`, `fc_floor_of` and
`rna_reference_time_of`; constants ``BASELINE_TIMES``, ``FC_FLOOR`` and ``DATA_BASELINE_NEAR_ZERO``.

Two of these are run settings (no-hardcoding phase 2), with today's values as their defaults:
``[networkmodel] fc_floor`` (default ``FC_FLOOR`` = 1e-12, the floor of every model fold change) and
``[networkmodel] rna_reference_time`` (default empty: the first RNA time, or the first protein time under
observable_reference "control"; a number: the time the model's mRNA fold change is taken against).
"""
from __future__ import annotations

import numpy as np

from phoskintime.networkmodel.run import config as _run_config
from phoskintime.networkmodel.utils import _base_idx


def baseline_times_of(rc=None) -> dict:
    """The first time of each layer's grid in the config ``rc`` (default: the current one; issue #115)."""
    rc = _run_config.current() if rc is None else rc
    return {"protein": float(np.asarray(rc.TIME_POINTS_PROTEIN, dtype=float)[0]),
            "phospho": float(np.asarray(rc.TIME_POINTS_PHOSPHO, dtype=float)[0]),
            "rna": float(np.asarray(rc.TIME_POINTS_RNA, dtype=float)[0])}


def __getattr__(name):
    """``BASELINE_TIMES``: `baseline_times_of` of the current config, read when it is used (not at import)."""
    if name == "BASELINE_TIMES":
        return baseline_times_of()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Model fold changes use this floor on numerator and denominator (unchanged from the former inline code). The default
# of the run setting fc_floor (a run reads its own: ``fc_floor_of``).
FC_FLOOR = 1e-12
# Data baselines with |value| below this (or not finite) are not divided by: the series is skipped and counted.
# 1e-12, the value in effect since N7 (a code constant since v0.7.0; the key fc_baseline_near_zero was removed).
DATA_BASELINE_NEAR_ZERO = 1e-12


def baseline_index(times, layer: str, baseline_times=None):
    """Return the index of the baseline time of ``layer`` in ``times`` (the nearest grid time).

    Args:
        times (array-like): Time grid.
        layer (str): "protein", "phospho" or "rna".
        baseline_times (dict | None): Overrides the configured ``BASELINE_TIMES`` (a rebuild passes the run's recorded
            values).

    Returns:
        np.int32: Index of the time in ``times`` nearest to the layer's baseline time.
    """
    bt = baseline_times_of() if baseline_times is None else baseline_times
    return _base_idx(np.asarray(times, dtype=float), float(bt[layer]))


def model_fold_change(values, base, floor: float = FC_FLOOR):
    """Return the model fold change used by the loss and the exports.

    Numerator and denominator are both floored: ``max(values, floor) / max(base, floor)``.

    Args:
        values (array): Model values.
        base (array): Model values at the baseline time (broadcast against ``values``).
        floor (float): The floor (the run's ``fc_floor``; default ``FC_FLOOR``).

    Returns:
        array: The fold changes.
    """
    return np.maximum(values, floor) / np.maximum(base, floor)


def fc_floor_of(obj=None) -> float:
    """The fold-change floor of a run: ``obj.fc_floor`` (a System, an Index or the loss data's ``fc_floor``), else
    ``FC_FLOOR``."""
    if obj is None:
        return FC_FLOOR
    from collections.abc import Mapping

    value = obj.get("fc_floor") if isinstance(obj, Mapping) else getattr(obj, "fc_floor", None)
    return FC_FLOOR if value is None else float(value)


def rna_reference_time_of(value, time_points: dict, scaling_method: str | None = None):
    """The run setting ``rna_reference_time`` as a time, or None (today's rule, ``baseline_times_for``).

    Args:
        value: The setting: "" or None (today's rule) or a number (a time of one of the grids, in min).
        time_points (dict): Time grid per layer (``protein``, ``phospho``, ``rna``).
        scaling_method (str | None): The run's data scaling; "fc_start" scales the RNA data to their first time, so
            the model's mRNA reference must be that time too (checked when given).

    Returns:
        float | None: The time, or None for the default rule.

    Raises:
        ValueError: The value is not a number, not a time of the grids, or contradicts fc_start scaling.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        t = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"rna_reference_time must be empty or a time in min, got {value!r}") from None
    grid = sorted({float(x) for k in ("protein", "phospho", "rna") for x in np.asarray(time_points[k], dtype=float)})
    if t not in grid:
        raise ValueError(f"rna_reference_time = {t!r} is not a time of the observation grids ({grid}); the mRNA "
                         "fold change is taken against the model at one of them")
    first_rna = float(np.asarray(time_points["rna"], dtype=float)[0])
    if scaling_method == "fc_start" and t != first_rna:
        raise ValueError(f"rna_reference_time = {t!r} with scaling_method = 'fc_start': the RNA data are scaled to "
                         f"their first time ({first_rna!r}), so the model's mRNA reference must be that time; use "
                         "scaling_method = 'none' for data that are fold changes against another time")
    return t


def observable_baselines(observables, baseline_times: dict, time_points: dict, scaling_method: str | None = None) \
        -> dict:
    """The baseline times with each ``[[observables]] baseline`` (a fold-change layer's own time) in place.

    Args:
        observables: The model's ``model.observables.Observables``.
        baseline_times (dict): The run's (``baseline_times_for``).
        time_points (dict): The observation grids.
        scaling_method (str | None): The data scaling; "fc_start" scales a layer to its first time, so a baseline
            must be that time.

    Raises:
        ValueError: A baseline that is not a time of the grids, or that contradicts fc_start.
    """
    out = observables.baseline_times(baseline_times) if observables is not None else dict(baseline_times)
    grid = sorted({float(x) for k in ("protein", "phospho", "rna") for x in np.asarray(time_points[k], dtype=float)})
    for o in getattr(observables, "entries", ()) or ():
        if o.baseline is None:
            continue
        key = "rna" if o.layer == "mrna" else o.layer
        if float(o.baseline) not in grid:
            raise ValueError(f"[[observables]] {o.layer!r}: baseline = {o.baseline!r} is not a time of the observation "
                             f"grids ({grid})")
        first = float(np.asarray(time_points[key], dtype=float)[0])
        if scaling_method == "fc_start" and float(o.baseline) != first:
            raise ValueError(f"[[observables]] {o.layer!r}: baseline = {o.baseline!r} with scaling_method = 'fc_start'"
                             f": the data are scaled to their first time ({first!r}); use scaling_method = 'none' for "
                             "data that are fold changes against another time")
    return out


def baseline_times_for(reference: str, time_points: dict, recorded: dict | None = None, *,
                       rna_reference_time: float | None = None) -> dict:
    """Return the baseline (fold-change reference) time per layer of a run.

    A rebuild passes the run's ``recorded`` baseline_times (N7 6a), which win. Otherwise, observable_reference
    "baseline_time" (the legacy rule, BASELINE_TIMES for the configured grids): the first time of each layer's grid;
    "control" (LK-1): the first protein time for every layer, the pre-stimulus state at which the model (started at its
    steady state, initial_condition_policy steady_state_all) is the control the data are fold changes against.

    Args:
        reference (str): observable_reference, "baseline_time" or "control".
        time_points (dict): Time grid per layer (``protein``, ``phospho``, ``rna``).
        recorded (dict | None): The run's recorded baseline times; used as given when non-empty.
        rna_reference_time (float | None): The run setting ``rna_reference_time`` (``rna_reference_time_of``): the
            RNA baseline time in place of the rule's; None keeps the rule.

    Returns:
        dict: layer -> baseline time (float).

    Raises:
        ValueError: ``reference`` is neither "baseline_time" nor "control" (and nothing is recorded).
    """
    if recorded:
        return {k: float(v) for k, v in recorded.items()}
    first = {k: float(np.asarray(time_points[k], dtype=float)[0]) for k in ("protein", "phospho", "rna")}
    if reference == "baseline_time":
        out = {"protein": first["protein"], "phospho": first["phospho"], "rna": first["rna"]}
    elif reference == "control":
        out = {k: first["protein"] for k in ("protein", "phospho", "rna")}
    else:
        out = None
    if out is not None:
        if rna_reference_time is not None:
            out["rna"] = float(rna_reference_time)
        return out
    raise ValueError(f"observable_reference must be 'baseline_time' or 'control', got {reference!r}")
