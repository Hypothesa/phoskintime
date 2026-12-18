"""Baseline (fold-change reference) times and the one fold-change function shared by the fit, the export and the
posterior/profile rebuild (KNOWN_ISSUES N7).

Baseline times are defined once: t = 0 (the first protein / phospho time) for protein and phospho, and the first RNA
time for RNA. Data are scaled to their own value at these times when scaling_method = "fc_start"
(phoskintime.networkmodel.utils.process_and_scale_raw_data); model trajectories are divided by their own value at the same times.
Main entry points: `baseline_times_for`, `baseline_index` and `model_fold_change`; constants ``BASELINE_TIMES``,
``FC_FLOOR`` and ``DATA_BASELINE_NEAR_ZERO``.
"""
from __future__ import annotations

import numpy as np

from phoskintime.networkmodel.run.config import TIME_POINTS_PHOSPHO, TIME_POINTS_PROTEIN, TIME_POINTS_RNA
from phoskintime.networkmodel.utils import _base_idx

BASELINE_TIMES = {
    "protein": float(np.asarray(TIME_POINTS_PROTEIN, dtype=float)[0]),
    "phospho": float(np.asarray(TIME_POINTS_PHOSPHO, dtype=float)[0]),
    "rna": float(np.asarray(TIME_POINTS_RNA, dtype=float)[0]),
}

# Model fold changes use this floor on numerator and denominator (unchanged from the former inline code).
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
    bt = BASELINE_TIMES if baseline_times is None else baseline_times
    return _base_idx(np.asarray(times, dtype=float), float(bt[layer]))


def model_fold_change(values, base):
    """Return the model fold change used by the loss and the exports.

    Numerator and denominator are both floored at ``FC_FLOOR``: ``max(values, FC_FLOOR) / max(base, FC_FLOOR)``.

    Args:
        values (array): Model values.
        base (array): Model values at the baseline time (broadcast against ``values``).

    Returns:
        array: The fold changes.
    """
    return np.maximum(values, FC_FLOOR) / np.maximum(base, FC_FLOOR)


def baseline_times_for(reference: str, time_points: dict, recorded: dict | None = None) -> dict:
    """Return the baseline (fold-change reference) time per layer of a run.

    A rebuild passes the run's ``recorded`` baseline_times (N7 6a), which win. Otherwise, observable_reference
    "baseline_time" (the legacy rule, BASELINE_TIMES for the configured grids): the first time of each layer's grid;
    "control" (LK-1): the first protein time for every layer, the pre-stimulus state at which the model (started at its
    steady state, initial_condition_policy steady_state_all) is the control the data are fold changes against.

    Args:
        reference (str): observable_reference, "baseline_time" or "control".
        time_points (dict): Time grid per layer (``protein``, ``phospho``, ``rna``).
        recorded (dict | None): The run's recorded baseline times; used as given when non-empty.

    Returns:
        dict: layer -> baseline time (float).

    Raises:
        ValueError: ``reference`` is neither "baseline_time" nor "control" (and nothing is recorded).
    """
    if recorded:
        return {k: float(v) for k, v in recorded.items()}
    first = {k: float(np.asarray(time_points[k], dtype=float)[0]) for k in ("protein", "phospho", "rna")}
    if reference == "baseline_time":
        return {"protein": first["protein"], "phospho": first["phospho"], "rna": first["rna"]}
    if reference == "control":
        return {k: first["protein"] for k in ("protein", "phospho", "rna")}
    raise ValueError(f"observable_reference must be 'baseline_time' or 'control', got {reference!r}")
