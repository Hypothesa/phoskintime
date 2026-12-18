"""Optimizer coordinate of the positive model parameters (T1.1, owner DECISIONS_M2 item 3).

"softplus" (default): θ = softplus⁻¹(k), k = softplus(θ) — the coordinate used before T1.1; every call site keeps its
previous implementation in this mode (bit-identical).
"log": θ = ln k, k = exp(θ) — rates and scales optimised on the log scale; bounds are ln of the same physical box,
starts are the same log-uniform physical draws, and priors act on physical values (unchanged).

The mode is global per process: the runner sets it from ``[networkmodel] parameterisation`` / --parameterisation and
records it in metadata.json effective_settings; rebuilds (profiles, posterior) set it from the run's own record
(missing = "softplus"). Entry points: `set_mode`, `set_mode_from_run`, `get_mode`, and the conversions
`to_physical_np` and `to_raw_np`.
"""
from __future__ import annotations

import numpy as np

MODES = ("softplus", "log")
_MODE: str | None = None


def set_mode(mode: str) -> None:
    """Set the process-wide parameterisation mode.

    Args:
        mode (str): "softplus" or "log".

    Raises:
        ValueError: ``mode`` is not one of ``MODES``.
    """
    global _MODE
    if mode not in MODES:
        raise ValueError(f"parameterisation must be one of {MODES}, got {mode!r}")
    _MODE = str(mode)


def set_mode_from_run(run_dir) -> str:
    """Set the mode recorded by a finished run.

    Reads metadata.json effective_settings.parameterisation (missing = "softplus", the coordinate of every run before
    T1.1). Every reader of raw θ from a run folder must call this (review M1: otherwise the CURRENT config decides).

    Args:
        run_dir (str | Path): The run folder.

    Returns:
        str: The mode that was set.
    """
    import json
    from pathlib import Path

    p = Path(run_dir) / "metadata.json"
    eff = (json.loads(p.read_text(encoding="utf-8")).get("effective_settings") or {}) if p.is_file() else {}
    mode = str(eff.get("parameterisation", "softplus"))
    set_mode(mode)
    return mode


def get_mode() -> str:
    """Return the current mode, on first use taking it from ``phoskintime.networkmodel.run.config.PARAMETERISATION``.

    If the config cannot be imported the mode is "softplus".

    Returns:
        str: "softplus" or "log".

    Raises:
        ValueError: The configured parameterisation is not one of ``MODES``.
    """
    global _MODE
    if _MODE is None:
        try:
            from phoskintime.networkmodel.run.config import PARAMETERISATION

            _MODE = str(PARAMETERISATION)
        except Exception:  # pragma: no cover - config not importable in isolation
            _MODE = "softplus"
        if _MODE not in MODES:
            raise ValueError(f"[networkmodel] parameterisation must be one of {MODES}, got {_MODE!r}")
    return _MODE


def is_log() -> bool:
    """Return True if the current mode is "log".

    Returns:
        bool: ``get_mode() == "log"``.
    """
    return get_mode() == "log"


def to_physical_np(theta, softplus_form: str = "log1p"):
    """Return physical value(s) k from raw θ (NumPy, float64).

    In log mode k = exp(θ). In softplus mode each call site keeps the formula it used before T1.1 (bit-identity):
    "log1p" = log1p(exp(-|x|)) + max(x, 0) (BayesianInference, ProfileWorker) or "logaddexp" = logaddexp(0, x)
    (runner, parameter_status).

    Args:
        theta (array-like): Raw optimizer coordinates.
        softplus_form (str): "log1p" (default) or "logaddexp"; ignored in log mode.

    Returns:
        np.ndarray: Physical values.
    """
    x = np.asarray(theta, dtype=np.float64)
    if is_log():
        return np.exp(x)
    if softplus_form == "logaddexp":
        return np.logaddexp(0.0, x)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def to_raw_np(k):
    """Return raw θ from physical k > 0 (NumPy, float64).

    In log mode θ = ln k; in softplus mode the stable inverse softplus ``k + log(-expm1(-k))``.

    Args:
        k (array-like): Physical values, > 0.

    Returns:
        np.ndarray: Raw optimizer coordinates.
    """
    y = np.asarray(k, dtype=np.float64)
    if is_log():
        return np.log(y)
    return y + np.log(-np.expm1(-y))
