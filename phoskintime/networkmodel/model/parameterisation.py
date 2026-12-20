"""Optimizer coordinate of the positive model parameters (T1.1, owner DECISIONS_M2 item 3).

"softplus" (default): θ = softplus⁻¹(k), k = softplus(θ) — the coordinate used before T1.1; every call site keeps its
previous implementation in this mode (bit-identical).
"log": θ = ln k, k = exp(θ) — rates and scales optimised on the log scale; bounds are ln of the same physical box,
starts are the same log-uniform physical draws, and priors act on physical values (unchanged).

The mode is global per process: the runner sets it from ``[networkmodel] parameterisation`` / --parameterisation and
records it in metadata.json effective_settings; rebuilds (profiles, posterior) set it from the run's own record
(missing = "softplus"). Entry points: `set_mode`, `set_mode_from_run`, `get_mode`, and the conversions
`to_physical_np` and `to_raw_np`.

Per-parameter coordinates (named parameters, no-hardcoding run phase 1): a ``[[parameters]]`` group of a mechanism
file may set its own ``parameterisation``, one of `KINDS`:

- ``"log"``: θ = ln k; ``"softplus"``: θ = softplus⁻¹(k) (as the modes);
- ``"logit"``: for a parameter bounded on both sides, k = a + (b − a)·σ(θ), σ the logistic function, on the group's
  ``interval = [a, b]`` (the bounds must lie strictly inside it, so the raw bounds are finite).

A group without one follows the run's mode. The problem build sets the `Coordinates` of θ's model part
(``params.init_raw_params``; recorded in ``model_spec/spec.json`` and read back by `set_mode_from_run`). The
conversions then take ``index``: the θ positions of the values converted (None: positions 0, 1, ... -- θ, θ's model
part, or a stack of them along the last axis); a position past the model part follows the mode (the hyperparameters
and σ of the tail). Without overriding groups every conversion is the mode's, bit for bit.

Where the coordinates come from: softplus(x) = ln(1 + eˣ) is a smooth map of the real line onto (0, ∞) (Dugas et
al. 2000); logit u = ln(u / (1 − u)) and its inverse, the logistic function, map a bounded interval to the real line,
the transform Stan uses for a parameter with a lower and an upper bound (Carpenter et al. 2017); the log transform
maps (0, ∞) to the real line. This module only converts between the coordinates; where a prior is placed is
``fit.priors``'s.

References:
    - Softplus: Dugas C., Bengio Y., Bélisle F., Nadeau C., Garcia R. (2000) Incorporating second-order functional
      knowledge for better option pricing. Advances in Neural Information Processing Systems 13 (NIPS 2000).
      https://proceedings.neurips.cc/paper_files/paper/2000/file/44968aece94f667e4095002d140b5896-Paper.pdf
      (conference proceedings, no DOI).
    - Logit transform of a bounded parameter: Carpenter B. et al. (2017) Stan: A probabilistic programming language.
      Journal of Statistical Software 76(1). https://doi.org/10.18637/jss.v076.i01
"""
from __future__ import annotations

import numpy as np

MODES = ("softplus", "log")
#: the coordinates a parameter group may choose (``[[parameters]] parameterisation``)
KINDS = ("log", "softplus", "logit")
_MODE: str | None = None
_COORDS = None  # Coordinates | None: the per-parameter coordinates of the current problem


class Coordinates:
    """The per-parameter coordinates of θ's model part: ``kinds[j]`` ("" = the run's mode, or one of `KINDS`), and
    for logit the interval ``a[j] < b[j]``.

    Attributes:
        kinds (numpy.ndarray): One coordinate per position ("" = the mode).
        a (numpy.ndarray): The lower end of each logit interval (NaN elsewhere).
        b (numpy.ndarray): The upper end of each logit interval (NaN elsewhere).
    """

    def __init__(self, kinds, a=None, b=None):
        """Check and store the coordinates.

        Args:
            kinds (Sequence[str]): One coordinate per θ position ("" or None = the mode, else one of `KINDS`).
            a (Sequence[float] | None): Logit lower ends, one per position (default NaN).
            b (Sequence[float] | None): Logit upper ends, one per position (default NaN).

        Raises:
            ValueError: An unknown coordinate, or a logit position without a finite interval a < b.
        """
        self.kinds = np.asarray([str(k or "") for k in kinds], dtype=object)
        n = len(self.kinds)
        self.a = np.full(n, np.nan) if a is None else np.asarray(a, dtype=np.float64)
        self.b = np.full(n, np.nan) if b is None else np.asarray(b, dtype=np.float64)
        bad = set(self.kinds) - {"", *KINDS}
        if bad:
            raise ValueError(f"parameterisation must be one of {KINDS}, got {sorted(bad)}")
        logit = self.kinds == "logit"
        if np.any(logit & ~(np.isfinite(self.a) & np.isfinite(self.b) & (self.a < self.b))):
            raise ValueError("a logit parameter needs a finite interval a < b")

    def __len__(self):
        return len(self.kinds)

    def overrides(self) -> bool:
        """True if some parameter has its own coordinate.

        Returns:
            bool: Whether any ``kinds`` entry is not "".
        """
        return bool(np.any(self.kinds != ""))

    def record(self) -> dict:
        """The JSON form (model_spec/spec.json ``coordinates``).

        Returns:
            dict: ``kinds``, ``a``, ``b`` as lists (None for NaN).
        """
        return {"kinds": [str(k) for k in self.kinds],
                "a": [None if not np.isfinite(v) else float(v) for v in self.a],
                "b": [None if not np.isfinite(v) else float(v) for v in self.b]}

    @classmethod
    def from_record(cls, rec: dict) -> "Coordinates":
        """Read the JSON form back (`record`).

        Args:
            rec (dict): ``kinds``, ``a``, ``b``.

        Returns:
            Coordinates: The coordinates.
        """
        f = lambda xs: [np.nan if v is None else float(v) for v in xs]  # noqa: E731
        return cls(rec["kinds"], f(rec["a"]), f(rec["b"]))


def set_coordinates(coords) -> None:
    """Set the per-parameter coordinates of the current problem (None or no overrides: the mode for every
    parameter).

    Args:
        coords (Coordinates | None): The coordinates of θ's model part.
    """
    global _COORDS
    _COORDS = coords if coords is not None and coords.overrides() else None


class using_coordinates:  # noqa: N801 (used as ``with using_coordinates(c):``)
    """Context manager: the conversions inside use ``coords`` (a problem's own per-parameter coordinates), and the
    coordinates in effect before are restored on exit. ``coords`` None: the run's mode for every position."""

    def __init__(self, coords):
        self.coords = coords

    def __enter__(self):
        global _COORDS
        self._keep, _COORDS = _COORDS, self.coords
        return self.coords

    def __exit__(self, *exc):
        global _COORDS
        _COORDS = self._keep
        return False


def get_coordinates():
    """The current `Coordinates` (None: every parameter follows the mode).

    Returns:
        Coordinates | None: The coordinates set by `set_coordinates` or `set_mode_from_run`.
    """
    return _COORDS


def raw_in(kind: str, k, interval=()):
    """Raw θ of physical ``k`` in one group's coordinate ``kind`` (one of `KINDS`; "" = the mode's ``to_raw_np``).

    Args:
        kind (str): ``log``, ``softplus``, ``logit`` or "" (the mode).
        k (array-like): Physical values (inside ``interval`` for logit).
        interval (tuple): ``(a, b)`` of a logit group.

    Returns:
        numpy.ndarray: The raw values.

    Raises:
        ValueError: A logit kind without a finite interval a < b.

    Example:
        >>> float(raw_in("logit", 0.5, (0.0, 1.0))[0])
        0.0
    """
    if not kind:
        y = np.asarray(k, dtype=np.float64)
        return np.log(y) if is_log() else y + np.log(-np.expm1(-y))
    global _COORDS
    keep, y = _COORDS, np.atleast_1d(np.asarray(k, dtype=np.float64))
    a, b = (tuple(interval) + (np.nan, np.nan))[:2]
    try:
        _COORDS = Coordinates([kind] * y.size, [a] * y.size, [b] * y.size)
        return _override(np.zeros_like(y), y, None, False)
    finally:
        _COORDS = keep


def _positions(n: int, index):
    if index is None:
        return np.arange(n)
    if isinstance(index, slice):
        start = 0 if index.start is None else int(index.start)
        return np.arange(start, start + n)
    pos = np.atleast_1d(np.asarray(index, dtype=int))
    if pos.size != n:
        raise ValueError(f"index has {pos.size} positions for {n} values")
    return pos


def _override(out, x, index, to_physical: bool, softplus_form: str = "log1p"):
    """``out`` (the mode's conversion of ``x``) with the per-parameter coordinates of the current problem applied."""
    c = _COORDS
    if c is None:
        return out
    scalar = np.ndim(x) == 0
    xs, outs = (np.atleast_1d(x), np.array(np.atleast_1d(out), dtype=np.float64, copy=True))
    pos = _positions(xs.shape[-1], index)
    inside = pos < len(c)
    kinds = np.full(pos.size, "", dtype=object)
    kinds[inside] = c.kinds[pos[inside]]
    for kind in set(kinds) - {""}:
        m = kinds == kind
        v = xs[..., m]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            if kind == "log":
                r = np.exp(v) if to_physical else np.log(v)
            elif kind == "softplus":
                if to_physical:
                    r = np.logaddexp(0.0, v) if softplus_form == "logaddexp" else \
                        np.log1p(np.exp(-np.abs(v))) + np.maximum(v, 0.0)
                else:
                    r = v + np.log(-np.expm1(-v))
            else:  # logit on [a, b]
                a, b = c.a[pos[m]], c.b[pos[m]]
                if to_physical:
                    r = a + (b - a) / (1.0 + np.exp(-v))
                else:
                    u = (v - a) / (b - a)
                    r = np.log(u) - np.log1p(-u)
        outs[..., m] = r
    return outs.reshape(()) if scalar else outs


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
    spec = Path(run_dir) / "model_spec" / "spec.json"
    rec = (json.loads(spec.read_text(encoding="utf-8")).get("coordinates") if spec.is_file() else None)
    set_coordinates(None if not rec else Coordinates.from_record(rec))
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


def to_physical_np(theta, softplus_form: str = "log1p", *, index=None):
    """Return physical value(s) k from raw θ (NumPy, float64).

    In log mode k = exp(θ). In softplus mode each call site keeps the formula it used before T1.1 (bit-identity):
    "log1p" = log1p(exp(-|x|)) + max(x, 0) (BayesianInference, ProfileWorker) or "logaddexp" = logaddexp(0, x)
    (runner, parameter_status).

    Args:
        theta (array-like): Raw optimizer coordinates.
        softplus_form (str): "log1p" (default) or "logaddexp"; ignored in log mode.
        index (None | int | slice | array-like): The θ positions of the values (see the module docstring).

    Returns:
        np.ndarray: Physical values.
    """
    x = np.asarray(theta, dtype=np.float64)
    if is_log():
        out = np.exp(x)
    elif softplus_form == "logaddexp":
        out = np.logaddexp(0.0, x)
    else:
        out = np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    return out if _COORDS is None else _override(out, x, index, True, softplus_form)


def to_raw_np(k, *, index=None):
    """Return raw θ from physical k > 0 (NumPy, float64).

    In log mode θ = ln k; in softplus mode the stable inverse softplus ``k + log(-expm1(-k))``.

    Args:
        k (array-like): Physical values, > 0.
        index (None | int | slice | array-like): The θ positions of the values (see the module docstring).

    Returns:
        np.ndarray: Raw optimizer coordinates.
    """
    y = np.asarray(k, dtype=np.float64)
    out = np.log(y) if is_log() else y + np.log(-np.expm1(-y))
    return out if _COORDS is None else _override(out, y, index, False)
