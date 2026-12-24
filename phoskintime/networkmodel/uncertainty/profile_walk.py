"""The profile walk with restarts (KNOWN_ISSUES V44; owner decision 2026-12-03). A correctness fix: sbmlsim's walk
re-optimises every point from the previous one only, stays in that valley and returns intervals narrower than the
likelihood allows.

Each side of each parameter is walked from the data-only reference towards its box bound, in the scale of the
optimizer (log10 θ). At every step the other parameters are re-optimised from the previous point's solution (restart 0)
and from ``restarts`` jittered copies of it (normal noise with the standard deviations ``jitter``, in ln θ, taken in
turn; clipped to the bounds), and the best refit is the point. The step is halved while the data term rises by more
than ``max_cost_fraction`` of the threshold (or every refit fails) and doubled while it rises by less than half of
that. A side ends when it has crossed the threshold with at least two points, reaches its bound, fails at the smallest
step or has ``max_points`` points.

All sides move in rounds: the refits of one round run in parallel (across parameters and across restarts) and are
all collected before any side moves, and every start is drawn from a seed of (seed, parameter, side, step, restart).
The profiles therefore do not depend on the number of workers. A refit below the reference by more than
``abort_below`` ends the walk after its round (V30): the caller re-optimises the reference from it and walks again.

Refits are scipy's trust-region reflective least squares (the algorithm and settings of sbmlsim's fit) on the
residuals sbmlsim-core evaluates for the run's data-only PEtab problem, one per process.

Entry points: ``walk`` (the algorithm, on any refit function), ``Refitter`` (the refits of a PEtab problem in a pool
of processes).

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/identifiability/)
    - [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)):
      [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html)
"""
from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

from sbmlsim.progress import activity
from dataclasses import asdict, dataclass, field

import numpy as np

LN10 = math.log(10.0)
SIDES = ("below", "above")


@dataclass(frozen=True)
class WalkSettings:
    """Settings of the walk; steps are in log10 θ, ``jitter`` in ln θ."""

    restarts: int = 8
    jitter: tuple[float, ...] = (0.5, 2.0, 6.0)
    initial_step: float = 0.1
    min_step: float = 0.01
    max_step: float = 1.0
    step_factor: float = 2.0
    max_cost_fraction: float = 0.2
    max_points: int = 100
    tolerance: float = 1e-8  # ftol = xtol = gtol of a refit
    max_nfev: int = 200  # iterations of a refit; one that needs more has failed (a bad start would stall its round)

    def __post_init__(self):
        if self.max_nfev < 1:
            raise ValueError(f"max_nfev must be >= 1, got {self.max_nfev}")
        if self.restarts < 0:
            raise ValueError(f"restarts must be >= 0, got {self.restarts}")
        if self.restarts and not (len(self.jitter) and all(s > 0 for s in self.jitter)):
            raise ValueError(f"jitter must be positive standard deviations, got {self.jitter}")
        if not 0 < self.min_step <= self.initial_step <= self.max_step:
            raise ValueError("steps must satisfy 0 < min_step <= initial_step <= max_step")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["jitter"] = list(self.jitter)
        return d


@dataclass(frozen=True)
class Task:
    """One refit: parameter ``index`` held at ``value``, the others started at ``start`` (both log10 θ)."""

    index: int
    value: float
    start: np.ndarray


@dataclass(frozen=True)
class Refit:
    """Its result: the least-squares cost, the full parameter vector and whether it is a usable optimum."""

    cost: float
    u: np.ndarray
    ok: bool


@dataclass(frozen=True)
class Point:
    """A point of a profile: ``delta`` is the data term above the reference."""

    index: int
    side: str
    u: np.ndarray
    cost: float
    delta: float
    ok: bool
    step_number: int
    best_restart: int
    n_failed: int


@dataclass
class WalkResult:
    """``points`` of every side, why each side ``stopped``, the ``beat`` point (below the reference) if any, and the
    number of refits."""

    points: list = field(default_factory=list)
    stopped: dict = field(default_factory=dict)
    beat: Point | None = None
    n_refits: int = 0


@dataclass
class _Side:
    index: int
    side: str
    u: np.ndarray
    delta: float = 0.0
    step: float = 0.1
    step_number: int = 0
    n_points: int = 0


def jitter_start(u, lower, upper, held: int, jitter, *, seed: int, key: tuple) -> np.ndarray:
    """A jittered copy of ``u`` (log10 θ) for the restart ``key`` = (parameter, side, step, restart); the standard
    deviations ``jitter`` (ln θ) are taken in turn over the restarts, and parameter ``held`` is not moved."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), *map(int, key)]))
    sd = float(jitter[(int(key[-1]) - 1) % len(jitter)]) / LN10
    if math.isinf(sd):  # a start anywhere in the box (log-uniform)
        out = rng.uniform(lower, upper)
    else:
        out = np.clip(np.asarray(u, float) + rng.normal(0.0, sd, size=len(u)), lower, upper)
    out[held] = np.asarray(u, float)[held]
    return out


def walk(refit_many, *, u_ref, lower, upper, indices, cost_ref: float, threshold: float, factor: float, seed: int,
         settings: WalkSettings = WalkSettings(), abort_below: float | None = None) -> WalkResult:
    """Walk both sides of every parameter in ``indices``.

    Args:
        refit_many: ``list[Task] -> list[Refit]`` in the same order.
        u_ref: The reference parameters (log10 θ).
        lower: Lower bounds (log10 θ).
        upper: Upper bounds.
        indices: Parameters to profile.
        cost_ref (float): The refits' cost at the reference.
        threshold (float): Profile threshold on the data term.
        factor (float): cost = factor × data term + constant.
        seed (int): Seed of the restarts.
        settings (WalkSettings): The walk's settings.
        abort_below (float | None): End the walk when a refit's data term is this far below the reference; None: never.

    Returns:
        WalkResult: Points (the reference is not among them), stop reasons, beating point and number of refits.
    """
    u_ref = np.asarray(u_ref, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    out = WalkResult()
    sides = []
    for i in indices:
        for side in SIDES:
            bound = lower[i] if side == "below" else upper[i]
            if abs(u_ref[i] - bound) <= 1e-9:  # no room: the reference sits on the bound
                out.stopped[(int(i), side)] = "bound"
            else:
                sides.append(_Side(int(i), side, u_ref.copy(), step=settings.initial_step))
    max_rise = settings.max_cost_fraction * float(threshold)
    while sides:
        tasks, owners = [], []
        for s in sides:
            s.step_number += 1
            bound = lower[s.index] if s.side == "below" else upper[s.index]
            value = s.u[s.index] + (-s.step if s.side == "below" else s.step)
            value = max(value, bound) if s.side == "below" else min(value, bound)
            for r in range(settings.restarts + 1):
                start = s.u.copy() if r == 0 else jitter_start(
                    s.u, lower, upper, s.index, settings.jitter, seed=seed,
                    key=(s.index, SIDES.index(s.side), s.step_number, r))
                start[s.index] = value
                tasks.append(Task(s.index, float(value), start))
                owners.append((s, r))
        results = refit_many(tasks)
        out.n_refits += len(tasks)
        by_side: dict[int, list] = {}
        for task, (s, r), res in zip(tasks, owners, results):
            by_side.setdefault(id(s), [s, task.value, []])[2].append((r, res))
        still = []
        for s, value, refits in by_side.values():
            good = [(r, f) for r, f in refits if f.ok and math.isfinite(f.cost)]
            at_min = s.step <= settings.min_step * (1 + 1e-12)
            if not good:
                if at_min:
                    out.stopped[(s.index, s.side)] = "failed"
                    out.points.append(Point(s.index, s.side, refits[0][1].u, float("nan"), float("nan"), False,
                                            s.step_number, -1, len(refits)))
                else:
                    s.step = max(settings.min_step, s.step / 2)
                    still.append(s)
                continue
            r, best = min(good, key=lambda g: (g[1].cost, g[0]))
            delta = (best.cost - cost_ref) / factor
            point = Point(s.index, s.side, np.asarray(best.u, float), float(best.cost), float(delta), True,
                          s.step_number, r, len(refits) - len(good))
            beating = abort_below is not None and delta < -float(abort_below)
            if not beating and delta - s.delta > max_rise and not at_min:
                s.step = max(settings.min_step, s.step / 2)
                still.append(s)
                continue
            out.points.append(point)
            s.n_points += 1
            if delta - s.delta < max_rise / 2:
                s.step = min(settings.max_step, s.step * settings.step_factor)
            s.u, s.delta = point.u.copy(), delta
            bound = lower[s.index] if s.side == "below" else upper[s.index]
            if beating:
                out.stopped[(s.index, s.side)] = "below reference"
                if out.beat is None or point.delta < out.beat.delta:
                    out.beat = point
            elif abs(value - bound) <= 1e-12:
                out.stopped[(s.index, s.side)] = "bound"
            elif delta >= threshold and s.n_points >= 2:
                out.stopped[(s.index, s.side)] = "crossed"
            elif s.n_points >= settings.max_points:
                out.stopped[(s.index, s.side)] = "max_points"
            else:
                still.append(s)
        sides = still
        if out.beat is not None:
            for s in sides:
                out.stopped[(s.index, s.side)] = "stopped: below reference elsewhere"
            break
    return out


# ------------------------------------------------------------------------------------------- refits of a PEtab problem
_PROBLEM: dict = {}
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")


def _load(yaml_file: str, rtol: float, atol: float):
    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import _settings

    problem, settings = _settings(yaml_file, rtol=rtol, atol=atol)
    problem.initialize(settings)
    lower = problem.to_scale(np.array([p.lower_bound for p in problem.parameters], float))
    upper = problem.to_scale(np.array([p.upper_bound for p in problem.parameters], float))
    return problem, lower, upper


def _init(yaml_file: str, rtol: float, atol: float, tolerance: float, max_nfev: int):
    problem, lower, upper = _load(yaml_file, rtol, atol)
    _PROBLEM.update(problem=problem, lower=lower, upper=upper, tolerance=tolerance, rtol=rtol, max_nfev=max_nfev)


def _refit(task: Task) -> Refit:
    """Least squares over every parameter but ``task.index`` in the worker's problem."""
    from scipy.optimize import least_squares
    from sbmlsim.fit.optimization import default_diff_step

    problem, lower, upper = _PROBLEM["problem"], _PROBLEM["lower"], _PROBLEM["upper"]
    free = np.arange(len(task.start)) != task.index
    full = np.asarray(task.start, float).copy()
    full[task.index] = task.value

    def residuals(z):
        full[free] = z
        return problem.residuals(full.copy())

    tol = _PROBLEM["tolerance"]
    try:
        sol = least_squares(residuals, full[free].copy(), bounds=(lower[free], upper[free]), method="trf",
                            x_scale=1.0, diff_step=default_diff_step(_PROBLEM["rtol"]), ftol=tol, xtol=tol, gtol=tol,
                            max_nfev=_PROBLEM["max_nfev"])
        r = residuals(sol.x)
        ok = bool(sol.status > 0) and not problem._last_evaluation_failed
        return Refit(cost=float(0.5 * r @ r), u=full.copy(), ok=ok)
    except Exception:  # a refit that cannot be evaluated is a failed restart; the walk counts them
        return Refit(cost=float("nan"), u=np.asarray(task.start, float), ok=False)


class Refitter:
    """The refits of a data-only PEtab problem, in ``workers`` processes (1: in this process). Use as a context
    manager; calling it runs a list of tasks and returns their results in order."""

    def __init__(self, yaml_file, *, rtol: float, atol: float, settings: WalkSettings, workers: int):
        self.args = (str(yaml_file), float(rtol), float(atol), float(settings.tolerance), int(settings.max_nfev))
        self.workers = max(1, int(workers))
        self.pool = None
        self._activity = None   # the walk's activity, opened in __enter__
        self._step = None       # what __call__ advances per refit; None outside the context manager
        problem, self.lower, self.upper = _load(*self.args[:3])
        self.problem = problem
        self.pids = list(problem.pids)

    def cost(self, u) -> float:
        r = self.problem.residuals(np.asarray(u, float))
        return float(0.5 * r @ r)

    def physical(self, u) -> np.ndarray:
        return np.asarray(self.problem.from_scale(np.asarray(u, float)), float)

    def scaled(self, values) -> np.ndarray:
        return np.asarray(self.problem.to_scale(np.asarray(values, float)), float)

    def __enter__(self):
        if self.workers > 1:  # before the environment changes: a refusal here leaves it as it was
            from phoskintime.common.workers import require_importable_main

            require_importable_main("spawn")
        # one BLAS thread per process: the processes are the parallelism
        self._env = {k: os.environ.get(k) for k in _THREAD_VARS}
        os.environ.update({k: "1" for k in _THREAD_VARS})
        if self.workers > 1:
            self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"),
                                            initializer=_init, initargs=self.args)
        else:
            _init(*self.args)
        # The walk is adaptive: how many refits it takes is not known before it ends, so the activity carries no
        # total and counts the refits done. It lives as long as the pool does, which is the walk.
        self._activity = activity("profiles", "walk, refits done", total=None,
                                  workers=max(1, int(self.workers)))
        self._step = self._activity.__enter__()
        return self

    def __exit__(self, *exc):
        if getattr(self, "_activity", None) is not None:
            self._activity.__exit__(*(exc if len(exc) == 3 else (None, None, None)))
            self._activity = self._step = None
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _PROBLEM.clear()
        return False

    def __call__(self, tasks: list[Task]) -> list[Refit]:
        # Advance the walk's activity as each refit returns, so a long walk shows the refits it has done rather
        # than nothing between its steps. Executor.map already yields lazily and in order, which the walk relies
        # on, so iterating it reports arrivals without changing what is returned.
        source = (_refit(t) for t in tasks) if self.pool is None else self.pool.map(_refit, tasks, chunksize=1)
        out = []
        for refit in source:
            out.append(refit)
            if self._step is not None:
                self._step.advance()
        return out

