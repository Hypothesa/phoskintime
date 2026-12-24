"""The main fit with SciPy's least squares on sbmlsim's problem (``fit_engine = "scipy"``; issue #109).

The problem, the residuals, the Jacobian, the bounds and the start values are those of the sbmlsim engine
(``phoskintime.networkmodel.fit.fit_sbmlsim``): the same PEtab problem, read by sbmlsim, evaluated by sbmlsim-core.
Only the optimizer differs: ``scipy.optimize.least_squares(method="trf")`` in Python instead of sbmlsim-core's trust
region reflective. sbmlsim-core decomposes the augmented Jacobian with a single-threaded one-sided Jacobi SVD at every
step, which dominates a fit of 100 proteins (#109: about 70 s per evaluation, against 7.8 s here); SciPy's TRF uses
LAPACK.

1. ``fit_sbmlsim.write_problem`` writes the run's PEtab problem and ``load_sbmlsim`` reads it;
2. the start values are sbmlsim's (``OptimizationProblem.start_values``: the run's seed and ``fit_sampling``), so
   start k of both engines is the same point;
3. each start runs ``least_squares`` with ``residuals`` and ``optimizer_jacobian`` of the problem in the optimizer's
   space (ℓ = ln θ), the bounds of that space, and ``ftol``/``xtol``/``gtol``/``max_nfev`` of the run
   (``fit_sbmlsim.lsq_options``); starts run side by side in ``cores`` spawned processes, each with its own problem;
4. every start is written as an sbmlsim run (``optimization/scipy_runs/<opid>_run_<k>.json``) as it finishes, so a
   rerun runs only the missing starts and the files read like the sbmlsim engine's;
5. ``fit_sbmlsim.score_repeats`` scores them with PhosKinTime's objective (``multistart_summary.csv``, ``best_fit.csv``).

A start that uses up ``max_nfev`` is ``budget_exhausted``, as in the sbmlsim engine. ``fit_timeout`` does not apply
(SciPy has no time limit); ``fit_algorithm`` must be ``least_square``.

Entry point: ``fit``.

See Also:
    - [SciPy least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
      ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2))
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/fitting/)
"""
from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from phoskintime.config.logconf import setup_logger
from phoskintime.networkmodel.fit import fit_sbmlsim as fs

logger = setup_logger()

PETAB_V1, PETAB_V2 = fs.PETAB_V1, fs.PETAB_V2
RUNS_DIR = "optimization/scipy_runs"
ENGINE = "scipy"


def unsupported(problem_def, eff: dict) -> list[str]:
    """What the run asks for that this engine cannot do: the sbmlsim engine's list, and an algorithm other than
    least squares (SciPy's TRF is the only optimizer here)."""
    from phoskintime.networkmodel.run.options import from_run

    why = fs.unsupported(problem_def, eff)
    algorithm = str(from_run(eff).get("fit_algorithm", "least_square"))
    if algorithm != "least_square":
        why.append(f"fit_algorithm = {algorithm!r} with fit_engine = \"scipy\" (only least_square)")
    return why


def _prepared(yaml_file, settings):
    """sbmlsim's problem of the run, initialised with the fit's settings."""
    from phoskintime.networkmodel.exchange.petab import load_sbmlsim

    problem, _ = load_sbmlsim(yaml_file)
    problem.initialize(settings)
    return problem


def _one_start(yaml_file, settings, k: int, start, lsq: dict, runs_dir) -> int:
    """Fit start ``k`` from ``start`` (model units) and store it as sbmlsim's run ``k``; returns ``k``.

    Runs in a worker process: it builds its own problem (sbmlsim-core's problem is not shared between processes).
    """
    from scipy.optimize import OptimizeResult, least_squares
    from sbmlsim.fit.options import RUN_IN_PYTHON
    from sbmlsim.fit.runner import _store_run

    problem = _prepared(yaml_file, settings)
    lower, upper = (np.asarray(problem.to_scale(b), dtype=float) for b in problem.bounds)
    x0 = np.clip(np.asarray(problem.to_scale(start), dtype=float), lower, upper)
    t0 = time.perf_counter()
    try:
        r = least_squares(problem.residuals, x0, jac=problem.optimizer_jacobian, bounds=(lower, upper),
                          method="trf", **lsq)
        cost = float(problem.cost_least_square(r.x))
        fit = OptimizeResult(x=np.asarray(problem.from_scale(r.x), dtype=float), x0=np.asarray(start, dtype=float),
                             cost=cost, success=bool(r.status > 0) and np.isfinite(cost), status=int(r.status),
                             message=("MaxEvaluations: " if r.status == 0 else "") + str(r.message),
                             nfev=int(r.nfev), njev=int(r.njev or 0), duration=time.perf_counter() - t0)
    except Exception as exc:  # noqa: BLE001 - one failed start is a failed run, as in sbmlsim
        fit = OptimizeResult(x=None, x0=np.asarray(start, dtype=float), cost=float("inf"), success=False, status=-1,
                             message=f"{type(exc).__name__}: {exc}", nfev=0, njev=0,
                             duration=time.perf_counter() - t0)
    _store_run(problem=problem, settings=settings, runs_dir=Path(runs_dir), fit=fit, trajectory=[],
               sid=f"{problem.opid}_run_{k}", run=k, optimizer_of=RUN_IN_PYTHON)
    return k


def fit(problem_def, theta_start, *, output_dir: Path, eff: dict, n_starts: int, seed: int, cores: int,
        rtol: float | None = None, atol: float | None = None) -> dict:
    """Fit the run's problem with SciPy's least squares and record it as PhosKinTime's multistart (module docstring).

    Args:
        problem_def: The finalised ``phoskintime.networkmodel.fit.problem.Problem``.
        theta_start (np.ndarray): Raw start vector (nominal values of the PEtab table, the export's self-check).
        output_dir (Path): The run folder.
        eff (dict): The run's effective settings.
        n_starts (int): Starts of the fit.
        seed (int): Seed of the start values (sbmlsim's sampling).
        cores (int): Starts run side by side (``fit_serial``: one).
        rtol (float | None): Relative tolerance of the integration (default: the run's).
        atol (float | None): Absolute tolerance (default: the run's).

    Returns:
        dict: The keys of ``fit_sbmlsim.fit``.

    Raises:
        RuntimeError: If no start succeeded.
    """
    from dataclasses import replace

    from sbmlsim.fit.options import ObjectiveType
    from sbmlsim.fit.result import OptimizationResult

    from phoskintime.networkmodel.exchange.petab import load_sbmlsim
    from phoskintime.networkmodel.run.options import from_run

    out = Path(output_dir)
    yaml_file, ref = fs.write_problem(problem_def, theta_start, out, eff=eff)
    problem, settings = load_sbmlsim(yaml_file)
    prior_on = problem_def.prior is not None and bool(getattr(problem_def.prior, "active", False))
    objective = ObjectiveType.POSTERIOR if prior_on else ObjectiveType.LIKELIHOOD
    if rtol is None or atol is None:
        from phoskintime.networkmodel.run import config as _run_config

        rc = _run_config.of(problem_def)  # the problem's own settings (issue #115)
        ODE_ABS_TOL, ODE_REL_TOL = rc.ODE_ABS_TOL, rc.ODE_REL_TOL

        rtol = float(ODE_REL_TOL) if rtol is None else rtol
        atol = float(ODE_ABS_TOL) if atol is None else atol
    settings = replace(settings, objective=objective, relative_tolerance=float(rtol), absolute_tolerance=float(atol),
                       **fs.fit_settings(eff))
    problem.initialize(settings)
    opts = from_run(eff)
    starts = problem.start_values(int(n_starts), sampling=fs.run_options(eff)["sampling"], seed=int(seed))
    lsq = fs.lsq_options(eff, len(problem.parameters))
    runs = out / RUNS_DIR
    runs.mkdir(parents=True, exist_ok=True)
    done_before = set()
    if any(runs.glob("*_run_*.json")):
        done_before = {int(r) for r in OptimizationResult.from_directory(runs).df_fits["run"]}
    missing = [k for k in range(int(n_starts)) if k not in done_before]
    workers = 1 if bool(opts.get("fit_serial", False)) else max(1, min(int(cores), len(missing) or 1))
    if float(opts.get("fit_timeout", 0.0) or 0.0) > 0:
        logger.warning("[Fit] scipy: fit_timeout does not apply to SciPy's least squares; it is ignored.")
    t0 = time.perf_counter()
    if missing:
        logger.info("[Fit] scipy: %d starts (%d taken from %s), %s, %d processes; trf, ftol/xtol/gtol %g, max_nfev %s.",
                    len(missing), len(done_before), runs, objective.value, workers, lsq.get("ftol", float("nan")),
                    lsq.get("max_nfev", "scipy's"))
        jobs = [(yaml_file, settings, k, starts[k], lsq, runs) for k in missing]
        if workers == 1:
            for job in jobs:
                _one_start(*job)
        else:
            from phoskintime.common.workers import require_importable_main, single_threaded_children

            require_importable_main("spawn")
            with single_threaded_children(), ProcessPoolExecutor(
                    max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                for _ in pool.map(_one_start, *zip(*jobs)):
                    pass
    df = OptimizationResult.from_directory(runs).df_fits.sort_values("run").reset_index(drop=True)
    runtime = time.perf_counter() - t0
    repeats = [{"start_id": int(r["run"]), "values": {c: r[c] for c in df.columns}, "cost": float(r["cost"]),
                "success": bool(r.get("success", True)), "runtime_seconds": float(r.get("duration", float("nan"))),
                "stop_reason": f"scipy least_squares: {r['message']}" if str(r.get("message", "") or "")
                else "scipy least_squares",
                "budget_exhausted": str(r.get("message", "") or "").startswith("MaxEvaluations")}
               for _, r in df.iterrows()]
    scored = fs.score_repeats(problem_def, repeats, seed=int(seed), output_dir=out, engine=ENGINE, runs_dir=runs)
    logger.info("[Fit] scipy: %d/%d starts succeeded in %.1f s; best start %d, objective %.10g.",
                scored["n_ok"], len(scored["summary"]), runtime, scored["best_start_id"], scored["best_objective"])
    return {**scored, "selection_rule": "lowest PhosKinTime objective", "parallel": f"{workers} processes",
            "resumed": sorted(done_before), "objective": objective.value, "petab": str(yaml_file),
            "reference": ref, "runs_dir": str(runs), "tolerances": {"relative": float(rtol), "absolute": float(atol)},
            "evaluation_budget": {"max_evaluations": fs.evaluation_budget(eff, len(problem.parameters)),
                                  "estimated_parameters": len(problem.parameters),
                                  "rule": "fit_max_evaluations if set, else fit_evaluations_per_parameter x the "
                                          "estimated parameters"},
            "versions": {**fs._versions(), "scipy": __import__("scipy").__version__}}
