"""The main fit with AMICI and pyPESTO (``fit_engine = "pypesto"``; owner decision AMICI_PYPESTO_WIRING).

The same problem as the sbmlsim fit, fitted with exact gradients:

1. ``phoskintime.networkmodel.fit.fit_sbmlsim.write_problem`` writes the run's PEtab problem (``problem/petab_v1``, ℓ = ln θ
   estimated with the run's priors on ℓ; also ``problem/petab_v2``, which the profiles, the Laplace posterior and
   empirical Bayes read afterwards in sbmlsim).
2. ``pypesto.petab.PetabImporter`` compiles the SBML model with AMICI once (``problem/amici_model``, reused by a rerun)
   and builds the objective: the negative log-likelihood, plus the priors of the table when the run has an active
   prior (the negative log posterior), with forward sensitivities (adjoint above ``ADJOINT_ABOVE`` parameters) at the
   run's ``[networkmodel.solver]`` tolerances. Under ``initial_condition_policy = "steady_state_all"`` the
   pre-equilibration integrates to the rest point (the drive held at t0 by the model's ``preeq_flag``).
3. ``n_starts`` repeats with the fides trust-region optimizer from Latin hypercube starts in the bounds of ℓ (log-uniform
   in θ), seeded with ``seed`` (the same scheme as sbmlsim; not the same draws). Each repeat is written to
   ``optimization/pypesto_runs/start_<k>.json`` as soon as its batch of ``cores`` processes ends; a rerun into the same
   folder runs only the missing repeats.
4. Every repeat is scored with PhosKinTime's own objective (``fit_sbmlsim.score_repeats``), so
   ``optimization/multistart_summary.csv``, ``multistart_parameters.csv`` and ``best_fit.csv`` mean the same as with
   sbmlsim (``pypesto_cost`` / ``engine_cost``: pyPESTO's value, which differs from PhosKinTime's objective by a
   constant).

Not supported (``unsupported``): pooling ``fixed_tau`` (a prior correlation, which pyPESTO's priors cannot express), and
whatever the PEtab export refuses. Entry points: ``fit``, ``available``.

See Also:
    - [AMICI](https://github.com/AMICI-dev/AMICI) ([Fröhlich et al. 2021](https://doi.org/10.1093/bioinformatics/btab227)):
      [docs](https://amici.readthedocs.io/en/latest/), [tutorial](https://amici.readthedocs.io/en/latest/python_examples.html)
    - [pyPESTO](https://github.com/ICB-DCM/pyPESTO) ([Schälte et al. 2023](https://doi.org/10.1093/bioinformatics/btad711)):
      [docs](https://pypesto.readthedocs.io/en/latest/), [tutorial](https://pypesto.readthedocs.io/en/latest/example.html)
    - [fides](https://github.com/fides-dev/fides) ([Fröhlich and Sorger 2022](https://doi.org/10.1371/journal.pcbi.1010322)):
      [docs](https://fides-optimizer.readthedocs.io/en/latest/)
    - [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)):
      [docs](https://petab.readthedocs.io/en/latest/), [tutorial](https://petab.readthedocs.io/en/latest/v1/tutorial/tutorial.html)
    - [SUNDIALS CVODE](https://github.com/LLNL/sundials) ([Hindmarsh et al. 2005](https://doi.org/10.1145/1089014.1089020)):
      [docs](https://sundials.readthedocs.io/en/latest/cvode/index.html)
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from phoskintime.config.logconf import setup_logger

logger = setup_logger()

RUNS_DIR = "optimization/pypesto_runs"
MODEL_DIR = "problem/amici_model"
ADJOINT_ABOVE = 100  # parameters above which the adjoint method is used for the gradient


def available() -> str | None:
    """None when AMICI and pyPESTO can be imported, else the reason (for ``phoskintime validate`` and the runner)."""
    try:
        import amici  # noqa: F401
        import fides  # noqa: F401
        import pypesto  # noqa: F401
    except ImportError as exc:
        return (f"fit_engine = \"pypesto\" needs AMICI, pyPESTO and fides ({exc}); run in the amici environment: "
                "pixi run -e amici phoskintime run ...")
    return None


def unsupported(problem_def, eff: dict) -> list[str]:
    """The run settings the pyPESTO fit cannot take; empty if it can fit the run."""
    from phoskintime.networkmodel.fit import fit_sbmlsim

    why = list(fit_sbmlsim.unsupported(problem_def, eff))
    prior = problem_def.prior
    if prior is not None and getattr(prior, "n_hyper", 0):
        why.append("pooling fixed_tau (a prior correlation; pyPESTO's priors are independent)")
    if prior is not None and getattr(prior, "laplacian", None):
        why.append("a [[laplacian]] prior term (a prior correlation; pyPESTO's priors are independent)")
    return why


def _amici_objectives(objective):
    """The AmiciObjective(s) inside a pyPESTO objective (itself or the members of an AggregatedObjective)."""
    if hasattr(objective, "amici_solver"):
        return [objective]
    return [o for o in getattr(objective, "_objectives", []) if hasattr(o, "amici_solver")]


def _call(obj, snake: str, *args):
    """AMICI setter by its snake_case name (AMICI >= 1.0), falling back to camelCase."""
    fn = getattr(obj, snake, None)
    if fn is None:
        parts = snake.split("_")
        fn = getattr(obj, parts[0] + "".join(p.title() for p in parts[1:]))
    return fn(*args)


def build_problem(v1_yaml: Path, model_dir: Path, *, rtol: float, atol: float, max_steps: int, steady: bool):
    """The pyPESTO problem of the run's PEtab v1 problem (AMICI model compiled into ``model_dir`` once).

    Returns:
        tuple: (pypesto.Problem, petab Problem).
    """
    import petab.v1 as petab
    from amici.sim import sundials as ams
    from pypesto.petab import PetabImporter

    pp = petab.Problem.from_yaml(v1_yaml)
    importer = PetabImporter(pp, output_folder=str(model_dir), model_name="phoskintime_model")
    problem = importer.create_problem()
    for obj in _amici_objectives(problem.objective):
        solver, model = obj.amici_solver, obj.amici_model
        _call(solver, "set_relative_tolerance", float(rtol))
        _call(solver, "set_absolute_tolerance", float(atol))
        _call(solver, "set_max_steps", int(max_steps))
        method = ams.SensitivityMethod_adjoint if problem.dim > ADJOINT_ABOVE else ams.SensitivityMethod_forward
        _call(solver, "set_sensitivity_method", method)
        if steady:  # the pre-equilibration integrates (the drive is held at t0 by preeq_flag; no Newton)
            _call(model, "set_steady_state_computation_mode", ams.SteadyStateComputationMode_integrationOnly)
            _call(model, "set_steady_state_sensitivity_mode", ams.SteadyStateSensitivityMode_integrationOnly)
    return problem, pp


def starts(problem, n_starts: int, seed: int) -> np.ndarray:
    """Latin hypercube starts in the bounds of the free parameters (ℓ = ln θ: log-uniform in θ), seeded; start k does
    not depend on which other starts run."""
    lb, ub = np.asarray(problem.lb, float), np.asarray(problem.ub, float)
    rng = np.random.default_rng(int(seed))
    n, d = int(n_starts), lb.size
    u = (np.argsort(rng.random((n, d)), axis=0) + rng.random((n, d))) / n
    return lb + u * (ub - lb)


def full_guesses(problem, x0) -> np.ndarray:
    """Starts of the free parameters (rows of ``starts``) as pyPESTO's full vectors, the form ``set_x_guesses`` takes.

    Each row fills ``problem.x_free_indices``; the parameters the PEtab fixes (``estimate`` = 0) take
    ``problem.x_fixed_vals``. Row by row: ``get_full_vector`` returns an array whose length is already ``dim_full``
    unchanged, which a 2-D array of ``dim_full`` starts would be.
    """
    rows = [np.asarray(problem.get_full_vector(np.asarray(x, float), problem.x_fixed_vals), float) for x in x0]
    return np.vstack(rows) if rows else np.zeros((0, int(problem.dim_full)))


def fit(problem_def, theta_start, *, output_dir: Path, eff: dict, n_starts: int, seed: int, cores: int,
        rtol: float | None = None, atol: float | None = None) -> dict:
    """Fit the run's problem with AMICI and pyPESTO (see the module docstring); the return value is that of
    ``phoskintime.networkmodel.fit.fit_sbmlsim.fit``.

    Raises:
        RuntimeError: If AMICI/pyPESTO are missing, the run has a setting without a pyPESTO form, or every repeat
            failed.

    See Also:
        - [pyPESTO](https://github.com/ICB-DCM/pyPESTO) ([Schälte et al. 2023](https://doi.org/10.1093/bioinformatics/btad711)):
          [docs](https://pypesto.readthedocs.io/en/latest/), [tutorial](https://pypesto.readthedocs.io/en/latest/example.html)
        - [AMICI](https://github.com/AMICI-dev/AMICI) ([Fröhlich et al. 2021](https://doi.org/10.1093/bioinformatics/btab227)):
          [docs](https://amici.readthedocs.io/en/latest/), [tutorial](https://amici.readthedocs.io/en/latest/python_examples.html)
        - [fides](https://github.com/fides-dev/fides) ([Fröhlich and Sorger 2022](https://doi.org/10.1371/journal.pcbi.1010322)):
          [docs](https://fides-optimizer.readthedocs.io/en/latest/)
    """
    reason = available()
    if reason:
        raise RuntimeError(reason)
    import pypesto
    import pypesto.optimize as optimize

    from phoskintime.networkmodel.fit import fit_sbmlsim
    from phoskintime.networkmodel.run import config as _run_config

    rc = _run_config.of(problem_def)  # the problem's own settings (issue #115)
    ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL = rc.ODE_ABS_TOL, rc.ODE_MAX_STEPS, rc.ODE_REL_TOL

    why = unsupported(problem_def, eff)
    if why:
        raise RuntimeError("fit_engine = \"pypesto\" cannot fit this run: " + "; ".join(why))
    rtol = float(ODE_REL_TOL) if rtol is None else float(rtol)
    atol = float(ODE_ABS_TOL) if atol is None else float(atol)
    out = Path(output_dir)
    v2_yaml, ref = fit_sbmlsim.write_problem(problem_def, theta_start, out, eff=eff)
    v1_yaml = out / fit_sbmlsim.PETAB_V1 / "problem.yaml"
    steady = str(getattr(problem_def.sys, "ic_policy", "data")) == "steady_state_all"
    t_build = time.perf_counter()
    problem, _pp = build_problem(v1_yaml, out / MODEL_DIR, rtol=rtol, atol=atol, max_steps=int(ODE_MAX_STEPS),
                                 steady=steady)
    logger.info("[Fit] pyPESTO: AMICI model ready in %.1f s (%d free parameters, %s sensitivities).",
                time.perf_counter() - t_build, problem.dim, "adjoint" if problem.dim > ADJOINT_ABOVE else "forward")
    x0 = starts(problem, n_starts, seed)
    names = list(problem.x_names[i] for i in problem.x_free_indices)
    runs = out / RUNS_DIR
    runs.mkdir(parents=True, exist_ok=True)
    done_before = sorted(int(p.stem.split("_")[1]) for p in runs.glob("start_*.json"))
    missing = [k for k in range(int(n_starts)) if k not in done_before]
    optimizer = optimize.FidesOptimizer(verbose=logging.WARNING)
    engine = pypesto.engine.MultiProcessEngine(n_procs=int(cores)) if int(cores) > 1 \
        else pypesto.engine.SingleCoreEngine()
    t0 = time.perf_counter()
    batch = max(1, int(cores))
    for b in range(0, len(missing), batch):
        ks = missing[b:b + batch]
        problem.set_x_guesses(full_guesses(problem, x0[ks]))
        res = optimize.minimize(problem, optimizer=optimizer, n_starts=len(ks), ids=[str(k) for k in ks],
                                engine=engine, progress_bar=False)
        for r in res.optimize_result.list:
            x = np.asarray(r.x, float)
            free = x[problem.x_free_indices] if x.size == len(problem.x_names) else x
            rec = {"start_id": int(r.id), "x": dict(zip(names, map(float, free))), "fval": float(r.fval),
                   "exitflag": int(r.exitflag) if r.exitflag is not None else None, "message": str(r.message),
                   "n_fval": int(r.n_fval or 0), "n_grad": int(r.n_grad or 0), "time": float(r.time or 0.0),
                   "x0": dict(zip(names, map(float, x0[int(r.id)])))}
            (runs / f"start_{int(r.id)}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        logger.info("[Fit] pyPESTO: starts %s done.", ks)
    runtime = time.perf_counter() - t0
    repeats = []
    for p in sorted(runs.glob("start_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if int(rec["start_id"]) >= int(n_starts):
            continue
        repeats.append({"start_id": int(rec["start_id"]), "values": rec["x"], "cost": float(rec["fval"]),
                        "success": np.isfinite(float(rec["fval"])) and (rec.get("exitflag") is None
                                                                       or int(rec["exitflag"]) >= 0),
                        "runtime_seconds": float(rec.get("time", float("nan"))),
                        "iterations": float(rec.get("n_grad", float("nan"))),
                        "stop_reason": f"fides: {rec.get('message', '')}"[:200]})
    scored = fit_sbmlsim.score_repeats(problem_def, repeats, seed=int(seed), output_dir=out, engine="pypesto",
                                       runs_dir=runs)
    prior_on = problem_def.prior is not None and bool(getattr(problem_def.prior, "active", False))
    logger.info("[Fit] pyPESTO: %d/%d repeats succeeded in %.1f s; best start %d, objective %.10g.", scored["n_ok"],
                len(scored["summary"]), runtime, scored["best_start_id"], scored["best_objective"])
    return {**scored, "selection_rule": "lowest PhosKinTime objective",
            "parallel": f"pyPESTO {type(engine).__name__} ({cores})", "resumed": done_before,
            "objective": "posterior" if prior_on else "likelihood", "petab": str(v2_yaml), "reference": ref,
            "runs_dir": str(runs), "tolerances": {"relative": rtol, "absolute": atol}, "versions": _versions()}


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("amici", "pypesto", "fides", "petab", "sbmlutils"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out
