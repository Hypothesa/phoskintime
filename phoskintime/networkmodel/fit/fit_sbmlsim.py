"""The main fit in sbmlsim (owner decision PHASE_FINAL_ADD4: fitting moves to the SBML ecosystem).

PhosKinTime builds the problem; sbmlsim fits it:

1. ``phoskintime.networkmodel.exchange.petab.export_problem`` writes the run's problem as PEtab v1 at θ_start: the SBML model of
   ``phoskintime.networkmodel.exchange.sbml_model`` (sbmlutils, the fit's right-hand side; Gate 1), the fold-change observables,
   the measurements, the noise of the observation model and the parameter table (bounds, log scale, priors).
2. ``sbmlsim.fit.petab_v2.conversion.convert_v1`` converts it to PEtab v2 and ``from_petab`` reads it as an sbmlsim
   ``OptimizationProblem``.
3. ``sbmlsim.fit.runner.run_optimization`` runs ``n_starts`` repeats (trust region reflective least squares with the
   Jacobian of sbmlsim-core, log-uniform Latin hypercube starts in the bounds, ``cores`` threads); the objective is
   the negative log posterior when the run has an active prior, the negative log-likelihood otherwise. Every repeat
   is written to ``optimization/sbmlsim_runs/`` as it finishes, and a rerun into the same folder runs only the
   repeats that are missing (resumable, D2 P4).
4. Every repeat is mapped back to PhosKinTime's parameter vector and evaluated with PhosKinTime's own objective, so
   ``optimization/multistart_summary.csv``, ``multistart_parameters.csv`` and ``best_fit.csv`` keep their meaning
   (``final_objective`` is PhosKinTime's objective; ``sbmlsim_cost`` is sbmlsim's, which differs from it by the
   PEtab constant).

The likelihood of the PEtab problem equals PhosKinTime's data term plus a constant (``phoskintime_reference.json``,
``constant_offset``); the posterior adds the prior in its PEtab form (``phoskintime.networkmodel.fit.priors.Prior.to_petab``).

Entry point: ``fit``.

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.24731998)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/fitting/)
    - [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (König 2026):
      [docs](https://matthiaskoenig.github.io/sbmlsim-core/), [tutorial](https://matthiaskoenig.github.io/sbmlsim-core/simulating/)
    - [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)):
      [docs](https://petab.readthedocs.io/en/latest/), [tutorial](https://petab.readthedocs.io/en/latest/v1/tutorial/tutorial.html)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from sbmlsim.progress import activity

from phoskintime.config.logconf import setup_logger
from phoskintime.config.progress import shown

logger = setup_logger()

PETAB_V1 = "problem/petab_v1"
PETAB_V2 = "problem/petab_v2"
RUNS_DIR = "optimization/sbmlsim_runs"


def write_problem(problem_def, theta_start, output_dir: Path, *, eff: dict) -> tuple[Path, dict]:
    """Write the run's PEtab v1 and v2 problems (once; an existing v2 problem is kept for a resumed fit).

    Returns:
        tuple[Path, dict]: The PEtab v2 YAML file and the PEtab export's reference record.
    """
    import json

    from phoskintime.networkmodel.exchange.petab import convert, export_problem

    out = Path(output_dir)
    v1, v2 = out / PETAB_V1, out / PETAB_V2
    if (v2 / "problem.yaml").is_file() and (v1 / "phoskintime_reference.json").is_file():
        return v2 / "problem.yaml", json.loads((v1 / "phoskintime_reference.json").read_text())
    # The SBML model and the PEtab problem are written before any repeat starts, so a run that looks idle at the
    # beginning is in here; each step is its own activity rather than one silent block.
    with activity("petab", "PEtab v1 problem (SBML model, conditions, measurements)"):
        ref = export_problem(problem_def, np.asarray(theta_start, dtype=float), v1, eff=eff, label=str(out),
                            log_parameters=True)
    if v2.exists() and any(v2.iterdir()):
        import shutil

        shutil.rmtree(v2)
    with activity("petab", "PEtab v2 conversion"):
        converted = convert(v1, v2)
    return converted, ref


def unsupported(problem_def, eff: dict) -> list[str]:
    """The run settings the sbmlsim fit cannot take (those the PEtab export refuses); empty if it can fit the run."""
    from phoskintime.networkmodel.exchange.petab import refused_settings
    from phoskintime.networkmodel.run.options import from_run

    conditions = tuple(getattr(problem_def, "conditions", ()) or ())
    why = list(refused_settings(eff, from_run(eff), problem_def.prior, conditions=conditions))
    if getattr(problem_def.prior, "dirichlet", None):  # λ option 4 (fit.dirichlet): no PEtab form
        from phoskintime.networkmodel.fit.dirichlet import NETWORK

        sets = ", ".join(f"{t['edge_set']} ({NETWORK.get(t['edge_set'], 'a file set')})"
                         for t in problem_def.prior.dirichlet)
        why.append(f"network weights fitted with a Dirichlet prior on {sets} (λ option 4; PEtab has no Dirichlet "
                   "prior)")
    if len(conditions) > 1:
        # the PEtab problem has one condition each (exchange.petab_conditions); the runner's steps after the fit
        # (profiles, posterior, result tables) are not yet checked with several conditions, so the runner refuses
        ids = ", ".join(str(getattr(c, "id", c)) for c in conditions)
        why.append(f"the input set declares {len(conditions)} conditions ({ids}); the runner's steps after the fit "
                   "are not yet checked with several conditions, so the runner does not fit them (GitHub issue #82). "
                   "Its PEtab problem exports (phoskintime.networkmodel.exchange.petab.export_problem, one condition "
                   "each) and fits through phoskintime.networkmodel.data.conditions.MultiConditionObjective")
    return why


def _raw_vector(problem_def, values: dict[str, float]) -> np.ndarray:
    """PhosKinTime's raw parameter vector of sbmlsim's fitted values: ``ln_<id>`` (ℓ = ln θ, the estimated
    coordinate, see ``export_problem(log_parameters=True)``) or ``<id>`` (θ); fixed parameters stay at θ_start."""
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.exchange.petab import name_map_of

    nm = name_map_of(problem_def)
    raw = np.array(problem_def.theta_start, dtype=float)
    for k, name in enumerate(problem_def.parameter_names):
        pid = nm.get(name) or (f"sigma_{name[6:-1]}" if name.startswith("sigma[") else None)
        if pid is None:
            continue
        if f"ln_{pid}" in values:
            theta = float(np.exp(float(values[f"ln_{pid}"])))
        elif pid in values:
            theta = float(values[pid])
        else:
            continue
        raw[k] = float(np.asarray(P.to_raw_np(np.asarray([theta], dtype=float), index=[k]))[0])
    prior = problem_def.prior
    if prior is not None and prior.n_hyper:  # pooling fixed_tau: mu at its conditional optimum (mu integrated out)
        n_model = max(int(sl.stop) for sl in problem_def.layout.values())
        phys = np.asarray(P.to_physical_np(raw[:n_model]), dtype=float)
        raw[n_model:n_model + prior.n_hyper] = np.asarray(P.to_raw_np(prior.conditional_mu(phys),
                                                                      index=slice(n_model, None)), dtype=float)
    return raw


def lsq_options(eff: dict) -> dict:
    """``ftol``, ``xtol`` and ``gtol`` of sbmlsim's least squares from the run's ``fit_tolerance`` option.

    Only the least-squares optimizer takes them; differential evolution is given none of them.
    """
    from phoskintime.networkmodel.run.options import from_run

    opts = from_run(eff)
    if str(opts.get("fit_algorithm", "least_square")) != "least_square":
        return {}
    tol = float(opts["fit_tolerance"])
    return {"ftol": tol, "xtol": tol, "gtol": tol}


def run_options(eff: dict) -> dict:
    """What the run's options say about ``sbmlsim.fit.runner.run_optimization``: algorithm, sampling, timeout, serial.

    These are sbmlsim's own levers, exposed rather than hard-coded. ``timeout`` is the one that bounds a
    multistart's long tail: a repeat out of time keeps the parameters it reached and is recorded as not
    converged, which costs coverage of one start instead of hours of the whole fit.

    Args:
        eff (dict): The run's effective settings.

    Returns:
        dict: Keyword arguments for ``run_optimization``.
    """
    from sbmlsim.fit.options import OptimizationAlgorithmType, SamplingType

    from phoskintime.networkmodel.run.options import from_run

    opts = from_run(eff)
    out: dict = {
        "algorithm": OptimizationAlgorithmType[str(opts.get("fit_algorithm", "least_square")).upper()],
        "sampling": SamplingType[str(opts.get("fit_sampling", "loguniform_lhs")).upper()],
        "serial": bool(opts.get("fit_serial", False)),
    }
    timeout = float(opts.get("fit_timeout", 0.0) or 0.0)
    if timeout > 0.0:
        out["timeout"] = timeout
    return out


def fit_settings(eff: dict) -> dict:
    """What the run's options say about ``sbmlsim.fit.options.FitSettings``: the loss and the residual.

    Args:
        eff (dict): The run's effective settings.

    Returns:
        dict: Fields for ``dataclasses.replace`` on the problem's settings.
    """
    from sbmlsim.fit.options import LossFunctionType, ResidualType

    from phoskintime.networkmodel.run.options import from_run

    opts = from_run(eff)
    return {"loss_function": LossFunctionType[str(opts.get("fit_loss", "linear")).upper()],
            "residual": ResidualType[str(opts.get("fit_residual", "absolute")).upper()]}


def fit(problem_def, theta_start, *, output_dir: Path, eff: dict, n_starts: int, seed: int, cores: int,
        rtol: float | None = None, atol: float | None = None) -> dict:
    """Fit the run's problem with sbmlsim and record it as PhosKinTime's multistart (see the module docstring).

    Args:
        problem_def: The finalised ``phoskintime.networkmodel.fit.problem.Problem``.
        theta_start (np.ndarray): Raw start vector (nominal values of the PEtab table, the export's self-check).
        output_dir (Path): The run folder.
        eff (dict): The run's effective settings.
        n_starts (int): Repeats of the fit.
        seed (int): Seed of the start values.
        cores (int): Threads of sbmlsim-core.
        rtol (float | None): Relative tolerance of the integration (default: the run's ``[networkmodel.solver]``
            relative_tolerance, the tolerance of the JAX fit; sbmlsim's own default is 1e-6).
        atol (float | None): Absolute tolerance (default: the run's ``absolute_tolerance``).

    Returns:
        dict: ``summary``, ``parameters``, ``best`` (DataFrames), ``best_start_id``, ``output_dir``,
        ``selection_rule``, ``parallel``, ``resumed``, ``objective``, ``petab`` (the v2 YAML file) and
        ``reference`` (the PEtab export's record), as ``BayesianInference.run_multistart`` returns them.

    Raises:
        RuntimeError: If no repeat succeeded.

    See Also:
        - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.24731998)):
          [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/fitting/)
    """
    from dataclasses import replace

    from sbmlsim.fit.options import ObjectiveType
    from phoskintime.networkmodel.exchange.petab import load_sbmlsim
    from sbmlsim.fit.result import OptimizationResult
    from sbmlsim.fit.runner import run_optimization

    out = Path(output_dir)
    yaml_file, ref = write_problem(problem_def, theta_start, out, eff=eff)
    problem, settings = load_sbmlsim(yaml_file)
    prior_on = problem_def.prior is not None and bool(getattr(problem_def.prior, "active", False))
    objective = ObjectiveType.POSTERIOR if prior_on else ObjectiveType.LIKELIHOOD
    if rtol is None or atol is None:
        from phoskintime.networkmodel.run.config import ODE_ABS_TOL, ODE_REL_TOL

        rtol = float(ODE_REL_TOL) if rtol is None else rtol
        atol = float(ODE_ABS_TOL) if atol is None else atol
    settings = replace(settings, objective=objective, relative_tolerance=float(rtol), absolute_tolerance=float(atol),
                       **fit_settings(eff))
    runs = out / RUNS_DIR
    runs.mkdir(parents=True, exist_ok=True)
    done_before = set()
    if any(runs.glob("*_run_*.json")):
        prev = OptimizationResult.from_directory(runs)
        done_before = {int(r) for r in prev.df_fits["run"]}
    missing = [k for k in range(int(n_starts)) if k not in done_before]
    t0 = time.perf_counter()
    if missing:
        logger.info("[Fit] sbmlsim: %d repeats (%d taken from %s), %s, %d threads.", len(missing),
                    len(done_before), runs, objective.value, cores)
        logger.info("[Fit] sbmlsim: %s, starts drawn %s, loss %s, residual %s%s.",
                    run_options(eff)["algorithm"].name.lower(), run_options(eff)["sampling"].name.lower(),
                    fit_settings(eff)["loss_function"].name.lower(), fit_settings(eff)["residual"].name.lower(),
                    f", timeout {run_options(eff)['timeout']:g} s" if "timeout" in run_options(eff) else "")
        run_optimization(problem, settings, size=int(n_starts), seed=int(seed), n_cores=int(cores),
                         show_progress=shown(eff.get("progress")), runs_dir=runs, indices=missing,
                         **run_options(eff), **lsq_options(eff))
    result = OptimizationResult.from_directory(runs)
    df = result.df_fits.sort_values("run").reset_index(drop=True)
    runtime = time.perf_counter() - t0

    repeats = [{"start_id": int(r["run"]), "values": {c: r[c] for c in df.columns}, "cost": float(r["cost"]),
                "success": bool(r.get("success", True)), "runtime_seconds": float(r.get("duration", float("nan"))),
                "stop_reason": "sbmlsim least_squares"} for _, r in df.iterrows()]
    scored = score_repeats(problem_def, repeats, seed=int(seed), output_dir=out, engine="sbmlsim", runs_dir=runs)
    logger.info("[Fit] sbmlsim: %d/%d repeats succeeded in %.1f s; best start %d, objective %.10g.",
                scored["n_ok"], len(scored["summary"]), runtime, scored["best_start_id"], scored["best_objective"])
    return {**scored, "selection_rule": "lowest PhosKinTime objective", "parallel": f"sbmlsim-core threads ({cores})",
            "resumed": sorted(done_before), "objective": objective.value, "petab": str(yaml_file),
            "reference": ref, "runs_dir": str(runs), "tolerances": {"relative": float(rtol), "absolute": float(atol)},
            "versions": _versions()}


def score_repeats(problem_def, repeats: list[dict], *, seed: int, output_dir: Path, engine: str, runs_dir) -> dict:
    """Score the repeats of a fit with PhosKinTime's own objective and write optimization/multistart_summary.csv,
    multistart_parameters.csv and best_fit.csv (shared by every fit engine, so the files mean the same whichever
    engine fitted).

    Args:
        problem_def: The run's ``phoskintime.networkmodel.fit.problem.Problem``.
        repeats (list[dict]): Per repeat: ``start_id``, ``values`` ({PEtab parameter id: fitted value}; ``ln_<id>``
            for ℓ = ln θ), ``cost`` (the engine's objective), ``success``, ``runtime_seconds``, ``stop_reason``.
        seed (int): The fit's seed (recorded per repeat as seed + start_id).
        output_dir (Path): The run folder.
        engine (str): "sbmlsim" or "pypesto": the engine's cost is written as ``<engine>_cost`` and ``engine_cost``.
        runs_dir: The engine's folder of repeats (for the message when every repeat failed).

    Returns:
        dict: ``summary``, ``parameters``, ``best`` (DataFrames), ``best_start_id``, ``best_objective``, ``n_ok`` and
        ``output_dir`` (the optimization folder).

    Raises:
        RuntimeError: If no repeat succeeded.
    """
    names = list(problem_def.parameter_names)
    rows, prow = [], []
    for r in sorted(repeats, key=lambda x: int(x["start_id"])):
        sid_ = int(r["start_id"])
        raw = _raw_vector(problem_def, r["values"])
        success = bool(r["success"]) and np.isfinite(float(r["cost"]))
        f = float(problem_def.value(raw)) if success else float("nan")
        # PhosKinTime's own check of the repeat (PHASE_FINAL_ADD7 item 11): under steady_state_all the objective is
        # NaN when the rest point fails PhosKinTime's residual, positivity or stability rule
        success = success and np.isfinite(f)
        rows.append({"start_id": sid_, "seed": int(seed) + sid_, "final_objective": f,
                     f"{engine}_cost": float(r["cost"]), "engine_cost": float(r["cost"]), "success": success,
                     "convergence_status": "converged" if success else "failed", "optimizer_success": success,
                     "accepted": success, "runtime_seconds": float(r.get("runtime_seconds", float("nan"))),
                     "number_of_iterations": float(r.get("iterations", float("nan"))),
                     "stop_reason": str(r.get("stop_reason", ""))})
        rec = {"start_id": sid_, "seed": int(seed) + sid_, "success": success}
        rec.update({name: float(raw[k]) for k, name in enumerate(names)})
        prow.append(rec)
    summary, params = pd.DataFrame(rows), pd.DataFrame(prow)
    ok = summary[summary["success"]]
    optim = Path(output_dir) / "optimization"
    optim.mkdir(parents=True, exist_ok=True)
    if ok.empty:
        summary.to_csv(optim / "multistart_summary.csv", index=False)
        raise RuntimeError(f"All {len(summary)} {engine} repeats failed; see {runs_dir}.")
    best = int(ok.sort_values("final_objective").iloc[0]["start_id"])
    summary["selected_best"] = summary["start_id"] == best
    params["selected_best"] = params["start_id"] == best
    best_df = params[params["selected_best"]].copy()
    summary.to_csv(optim / "multistart_summary.csv", index=False)
    params.to_csv(optim / "multistart_parameters.csv", index=False)
    best_df.to_csv(optim / "best_fit.csv", index=False)
    return {"summary": summary, "parameters": params, "best": best_df, "best_start_id": best, "output_dir": optim,
            "best_objective": float(summary.loc[summary["selected_best"], "final_objective"].iloc[0]),
            "n_ok": int(len(ok))}


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("sbmlsim", "sbmlsim-core", "sbmlutils", "libroadrunner"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def fit_once(problem_def, theta_start, folder: Path, *, eff: dict, cores: int = 1, posterior: bool = False,
             rtol: float | None = None, atol: float | None = None) -> dict:
    """One sbmlsim fit of the run's problem started at raw ``theta_start`` (no sampling): the likelihood (data-only;
    ``posterior`` False) or the posterior objective. 

    Returns:
        dict: ``theta`` (raw), ``success``, ``sbmlsim_cost``, ``objective`` (PhosKinTime's objective at ``theta``:
        data-only for the likelihood) and ``terms`` (its breakdown).
    """
    import shutil
    from dataclasses import replace

    from sbmlsim.fit.options import ObjectiveType, SamplingType
    from sbmlsim.fit.result import OptimizationResult
    from sbmlsim.fit.runner import run_optimization

    from phoskintime.networkmodel.exchange.petab import convert, export_problem, load_sbmlsim
    from phoskintime.networkmodel.fit.objective_np import Objective

    if rtol is None or atol is None:
        from phoskintime.networkmodel.run.config import ODE_ABS_TOL, ODE_REL_TOL

        rtol = float(ODE_REL_TOL) if rtol is None else rtol
        atol = float(ODE_ABS_TOL) if atol is None else atol
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    export_problem(problem_def, np.asarray(theta_start, float), folder / "v1", eff=eff, label=str(folder),
                   log_parameters=True)
    problem, settings = load_sbmlsim(convert(folder / "v1", folder / "v2"))
    settings = replace(settings, objective=ObjectiveType.POSTERIOR if posterior else ObjectiveType.LIKELIHOOD,
                       relative_tolerance=float(rtol), absolute_tolerance=float(atol))
    run_optimization(problem, settings, size=1, seed=0, n_cores=int(cores),
                     show_progress=shown(eff.get("progress")),
                     runs_dir=folder / "runs", sampling=SamplingType.START, **lsq_options(eff))
    row = OptimizationResult.from_directory(folder / "runs").df_fits.iloc[0]
    theta = _raw_vector(problem_def, {c: row[c] for c in row.index})
    terms = Objective(problem_def, prior_off=not posterior).terms(theta)
    return {"theta": theta, "success": bool(row.get("success", True)) and np.isfinite(float(row["cost"])),
            "sbmlsim_cost": float(row["cost"]), "objective": float(terms["objective"]),
            "terms": {k: float(v) for k, v in terms["breakdown"].items()}}
