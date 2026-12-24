"""Profile likelihoods in sbmlsim (owner decision PHASE_FINAL_ADD4: the profiles move to the SBML ecosystem).

The rules are PhosKinTime's (DECISIONS_C1, DECISIONS_C1_FINAL, DECISIONS_C1_REFINE A); sbmlsim computes:

1. Data-only reference (prior off): the run's PEtab problem (``exchange.petab.export_problem``, parameters θ, no
   prior) is refitted in sbmlsim (``run_optimization``, likelihood objective) from θ̂ and from the best kept multistart
   solutions (up to 5, duplicates of θ̂ skipped). The best converged refit is the reference; its data term is f_ref.
2. Threshold: ``utils.profile_threshold`` of the run's observation model, unchanged (linear_fc_mse:
   χ²(1, 0.95) f_ref / n_eff, with n_eff_rule "autocorrelation" the adjusted count, N36; log_fc_gaussian:
   χ²(1, 0.95)/2 nats times the inflation).
3. Profiles from the reference, the other parameters re-optimised at every point. ``profile_walk = "restarts"``
   (default; ``phoskintime.networkmodel.uncertainty.profile_walk``, KNOWN_ISSUES V44): adaptive steps, every step from the previous point and
   from jittered copies of it, in parallel over parameters and restarts. ``"legacy"``:
   ``sbmlsim.fit.identifiability.profile_likelihood`` (previous point only). sbmlsim's threshold is the likelihood ratio
   χ²(1, α)/2 on its cost; the problem is written so that it is PhosKinTime's threshold on the data term: under
   linear_fc_mse the noise has the variance σ̂² = threshold / χ²(1, 0.95) (= f_ref / n_eff), so cost =
   data term / (2 σ̂²) + constant; under log_fc_gaussian (cost = data term + constant) α is chosen with
   χ²(1, α)/2 = threshold.
4. Every point's data term is f_ref + (cost − cost at the reference) / (data_term_factor), the exact relation of the
   PEtab constant (the tests check it against PhosKinTime's objective).
5. Refinement: a point below f_ref − REFERENCE_BEAT_TOL means the reference is not the data-only minimum: the
   reference is refitted from the best such point and the previous reference and every profile is recomputed, at most
   REFINE_MAX_ROUNDS rounds; parameters that still beat it are unstable.

Outputs (the files the identifiability report, the bundle and the analyses read): ``profiles/profile_reference.json``,
``profiles/profile_likelihood_summary.csv`` (one row per point: parameter_name, parameter_index, side,
grid_value_physical, objective_value (data term), delta_objective, convergence_status, success, sbmlsim_cost,
optimized_free_parameters (raw θ, JSON)), ``profiles/profile_likelihood_summary_round<k>.csv``,
``profiles/profile_reference_refinement.json``, ``profiles/profile_walk.json`` (walk, settings, workers, seeds,
refits and why each side stopped), with walk "legacy" ``profiles/sbmlsim_identifiability.json`` (sbmlsim's own result:
intervals and Raue classification on its threshold), and the PEtab problems under ``profiles/petab/``.

Entry point: ``run_profiles``.

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/identifiability/)
    - [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)):
      [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html)
"""
from __future__ import annotations

from phoskintime.networkmodel.fit.noise import is_likelihood

import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.config.logconf import setup_logger

logger = setup_logger()

CHI2_1_95 = 3.841458820694124  # χ²(1, 0.95), as utils.profile_threshold


def select_reference(records):
    """DECISIONS_C1_FINAL item 2: the best (lowest objective) usable refit (status in ``utils.USABLE_STATUSES``, finite
    "f"), or None if no refit is usable."""
    from phoskintime.networkmodel.utils import USABLE_STATUSES

    usable = [r for r in records if r["status"] in USABLE_STATUSES and np.isfinite(float(r["f"]))]
    return min(usable, key=lambda r: float(r["f"])) if usable else None


def _petab(problem_def, theta, folder: Path, *, eff: dict, noise_variance: float = 0.5):
    """Write the data-only PEtab problem at ``theta`` (θ, no ln-parameters) in ``folder``/v1 and v2; returns
    (v2 YAML, the export's reference record)."""
    from phoskintime.networkmodel.exchange.petab import convert, export_problem

    if folder.exists():
        shutil.rmtree(folder)
    ref = export_problem(problem_def, np.asarray(theta, float), folder / "v1", eff=eff, label=str(folder),
                         log_parameters=False, noise_variance=noise_variance)
    return convert(folder / "v1", folder / "v2"), ref


def _settings(yaml_file: Path, *, rtol: float, atol: float):
    from sbmlsim.fit.options import ObjectiveType

    from phoskintime.networkmodel.exchange.petab import load_sbmlsim

    problem, settings = load_sbmlsim(yaml_file)
    return problem, replace(settings, objective=ObjectiveType.LIKELIHOOD, relative_tolerance=float(rtol),
                            absolute_tolerance=float(atol))


def _values(problem_def, raw, pids) -> dict[str, float]:
    """sbmlsim values (SBML ids, physical θ) of the raw vector, for the estimated parameters ``pids``."""
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.exchange.petab import name_map_of

    nm = name_map_of(problem_def)
    phys = np.asarray(P.to_physical_np(np.asarray(raw, float)), float)
    out = {}
    for k, name in enumerate(problem_def.parameter_names):
        pid = nm.get(name) or (f"sigma_{name[6:-1]}" if name.startswith("sigma[") else None)
        if pid in pids:
            out[pid] = float(phys[k])
    return out


def _refit(problem_def, yaml_file, starts, *, out: Path, eff: dict, rtol, atol, cores) -> tuple[list, dict]:
    """Data-only refits in sbmlsim from each (label, raw θ) start; returns (records, label -> raw θ)."""
    from sbmlsim.fit.options import SamplingType
    from sbmlsim.fit.result import OptimizationResult
    from sbmlsim.fit.runner import run_optimization

    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector, lsq_options

    records, thetas = [], {}
    for label, th0 in starts:
        problem, settings = _settings(yaml_file, rtol=rtol, atol=atol)
        pids = {p.pid for p in problem.parameters}
        start = _values(problem_def, th0, pids)
        for p in problem.parameters:
            if p.pid in start:
                p.start_value = min(max(start[p.pid], p.lower_bound), p.upper_bound)
        runs = out / "reference_runs" / label
        if runs.exists():
            shutil.rmtree(runs)
        runs.mkdir(parents=True)
        try:
            run_optimization(problem, settings, size=1, seed=0, n_cores=int(cores), show_progress=False,
                             runs_dir=runs, sampling=SamplingType.START, **lsq_options(eff, len(problem.parameters)))
            r = OptimizationResult.from_directory(runs).df_fits.iloc[0]
            raw = _raw_vector(problem_def, {c: r[c] for c in r.index})
            from phoskintime.networkmodel.fit.fit_sbmlsim import BUDGET_EXHAUSTED

            exhausted = str(r.get("message", "") or "").startswith("MaxEvaluations")  # round 4: its own status
            ok = bool(r.get("success", True)) and math.isfinite(float(r["cost"])) and not exhausted
            f = float(problem_def.value(raw, prior_off=True)) if ok else float("nan")
            records.append({"start": label, "f": f,
                            "status": BUDGET_EXHAUSTED if exhausted else ("converged" if ok else "failed"),
                            "sbmlsim_cost": float(r["cost"]),
                            "stop_reason": f"sbmlsim least_squares: {r.get('message', '')}".rstrip(": "),
                            "f_at_start": float(problem_def.value(np.asarray(th0, float), prior_off=True))})
            thetas[label] = raw
        except Exception as exc:  # recorded, not hidden
            logger.exception("[Profile] sbmlsim reference refit from %s failed", label)
            records.append({"start": label, "f": float("nan"), "status": "failed", "sbmlsim_cost": float("nan"),
                            "stop_reason": repr(exc), "f_at_start": float("nan")})
        logger.info("[Profile] reference start %s: %s", label, records[-1])
    return records, thetas


def _reference(problem_def, starts, *, out: Path, eff: dict, rtol, atol, cores) -> dict:
    """The data-only reference and the threshold (profile_reference.json's content)."""
    from phoskintime.networkmodel.run.options import from_run
    from phoskintime.networkmodel.utils import PROFILE_RULE, PROFILE_RULE_LIKELIHOOD, n_eff_autocorrelation, profile_threshold

    theta_hat = np.asarray(problem_def.theta_hat, float)
    yaml_file, _ = _petab(problem_def, theta_hat, out / "petab" / "reference", eff=eff)
    records, thetas = _refit(problem_def, yaml_file, starts, out=out, eff=eff, rtol=rtol, atol=atol, cores=cores)
    best = select_reference(records)
    from phoskintime.networkmodel.utils import n_eff_from_loss_data

    lam = problem_def.lambdas
    n_eff = int(n_eff_from_loss_data(problem_def.loss_data, problem_def.data_mode,
                                     weights={"protein": lam["protein"], "rna": lam["rna"], "phospho": lam["phospho"],
                                              "prior": 0.0}) or 0)
    th_ref = thetas[best["start"]] if best is not None else theta_hat
    opts = from_run(problem_def.settings)
    obs_model = str(getattr(problem_def.sys, "observation_model", "linear_fc_mse"))
    n_eff_used, inflation, n_eff_ac = n_eff, 1.0, None
    if opts.get("n_eff_rule") == "autocorrelation" and best is not None:
        obj = problem_def.numpy_objective(prior_off=True)
        # several conditions (KNOWN_ISSUES V58): every condition's series is a series of its own, in condition order
        tabs = [part.residual_table(th_ref) for _cid, part, _ov in obj.parts] if hasattr(obj, "parts") \
            else [obj.residual_table(th_ref)]
        series = {}
        for tab in tabs:
            for m, df in tab.items():
                series.setdefault(m, []).extend(g.sort_values("time_index")["residual"].to_numpy()
                                                for _, g in df[df["in_likelihood"]].groupby("series", sort=True))
        n_eff_ac = n_eff_autocorrelation(series)
        inflation, n_eff_used = float(n_eff_ac["total"]["inflation"]), float(n_eff_ac["total"]["n_eff"])
    return {
        "f_ref": float(best["f"]) if best is not None else float("nan"),
        "f_at_theta_hat": float(problem_def.value(theta_hat, prior_off=True)),
        "status": best["status"] if best is not None else "not_usable",
        "usable": best is not None, "converged": best is not None,
        "reference_start": best["start"] if best is not None else None,
        "stop_reason": best["stop_reason"] if best is not None else "",
        "kkt_residual": float("nan"),
        "starts": records, "theta_ref": np.asarray(th_ref, float).tolist(), "theta_hat": theta_hat.tolist(),
        "parameter_names": list(problem_def.parameter_names), "n_eff": n_eff,
        "threshold": profile_threshold(f_ref=best["f"], n_eff=n_eff_used, observation_model=obs_model,
                                       inflation=inflation) if best is not None else float("nan"),
        "rule": PROFILE_RULE_LIKELIHOOD if is_likelihood(obs_model) else PROFILE_RULE,
        "observation_model": obs_model, "n_eff_rule": opts.get("n_eff_rule", "rows"),
        "n_eff_autocorrelation": n_eff_ac, "threshold_inflation": inflation,
        "prior": "off (data-only objective)", "engine": "sbmlsim",
        "note": "reference = best converged data-only sbmlsim refit from theta-hat and the best kept multistart "
                "solutions; threshold NaN when no start is usable: every label is then 'not assessed'"}


def _profiles(problem_def, reference: dict, indices, *, out: Path, eff: dict, rtol, atol, cores):
    """sbmlsim profiles of ``indices`` from the reference; returns (summary DataFrame, sbmlsim result)."""
    from scipy.stats import chi2
    from sbmlsim.fit.identifiability import ProfileSettings, profile_likelihood
    from sbmlsim.fit.parameters import ParameterSet

    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.exchange.petab import name_map_of
    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector

    threshold, f_ref = float(reference["threshold"]), float(reference["f_ref"])
    th_ref = np.asarray(reference["theta_ref"], float)
    linear = not is_likelihood(reference["observation_model"])
    if linear:  # cost = data / (2 σ̂²) + c: sbmlsim's χ²(1, .95)/2 is the threshold on the data term
        s2, alpha = threshold / CHI2_1_95, 0.95
    else:  # cost = data + c: χ²(1, α)/2 = threshold
        s2, alpha = 0.5, float(chi2.cdf(2.0 * threshold, 1))
    yaml_file, ref = _petab(problem_def, th_ref, out / "petab" / "profiles", eff=eff,
                            noise_variance=s2 if linear else 0.5)
    factor = float(ref["data_term_factor"])
    problem, settings = _settings(yaml_file, rtol=rtol, atol=atol)
    pids = [p.pid for p in problem.parameters]
    nm = name_map_of(problem_def)
    names = list(problem_def.parameter_names)
    wanted = {}
    for i in indices:
        name = names[int(i)]
        pid = nm.get(name) or (f"sigma_{name[6:-1]}" if name.startswith("sigma[") else None)
        if pid in pids:
            wanted[pid] = (int(i), name)
        else:
            logger.info("[Profile] %s (index %d) is fixed in this run: no profile.", name, int(i))
    if not wanted:
        raise RuntimeError("None of the requested parameters is estimated: no profile to compute.")
    ps = ParameterSet(sid="reference", values=_values(problem_def, th_ref, set(pids)))
    t0 = time.perf_counter()
    res = profile_likelihood(problem, settings, ps, ProfileSettings(alpha=alpha), pids=list(wanted),
                             n_cores=int(cores), show_progress=False)
    logger.info("[Profile] sbmlsim: %d profiles in %.1f s.", len(res.profiles), time.perf_counter() - t0)
    order = [p.pid for p in res.parameters]
    rows = []
    for pid, prof in res.profiles.items():
        idx, name = wanted[pid]
        centre = float(prof.values[prof.index_optimum])
        cost_ref = float(prof.costs[prof.index_optimum])
        for k in range(len(prof.values)):
            raw = _raw_vector(problem_def, dict(zip(order, prof.paths[k])))
            cost = float(prof.costs[k])
            f = f_ref + (cost - cost_ref) / factor if math.isfinite(cost) else float("nan")
            v = float(prof.values[k])
            rows.append({"parameter_name": name, "parameter_index": idx, "sbmlsim_id": pid,
                         "side": "reference" if k == prof.index_optimum else ("below" if v < centre else "above"),
                         "grid_value_physical": v, "grid_value": float(P.to_raw_np(np.asarray([v]), index=[idx])[0]),
                         "objective_value": f, "delta_objective": f - f_ref,
                         "convergence_status": "converged" if bool(prof.converged[k]) and math.isfinite(cost)
                         else "failed", "success": bool(prof.converged[k]) and math.isfinite(cost),
                         "sbmlsim_cost": cost, "optimized_free_parameters": json.dumps(raw.tolist())})
    return pd.DataFrame(rows), res


def _walk_profiles(problem_def, reference: dict, indices, *, out: Path, eff: dict, rtol, atol, cores, restarts: int,
                   seed: int, abort_below: float | None):
    """The walk with restarts (``phoskintime.networkmodel.uncertainty.profile_walk``) of ``indices`` from the reference; returns (summary
    DataFrame, record of the round)."""
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.uncertainty import profile_walk as W
    from phoskintime.networkmodel.exchange.petab import name_map_of
    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector

    threshold, f_ref = float(reference["threshold"]), float(reference["f_ref"])
    th_ref = np.asarray(reference["theta_ref"], float)
    linear = not is_likelihood(reference["observation_model"])
    noise = threshold / CHI2_1_95 if linear else 0.5  # the legacy walk's problem: cost = factor x data term + c
    yaml_file, ref = _petab(problem_def, th_ref, out / "petab" / "profiles", eff=eff, noise_variance=noise)
    factor = float(ref["data_term_factor"])
    settings = W.WalkSettings(restarts=int(restarts))
    nm = name_map_of(problem_def)
    names = list(problem_def.parameter_names)
    t0 = time.perf_counter()
    with W.Refitter(yaml_file, rtol=rtol, atol=atol, settings=settings, workers=cores) as refits:
        wanted = {}
        for i in indices:
            name = names[int(i)]
            pid = nm.get(name) or (f"sigma_{name[6:-1]}" if name.startswith("sigma[") else None)
            if pid in refits.pids:
                wanted[refits.pids.index(pid)] = (int(i), name, pid)
            else:
                logger.info("[Profile] %s (index %d) is fixed in this run: no profile.", name, int(i))
        if not wanted:
            raise RuntimeError("None of the requested parameters is estimated: no profile to compute.")
        values = _values(problem_def, th_ref, set(refits.pids))
        u_ref = refits.scaled([values[p] for p in refits.pids])
        cost_ref = refits.cost(u_ref)
        result = W.walk(refits, u_ref=u_ref, lower=refits.lower, upper=refits.upper, indices=sorted(wanted),
                        cost_ref=cost_ref, threshold=threshold, factor=factor, seed=seed, settings=settings,
                        abort_below=abort_below)
        reference_point = W.Point(-1, "reference", u_ref, cost_ref, 0.0, True, 0, 0, 0)
        rows = []
        for k in sorted(wanted):
            idx, name, pid = wanted[k]
            for pt in [reference_point] + [q for q in result.points if q.index == k]:
                physical = refits.physical(pt.u)
                raw = _raw_vector(problem_def, dict(zip(refits.pids, physical)))
                v = float(physical[k])
                f = f_ref + pt.delta if pt.ok else float("nan")
                rows.append({"parameter_name": name, "parameter_index": idx, "sbmlsim_id": pid, "side": pt.side,
                             "grid_value_physical": v, "grid_value": float(P.to_raw_np(np.asarray([v]), index=[idx])[0]),
                             "objective_value": f, "delta_objective": f - f_ref,
                             "convergence_status": "converged" if pt.ok else "failed", "success": pt.ok,
                             "sbmlsim_cost": pt.cost, "optimized_free_parameters": json.dumps(raw.tolist()),
                             "step_number": pt.step_number, "best_restart": pt.best_restart,
                             "n_failed_restarts": pt.n_failed})
        stopped = {f"{wanted[i][1]} {side}": why for (i, side), why in sorted(result.stopped.items())}
    record = {"n_refits": result.n_refits, "seconds": round(time.perf_counter() - t0, 1), "stopped": stopped,
              "settings": settings.to_dict()}
    logger.info("[Profile] walk with restarts: %d profiles, %d refits on %d workers in %.1f s.", len(wanted),
                result.n_refits, cores, record["seconds"])
    return pd.DataFrame(rows), record


def plot_profiles(summary, reference: dict, folder: Path) -> None:
    """One PNG per parameter in ``folder``: the data term above the reference over the parameter, and the threshold."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    for name, g in summary[summary["success"]].groupby("parameter_name"):
        g = g.sort_values("grid_value_physical")
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.plot(g["grid_value_physical"], g["delta_objective"], marker="o", ms=3)
        ax.axhline(float(reference["threshold"]), color="tab:red", lw=1, ls="--", label="threshold")
        ax.set(xscale="log", xlabel=name, ylabel="data term - reference")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(folder / f"profile_{''.join(c if c.isalnum() else '_' for c in name)}.png", dpi=130)
        plt.close(fig)


def resolve_cores(cores: int | None) -> int:
    """The number of threads or workers for ``cores``: ``cores``, or all available cores but one for None or 0
    (sbmlsim's ``resolve_n_cores``, which also caps at the available cores). The profiles do not depend on it."""
    from sbmlsim.fit.runner import resolve_n_cores

    return resolve_n_cores(None if not cores else int(cores))


def run_profiles(run_dir, parameter_indices, *, cores: int | None = None, rtol: float | None = None,
                 atol: float | None = None, out_dir=None, walk: str | None = None,
                 restarts: int | None = None) -> dict:
    """Profile likelihoods of a finished fit in sbmlsim (see the module docstring).

    Args:
        run_dir (str | Path): The run folder (model_spec/ with θ̂).
        parameter_indices (list[int]): Parameters to profile (indices into θ).
        cores (int | None): Workers of the walk with restarts, threads of sbmlsim-core otherwise (None: all available
            cores but one, ``resolve_cores``).
        rtol (float | None): Integration tolerances (default: the run's ``[networkmodel.solver]``).
        atol (float | None): Absolute tolerance.
        out_dir (str | Path | None): Where ``profiles/`` and ``plots/profile_likelihood/`` are written: the run folder
            (None: the runner's in-run profiles) or, for a post-hoc analysis, a folder of its own.

        walk (str | None): "restarts" or "legacy" (None: the run's profile_walk).
        restarts (int | None): Restarts per step of walk "restarts" (None: the run's profile_restarts).

    Returns:
        dict: summary (all points), output_dir, reference, refinement, walk (its record: kind, settings, workers,
        seed, rounds) and sbmlsim (sbmlsim's result; None for walk "restarts").

    See Also:
        - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
          [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/identifiability/)
    """
    from phoskintime.networkmodel.fit.problem import load_problem
    from phoskintime.networkmodel.run.run_settings import load_run_settings
    from phoskintime.networkmodel.utils import REFERENCE_BEAT_TOL, REFINE_MAX_ROUNDS, points_beating_reference

    run = Path(run_dir).resolve()
    cores = resolve_cores(cores)
    root = run if out_dir is None else Path(out_dir).resolve()
    out = root / "profiles"
    out.mkdir(parents=True, exist_ok=True)
    eff = load_run_settings(run)
    problem_def = load_problem(run, prior_off=True)
    if rtol is None or atol is None:  # the rebuilt problem's own config (issue #115)
        from phoskintime.networkmodel.run import config as _run_config

        rc = _run_config.of(problem_def)
        rtol = float(rc.ODE_REL_TOL) if rtol is None else rtol
        atol = float(rc.ODE_ABS_TOL) if atol is None else atol
    from phoskintime.networkmodel.run.options import from_run

    opts = from_run(problem_def.settings)
    walk = str(walk or opts["profile_walk"])
    if walk not in ("restarts", "legacy"):
        raise ValueError(f"profile walk must be 'restarts' or 'legacy', got {walk!r}")
    restarts = int(opts["profile_restarts"] if restarts is None else restarts)
    seed = int(eff.get("seed", 42))
    walk_record = {"walk": walk, "workers": cores}
    if walk == "restarts":
        walk_record.update(seed=seed, restarts=restarts, rounds=[],
                           seed_rule="numpy SeedSequence([seed, parameter, side (0 below, 1 above), step, restart])")
    theta_hat = np.asarray(problem_def.theta_hat, float)
    starts = [("theta_hat", theta_hat)]
    extra = problem_def.multistart_solutions
    if extra is not None:
        for k, th in enumerate(np.atleast_2d(extra)[:5]):
            th = np.asarray(th, float)
            if th.shape == theta_hat.shape and not any(np.array_equal(th, s[1]) for s in starts):
                starts.append((f"multistart_rank{k + 1}", th))
    kw = {"out": out, "eff": eff, "rtol": rtol, "atol": atol, "cores": cores}
    reference = _reference(problem_def, starts, **kw)
    (out / "profile_reference.json").write_text(json.dumps(reference, indent=2, default=float), encoding="utf-8")
    if not reference["usable"]:
        raise RuntimeError("No data-only reference refit converged; see profiles/profile_reference.json.")
    history, rounds = [], 0
    while True:
        if walk == "legacy":
            summary, res = _profiles(problem_def, reference, parameter_indices, **kw)
        else:  # a point below the reference ends the round early, except in the last one (V30)
            summary, record = _walk_profiles(problem_def, reference, parameter_indices, restarts=restarts, seed=seed,
                                             abort_below=REFERENCE_BEAT_TOL if rounds < REFINE_MAX_ROUNDS else None,
                                             **kw)
            walk_record["rounds"].append(record)
            walk_record["settings"] = record["settings"]
            res = None
        beat = points_beating_reference(summary, float(reference["f_ref"]))
        history.append({"round": rounds, "f_ref": reference["f_ref"], "reference_status": reference["status"],
                        "reference_start": reference["reference_start"], "n_beating": int(len(beat)),
                        "best_beating_objective": float(beat["objective_value"].iloc[0]) if len(beat) else None,
                        "beating_parameters": sorted(set(beat["parameter_name"])) if len(beat) else []})
        summary.to_csv(out / f"profile_likelihood_summary_round{rounds}.csv", index=False)
        if beat.empty or rounds >= REFINE_MAX_ROUNDS:
            break
        rounds += 1
        best = np.asarray(json.loads(beat["optimized_free_parameters"].iloc[0]), float)
        logger.info("[Profile] Refinement round %d: %d points beat f_ref %.10g by > %g (best %.10g, %s); refitting "
                    "the reference.", rounds, len(beat), reference["f_ref"], REFERENCE_BEAT_TOL,
                    beat["objective_value"].iloc[0], beat["parameter_name"].iloc[0])
        reference = _reference(problem_def, [(f"refine_start{rounds}_1", best),
                                             (f"refine_start{rounds}_2", np.asarray(reference["theta_ref"], float))],
                               **kw)
        (out / "profile_reference.json").write_text(json.dumps(reference, indent=2, default=float), encoding="utf-8")
    refinement = {"rounds": rounds, "max_rounds": REFINE_MAX_ROUNDS, "tolerance": REFERENCE_BEAT_TOL,
                  "unstable_parameters": history[-1]["beating_parameters"], "history": history}
    (out / "profile_reference_refinement.json").write_text(json.dumps(refinement, indent=2), encoding="utf-8")
    summary.to_csv(out / "profile_likelihood_summary.csv", index=False)
    (out / "profile_walk.json").write_text(json.dumps(walk_record, indent=2), encoding="utf-8")
    try:
        if res is None:
            plot_profiles(summary, reference, root / "plots" / "profile_likelihood")
        else:
            from sbmlsim.fit.identifiability import plot_all

            res.to_json(out / "sbmlsim_identifiability.json")
            plot_all(res, root / "plots" / "profile_likelihood")
    except Exception as exc:  # plots are optional
        logger.warning("[Profile] profile plots failed: %s", exc)
    logger.info("[Profile] profiles complete (walk %s): %d points, %d parameters, %d refinement rounds.", walk,
                len(summary), summary["parameter_name"].nunique(), rounds)
    return {"summary": summary, "output_dir": out, "reference": reference, "refinement": refinement,
            "walk": walk_record, "sbmlsim": res}
