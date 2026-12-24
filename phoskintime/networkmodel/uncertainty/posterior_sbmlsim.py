"""The posterior of a networkmodel fit in sbmlsim: the Laplace approximation (owner decision PHASE_FINAL_ADD4: it
replaces the NUTS sampler of LK-2 when the fit ran in sbmlsim).

``sbmlsim.fit.posterior.posterior_laplace`` at the kept repeat of the fit (phoskintime.networkmodel.fit.fit_sbmlsim), on the fit's own
PEtab problem (``problem/petab_v2``: ℓ = ln θ estimated, the priors of the run on ℓ) and objective (the negative log
posterior with an active prior): a multivariate normal of ℓ with the precision J'J/σ² + H_prior at the MAP, i.e. a
log-normal of θ. The observation model must be log_fc_gaussian (LK-2: the legacy data term is no likelihood; the
runner checks it at the start).

Writes to ``out_dir`` (the files the bundle and the reports read):

- posterior.json: sbmlsim's ParameterPosterior (mean and covariance of ℓ, the problems it found);
- posterior_summary.csv: per parameter (θ_j physical, σ_m as ``sigma[m]``) mean, sd, 2.5/50/97.5 % quantiles of the
  log-normal, rhat and ess NaN (no chains), the contraction 1 − Var_post / Var_prior of ln θ_j (prior: the run's prior
  on ℓ truncated at the bounds, as the fit uses it) and its band (``contraction_label``);
- posterior_samples.csv: independent draws of the normal (``chains`` × ``samples``, seeded), physical θ, with a chain
  column (the layout of the NUTS draws);
- posterior_diagnostics.json: method "laplace", the problems sbmlsim reports (a parameter at a bound, an interval past
  a bound), "clean" = no problem, the settings and versions.

Entry point: ``run_posterior``.

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/uncertainty/)
    - [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)):
      [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html)
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.config.logconf import setup_logger

logger = setup_logger()


CONTRACTION_BANDS = ((0.9, "data-determined"), (0.5, "partly determined"), (0.2, "weakly determined"),
                     (-np.inf, "prior-dominated"))


def contraction_label(c: float) -> str:
    """The identifiability band of a posterior contraction 1 − Var_post / Var_prior (``CONTRACTION_BANDS``, the bands
    of the DYNESTYX memo), or "not assessed" when it is not finite."""
    if not np.isfinite(c):
        return "not assessed"
    for lim, label in CONTRACTION_BANDS:
        if c > lim:
            return label
    return CONTRACTION_BANDS[-1][1]


def _prior_variance(row: pd.Series) -> float:
    """Variance of ℓ under the prior of a parameter-table row (PEtab v1, ℓ form), truncated at its bounds."""
    from scipy.stats import truncnorm

    lo, hi = float(row["lowerBound"]), float(row["upperBound"])
    if str(row.get("objectivePriorType", "")) == "normal":
        mu, sd = (float(x) for x in str(row["objectivePriorParameters"]).split(";"))
        return float(truncnorm((lo - mu) / sd, (hi - mu) / sd, loc=mu, scale=sd).var())
    return (hi - lo) ** 2 / 12.0  # uniform over the bounds of ℓ


def rank_tolerance(table: pd.DataFrame, data_precision_max: float, default: float) -> tuple[float, str]:
    """Rank tolerance of the Laplace precision for this problem (sbmlsim refuses a precision whose smallest eigenvalue
    is below ``tolerance`` × its largest one).

    sbmlsim's fixed default (1e-8) also refuses directions that the priors alone constrain when the data precision
    is very large (e.g. an estimated σ_m at its lower bound on noiseless data). The tolerance here accepts a direction
    whose precision is at least half the smallest precision 1/sd² of the run's normal priors on ℓ, relative to the
    largest eigenvalue (data precision plus the largest prior precision); it is never larger than the default. A
    direction that neither the data nor a normal prior constrains has a precision far below that floor and is still
    refused.

    Args:
        table (pd.DataFrame): PEtab v1 parameter table of the fit (ℓ form), indexed by parameterId.
        data_precision_max (float): Largest eigenvalue of the data's Fisher information J'J.
        default (float): sbmlsim's default rank tolerance.

    Returns:
        tuple[float, str]: The tolerance and its rule (for the diagnostics).
    """
    est = table[table["estimate"].astype(int) == 1]
    sds = [float(str(v).split(";")[1]) for k, v in zip(est["objectivePriorType"], est["objectivePriorParameters"])
           if str(k) == "normal"]
    if not sds:
        return default, f"sbmlsim default {default:g} (no normal prior)"
    prec = [1.0 / (s * s) for s in sds]
    tol = 0.5 * min(prec) / (float(data_precision_max) + max(prec))
    tol = min(default, tol)
    return tol, (f"min(sbmlsim default {default:g}, 0.5 x smallest prior precision {min(prec):.4g} / (largest data "
                 f"precision {data_precision_max:.4g} + largest prior precision {max(prec):.4g}))")


def run_posterior(run_dir, out_dir, *, draws: int = 1000, seed: int = 0, cores: int = 1,
                  rtol: float | None = None, atol: float | None = None) -> dict:
    """Laplace posterior of the run's sbmlsim fit (see the module docstring).

    Args:
        run_dir (str | Path): The run folder (problem/petab_v2, optimization/sbmlsim_runs or scipy_runs, best_fit.csv).
        out_dir (str | Path): Output folder (created).
        draws (int): Independent draws written to posterior_samples.csv (``[networkmodel.posterior]
            laplace_draws``; one "chain" 0, the layout the run bundle reads).
        seed (int): Seed of the draws.
        cores (int): Threads of sbmlsim-core.
        rtol (float | None): Integration tolerances (default: the run's ``[networkmodel.solver]``).
        atol (float | None): Absolute tolerance.

    Returns:
        dict: ``summary`` (as posterior_summary.csv), ``diagnostics`` (as posterior_diagnostics.json) and ``posterior``
        (sbmlsim's ParameterPosterior).

    Raises:
        FileNotFoundError: If the run was not fitted in sbmlsim.

    See Also:
        - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
          [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/uncertainty/)
    """
    from importlib.metadata import version

    from sbmlsim.fit.fisher import DEFAULT_RANK_TOLERANCE, fisher_information
    from sbmlsim.fit.options import ObjectiveType
    from sbmlsim.fit.parameters import ParameterSet
    from phoskintime.networkmodel.exchange.petab import load_sbmlsim
    from sbmlsim.fit.posterior import posterior_laplace
    from sbmlsim.fit.result import OptimizationResult

    from phoskintime.networkmodel.fit import fit_sbmlsim as fs
    from phoskintime.networkmodel.exchange.petab import name_map_of
    from phoskintime.networkmodel.fit.problem import load_problem

    run, out = Path(run_dir), Path(out_dir)
    yaml_file = run / fs.PETAB_V2 / "problem.yaml"
    if not yaml_file.is_file():
        raise FileNotFoundError(f"{yaml_file} not found: the Laplace posterior needs the run's sbmlsim fit "
                                "(runs of v0.7.0 and later).")
    out.mkdir(parents=True, exist_ok=True)
    problem_def = load_problem(run)
    if rtol is None or atol is None:  # the rebuilt problem's own config (issue #115)
        from phoskintime.networkmodel.run import config as _run_config

        rc = _run_config.of(problem_def)
        rtol = float(rc.ODE_REL_TOL) if rtol is None else rtol
        atol = float(rc.ODE_ABS_TOL) if atol is None else atol
    prior_on = problem_def.prior is not None and bool(getattr(problem_def.prior, "active", False))
    objective = ObjectiveType.POSTERIOR if prior_on else ObjectiveType.LIKELIHOOD
    problem, settings = load_sbmlsim(yaml_file)
    settings = replace(settings, objective=objective, relative_tolerance=float(rtol), absolute_tolerance=float(atol))

    multistart = json.loads((run / "metadata.json").read_text())["multistart"]
    # the scipy engine stores its starts as sbmlsim runs in a folder of its own (fit_scipy.RUNS_DIR)
    runs = multistart.get("runs_dir", fs.RUNS_DIR) if multistart.get("engine") == "scipy" else fs.RUNS_DIR
    fits = OptimizationResult.from_directory(run / runs).df_fits
    best_id = int(multistart["best_start_id"])
    best = fits[fits["run"] == best_id].iloc[0]
    pids = [p.pid for p in problem.parameters]
    ps = ParameterSet(sid=f"run_{best_id}", values={pid: float(best[pid]) for pid in pids})
    table = pd.read_csv(run / fs.PETAB_V1 / "parameters.tsv", sep="\t").set_index("parameterId")
    fisher = fisher_information(problem, settings, ps, rank_tolerance=1e-300, n_cores=int(cores))
    data_max = float(np.linalg.eigvalsh(np.asarray(fisher.matrix, float)).max())
    tol, tol_rule = rank_tolerance(table, data_max, DEFAULT_RANK_TOLERANCE)
    problem, settings = load_sbmlsim(yaml_file)  # a fresh problem for the posterior (the Fisher call initialised one)
    settings = replace(settings, objective=objective, relative_tolerance=float(rtol), absolute_tolerance=float(atol))
    post = posterior_laplace(problem, settings, ps, rank_tolerance=tol, n_cores=int(cores))
    post.write(out / "posterior.json")
    for msg in post.problems:
        logger.warning("[Posterior] Laplace: %s", msg)

    # names: PhosKinTime's parameter names of the sbmlsim ids (ln_<id> = ln θ)
    nm = {v: k for k, v in name_map_of(problem_def).items()}
    for name in problem_def.parameter_names:
        if name.startswith("sigma["):
            nm[f"sigma_{name[6:-1]}"] = name
    groups = {}
    if problem_def.prior is not None:
        groups = {r["parameter"]: r.get("group", "") for r in problem_def.prior.rows}
    mean, sd = np.asarray(post.mean, float), np.asarray(post.standard_deviations, float)
    z = 1.959963984540054
    rows, names = [], []
    for j, pid in enumerate(post.pids):
        base = pid[3:] if pid.startswith("ln_") else pid
        name = nm.get(base, base)
        if not pid.startswith("ln_"):  # a parameter on its own scale (none in the fit's problem today)
            raise ValueError(f"{pid}: the Laplace summary expects the ℓ = ln θ parameters of the fit's problem")
        mu, s = float(mean[j]), float(sd[j])
        vp = _prior_variance(table.loc[pid])
        c = 1.0 - s * s / vp if vp > 0 else float("nan")
        rows.append({"parameter": name, "group": groups.get(name, "sigma" if name.startswith("sigma[") else ""),
                     "mean": math.exp(mu + s * s / 2), "sd": math.sqrt((math.exp(s * s) - 1) * math.exp(2 * mu + s * s)),
                     "q2.5": math.exp(mu - z * s), "median": math.exp(mu), "q97.5": math.exp(mu + z * s),
                     "rhat": float("nan"), "ess": float("nan"), "contraction": c,
                     "identifiability": contraction_label(c)})
        names.append(name)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "posterior_summary.csv", index=False)

    rng = np.random.default_rng(int(seed))
    n_draws = int(draws)
    sample = np.exp(rng.multivariate_normal(mean, np.asarray(post.covariance, float), size=n_draws, method="eigh"))
    d = pd.DataFrame(sample, columns=names)
    d.insert(0, "chain", np.zeros(n_draws, dtype=int))
    d.to_csv(out / "posterior_samples.csv", index=False)

    diag = {"method": "laplace", "engine": "sbmlsim", "objective": objective.value, "centre": f"sbmlsim run {best_id}",
            "draws": int(n_draws), "seed": int(seed),
            "draws_note": "independent draws of the Laplace normal of ln θ (no Markov chain: R-hat and ESS do not "
                          "apply)",
            "problems": list(post.problems), "clean": not post.problems,
            "max_rhat": None, "min_ess": None, "divergences": None,
            "n_parameters": int(post.k), "rank_tolerance": tol, "rank_tolerance_rule": tol_rule,
            "data_precision_max": data_max, "tolerances": {"relative": float(rtol), "absolute": float(atol)},
            "versions": {p: version(p) for p in ("sbmlsim", "sbmlsim-core")},
            "contraction_prior": "the run's prior on ln θ truncated at the bounds (as the fit uses it)",
            "contraction_bands": "> 0.9 data-determined, 0.5-0.9 partly, 0.2-0.5 weakly, < 0.2 prior-dominated"}
    (out / "posterior_diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    logger.info("[Posterior] Laplace at sbmlsim run %d: %d parameters, %d problems.", best_id, post.k,
                len(post.problems))
    return {"summary": summary, "diagnostics": diag, "posterior": post}
