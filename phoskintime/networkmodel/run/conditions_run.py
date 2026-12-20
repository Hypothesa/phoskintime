"""A run over several experimental conditions (GitHub issue #82, KNOWN_ISSUES V49): what the runner does with them.

The fit itself needs nothing here: both engines fit the run's PEtab problem, which ``exchange.petab.export_problem``
writes with one conditions-table row per condition (``exchange.petab_conditions``), and they score every repeat with
the problem's own objective, which for several conditions is
``phoskintime.networkmodel.data.conditions.MultiConditionObjective`` (every kinetic parameter shared). This module is
what comes after: every step of the runner either works per condition or is refused before the fit, so that nothing
treats several conditions as one trajectory.

=====================================  ===============================================================================
step after the fit                     with several conditions
=====================================  ===============================================================================
fit, multistart summaries, best fit    unchanged: the objective is the sum over the conditions (θ is shared)
fit.json, model_spec, picked/scalar    the summed objective; ``per_condition`` terms in fit.json and in
objectives                             ``conditions/<id>/picked_objectives.json``
model_trajectories.csv                 one block per condition, column ``condition`` (bundle ``trajectories``)
model_trajectories_dense.csv           one block per condition, column ``condition`` (bundle ``trajectories_dense``)
metrics (bundle)                       pooled and per condition, from the ``condition`` column
Fréchet distances                      per condition (``conditions/frechet_by_condition.csv``); the selection row of
                                       ``optimization/frechet_selection.csv`` is their sum
residuals, goodness of fit,            per condition, in ``conditions/<id>/`` (the condition's own System, drive,
kinase activities, dense drive,        initial state and perturbations at θ̂)
S rates, trajectory features,
initial state, kinase inputs,
network diagnostics
steady state (14 days)                 per condition, ``conditions/<id>/steady_state_summary/``; the bundle's
                                       ``steady_state`` and ``kinase_activity`` tables have no condition column, so
                                       a multi-condition bundle lists them in ``missing``
parameter tables, parameter status     the shared θ̂ (unchanged)
fitted model (model/model.xml)         the merged SBML of the PEtab export at θ̂, with ``model/conditions.tsv``
the bundle                             condition columns and manifest ``conditions`` (contract ≥ 1.3)
profiles, Laplace, MCMC, empirical     refused (``refused_steps``): each names the setting to turn off
Bayes, sensitivity, time-resolved
export, standards/web-app exports,
normalize_fc_steady, data-driven TFs,
steady_state_all
=====================================  ===============================================================================

With one condition nothing here runs: ``is_multi`` is False and the runner takes its single-condition path, which is
unchanged.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

#: The run's folder of per-condition outputs: ``<run>/conditions/<condition id>/``.
FOLDER = "conditions"
#: The Fréchet distances per condition (``<run>/conditions/frechet_by_condition.csv``).
FRECHET_FILE = "frechet_by_condition.csv"


def is_multi(problem_def) -> bool:
    """True when the run's problem has several experimental conditions (``Problem.conditions``)."""
    return len(tuple(getattr(problem_def, "conditions", ()) or ())) > 1


def refused_steps(args, problem_def, prior=None) -> list[str]:
    """The steps a multi-condition run cannot take, each with the setting that turns it off (empty: it runs).

    These steps read one trajectory, one System or one pooled table, so with several conditions they would treat
    the conditions as one; they are refused instead (KNOWN_ISSUES V49).

    Args:
        args (argparse.Namespace): The run's settings.
        problem_def: The run's ``Problem`` (its conditions and System).
        prior: The run's prior (``fit.priors.Prior``) after ``fit_prior``, for empirical-Bayes pooling.

    Returns:
        list[str]: One reason per refused step.
    """
    if not is_multi(problem_def):
        return []
    from phoskintime.networkmodel.run.runner import _run_exports

    why = []
    if bool(getattr(args, "profile_likelihood", False)) and str(getattr(args, "profile_indices", "")).strip():
        why.append("profile likelihoods (profile_likelihood = true): they refit through one condition's residual "
                   "table; set profile_likelihood = false")
    if str(getattr(args, "posterior_method", "none")) != "none":
        why.append(f"the posterior ([networkmodel.posterior] method = \"{args.posterior_method}\"): the Laplace "
                   "posterior and MCMC rebuild one trajectory; set method = \"none\" (--posterior-method none)")
    if prior is not None and prior.pools("empirical_bayes"):
        why.append("empirical-Bayes pooling (pooling = \"empirical_bayes\" in the priors file): its inner fits score "
                   "one condition's objective; use pooling \"none\" or \"fixed_tau\"")
    if bool(getattr(args, "sensitivity", False)):
        why.append("the sensitivity analysis (sensitivity_analysis = true, --sensitivity): it perturbs one System; "
                   "set sensitivity_analysis = false")
    if bool(getattr(args, "export_time_resolved", False)):
        why.append("the time-resolved export (--export-time-resolved): it rebuilds one trajectory; leave it off")
    exports = _run_exports(args)
    if exports:
        why.append(f"the exports after the run (exports = \"{getattr(args, 'exports', 'all')}\": "
                   f"{', '.join(label for _n, label in exports)}): they simulate one model; set exports = \"none\"")
    if bool(getattr(args, "normalize_fc_steady", False)):
        why.append("normalize_fc_steady = true: it divides each series by its t = 0 value across all conditions; "
                   "set normalize_fc_steady = false")
    if str(getattr(args, "initial_condition_policy", "data")) == "steady_state_all":
        why.append("initial_condition_policy = \"steady_state_all\": a pre-equilibration per condition is not "
                   "written yet; set initial_condition_policy = \"data\"")
    drive = getattr(getattr(problem_def, "sys", None), "tf_drive", None)
    if drive is not None and len(getattr(drive, "names", ()) or ()):
        why.append(f"data-driven TFs ({', '.join(map(str, drive.names))}; tf_orphan_policy = \"data_drive\"): "
                   "their drive is built from the data of every condition together; give each such TF a protein "
                   "with phosphosites in the network or leave its edges out of the TF network")
    return why


def condition_dir(output_dir, condition_id) -> Path:
    """``<run>/conditions/<id>/`` (created), the folder of one condition's outputs."""
    from phoskintime.networkmodel.exchange.sbml import sid

    name = str(condition_id)
    safe = name if name.replace("_", "").replace("-", "").isalnum() else sid("c", name)
    path = Path(output_dir) / FOLDER / safe
    path.mkdir(parents=True, exist_ok=True)
    return path


def parts(problem_def) -> list:
    """``[(Condition, Objective part, overrides)]`` of the problem, in the conditions' order."""
    objective = problem_def.numpy_objective()
    return [(cond, part, overrides) for cond, (_cid, part, overrides) in zip(objective.conditions, objective.parts)]


def system_at(part, theta):
    """The condition's own System set to raw ``theta``, its declared perturbations applied: what
    ``Objective.trajectory`` integrates (the same update and hook, in the part's coordinates).

    Args:
        part: The condition's ``Objective`` (``MultiConditionObjective.parts``).
        theta (array-like): Raw θ.

    Returns:
        System: ``part.sys``, holding the condition's parameters.
    """
    from phoskintime.networkmodel.model.params import unpack_params

    theta = np.asarray(theta, dtype=float)
    with part.P.using_coordinates(part.coords):
        params = unpack_params(theta[: part.n_model], part.layout)
    with part.sys.hold():
        part.sys.update(**params)
        if part.param_hook is not None:
            part.param_hook()
    return part.sys


def frames(condition_id, *dfs) -> list:
    """The rows of each observation table that belong to the condition (``data.conditions.split``)."""
    from phoskintime.networkmodel.data.conditions import split

    return [None if df is None else split(df, condition_id) for df in dfs]


def condition_times(run_grids, observed, baseline_times=None) -> tuple:
    """The time grid of each layer for one condition's outputs: the times the condition observed in that layer,
    with the layer's baseline time (its own time axis, as ``MultiConditionObjective`` solves it); the run's grid of
    the layer when the condition has no observation in it. A condition measured at every time gets the run's grids.

    Args:
        run_grids (tuple): The run's protein, RNA and phospho grids.
        observed (tuple): The condition's protein, RNA and phospho observations (``time``).
        baseline_times (dict | None): ``System.baseline_times`` ("protein", "rna", "phospho").

    Returns:
        tuple: Three sorted arrays.
    """
    out = []
    for layer, grid, df in zip(("protein", "rna", "phospho"), run_grids, observed):
        if df is None or not len(df):
            out.append(np.asarray(grid, float))
            continue
        base = (baseline_times or {}).get(layer)
        extra = [] if base is None else np.atleast_1d(np.asarray(base, float)).tolist()
        out.append(np.unique(np.concatenate([np.asarray(df["time"], float), np.asarray(extra, float)])))
    return tuple(out)


def with_condition(df, condition_id):
    """``df`` with a first column ``condition`` set to the condition's id (None stays None)."""
    if df is None:
        return None
    out = df.copy()
    out.insert(0, "condition", str(condition_id))
    return out


def write_fitted_model(problem_def, theta, run_dir) -> Path:
    """Write ``<run>/model/model.xml`` for a multi-condition run: the merged SBML of the PEtab export at ``theta``
    (``exchange.petab_conditions.export_conditions``, parameters θ, no ln coordinates), whose ``condition_index``
    selects each condition's drives and edges, and ``model/conditions.tsv``, the values that set each condition
    (``condition_index``, ``pf_``/``pa_`` of the perturbed parameters, initial amounts that differ).

    Args:
        problem_def: The run's multi-condition ``Problem``.
        theta (array-like): Raw θ̂.
        run_dir (str | Path): The run folder.

    Returns:
        Path: The model file.
    """
    from phoskintime.networkmodel.exchange.petab_conditions import export_conditions
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    run_dir = Path(run_dir)
    folder = run_dir / "model"
    folder.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".fitted_", dir=folder))
    try:
        export_conditions(problem_def, np.asarray(theta, float), work, eff=load_run_settings(run_dir),
                          label=f"{run_dir.name} (fitted model)")
        shutil.copyfile(work / "model.xml", folder / "model.xml")
        shutil.copyfile(work / "conditions.tsv", folder / "conditions.tsv")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return folder / "model.xml"


def frechet_table(breakdowns: dict, lambdas: dict) -> pd.DataFrame:
    """``conditions/frechet_by_condition.csv``: per condition the Fréchet distances by layer and their
    λ-weighted total (the runner's rule), one row per condition.

    Args:
        breakdowns (dict): condition id -> {"prot"|"rna"|"phospho": {series: distance}}.
        lambdas (dict): ``protein``, ``rna``, ``phospho`` weights.

    Returns:
        pd.DataFrame: condition, frechet_total, frechet_protein, frechet_rna, frechet_phospho.
    """
    rows = []
    for cid, br in breakdowns.items():
        layer = {name: float(sum(br[key].values())) for name, key in (("protein", "prot"), ("rna", "rna"),
                                                                       ("phospho", "phospho"))}
        total = (float(lambdas["protein"]) * layer["protein"] + float(lambdas["rna"]) * layer["rna"]
                 + float(lambdas["phospho"]) * layer["phospho"])
        rows.append({"condition": str(cid), "frechet_total": total, **{f"frechet_{k}": v for k, v in layer.items()}})
    return pd.DataFrame(rows)


def record(problem_def, theta_hat, written: dict) -> dict:
    """The run's ``metadata.json["conditions_run"]``: the conditions, the objective per condition at θ̂ and where
    each condition's outputs are.

    Args:
        problem_def: The run's multi-condition ``Problem``.
        theta_hat (array-like): Raw θ̂.
        written (dict): condition id -> its folder (relative to the run).

    Returns:
        dict: The record.
    """
    theta_hat = np.asarray(theta_hat, float)
    terms = problem_def.terms(theta_hat)
    per = terms.get("per_condition") or {}
    report = problem_def.numpy_objective().report()
    return {"n": len(problem_def.conditions), "ids": [str(c.id) for c in problem_def.conditions],
            "shared_parameters": report["shared_parameters"],
            "condition_specific_parameters": report["condition_specific_parameters"],
            "objective": float(terms["objective"]), "data_term": float(terms["data_term"]),
            "prior_term": float(terms["prior_term"]),
            # each condition's own data term (its part has no prior); they sum to data_term
            "data_term_per_condition": {str(c.id): float(part.terms(theta_hat)["data_term"])
                                        for c, part, _ov in parts(problem_def)},
            "breakdown_per_condition": {cid: dict(br) for cid, br in per.items()},
            "folders": dict(written), "folder": FOLDER,
            "rule": "every kinetic parameter shared (owner decision 2026-12-02); objective = sum over the conditions "
                    "of their data terms + the prior once (data.conditions.MultiConditionObjective)"}
