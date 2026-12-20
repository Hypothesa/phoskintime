#!/usr/bin/env python3
"""Export a finished networkmodel run as a PEtab v1 problem (VAL / T1.5 Stage 1; no new dependency).

The run is rebuilt from its own model specification (model_spec/, phoskintime.networkmodel.fit.problem.load_problem: the fit's
network, settings, priors and θ̂; the rebuilt objective at θ̂ is checked against the fit's), so the exported problem is
the fit's objective, not a re-implementation of the config:

- SBML (phoskintime.networkmodel.exchange.sbml.make_plan, every model family 0/1/2/4, the written SBML checked against
  the plan with verify_rhs) plus one event at the first RNA time that stores R_<gene> in R4_<gene> (the RNA reference: a PEtab
  observable cannot read a state at another time);
- observables: protein total / its initial value, phospho site occupancy / its initial value (sequential: states
  j..n; combinatorial: patterns with bit j), mRNA R / R4. The fold-change floor 1e-12 is not encoded (checked inactive
  at θ̂). Under observation_model "log_fc_gaussian": observableTransformation "log" with σ_m = sigma_<m> estimated
  with the problem's prior ln σ_m ~ N(ln δ_m, sd) (parameterScaleNormal, the bounds and θ̂'s σ_m of phoskintime.networkmodel.fit.noise),
  or the fixed σ_m = δ_m under noise_sigma "fixed";
  under "linear_fc_mse": a normal noise with σ_m = sqrt(N_m / (2 λ_m)) (N_m the rows of the modality's MSE,
  baseline rows included), so the PEtab −log likelihood is the PhosKinTime data term plus a constant;
- measurements: the loss rows that enter the data term, without the baseline rows (observed fold change exactly 1);
- conditions: one ("c0"), or with several experimental conditions one each (exchange.petab_conditions: one SBML
  model, the conditions' drives, edges, initial states and perturbations in the conditions table, the measurement
  table's simulationConditionId); parameters: the run's priors (Prior.to_petab: objective and initialization priors), the
  physical box (zero-influence parameters estimate 0), nominal value θ̂, ids mapped to the SBML ids.

Self-check (no AMICI): every observable formula evaluated on the fit's own trajectory at θ̂ must equal PhosKinTime's
prediction of that row (relative 1e-10). Outputs in --out: model.xml, observables.tsv, measurements.tsv,
conditions.tsv, parameters.tsv, problem.yaml, phoskintime_reference.tsv (PhosKinTime's prediction per measurement row),
phoskintime_reference.json (objective at θ̂ term by term, the run's settings, the predicted constant offset).

Refused (no PEtab v1 form here): fixed_tau pooling outside mode 'penalty'.
initial_condition_policy steady_state_all exports as pre-equilibration with the drive held at t0
(_pre_equilibration). weight_smoothing_estimate exports: the fitted λ_kin, λ_tf are SBML parameters in the site-drive
and TF-input rules (exchange.sbml.smoothing_expressions).
tf_orphan_policy data_drive exports: a driven TF's activity is the TFD_<TF> PCHIP input of the model (N31), and its
observations are not measurements (the fit's loss does not have them either).

Usage: pixi run phoskintime export petab --run <run folder> --out <folder>
Then:  pixi run --manifest-path validation/petab/pixi.toml compare -- --problem <folder>/problem.yaml

See Also:
    - [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)):
      [docs](https://petab.readthedocs.io/en/latest/), [tutorial](https://petab.readthedocs.io/en/latest/v1/tutorial/tutorial.html)
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25298577)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/petab/)

References:
    - PEtab v1: Schmiester L. et al. (2021) PEtab—Interoperable specification of parameter estimation problems in
      systems biology. PLoS Comput Biol 17(1): e1008646. https://doi.org/10.1371/journal.pcbi.1008646
    - PEtab v2 (``convert``): the PEtab data format specification 2.0,
      https://petab.readthedocs.io/en/latest/v2/documentation_data_format.html (a standard, no DOI).
    - The model file is SBML Level 3 Version 2: Hucka M. et al. (2019) The Systems Biology Markup Language (SBML):
      Language Specification for Level 3 Version 2 Core Release 2. J Integr Bioinform 16(2): 20190021.
      https://doi.org/10.1515/jib-2019-0021
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.networkmodel.exchange.sbml import make_plan, num, sid, verify_rhs


def name_map(idx, table=None) -> dict[str, str]:
    """PhosKinTime parameter name -> SBML parameter id (make_plan's ids), from the model's parameter table
    (``model.parameter_table``; default: the shipped one) with the smoothing strengths.

    Names have the form ``tf_scale``, ``c_k[<kinase>]``, ``A_i[<gene>]`` ... ``E_i[<gene>]`` and
    ``Dp_i[<gene>_<site>]``.

    Args:
        idx: Model index (needs ``kinases``, ``proteins`` and ``sites``).
        table: The model's ParameterTable (None: the shipped table).

    Returns:
        dict[str, str]: Parameter name to SBML id.
    """
    from phoskintime.networkmodel.model.parameter_table import AUX, ParameterTable

    return (table or ParameterTable.default()).with_aux(AUX).sbml_ids(idx)


def name_map_of(problem) -> dict[str, str]:
    """``name_map`` with the problem's own parameter table (``parameter_table.table_of(problem.sys)``): the groups
    of its mechanism file, a file's own groups included.

    Args:
        problem: The ``fit.problem.Problem`` (or its numpy objective: ``idx`` and ``sys``).

    Returns:
        dict[str, str]: Parameter name to SBML id.
    """
    from phoskintime.networkmodel.model.parameter_table import table_of

    return name_map(problem.idx, table_of(getattr(problem, "sys", None)))


def refused_settings(eff: dict, opts: dict, prior, *, conditions=()) -> list[str]:
    """The run settings that have no PEtab v1 form here (see the module docstring); empty if the run exports.

    Args:
        eff (dict): The run's effective settings.
        opts (dict): The run's options (``run.options.from_run``).
        prior: The problem's prior (``fit.priors.Prior``) or None.
        conditions (Sequence): The problem's experimental conditions (several: ``petab_conditions.refused_conditions``).

    Returns:
        list[str]: One reason per refused setting.
    """
    why = []
    if prior is not None and prior.n_hyper and prior.mode != "penalty":
        why.append("prior hyperparameters (pooling fixed_tau) outside mode 'penalty'")
    if len(tuple(conditions)) > 1:  # several conditions: one PEtab condition each (exchange.petab_conditions)
        from phoskintime.networkmodel.exchange.petab_conditions import refused_conditions

        why += refused_conditions(eff, conditions)
    return why


def _refuse(eff: dict, opts: dict, prior, *, conditions=()) -> None:
    """Stop the export for run settings that have no PEtab v1 form here (``refused_settings``).

    Raises:
        SystemExit: Listing every refused setting.
    """
    why = refused_settings(eff, opts, prior, conditions=conditions)
    if why:
        raise SystemExit("PEtab export refused: " + "; ".join(why))


def series_formula(plan, idx, y0, modality: str, p: int, s: int, floor: float | None = None,
                   pattern=None, observable=None) -> tuple[str, str]:
    """(observable id, formula) of one measured series.

    mRNA: ``R_<gene> / R4_<gene>``. Protein: sum of the gene's protein states divided by its initial value. Phospho:
    sum of the states carrying site ``s`` (distributive/saturation: the site state; sequential: states ``s`` to the
    last; combinatorial: patterns with bit ``s``) divided by its initial value. Numerator and denominator are floored
    at ``phoskintime.networkmodel.data.baselines.FC_FLOOR`` as PhosKinTime's fold change (``max(x, 1e-12) / max(base, 1e-12)``; owner
    decision 2026-12-02), so the PEtab observables equal PhosKinTime's predictions also where a state reaches 0.

    Args:
        plan: Export plan from ``make_plan`` (uses ``state_map`` and ``model_code``).
        idx: Model index.
        y0 (np.ndarray): Initial state vector (for the reference values).
        modality (str): ``"mrna"``, ``"protein"`` or ``"phospho"``.
        p (int): Protein index.
        s (int): Site index within the protein (phospho only).
        floor (float | None): The run's fold-change floor (``fc_floor``; None: ``FC_FLOOR``).
        pattern (tuple | None): A phospho row's State (``model.observables.row_pattern``): the sum of the forms it
            names, observable ``obs_state_<gene>_<site>_<state>...``.
        observable (Observable | None): A State row's own observable (``[[observables.states]]``,
            ``model.observables.state_observable``; KNOWN_ISSUES V55); None: the layer's.

    Returns:
        tuple[str, str]: Observable id and observable formula.
    """
    from phoskintime.networkmodel.data.baselines import FC_FLOOR

    FC_FLOOR = FC_FLOOR if floor is None else float(floor)  # noqa: N806 (the run's fc_floor)
    floor = num(FC_FLOOR)

    def fc(numerator: str, base: float) -> str:
        return f"max({numerator}, {floor}) / {num(max(float(base), FC_FLOOR))}"

    gene = idx.proteins[p]
    off = int(idx.offset_y[p])
    from phoskintime.networkmodel.model.observables import Observables

    observables = getattr(idx, "observables", None) or Observables.default()  # [[observables]] (model.observables)
    o = observable if observable is not None else observables.by_layer[modality]
    if o.normalise != "fold_change" or o.has_scale_offset:  # phase 2: the other normalisations, scale and offset
        return declared_formula(plan, idx, y0, o, p, s, FC_FLOOR, pattern=pattern)
    if modality == "mrna":
        return sid("obs_mrna", gene), f"max({sid('R', gene)}, {floor}) / max({sid('R4', gene)}, {floor})"
    from phoskintime.networkmodel.model.observables import table_for

    states = plan.state_map
    forms = _forms_of_plan(plan)  # the mechanism file's [forms] (model.forms)
    table = table_for(idx, p)  # a generated form table (None: a shipped set)
    n_sites = len(idx.sites[p])
    from phoskintime.networkmodel.model.templates import extras_of, fold_columns

    if modality == "protein":
        ks = [off + 1 + k for k in observables.form_positions("protein", forms, n_sites, table=table)]
        if extras_of(idx):  # the species templates' copies and complexes of the forms (model.templates)
            ks = fold_columns(idx, ks, "protein")
            return sid("obs_protein", gene), fc(f"({' + '.join(states[k] for k in ks)})", float(np.sum(y0[ks])))
        base = float(np.sum(y0[ks[0]: ks[-1] + 1]))
        return sid("obs_protein", gene), fc(f"({' + '.join(states[k] for k in ks)})", base)
    site = idx.sites[p][s]
    ks = [off + 1 + k for k in observables.form_positions("phospho", forms, n_sites, s, table=table,
                                                          pattern=pattern)]  # its forms
    ks = fold_columns(idx, ks, "phospho")  # with the species templates' copies and complexes (model.templates)
    if pattern is not None:  # a row with a State: the forms of its pattern
        base = float(np.sum(y0[ks]))
        return state_id(gene, idx.sites[p], pattern), fc(f"({' + '.join(states[k] for k in ks)})", base)
    base = float(np.sum(y0[ks]))
    return sid("obs_phospho", gene, site), fc(f"({' + '.join(states[k] for k in ks)})", base)


def declared_layer(idx, modality: str) -> bool:
    """The layer's observable is not v0.7.1's plain fold change (``declared_formula`` writes it).

    Args:
        idx: The network's ``model.network.Index`` (its ``observables``).
        modality (str): The layer.

    Returns:
        bool: True for a ``normalise`` other than ``fold_change``, or a scale or offset.
    """
    obs = getattr(idx, "observables", None)
    o = getattr(obs, "by_layer", {}).get(modality) if obs is not None else None
    return o is not None and (o.normalise != "fold_change" or o.has_scale_offset)


def _value_sum(plan, idx, observables, value: str, p: int, s: int, pattern=None, layer=None) -> str:
    """The SBML expression of a value (``model.observables.VALUES``) of protein ``p`` (site ``s``)."""
    from phoskintime.networkmodel.model.observables import table_for

    gene = idx.proteins[p]
    if value == "R":
        return sid("R", gene)
    off, n_sites = int(idx.offset_y[p]), len(idx.sites[p])
    forms = _forms_of_plan(plan)
    pos, _mask = observables.value_positions(value, forms, off, n_sites, s, table=table_for(idx, p),
                                             pattern=pattern if value != "sum(forms)" else None)
    if value != "sum(forms)" and not getattr(forms, "is_generated", False) and _mask is not None:
        # subsets: the forms with the site (the mask's ones), as before
        ks = [off + 1 + k for k in forms.forms_with_site(n_sites, s)]
    else:
        ks = [int(k) for k in pos]
    from phoskintime.networkmodel.model.templates import fold_columns

    layer = layer or {"sum(forms)": "protein"}.get(value, "phospho")  # its layer's compartment (model.templates)
    return f"({' + '.join(plan.state_map[k] for k in fold_columns(idx, ks, layer))})"


def state_id(gene, sites, pattern) -> str:
    """The PEtab observable id of a State row's series: ``obs_state_<gene>_<site>_<state>...``.

    Args:
        gene (str): The protein.
        sites (Sequence[str]): Its sites.
        pattern (Iterable[tuple[int, tuple]]): (site index, states) pairs of the State row.

    Returns:
        str: The id (``exchange.sbml.sid``).
    """
    return sid("obs_state", gene, *[f"{sites[k]}_{'_'.join(st)}" for k, st in pattern])


def declared_formula(plan, idx, y0, o, p: int, s: int, floor: float, pattern=None) -> tuple[str, str]:
    """(observable id, formula) of a series whose observable is not v0.7.1's plain fold change (no-hardcoding phase
    2): ``normalise`` relative (the value over its reference, both floored), absolute or none (the value), or a
    fold change with ``scale`` / ``offset`` (``scale · h + offset``, the groups' SBML parameters).

    Args:
        plan: Export plan from ``make_plan``.
        idx: Model index (``observables``, ``observable_groups``, ``observable_sbml``).
        y0 (np.ndarray): Initial state vector (the fold change's reference values).
        o: The layer's ``model.observables.Observable``.
        p (int): Protein index.
        s (int): Site index within the protein (phospho only).
        floor (float): The run's fc_floor.

    Returns:
        tuple[str, str]: Observable id and formula.
    """
    from phoskintime.networkmodel.model.observables import Observables

    observables = getattr(idx, "observables", None) or Observables.default()
    gene = idx.proteins[p]
    oid = sid("obs_phospho", gene, idx.sites[p][s]) if o.layer == "phospho" else sid(f"obs_{o.layer}", gene)
    if pattern is not None:
        oid = state_id(gene, idx.sites[p], pattern)
    fl = num(floor)
    value = _value_sum(plan, idx, observables, o.value, p, s, pattern=pattern, layer=o.layer)
    if o.normalise == "relative":
        h = f"max({value}, {fl}) / max({_value_sum(plan, idx, observables, o.reference, p, s, layer=o.layer)}, {fl})"
    elif o.normalise == "fold_change":
        if o.layer == "mrna":
            h = f"max({value}, {fl}) / max({sid('R4', gene)}, {fl})"
        else:
            from phoskintime.networkmodel.model.observables import table_for

            pos, mask = observables.positions(o.layer, _forms_of_plan(plan), int(idx.offset_y[p]), len(idx.sites[p]), s,
                                              table=table_for(idx, p), pattern=pattern)
            from phoskintime.networkmodel.model.templates import layer_view

            y0 = layer_view(y0, idx, o.layer)  # the species templates' copies and complexes (model.templates)
            base = float(np.sum(y0[pos] if mask is None else y0[pos] * mask))
            h = f"max({value}, {fl}) / {num(max(base, floor))}"
    else:  # absolute, none
        h = value
    per = getattr(idx, "observable_groups", None) or {}
    sbml = getattr(idx, "observable_sbml", None) or {}

    def ident(gid):
        if per.get(gid) == "protein":
            return sid(sbml[gid], gene)
        if per.get(gid) == "site":
            return sid(sbml[gid], gene, idx.sites[p][s])
        return sbml.get(gid, gid)

    if o.scale:
        h = f"{ident(o.scale)} * ({h})"
    if o.offset:
        h = f"{h} + {ident(o.offset)}"
    return oid, h


def _forms_of_plan(plan):
    from phoskintime.networkmodel.model.forms import forms_of_plan

    return forms_of_plan(plan)


def export(run: Path, out: Path, *, overwrite: bool = False) -> dict:
    """Export a finished run as a PEtab v1 problem (see the module docstring for the content).

    Rebuilds the run's problem from ``<run>/model_spec/`` (``phoskintime.networkmodel.fit.problem.load_problem``), writes the PEtab
    files and the two ``phoskintime_reference`` files to ``out``.

    Args:
        run (Path): Finished networkmodel run folder.
        out (Path): Output folder (created).
        overwrite (bool): Replace an existing ``problem.yaml``.

    Returns:
        dict: The content of ``phoskintime_reference.json`` (objective at θ̂ term by term, settings, self-check).

    Raises:
        SystemExit: If ``problem.yaml`` exists without ``overwrite``, the run uses a refused setting, the
            protein/phospho reference time is not the first time, or the observable self-check fails.
    """
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.fit.problem import ModelSpecError, load_problem
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    run, out = Path(run), Path(out)
    if (out / "problem.yaml").exists() and not overwrite:
        raise SystemExit(f"{out / 'problem.yaml'} exists; use --overwrite")
    P.set_mode_from_run(run)
    eff = load_run_settings(run)
    problem_def = load_problem(run)  # P2: the rebuilt objective at θ̂ equals the fit's
    if problem_def.theta_hat is None:
        raise ModelSpecError(f"{run}: the fit has not finished (no model_spec/theta_hat.npy)")
    return export_problem(problem_def, np.asarray(problem_def.theta_hat, dtype=float), out, eff=eff,
                          label=str(run))


def export_problem(problem_def, theta, out: Path, *, eff: dict, label: str = "", log_parameters: bool = False,
                   noise_variance: float = 0.5, _plan_out: dict | None = None) -> dict:
    """Write the PEtab v1 problem of a ``phoskintime.networkmodel.fit.problem.Problem`` with nominal values ``theta`` (raw).

    The same content as ``export`` (see the module docstring); the SBML model is written with sbmlutils
    (``phoskintime.networkmodel.exchange.sbml_model``, R1/R2). Used by ``export`` for a finished run (θ̂) and by the fit
    (``phoskintime.networkmodel.fit.fit_sbmlsim``, θ_start) before the run has a θ̂.

    Args:
        problem_def: The finalised problem.
        theta (np.ndarray): Raw parameter vector (nominal values of the parameter table, the self-check's point).
        out (Path): Output folder (created).
        eff (dict): The run's effective settings (``phoskintime.networkmodel.run.run_settings``).
        label (str): The run, recorded in ``phoskintime_reference.json``.
        log_parameters (bool): Estimate ℓ = ln θ instead of θ for every estimated parameter on the log scale (the
            model gets ``ln_<id>`` with θ = exp(ℓ) by an assignment rule; the table has bounds, nominal values and the
            prior on ℓ: ``normal`` for ``parameterScaleNormal``, ``uniform`` over the ln bounds otherwise). PEtab v2
            and sbmlsim define every prior as a density on the parameter's own value (their ``log-normal`` includes
            the 1/θ Jacobian), so this is how the fit in sbmlsim keeps PhosKinTime's prior, the normal density on
            ln θ (V28, owner decision), and its MAP in log coordinates (phoskintime.networkmodel.fit.fit_sbmlsim).
        noise_variance (float): observation_model "linear_fc_mse": the residual variance s of the noise,
            σ_m = sqrt(s N_m / λ_m), so that the PEtab −llh is data term / (2 s) + constant. The default ½ gives
            −llh = data term + constant. The profiles (phoskintime.networkmodel.uncertainty.profiles_sbmlsim) set s = σ̂² = f_ref / n_eff,
            so that the likelihood-ratio threshold χ²(1, 0.95)/2 of sbmlsim is PhosKinTime's profile threshold
            χ²(1, 0.95) f_ref / n_eff (DECISIONS_C1 item 1) on the data term.
        _plan_out (dict | None): Internal: receives the written plan and its System (``plan``, ``sys``), for the
            multi-condition export that merges one plan per condition (``exchange.petab_conditions``).

    A problem with several experimental conditions is written as one PEtab condition each
    (``exchange.petab_conditions.export_conditions``); one condition is written by this function as before.

    Returns:
        dict: The content of ``phoskintime_reference.json``.

    Raises:
        SystemExit: A refused setting (``refused_settings``), a protein/phospho reference that is not the first time,
            an observable this export cannot write, a failed self-check (formulas differ from PhosKinTime's
            predictions by more than 1e-10 relative) or an SBML model with errors; with several conditions
            ``petab_conditions.ConditionExportError``.

    See Also:
        - [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)):
          [docs](https://petab.readthedocs.io/en/latest/), [tutorial](https://petab.readthedocs.io/en/latest/v1/tutorial/tutorial.html)
    """
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime.networkmodel.run.options import from_run
    from phoskintime.networkmodel.model.params import unpack_params

    from phoskintime.networkmodel.data.baselines import fc_floor_of

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run = label
    opts = from_run(eff)
    prior = problem_def.prior
    _refuse(eff, opts, prior, conditions=getattr(problem_def, "conditions", ()))
    if len(tuple(getattr(problem_def, "conditions", ()) or ())) > 1:  # one PEtab condition per condition
        from phoskintime.networkmodel.exchange.petab_conditions import export_conditions

        return export_conditions(problem_def, theta, out, eff=eff, label=label, log_parameters=log_parameters,
                                 noise_variance=noise_variance)
    # the reference the problem is checked against: the objective on the SBML model
    problem = problem_def.numpy_objective()
    sys_obj, idx, slices = problem.sys, problem.sys.idx, problem.layout
    FC_FLOOR = fc_floor_of(problem.loss_data)  # noqa: N806 (the run's fc_floor, default data.baselines.FC_FLOOR)
    theta = np.asarray(theta, dtype=float)
    n_model = max(sl.stop for sl in slices.values())
    fitted = unpack_params(theta[:n_model], slices)
    # a System of this export's own: the rest of this function reads it throughout, and it is the objective's
    # own shared System, which every objective evaluation re-updates anyway -- so the state an export used to
    # leave behind was dead, and a copy cannot be raced against (`System.private`)
    sys_obj = sys_obj.private()
    sys_obj.update(**fitted)
    model_code = int(eff.get("model_code", 0))
    # initial_condition_policy steady_state_all (PHASE_FINAL_ADD7 item 10): the model starts at the data-built state
    # and every measurement is pre-equilibrated with the drive held at t0 (preeq_flag, t_drive; see _pre_equilibration)
    steady = str(getattr(sys_obj, "ic_policy", "data")) == "steady_state_all"
    if steady:
        from phoskintime.networkmodel.sim.simulate_sbml import _DataStart

        plan_sys = _DataStart(sys_obj)
    else:
        plan_sys = sys_obj
    plan = make_plan(plan_sys, fitted, drive_extrapolation=eff.get("drive_extrapolation"),
                     drive_baseline_tau=eff.get("drive_baseline_tau"), model_code=model_code)
    verified = verify_rhs(plan, plan_sys)  # the written SBML in roadrunner against the plan
    y0 = np.asarray(plan_sys.y0(), dtype=float)
    bt = dict(getattr(sys_obj, "baseline_times", None) or eff["baseline_times"])
    if abs(float(bt["protein"]) - float(problem.time_grid[0])) > 0 or abs(float(bt["phospho"]) -
                                                                         float(problem.time_grid[0])) > 0:
        raise SystemExit("PEtab export: the protein/phospho reference must be the first time (the initial state)")
    t_rna = float(bt["rna"])
    for g in idx.proteins:  # R4_<gene>: R at the RNA reference time, stored by one event
        plan.parameters[sid("R4", g)] = float(y0[int(idx.offset_y[idx.p2i[g]])])
    trigger = f"geq(time, {num(t_rna)})"
    if steady:
        _pre_equilibration(plan, float(problem.time_grid[0]))
        trigger = f"and({trigger}, lt(preeq_flag, 0.5))"  # not during the pre-equilibration
    plan.events.append(("ev_rna_reference", trigger, [(sid("R4", g), sid("R", g)) for g in idx.proteins]))
    ref_exprs = {}

    from phoskintime.networkmodel.fit.noise import is_likelihood

    obs_model = str(getattr(sys_obj, "observation_model", "linear_fc_mse"))
    log_model = is_likelihood(obs_model)  # a likelihood: σ_m and the layers' noise models (noise_columns)
    tab = problem.residual_table(theta)
    ld = problem.loss_data
    lam = {"protein": problem.lambdas.get("protein", 1.0), "mrna": problem.lambdas.get("rna", 1.0),
           "phospho": problem.lambdas.get("phospho", 1.0)}
    times = np.asarray(problem.time_grid, dtype=float)
    obs_rows, meas_rows, ref_rows, formulas = {}, [], [], {}
    from phoskintime.networkmodel.model.backend import OBS_KEYS

    for m, df in tab.items():
        key = OBS_KEYS[m]
        n_m = float(np.sum(np.asarray(ld[f"w_{key}"], dtype=float)))  # rows of the modality's MSE (legacy σ)
        for r in df[df["in_likelihood"]].itertuples():
            p = int(ld[f"p_{key}"][r.Index])
            s = int(ld["s_pho"][r.Index]) if m == "phospho" else -1
            kinds = ld.get("pattern_pho") if m == "phospho" else None  # a row with a State (data.io)
            pattern = ld["pho_patterns"][int(kinds[r.Index])] if kinds is not None and kinds[r.Index] >= 0 else None
            own = ld.get("state_ref_pho") if m == "phospho" else None  # [[observables.states]] (KNOWN_ISSUES V55)
            own_obs = None
            if own is not None and int(own[r.Index]) >= 0:
                from phoskintime.networkmodel.model.observables import state_observable

                own_obs = state_observable(idx.observables.by_layer["phospho"], int(own[r.Index]))
            if steady and own_obs is not None:
                raise SystemExit("PEtab export: a State row has its own reference ([[observables.states]]); "
                                 "initial_condition_policy steady_state_all exports fold changes only")
            oid, formula = series_formula(plan, idx, y0, m, p, s, FC_FLOOR, pattern=pattern, observable=own_obs)
            if steady and declared_layer(idx, m):
                raise SystemExit(f"PEtab export: the {m} observable is not a plain fold change (normalise "
                                 "relative / absolute / none, or scale / offset); initial_condition_policy "
                                 "steady_state_all exports fold changes only")
            if steady and m != "mrna":  # the fold-change denominator: the sum at the rest point (a reference value)
                numerator = formula.rsplit(" / ", 1)[0]  # max((sum), FC_FLOOR): the floored observable numerator
                raw_sum = numerator[len("max("):numerator.rindex(", ")]  # (sum): SBML L3V1 (PEtab v1) has no max
                ref = f"ref_{oid}"
                if ref not in plan.parameters:
                    plan.parameters[ref] = 1.0
                    plan.parameter_units[ref] = "dimensionless"
                    plan.rate_rules[ref] = f"preeq_flag * k_ref * (({raw_sum}) - {ref})"
                    ref_exprs[ref] = raw_sum
                formula = f"({numerator}) / max({ref}, {num(FC_FLOOR)})"
            if oid not in obs_rows:
                obs_rows[oid] = {"observableId": oid, "observableFormula": formula,
                                 **noise_columns(problem_def.noise, m, likelihood=log_model,
                                                 linear_sigma=math.sqrt(float(noise_variance) * n_m / float(lam[m])))}
                formulas[oid] = formula
            t = float(times[int(r.time_index)])
            meas_rows.append({"observableId": oid, "simulationConditionId": "c0", "time": t,
                              "measurement": float(r.obs),
                              **({"preequilibrationConditionId": "c_pre"} if steady else {})})
            ref_rows.append({"observableId": oid, "time": t, "measurement": float(r.obs),
                             "prediction": float(r.pred), "modality": m})

    # Self-check: the observable formulas on the fit's trajectory equal PhosKinTime's predictions.
    scaled = bool(getattr(getattr(idx, "observables", None), "scale_offset_groups", None))
    _, Y = problem.trajectory(theta)
    rna_idx = int(np.argmin(np.abs(times - t_rna)))
    worst = 0.0
    import ast as _ast

    for row in ref_rows:
        k = int(np.argmin(np.abs(times - row["time"])))
        env = {name: float(Y[k, j]) for j, name in enumerate(plan.state_map)}
        if scaled:  # [[observables]] scale / offset: the groups' SBML parameters at θ
            env.update({pid: float(v) for pid, v in plan.parameters.items() if isinstance(v, (int, float))})
        env.update({sid("R4", g): float(Y[rna_idx, int(idx.offset_y[i])]) for i, g in enumerate(idx.proteins)})
        if ref_exprs:  # the reference values: the sums at the rest point (the trajectory's first row)
            env0 = {name: float(Y[0, j]) for j, name in enumerate(plan.state_map)}
            env.update({ref: _eval(expr, env0, _ast) for ref, expr in ref_exprs.items()})
        val = _eval(formulas[row["observableId"]], env, _ast)
        rel = abs(val - row["prediction"]) / max(abs(row["prediction"]), 1e-300)
        worst = max(worst, rel)
    if worst > 1e-10:
        raise SystemExit(f"PEtab self-check failed: observable formulas differ from PhosKinTime by {worst:.3g}")

    names = list(problem_def.parameter_names)
    nmap = name_map_of(problem_def)
    if prior is not None:
        par = prior.to_petab()
        par["parameterId"] = [nmap[n] for n in par["parameterName"]]
    else:
        par = pd.DataFrame({"parameterId": [nmap[n] for n in names[:n_model]], "parameterName": names[:n_model],
                            "parameterScale": "log"})
    lo = np.asarray(P.to_physical_np(problem_def.lower[:n_model]), dtype=float)
    hi = np.asarray(P.to_physical_np(problem_def.upper[:n_model]), dtype=float)
    phys = np.asarray(P.to_physical_np(theta[:n_model]), dtype=float)
    par["lowerBound"], par["upperBound"], par["nominalValue"] = lo, hi, phys
    par["estimate"] = (hi > lo).astype(int)
    # A fixed parameter (equal bounds, e.g. the synthesis of a data-driven TF, N31) has no prior in the table: its prior
    # is a constant of the objective, and a prior truncated to one point has no density (PEtab v2 / sbmlsim refuse it).
    fixed = par["estimate"] == 0
    for col in ("objectivePriorType", "objectivePriorParameters", "initializationPriorType",
                "initializationPriorParameters"):
        if col in par.columns:
            par[col] = par[col].astype(object)
            par.loc[fixed, col] = None
    nz = problem_def.noise
    if nz.n:  # the estimated σ_m: the problem's bounds, θ̂'s value and its prior (phoskintime.networkmodel.fit.noise)
        lo_s, hi_s = nz.bounds_physical()
        sig_hat = np.asarray(P.to_physical_np(theta[np.asarray(nz.index)], index=nz.index), dtype=float)
        extra = [{"parameterId": f"sigma_{m}", "parameterName": f"sigma[{m}]", "parameterScale": "log",
                  "lowerBound": lo_s[k], "upperBound": hi_s[k], "nominalValue": float(sig_hat[k]), "estimate": 1,
                  "initializationPriorType": "parameterScaleUniform",
                  "initializationPriorParameters": f"{math.log(lo_s[k])!r};{math.log(hi_s[k])!r}",
                  "objectivePriorType": "parameterScaleNormal",
                  "objectivePriorParameters": f"{math.log(nz.delta[m])!r};{float(nz.prior_sd)!r}"}
                 for k, m in enumerate(nz.modalities)]
        par = pd.concat([par, pd.DataFrame(extra)], ignore_index=True)
    renamed = {}
    if log_parameters:
        before = list(par["parameterId"])
        par, obs_rows = _to_log_parameters(plan, par, obs_rows)
        renamed = dict(zip(before, par["parameterId"]))
    # pooling fixed_tau (PHASE_FINAL_ADD7 item 5): the members' correlation, applied by load_sbmlsim
    corr = prior.petab_correlation() if prior is not None and (prior.n_hyper or prior.laplacian) else {}
    if corr:
        pairs = [[renamed.get(nmap[a], nmap[a]), renamed.get(nmap[b], nmap[b]), float(rho)]
                 for (a, b), rho in corr.items()]
        (out / CORRELATION_FILE).write_text(json.dumps({"prior_correlation": pairs}, indent=1), encoding="utf-8")
    else:
        (out / CORRELATION_FILE).unlink(missing_ok=True)
    if _plan_out is not None:
        _plan_out.update(plan=plan, sys=sys_obj)
    sbml_check = sm.write_sbml(plan, sys_obj, out / "model.xml")
    if sbml_check["errors"]:
        raise SystemExit(f"PEtab export: the SBML model has {sbml_check['errors']} errors: {sbml_check['messages']}")
    pd.DataFrame(list(obs_rows.values())).to_csv(out / "observables.tsv", sep="\t", index=False)
    pd.DataFrame(meas_rows).to_csv(out / "measurements.tsv", sep="\t", index=False)
    write_conditions_table(out, [{"conditionId": "c_pre", "preeq_flag": 1.0}, {"conditionId": "c0", "preeq_flag": 0.0}]
                           if steady else [{"conditionId": "c0"}])
    par.to_csv(out / "parameters.tsv", sep="\t", index=False)
    (out / "problem.yaml").write_text(
        "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- condition_files: [conditions.tsv]\n"
        "  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n  sbml_files: [model.xml]\n",
        encoding="utf-8")
    pd.DataFrame(ref_rows).to_csv(out / "phoskintime_reference.tsv", sep="\t", index=False)
    total, br = problem._objective_raw(theta)
    br = {k: float(v) for k, v in br.items()}
    ref = {"run": str(run), "model_code": model_code, "observation_model": obs_model if log_model
           else "linear_fc_mse", "objective_at_theta_hat": float(total), "breakdown": br,
           "data_term": float(total) - br.get("prior", 0.0), "prior_term": br.get("prior", 0.0),
           "n_measurements": len(meas_rows), "rhs_check": verified, "observable_self_check_max_rel": worst,
           "rna_reference_time": t_rna, "parameterisation": P.get_mode(),
           "constant_offset_note": ("PEtab −llh = data_term_factor × data term + Σ_rows [ln σ_m + ½ ln 2π] (linear model; "
                                    "data_term_factor = 1/(2 noise_variance), 1 at the default ½)" if not
                                    log_model else "PEtab −llh (log transformation) = PhosKinTime NLL at the same σ "
                                    "+ Σ_rows ln(measurement) (the log-normal Jacobian)" if obs_model ==
                                    "log_fc_gaussian" else "PEtab −llh = PhosKinTime NLL at the same σ + the "
                                    "transformations' Jacobians: Σ_rows ln(measurement) (log), ln(measurement ln 10) "
                                    "(log10), 0 (lin) (fit.noise)"),
           "noise_variance": float(noise_variance) if not log_model else None,
           "data_term_factor": 1.0 / (2.0 * float(noise_variance)) if not log_model else 1.0,
           "constant_offset": (sum(math.log(math.sqrt(float(noise_variance) *
                                                      sum(np.asarray(ld[f'w_{OBS_KEYS[m]}'], float)) /
                                                      float(lam[m]))) + 0.5 * math.log(2 * math.pi)
                                   for m in (r["modality"] for r in ref_rows))
                               if not log_model else float(sum(math.log(r["measurement"]) for r in ref_rows))
                               if obs_model == "log_fc_gaussian" else likelihood_offset(problem_def.noise, ref_rows))}
    (out / "phoskintime_reference.json").write_text(json.dumps(ref, indent=2, default=float) + "\n", encoding="utf-8")
    return ref


CORRELATION_FILE = "prior_correlation.json"


def noise_columns(noise, modality: str, *, likelihood: bool, linear_sigma: float) -> dict:
    """The noise columns of one observable (``observableTransformation``, ``noiseFormula``, ``noiseDistribution``).

    linear_fc_mse: normal on lin with the fixed σ_m ``linear_sigma``. A likelihood: the layer's noise model
    (``fit.noise.LayerNoise``; log_fc_gaussian: normal on log) with σ_m = ``sigma_<m>`` when estimated, else δ_m.

    Args:
        noise: The problem's ``fit.noise.NoiseModel``.
        modality (str): "protein", "mrna" or "phospho".
        likelihood (bool): The observation model is a likelihood (``fit.noise.is_likelihood``).
        linear_sigma (float): linear_fc_mse's σ_m = sqrt(s N_m / λ_m).

    Returns:
        dict: The three columns.
    """
    if not likelihood:
        return {"observableTransformation": "lin", "noiseFormula": num(linear_sigma), "noiseDistribution": "normal"}
    trans, dist = noise.layer(modality).petab_v1()
    sigma = f"sigma_{modality}" if modality in noise.modalities else num(float(noise.delta[modality]))
    return {"observableTransformation": trans, "noiseFormula": sigma, "noiseDistribution": dist}


def likelihood_offset(noise, ref_rows) -> float:
    """PEtab v1's −llh minus PhosKinTime's data term under observation model "likelihood": the Jacobians of the layers'
    transformations over the measurement rows (``fit.noise.LayerNoise.jacobian``).

    Args:
        noise: The problem's ``fit.noise.NoiseModel``.
        ref_rows (Iterable[dict]): The measurement rows (``modality``, ``measurement``).

    Returns:
        float: The constant offset.
    """
    total = 0.0
    for m in sorted({r["modality"] for r in ref_rows}):
        total += noise.layer(m).jacobian([r["measurement"] for r in ref_rows if r["modality"] == m])
    return float(total)


def write_conditions_table(out, rows) -> Path:
    """Write the PEtab conditions table ``conditions.tsv``: one row per simulation condition.

    Args:
        out (Path): The problem folder.
        rows (list[dict]): ``conditionId`` (and optionally ``conditionName``) plus the condition's overrides, model
            entity id -> value (a parameter's value, a species' initial amount). Every row names the same
            columns: PEtab v1 has no "keep the model's value" cell for a parameter.

    Returns:
        Path: The written file.
    """
    path = Path(out) / "conditions.tsv"
    pd.DataFrame(list(rows)).to_csv(path, sep="\t", index=False)
    return path


def convert(v1_dir, v2_dir) -> Path:
    """PEtab v1 -> v2 (``sbmlsim.fit.petab_v2.conversion.convert_v1``), carrying the prior correlation file.

    Args:
        v1_dir (str | Path): The PEtab v1 problem folder (``problem.yaml``).
        v2_dir (str | Path): The folder for the v2 problem.

    Returns:
        Path: The v2 YAML file.
    """
    import shutil

    from sbmlsim.fit.petab_v2.conversion import convert_v1

    v1_dir, v2_dir = Path(v1_dir), Path(v2_dir)
    convert_v1(v1_dir / "problem.yaml", v2_dir)
    if (v1_dir / CORRELATION_FILE).is_file():
        shutil.copyfile(v1_dir / CORRELATION_FILE, v2_dir / CORRELATION_FILE)
    return v2_dir / "problem.yaml"


def load_sbmlsim(yaml_file):
    """``sbmlsim.fit.petab_v2.reader.from_petab`` with the prior correlation of the problem folder applied (pooling
    fixed_tau: ``problem.prior_correlation``, a Gaussian copula of the members' marginal priors). Every sbmlsim step of
    PhosKinTime (fit, profiles, Laplace, empirical Bayes) loads its problem with this.

    Args:
        yaml_file (str | Path): The PEtab v2 YAML file.

    Returns:
        tuple: (OptimizationProblem, FitSettings).
    """
    from sbmlsim.fit.petab_v2.reader import from_petab

    yaml_file = Path(yaml_file)
    problem, settings = from_petab(yaml_file)
    path = yaml_file.parent / CORRELATION_FILE
    if path.is_file():
        from sbmlsim.uncertainty.covariance import Covariance

        pairs = json.loads(path.read_text(encoding="utf-8"))["prior_correlation"]
        problem.prior_correlation = Covariance.correlation({(a, b): float(rho) for a, b, rho in pairs})
    return problem, settings


def _pre_equilibration(plan, t0: float) -> None:
    """initial_condition_policy steady_state_all in PEtab (PHASE_FINAL_ADD7 item 10): ``preeq_flag`` (1 in the
    pre-equilibration condition, 0 after), the drives read t_drive = t0 + (time − t0)(1 − preeq_flag), i.e. they are
    held at t0 while the model is pre-equilibrated (PhosKinTime's rest point under the pre-stimulus drive; sbmlsim
    integrates forward, which would otherwise use the late drive), and ``k_ref`` the rate of the reference values that
    follow the fold-change denominators during the pre-equilibration (``export_problem``)."""
    plan.parameters.update({"preeq_flag": 0.0, "t_zero": float(t0), "k_ref": 1.0, "t_drive": None})
    plan.parameter_units.update({"preeq_flag": "dimensionless", "t_zero": "min", "k_ref": "per_min",
                                 "t_drive": "min"})
    plan.assignments["t_drive"] = "t_zero + (time - t_zero) * (1 - preeq_flag)"
    plan.drive_time = "t_drive"


def _to_log_parameters(plan, par, obs_rows):
    """The ℓ = ln θ form of the estimated log-scale parameters (see ``export_problem``'s ``log_parameters``).

    Returns:
        tuple: (the new parameter table, the observable rows with σ_m written as exp(ℓ_σ)).
    """
    par = par.copy()
    obs_rows = {k: dict(v) for k, v in obs_rows.items()}
    rows = []
    for r in par.to_dict(orient="records"):
        pid = r["parameterId"]
        if int(r.get("estimate", 1)) != 1 or str(r.get("parameterScale", "lin")) != "log":
            rows.append(r)
            continue
        lid = f"ln_{pid}"
        lo, hi, nom = math.log(float(r["lowerBound"])), math.log(float(r["upperBound"])), math.log(float(r["nominalValue"]))
        new = {**r, "parameterId": lid, "parameterName": f"ln {r.get('parameterName', pid)}", "parameterScale": "lin",
               "lowerBound": lo, "upperBound": hi, "nominalValue": nom,
               "initializationPriorType": "uniform", "initializationPriorParameters": f"{lo!r};{hi!r}"}
        if str(r.get("objectivePriorType", "")) == "parameterScaleNormal":
            new["objectivePriorType"] = "normal"            # the density on ln θ, no Jacobian (V28)
        else:                                                # flat: no prior term in PhosKinTime, uniform over ℓ here
            new["objectivePriorType"] = "uniform"
            new["objectivePriorParameters"] = f"{lo!r};{hi!r}"
        rows.append(new)
        if pid in plan.parameters:                           # model parameter: θ = exp(ℓ) by an assignment rule
            plan.parameters[pid] = None
            plan.parameters[lid] = nom
            dimensionless = getattr(plan, "dimensionless", None)
            dimensionless = ("tf_scale", "lambda_kin", "lambda_tf") if dimensionless is None else dimensionless
            unit = "" if pid in dimensionless else " * 1 per_min"
            plan.assignments[pid] = f"exp({lid}){unit}"
        else:                                                # a noise parameter σ_m of the observables
            for o in obs_rows.values():
                if str(o.get("noiseFormula", "")) == pid:
                    o["noiseFormula"] = f"exp({lid})"
    return pd.DataFrame(rows), obs_rows


def _eval(formula, env, _ast):
    """Evaluate an observable formula (numbers, names, + - * /, unary minus, ``max``) in ``env``; division by 0 gives
    inf."""
    def visit(node):
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id == "max" and not node.keywords:
            return max(visit(a) for a in node.args)
        if isinstance(node, _ast.Constant):
            return float(node.value)
        if isinstance(node, _ast.Name):
            return env[node.id]
        if isinstance(node, _ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            return {_ast.Add: a + b, _ast.Sub: a - b, _ast.Mult: a * b, _ast.Div: a / b if b else float("inf")}[
                type(node.op)]
        if isinstance(node, _ast.UnaryOp) and isinstance(node.op, _ast.USub):
            return -visit(node.operand)
        raise ValueError(f"unsupported observable formula node {_ast.dump(node)}")
    return visit(_ast.parse(formula, mode="eval").body)


def main(argv=None) -> int:
    """Command-line entry point (``--run``, ``--out``, ``--overwrite``); prints a summary of the export.

    Args:
        argv (list[str] | None): Command-line arguments; ``None`` uses ``sys.argv``.

    Returns:
        int: Exit code 0.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    ref = export(args.run, args.out, overwrite=args.overwrite)
    print(json.dumps({k: ref[k] for k in ("model_code", "observation_model", "objective_at_theta_hat",
                                          "n_measurements", "observable_self_check_max_rel")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
