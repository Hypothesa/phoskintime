"""The PEtab export of a problem with several experimental conditions (issue #82, no-hardcoding phase 5).

A multi-condition problem (``phoskintime.networkmodel.data.conditions``) shares every kinetic parameter; each
condition has its own observations, time axis, kinase drive, initial state and declared perturbations. Its PEtab v1
problem is **one** SBML model and one row per condition in the conditions table:

======================================  ===========================================================================
per condition                           in the PEtab problem
======================================  ===========================================================================
kinase drive (and a pulse's drive)      ``condition_index`` (0, 1, ... in the conditions table) selects the
                                        condition's PCHIP drive in one ``piecewise`` per kinase
removed edge (``remove_edge``)          the site drive / TF input that differs is selected the same way
initial state                           the species' initial amounts in the conditions table
inhibit / knockout / knockdown / set    the parameter's value in the equations is ``eff_<id> = <id> * pf_<id> +
                                        pa_<id>``, with ``pf_<id>``, ``pa_<id>`` in the conditions table
                                        (inhibit: pf = 1 - fraction; set: pf = 0, pa = value); ``<id>`` is the
                                        shared, estimated parameter of the parameter table
fold-change denominators, noise         ``observableParameter<k>_<id>`` / ``noiseParameter<k>_<id>`` of the
                                        observable, their values per measurement row
observations                            the measurement table's ``simulationConditionId``
steady_state_all (pre-equilibration)    a second row ``pre_<id>`` per condition: the condition's drives, edges,
                                        perturbations and data-built initial state with ``preeq_flag`` 1 (the
                                        drives held at t0); its measurements' ``preequilibrationConditionId``; the
                                        condition's own row leaves the species empty (NaN: the rest point is kept)
======================================  ===========================================================================

How it is built: every condition is exported on its own by ``exchange.petab.export_problem`` (each with its own
self-check: the observable formulas on the condition's own trajectory equal PhosKinTime's predictions), then the
per-condition problems are merged. What differs between the conditions' SBML plans must be one of the rows above;
anything else (a reaction that exists in one condition only, an event that differs) is refused. The merged model is
checked against every condition's own plan: roadrunner's rates of change of the merged SBML, set to the condition,
equal the condition's plan with its perturbations applied (``check_merged``). PEtab v1 has no experiments table;
``petab.v2.petab1to2`` (``exchange.petab.convert``) writes one experiment per condition from
``simulationConditionId``.

With one condition nothing here runs: ``export_problem`` writes the problem as it always has (bit-identical,
tests/test_golden_exports.py).

Under ``initial_condition_policy = "steady_state_all"`` every condition starts from its own rest point (its own
drive held at t0, its own perturbations and initial state), as each condition's objective does (KNOWN_ISSUES V62,
fixed): each condition is pre-equilibrated in its own ``pre_<id>`` condition.

References:
    - PEtab v1 conditions table and ``simulationConditionId``: Schmiester L. et al. (2021) PEtab—Interoperable
      specification of parameter estimation problems in systems biology. PLoS Comput Biol 17(1): e1008646.
      https://doi.org/10.1371/journal.pcbi.1008646
    - PEtab v2 experiments: the PEtab data format specification 2.0,
      https://petab.readthedocs.io/en/latest/v2/documentation_data_format.html (a standard, no DOI).
"""
from __future__ import annotations

import copy
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

#: The parameter of the merged model that selects a condition's drives (0, 1, ... in the conditions table).
CONDITION_INDEX = "condition_index"
#: A number in a formula (not part of an identifier).
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)(?![\w.])")
_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ConditionExportError(SystemExit):
    """A multi-condition problem this export cannot write (the message names what and why)."""


# --------------------------------------------------------------------------------------------------------------------
# the conditions and their ids
# --------------------------------------------------------------------------------------------------------------------
def refused_conditions(eff: dict, conditions) -> list[str]:
    """The settings a multi-condition export refuses (empty if it exports).

    Args:
        eff (dict): The run's effective settings.
        conditions (Sequence): The problem's conditions.

    Returns:
        list[str]: One reason per refused setting; none today (``initial_condition_policy = "steady_state_all"``
        exports a pre-equilibration per condition since KNOWN_ISSUES V62).
    """
    return []


def pre_id(cid: str) -> str:
    """The PEtab id of condition ``cid``'s pre-equilibration condition (``initial_condition_policy =
    "steady_state_all"``)."""
    return f"pre_{cid}"


def petab_condition_ids(conditions) -> list[str]:
    """The PEtab ``conditionId`` of each condition: its own id when that is a valid PEtab id, else ``c_<id>``
    sanitised (``exchange.sbml.sid``). The original id is the ``conditionName``.

    Args:
        conditions (Sequence): The problem's conditions (each with ``id``).

    Returns:
        list[str]: One PEtab id per condition, in order.

    Raises:
        ConditionExportError: Two conditions that map to the same id.
    """
    from phoskintime.networkmodel.exchange.sbml import sid

    ids = [str(c.id) if _ID.match(str(c.id)) else sid("c", c.id) for c in conditions]
    if len(set(ids)) != len(ids):
        raise ConditionExportError(f"PEtab export: the conditions {[c.id for c in conditions]} give the PEtab ids "
                                   f"{ids}, which are not unique; rename the conditions")
    return ids


class _ConditionView:
    """One condition of a multi-condition problem, as the one-condition problem ``export_problem`` reads: the
    condition's own objective (its System, time axis, loss data and perturbation hook), everything else the
    problem's."""

    def __init__(self, problem, condition, part):
        self._problem, self._part = problem, part
        self.conditions = (condition,)

    def numpy_objective(self, *, prior_off: bool = False):
        return self._part

    def __getattr__(self, key):
        return getattr(self._problem, key)


# --------------------------------------------------------------------------------------------------------------------
# merging the per-condition plans
# --------------------------------------------------------------------------------------------------------------------
def _select(forms, *, units: bool = False) -> str:
    """One formula of the merged model from the conditions' own ones: the common one, else a ``piecewise`` on
    ``condition_index`` (``units``: the literals carry the SBML unit ``dimensionless``, for formulas written as is).
    """
    if all(f == forms[0] for f in forms):
        return forms[0]
    unit = " dimensionless" if units else ""
    parts = []
    for k, f in enumerate(forms[:-1]):
        parts += [f, f"lt({CONDITION_INDEX}, {k + 0.5!r}{unit})"]
    return f"piecewise({', '.join(parts + [forms[-1]])})"


def merge_plans(plans, drives):
    """The merged plan and drives of the conditions' own plans (see the module docstring).

    Args:
        plans (list[ExportPlan]): One plan per condition, in condition order.
        drives (list[dict]): One ``exchange.sbml_model._kinase_drives`` per condition.

    Returns:
        tuple: ``(plan, drives, overrides)``: the merged plan, the merged drive formulas and
        ``{entity id: [value per condition]}`` of the species and parameters whose values differ.

    Raises:
        ConditionExportError: A difference this export has no PEtab form for.
    """
    base = copy.deepcopy(plans[0])

    def refuse(what):
        raise ConditionExportError(f"PEtab export: the conditions' models differ in {what}; this export writes one "
                                   "SBML model whose conditions differ in their drives, edges, initial state and "
                                   "parameter perturbations only")

    for attr in ("genes", "kinases", "state_map", "model_code", "events", "rate_rules", "initial_assignments",
                 "kinase_activity", "kinase_formulas"):
        if any(getattr(p, attr) != getattr(base, attr) for p in plans[1:]):
            refuse(attr)
    for attr in ("species", "parameters", "assignments"):
        if any(list(getattr(p, attr)) != list(getattr(base, attr)) for p in plans[1:]):
            refuse(f"their {attr} ids")
    if any(list(d) != list(drives[0]) for d in drives[1:]):
        refuse("their drives")
    merged_drives = {k: _select([d[k] for d in drives], units=True) for k in drives[0]}
    for key in base.assignments:
        if key in merged_drives:  # written from the drives
            continue
        base.assignments[key] = _select([p.assignments[key] for p in plans])
    reactions = []
    for k, r in enumerate(base.reactions):
        others = [p.reactions[k] for p in plans]
        if any((o.id, o.reactants, o.products) != (r.id, r.reactants, r.products) for o in others):
            refuse(f"reaction {r.id}")
        modifiers = tuple(dict.fromkeys(m for o in others for m in o.modifiers))
        reactions.append(type(r)(**{**r.__dict__, "formula": _select([o.formula for o in others]),
                                    "modifiers": modifiers, "reversible": any(o.reversible for o in others)}))
    base.reactions = reactions
    overrides = {}
    for key, value in base.species.items():
        values = [p.species[key] for p in plans]
        if any(v != value for v in values):
            if any(v is None for v in values):
                refuse(f"species {key}")
            overrides[key] = [float(v) for v in values]
    for key, value in base.parameters.items():
        values = [p.parameters[key] for p in plans]
        if any(v != value for v in values):
            if any(v is None for v in values) or key in (base.initial_assignments or {}):
                refuse(f"parameter {key}")
            overrides[key] = [float(v) for v in values]
    if CONDITION_INDEX in base.parameters or CONDITION_INDEX in base.species:
        refuse(f"the reserved id {CONDITION_INDEX}")
    base.parameters[CONDITION_INDEX] = 0.0
    base.parameter_units = {**(base.parameter_units or {}), CONDITION_INDEX: "dimensionless"}
    base.notes = list(base.notes) + [f"Experimental conditions: {len(plans)}; {CONDITION_INDEX} (0..{len(plans) - 1}, "
                                     "set by the PEtab conditions table) selects each condition's drives and edges."]
    return base, merged_drives, overrides


def perturbation_values(problem_def, parts, nmap) -> dict:
    """``{SBML id: [(pf, pa) per condition]}`` of every parameter a condition perturbs.

    ``apply_overrides`` sets x <- x * factor (inhibit, knockout, knockdown) or x <- value (set), in order; their
    composition is affine, x <- x * pf + pa.

    Args:
        problem_def: The multi-condition problem (``parameter_names``, ``layout``).
        parts (Sequence): Per condition (id, objective, overrides); an override is (group, row, factor, value).
        nmap (dict): Parameter name -> SBML id (``petab.name_map_of``).

    Returns:
        dict: SBML id -> one (pf, pa) per condition ((1, 0) where the condition leaves it).
    """
    names = list(problem_def.parameter_names)
    layout = problem_def.layout
    per = []
    for _cid, _part, overrides in parts:
        cur = {}
        for group, row, factor, value in overrides:
            pid = nmap[names[layout[group].start + int(row)]]
            pf, pa = cur.get(pid, (1.0, 0.0))
            cur[pid] = (pf * float(factor), pa * float(factor)) if value is None else (0.0, float(value))
        per.append(cur)
    ids = list(dict.fromkeys(pid for cur in per for pid in cur))
    return {pid: [cur.get(pid, (1.0, 0.0)) for cur in per] for pid in ids}


def write_perturbations(path, perturbed) -> None:
    """Rewrite every use of a perturbed parameter in the model's math as ``eff_<id> = <id> * pf_<id> + pa_<id>``
    (libSBML), adding ``pf_<id>`` (dimensionless, 1) and ``pa_<id>`` (the parameter's unit, 0). Only math is
    rewritten: the parameter itself, its assignment (``ln_`` coordinates) and the parameter table are unchanged.

    Args:
        path (str | Path): The merged SBML file (rewritten in place).
        perturbed (Iterable[str]): The SBML ids of the perturbed parameters.

    Raises:
        ConditionExportError: A perturbed parameter the model lacks, or an ``eff_``/``pf_``/``pa_`` id it has.
    """
    import libsbml

    path = Path(path)
    doc = libsbml.readSBMLFromFile(str(path))
    model = doc.getModel()
    elements = [e for e in model.getListOfAllElements() if hasattr(e, "isSetMath") and e.isSetMath()
                and not isinstance(e, libsbml.FunctionDefinition)]
    for pid in perturbed:
        par = model.getParameter(pid)
        if par is None:
            raise ConditionExportError(f"PEtab export: the perturbed parameter {pid} is not in the model")
        eff, pf, pa = f"eff_{pid}", f"pf_{pid}", f"pa_{pid}"
        for new in (eff, pf, pa):
            if model.getElementBySId(new) is not None:
                raise ConditionExportError(f"PEtab export: the model already has an element {new}")
        for e in elements:
            math_ = e.getMath().deepCopy()
            math_.renameSIdRefs(pid, eff)
            e.setMath(math_)
        for new, value, units, constant in ((pf, 1.0, "dimensionless", True), (pa, 0.0, par.getUnits(), True),
                                            (eff, None, par.getUnits(), False)):
            p = model.createParameter()
            p.setId(new)
            p.setConstant(constant)
            if value is not None:
                p.setValue(value)
            if units:
                p.setUnits(units)
        rule = model.createAssignmentRule()
        rule.setVariable(eff)
        rule.setMath(libsbml.parseL3Formula(f"{pid} * {pf} + {pa}"))
    libsbml.writeSBMLToFile(doc, str(path))


def check_merged(path, plans, rows, systems, perturbed) -> dict:
    """The merged model against every condition's own plan: roadrunner's rates of change of the merged SBML with
    the condition's row of the conditions table equal the condition's plan with its perturbations applied
    (``exchange.sbml.evaluate_reaction_plan_rhs``), at the times and state of ``exchange.sbml.verify_rhs``
    (``np.allclose`` rtol 1e-8, atol 1e-9).

    Args:
        path (str | Path): The merged SBML file.
        plans (Sequence): Each condition's own reaction plan.
        rows (Sequence[dict]): Each condition's row of the conditions table.
        systems (Sequence): Each condition's System.
        perturbed (dict): ``perturbation_values``'s result.

    Returns:
        dict: ``max_abs_rhs_error`` (the largest difference), ``conditions`` (their number) and ``reference``.

    Raises:
        ConditionExportError: A condition whose rates differ.
    """
    import roadrunner

    from phoskintime.networkmodel.exchange.sbml import evaluate_reaction_plan_rhs

    worst = 0.0
    for k, (plan, row, sys_c) in enumerate(zip(plans, rows, systems)):
        ref = copy.deepcopy(plan)
        for key in list(ref.parameters):  # ℓ = ln θ coordinates: the plan's θ itself (the evaluator has no units)
            if key.startswith("ln_") and key[3:] in ref.assignments:
                ref.parameters[key[3:]] = math.exp(float(ref.parameters[key]))
                del ref.assignments[key[3:]]
        for pid, values in perturbed.items():
            pf, pa = values[k]
            ref.parameters[pid] = float(ref.parameters[pid]) * pf + pa
        rr = roadrunner.RoadRunner(str(path))
        for key, value in row.items():
            if key in ("conditionId", "conditionName") or key in plan.species:
                continue
            rr.model[key] = float(value)
        fl = list(rr.model.getFloatingSpeciesIds())
        order = [fl.index(sp) for sp in plan.state_map]
        grid = np.asarray(sys_c.kin.grid, dtype=float)
        times = [float(grid[0])] + ([float((grid[0] + grid[1]) / 2), float(grid[1])] if len(grid) > 1 else [])
        y = np.maximum(np.asarray(sys_c.y0(), dtype=float), 0.0) + 0.123
        # a delay chain's stages (T2.3) are states of both models: the same values in each (as exchange.sbml.verify_rhs)
        ruled = {z: 0.5 + 0.01 * n for n, z in enumerate(getattr(ref, "rate_rules", {}) or {})}
        for t in times:
            rr.model.setTime(float(t))
            state = np.empty(len(fl))
            state[order] = y
            rr.model.setFloatingSpeciesAmounts(state)
            for z, v in ruled.items():
                rr[z] = v
            na = rr.getRatesOfChangeNamedArray()
            cols = [c.strip("[]'").rstrip("'") for c in na.colnames]
            got = np.asarray(na, dtype=float).ravel()[[cols.index(sp) for sp in plan.state_map]]
            want = evaluate_reaction_plan_rhs(ref, sys_c, float(t), y, ruled=ruled)
            worst = max(worst, float(np.max(np.abs(got - want))))
            if not np.allclose(got, want, rtol=1e-8, atol=1e-9):
                raise ConditionExportError(f"PEtab export: the merged model differs from condition {row['conditionId']}"
                                           f"'s own model at t={t} (max abs rate error {worst:.3g})")
    return {"max_abs_rhs_error": worst, "conditions": len(plans), "reference": "roadrunner on the merged SBML"}


# --------------------------------------------------------------------------------------------------------------------
# merging the per-condition tables
# --------------------------------------------------------------------------------------------------------------------
def _skeleton(formula: str):
    """(the formula with every number replaced by ``{}``, the numbers)."""
    numbers = [float(m.group(0)) for m in _NUMBER.finditer(str(formula))]
    return _NUMBER.sub("{}", str(formula)), numbers


def placeholders(oid: str, forms: dict, kind: str):
    """The merged formula of one observable (``kind`` "observable") or noise model (``kind`` "noise") and the
    placeholder values per condition.

    The conditions' formulas must have the same text up to their numbers; a number that differs between them
    becomes ``<kind>Parameter<k>_<oid>``.

    Args:
        oid (str): Observable id.
        forms (dict): condition id -> that condition's formula.
        kind (str): "observable" or "noise".

    Returns:
        tuple: (formula, {condition id: [values]}); the values are empty when the formulas are all equal.

    Raises:
        ConditionExportError: Formulas that differ in more than their numbers.
    """
    from phoskintime.networkmodel.exchange.sbml import num

    cids = list(forms)
    if all(forms[c] == forms[cids[0]] for c in cids):
        return forms[cids[0]], {c: [] for c in cids}
    skel = {c: _skeleton(forms[c]) for c in cids}
    text, first = skel[cids[0]]
    if any(skel[c][0] != text for c in cids):
        raise ConditionExportError(f"PEtab export: the {kind} formula of {oid} differs between the conditions in "
                                   f"more than its numbers: {sorted(set(forms.values()))[:2]}")
    varying = [j for j in range(len(first)) if any(skel[c][1][j] != first[j] for c in cids)]
    fill, k = [], 0
    for j, value in enumerate(first):
        if j in varying:
            k += 1
            fill.append(f"{kind}Parameter{k}_{oid}")
        else:
            fill.append(num(value))
    return text.format(*fill), {c: [skel[c][1][j] for j in varying] for c in cids}


def merge_observables(tables: dict):
    """The observable table of the conditions' own ones, and the placeholder values per (condition, observable).

    Args:
        tables (dict): PEtab condition id -> that condition's ``observables.tsv`` as a DataFrame.

    Returns:
        tuple: (observable table, {(condition, oid): observable values}, {(condition, oid): noise values}).

    Raises:
        ConditionExportError: An observable whose formula or another column differs between the conditions in more
            than its numbers.
    """
    rows, obs_vals, noise_vals = {}, {}, {}
    order = list(dict.fromkeys(o for t in tables.values() for o in t["observableId"]))
    by = {c: t.set_index("observableId") for c, t in tables.items()}
    for oid in order:
        have = [c for c in tables if oid in by[c].index]
        row = by[have[0]].loc[oid].to_dict()
        for col in row:
            if col in ("observableFormula", "noiseFormula"):
                continue
            if any(by[c].loc[oid, col] != row[col] for c in have):
                raise ConditionExportError(f"PEtab export: {col} of {oid} differs between the conditions")
        formula, ov = placeholders(oid, {c: str(by[c].loc[oid, "observableFormula"]) for c in have}, "observable")
        noise, nv = placeholders(oid, {c: str(by[c].loc[oid, "noiseFormula"]) for c in have}, "noise")
        rows[oid] = {"observableId": oid, **{k: v for k, v in row.items()}, "observableFormula": formula,
                     "noiseFormula": noise}
        for c in have:
            obs_vals[(c, oid)], noise_vals[(c, oid)] = ov[c], nv[c]
    cols = list(next(iter(tables.values())).columns)
    return pd.DataFrame(list(rows.values()))[cols], obs_vals, noise_vals


def condition_measurements(tables: dict, obs_vals: dict, noise_vals: dict) -> pd.DataFrame:
    """The measurement table: every condition's rows with its ``simulationConditionId`` (the one place the
    multi-condition export sets it), and ``observableParameters`` / ``noiseParameters`` where an observable has
    placeholders.

    Args:
        tables (dict): PEtab condition id -> that condition's ``measurements.tsv`` (``simulationConditionId`` c0).
        obs_vals, noise_vals (dict): ``merge_observables``' placeholder values.

    Returns:
        pd.DataFrame: The rows, condition by condition.
    """
    from phoskintime.networkmodel.exchange.sbml import num

    frames = []
    for cid, t in tables.items():
        t = t.copy()
        t["simulationConditionId"] = cid
        if "preequilibrationConditionId" in t:  # steady_state_all: the condition's own pre-equilibration
            t["preequilibrationConditionId"] = pre_id(cid)
        for col, values in (("observableParameters", obs_vals), ("noiseParameters", noise_vals)):
            cells = [";".join(num(v) for v in values.get((cid, o), [])) for o in t["observableId"]]
            if any(cells) or any(values.get(k) for k in values):
                t[col] = [c if c else None for c in cells]
        frames.append(t)
    out = pd.concat(frames, ignore_index=True)
    for col in ("observableParameters", "noiseParameters"):
        if col in out and out[col].isna().all():
            out = out.drop(columns=[col])
    return out


# --------------------------------------------------------------------------------------------------------------------
# the export
# --------------------------------------------------------------------------------------------------------------------
def export_conditions(problem_def, theta, out, *, eff: dict, label: str = "", log_parameters: bool = False,
                      noise_variance: float = 0.5) -> dict:
    """Write the PEtab v1 problem of a multi-condition problem (see the module docstring).

    The files written are those of ``exchange.petab.export_problem``; ``conditions.tsv`` has one row per condition
    and ``phoskintime_reference.tsv`` a ``condition`` column.

    Args:
        problem_def: The finalised multi-condition problem (``conditions``, one objective part per condition).
        theta (np.ndarray): Raw parameter vector (the parameter table's nominal values).
        out (str | Path): Output folder (created).
        eff (dict): The effective settings (``run.run_settings``).
        label (str): Recorded in ``phoskintime_reference.json``.
        log_parameters (bool): As ``exchange.petab.export_problem``.
        noise_variance (float): As ``exchange.petab.export_problem``.

    Returns:
        dict: The content of ``phoskintime_reference.json``: the objective at ``theta`` (data terms summed over the
        conditions, the prior once), ``per_condition`` (each condition's own reference) and the merged model's check.

    Raises:
        ConditionExportError: A refused setting, or conditions whose models differ in more than this export writes.
    """
    from phoskintime.networkmodel.exchange import petab
    from phoskintime.networkmodel.exchange import sbml_model as sm

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    conditions = tuple(problem_def.conditions)
    why = refused_conditions(eff, conditions)
    objective = problem_def.numpy_objective()
    steady = str(getattr(objective.sys, "ic_policy", "data")) == "steady_state_all"
    if why:
        raise ConditionExportError("PEtab export refused: " + "; ".join(why))
    ids = petab_condition_ids(conditions)
    if steady and set(map(pre_id, ids)) & set(ids):
        raise ConditionExportError(f"PEtab export: a condition id is another condition's pre-equilibration id "
                                   f"({sorted(set(map(pre_id, ids)) & set(ids))}); rename the conditions")
    theta = np.asarray(theta, dtype=float)
    refs, plans, systems, drives, obs_t, meas_t, ref_t, files = {}, [], [], [], {}, {}, {}, {}
    work = Path(tempfile.mkdtemp(prefix=".conditions_", dir=out))
    try:
        for cid, cond, (oid_, part, _ov) in zip(ids, conditions, objective.parts):
            assert oid_ == cond.id
            folder = work / cid
            got = {}
            refs[cid] = petab.export_problem(_ConditionView(problem_def, cond, part), theta, folder, eff=eff,
                                             label=f"{label} [{cond.id}]", log_parameters=log_parameters,
                                             noise_variance=noise_variance, _plan_out=got)
            plans.append(got["plan"])
            systems.append(got["sys"])
            drives.append(sm._kinase_drives(got["plan"], got["sys"]))
            obs_t[cid] = pd.read_csv(folder / "observables.tsv", sep="\t")
            meas_t[cid] = pd.read_csv(folder / "measurements.tsv", sep="\t")
            ref_t[cid] = pd.read_csv(folder / "phoskintime_reference.tsv", sep="\t")
            files[cid] = {name: (folder / name).read_bytes() for name in ("parameters.tsv", "problem.yaml")
                          + ((petab.CORRELATION_FILE,) if (folder / petab.CORRELATION_FILE).is_file() else ())}
        first = files[ids[0]]
        for cid in ids[1:]:
            if files[cid] != first:
                raise ConditionExportError(f"PEtab export: the parameter table of condition {cid} is not condition "
                                           f"{ids[0]}'s (the parameters are shared)")
        merged, merged_drives, overrides = merge_plans(plans, drives)
        nmap = petab.name_map_of(problem_def)
        perturbed = perturbation_values(problem_def, objective.parts, nmap)
        rows, pre_rows = [], []
        for k, (cid, cond) in enumerate(zip(ids, conditions)):
            row = {"conditionId": cid, "conditionName": str(cond.id), CONDITION_INDEX: float(k)}
            for pid, values in perturbed.items():
                row[f"pf_{pid}"], row[f"pa_{pid}"] = float(values[k][0]), float(values[k][1])
            row.update({key: values[k] for key, values in overrides.items()})
            if steady:  # the condition's rest point (KNOWN_ISSUES V62): its own pre-equilibration condition
                pre_rows.append({**row, "conditionId": pre_id(cid), "conditionName": f"{cond.id} (pre-equilibration)",
                                 "preeq_flag": 1.0})
                row.update({key: float("nan") for key in overrides if key in merged.species})
                row["preeq_flag"] = 0.0
            rows.append(row)
        check = sm.write_sbml(merged, systems[0], out / "model.xml", drive_formulas=merged_drives)
        if check["errors"]:
            raise ConditionExportError(f"PEtab export: the merged SBML model has {check['errors']} errors: "
                                       f"{check['messages']}")
        if perturbed:
            write_perturbations(out / "model.xml", perturbed)
            check = sm.validate_sbml(out / "model.xml")
            if check["errors"]:
                raise ConditionExportError(f"PEtab export: the merged SBML model has {check['errors']} errors after "
                                           f"the perturbations: {check['messages']}")
        merged_check = check_merged(out / "model.xml", plans, rows, systems, perturbed)
        observables, obs_vals, noise_vals = merge_observables(obs_t)
        observables.to_csv(out / "observables.tsv", sep="\t", index=False)
        condition_measurements(meas_t, obs_vals, noise_vals).to_csv(out / "measurements.tsv", sep="\t", index=False)
        petab.write_conditions_table(out, pre_rows + rows)
        for name, data in first.items():
            (out / name).write_bytes(data)
        if petab.CORRELATION_FILE not in first:
            (out / petab.CORRELATION_FILE).unlink(missing_ok=True)
        pd.concat([t.assign(condition=c) for c, t in ref_t.items()], ignore_index=True).to_csv(
            out / "phoskintime_reference.tsv", sep="\t", index=False)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    terms = objective.terms(theta)
    one = refs[ids[0]]
    ref = {"run": str(label), "model_code": one["model_code"], "observation_model": one["observation_model"],
           "objective_at_theta_hat": float(terms["objective"]), "data_term": float(terms["data_term"]),
           "prior_term": float(terms["prior_term"]),
           "breakdown": {k: float(v) for k, v in terms["breakdown"].items() if not isinstance(v, dict)},
           "n_measurements": int(sum(r["n_measurements"] for r in refs.values())),
           "conditions": [{"conditionId": cid, "condition": str(c.id)} for cid, c in zip(ids, conditions)],
           "perturbed_parameters": sorted(perturbed), "condition_overrides": sorted(overrides),
           "rhs_check": merged_check,
           "observable_self_check_max_rel": max(float(r["observable_self_check_max_rel"]) for r in refs.values()),
           "rna_reference_time": one["rna_reference_time"], "parameterisation": one["parameterisation"],
           "constant_offset_note": one["constant_offset_note"] + "; summed over the conditions",
           "noise_variance": one["noise_variance"], "data_term_factor": one["data_term_factor"],
           "constant_offset": float(sum(float(r["constant_offset"]) for r in refs.values())),
           "per_condition": {cid: {k: r[k] for k in ("data_term", "n_measurements", "constant_offset",
                                                     "observable_self_check_max_rel")} for cid, r in refs.items()}}
    (out / "phoskintime_reference.json").write_text(json.dumps(ref, indent=2, default=float) + "\n", encoding="utf-8")
    return ref
