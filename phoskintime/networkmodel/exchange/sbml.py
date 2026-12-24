#!/usr/bin/env python3
"""The reaction plan of the network model and the SBML export of a finished run.

``make_plan`` describes the model of a System as reactions, species, assignment rules (drives, site drives, TF inputs,
synthesis) and events for every model family (0 distributive, 1 sequential, 2 combinatorial, 4 saturation); it is the
model definition the run's SBML model is written from (``phoskintime.networkmodel.exchange.sbml_model``, sbmlutils) and that the
simulations (``phoskintime.networkmodel.sim.simulate_sbml``), the PEtab problem (``phoskintime.networkmodel.exchange.petab``) and the fit use.
``evaluate_reaction_plan_rhs`` is the plan's right-hand side in numpy; ``verify_rhs`` checks a written SBML model in
roadrunner against it.

``main`` (``pixi run phoskintime export sbml --run <run folder> [--out <folder>]``) writes the SBML model of a finished
run at its fitted θ̂: rebuilt from the run's model specification (``phoskintime.networkmodel.fit.problem.load_problem``), written with
sbmlutils and checked in roadrunner.

See Also:
    - [SBML](https://github.com/sbmlteam/sbml-specifications) ([Keating et al. 2020](https://doi.org/10.15252/msb.20199110)):
      [docs](https://sbml.org/documents/specifications/)
    - [sbmlutils](https://github.com/matthiaskoenig/sbmlutils) ([König 2026](https://doi.org/10.5281/zenodo.25436874)):
      [docs](https://matthiaskoenig.github.io/sbmlutils/), [tutorial](https://matthiaskoenig.github.io/sbmlutils/creation/)
    - [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)):
      [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/)
    - [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)):
      [docs](https://libroadrunner.readthedocs.io/en/latest/), [tutorial](https://libroadrunner.readthedocs.io/en/latest/tutorial/tutorial.html)
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

try:
    import libsbml
except ImportError:  # Plan-generation and pure-Python tests still work.
    libsbml = None



@dataclass(frozen=True)
class ReactionDef:
    """One SBML reaction of an export plan.

    Attributes:
        id (str): SBML reaction id (built with ``sid("rx", kind, label)``).
        name (str): Human-readable name, ``"<kind> <label>"``.
        reactants (tuple[str, ...]): Species ids consumed with stoichiometry 1.
        products (tuple[str, ...]): Species ids produced with stoichiometry 1.
        modifiers (tuple[str, ...]): Species ids that appear in the rate law without being consumed (de-duplicated).
        formula (str): Kinetic law in SBML L3 infix syntax.
        reversible (bool): SBML ``reversible`` flag; set for phosphorylation reactions of a site whose fitted drive
            is negative somewhere on the kinase grid.
        sbo (str | None): SBO term of the reaction (from the mechanism file).
        go (str | None): GO biological process of the reaction (from the mechanism file).
    """
    id: str
    name: str
    reactants: tuple[str, ...]
    products: tuple[str, ...]
    modifiers: tuple[str, ...]
    formula: str
    reversible: bool = False
    sbo: str | None = None  # the mechanism file's SBO term and GO process of the reaction kind
    go: str | None = None


@dataclass
class ExportPlan:
    """Library-independent description of the SBML model to write.

    Built by ``make_plan``; evaluated by ``evaluate_reaction_plan_rhs`` and written by ``write_sbml``.

    Attributes:
        genes (list[str]): Gene/protein names in model order.
        sites (dict[str, list[str]]): Phosphosites per gene, in model order.
        kinases (list[str]): Kinase names in model order.
        species (dict[str, float | None]): Species id to initial amount; ``None`` marks a boundary species whose
            value is set by an assignment rule (the kinase inputs).
        parameters (dict[str, float | None]): Parameter id to value; ``None`` for parameters set by an assignment.
        assignments (dict[str, str]): Assignment-rule target to SBML formula.
        reactions (list[ReactionDef]): All reactions.
        notes (list[str]): Free-text notes written into the SBML model notes.
        raw_kinase_grid (list[float]): Time grid of the kinase-input matrix.
        raw_kinase_matrix (list[list[float]]): Kinase-input values, one row per kinase.
        counts (dict[str, int]): Summary counts (genes, kinases, sites, species, reactions, assignments,
            reaction_modifiers).
        model_code (int): networkmodel model family (0, 1, 2 or 4; see ``MODEL_NAMES``).
        state_map (list[str]): SBML species id of every state index of the System (``sys_obj.idx``).
        events (list): SBML events as ``(id, trigger formula, [(target, formula), ...])``.
    """
    genes: list[str]
    sites: dict[str, list[str]]
    kinases: list[str]
    species: dict[str, float | None] = field(default_factory=dict)
    parameters: dict[str, float | None] = field(default_factory=dict)
    assignments: dict[str, str] = field(default_factory=dict)
    reactions: list[ReactionDef] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    raw_kinase_grid: list[float] = field(default_factory=list)
    raw_kinase_matrix: list[list[float]] = field(default_factory=list)
    #: kinase species id -> the mechanism file's input formula u_k(t) (model.inputs, in ``time``); the SBML writer
    #: uses it instead of the PCHIP through raw_kinase_matrix
    kinase_formulas: dict[str, str] = field(default_factory=dict)
    #: K_<k> -> the activity of a kinase whose mechanism file's K is not v0.7.1's, written over its drive K_<k>
    #: (exchange.sbml_model writes it as the Kt_<k> rule; v0.7.1's K is ck * K there)
    kinase_activity: dict[str, str] = field(default_factory=dict)
    #: U_<id> -> the formula (in ``time``) of a global input of the mechanism file (model.inputs; boundary species)
    input_formulas: dict[str, str] = field(default_factory=dict)
    #: the SBML name of the kinase drive's gain (``ck`` in the presets), or None for a drive without gain
    gain: str | None = "ck"
    counts: dict[str, int] = field(default_factory=dict)
    # VAL (final phase): the model family, the SBML species of every state index (the System's state layout), and events
    # [(id, trigger formula, [(target, formula)])] (the PEtab export stores R(t_rna_base) with one).
    model_code: int = 0
    state_map: list[str] = field(default_factory=list)
    events: list = field(default_factory=list)
    # the kinase drive of the plan: extrapolation after the last knot and its time constant (KinaseDrive's values)
    drive_extrapolation: str = "hold"
    drive_tau: float = 60.0
    # tf_orphan_policy "data_drive" (N31): species id -> (grid, values, extrapolation, tau) of a driven protein's
    # activity, the PCHIP drive through its own data that replaces its activity in the TF input
    tf_drives: dict = field(default_factory=dict)
    #: V71: TFD_<tf> -> the latent TF's curve (model.latent_tf.symbolic_pchip; no units, time in min as a number)
    latent_drives: dict = field(default_factory=dict)
    #: TFOpt#31: TFD_<tf> -> the declared tf_drive's formula of a TF without data (model.inputs.sbml_formula, in
    #: ``time``; scaled to 1 at the run's reference time)
    declared_tf_drives: dict = field(default_factory=dict)
    # initial_condition_policy steady_state_all in PEtab (PHASE_FINAL_ADD7 item 10): rate rules {target: formula},
    # explicit parameter units {id: "dimensionless" | "per_min" | "min"}, and the symbol the drives read instead of
    # ``time`` (t_drive = t0 + (time - t0)(1 - preeq_flag): the drive held at t0 during pre-equilibration)
    rate_rules: dict = field(default_factory=dict)
    #: parameter id -> SBML formula of its initial assignment: the initial amounts a formula reads ({P0}, {R0}, {x0}:
    #: P0_<gene>, R0_<gene>, x0_<gene>_<site>), so they follow the model's actual initial state
    initial_assignments: dict = field(default_factory=dict)
    #: the mechanism file's [[functions]]: id -> model.formula.FunctionDef (the built-in ones are always callable)
    functions: dict = field(default_factory=dict)
    #: parameter id -> unit of a group computed at t0 (``initial`` in [[parameters]]; its formula is in
    #: initial_assignments)
    derived_units: dict = field(default_factory=dict)
    #: species id -> SBML formula of its initial amount: the per-layer rule's steady state (initial_condition_policy
    #: "per_layer", KNOWN_ISSUES N18; exchange.rest_start)
    species_initial: dict = field(default_factory=dict)
    #: the conservation laws of the reactions, {species: coefficient} each (model.conservation; [] for the shipped
    #: files): the steady-state solve takes its method from them
    conservation_laws: list = field(default_factory=list)
    parameter_units: dict = field(default_factory=dict)
    #: SBML ids of the parameters of dimensionless groups (the parameter table's ``unit``; named parameters): the
    #: others of a group are per_min
    dimensionless: set = field(default_factory=set)
    drive_time: str | None = None
    # the mechanism file the reactions come from (phoskintime.networkmodel.model.mechanism): name, family, path, sha256, ptm name
    mechanism: dict = field(default_factory=dict)
    #: the model's model.forms.Forms when its forms are generated ([[site_groups]]; None for a shipped set, whose
    #: record ``mechanism["forms"]`` names it): ``model.forms.forms_of_plan`` reads it
    forms: object = None
    #: a generated table's form id -> {site: state} of its modified sites (F_<gene>_<code>; model.form_table)
    form_states: dict = field(default_factory=dict)
    #: the mechanism file's [[compartments]]: id -> size, the first the home compartment (model.templates); empty:
    #: one compartment ``cell`` of size 1 (the presets)
    compartments: dict = field(default_factory=dict)
    #: species id -> its compartment, for the species outside the home compartment (model.templates copies)
    species_compartments: dict = field(default_factory=dict)
    #: species id -> SBML name of the species of the extra block (model.templates: copies, free kinases, complexes)
    species_names: dict = field(default_factory=dict)
    #: species id -> (kind, protein or kinase, ...) of the species of the extra block (model.templates.Extra)
    extras: dict = field(default_factory=dict)
    #: species id -> SBO term of a declared species with its own ``sbo`` ([[species]], KNOWN_ISSUES V51)
    species_sbo: dict = field(default_factory=dict)


def sid(prefix: str, *parts: object) -> str:
    """Build a valid SBML SId from a prefix and name parts.

    Every part is converted to a string, characters outside ``[A-Za-z0-9_]`` become ``_``, runs of ``_`` are collapsed
    and leading/trailing ``_`` stripped; the tokens are joined with ``_`` and prefixed with ``id_`` if the result
    does not start with a letter or ``_``. Uniqueness is not guaranteed here; it is checked explicitly when ids are
    added to a plan.

    Args:
        prefix (str): Leading token, e.g. ``"R"``, ``"X"`` or ``"rx"``.
        *parts (object): Further tokens (gene, site, kinase names, ...).

    Returns:
        str: The sanitised identifier.

    Raises:
        ValueError: If a token is empty after sanitising.
    """
    tokens = []
    for part in (prefix,) + parts:
        s = re.sub(r"[^A-Za-z0-9_]", "_", str(part))
        s = re.sub(r"_+", "_", s).strip("_")
        if not s:
            raise ValueError(f"Empty SBML identifier token: {part!r}")
        tokens.append(s)
    result = "_".join(tokens)
    if not re.match(r"^[A-Za-z_]", result):
        result = "id_" + result
    return result


def num(value: float) -> str:
    """Format a number for an SBML formula with full double precision (``.17g``).

    Args:
        value (float): Value to format.

    Returns:
        str: The formatted number.

    Raises:
        ValueError: If the value is not finite.
    """
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value in SBML: {value}")
    return format(value, ".17g")


def piecewise_pchip(times, levels, slopes, extrapolation: str = "hold", tau: float = 60.0) -> str:
    """Exact SBML piecewise cubic of the PCHIP kinase drive (N17; same knots, values and Fritsch–Carlson slopes as
    phoskintime.networkmodel.model.kinase_drive.KinaseDrive). One cubic per knot interval in power form about its left knot:
    y_i + d_i·u + c2·u² + c3·u³ (u = time − t_i); before the first knot the first value; after the last knot the
    configured extrapolation ("hold": last value; "baseline": 1 + (y_last − 1)·exp(−(time − t_last)/tau)).

    Args:
        times: Strictly increasing, finite knot times (at least two).
        levels: Finite value at each knot.
        slopes: Finite PCHIP slope at each knot.
        extrapolation (str): ``"hold"`` or ``"baseline"``.
        tau (float): Decay time constant for ``"baseline"``.

    Returns:
        str: An SBML ``piecewise`` expression in ``time``.

    Raises:
        ValueError: If the inputs are invalid or the extrapolation is unknown.
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(levels, dtype=float)
    d = np.asarray(slopes, dtype=float)
    if not (t.ndim == y.ndim == d.ndim == 1 and t.size == y.size == d.size >= 2):
        raise ValueError("PCHIP drive needs matching times, levels and slopes with at least two knots")
    if np.any(~np.isfinite(t)) or np.any(~np.isfinite(y)) or np.any(~np.isfinite(d)) or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid kinase input grid, values or slopes")
    terms = [num(y[0]), f"lt(time, {num(t[0])})"]
    for i in range(t.size - 1):
        h = t[i + 1] - t[i]
        m = (y[i + 1] - y[i]) / h
        c2 = (3.0 * m - 2.0 * d[i] - d[i + 1]) / h
        c3 = (d[i] + d[i + 1] - 2.0 * m) / (h * h)
        u = f"(time - {num(t[i])})"
        expr = f"{num(y[i])} + {num(d[i])}*{u} + {num(c2)}*{u}*{u} + {num(c3)}*{u}*{u}*{u}"
        cond = f"lt(time, {num(t[i + 1])})" if i < t.size - 2 else f"leq(time, {num(t[i + 1])})"
        terms += [expr, cond]
    if extrapolation == "hold":
        terms.append(num(y[-1]))
    elif extrapolation == "baseline":
        terms.append(f"1 + ({num(y[-1])} - 1)*exp(-(time - {num(t[-1])})/{num(tau)})")
    else:
        raise ValueError(f"Unknown drive_extrapolation {extrapolation!r}")
    return f"piecewise({', '.join(terms)})"


def _species_ids(genes: list[str], sites: dict[str, list[str]], kinases: list[str]):
    """Raise ValueError if two species get the same SId after sanitising (``sid``)."""
    all_ids = [sid("R", g) for g in genes] + [sid("P", g) for g in genes]
    all_ids += [sid("X", g, site) for g in genes for site in sites[g]]
    all_ids += [sid("K", k) for k in kinases]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("SBML SId collision after sanitizing gene/site names")


from phoskintime.networkmodel.model.families import MODEL_NAMES  # noqa: E402  (the one table, model.families)


def kinase_tf_driver(plan, sys_obj, kinase: str, gain: str | None = "ck") -> str:
    """The TF-input term of a TF that is itself the kinase ``kinase``, KNOWN_ISSUES V33.

    In the plan ``K_<kinase>`` is the kinase activity c_k·K (1/min); the TF input is dimensionless.
    ``tf_kinase_input = "activity"`` (the former default): the activity read on a 1-min time scale,
    ``K_<kinase> * tf_activity_time`` with the constant tf_activity_time = 1 min (the units are consistent).
    ``"drive"`` (default since v0.7.0): the dimensionless drive ``K_<kinase> / ck_<kinase>`` (c_k no longer scales
    transcription).
    """
    if str(getattr(sys_obj, "tf_kinase_input", "activity")) == "drive":
        if gain is None:  # a drive without gain (model.inputs gain = "none"): K is the drive
            return sid("K", kinase)
        return f"({sid('K', kinase)} / {sid(gain, kinase)})"
    plan.parameters["tf_activity_time"] = 1.0
    plan.parameter_units["tf_activity_time"] = "min"
    return f"({sid('K', kinase)} * tf_activity_time)"


def _expand(a, env, sets) -> str:
    """The SBML text of the assignment ``a`` (model.assignments) for one entity."""
    from phoskintime.networkmodel.model.assignments import AssignmentError, expand

    try:
        return expand(a.formula, env, sets, num=num)
    except AssignmentError as e:
        raise ValueError(f"[[assignments]] {a.id} ({a.per}): {e}") from None


def make_plan(sys_obj, fitted: dict[str, Any], *, drive_extrapolation: str | None = None,
              drive_baseline_tau: float | None = None, model_code: int = 0, mechanism=None) -> ExportPlan:
    """Build reaction and assignment definitions from the System's topology and a mechanism file.

    The state layout is the mechanism file's ``[forms]`` (``phoskintime.networkmodel.model.forms``): ``singletons``
    (species R, P, X_<gene>_<site>), ``prefixes`` (form j = the sites up to j modified, residue order; species
    X_<gene>_<site j>) or ``subsets`` (one species M_<gene>_<mask> per modification pattern). The reactions and their
    rate laws come from the mechanism (``phoskintime.networkmodel.model.mechanism``): ``mechanism`` (a Mechanism or a
    file), else the System's ``mechanism`` attribute, else PhosKinTime's own file of ``model_code``
    (``models/<family>.toml``); a shipped family label must be the model code's (``model_code`` is otherwise a record).

    Kinase inputs become boundary species set by an assignment ``c_k * <PCHIP drive>``; site drives ``S`` are
    assignments ``sum(w * K)`` over the row of ``W_global``; TF input, its squashed form ``q`` and the synthesis rate
    are assignments as in the backend.

    Args:
        sys_obj: Rebuilt system (needs ``idx``, ``kin``, ``W_global``, ``tf_mat``, ``tf_deg`` and ``y0()``).
        fitted (dict[str, Any]): Fitted parameters as returned by ``read_fitted_params``.
        drive_extrapolation (str | None): Extrapolation after the last kinase knot, passed to ``KinaseDrive``
            (``None``: its default).
        drive_baseline_tau (float | None): Time constant for the ``"baseline"`` extrapolation, passed to
            ``KinaseDrive``.
        model_code (int): The run's model code (``MODEL_NAMES``): the default file, and the record.
        mechanism (Mechanism | str | Path | None): The mechanism file (see above).

    Returns:
        ExportPlan: The complete plan, with ``state_map`` and ``counts`` filled.

    Raises:
        ValueError: On an unknown model code, inconsistent or non-finite inputs, negative initial states,
            identifier collisions, or an empty reaction/modifier graph.
    """
    if model_code not in MODEL_NAMES:
        raise ValueError(f"Unknown model code {model_code}; supported {sorted(MODEL_NAMES)}")
    from phoskintime.networkmodel.model import mechanism as _mech

    mech = mechanism if mechanism is not None else getattr(sys_obj, "mechanism", None)
    mech = mech if isinstance(mech, _mech.Mechanism) else _mech.for_run(str(mech) if mech else "", model_code)
    if mech.model_code is not None and mech.model_code != int(model_code):
        raise ValueError(f"mechanism {mech.name!r} (family {mech.family}) is not model code {model_code}")
    idx = sys_obj.idx
    # the state layout is the mechanism file's [forms] (model.forms); the System's index must have been built with it
    forms = mech.forms
    idx_forms = getattr(idx, "forms", None)
    if idx_forms is not None and idx_forms != forms:
        raise ValueError(f"mechanism {mech.name!r} has [forms] sets = {forms.sets!r}, but the System's index was built "
                         f"for {idx_forms.sets!r}")
    genes = list(map(str, idx.proteins))
    kinases = list(map(str, idx.kinases))
    sites = {str(g): list(map(str, idx.sites[i])) for i, g in enumerate(genes)}
    _species_ids(genes, sites, kinases)
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    ptable = ParameterTable.of(mech)
    from phoskintime.networkmodel.model.assignments import DEFAULT as _DEFAULT_ASSIGNMENTS

    assigns = tuple(getattr(mech, "assignments", None) or _DEFAULT_ASSIGNMENTS)  # [[assignments]] (model.assignments)
    missing = [a for a in ("K", "S", "synth") if a not in {x.id for x in assigns}]
    if missing:
        raise ValueError(f"mechanism {mech.name!r}: no assignment {missing}")
    plan = ExportPlan(genes, sites, kinases, model_code=int(model_code),
                      mechanism={"name": mech.name, "family": mech.family, "path": mech.path, "sha256": mech.sha256,
                                 "ptm": mech.ptm["name"], "forms": mech.forms.sets})
    plan.functions = dict(getattr(mech, "functions", None) or {})  # [[functions]] (model.formula)
    if forms.is_generated:
        plan.forms = forms
    grid = np.asarray(sys_obj.kin.grid, dtype=float)
    Kmat = np.asarray(sys_obj.kin.Kmat, dtype=float)
    if Kmat.shape != (len(kinases), len(grid)):
        raise ValueError("Rebuilt KinaseInput time grid does not match data matrix")
    plan.raw_kinase_grid = grid.tolist()
    plan.raw_kinase_matrix = Kmat.tolist()
    from phoskintime.networkmodel.model.inputs import InputError, gain_group

    try:  # the kinase drive's gain (model.inputs: [[inputs]] kinase_drive gain; c_k in the presets), or None
        gain = gain_group(mech, ptable)
    except InputError as e:
        raise ValueError(f"mechanism {mech.name!r}: {e}") from None
    plan.gain = None if gain is None else gain.sbml
    gain_values = np.ones(len(kinases)) if gain is None else np.asarray(fitted[gain.id])
    all_drives = np.asarray(sys_obj.W_global @ (Kmat * gain_values[:, None]))
    if not np.all(np.isfinite(all_drives)):
        raise ValueError("Nonfinite fitted site phosphorylation drives")
    if np.any(all_drives < -1e-10):
        plan.notes.append("Some fitted phosphorylation drives are negative; these imply signed ")
        plan.notes.append("effective reversible fluxes, not conventional nonnegative enzyme rates.")
    # under "per_layer" the data-built state: the steady-state species get their initial assignment below (sys.y0()
    # evaluates this model)
    rest = sys_obj.rest_states() if hasattr(sys_obj, "rest_states") else None
    y0 = np.asarray(sys_obj.data_y0() if rest is not None else sys_obj.y0(), dtype=float)
    if y0.size != idx.state_dim or np.any(~np.isfinite(y0)):
        raise ValueError("Initial-condition state vector invalid")
    if np.any(y0 < 0):
        raise ValueError("Negative initial state would invalidate the reaction interpretation")

    def add_species(key: str, initial: float | None):
        if key in plan.species or key in plan.parameters:
            raise ValueError(f"Duplicate SBML identifier: {key}")
        plan.species[key] = initial

    def add_param(key: str, value: float | None):
        if key in plan.parameters or key in plan.species:
            raise ValueError(f"Duplicate SBML identifier: {key}")
        plan.parameters[key] = value

    def add_group_param(g, key: str, value: float | None):
        """A parameter of the table's group ``g``, with the group's unit."""
        add_param(key, value)
        if g.unit == "dimensionless":
            plan.dimensionless.add(key)
        elif g.unit == "min":  # a time (T2.3: a delay); the SBML model writes the parameter in min
            plan.parameter_units[key] = "min"

    def add_assignment(key: str, expr: str):
        if key not in plan.parameters and key not in plan.species:
            raise ValueError(f"Undefined assignment target: {key}")
        if key in plan.assignments:
            raise ValueError(f"Duplicate assignment target: {key}")
        plan.assignments[key] = expr

    def assign(a, key: str, expr: str, env: dict, sets: dict):
        """The assignment ``a`` of one entity: a plain assignment rule, or (``delay``, T2.3) the chain of stages
        z_1..z_N (rate rules, each starting at the formula's value at t0) with ``key`` = z_N."""
        if not getattr(a, "delay", ()):
            add_assignment(key, expr)
            return
        from phoskintime.networkmodel.model.assignments import AssignmentError, expand, stage_ids

        mean, n = a.delay
        try:
            mean_expr = expand(mean, env, sets, num=num)
        except AssignmentError as e:
            raise ValueError(f"[[assignments]] {a.id} ({a.per}) delay mean: {e}") from None
        rate = f"({n} / ({mean_expr}))"
        prev = f"({expr})"
        for z in stage_ids(key, n):
            add_param(z, 0.0)
            plan.parameter_units[z] = a.unit or "dimensionless"
            plan.rate_rules[z] = f"{rate} * ({prev} - {z})"
            plan.initial_assignments[z] = expr
            prev = z
        add_assignment(key, prev)

    def add_reaction(kind: str, label: str, reactants: list[str], products: list[str],
                     modifiers: list[str], formula: str, reversible: bool = False, sbo=None, go=None):
        rid = sid("rx", kind, label)
        if any(r.id == rid for r in plan.reactions):
            raise ValueError(f"Duplicate SBML reaction: {rid}")
        all_participants = reactants + products + modifiers
        unknown = set(all_participants) - set(plan.species)
        if unknown:
            raise ValueError(f"Reaction {rid} references unknown species {unknown}")
        plan.reactions.append(ReactionDef(rid, f"{kind} {label}", tuple(reactants),
                                          tuple(products), tuple(dict.fromkeys(modifiers)), formula, reversible,
                                          sbo, go))

    # Observed kinase-input time series are boundary species (not inferred states), encoded as the same PCHIP drive
    # as the fit (N17), with the run's extrapolation policy after the last knot.
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    drive = KinaseDrive(grid, Kmat, extrapolation=drive_extrapolation, tau=drive_baseline_tau)
    plan.drive_extrapolation, plan.drive_tau = str(drive.extrapolation), float(drive.tau)
    _input = mech.inputs.get("kinase_drive")
    if _input is not None and _input.kind == "kinopt_activity":
        plan.notes.append("Kinase drive: PCHIP through the measured points; for the kinases of the kinopt_activity "
                          "input the knots are KinOpt's β-weighted mean of protein and own-site fold changes.")
    if _input is not None and _input.kind == "smoothing_spline":
        plan.notes.append("Kinase drive: PCHIP through knots that, for the kinases of the smoothing_spline input, are "
                          "a cubic smoothing spline through the measured points (λ by GCV or fixed; run log).")
    if _input is None or _input.kind == "data":
        plan.notes.append(f"Kinase drive: PCHIP through the measured points; after the last knot: {drive.extrapolation}"
                          + (f" (tau = {drive.tau:g} min)" if drive.extrapolation == "baseline" else "") + ".")
    from phoskintime.networkmodel.model.inputs import FROM_DATA, sbml_formula

    prescribed = mech.inputs.get("kinase_drive")
    if prescribed is not None and prescribed.kind in FROM_DATA:  # knots from the data
        prescribed = None
    if prescribed is not None:
        plan.notes.append(f"Kinase drive: the mechanism file's input ({prescribed.kind}"
                          + (f": {prescribed.expression.text}" if prescribed.kind == "expr" else "")
                          + "), an input on its own grid, not data.")
    from phoskintime.networkmodel.model.assignments import is_shipped

    gene_names = set(genes)
    kinase_names = set(map(str, kinases))
    tf_names = set(getattr(idx, "tfs", None) or ())
    # the mechanism file's held groups (estimate = false): model constants of the System, not in θ
    fitted = {**{k: v for k, v in (getattr(sys_obj, "held_groups", None) or {}).items()}, **fitted}

    def has(item, gene) -> bool:
        """Whether a parameter group or assignment exists for ``gene``: ``where = "kinase"`` keeps the proteins
        that are kinases of the network (and their sites)."""
        where = getattr(item, "where", "")
        return not where or str(gene) in (kinase_names if where == "kinase" else tf_names)

    # a group with where = "kinase": entity -> its position in the group's values (model.parameter_table.entities)
    position = {g.id: {e: n for n, e in enumerate(ptable.entities(g, idx))} for g in ptable.groups
                if getattr(g, "where", "")}

    # the mechanism file's global inputs (model.inputs per = "global"): boundary species U_<id> set by their formula,
    # read as {input.<id>} and as the source of a file's own edge set (model.edges)
    from phoskintime.networkmodel.model.inputs import global_inputs

    inputs_env = {}
    for inp in global_inputs(mech.inputs):
        uid = sid("U", inp.id)
        add_species(uid, None)
        plan.input_formulas[uid] = sbml_formula(inp, "")
        add_assignment(uid, plan.input_formulas[uid])
        inputs_env[f"input.{inp.id}"] = uid
    from phoskintime.networkmodel.model import edges as _edges

    own_sets = _own_edge_sets(_edges.own(mech), genes, sites, kinases, inputs_env, plan)
    # the file's declared species ([[species]], model.templates; KNOWN_ISSUES V51): {<id>} -> sp_<id> in every scope
    from phoskintime.networkmodel.model.templates import SPECIES_PREFIX

    declared_species = tuple(getattr(getattr(forms, "templates", None), "species", ()) or ())
    species_env = {x.id: sid(SPECIES_PREFIX, x.id) for x in declared_species}

    def kinase_env(kinase):
        """The placeholders of a kinase's scope (model.assignments): its parameters, K, and its own protein's
        per-protein assignments ({protein.<id>}, when the kinase is a protein of the model)."""
        env = {"kinase": kinase, "K": sid("K", kinase), "__protein__": kinase in gene_names, **inputs_env, **species_env,
               **{g.sbml: g.sbml for g in ptable.groups if g.per == "global"},
               **{g.sbml: sid(g.sbml, kinase) for g in ptable.groups if g.per == "kinase"}}
        if kinase in gene_names:
            env.update({f"protein.{a.id}": sid(a.id, kinase) for a in assigns if a.per == "protein" and has(a, kinase)})
        return env

    def kinase_sets(kinase):
        """A file's own edge sets into the kinase (model.edges, target = "kinase")."""
        return {sid_: rows.get(kinase, []) for sid_, (target, rows) in own_sets.items() if target == "kinase"}

    for k, kinase in enumerate(kinases):
        kid = sid("K", kinase)
        add_species(kid, None)
        if gain is not None:
            add_group_param(gain, sid(gain.sbml, kinase), float(fitted[gain.id][k]))
        for g in ptable.groups:  # the file's other groups per kinase (none in the shipped files)
            if g.per == "kinase" and (gain is None or g.id != gain.id):
                add_group_param(g, sid(g.sbml, kinase), float(np.asarray(fitted[g.id], dtype=float)[k]))
        if prescribed is None or not prescribed.covers(str(kinase)):  # v0.7.1: PCHIP through the kinase's data
            u = piecewise_pchip(grid, Kmat[k], drive.slopes[k], drive.extrapolation, drive.tau)
        else:  # the mechanism file's [[inputs]] kinase_drive (model.inputs): its own formula and grid
            u = sbml_formula(prescribed, str(kinase))
            plan.kinase_formulas[kid] = u
        a_k = next(x for x in assigns if x.id == "K")  # [[assignments]] K (model.assignments; v0.7.1: {ck} * {drive})
        env = kinase_env(kinase)
        add_assignment(kid, _expand(a_k, {**env, "drive": f"({u})"}, kinase_sets(kinase)))
        if not is_shipped(a_k):  # the SBML model's Kt_<k>: the activity over the drive species K_<k>
            plan.kinase_activity[kid] = _expand(a_k, {**env, "drive": kid}, kinase_sets(kinase))
    for a in assigns:
        if a.per == "kinase" and a.id != "K":
            for k, kinase in enumerate(kinases):
                env = kinase_env(kinase)
                add_param(sid(a.id, kinase), None)
                assign(a, sid(a.id, kinase), _expand(a, env, kinase_sets(kinase)), env, kinase_sets(kinase))
    for a in assigns:
        if a.per == "global":
            env = {**{g.sbml: g.sbml for g in ptable.groups if g.per == "global"}, **inputs_env, **species_env,
                   **{x.id: x.id for x in assigns if x.per == "global"}}
            assign(a, a.id, _expand(a, env, {}), env, {})

    # tf_orphan_policy "data_drive" (N31): a driven protein's activity in the TF input is the PCHIP drive through its
    # own data (backend: P_vec[tf_index] = drive), a boundary input like the kinase drives.
    driven: dict[str, str] = {}
    tfd = getattr(sys_obj, "tf_drive", None)
    if tfd is not None:
        t_grid = np.asarray(tfd.grid, dtype=float)
        t_vals = np.atleast_2d(np.asarray(tfd.values, dtype=float))
        t_drive = KinaseDrive(t_grid, t_vals)
        for j, name in enumerate(tfd.names):
            key = sid("TFD", name)
            add_species(key, None)
            add_assignment(key, piecewise_pchip(t_grid, t_vals[j], t_drive.slopes[j], t_drive.extrapolation,
                                                t_drive.tau))
            plan.tf_drives[key] = (t_grid.tolist(), t_vals[j].tolist(), str(t_drive.extrapolation),
                                   float(t_drive.tau))
            driven[str(name)] = key
    # TFOpt#31 (owner decision 2026-12-24): a TF without data that a declared [[inputs]] tf_drive covers: its activity
    # is the input's own formula (model.inputs.sbml_formula), a boundary input like a data drive
    dec = getattr(sys_obj, "tf_declared_drive", None)
    if dec is not None:
        for name in dec.names:
            key = sid("TFD", name)
            add_species(key, None)
            formula = sbml_formula(dec.input, str(name))
            add_assignment(key, formula)
            plan.declared_tf_drives[key] = formula
            driven[str(name)] = key
    # V71 (owner decision 2026-12-22): a latent TF's activity is the PCHIP curve through its fitted knots
    # (model.latent_tf): the knots are the table's tf_latent parameters (t0's fixed at 1), the Fritsch-Carlson slopes
    # assignment rules of them, the curve the TFD_ species' assignment -- the same curve at every value of the knots
    lat = getattr(sys_obj, "tf_latent_drive", None)
    if lat is not None:
        from phoskintime.networkmodel.model import latent_tf as _latent

        lgroup = ptable.group(_latent.GROUP)
        values = dict(zip(_latent.entities(sys_obj.tf_latent_spec),
                          np.asarray(fitted[_latent.GROUP], dtype=float).reshape(-1)))
        for ent, value in values.items():  # every condition's knots: the conditions' plans have the same ids
            add_group_param(lgroup, _latent.sbml_id(ent), float(value))
        for name in lat.names:
            key = sid("TFD", name)
            levels = ["1"] + [_latent.sbml_id(e) for e in lat.entities[name]]
            slopes, formula = _latent.symbolic_pchip(lat.knots[name], levels, sid("TFLd", name),
                                                     plan.drive_extrapolation, plan.drive_tau)
            for sk, sexpr in slopes.items():
                add_param(sk, None)
                plan.parameter_units[sk] = "dimensionless"
                add_assignment(sk, sexpr)
            add_species(key, None)
            add_assignment(key, formula)
            plan.latent_drives[key] = formula
            driven[str(name)] = key

    # Create all dynamic species/parameters first to make cross-references explicit.
    state_map = [None] * int(y0.size)
    protein_states: dict[str, list[str]] = {}
    tables: dict = {}  # gene -> model.form_table.FormTable

    def table_of(i, gene):
        own = getattr(idx, "table", None)
        return own(i) if callable(own) and getattr(idx, "forms", None) == forms else forms.table(gene, sites[gene])
    for i, gene in enumerate(genes):
        off = int(idx.offset_y[i])
        add_species(sid("R", gene), float(y0[off]))
        state_map[off] = sid("R", gene)
        # the protein's forms in state order: its form table (model.form_table; the shipped sets' ids P_, X_, M_)
        tables[gene] = table_of(i, gene)
        protein_states[gene] = tables[gene].ids(sid)
        if forms.is_generated:
            plan.form_states.update({name: tables[gene].modified(k) for k, name in enumerate(protein_states[gene])})
        for m, name in enumerate(protein_states[gene]):
            add_species(name, float(y0[off + 1 + m]))
            state_map[off + 1 + m] = name
        # the parameters of the gene and its sites: the model's parameter table (model.parameter_table), θ order
        for g in ptable.groups:
            if g.per == "protein" and not g.where:
                add_group_param(g, sid(g.sbml, gene), float(fitted[g.id][i]))
            elif g.per == "protein" and gene in position[g.id]:  # where = "kinase": the kinase proteins only
                add_group_param(g, sid(g.sbml, gene), float(fitted[g.id][position[g.id][gene]]))
        for g in ptable.groups:
            if g.per == "site":
                for j, site in enumerate(sites[gene]):
                    if not g.where:
                        add_group_param(g, sid(g.sbml, gene, site), float(fitted[g.id][int(idx.offset_s[i])+j]))
                    elif (gene, site) in position[g.id]:
                        add_group_param(g, sid(g.sbml, gene, site),
                                        float(fitted[g.id][position[g.id][(gene, site)]]))
        for a in assigns:
            if a.per == "protein" and has(a, gene):
                add_param(sid(a.id, gene), None)
    # the species templates' states after the protein blocks (model.templates; none in the presets)
    templates = getattr(forms, "templates", None)
    extra_ids = _extra_species(plan, idx, templates, genes, sites, protein_states, y0, state_map, add_species)
    # the forms a protein's total reads ([protein_total] compartment, model.templates): its own forms (the protein
    # blocks, as without compartments), or its forms and their copies in other compartments; the per-protein and
    # per-site sum(forms, ...) of the assignments (Ptotal, and so the TF activity of a TF) run over these
    total_states = {gene: _total_states(templates, i, protein_states[gene], extra_ids) for i, gene in enumerate(genes)}
    column_of = {name: col for col, name in enumerate(state_map)}
    for g in ptable.groups:
        if g.per == "global":
            add_group_param(g, g.sbml, float(np.asarray(fitted[g.id], dtype=float).reshape(-1)[0]))
    for a in assigns:
        if a.per == "global":
            add_param(a.id, None)

    # a fitted weight-smoothing λ (weight_smoothing_estimate): the edge sets run over the edges of both targets
    # (W0/W1, TF0/TF1) with their weights {w0}, {w1}, and {lambda_kin} / {lambda_tf} are the λ (smoothing_expressions
    # rewrites v0.7.1's S and TFinput; a file's own formula writes the blend itself)
    targets = getattr(sys_obj, "smoothing_targets", None) or {}
    blend_kin = "lambda_kin" in fitted and targets.get("W1") is not None
    blend_tf = "lambda_tf" in fitted and targets.get("TF1") is not None

    def blended_row(m0, m1, row, lam):
        """(column, w(λ), w0, w1) over the edges of both targets' row."""
        r0, r1 = m0.getrow(row).toarray().ravel(), m1.getrow(row).toarray().ravel()
        return [(int(c), float(r0[c] + lam * (r1[c] - r0[c])), float(r0[c]), float(r1[c]))
                for c in np.flatnonzero((r0 != 0) | (r1 != 0))]

    def tf_degree(i):
        """{deg}: the gene's TF degree; with lambda_tf fitted, the λ-dependent degree of TF(λ) (as the shipped
        rewrite: Σ |t0 + lambda_tf (t1 − t0)|, 1 below 1e-12)."""
        if not blend_tf:
            return num(float(tf_deg[i]))
        rows = blended_row(targets["TF0"].tocsr(), targets["TF1"].tocsr(), i, float(fitted["lambda_tf"]))
        if not rows:
            return num(float(tf_deg[i]))
        d = " + ".join(f"abs(({num(w0)} + lambda_tf * ({num(w1 - w0)})))" for _, _, w0, w1 in rows)
        return f"piecewise(1, lt({d}, 1e-12), {d})"

    initial: dict = {}  # candidate initial-amount parameters: id -> (species formula, value at the plan's y0)

    def protein_env(i, gene):
        """The placeholders of a protein's scope (model.assignments; the rate laws read the same names)."""
        off = int(idx.offset_y[i])
        env = {"gene": gene, "R": sid("R", gene), "deg": tf_degree(i), "R0": sid("R0", gene), "P0": sid("P0", gene),
               "Ptotal0": sid("Ptotal0", gene)}
        initial.setdefault(sid("R0", gene), (sid("R", gene), float(y0[off])))
        initial.setdefault(sid("P0", gene), (protein_states[gene][0], float(y0[off + 1])))
        n_forms = len(protein_states[gene])
        if total_states[gene] is protein_states[gene]:
            initial.setdefault(sid("Ptotal0", gene), (" + ".join(protein_states[gene]),
                                                     float(np.sum(y0[off + 1: off + 1 + n_forms]))))
        else:  # [protein_total]: the forms and copies the total reads
            initial.setdefault(sid("Ptotal0", gene), (" + ".join(total_states[gene]), float(
                np.sum(y0[[column_of[name] for name in total_states[gene]]]))))
        env.update({lam: lam for lam, on in (("lambda_kin", blend_kin), ("lambda_tf", blend_tf)) if on})
        env.update(inputs_env)
        env.update(species_env)
        env.update({g.sbml: g.sbml for g in ptable.groups if g.per == "global"})
        env.update({a.id: a.id for a in assigns if a.per == "global"})
        env.update({g.sbml: sid(g.sbml, gene) for g in ptable.groups if g.per == "protein" and has(g, gene)})
        env.update({a.id: sid(a.id, gene) for a in assigns if a.per == "protein" and has(a, gene)})
        if forms.is_generated:  # the unmodified form, by both names
            env["P"] = env["M0"] = protein_states[gene][0]
        elif forms.by_mask:
            env["M0"] = protein_states[gene][0]
        else:
            env["P"] = sid("P", gene)
        return env

    def site_env(i, gene, j, site):
        env = protein_env(i, gene)
        env["site"] = site
        env.update({g.sbml: sid(g.sbml, gene, site) for g in ptable.groups if g.per == "site"
                    and (has(g, gene) if g.where != "no_kinase" else (gene, site) in position[g.id])})
        env.update({a.id: sid(a.id, gene, site) for a in assigns if a.per == "site" and has(a, gene)})
        return env

    tf_deg = np.asarray(sys_obj.tf_deg, dtype=float).ravel()
    if tf_deg.shape != (len(genes),):
        raise ValueError("TF degree length mismatch")

    # sites_without_kinase = "basal" (N32): the group tagged basal_inflow (per site, where = "no_kinase")
    basal = next((g for g in ptable.groups if "basal_inflow" in g.tags), None)
    # Explicit phosphorylating kinases are derived from W and the fitted c_k.
    W = sys_obj.W_global.tocsr()
    kinase_by_index = {i: k for i, k in enumerate(kinases)}
    fitted_rows = dirichlet_weights(plan, sys_obj, ptable, fitted, add_group_param, add_param, add_assignment)
    site_modifiers: dict[tuple[str, str], list[str]] = {}
    site_edges: dict[tuple[str, str], list[dict]] = {}  # the site_kinases edges (the complexes' {w})
    gene_set = set(genes)
    for i, gene in enumerate(genes):
        for j, site in enumerate(sites[gene]):
            row = int(idx.offset_s[i]) + j
            w_row = W.getrow(row)
            edges = []
            mods = []
            pairs = list(zip(w_row.indices, w_row.data))
            in_w = set(int(c) for c in w_row.indices)
            blend = {}
            if blend_kin:  # the edges of W0 and W1, with their weights (λ fitted)
                rows = blended_row(targets["W0"].tocsr(), targets["W1"].tocsr(), row, float(fitted["lambda_kin"]))
                pairs = [(c, w) for c, w, _, _ in rows]
                blend = {c: {"w0": w0, "w1": w1} for c, _, w0, w1 in rows}
            for k_idx, w in pairs:
                if not np.isfinite(w):
                    raise ValueError("Non-finite W entry")
                kid = sid("K", kinase_by_index[int(k_idx)])
                kname = kinase_by_index[int(k_idx)]
                own = {f"kinase.{a.id}": (sid(a.id, kname) if kname in gene_set and has(a, kname) else "1")
                       for a in assigns if a.per == "protein"}  # the kinase's own protein (1: not a protein here)
                edges.append({"w": float(w), "K": kid, "kinase": kname, **own, **blend.get(int(k_idx), {}),
                              **({"w_sym": fitted_rows[(row, int(k_idx))]} if (row, int(k_idx)) in fitted_rows
                                 else {})})
                if int(k_idx) in in_w:  # an edge of W1 only: in the set, not a modifier (v0.7.1's graph)
                    mods.append(kid)
            off = int(idx.offset_y[i])
            carry = [protein_states[gene][k] for k in tables[gene].with_site(j)]
            sets = {"site_kinases": edges, "site_forms": [{"state": s} for s in carry],
                    "forms": [{"state": s} for s in total_states[gene]],
                    **{k: rows.get((gene, site), []) for k, (target, rows) in own_sets.items() if target == "site"},
                    **{k: rows.get(gene, []) for k, (target, rows) in own_sets.items() if target == "protein"}}
            env = site_env(i, gene, j, site)
            for a in assigns:
                if a.per == "site" and has(a, gene):
                    add_param(sid(a.id, gene, site), None)
                    expr = _expand(a, env, sets)
                    if a.id == "S" and basal is not None and (gene, site) in position[basal.id]:
                        # N32: a site whose kinase weights are all zero gets the basal rate of an unknown kinase
                        expr = f"({expr}) + {sid(basal.sbml, gene, site)}"
                    assign(a, sid(a.id, gene, site), expr, env, sets)
            site_modifiers[(gene, site)] = mods
            site_edges[(gene, site)] = edges

    # TF input: signed degree-normalized TF row @ P_vec, exactly as backend.py.
    TF = sys_obj.tf_mat.tocsr()
    if np.any(~np.isfinite(tf_deg)) or np.any(tf_deg <= 0):
        raise ValueError("Invalid TF degree normalization")
    kinase_set = set(kinases)

    def regulator_params(source):
        """{tf.<id>}: the regulator's own per-protein parameters (by their sbml id: a file's group with where = "tf",
        or any group per protein) and per-protein assignments (by their id, as {kinase.<id>} in site_kinases),
        readable in the terms of sum(regulators, ...) (#87: a TF's activity from its own forms)."""
        own = {f"tf.{g.sbml}": sid(g.sbml, source) for g in ptable.groups if g.per == "protein"
               and (not g.where or source in position[g.id])}
        for a in assigns:
            if a.per == "protein" and has(a, source):
                if f"tf.{a.id}" in own:
                    raise ValueError(f"{{tf.{a.id}}} names both a parameter and an assignment of the mechanism file")
                own[f"tf.{a.id}"] = sid(a.id, source)
        return own

    # λ option 4 on the TF network: {(target row, TF column): w id}; {} when its weights are given
    fitted_tf = dirichlet_weights(plan, sys_obj, ptable, fitted, add_group_param, add_param, add_assignment,
                                  edge_set="regulators")
    for i, gene in enumerate(genes):
        reg_edges = []
        regulators = []
        tf_pairs = list(zip(TF.getrow(i).indices, TF.getrow(i).data))
        tf_blend = {}
        if blend_tf:  # the edges of TF0 and TF1, with their weights (λ fitted)
            rows = blended_row(targets["TF0"].tocsr(), targets["TF1"].tocsr(), i, float(fitted["lambda_tf"]))
            tf_pairs = [(c, w) for c, w, _, _ in rows]
            tf_blend = {c: {"w0": w0, "w1": w1} for c, _, w0, w1 in rows}
        in_tf = set(int(c) for c in TF.getrow(i).indices)
        for pidx, w in tf_pairs:
            source = genes[int(pidx)]
            if int(pidx) not in in_tf:  # an edge of TF1 only: in the sets, not a modifier (v0.7.1's graph)
                reg_edges.append({"w": float(w), "source": source, **tf_blend.get(int(pidx), {}),
                                  **regulator_params(source),
                                  "driver": driven.get(source) if source in driven else (
                                      kinase_tf_driver(plan, sys_obj, source, plan.gain) if source in kinase_set
                                      else sid("Ptotal", source))})
                continue
            kinase_tf = source if source in kinase_set else None  # a TF that is itself a kinase
            if source in driven:  # data_drive overrides the kinase and the protein activity (backend order)
                driver_expr = driven[source]
                regulators.append(driver_expr)
            elif kinase_tf is not None:
                driver_expr = kinase_tf_driver(plan, sys_obj, kinase_tf, plan.gain)
                regulators.append(sid("K", kinase_tf))
            else:
                driver_expr = sid("Ptotal", source)
                regulators.extend(total_states[source])
            reg_edges.append({"w": float(w), "driver": driver_expr, "source": source, **tf_blend.get(int(pidx), {}),
                              **regulator_params(source),
                              **({"w_sym": fitted_tf[(i, int(pidx))]} if (i, int(pidx)) in fitted_tf else {})})
        # the per-protein assignments of the mechanism file (model.assignments; the defaults are v0.7.1's
        # TFinput, q, Ptotal and synth: backend.py::_synth)
        env = protein_env(i, gene)
        off = int(idx.offset_y[i])
        site_items = []
        for j, site in enumerate(sites[gene]):
            ks = tables[gene].with_site(j)
            carry = [protein_states[gene][k] for k in ks]
            senv = site_env(i, gene, j, site)
            site_items.append({**{k: v for k, v in senv.items() if k not in env or senv[k] != env[k]},
                               "site": site, "x": carry[0] if len(carry) == 1 else f"({' + '.join(carry)})",
                               "x0": sid("x0", gene, site)})
            initial.setdefault(sid("x0", gene, site), (carry[0] if len(carry) == 1 else " + ".join(carry),
                                                      float(sum(y0[off + 1 + k] for k in ks))))
        sets = {"regulators": reg_edges, "forms": [{"state": s} for s in total_states[gene]], "sites": site_items,
                **{k: rows.get(gene, []) for k, (target, rows) in own_sets.items() if target == "protein"}}
        for a in assigns:
            if a.per == "protein" and has(a, gene):
                assign(a, sid(a.id, gene), _expand(a, env, sets), env, sets)
        # a group with initial = "..." (model.mechanism derived): its value at t0 as an initial assignment
        for gid, text in (getattr(mech, "derived", None) or {}).items():
            from phoskintime.networkmodel.model.assignments import AssignmentError, expand

            key = sid(ptable.group(gid).sbml, gene)
            try:
                plan.initial_assignments[key] = expand(text, env, sets, num=num)
            except AssignmentError as e:
                raise ValueError(f"[[parameters]] {gid} initial: {e}") from None
            plan.derived_units[key] = ptable.group(gid).unit

        # The reactions of the mechanism file (phoskintime.networkmodel.model.mechanism), scope by scope in file order.
        base = protein_env(i, gene)  # the gene, its species, its parameters and assignments

        def emit(rx, label, env, site=None):
            def ids(names):
                return [env[n] for n in names]
            if rx.modifiers == "regulators":
                mods = list(regulators)
            elif rx.modifiers == "site_kinases":
                mods = list(site_modifiers[(gene, site)])
            else:
                mods = ids(rx.modifiers)
            signed = bool(site is not None and rx.reversible_if_signed_drive and signed_sites[site])
            add_reaction(rx.kind, label, ids(rx.reactants), ids(rx.products),
                         mods + _read_species(rx, species_env), rx.rate.format(**env), reversible=signed,
                         sbo=rx.sbo, go=rx.go)

        signed_sites = {site: bool(np.any(all_drives[int(idx.offset_s[i]) + j] < -1e-10))
                        for j, site in enumerate(sites[gene])}
        for rx in mech.scope("protein"):
            emit(rx, gene, base)
        emit_mod = emit
        if templates is not None and templates.complexes:  # model.templates: the modification by mass action
            emit_mod = complex_emitter(mech, templates, gene, i, protein_states[gene], sites[gene], site_edges,
                                       extra_ids, ptable, emit)
        emit_forms(mech, tables[gene], gene, i, base, protein_states[gene], sites[gene], site_env, emit_mod)
        if templates is not None and templates.transport:  # model.templates: transport, and reactions of the copies
            emit_transport(mech, templates, tables[gene], gene, i, base, protein_states[gene], sites[gene],
                           site_env, emit, extra_ids)

    # the reactions of the global scope (KNOWN_ISSUES V51): once per model, on the declared species
    global_rx = mech.scope("global") if hasattr(mech, "scope") else []
    if global_rx:
        env_g = {**{g.sbml: g.sbml for g in ptable.groups if g.per == "global"}, **inputs_env, **species_env,
                 **{a.id: a.id for a in assigns if a.per == "global"}}
        for rx in global_rx:
            add_reaction(rx.kind, "model", [env_g[n] for n in rx.reactants], [env_g[n] for n in rx.products],
                         [env_g[n] for n in rx.modifiers] + _read_species(rx, species_env), rx.rate.format(**env_g),
                         sbo=rx.sbo, go=rx.go)

    plan.counts = {"genes": len(genes), "kinases": len(kinases),
                   "sites": sum(map(len, sites.values())), "species": len(plan.species),
                   "reactions": len(plan.reactions), "assignments": len(plan.assignments),
                   "reaction_modifiers": sum(len(r.modifiers) for r in plan.reactions)}
    # Basic structural invariants: network requires nonzero reaction and modifier counts.
    # (a model with kinase-substrate complexes may have none: its kinases are reactants, model.templates)
    if not plan.reactions or not (plan.counts["reaction_modifiers"] or any(
            e.get("kind") == "complex" for e in plan.extras.values())):
        raise ValueError("Empty reaction/modifier graph; cannot export for cy3sbml")
    if any(v is None for v in state_map):
        raise ValueError("Not every state of the model has an SBML species")
    plan.state_map = state_map
    # the initial amounts the formulas read ({P0}, {R0}, {x0}): parameters with an initial assignment to the species
    # (the model's own initial state, under every initial_condition_policy); only those some formula reads
    texts = list(plan.assignments.values()) + [r.formula for r in plan.reactions] + list(plan.rate_rules.values()) \
        + list(plan.kinase_activity.values()) + list(plan.initial_assignments.values())
    used = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", " ".join(texts)))
    for key, (formula, value) in initial.items():
        if key in used:
            add_param(key, value)
            plan.initial_assignments[key] = formula
    if rest is not None:  # N18: the layers without a measurement at the first time start at their steady state
        from phoskintime.networkmodel.exchange.rest_start import rest_assignments

        scaled = {g: ([state_map[k] for k in ks], float(np.sum(y0[ks]))) for g, ks in rest["scaled"].items()}
        plan.species_initial = rest_assignments(plan, [state_map[k] for k in rest["free"]], scaled)
        # a file with the per-protein group sbml "Rstart" fits the mRNA start instead (N18, opt-in;
        # models/examples/fitted_mrna_start.toml)
        for k in rest["free"]:
            gene = next((g for i, g in enumerate(genes) if int(idx.offset_y[i]) == k), None)
            if gene is not None and sid("Rstart", gene) in plan.parameters:
                plan.species_initial[state_map[k]] = sid("Rstart", gene)
        plan.notes.append(f"Initial state per layer (initial_condition_policy per_layer): {len(plan.species_initial)} "
                          "species without a measurement at the first time start at their steady state (initial "
                          "assignments).")
    from phoskintime.networkmodel.model.conservation import conservation_laws

    plan.conservation_laws = conservation_laws(plan)
    if plan.conservation_laws:
        plan.notes.append(f"Conservation laws (left null space of the stoichiometry): {len(plan.conservation_laws)}; "
                          "steady states keep the totals of the initial state.")
    plan.notes += [f"Exported from fitted PhosKinTime networkmodel (MODEL={model_code} {MODEL_NAMES[model_code]}); "
                   f"reactions from the mechanism file {Path(mech.path).name} ({mech.name}, PTM {mech.ptm['name']}, "
                   f"sha256 {mech.sha256[:12]}).",
                  "Every reaction and modifier is explicit for reaction graph visualization.",
                  "Fitted physical parameters are read from fitted_params_picked.json.",
                  "Kinase inputs: the PCHIP drive through the observed kinase fold changes, times the fitted gains c_k.",
                  "TF input uses TF @ P_vec with degree normalization; a TF that is a kinase enters with its kinase drive.",
                  "States and time are dimensionless in this SBML representation (fit uses normalized fold changes).",
                  "Do not reinterpret experimental kinase abundance proxies as measured catalytic activities."]
    if getattr(sys_obj, "smoothing_targets", None) is not None and ("lambda_kin" in fitted or "lambda_tf" in fitted):
        smoothing_expressions(plan, sys_obj, fitted, assignments=assigns)
    return plan


def emit_forms(mech, table, gene, i, base, ids, sites, site_env, emit) -> None:
    """Emit the reactions of a protein's forms and moves (``model.form_table``), scope by scope, from the mechanism
    file's rate templates.

    - ``site`` (the shipped sets ``singletons`` / ``prefixes``): per site its one modification, ``{X}`` the form that
      carries it and ``{prev}`` the form it is reached from (P, or the previous form of the chain);
    - ``state`` / ``form``: per form in state order (``{M}`` / ``{form}``, ``{m}`` / ``{code}``, ``{D_state}`` /
      ``{D_form}`` = D + the Dp of its modified sites), then per move from that form (site order):
    - ``state_site`` (``when`` bit_clear: a modification, bit_set: a demodification; ``{M_to}``) / ``move``
      (``move`` modify | demodify, optionally ``ptm``, ``from_state``, ``to_state``; ``{from}``, ``{to}``): the
      move's site symbols (``{S}``, ``{Dp}``, ...). A crosstalk rule with a ``rate`` replaces the rate of its
      reaction kind for the moves it matches.

    The order (and the reaction ids ``rx_<kind>_<gene>_<site>``, ``..._m<m>``, ``..._<site>_m<m>``) of the shipped
    sets is v0.7.1's; the generator's scopes label ``<gene>_f<code>`` and ``<gene>_<site>_f<from>_f<to>``.
    """
    import dataclasses

    site_rx = mech.scope("site")
    if site_rx:
        for j, site in enumerate(sites):
            mv = table.forward_move(j)
            env_s = {**site_env(i, gene, j, site), "X": ids[mv.to],  # site_env: S, Dp and the site's own groups
                     "prev": ids[mv.frm]}
            for rx in site_rx:
                emit(rx, f"{gene}_{site}", env_s, site=site)
    per_form = [r for r in mech.reactions if r.per in ("state", "form")]
    per_move = [r for r in mech.reactions if r.per in ("state_site", "move")]
    if not per_form and not per_move:
        return
    rules = tuple(getattr(getattr(mech.forms, "spec", None), "crosstalk", ()) or ())
    default_kind = {"modify": mech.ptm.get("modification"), "demodify": mech.ptm.get("demodification")}
    dps = [sid("Dp", gene, s) for s in sites]
    codes = [int(c) for c in table.codes]
    for pos, F in enumerate(ids):
        code = codes[pos]
        # a form decays at D + the Dp of its modified sites (N9)
        d_form = " + ".join([base["D"]] + [dps[j] for j in table.modified_sites(pos)]) if "D" in base else ""
        env_m = {**base, "m": code, "M": F, "D_state": d_form, "form": F, "code": code, "D_form": d_form}
        for rx in per_form:
            emit(rx, f"{gene}_m{code}" if rx.per == "state" else f"{gene}_f{code}", env_m)
        if not per_move:
            continue
        for mv in table.moves_from(pos):
            site = sites[mv.site]
            env_ms = {**env_m, **site_env(i, gene, mv.site, site), "m": code, "M": F, "D_state": d_form,
                      "M_to": ids[mv.to], "from": F, "to": ids[mv.to]}  # site_env: S, Dp, the site's own
            ptm = table.ptms[mv.site]
            for rx in per_move:
                if rx.per == "state_site":
                    if (rx.when == "bit_set") == (mv.kind == "demodify"):
                        emit(rx, f"{gene}_{site}_m{code}", env_ms, site=site)
                    continue
                if rx.move != mv.kind or (rx.ptm and rx.ptm != ptm.name) \
                        or (rx.from_state and rx.from_state != ptm.states[mv.from_digit]) \
                        or (rx.to_state and rx.to_state != ptm.states[mv.to_digit]):
                    continue
                if mv.rule >= 0 and (rules[mv.rule].kind or default_kind[mv.kind]) == rx.kind:
                    rx = dataclasses.replace(rx, rate=rules[mv.rule].rate)  # the crosstalk rule's own rate
                emit(rx, f"{gene}_{site}_f{code}_f{codes[mv.to]}", env_ms, site=site)


def _extra_species(plan, idx, templates, genes, sites, protein_states, y0, state_map, add_species) -> dict:
    """The species of the extra block (model.templates; ``Index.extras``, from ``Index.offset_c``): their ids, initial
    amounts, compartments and names in the plan, and their places in ``state_map``. Returns
    ``{(kind, protein, form, compartment, kinase, site): species id}``; {} without templates."""
    from phoskintime.networkmodel.model.templates import SPECIES_PREFIX, blocks_end, extras_of

    extras = extras_of(idx)
    if templates is None:
        if extras:
            raise ValueError("the System's index has species-template states but the mechanism has no templates")
        return {}
    plan.compartments = {c.id: float(c.size) for c in templates.compartments}
    off = blocks_end(idx)
    out = {}
    for n, e in enumerate(extras):
        if e.kind == "copy":
            gene = genes[e.protein]
            base = protein_states[gene][e.form]
            key = sid(base, "in", e.compartment)
            states = plan.form_states.get(base)  # a generated form's sites and states (model.form_table)
            label = base if states is None else (" ".join(f"{s}:{v}" for s, v in states.items()) or "unmodified")
            name = f"{label} in {e.compartment}"
        elif e.kind == "enzyme":
            key, name = sid("Kfree", e.kinase), f"free kinase {e.kinase}"
        elif e.kind == "species":  # a declared species ([[species]], KNOWN_ISSUES V51)
            x = templates.species[e.template]
            key, name = sid(SPECIES_PREFIX, x.id), x.name or x.id
            if x.sbo:
                plan.species_sbo[key] = x.sbo
        else:
            gene = genes[e.protein]
            base = protein_states[gene][e.form]
            site = sites[gene][e.site]
            key, name = sid("Cx", e.kinase, base, site), f"{e.kinase}:{base} complex at {site}"
        add_species(key, float(y0[off + n]))
        state_map[off + n] = key
        if e.compartment and e.compartment != templates.home:
            plan.species_compartments[key] = e.compartment
        plan.species_names[key] = name
        plan.extras[key] = {"kind": e.kind, "protein": genes[e.protein] if e.protein >= 0 else "",
                            "form": protein_states[genes[e.protein]][e.form] if e.protein >= 0 else "",
                            "compartment": e.compartment or templates.home, "kinase": e.kinase,
                            "site": sites[genes[e.protein]][e.site] if e.site >= 0 else "",
                            **({"species": e.species} if e.kind == "species" else {})}
        out[(e.kind, e.protein, e.form, e.compartment, e.kinase, e.site)] = key
    return out


def _read_species(rx, species_env: dict) -> list:
    """The declared species (``[[species]]``) a reaction's rate reads but does not list: modifiers of the reaction
    (KNOWN_ISSUES V51), in the order of the declarations."""
    used = set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", rx.rate))
    listed = set(rx.reactants) | set(rx.products) | (set(rx.modifiers) if not isinstance(rx.modifiers, str) else set())
    return [sp for name, sp in species_env.items() if name in used and name not in listed]


def _total_states(templates, i: int, states: list, extra_ids: dict) -> list:
    """The species a protein's total reads (``[protein_total] compartment``, ``Templates.total_compartments``):
    ``states`` itself (the same list) when that is the home compartment alone, as for every file without
    compartments; else the home forms if listed, then per other compartment the copies of the forms, in form order."""
    comps = templates.total_compartments() if hasattr(templates, "total_compartments") else None
    if not comps or tuple(comps) == (templates.home,):
        return states
    out = list(states) if templates.home in comps else []
    for c in comps:
        if c != templates.home:
            out += [extra_ids[k] for pos in range(len(states)) if (k := ("copy", i, pos, c, "", -1)) in extra_ids]
    return out


def complex_emitter(mech, templates, gene, i, ids, sites, site_edges, extra_ids, ptable, emit):
    """The ``emit`` of ``emit_forms`` for a model with ``[[complexes]]`` (model.templates): a reaction of the
    ``[ptm] modification`` kind with modifiers ``site_kinases`` becomes, per kinase of the move's site with a
    complex, its binding, unbinding and catalysis (ids ``rx_<id>_bind_<kinase>_<label>``, ``..._unbind_...``,
    ``..._catalysis_...``); every other reaction is emitted as it is.

    The symbols of the rates: the move's (``{from}``, ``{to}``, ``{S}``, ``{Dp}``, the protein's and site's groups),
    ``{enzyme}`` (the free kinase ``Kfree_<k>``), ``{complex}`` (``Cx_<k>_<from>_<site>``), ``{w}`` (the edge's
    weight), ``{K}`` (the kinase's activity species, a modifier when read), ``{kinase}`` and the kinase's own
    parameter groups."""
    from phoskintime.networkmodel.model.mechanism import Reaction

    c = templates.complexes[0]
    mod = mech.ptm.get("modification")
    by_move: dict = {}
    for (kind, p, form, _comp, kinase, site), key in extra_ids.items():
        if kind == "complex" and p == i:
            by_move.setdefault((form, site), []).append((kinase, key))
    kin_groups = [g for g in ptable.groups if g.per == "kinase"]

    def ends(env):
        for a, b in (("from", "to"), ("M", "M_to"), ("prev", "X")):
            if env.get(a) is not None and env.get(b) is not None:
                return env[a], env[b]
        raise ValueError(f"{gene}: a modification reaction without its two forms")

    def reaction(kind, rate, reactants, products):
        mods = ("K",) if "{K}" in rate else ()
        return Reaction(kind=f"{c.id}_{kind}", per="move", rate=rate, reactants=reactants, products=products,
                        modifiers=mods, sbo=c.sbo or None, go=c.go)

    bind = reaction("bind", c.bind, ("enzyme", "from"), ("complex",))
    unbind = reaction("unbind", c.unbind, ("complex",), ("enzyme", "from"))
    cat = reaction("catalysis", c.catalysis, ("complex",), ("enzyme", "to"))

    def emit_c(rx, label, env, site=None):
        if not (rx.kind == mod and rx.modifiers == "site_kinases"):
            emit(rx, label, env, site=site)
            return
        frm, to = ends(env)
        j = list(sites).index(site)
        bound = by_move.get((ids.index(frm), j), [])
        if not bound:  # a site without an edge of the complexes' set keeps its reaction
            emit(rx, label, env, site=site)
            return
        weights = {e["kinase"]: e.get("w_sym", num(e["w"])) for e in site_edges.get((gene, site), [])}
        for kinase, cid in bound:
            w = c.weight(kinase, gene, site)
            env_c = {**env, "from": frm, "to": to, "enzyme": sid("Kfree", kinase), "complex": cid,
                     "w": num(w) if w is not None else weights.get(kinase, num(0.0)), "K": sid("K", kinase),
                     "kinase": kinase, **{g.sbml: sid(g.sbml, kinase) for g in kin_groups}}
            for r in (bind, unbind, cat):
                emit(r, f"{kinase}_{label}", env_c)
    return emit_c


def emit_transport(mech, templates, table, gene, i, base, ids, sites, site_env, emit, extra_ids) -> None:
    """Emit a protein's transport reactions (``[[transport]]``, model.templates): per copied form an import (home
    form -> its copy) and an export (copy -> home form), then the file's reactions of the transport's ``reactions``
    kinds on the copies (``emit_forms`` over the copies; a move whose two forms are not both copied is left out).

    Ids ``rx_<transport>_import_<form>``, ``rx_<transport>_export_<form>``; a copy's reaction is the home reaction's
    id with ``_in_<compartment>``."""
    from types import SimpleNamespace

    from phoskintime.networkmodel.model.mechanism import Reaction

    dps = [sid("Dp", gene, s) for s in sites]
    codes = [int(c) for c in table.codes]
    for n, t in enumerate(templates.transport):
        if not t.selects(gene):
            continue
        copies = [extra_ids.get(("copy", i, pos, t.to, "", -1)) for pos in range(table.n_forms)]
        imp = Reaction(kind=f"{t.id}_import", per="form", rate=t.import_rate, reactants=("form",),
                       products=("copy",), sbo=t.sbo, go=t.go)
        exp = Reaction(kind=f"{t.id}_export", per="form", rate=t.export_rate, reactants=("copy",),
                       products=("form",), sbo=t.sbo, go=t.go)
        for pos in t.positions(table):
            d_form = " + ".join([base["D"]] + [dps[j] for j in table.modified_sites(pos)]) if "D" in base else ""
            env = {**base, "form": ids[pos], "code": codes[pos], "D_form": d_form, "copy": copies[pos], "V": t.to,
                   "V_home": templates.home}
            emit(imp, ids[pos], env)
            emit(exp, ids[pos], env)
        if not t.reactions:
            continue
        sub = [r for r in mech.reactions if r.kind in t.reactions]
        only = SimpleNamespace(reactions=sub, scope=lambda per, sub=sub: [r for r in sub if r.per == per],
                               forms=mech.forms, ptm=mech.ptm)
        base_copy = {**base, "P": copies[0], "M0": copies[0]}  # the protein scope's P: the copy of the first form

        def site_env_copy(i_, gene_, j_, site_, first=copies[0]):
            return {**site_env(i_, gene_, j_, site_), "P": first, "M0": first}

        def emit_copy(rx, label, env, site=None, t=t):
            names = list(rx.reactants) + list(rx.products) + (list(rx.modifiers) if isinstance(rx.modifiers, tuple)
                                                              else [])
            if any(env.get(x) is None for x in names):
                return
            emit(rx, f"{label}_in_{t.to}", env, site=site)

        emit_forms(only, table, gene, i, base_copy, copies, sites, site_env_copy, emit_copy)


def _own_edge_sets(sets, genes, sites, kinases, inputs_env, plan) -> dict:
    """A file's own edge sets (model.edges) as set id -> (target kind, {target: [edge dicts]}): ``{w}`` the weight,
    ``{source}`` the source's SBML symbol (an input's U_<id>, a kinase's K_<k> (its activity), a protein's
    Ptotal_<p>). An edge whose source or target is not in the model is left out (counted in the plan's notes)."""
    gene_set, kinase_set = set(genes), set(kinases)
    site_set = {(g, s) for g in genes for s in sites[g]}
    out = {}
    for es in sets:
        rows, skipped = {}, 0
        for e in es.edges:
            if es.source == "input":
                src = inputs_env.get(f"input.{e.source}")
            elif es.source == "kinase":
                src = sid("K", e.source) if e.source in kinase_set else None
            else:
                src = sid("Ptotal", e.source) if e.source in gene_set else None
            ok = (e.target in site_set if es.target == "site" else
                  e.target in kinase_set if es.target == "kinase" else e.target in gene_set)
            if src is None or not ok:
                skipped += 1
                continue
            rows.setdefault(e.target, []).append({"w": float(e.weight), "source": src})
        if skipped:
            plan.notes.append(f"Edge set {es.id}: {skipped} of {len(es.edges)} edges name a source or target that is "
                              "not in the model; left out.")
        out[es.id] = (es.target, rows)
    return out


def _distributive_state_map(plan: ExportPlan, idx) -> list[str]:
    """State layout R, P, X sites per gene (plans built before state_map was recorded).

    Args:
        plan (ExportPlan): Plan supplying genes and sites.
        idx: Model index (needs ``state_dim`` and ``offset_y``).

    Returns:
        list[str]: SBML species id of every state index.
    """
    out = [None] * int(idx.state_dim)
    for i, gene in enumerate(plan.genes):
        off = int(idx.offset_y[i])
        out[off], out[off + 1] = sid("R", gene), sid("P", gene)
        for j, site in enumerate(plan.sites[gene]):
            out[off + 2 + j] = sid("X", gene, site)
    return out


def evaluate_reaction_plan_rhs(plan: ExportPlan, sys_obj, t: float, y: np.ndarray, *, ruled: dict | None = None,
                               ruled_rates: dict | None = None) -> np.ndarray:
    """Evaluate the EXPORTED assignment/kinetic-law expressions and stoichiometry.

    A safe AST subset is used solely for validation; arbitrary Python code and
    unknown functions are rejected.  This checks what the SBML contains rather
    than retesting a second handwritten model RHS.

    Args:
        plan (ExportPlan): Plan to evaluate.
        sys_obj: System; only ``sys_obj.idx`` is used, and only when ``plan.state_map`` is empty.
        t (float): Time (bound to the SBML symbol ``time``).
        y (np.ndarray): State vector in the System's state layout.
        ruled (dict | None): Values of the rate-rule variables (the stages of a delay chain, T2.3): they are states
            of the SBML model outside ``state_map``. Without it they take their plan values.
        ruled_rates (dict | None): Filled with the rate rules' values (d/dt of each rate-rule variable).

    Returns:
        np.ndarray: Net reaction flux into every state, same shape as ``y``.

    Raises:
        KeyError: If an expression uses an undefined symbol.
        ValueError: On a cyclic assignment, an unsupported expression or a non-finite value.
    """
    y = np.asarray(y, dtype=float)
    env: dict[str, float] = {k: float(v) for k, v in plan.parameters.items() if v is not None}
    state_map = plan.state_map or _distributive_state_map(plan, sys_obj.idx)
    for k, name in enumerate(state_map):
        env[name] = float(y[k])
    env["time"] = float(t)
    env.update({k: float(v) for k, v in (ruled or {}).items()})
    visiting: set[str] = set()

    def resolve(name: str) -> float:
        if name in env:
            return env[name]
        if name not in plan.assignments:
            raise KeyError(f"Undefined symbol in generated SBML expression: {name}")
        if name in visiting:
            raise ValueError(f"Cyclic assignment in generated SBML: {name}")
        visiting.add(name)
        val = expression(plan.assignments[name])
        visiting.remove(name)
        if not np.isfinite(val):
            raise ValueError(f"Nonfinite assignment evaluation: {name}")
        env[name] = float(val)
        return env[name]

    def visit(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            return resolve(node.id)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -visit(node.operand)
            if isinstance(node.op, ast.UAdd):
                return visit(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow):
                return a ** b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fname = node.func.id
            if fname == "piecewise":
                if len(node.args) < 3 or len(node.args) % 2 != 1:
                    raise ValueError("Invalid SBML piecewise expression")
                for j in range(0, len(node.args)-1, 2):
                    if visit(node.args[j+1]):
                        return visit(node.args[j])
                return visit(node.args[-1])
            vals = [visit(arg) for arg in node.args]
            if fname == "abs" and len(vals) == 1:
                return abs(vals[0])
            if fname == "lt" and len(vals) == 2:
                return float(vals[0] < vals[1])
            if fname == "leq" and len(vals) == 2:
                return float(vals[0] <= vals[1])
            if fname == "exp" and len(vals) == 1:
                return math.exp(vals[0])
            if fname == "geq" and len(vals) == 2:
                return float(vals[0] >= vals[1])
        raise ValueError(f"Unsupported generated formula AST: {ast.dump(node)}")

    def expression(formula: str) -> float:
        return float(visit(ast.parse(formula, mode="eval").body))

    for name in plan.assignments:
        resolve(name)
    rhs = defaultdict(float)
    for reaction in plan.reactions:
        rate = expression(reaction.formula)
        if not np.isfinite(rate):
            raise ValueError(f"Nonfinite rate for {reaction.id}")
        for name in reaction.reactants:
            rhs[name] -= rate
        for name in reaction.products:
            rhs[name] += rate
    out = np.zeros_like(y)
    for k, name in enumerate(state_map):
        out[k] = rhs[name]
    if ruled_rates is not None:
        ruled_rates.update({z: expression(f) for z, f in (getattr(plan, "rate_rules", {}) or {}).items()})
    return out


def verify_rhs(plan: ExportPlan, sys_obj, fitted: dict | None = None) -> dict[str, Any]:
    """Check the written SBML model against the plan: roadrunner's rates of change of the model written with sbmlutils
    (``phoskintime.networkmodel.exchange.sbml_model.write_sbml``) equal the plan's own right-hand side
    (``evaluate_reaction_plan_rhs``) at the first kinase-grid time, the midpoint and the second grid time, at the state
    ``max(y0, 0) + 0.123`` (``np.allclose`` with rtol 1e-8, atol 1e-9). This checks the writer (units, the K -> Kt
    substitution, rules, events); Gate 1 (tests/standards) checks the model against the former JAX right-hand side.

    Args:
        plan (ExportPlan): Plan to check.
        sys_obj: System the plan was built from.
        fitted (dict | None): Not used (kept for the callers' signature).

    Returns:
        dict[str, Any]: ``tested_times``, ``max_abs_rhs_error`` and ``reference`` ("roadrunner on the written SBML").

    Raises:
        RuntimeError: If the written model's right-hand side differs from the plan's.
    """
    import shutil
    import tempfile

    import roadrunner

    from phoskintime.networkmodel.exchange import sbml_model as sm

    tmp = Path(tempfile.mkdtemp(prefix="phoskintime_verify_"))
    try:
        res = sm.write_sbml(plan, sys_obj, tmp / "model.xml")
        if res["errors"]:
            raise RuntimeError(f"the written SBML has {res['errors']} errors: {res['messages']}")
        rr = roadrunner.RoadRunner(str(tmp / "model.xml"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    fl = list(rr.model.getFloatingSpeciesIds())
    order = [fl.index(sp) for sp in plan.state_map]
    grid = np.asarray(sys_obj.kin.grid, dtype=float)
    times = [float(grid[0])]
    if len(grid) > 1:
        times += [float((grid[0] + grid[1]) / 2), float(grid[1])]
    y = np.maximum(np.asarray(sys_obj.y0(), dtype=float), 0.0) + 0.123
    # the rate-rule variables (a delay chain's stages, T2.3) are states too: set to distinct values, their rates compared
    ruled = {z: 0.5 + 0.01 * n for n, z in enumerate(getattr(plan, "rate_rules", {}) or {})}
    max_err = 0.0
    for t in times:
        rr.model.setTime(float(t))
        state = np.empty(len(fl))
        state[order] = y
        rr.model.setFloatingSpeciesAmounts(state)
        for z, v in ruled.items():
            rr[z] = v
        na = rr.getRatesOfChangeNamedArray()
        cols = [c.strip("[]'").rstrip("'") for c in na.colnames]
        ref = np.asarray(na, dtype=float).ravel()[[cols.index(sp) for sp in plan.state_map]]
        rates: dict = {}
        alt = evaluate_reaction_plan_rhs(plan, sys_obj, float(t), y, ruled=ruled, ruled_rates=rates)
        if ruled:
            ref = np.concatenate([ref, [rr[f"{z}'"] for z in ruled]])
            alt = np.concatenate([alt, [rates[z] for z in ruled]])
        err = float(np.max(np.abs(ref - alt)))
        max_err = max(max_err, err)
        if not np.allclose(ref, alt, rtol=1e-8, atol=1e-9):
            bad = np.argsort(np.abs(ref - alt))[-5:].tolist()
            raise RuntimeError(f"The written SBML differs from the reaction plan at t={t}: max_abs_error={err}; "
                               f"state_indices={bad}")
    return {"tested_times": times, "max_abs_rhs_error": max_err, "reference": "roadrunner on the written SBML"}

def metadata(plan: ExportPlan, fitting: dict, result_dir: Path, verification: dict, sbml_validation=None):
    """Assemble the export manifest written to ``networkmodel_sbml_manifest.json``.

    The ``model`` field is always ``"networkmodel/distributive"``.

    Args:
        plan (ExportPlan): Exported plan.
        fitting (dict): Fitted parameters; only the group names are recorded.
        result_dir (Path): Source result directory.
        verification (dict): RHS comparison and table-check results.
        sbml_validation (dict | None): Result of ``write_sbml``, if written.

    Returns:
        dict: JSON-serialisable manifest.
    """
    return {"source_directory": str(result_dir), "source_fit": str(result_dir/"fitted_params_picked.json"),
            "model": "networkmodel/distributive", "network": plan.counts,
            "rhs_comparison": verification, "fit_parameter_groups": sorted(fitting),
            "SBML_validation": sbml_validation, "transcription_modifier_edges":
            sum(len(r.modifiers) for r in plan.reactions if r.name.startswith("transcription")),
            "phosphorylation_modifier_edges":
            sum(len(r.modifiers) for r in plan.reactions if r.name.startswith("phosphorylation"))}


class SavedKinaseInput:
    """Time-series boundary input reconstructed from the original matrix export.

    Its PCHIP evaluation matches phoskintime.networkmodel.model.network.KinaseInput.eval, but
    uses the *saved run's* time grid, not whatever config.toml now specifies.
    """

    def __init__(self, grid, matrix):
        """Validate and store the saved grid and matrix.

        Args:
            grid: Strictly increasing, finite time grid.
            matrix: Finite kinase-input values, shape (n_kinases, len(grid)).

        Raises:
            ValueError: If the grid or matrix is invalid.
        """
        self.grid = np.asarray(grid, dtype=float)
        self.Kmat = np.asarray(matrix, dtype=float)
        if self.grid.ndim != 1 or not len(self.grid) or not np.all(np.isfinite(self.grid)):
            raise ValueError("Invalid saved kinase input time grid")
        if np.any(np.diff(self.grid) <= 0):
            raise ValueError("Saved kinase time grid must be strictly increasing")
        if self.Kmat.ndim != 2 or self.Kmat.shape[1] != len(self.grid) or not np.all(np.isfinite(self.Kmat)):
            raise ValueError("Invalid saved kinase input matrix")

    def eval(self, t):
        """Evaluate the PCHIP kinase drive at time ``t`` with ``KinaseDrive``'s default extrapolation.

        Args:
            t (float): Time.

        Returns:
            Kinase-input values at ``t``, one per kinase.
        """
        # Same PCHIP drive as the fit (N17).
        from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

        return KinaseDrive(self.grid, self.Kmat).evaluate(float(t))


def plan_at(problem, theta, eff: dict):
    """The reaction plan of a problem at the raw parameter vector ``theta``.

    Sets ``theta`` on the problem's System.

    Args:
        problem: The finalised ``phoskintime.networkmodel.fit.problem.Problem``.
        theta (array-like): Raw θ (θ̂ for the fitted model).
        eff (dict): The run's effective settings.

    Returns:
        tuple: ``(plan, start, fitted)``: the plan, the System at the run's start state (the data-built state, or
        under initial_condition_policy "steady_state_all" the rest state at θ) and the parameters by group.

    Raises:
        RuntimeError: Under "steady_state_all", no accepted steady state at θ.
    """
    from phoskintime.networkmodel.model.params import unpack_params
    from phoskintime.networkmodel.sim.simulate_sbml import _DataStart, _RestStart

    n_model = max(int(sl.stop) for sl in problem.layout.values())
    fitted = unpack_params(np.asarray(theta, float)[:n_model], problem.layout)
    sys_obj = problem.sys.private()   # this export reads the System throughout; a copy cannot be raced against
    sys_obj.update(**fitted)
    # the initial amounts of the model are the state the fit starts from
    rest = str(getattr(sys_obj, "ic_policy", "data")) == "steady_state_all"
    start = _RestStart(sys_obj) if rest else _DataStart(sys_obj)
    plan = make_plan(start, fitted, drive_extrapolation=eff.get("drive_extrapolation"),
                     drive_baseline_tau=eff.get("drive_baseline_tau"), model_code=int(eff.get("model_code", 0)))
    return plan, start, fitted


#: the file beside a model.xml with generated forms: one row per form and site (common.bundle.build reads it)
FORMS_FILE = "forms.tsv"


def form_rows(plan):
    """The forms of a plan whose forms are generated (``plan.forms``, model.form_table), one row per form and site:
    protein, form (the species id), code, position (in the protein's block after its mRNA), name (the species' SBML
    name), site, ptm, state, digit. A protein without sites has one row with site, ptm, state and digit empty. None
    for a plan of a shipped form set.

    Returns:
        pd.DataFrame | None: The rows, or None.
    """
    import pandas as pd

    forms = getattr(plan, "forms", None)
    if forms is None or not getattr(forms, "is_generated", False):
        return None
    rows = []
    for gene in plan.genes:
        table = forms.table(gene, plan.sites[gene])
        for pos, (form, code) in enumerate(zip(table.ids(sid), table.codes)):
            states = table.modified(pos)
            base = {"protein": gene, "form": form, "code": int(code), "position": pos,
                    "name": " ".join(f"{s}:{v}" for s, v in states.items()) or "unmodified"}
            dig = table.digits(pos)
            rows += [{**base, "site": site, "ptm": table.ptms[k].name, "state": table.ptms[k].states[dig[k]],
                      "digit": int(dig[k])} for k, site in enumerate(table.sites)] or \
                [{**base, "site": None, "ptm": None, "state": None, "digit": None}]
    out = pd.DataFrame(rows, columns=["protein", "form", "code", "position", "name", "site", "ptm", "state", "digit"])
    return out.astype({"digit": "Int64"})


def write_form_table(plan, folder):
    """Write ``forms.tsv`` (``form_rows``) into ``folder`` when the plan's forms are generated; returns its path or
    None (a shipped form set: nothing is written)."""
    rows = form_rows(plan)
    if rows is None:
        return None
    path = Path(folder) / FORMS_FILE
    rows.to_csv(path, sep="\t", index=False)
    return path


def write_fitted_model(problem, theta, run_dir):
    """Write the run's fitted model to ``<run>/model/model.xml``: the SBML at θ̂ that experiments
    (``phoskintime.networkmodel.sim``) and the run bundle start from.

    Returns:
        Path: The file.

    Raises:
        ValueError: If the written model has SBML errors.
    """
    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    run_dir = Path(run_dir)
    plan, start, _ = plan_at(problem, theta, load_run_settings(run_dir))
    path = run_dir / "model" / "model.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    result = sm.write_sbml(plan, start, path, provenance={"run": run_dir.name})
    if result["errors"]:
        raise ValueError(f"{path}: {result['errors']} SBML errors")
    write_form_table(plan, path.parent)  # generated forms only (bundle schema 1.4: the table forms)
    return path


def fitted_plan(results):
    """The reaction plan of a finished run at its fitted θ̂ (``make_plan``), rebuilt from its model specification.

    ``phoskintime.networkmodel.fit.problem.load_problem`` rebuilds the run and checks the rebuilt objective at θ̂ against the fit.

    Args:
        results (str | Path): The run folder.

    Returns:
        tuple: ``(plan, start, fitted, problem)``: the plan, the System at the run's start state (see ``plan_at``)
        that the plan was made from, the fitted parameters by group and the rebuilt problem.

    Raises:
        ModelSpecError: If the fit has not finished.
    """
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.fit.problem import ModelSpecError, load_problem
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    results = Path(results)
    P.set_mode_from_run(results)
    problem = load_problem(results)
    if problem.theta_hat is None:
        raise ModelSpecError(f"{results}: the fit has not finished (no model_spec/theta_hat.npy)")
    plan, start, fitted = plan_at(problem, problem.theta_hat, load_run_settings(results))
    return plan, start, fitted, problem


def main(argv=None) -> int:
    """Command-line entry point: write the SBML model of a finished run at its fitted θ̂ (every model family).

    The run is rebuilt from its model specification (``phoskintime.networkmodel.fit.problem.load_problem``, which checks the rebuilt
    objective at θ̂ against the fit); the plan at θ̂ is written with sbmlutils (``exchange.sbml_model``, R1/R2:
    units, annotations, provenance) and checked in roadrunner against the plan (``verify_rhs``). Writes
    ``networkmodel_reactions.xml``, ``networkmodel_sbml_manifest.json`` and ``networkmodel_reaction_graph_edges.csv``
    to ``--out`` (default ``<run>/sbml_reactions``).

    Args:
        argv (list[str] | None): Command-line arguments; ``None`` uses ``sys.argv``.

    Returns:
        int: Exit code 0 on success.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", "--run", dest="results", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--check-only", action="store_true", help="Rebuild and check the model; do not write SBML")
    ap.add_argument("--overwrite", action="store_true", help="Allow replacement of an existing output file")
    args = ap.parse_args(argv)
    results = args.results.resolve()
    output_dir = (args.out if args.out else results / "sbml_reactions").resolve()
    xml_path = output_dir / "networkmodel_reactions.xml"
    if not results.is_dir():
        ap.error(f"Results directory does not exist: {results}")
    if not args.check_only and xml_path.exists() and not args.overwrite:
        ap.error(f"Refusing to overwrite {xml_path}; use --overwrite explicitly")
    from phoskintime.networkmodel.exchange import sbml_model as sm

    plan, start, fitted, _problem = fitted_plan(results)
    verified = verify_rhs(plan, start)
    print(json.dumps(metadata(plan, fitted, results, verified), indent=2))
    if args.check_only:
        print("Preflight PASS. No SBML written.")
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = sm.write_sbml(plan, start, xml_path)
    (output_dir / "networkmodel_sbml_manifest.json").write_text(
        json.dumps(metadata(plan, fitted, results, verified, validation), indent=2, default=str))
    edges = []
    for r in plan.reactions:
        for role, names in (("reactant", r.reactants), ("product", r.products), ("modifier", r.modifiers)):
            for name in names:
                edges.append({"reaction": r.id, "species": name, "role": role, "kinetic_law": r.formula})
    pd.DataFrame(edges, columns=["reaction", "species", "role", "kinetic_law"]).to_csv(
        output_dir / "networkmodel_reaction_graph_edges.csv", index=False)
    print(f"SBML: {xml_path}\nReactions: {len(plan.reactions)} | Species: {len(plan.species)}")
    print(f"Manifest: {output_dir / 'networkmodel_sbml_manifest.json'}")
    return 0


def dirichlet_weights(plan, sys_obj, ptable, fitted, add_group_param, add_param, add_assignment,
                      edge_set: str = "site_kinases") -> dict:
    """λ option 4 (``fit.dirichlet``): the fitted weights of a built-in network as SBML. Per fitted edge the parameter
    ``v_<set>_<row>_<source>`` (θ) and the assignment ``w_<set>_<row>_<source> = s · sign · v / Σ_row v``; the
    target's ``sum(<set>, ...)`` reads the w. ``edge_set`` is ``site_kinases`` (rows ``<protein>_<site>``, sources the
    kinases: the columns of W) or ``regulators`` (rows the target proteins, sources the TFs: the columns of the TF
    matrix, indexed like ``idx.proteins``). {(row, column): w id}, {} when the set's weights are given."""
    prep = (getattr(sys_obj, "dirichlet", None) or {}).get(edge_set)
    if not prep:
        return {}
    group = ptable.group(f"v_{edge_set}")
    values = np.asarray(fitted[f"v_{edge_set}"], dtype=float).reshape(-1)
    sources = list(map(str, sys_obj.idx.kinases if edge_set == "site_kinases" else sys_obj.idx.proteins))
    what = "kinase-network" if edge_set == "site_kinases" else "TF-network"
    out, k = {}, 0
    for r in prep["rows"]:
        v_ids = []
        for (label, source) in r["entities"]:
            v_ids.append(sid(group.sbml, label, source))
            add_group_param(group, v_ids[-1], float(values[k + len(v_ids) - 1]))
        total = " + ".join(v_ids)
        for c, s, v_id, (label, source) in zip(r["columns"], r["signs"], v_ids, r["entities"]):
            if sources[c] != source:
                raise ValueError(f"λ option 4: the fitted edge {label}|{source} is not column {c} of the {what} matrix")
            w_id = sid(f"w_{edge_set}", label, source)
            add_param(w_id, None)
            plan.dimensionless.add(w_id)
            add_assignment(w_id, f"{num(r['scale'] * s)} * {v_id} / ({total})")
            out[(r["row"], int(c))] = w_id
        k += len(v_ids)
    rule = "s · v / Σ_row v" if edge_set == "site_kinases" else "s · sign · v / Σ_row v, the sign of the given w"
    plan.notes.append(f"λ option 4: {k} {what} weights in {len(prep['rows'])} rows are fitted shares "
                      f"(w_{edge_set}_* = {rule}; fit.dirichlet).")
    return out


def smoothing_expressions(plan, sys_obj, fitted: dict, assignments=None) -> None:
    """weight_smoothing_estimate (LK-1; PHASE_FINAL_ADD7 item 4): the fitted λ as SBML parameters in the rate laws.

    With ``lambda_kin`` fitted, every site drive is S = Σ_k (w0 + lambda_kin (w1 − w0)) K_k over the edges of W0 and W1;
    with ``lambda_tf`` fitted, every TF input is (Σ (t0 + lambda_tf (t1 − t0)) driver) / deg(λ), deg(λ) = Σ |t0 +
    lambda_tf (t1 − t0)| (1 if < 1e-12), the drivers chosen as in ``make_plan``. These are the backend's W(λ), TF(λ)
    and its row normalisation; the matrices of a λ that is not fitted stay as the System has them.

    Args:
        plan (ExportPlan): The plan of ``make_plan`` (changed in place).
        sys_obj: The System (``smoothing_targets`` W0, W1, TF0, TF1).
        fitted (dict): Physical parameters with ``lambda_kin`` and/or ``lambda_tf``.
        assignments: The plan's ``[[assignments]]`` (``make_plan``'s mechanism); default the System's mechanism's.
    """
    T = sys_obj.smoothing_targets
    from phoskintime.networkmodel.model.assignments import DEFAULT, is_shipped

    assigns = {a.id: a for a in (assignments or getattr(getattr(sys_obj, "mechanism", None), "assignments", None)
                                 or DEFAULT)}
    own = set()  # the file's own S / TFinput: they write the blend with {w0}, {w1} and the λ (make_plan)
    for lam, aid in (("lambda_kin", "S"), ("lambda_tf", "TFinput")):
        if lam in fitted and aid in assigns and not is_shipped(assigns[aid]):
            if "{" + lam + "}" not in assigns[aid].formula:
                raise ValueError(f"{lam} is fitted (weight_smoothing_estimate), but the mechanism file's {aid} does "
                                 f"not read {{{lam}}}: write the smoothed weight with {{w0}}, {{w1}} and {{{lam}}}, "
                                 f"e.g. ({{w0}} + {{{lam}}} * ({{w1}} - {{w0}}))")
            own.add(aid)
    idx = sys_obj.idx
    genes = list(map(str, idx.proteins))
    kinases = list(map(str, idx.kinases))
    if "lambda_kin" in fitted and T.get("W1") is not None:
        plan.parameters["lambda_kin"] = float(fitted["lambda_kin"])
        plan.dimensionless.add("lambda_kin")
        W0, W1 = T["W0"].tocsr(), T["W1"].tocsr()
        for i, gene in enumerate(genes if "S" not in own else []):
            for j, site in enumerate(idx.sites[i]):
                row = int(idx.offset_s[i]) + j
                r0, r1 = W0.getrow(row).toarray().ravel(), W1.getrow(row).toarray().ravel()
                cols = np.flatnonzero((r0 != 0) | (r1 != 0))
                terms = [f"({num(r0[k])} + lambda_kin * ({num(r1[k] - r0[k])})) * {sid('K', kinases[k])}"
                         for k in cols]
                plan.assignments[sid("S", gene, str(site))] = " + ".join(terms) if terms else "0"
    if "lambda_tf" in fitted and T.get("TF1") is not None:
        plan.parameters["lambda_tf"] = float(fitted["lambda_tf"])
        plan.dimensionless.add("lambda_tf")
        TF0, TF1 = T["TF0"].tocsr(), T["TF1"].tocsr()
        kinase_set = set(kinases)
        driven = {str(n): sid("TFD", n) for n in (getattr(getattr(sys_obj, "tf_drive", None), "names", None) or [])}
        driven.update({str(n): sid("TFD", n)  # V71: the latent TFs
                       for n in (getattr(getattr(sys_obj, "tf_latent_drive", None), "names", None) or [])})
        driven.update({str(n): sid("TFD", n)  # TFOpt#31: the declared TF drives
                       for n in (getattr(getattr(sys_obj, "tf_declared_drive", None), "names", None) or [])})
        for i, gene in enumerate(genes if "TFinput" not in own else []):
            r0, r1 = TF0.getrow(i).toarray().ravel(), TF1.getrow(i).toarray().ravel()
            cols = np.flatnonzero((r0 != 0) | (r1 != 0))
            if not cols.size:
                continue
            terms, dterms = [], []
            for c in cols:
                source = genes[int(c)]
                kp = source if source in kinase_set else None  # a TF that is itself a kinase
                drv = driven.get(source) or (kinase_tf_driver(plan, sys_obj, kp) if kp is not None
                                             else sid("Ptotal", source))
                wexpr = f"({num(r0[c])} + lambda_tf * ({num(r1[c] - r0[c])}))"
                terms.append(f"{wexpr} * {drv}")
                dterms.append(f"abs{wexpr}")
            deg = " + ".join(dterms)
            plan.assignments[sid("TFinput", gene)] = f"({' + '.join(terms)}) / piecewise(1, lt({deg}, 1e-12), {deg})"


if __name__ == "__main__":
    raise SystemExit(main())
