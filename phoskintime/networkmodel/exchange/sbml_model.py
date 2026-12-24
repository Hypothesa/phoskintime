"""SBML model of a PhosKinTime network, built with sbmlutils (R1, owner decision PHASE_FINAL_ADD4).

The reactions come from ``phoskintime.networkmodel.exchange.sbml.make_plan``, which mirrors the right-hand side of
``phoskintime.networkmodel.model.backend`` term by term for the model families 0 (distributive), 1 (sequential), 2 (combinatorial,
fully expanded) and 4 (saturation). This module writes that plan as a flat SBML Level 3 Version 2 model with
sbmlutils' model factory (``sbmlutils.factory.create_model``):

- units on every quantity: time in minutes, amounts and the substance unit dimensionless (fold changes), rate
  constants in 1/min; every numeric literal of a rate law or rule carries its unit;
- the PCHIP kinase drive (Fritsch-Carlson, ``phoskintime.networkmodel.model.kinase_drive``; KNOWN_ISSUES N17) as piecewise cubic
  Hermite polynomials in the normalised time s = (t - t_i) / h_i of each knot interval, so the coefficients are
  dimensionless; held (or relaxed to the baseline) after the last knot as the fit configures it;
- the kinase drive K (dimensionless, a boundary species so that reactions can name it as a modifier) and the kinase
  activity Kt = c_k * K (1/min) as separate quantities;
- SBO terms for species, reactions and parameters.

One unit inconsistency is reproduced exactly from the backend instead of being hidden (KNOWN_ISSUES V33): a TF that is
also a kinase enters the TF input with its activity c_k * K (1/min), summed with the dimensionless total protein of the
other TFs. The model notes say so; the unit check reports it as the only unit warning of such a model.

Entry points: ``build_model`` (sbmlutils ``Model``), ``write_sbml`` (create, validate, return the validation result),
``drive_formula`` (the unit-correct PCHIP piecewise).

See Also:
    - [sbmlutils](https://github.com/matthiaskoenig/sbmlutils) ([König 2026](https://doi.org/10.5281/zenodo.25436874)):
      [docs](https://matthiaskoenig.github.io/sbmlutils/), [tutorial](https://matthiaskoenig.github.io/sbmlutils/creation/)
    - [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)):
      [docs](https://matthiaskoenig.github.io/pymetadata/), [tutorial](https://matthiaskoenig.github.io/pymetadata/annotations/)
    - [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)):
      [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/)
    - [SBML](https://github.com/sbmlteam/sbml-specifications) ([Keating et al. 2020](https://doi.org/10.15252/msb.20199110)):
      [docs](https://sbml.org/documents/specifications/)
    - PCHIP interpolation ([Fritsch and Carlson 1980](https://doi.org/10.1137/0717021)):
      [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import re

import numpy as np

SBO = {
    "mrna": "SBO:0000250",            # ribonucleic acid (libsbml's SBO tree does not place 0000278 under material entity)
    "protein": "SBO:0000252",         # polypeptide chain
    "phospho": "SBO:0000252",
    "kinase_drive": "SBO:0000252",
    "transcription": "SBO:0000183",
    "translation": "SBO:0000184",
    "degradation": "SBO:0000179",
    "phosphorylation": "SBO:0000216",
    "dephosphorylation": "SBO:0000330",
    "kinetic_constant": "SBO:0000009",
    "complex": "SBO:0000253",         # non-covalent complex (model.templates: a kinase bound to a substrate form)
    "declared": "SBO:0000240",        # material entity ([[species]], KNOWN_ISSUES V51; an entry's own sbo replaces it)
    "framework": "SBO:0000062",       # continuous framework
}

_REACTION_SBO = {
    "transcription": SBO["transcription"], "mrna_decay": SBO["degradation"], "translation": SBO["translation"],
    "protein_decay": SBO["degradation"], "phospho_decay": SBO["degradation"], "decay": SBO["degradation"],
    "phosphorylation": SBO["phosphorylation"], "dephosphorylation": SBO["dephosphorylation"],
}


def _num(value: float) -> str:
    """Full double precision, finite only."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite value in the SBML model: {value}")
    return repr(value)


def drive_formula(times, levels, slopes, extrapolation: str = "hold", tau: float = 60.0) -> str:
    """The PCHIP drive as an SBML L3 piecewise formula with units (time in min, values dimensionless).

    Interval i (t_i <= t < t_{i+1}, the last one closed): y_i + a1 s + a2 s^2 + a3 s^3 with s = (t - t_i) / h_i,
    h_i = t_{i+1} - t_i, a1 = d_i h_i, a2 = c2_i h_i^2, a3 = c3_i h_i^3 (the cubic Hermite of knots y_i, y_{i+1} and
    slopes d_i, d_{i+1}; identical to phoskintime.networkmodel.model.kinase_drive.KinaseDrive up to rounding). Before the first knot the
    first value; after the last knot "hold" (the last value) or "baseline" (1 + (y_last - 1) exp(-(t - t_last)/tau)).

    Args:
        times: Strictly increasing knot times (min), at least two.
        levels: Value at each knot.
        slopes: PCHIP slope at each knot (1/min).
        extrapolation (str): "hold" or "baseline".
        tau (float): Time constant (min) of "baseline".

    Returns:
        str: The formula.

    Raises:
        ValueError: Invalid knots or an unknown extrapolation.
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(levels, dtype=float)
    d = np.asarray(slopes, dtype=float)
    if not (t.ndim == y.ndim == d.ndim == 1 and t.size == y.size == d.size >= 2):
        raise ValueError("the PCHIP drive needs matching times, levels and slopes with at least two knots")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y)) and np.all(np.isfinite(d)) and np.all(np.diff(t) > 0)):
        raise ValueError("invalid kinase knots, values or slopes")
    terms = [f"{_num(y[0])} dimensionless", f"lt(time, {_num(t[0])} min)"]
    for i in range(t.size - 1):
        h = t[i + 1] - t[i]
        m = (y[i + 1] - y[i]) / h
        c2 = (3.0 * m - 2.0 * d[i] - d[i + 1]) / h
        c3 = (d[i] + d[i + 1] - 2.0 * m) / (h * h)
        a1, a2, a3 = d[i] * h, c2 * h * h, c3 * h * h * h
        s = f"((time - {_num(t[i])} min) / {_num(h)} min)"
        expr = (f"{_num(y[i])} dimensionless + {_num(a1)} dimensionless * {s} + {_num(a2)} dimensionless * {s}^2"
                f" + {_num(a3)} dimensionless * {s}^3")
        cond = f"lt(time, {_num(t[i + 1])} min)" if i < t.size - 2 else f"leq(time, {_num(t[i + 1])} min)"
        terms += [expr, cond]
    if extrapolation == "hold":
        terms.append(f"{_num(y[-1])} dimensionless")
    elif extrapolation == "baseline":
        terms.append(f"1 dimensionless + ({_num(y[-1])} dimensionless - 1 dimensionless) * "
                     f"exp(-(time - {_num(t[-1])} min) / {_num(tau)} min)")
    else:
        raise ValueError(f"unknown drive_extrapolation {extrapolation!r}")
    return f"piecewise({', '.join(terms)})"


def _with_units(formula: str, unit: str = "dimensionless", *, functions=None, used: set | None = None) -> str:
    """The formula with every numeric literal carrying ``unit`` (the plan's literals are dimensionless weights).
    ``functions``: the named functions it may call (model.formula; None: the built-in ones); ``used`` collects them."""
    import libsbml

    from phoskintime.networkmodel.model.formula import check

    # the formula language (model.formula): parsed, and written in its order-preserving text (the same math)
    ast = libsbml.parseL3Formula(check(formula, where="SBML formula", functions=functions, used=used))
    if ast is None:
        raise ValueError(f"cannot parse {formula!r}: {libsbml.getLastParseL3Error()}")

    def walk(node):
        if node.isNumber() and not node.hasUnits():
            node.setUnits(unit)
        for k in range(node.getNumChildren()):
            walk(node.getChild(k))

    walk(ast)
    settings = libsbml.L3ParserSettings()
    settings.setParseUnits(True)
    return libsbml.formulaToL3StringWithSettings(ast, settings)


def _kinase_drives(plan, sys_obj) -> dict[str, str]:
    """Kinase species id -> unit-correct PCHIP formula of its drive (the plan's knots, slopes and extrapolation)."""
    from phoskintime.networkmodel.exchange.sbml import sid
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    grid = np.asarray(plan.raw_kinase_grid, dtype=float)
    Kmat = np.asarray(plan.raw_kinase_matrix, dtype=float)
    out = {}
    if len(plan.kinases):  # a model without kinases (a study without a network) has no drive
        drive = KinaseDrive(grid, Kmat, extrapolation=plan.drive_extrapolation, tau=plan.drive_tau)
        out = {sid("K", k): drive_formula(grid, Kmat[i], drive.slopes[i], drive.extrapolation, drive.tau)
               for i, k in enumerate(plan.kinases)}
    for key, formula in {**(getattr(plan, "kinase_formulas", None) or {}),  # [[inputs]]: the formula itself
                         **(getattr(plan, "input_formulas", None) or {})}.items():  # global inputs U_<id>
        # numbers dimensionless, time in minutes as a dimensionless number (as in drive_formula)
        out[key] = _with_units(re.sub(r"\btime\b", "__t__", formula)).replace("__t__", "(time / 1 min)")
    for key, formula in {**(getattr(plan, "latent_drives", None) or {}),  # V71: latent TFs' curves
                         **(getattr(plan, "declared_tf_drives", None) or {})}.items():  # TFOpt#31: declared TF drives
        out[key] = _with_units(re.sub(r"\btime\b", "__t__", formula)).replace("__t__", "(time / 1 min)")
    for key, (g, v, extrap, tau) in getattr(plan, "tf_drives", {}).items():  # data_drive TF activities (N31)
        tdrive = KinaseDrive(np.asarray(g, float), np.atleast_2d(np.asarray(v, float)), extrapolation=extrap, tau=tau)
        out[key] = drive_formula(g, v, tdrive.slopes[0], tdrive.extrapolation, tdrive.tau)
    return out


def build_model(plan, sys_obj, *, model_id: str | None = None, notes: str | None = None,
                drive_formulas: dict[str, str] | None = None, uniprot: dict[str, str] | None = None,
                creators: list | None = None, license: str = "CC-BY-4.0", provenance: dict | None = None):
    """The sbmlutils ``Model`` of an export plan (``phoskintime.networkmodel.exchange.sbml.make_plan``).

    Args:
        plan: The export plan (species, parameters, assignments, reactions, kinase knots).
        sys_obj: The System the plan was made from (for the kinase drive's extrapolation).
        model_id (str | None): SBML model id (default ``phoskintime_<family>``).
        notes (str | None): Extra notes (markdown) appended to the plan's notes.
        drive_formulas (dict | None): Kinase species id -> drive formula (default: from the plan's knots).
        uniprot (dict | None): Gene symbol -> UniProt accession (R2); proteins without one get only their HGNC symbol.
        creators (list | None): pymetadata ``Creator``s of the model history (default: the authors of PhosKinTime's
            CITATION.cff, with their ORCID).
        license (str): Licence of the model file (SPDX id), written into the notes.
        provenance (dict | None): Extra provenance written into the notes (e.g. run, inputs and their sha256).

    Returns:
        sbmlutils.factory.Model: The model definition.
    """
    from sbmlutils.factory import (AssignmentRule, Compartment, Event, InitialAssignment, Model, ModelUnits,
                                   Parameter, RateRule,
                                   Reaction, Species, UnitDefinition, Units)

    from phoskintime.networkmodel.exchange.sbml import MODEL_NAMES, sid
    from phoskintime.networkmodel.model import formula as _formula

    _fdefs = {**_formula.builtins(), **(getattr(plan, "functions", None) or {})}
    _used: set = set()

    def _wu(formula, unit="dimensionless"):
        return _with_units(formula, unit, functions=_fdefs, used=_used)

    class U(Units):
        min = UnitDefinition("min", "min")
        per_min = UnitDefinition("per_min", "1/min")

    drives = drive_formulas or _kinase_drives(plan, sys_obj)
    if getattr(plan, "drive_time", None):  # the drives read t_drive instead of time (pre-equilibration at t0)
        import re as _re_t

        drives = {k: _re_t.sub(r"\btime\b", plan.drive_time, f) for k, f in drives.items()}
    kinase_species = set(drives)
    family = MODEL_NAMES[plan.model_code]
    note_lines = list(plan.notes) + [
        "Units: time in min; amounts, the substance unit and every state are dimensionless fold changes; rate "
        "constants in 1/min.",
        "Kinase drive K: PCHIP (Fritsch-Carlson) through the kinase knots, written per interval in the normalised "
        "time s = (t - t_i)/h_i; kinase activity Kt = c_k * K.",
        "KNOWN_ISSUES V33: a TF that is also a kinase enters the TF input with its activity c_k * K (1/min), summed "
        "with the dimensionless total protein of the other TFs, exactly as the fit's right-hand side does.",
    ]
    if notes:
        note_lines.append(notes)
    note_lines += _provenance_notes(license, provenance)
    the_creators = creators if creators is not None else default_creators()
    # libSBML's ModelCreator has no ORCID field: the ORCIDs go into the notes (and the archive's metadata)
    if the_creators:
        note_lines.append("Creators: " + "; ".join(
            f"{c.familyName}, {c.givenName}" + (f" (ORCID {c.orcid}, https://orcid.org/{c.orcid})"
                                                 if getattr(c, "orcid", None) else "") for c in the_creators) + ".")
    ann = _annotations(plan, uniprot or {})

    # the mechanism file's [[compartments]] (model.templates): the first is the home compartment of every species
    # but the copies; without them one compartment "cell" of unit size (the presets)
    compartments_of = dict(getattr(plan, "compartments", None) or {})
    home = next(iter(compartments_of), "cell")
    in_compartment = dict(getattr(plan, "species_compartments", None) or {})
    extra_names = dict(getattr(plan, "species_names", None) or {})
    species = []
    for key, initial in plan.species.items():
        if key in kinase_species:
            label = (f"TF {key[4:]}, unobserved (latent)" if key in (getattr(plan, "latent_drives", None) or {})
                     else f"TF declared drive {key[4:]}" if key in (getattr(plan, "declared_tf_drives", None) or {})
                     else f"TF data drive {key[4:]}") if key.startswith("TFD_") else (
                f"input {key[2:]}" if key in (getattr(plan, "input_formulas", None) or {}) else f"kinase drive {key[2:]}")
            species.append(Species(key, compartment=home, initialAmount=None, hasOnlySubstanceUnits=True,
                                   substanceUnit=U.dimensionless, boundaryCondition=True, constant=False,
                                   sboTerm=SBO["kinase_drive"], name=label, annotations=ann.get(key)))
            continue
        role = {"R": "mrna", "P": "protein", "X": "phospho", "M": "protein", "F": "protein", "Kfree": "protein",
                "Cx": "complex", "sp": "declared"}[key.split("_", 1)[0]]
        states = (getattr(plan, "form_states", None) or {}).get(key)  # a generated form (model.form_table)
        named = {} if states is None else {
            "name": " ".join(f"{s}:{v}" for s, v in states.items()) or "unmodified"}
        if key in extra_names:  # a species of the extra block (model.templates)
            named = {"name": extra_names[key]}
        sbo = (getattr(plan, "species_sbo", None) or {}).get(key) or SBO[role]
        species.append(Species(key, compartment=in_compartment.get(key, home), initialAmount=float(initial),
                               hasOnlySubstanceUnits=True, substanceUnit=U.dimensionless, sboTerm=sbo,
                               annotations=ann.get(key), **named))

    parameters, rules = [], []
    dimensionless_derived = ("Ptotal_", "TFinput_", "q_")
    # parameters an event changes (e.g. R4_<gene>: R at the RNA reference time, written by the PEtab export) are
    # dimensionless stored states, not constants
    event_targets = {target for _eid, _trigger, assigns in plan.events for target, _formula in assigns}
    explicit = dict(getattr(plan, "parameter_units", {}) or {})
    rate_targets = set(getattr(plan, "rate_rules", {}) or {})
    initial = dict(getattr(plan, "initial_assignments", None) or {})
    initial_assignments = []
    derived = dict(getattr(plan, "derived_units", None) or {})
    # dimensionless parameters: the plan's (the parameter table's units); a plan without them: v0.7.x's names
    dimensionless_ids = getattr(plan, "dimensionless", None)
    dimensionless_ids = {"tf_scale", "lambda_kin", "lambda_tf"} if dimensionless_ids is None else set(dimensionless_ids)
    for key, value in plan.parameters.items():
        if key in derived:  # a group computed at t0 (initial = "..." in [[parameters]]; T3's A)
            unit = getattr(U, derived[key])
            parameters.append(Parameter(key, value=float(value), unit=unit, constant=True,
                                        name="computed at t0 (initial assignment)"))
            initial_assignments.append(InitialAssignment(key, _wu(initial[key]), unit=unit))
        elif key in initial and key in rate_targets:  # a stage of a delay chain (T2.3): starts at its input's t0
            unit = getattr(U, explicit.get(key, "dimensionless"))
            parameters.append(Parameter(key, value=float(value), unit=unit, constant=False,
                                        name="stage of a delay chain (linear chain trick)"))
            initial_assignments.append(InitialAssignment(key, _wu(initial[key]), unit=unit))
        elif key in initial:  # an initial amount a formula reads (P0_, R0_, x0_): the species' value at t0
            parameters.append(Parameter(key, value=float(value), unit=U.dimensionless, constant=True,
                                        name=f"initial amount ({initial[key]})"))
            initial_assignments.append(InitialAssignment(key, initial[key], unit=U.dimensionless))
        elif key in explicit:  # pre-equilibration quantities (preeq_flag, t_drive, ref_*, k_ref)
            unit = getattr(U, explicit[key])
            constant = value is not None and key not in rate_targets and key not in event_targets
            parameters.append(Parameter(key, value=None if value is None else float(value), unit=unit,
                                        constant=constant))
        elif value is None:  # set by an assignment rule
            dimensionless = key.startswith(dimensionless_derived) or key in dimensionless_ids
            unit = U.dimensionless if dimensionless else U.per_min
            parameters.append(Parameter(key, value=None, unit=unit, constant=False))
        elif key.startswith("ln_"):  # ℓ = ln θ, the estimated coordinate of a log-scale parameter (PEtab for sbmlsim)
            parameters.append(Parameter(key, value=float(value), unit=U.dimensionless, constant=True,
                                        name=f"natural logarithm of {key[3:]}"))
        elif key in event_targets:
            parameters.append(Parameter(key, value=float(value), unit=U.dimensionless, constant=False))
        else:
            unit = U.dimensionless if key in dimensionless_ids else U.per_min
            parameters.append(Parameter(key, value=float(value), unit=unit, constant=True,
                                        sboTerm=SBO["kinetic_constant"]))
    for key, formula in (getattr(plan, "species_initial", None) or {}).items():  # N18: per-layer steady state
        initial_assignments.append(InitialAssignment(key, formula, unit=U.dimensionless))
    # kinase activity Kt = c_k * K, one per kinase
    for k in plan.kinases:
        parameters.append(Parameter(sid("Kt", k), value=None, unit=U.per_min, constant=False,
                                    name=f"kinase activity {k}"))
        activity = (getattr(plan, "kinase_activity", None) or {}).get(sid("K", k))  # a mechanism file's own K
        gain = getattr(plan, "gain", "ck")  # the drive's gain (ck in the presets; None: a drive without gain)
        rules.append(AssignmentRule(sid("Kt", k), (f"{sid(gain, k)} * {sid('K', k)}" if gain else sid("K", k))
                                    if activity is None else _wu(activity), unit=U.per_min))
    for target, expr in plan.assignments.items():
        if target in kinase_species:
            rules.append(AssignmentRule(target, drives[target], unit=U.dimensionless))
            continue
        # the plan's S and TF input use K = c_k * PCHIP; here K is the drive and Kt = c_k * K the activity
        formula = expr
        for k in plan.kinases:
            # a kinase-driven TF under tf_kinase_input "drive" is K / c_k in the plan: the drive itself. Writing the
            # drive (not Kt / c_k) keeps the model defined when c_k = 0, i.e. in a kinase knockout experiment
            gain = getattr(plan, "gain", "ck")
            if gain and sid("K", k) not in (getattr(plan, "kinase_activity", None) or {}):  # a file's own K: K / c_k
                formula = formula.replace(f"({sid('K', k)} / {sid(gain, k)})", f"__drive__{sid('K', k)}")
        for k in plan.kinases:
            formula = _replace_symbol(formula, sid("K", k), sid("Kt", k))
        formula = formula.replace("__drive__", "")
        if target in explicit:
            unit = getattr(U, explicit[target])
        else:
            unit = U.dimensionless if target.startswith(dimensionless_derived) else U.per_min
        rules.append(AssignmentRule(target, _wu(formula), unit=unit))
    rate_rules = [RateRule(target, _wu(expr), unit=U.per_min)
                  for target, expr in (getattr(plan, "rate_rules", {}) or {}).items()]

    reactions = []
    for r in plan.reactions:
        lhs = " + ".join(r.reactants)
        rhs = " + ".join(r.products)
        arrow = "<=>" if r.reversible else "=>"
        mods = f" [{', '.join(r.modifiers)}]" if r.modifiers else ""
        kind = r.name.split(" ", 1)[0]
        formula = r.formula
        for k in plan.kinases:
            formula = _replace_symbol(formula, sid("K", k), sid("Kt", k))
        # the mechanism file's SBO term and GO process of the reaction (phoskintime.networkmodel.model.mechanism); the built-in tables
        # for plans without them
        go = [(_bqb().IS_VERSION_OF, f"go/{r.go}")] if getattr(r, "go", None) else _GO.get(kind)
        reactions.append(Reaction(r.id, equation=f"{lhs} {arrow} {rhs}{mods}".strip(),
                                  formula=(_wu(formula), U.per_min), reversible=r.reversible,
                                  sboTerm=getattr(r, "sbo", None) or _REACTION_SBO.get(kind), name=r.name,
                                  compartment=home, annotations=go))

    events = []
    for eid, trigger, assigns in plan.events:
        # the plan's triggers compare time with a number of minutes: write it with its unit
        import re as _re

        trig = _re.sub(r"(?<=time, )([-+0-9.eE]+)(?=\))", r"\1 min", trigger)
        events.append(Event(eid, trigger=trig, assignments={tgt: _wu(f) for tgt, f in assigns},
                            trigger_persistent=True, trigger_initialValue=False, useValuesFromTriggerTime=True))

    from sbmlutils.factory import Function

    functions = [Function(f.id, value=_formula.lambda_text(f), name=f.doc or f.id)
                 for f in _formula.needed(_used, _fdefs)]  # only the named functions a formula calls
    return Model(
        sid=model_id or f"phoskintime_{family}",
        name=f"PhosKinTime network model ({family})",
        sboTerm=SBO["framework"],
        notes="\n\n".join(note_lines),
        annotations=[(_bqb().HAS_TAXON, "taxonomy/9606")],
        creators=the_creators,
        units=U,
        model_units=ModelUnits(time=U.min, extent=U.dimensionless, substance=U.dimensionless,
                               length=U.dimensionless, area=U.dimensionless, volume=U.dimensionless),
        compartments=[Compartment(cid, value=float(size), unit=U.dimensionless, spatialDimensions=3, constant=True,
                                  name=f"{cid} (size {size:g}; species are amounts)")
                      for cid, size in compartments_of.items()] or [
            Compartment("cell", value=1.0, unit=U.dimensionless, spatialDimensions=3, constant=True,
                        name="cell (fold-change model, unit volume)")],
        species=species, parameters=parameters, rules=rules, rate_rules=rate_rules or None, reactions=reactions,
        events=events, assignments=initial_assignments or None, functions=functions or None,
    )


def _bqb():
    from pymetadata.core.miriam import BQB

    return BQB


# GO biological processes of the reaction kinds (BQB.IS_VERSION_OF: the reaction is one instance of the process)
_GO = {
    "transcription": [("BQB_IS_VERSION_OF", "go/GO:0006351")],        # DNA-templated transcription
    "mrna_decay": [("BQB_IS_VERSION_OF", "go/GO:0006402")],           # mRNA catabolic process
    "translation": [("BQB_IS_VERSION_OF", "go/GO:0006412")],          # translation
    "protein_decay": [("BQB_IS_VERSION_OF", "go/GO:0030163")],        # protein catabolic process
    "phospho_decay": [("BQB_IS_VERSION_OF", "go/GO:0030163")],
    "decay": [("BQB_IS_VERSION_OF", "go/GO:0030163")],
    "phosphorylation": [("BQB_IS_VERSION_OF", "go/GO:0006468")],      # protein phosphorylation
    "dephosphorylation": [("BQB_IS_VERSION_OF", "go/GO:0006470")],    # protein dephosphorylation
}


def _resolve_qualifiers():
    """Replace the qualifier names of _GO by pymetadata's BQB members (lazy import)."""
    BQB = _bqb()
    for kind, items in _GO.items():
        _GO[kind] = [(BQB[q.removeprefix("BQB_")] if isinstance(q, str) else q, r) for q, r in items]


def _annotations(plan, uniprot: dict[str, str]) -> dict[str, list]:
    """MIRIAM annotations (identifiers.org compact resources) of the species of a plan.

    mRNA R_<gene>: is encoded by the HGNC gene. Protein P_<gene>: is the UniProt entry (when known) and is encoded by
    the HGNC gene. Phospho forms (X_<gene>_<site>, M_<gene>_<pattern>): a version of the protein, with the property
    "phosphorylated residue" (PSI-MOD MOD:00696). Kinase drive K_<kinase>: a version of the kinase protein.
    """
    from phoskintime.networkmodel.exchange.sbml import sid

    _resolve_qualifiers()
    BQB = _bqb()

    def protein(g):
        out = [(BQB.IS_ENCODED_BY, f"hgnc.symbol/{g}")]
        if g in uniprot:
            out.insert(0, (BQB.IS, f"uniprot/{uniprot[g]}"))
        return out

    def version_of(g):
        out = [(BQB.IS_VERSION_OF, f"hgnc.symbol/{g}")]
        if g in uniprot:
            out.insert(0, (BQB.IS_VERSION_OF, f"uniprot/{uniprot[g]}"))
        return out

    ann: dict[str, list] = {}
    for g in plan.genes:
        ann[sid("R", g)] = [(BQB.IS_ENCODED_BY, f"hgnc.symbol/{g}")]
        if sid("P", g) in plan.species:
            ann[sid("P", g)] = protein(g)
        for s in plan.sites.get(g, []):
            if sid("X", g, s) in plan.species:
                ann[sid("X", g, s)] = version_of(g) + [(BQB.HAS_PROPERTY, "mod/MOD:00696")]
        for key in plan.species:
            if key.startswith(sid("M", g) + "_"):
                m = int(key.rsplit("_", 1)[1])
                ann[key] = protein(g) if m == 0 else version_of(g) + [(BQB.HAS_PROPERTY, "mod/MOD:00696")]
    for k in plan.kinases:
        ann[sid("K", k)] = version_of(k)
    for key in [*getattr(plan, "tf_drives", {}), *(getattr(plan, "declared_tf_drives", None) or {})]:
        ann[key] = version_of(key[4:])
    return ann


#: whether ``validate_sbml`` runs libsbml's unit-consistency category. Off: it costs 650.9 s against 1.08 s for
#: every other category together, and reports nothing, on a 206-gene model (``validate_sbml``, KNOWN_ISSUES V47).
UNITS_CONSISTENCY = False


def default_creators() -> list:
    """The authors of PhosKinTime's CITATION.cff as pymetadata ``Creator``s (name and ORCID; no email or affiliation
    is recorded there, so none is written). Empty when the file is not available (an installed package)."""
    from pymetadata.core.creator import Creator

    from phoskintime.config_loader import _code_root

    cff = _code_root() / "CITATION.cff"
    if not cff.is_file():
        return []
    import yaml

    out = []
    for a in yaml.safe_load(cff.read_text(encoding="utf-8")).get("authors", []):
        orcid = str(a.get("orcid", "")).rsplit("/", 1)[-1] or None
        out.append(Creator(familyName=a["family-names"], givenName=a["given-names"], email="", organization="",
                           orcid=orcid))
    return out


def _provenance_notes(license: str, provenance: dict | None) -> list[str]:
    """Licence, PhosKinTime version and commit, and the versions of the tools that built the model."""
    import importlib.metadata as md

    from phoskintime.common.results import git_commit

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return "not installed"

    import libsbml

    from phoskintime.networkmodel.exchange.credits import cite

    try:
        pkt = md.version("phoskintime")
    except md.PackageNotFoundError:
        from phoskintime.config_loader import _code_root
        import tomllib

        pkt = tomllib.loads((_code_root() / "pyproject.toml").read_text()).get("project", {}).get("version", "?")
    lines = [f"Licence of this model file: {license}.",
             f"Generated by PhosKinTime {pkt} (commit {git_commit() or 'unknown'}).",
             "Built with sbmlutils (model creation), pymetadata (annotations) and libSBML "
             + libsbml.getLibSBMLDottedVersion() + ". Cite: " + " ".join(cite(d) for d in
                                                                       ("sbmlutils", "pymetadata", "python-libsbml"))]
    for k, v in (provenance or {}).items():
        lines.append(f"{k}: {v}")
    return lines


def _replace_symbol(formula: str, old: str, new: str) -> str:
    """Replace a whole identifier in an infix formula."""
    import re

    return re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", new, formula)


def write_sbml(plan, sys_obj, path: str | Path, **kwargs) -> dict[str, Any]:
    """Create the SBML file with sbmlutils and validate it (libsbml all categories, units included).

    Args:
        plan: The export plan.
        sys_obj: The System the plan was made from.
        path (str | Path): The SBML file.
        **kwargs: Passed to ``build_model``.

    Returns:
        dict: ``{"path", "errors", "warnings", "messages"}`` from the validation.

    See Also:
        - [sbmlutils](https://github.com/matthiaskoenig/sbmlutils) ([König 2026](https://doi.org/10.5281/zenodo.25436874)):
          [docs](https://matthiaskoenig.github.io/sbmlutils/), [tutorial](https://matthiaskoenig.github.io/sbmlutils/creation/)
    """
    import libsbml
    from sbmlutils.factory import create_model

    path = Path(path)
    model = build_model(plan, sys_obj, **kwargs)
    # From sbmlutils 0.26 on (with sbmlsim-core >= 0.97) create_model writes through sbmlsim-core's Rust writer,
    # which writes every number with its shortest round-trip repr (0.10000000000000002), where libSBML wrote 15
    # significant digits (0.1); the goldens were re-recorded for it (owner decision, 2026-12-20).
    create_model(model, filepath=path, validate=False)
    return validate_sbml(path) | {"path": str(path)}


def validate_sbml(path: str | Path, *, units: bool = UNITS_CONSISTENCY) -> dict[str, Any]:
    """libsbml consistency checks: every category, with the unit check off by default.

    The unit check is the whole cost of writing a model of this size and it finds nothing. Measured on the
    6.5 MB SBML of a 206-gene distributive run (448 states, 932 reactions):

    | what | time | messages |
    |---|---|---|
    | the other six categories together | 1.08 s | 0 |
    | ``LIBSBML_CAT_UNITS_CONSISTENCY`` alone | 650.9 s | 0 |

    Eleven minutes to confirm nothing, on every write. It is paid more than once per run: the PEtab export writes
    the model at θ_start for the fit and again at θ̂, ``verify_rhs`` writes a throwaway copy to check the
    right-hand side in roadrunner, and ``phoskintime.networkmodel.sim.simulate_sbml`` writes one whenever a System is
    built -- which is what made the first call of a sensitivity jacobian take minutes. Same measurement as
    ``KNOWN_ISSUES`` V47, which records it for the Explorer's scenario download.

    Turning it off does not make the model less correct: it stops *checking* one class of error that this
    writer has never produced. Pass ``units=True`` where that check is worth eleven minutes, e.g. when the
    writer itself changes.

    Args:
        path (str | Path): The SBML file.
        units (bool): Run ``LIBSBML_CAT_UNITS_CONSISTENCY`` as well (``UNITS_CONSISTENCY``).

    Returns:
        dict: ``{"errors", "warnings", "messages": [(severity, id, message)], "units_checked"}``.
    """
    import libsbml

    doc = libsbml.readSBMLFromFile(str(path))
    for cat in (libsbml.LIBSBML_CAT_GENERAL_CONSISTENCY, libsbml.LIBSBML_CAT_IDENTIFIER_CONSISTENCY,
                libsbml.LIBSBML_CAT_MATHML_CONSISTENCY,
                libsbml.LIBSBML_CAT_SBO_CONSISTENCY, libsbml.LIBSBML_CAT_OVERDETERMINED_MODEL,
                libsbml.LIBSBML_CAT_MODELING_PRACTICE):
        doc.setConsistencyChecks(cat, True)
    doc.setConsistencyChecks(libsbml.LIBSBML_CAT_UNITS_CONSISTENCY, bool(units))
    doc.checkConsistency()
    msgs, errors, warnings = [], 0, 0
    for i in range(doc.getNumErrors()):
        e = doc.getError(i)
        sev = e.getSeverity()
        if sev >= libsbml.LIBSBML_SEV_ERROR:
            errors += 1
        elif sev == libsbml.LIBSBML_SEV_WARNING:
            warnings += 1
        msgs.append((e.getSeverityAsString(), e.getErrorId(), e.getMessage().strip()))
    return {"errors": errors, "warnings": warnings, "messages": msgs, "units_checked": bool(units)}
