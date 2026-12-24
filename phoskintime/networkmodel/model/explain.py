"""What a mechanism file declares, in words, and what is wrong with it (``phoskintime mechanism check|explain``).

`check` loads a file as a run would (`mechanism.load`) and adds the warnings a run would log later: parameter
groups no rate law reads (held at their start values), groups the file derives or holds. Every finding names the file
and line (``model.toml_lines``) and says what to do.

`explain` describes the loaded file section by section: the states of a protein, the reactions with their rate laws,
the parameters with bounds and the source of their values, the layers and their observables, the inputs and the
experimental conditions.

Entry points: ``check(path)``, ``explain(path)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: what each species symbol of the rate laws is (mechanism.SCOPE_SYMBOLS)
SPECIES_WORDS = {"R": "mRNA", "P": "unmodified protein", "X": "the form of the reaction's site",
                 "prev": "the form before it (prefixes)", "M": "the form of mask m (subsets)",
                 "M0": "the unmodified form (mask 0)", "M_to": "the form the reaction leads to"}
FORM_WORDS = {"singletons": "P and one form X_<site> per site, modified at that site only",
              "prefixes": "P and one form X_<site> per site carrying all sites up to it, in site order",
              "subsets": "one form M_<mask> per subset of the sites (2^n forms)"}


@dataclass(frozen=True)
class Finding:
    """One result of `check`."""

    level: str        # "error" | "warning" | "note"
    where: str        # "file:line" or "file"
    message: str
    fix: str = ""

    def __str__(self) -> str:
        return f"{self.where}: {self.level}: {self.message}" + (f"\n    fix: {self.fix}" if self.fix else "")


def _entry_lines(path: Path) -> dict:
    """[[parameters]] id -> line (``model.toml_lines``)."""
    import tomllib

    from phoskintime.networkmodel.model.toml_lines import scan

    text = path.read_text(encoding="utf-8")
    lines = scan(text)
    out = {}
    for n, e in enumerate(tomllib.loads(text).get("parameters") or [], start=1):
        if isinstance(e, dict) and "id" in e:
            out[str(e["id"])] = lines.of(("parameters", n))
    return out


def check(path) -> tuple[object, list[Finding]]:
    """Load ``path`` as a run would and list what is wrong or worth knowing.

    Args:
        path (str | Path): The mechanism file.

    Returns:
        tuple: (the Mechanism or None when it does not load, the findings; an error first when it does not load).
    """
    from phoskintime.networkmodel.model.mechanism import MechanismError, load, unused_groups

    path = Path(path)
    try:
        mech = load(path)
    except MechanismError as e:
        msg = str(e)
        where, _, rest = msg.partition(": ")
        return None, [Finding("error", where, rest or msg,
                              "edit the entry named above; the format is on the Mechanism files page "
                              "(docs/Documentation/mechanisms.md)")]
    found = []
    lines = _entry_lines(path)

    def at(gid):
        line = lines.get(gid)
        return f"{path}:{line}" if line else str(path)

    for gid in unused_groups(mech):
        found.append(Finding("warning", at(gid), f"parameter group {gid!r} is read by no rate law and no assignment; "
                                                 "a fit holds it at its start value",
                             f"use {{{_sbml_of(mech, gid)}}} in a rate law, or (once parameters are declared by "
                             "use) remove the entry"))
    for gid in sorted(mech.derived):
        found.append(Finding("note", at(gid), f"parameter group {gid!r} is derived at t0 ({mech.derived[gid]}), "
                                              "not estimated"))
    for gid, d in sorted(mech.declared.items()):
        if d.get("estimate") is False:
            found.append(Finding("note", at(gid), f"parameter group {gid!r} is held at its value "
                                                  f"({_value_words(d)}; estimate = false), not estimated"))
    return mech, found


def _value_words(d: dict) -> str:
    """Where a declared group's value comes from, in words."""
    if d.get("source"):
        return f"from {d['source']}"
    return repr(d.get("value"))


def _sbml_of(mech, gid: str) -> str:
    from phoskintime.networkmodel.model.mechanism import parameter_groups_of

    for g in parameter_groups_of(mech):
        if g.id == gid:
            return g.sbml
    return gid


def explain(path) -> str:
    """A description of the mechanism file ``path`` (see the module docstring).

    Args:
        path (str | Path): The mechanism file.

    Returns:
        str: The description (Markdown: one section per part of the file).

    Raises:
        MechanismError: The file does not load.
    """
    from phoskintime.networkmodel.model.mechanism import load, parameter_groups_of, unused_groups

    mech = load(path)
    out = [f"# {mech.name} ({Path(mech.path).name})", ""]
    if mech.doc:
        out += [mech.doc.strip(), ""]
    out += [f"family label: {mech.family}", f"sha256: {mech.sha256}"]
    sk = getattr(mech, "skeleton", None) or {}
    if sk:  # the skeleton preset the file takes its first reactions and groups from (model.mechanism._with_skeleton)
        out.append(f"skeleton: {sk['preset']} ({sk['path']}, sha256 {sk['sha256'][:12]})"
                   + (f", without {', '.join(sk['without'])}" if sk.get("without") else ""))
    out.append("")

    out += ["## States of a protein", "",
            f"- mRNA R, then the forms: {FORM_WORDS.get(mech.forms.sets, mech.forms.sets)} "
            f"([forms] sets = {mech.forms.sets!r})",
            f"- modification: {mech.ptm.get('name')} (reaction kind {mech.ptm.get('modification')!r}, "
            f"reverse {mech.ptm.get('demodification')!r})", ""]

    out += ["## Reactions", ""]
    for n, r in enumerate(mech.reactions, start=1):
        lhs = " + ".join(r.reactants) or "∅"
        rhs = " + ".join(r.products) or "∅"
        mods = r.modifiers if isinstance(r.modifiers, str) else ", ".join(r.modifiers)
        when = f", when {r.when}" if r.when else ""
        out.append(f"{n}. {r.kind} (per {r.per}{when}): {lhs} -> {rhs}, rate = {r.rate}"
                   + (f"; modifiers: {mods}" if mods else ""))
    out.append("")

    unused = set(unused_groups(mech))
    out += ["## Parameters", "",
            "id | per | SBML name | unit | bounds (lower .. upper) | value from | in θ", "---|---|---|---|---|---|---"]
    for g in parameter_groups_of(mech):
        rule = mech.bounds.get(g.id)
        bounds = f"{rule.lower.text} .. {rule.upper.text}" if rule else "built-in rule"
        d = mech.declared.get(g.id, {})
        if g.id in mech.derived:
            source, fitted = f"derived: {mech.derived[g.id]}", "no (derived)"
        elif d.get("estimate") is False:
            source, fitted = f"held, {_value_words(d)}", "no (held)"
        elif g.id in unused:
            source, fitted = "start value", "yes, held at start (unused)"
        else:
            source = (f"start {_value_words(d)}" if d.get("value") is not None or d.get("source")
                      else "start from the bound rule")
            fitted = "yes"
        where = f", where {g.where}" if g.where else ""
        out.append(f"{g.id} | {g.per}{where} | {g.sbml} | {g.unit} | {bounds} | {source} | {fitted}")
    if mech.bound_entries:
        out += ["", f"[[bounds]]: {len(mech.bound_entries)} per-parameter entries over the rules"]
    out.append("")

    out += ["## Layers and observables", ""]
    declared = {o.layer for o in mech.observables}
    for layer in ("mrna", "protein", "phospho"):
        if layer not in declared:
            out.append(f"- {layer}: not observed (no [[observables]] entry: its data are not fitted)")
    for o in mech.observables:
        noise = ""
        if getattr(o, "noise", "") or getattr(o, "transformation", ""):  # observation model "likelihood" only
            noise = (f"; noise {o.noise or 'the run\'s'} on {o.transformation or 'the run\'s transformation'} "
                     "(observation_model = \"likelihood\")")
        how = o.normalise
        if getattr(o, "reference", ""):
            how += f" to {o.reference}"
        if getattr(o, "baseline", None) is not None:
            how += f" at t = {o.baseline:g}"
        so = "".join(f", {k} {getattr(o, k)}" for k in ("scale", "offset") if getattr(o, k, ""))
        out.append(f"- {o.layer} (per {o.per}): {o.value}, normalised as {how}{so}{noise}")
    out.append("")

    out += ["## Inputs", ""]
    if not mech.inputs:
        out.append("- kinase_drive: the kinases' own data (kind 'data')")
    for inp in mech.inputs.values():
        extra = f", λ = {inp.lam}" if getattr(inp, "lam", None) is not None else ""
        covers = f", {'tfs' if inp.per == 'tf' else 'kinases'} {list(inp.scope)}" if inp.scope else ""
        out.append(f"- {inp.id} (per {inp.per}): kind {inp.kind}{extra}{covers}"
                   + (f" — {inp.doc}" if inp.doc else ""))
    out.append("")

    if mech.assignments:
        out += ["## Assignments", ""]
        out += [f"- {a.id} (per {a.per}) = {a.formula}" for a in mech.assignments]
        out.append("")
    if mech.functions:
        out += ["## Functions", ""]
        out += [f"- {name}" for name in sorted(mech.functions)]
        out.append("")

    out += ["## Experimental conditions", "",
            "- from the input set: one condition, or the rows of its conditions table (data.conditions); "
            "a mechanism file declares none", ""]
    return "\n".join(out)
