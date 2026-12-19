"""Mechanism files: the reactions of a PhosKinTime model family, declared in TOML (owner decision PHASE_FINAL_ADD5).

PhosKinTime's models are files in ``models/`` (``distributive.toml``, ``sequential.toml``, ``combinatorial.toml``,
``saturation.toml``); a run may name its own file (``[networkmodel] mechanism``). A file declares, per protein of the
network, the reactions of one post-translational modification (PTM) type and their rate laws; PhosKinTime builds the
shared network part around them (``phoskintime.networkmodel.exchange.sbml.make_plan``): the kinase drives K = c_k·PCHIP, the site
inflow S = W·K, the TF input and the synthesis rate ``synth``.

Format ``phoskintime-mechanism/1``::

    format = "phoskintime-mechanism/1"
    [mechanism]  name, family (the state layout: distributive | sequential | combinatorial | saturation), doc
    [ptm]        name, modification, demodification (reaction kinds of the forward and reverse step)
    [[reactions]]
        kind        reaction kind (SBML reaction id rx_<kind>_<label>, name "<kind> <label>")
        per         protein | site (distributive, sequential, saturation layouts) | state | state_site (combinatorial)
        when        state_site only: bit_clear (site unmodified in the pattern) | bit_set
        reactants, products   lists of species symbols of the scope
        modifiers   "regulators" (the protein's TF regulators) | "site_kinases" (the site's kinases) | list of symbols
        rate        SBML L3 infix formula with {symbol} placeholders of the scope
        reversible_if_signed_drive   true: the SBML reaction is reversible when the site's fitted drive is negative
        sbo, go     SBO term of the reaction and its GO biological process (annotation)

Symbols per scope (values are SBML ids):

- protein: ``gene``, ``R``, ``P`` (not combinatorial), ``M0`` (combinatorial: the unmodified pattern), ``A``, ``B``,
  ``C``, ``D``, ``E``, ``synth``;
- site: the protein symbols and ``site``, ``X`` (the site's form), ``S`` (its inflow), ``Dp``, ``prev`` (sequential:
  the previous form of the chain; otherwise ``P``);
- state: the protein symbols and ``m`` (pattern index), ``M`` (its form), ``D_state`` (D + the Dp of its modified
  sites);
- state_site: the state symbols and ``site``, ``S``, ``Dp``, ``M_to`` (the pattern with the site's bit flipped).

Parameter bounds (``[[parameters]]``, mechanism v2 step 3): one entry per parameter group with ``id`` (the group,
``PARAMETER_GROUPS``), ``bounds = { lower = "...", upper = "..." }``, optionally ``bounds_without_data`` and ``doc``;
the rules and their vocabulary are ``phoskintime.networkmodel.model.bound_rules``. A file without the section takes the
built-in file of its family's rules (logged); a file with it must give every group.

The loader refuses unknown keys, unknown scopes or symbols, species symbols in a rate that the reaction does not list,
and a file whose reactions do not cover the PTM's modification step. Entry points: ``load``, ``builtin``,
``for_run``.
"""
from __future__ import annotations

import hashlib
import string
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

FORMAT = "phoskintime-mechanism/1"


def _models_dir() -> Path:
    """The folder of PhosKinTime's mechanism files: ``models/`` next to the code in a clone,
    ``<prefix>/share/phoskintime/models/`` in an installed wheel (as ``phoskintime.config_loader.shipped_file``)."""
    import sysconfig

    import phoskintime

    def _code_root() -> Path:  # as config_loader._code_root, without importing the run's configuration (the sim layer)
        return Path(phoskintime.__file__).resolve().parents[1]

    # _code_root(), not parents[n] of this file: the folder holding the package, wherever in it this module sits
    here = _code_root() / "models"
    return here if here.is_dir() else Path(sysconfig.get_path("data")) / "share" / "phoskintime" / "models"


MODELS_DIR = _models_dir()
FAMILIES = {"distributive": 0, "sequential": 1, "combinatorial": 2, "saturation": 4}
LAYOUT_SCOPES = {"distributive": ("protein", "site"), "sequential": ("protein", "site"),
                 "saturation": ("protein", "site"), "combinatorial": ("protein", "state", "state_site")}
_PROTEIN = {"gene", "R", "A", "B", "C", "D", "E", "synth"}
SYMBOLS = {
    "protein": _PROTEIN | {"P", "M0"},
    "site": _PROTEIN | {"P", "site", "X", "S", "Dp", "prev"},
    "state": _PROTEIN | {"M0", "m", "M", "D_state"},
    "state_site": _PROTEIN | {"M0", "m", "M", "D_state", "site", "S", "Dp", "M_to"},
}
# species symbols per scope (the rest are parameters, assignments or labels)
SPECIES = {"R", "P", "M0", "X", "prev", "M", "M_to"}
_TOP = {"format", "mechanism", "ptm", "reactions", "parameters"}
_PARAMETER = {"id", "per", "sbml", "unit", "tags", "label", "bounds", "bounds_without_data", "doc"}
#: The parameter groups whose bounds a mechanism file gives (the groups of model.params).
PARAMETER_GROUPS = ("A_i", "B_i", "C_i", "D_i", "E_i", "c_k", "tf_scale", "Dp_i")
_MECH = {"name", "family", "doc"}
_PTM = {"name", "modification", "demodification"}
_REACTION = {"kind", "per", "when", "reactants", "products", "modifiers", "rate", "reversible_if_signed_drive", "sbo",
             "go"}


class MechanismError(ValueError):
    """A mechanism file that cannot be used (the message names the file and the entry)."""


@dataclass(frozen=True)
class Reaction:
    """One reaction template of a mechanism file (see the module docstring)."""

    kind: str
    per: str
    rate: str
    reactants: tuple[str, ...] = ()
    products: tuple[str, ...] = ()
    modifiers: str | tuple[str, ...] = ()
    when: str | None = None
    reversible_if_signed_drive: bool = False
    sbo: str | None = None
    go: str | None = None


@dataclass(frozen=True)
class Mechanism:
    """A loaded mechanism file.

    Attributes:
        name (str): The mechanism's name.
        family (str): The state layout (``FAMILIES``).
        model_code (int): PhosKinTime's model code of the family (0, 1, 2, 4).
        ptm (dict): name, modification, demodification.
        reactions (tuple[Reaction, ...]): The reaction templates in file order.
        path (str): The file.
        sha256 (str): Hash of the file's bytes.
        doc (str): The file's description.
    """

    name: str
    family: str
    model_code: int
    ptm: dict
    reactions: tuple[Reaction, ...]
    path: str
    sha256: str
    doc: str = ""
    #: group -> bound_rules.BoundRule; empty: the file has no [[parameters]] (see ``bound_rules_of``).
    bounds: dict = field(default_factory=dict)
    #: parameter_table.Group per [[parameters]] entry, in θ order; empty without the section.
    groups: tuple = ()

    def scope(self, per: str) -> list[Reaction]:
        """The reactions of one scope, in file order."""
        return [r for r in self.reactions if r.per == per]


def _fields(template: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(template) if f is not None}


def load(path) -> Mechanism:
    """Load and validate a mechanism file.

    Args:
        path (str | Path): The TOML file.

    Returns:
        Mechanism: The mechanism.

    Raises:
        MechanismError: On an invalid file (see the module docstring).
    """
    path = Path(path)
    raw = path.read_bytes()
    where = str(path)
    try:
        doc = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise MechanismError(f"{where}: not a TOML file ({exc})") from exc

    def unknown(table: dict, allowed: set, what: str):
        extra = sorted(set(table) - allowed)
        if extra:
            raise MechanismError(f"{where}: unknown key(s) {extra} in {what}; allowed {sorted(allowed)}")

    unknown(doc, _TOP, "the file")
    if doc.get("format") != FORMAT:
        raise MechanismError(f"{where}: format must be {FORMAT!r}, got {doc.get('format')!r}")
    mech = doc.get("mechanism") or {}
    unknown(mech, _MECH, "[mechanism]")
    family = mech.get("family")
    if family not in FAMILIES:
        raise MechanismError(f"{where}: [mechanism] family must be one of {sorted(FAMILIES)}, got {family!r}")
    ptm = doc.get("ptm") or {}
    unknown(ptm, _PTM, "[ptm]")
    for key in sorted(_PTM):
        if not isinstance(ptm.get(key), str) or not ptm[key]:
            raise MechanismError(f"{where}: [ptm] {key} must be a non-empty string")
    reactions = []
    seen = set()
    for n, r in enumerate(doc.get("reactions") or [], start=1):
        what = f"[[reactions]] #{n} ({r.get('kind', '?')})"
        unknown(r, _REACTION, what)
        per = r.get("per")
        if per not in LAYOUT_SCOPES[family]:
            raise MechanismError(f"{where}: {what}: per must be one of {LAYOUT_SCOPES[family]} for family {family!r}, "
                                 f"got {per!r}")
        when = r.get("when")
        if (per == "state_site") != (when is not None) or when not in (None, "bit_set", "bit_clear"):
            raise MechanismError(f"{where}: {what}: 'when' (bit_set | bit_clear) is required for per = 'state_site' "
                                 "and not allowed otherwise")
        kind = r.get("kind")
        if not isinstance(kind, str) or not kind.isidentifier():
            raise MechanismError(f"{where}: {what}: kind must be an identifier, got {kind!r}")
        rate = r.get("rate")
        if not isinstance(rate, str) or not rate.strip():
            raise MechanismError(f"{where}: {what}: rate must be a formula")
        allowed = SYMBOLS[per]
        bad = sorted(_fields(rate) - allowed)
        if bad:
            raise MechanismError(f"{where}: {what}: unknown symbol(s) {bad} in rate; allowed {sorted(allowed)}")
        lists = {}
        for key in ("reactants", "products"):
            items = r.get(key, [])
            if not isinstance(items, list) or any(s not in allowed or s not in SPECIES for s in items):
                raise MechanismError(f"{where}: {what}: {key} must list species symbols of the scope "
                                     f"({sorted(allowed & SPECIES)}), got {items!r}")
            lists[key] = tuple(items)
        mods = r.get("modifiers", [])
        if isinstance(mods, str):
            if mods not in ("regulators", "site_kinases"):
                raise MechanismError(f"{where}: {what}: modifiers must be 'regulators', 'site_kinases' or a list")
            if mods == "site_kinases" and per not in ("site", "state_site"):
                raise MechanismError(f"{where}: {what}: modifiers 'site_kinases' needs a site scope")
        elif not isinstance(mods, list) or any(s not in allowed or s not in SPECIES for s in mods):
            raise MechanismError(f"{where}: {what}: modifiers must list species symbols of the scope, got {mods!r}")
        listed = set(lists["reactants"]) | set(lists["products"]) | (set(mods) if isinstance(mods, list) else set())
        used = (_fields(rate) & SPECIES) - listed
        if used:
            raise MechanismError(f"{where}: {what}: the rate uses species {sorted(used)} that the reaction does not "
                                 "list as reactant, product or modifier")
        key = (kind, per, when)
        if key in seen:
            raise MechanismError(f"{where}: {what}: a reaction of kind {kind!r} in scope {per!r} exists already")
        seen.add(key)
        reactions.append(Reaction(kind=kind, per=per, rate=rate, reactants=lists["reactants"],
                                  products=lists["products"], modifiers=mods if isinstance(mods, str) else tuple(mods),
                                  when=when, reversible_if_signed_drive=bool(r.get("reversible_if_signed_drive", False)),
                                  sbo=r.get("sbo"), go=r.get("go")))
    if not reactions:
        raise MechanismError(f"{where}: no [[reactions]]")
    if not any(r.kind == ptm["modification"] and r.modifiers == "site_kinases" for r in reactions):
        raise MechanismError(f"{where}: no reaction of the modification kind {ptm['modification']!r} with modifiers "
                             "'site_kinases' (the kinases' inflow S must drive the modification)")
    bounds = _bounds(doc.get("parameters") or [], where, unknown)
    groups = _groups(doc.get("parameters") or [], where)
    return Mechanism(name=str(mech.get("name") or path.stem), family=family, model_code=FAMILIES[family],
                     ptm=dict(ptm), reactions=tuple(reactions), path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                     doc=str(mech.get("doc", "")), bounds=bounds,
                     groups=groups)


def _bounds(entries, where: str, unknown) -> dict:
    """The [[parameters]] entries as group -> BoundRule (all groups, or none)."""
    from phoskintime.networkmodel.model import bound_rules as br

    if not isinstance(entries, list):
        raise MechanismError(f"{where}: [[parameters]] must be an array of tables")
    rules = {}
    for n, e in enumerate(entries, start=1):
        what = f"[[parameters]] #{n} ({e.get('id', '?')})"
        unknown(e, _PARAMETER, what)
        gid = e.get("id")
        if gid not in PARAMETER_GROUPS:
            raise MechanismError(f"{where}: {what}: id must be one of {list(PARAMETER_GROUPS)}, got {gid!r}")
        if gid in rules:
            raise MechanismError(f"{where}: {what}: a second entry for {gid!r}")
        b, free = e.get("bounds"), e.get("bounds_without_data")
        for name, t in (("bounds", b), ("bounds_without_data", free)):
            if t is None and name == "bounds_without_data":
                continue
            if not isinstance(t, dict) or set(t) != {"lower", "upper"}:
                raise MechanismError(f"{where}: {what}: {name} must be {{ lower = ..., upper = ... }}")
        try:
            rules[gid] = br.rule(gid, b["lower"], b["upper"],
                                 lower_without_data=None if free is None else free["lower"],
                                 upper_without_data=None if free is None else free["upper"],
                                 doc=str(e.get("doc", "")))
        except br.BoundRuleError as err:
            raise MechanismError(f"{where}: {what}: {err}") from None
    if rules and set(rules) != set(PARAMETER_GROUPS):
        raise MechanismError(f"{where}: [[parameters]] gives {sorted(rules)}; it must give every group "
                             f"{list(PARAMETER_GROUPS)} (or none, to take the built-in rules of the family)")
    if rules:
        try:
            br._order(rules, with_data=True)
            br._order(rules, with_data=False)
        except br.BoundRuleError as err:
            raise MechanismError(f"{where}: [[parameters]]: {err}") from None
    return rules


def _groups(entries, where: str) -> tuple:
    """The [[parameters]] entries as parameter_table.Group, in file order (which must be θ order)."""
    from phoskintime.networkmodel.model.parameter_table import PER, UNITS, Group

    out = []
    for n, e in enumerate(entries, start=1):
        what = f"[[parameters]] #{n} ({e.get('id', '?')})"
        per, sbml, unit = e.get("per"), e.get("sbml"), e.get("unit", "per_min")
        tags, label = e.get("tags", []), e.get("label", "")
        if per not in PER:
            raise MechanismError(f"{where}: {what}: per must be one of {list(PER)}, got {per!r}")
        if not isinstance(sbml, str) or not sbml.isidentifier():
            raise MechanismError(f"{where}: {what}: sbml must be an SBML id (prefix), got {sbml!r}")
        if unit not in UNITS:
            raise MechanismError(f"{where}: {what}: unit must be one of {list(UNITS)}, got {unit!r}")
        if not isinstance(tags, list) or not all(isinstance(t, str) and t.isidentifier() for t in tags):
            raise MechanismError(f"{where}: {what}: tags must be a list of names, got {tags!r}")
        out.append(Group(id=e["id"], per=per, sbml=sbml, unit=unit, tags=tuple(tags), label=str(label)))
    if out and [g.id for g in out] != list(PARAMETER_GROUPS):
        raise MechanismError(f"{where}: [[parameters]] must list the groups in θ order {list(PARAMETER_GROUPS)}, got "
                             f"{[g.id for g in out]}")
    return tuple(out)


def parameter_groups_of(mech: Mechanism) -> list:
    """The parameter groups (parameter_table.Group) of a mechanism: its own, or its family's built-in file's."""
    if mech.groups:
        return list(mech.groups)
    return list(load(MODELS_DIR / f"{mech.family}.toml").groups)


def bound_rules_of(mech: Mechanism, *, log=None) -> dict:
    """The bound rules of a mechanism: its own, or (a file without [[parameters]]) the built-in file of its family's.

    Raises:
        MechanismError: When neither has rules.
    """
    if mech.bounds:
        return dict(mech.bounds)
    own = load(MODELS_DIR / f"{mech.family}.toml")
    if not own.bounds:
        raise MechanismError(f"{own.path}: the built-in file of {mech.family!r} has no [[parameters]]")
    if log is not None:
        log.info("[Bounds] %s has no [[parameters]]: the bound rules of the built-in %s file are used (%s).",
                 mech.path, mech.family, own.path)
    return dict(own.bounds)


def builtin(model_code: int) -> Mechanism:
    """PhosKinTime's own mechanism of a model code (``models/<family>.toml``)."""
    for family, code in FAMILIES.items():
        if code == int(model_code):
            return load(MODELS_DIR / f"{family}.toml")
    raise MechanismError(f"unknown model code {model_code}; supported {sorted(FAMILIES.values())}")


def resolve_path(value, config_path=None) -> str:
    """``[networkmodel] mechanism`` as an absolute path: absolute as given; a relative path against the config file's
    folder, then the working directory, then the repository root (so ``models/<name>.toml`` works); empty stays empty.

    Raises:
        MechanismError: If the file is not found.
    """
    if not value:
        return ""
    p = Path(value)
    cands = [p] if p.is_absolute() else ([Path(config_path).resolve().parent / p] if config_path else []) + \
        [Path.cwd() / p, MODELS_DIR.parent / p]
    for c in cands:
        if c.is_file():
            return str(c.resolve())
    raise MechanismError(f"mechanism file {value!r} not found (looked in: {', '.join(map(str, cands))})")


def for_run(path: str | None, model_code: int) -> Mechanism:
    """The mechanism of a run: the file ``path`` (``[networkmodel] mechanism``) or, when empty, the built-in file of
    ``model_code``; a file of another family than the run's model is refused.

    Raises:
        MechanismError: On an invalid file or a family that is not the run's model.
    """
    if not path:
        return builtin(model_code)
    mech = load(path)
    if mech.model_code != int(model_code):
        raise MechanismError(f"{path}: family {mech.family!r} (model code {mech.model_code}) is not the run's model "
                             f"(model code {model_code}); set [networkmodel.models] default_model = {mech.family!r}")
    return mech
