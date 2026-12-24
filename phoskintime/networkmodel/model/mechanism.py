"""Mechanism files: the reactions of a PhosKinTime model family, declared in TOML (owner decision PHASE_FINAL_ADD5).

PhosKinTime's models are files in ``models/`` (``distributive.toml``, ``sequential.toml``, ``combinatorial.toml``,
``saturation.toml``); a run may name its own file (``[networkmodel] mechanism``). A file declares, per protein of the
network, the reactions of one post-translational modification (PTM) type and their rate laws; PhosKinTime builds the
shared network part around them (``phoskintime.networkmodel.exchange.sbml.make_plan``): the kinase drives K = c_k·PCHIP, the site
inflow S = W·K, the TF input and the synthesis rate ``synth``.

Format ``phoskintime-mechanism/1``::

    format = "phoskintime-mechanism/1"
    [mechanism]  name, family (the state layout: distributive | sequential | combinatorial | saturation), doc,
                 initial_condition_policy (optional: the start policy the formulas need; used when the run leaves
                 initial_condition_policy at its default, ``declared_policy``)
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

Skeleton presets (phase 3b): ``skeleton = "mrna_protein"`` takes the mRNA -> protein skeleton (transcription, mRNA
decay, translation, protein decay and the groups A_i, B_i, C_i, D_i) from ``models/skeletons/mrna_protein.toml``; the
file's own reaction of a skeleton kind and scope, or parameter of a skeleton id, replaces the preset's in its place,
and ``[skeleton] without = [kinds]`` leaves preset reactions out (``_with_skeleton``). The four shipped files take
this skeleton (saturation with its own translation and C_i, combinatorial with its own translation and C_i and without
protein_decay); written out they compile to the same model (tests/test_skeleton_equivalence.py). A file
without ``skeleton`` lists every reaction itself, as before.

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

FORMAT = "phoskintime-mechanism/2"
#: The former format; the library refuses it and ``convert`` (``phoskintime mechanism convert``) rewrites it.
FORMAT_1 = "phoskintime-mechanism/1"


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
#: Records only: the model code v0.7.1 wrote for each shipped file's ``family`` label (run settings, spec.json, the
#: bundle's ``variant``, the config's ``default_model``). No code path branches on it; a file of another label has none.
from phoskintime.networkmodel.model.families import MODEL_CODES  # noqa: E402  (the one table, model.families)
#: The reaction scopes of each form set (``[forms] sets``, model.forms).
#: ``form`` and ``move`` are the generator's scopes (model.form_table): every table has them.
SCOPES = {"singletons": ("protein", "site", "form", "move"), "prefixes": ("protein", "site", "form", "move"),
          "subsets": ("protein", "state", "state_site", "form", "move"), "generated": ("protein", "form", "move")}
#: the scope of a reaction that runs once per model (KNOWN_ISSUES V51): its rate reads the file's global parameter
#: groups and assignments and its declared species (``[[species]]``), and it lists only declared species
GLOBAL = "global"
#: the scopes that run over a site (its S, Dp, kinases and own groups)
SITE_SCOPES = ("site", "state_site", "move")
_PROTEIN = {"gene", "R", "A", "B", "C", "D", "E", "synth"}
SYMBOLS = {
    "protein": _PROTEIN | {"P", "M0"},
    "site": _PROTEIN | {"P", "site", "X", "S", "Dp", "prev"},
    "state": _PROTEIN | {"M0", "m", "M", "D_state"},
    "state_site": _PROTEIN | {"M0", "m", "M", "D_state", "site", "S", "Dp", "M_to"},
    "form": _PROTEIN | {"P", "M0", "form", "code", "D_form"},
    "move": _PROTEIN | {"P", "M0", "form", "code", "D_form", "site", "S", "Dp", "from", "to"},
}
# species symbols per scope (the rest are parameters, assignments or labels)
SPECIES = {"R", "P", "M0", "X", "prev", "M", "M_to", "form", "from", "to"}
_TOP = {"format", "mechanism", "forms", "ptm", "reactions", "parameters", "inputs", "observables", "assignments",
        "bounds", "functions", "edges", "site_groups", "crosstalk", "skeleton", "compartments", "transport",
        "complexes", "protein_total", "species"}
#: keys of a skeleton preset file (``models/skeletons/<name>.toml``) and of a file's ``[skeleton]`` table
_SKELETON_FILE = {"format", "skeleton", "reactions", "parameters"}
_SKELETON_META = {"name", "doc"}
_SKELETON = {"preset", "without", "doc"}
_FORMS = {"sets", "doc", "max_forms_per_protein", "max_states"}
_PTM_TYPE = {"states", "moves", "doc"}
_SITE_GROUP = {"id", "ptm", "order", "initial", "sites", "residues", "proteins", "doc"}
_CROSSTALK = {"site", "move", "to_state", "requires", "forbid", "kind", "rate", "proteins", "doc"}
_PARAMETER = {"id", "per", "sbml", "unit", "tags", "label", "bounds", "bounds_without_data", "doc", "value", "prior",
              "where", "estimate", "initial", "value_source", "parameterisation", "interval"}
#: the values a file's own group can take from an external tool (``value = "<source>"``; fit.posterior_objective)
#: "design_geomean": the geometric middle of the group's design bounds, sqrt(lower * upper), the centre of its
#: "design_geomean" prior, so the start lies inside the bounds on every observation grid (k_basal, owner decision
#: 2026-12-22)
VALUE_SOURCES = ("kinopt_beta", "tfopt_beta", "design_geomean")
#: the start values one of the eight groups (``PARAMETER_GROUPS``) may take besides a number > 0: "design_geomean"
#: (as for a file's own group), or "kinopt_beta_or_one": KinOpt's kinase-level β of each kinase, 1.0 for a kinase
#: without one (or without a workbook), at least ``KINASE_START_FLOOR`` (the c_k start of every v0.7.x run;
#: per = "kinase" only). ``ck_prior_centre = "design"`` still starts c_k at its design geomean.
START_SOURCES = ("design_geomean", "kinopt_beta_or_one")
KINASE_START_FLOOR = 0.01
#: a value from a tool below this is written as it (θ is log / softplus; KinOpt's simplex β can be exactly 0, N32)
VALUE_FLOOR = 1e-12
#: the tag of the group whose value is a site's basal rate of an unknown kinase (sites_without_kinase = "basal", N32):
#: per site, where = "no_kinase" (only the sites whose kinase weights are all zero); exchange.sbml.make_plan adds it to
#: the site's inflow S
BASAL_TAG = "basal_inflow"
#: names a declared parameter group cannot take (the weight-smoothing λ and the prior's hyperparameters)
_RESERVED_GROUPS = ("lambda_kin", "lambda_tf", "sigma", "alpha", "beta")  # alpha/beta: the network's weights
#: The eight parameter groups of v0.7.x (model.params.PRESET_GROUPS): the groups of the shipped families, whose start
#: values come from the run (not the file). A file declares any of them, or none, in any order (named parameters).
PARAMETER_GROUPS = ("A_i", "B_i", "C_i", "D_i", "E_i", "c_k", "tf_scale", "Dp_i")
#: their SBML names (the rate-law symbols): a file with [[parameters]] that reads one must declare its group
PRESET_SBML = {"A_i": "A", "B_i": "B", "C_i": "C", "D_i": "D", "E_i": "E", "c_k": "ck", "tf_scale": "tf_scale",
               "Dp_i": "Dp"}
_MECH = {"name", "family", "doc", "initial_condition_policy"}
#: the start policies a mechanism file may declare ([mechanism] initial_condition_policy, round 4): the one its
#: formulas need, used when the run leaves initial_condition_policy at its default
DECLARABLE_POLICIES = ("per_layer", "data", "steady_state_all")


def declared_policy(path) -> str | None:
    """The ``[mechanism] initial_condition_policy`` a mechanism file declares, or None.

    Raises:
        MechanismError: A value that is none of ``DECLARABLE_POLICIES``.
    """
    import tomllib

    if not path:
        return None
    with open(path, "rb") as fh:
        value = (tomllib.load(fh).get("mechanism") or {}).get("initial_condition_policy")
    if value is None:
        return None
    if value not in DECLARABLE_POLICIES:
        raise MechanismError(f"{path}: [mechanism] initial_condition_policy must be one of {DECLARABLE_POLICIES}, "
                             f"got {value!r}")
    return str(value)
_PTM = {"name", "modification", "demodification"}
_REACTION = {"kind", "per", "when", "reactants", "products", "modifiers", "rate", "reversible_if_signed_drive", "sbo",
             "go", "move", "ptm", "from_state", "to_state"}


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
    #: per = "move" (the generator's scope): the move kind (modify | demodify) and the optional filters on the
    #: site's PTM type and its states before / after the move
    move: str = ""
    ptm: str = ""
    from_state: str = ""
    to_state: str = ""


@dataclass(frozen=True)
class Mechanism:
    """A loaded mechanism file.

    Attributes:
        name (str): The mechanism's name.
        family (str): A label of the file's model family (records and the SBML model id; default: the name).
        model_code (int | None): The record code of a shipped family label (``MODEL_CODES``), else None.
        forms (model.forms.Forms): Which sets of modified sites a protein can be in (``[forms] sets``).
        ptm (dict): name, modification, demodification.
        reactions (tuple[Reaction, ...]): The reaction templates in file order.
        path (str): The file.
        sha256 (str): Hash of the file's bytes.
        doc (str): The file's description.
    """

    name: str
    family: str
    model_code: int | None
    ptm: dict
    reactions: tuple[Reaction, ...]
    path: str
    sha256: str
    doc: str = ""
    #: group -> bound_rules.BoundRule; empty: the file has no [[parameters]] (see ``bound_rules_of``).
    bounds: dict = field(default_factory=dict)
    #: parameter_table.Group per [[parameters]] entry, in θ order; empty without the section.
    groups: tuple = ()
    #: model.forms.Forms of ``[forms] sets``.
    forms: object = None
    #: model.inputs.Input per [[inputs]] id; empty: the kinase drive is the data's (kind "data")
    inputs: dict = field(default_factory=dict)
    #: model.observables.Observable entries of [[observables]] (the defaults when the file declares none)
    observables: tuple = ()
    #: model.assignments.Assignment entries of [[assignments]] (the defaults when the file declares none)
    assignments: tuple = ()
    #: the file's own parameter groups: group -> {"value": start value, "prior": priors-file entry}
    declared: dict = field(default_factory=dict)
    #: the start values the file gives the eight groups (``value`` in their [[parameters]] entries):
    #: group -> {"value": float | None, "source": str | None}; see ``start_values_of``
    starts: dict = field(default_factory=dict)
    #: model.bound_select.Entry per [[bounds]] entry: per-parameter bounds and fixed values over the rules
    bound_entries: tuple = ()
    #: model.formula.FunctionDef per [[functions]] entry (the file's named functions; the built-in ones not included)
    functions: dict = field(default_factory=dict)
    #: group -> template of its value at t0 (``initial = "..."`` in [[parameters]]): an SBML initial assignment per
    #: entity, the group not estimated (T3's A from the rest condition of R)
    derived: dict = field(default_factory=dict)
    #: model.edges.EdgeSet per edge set: the built-in two (site_kinases, regulators), then the file's own ([[edges]])
    edges: tuple = ()
    #: the skeleton preset the file uses (``skeleton = "<name>"``): {"preset", "path", "sha256", "without"}; empty when
    #: the file lists every reaction itself
    skeleton: dict = field(default_factory=dict)
    #: V71: the run fits latent TF curves (data_drive_fallback = "latent"); set by the run on its own copy
    #: (``dataclasses.replace``), never by a file. The parameter table then has the group ``tf_latent``.
    latent_tf: bool = False

    def scope(self, per: str) -> list[Reaction]:
        """The reactions of one scope, in file order."""
        return [r for r in self.reactions if r.per == per]


def skeletons_dir() -> Path:
    """The folder of the skeleton presets (``models/skeletons/``)."""
    return MODELS_DIR / "skeletons"


def skeleton_presets() -> list[str]:
    """The names of the skeleton presets (``models/skeletons/<name>.toml``)."""
    d = skeletons_dir()
    return sorted(f.stem for f in d.glob("*.toml")) if d.is_dir() else []


def _with_skeleton(doc: dict, where: str) -> tuple[dict, dict]:
    """``doc`` with its skeleton preset merged in, and the record of the preset ({} without ``skeleton``).

    ``skeleton = "<name>"`` (or ``[skeleton] preset = "<name>"``, ``without = [kinds]``) puts the preset's
    ``[[reactions]]`` and ``[[parameters]]`` before the file's own, in the preset's order. A file reaction of the same
    kind and scope as a preset reaction takes its place; a file parameter of the same id takes its place; ``without``
    leaves preset reactions out by kind. The merged lists are what a file that wrote them out would hold, so the
    mechanism is the same (the four shipped files written with the preset: tests/test_skeleton.py)."""
    value = doc.get("skeleton")
    if value is None:
        return doc, {}
    spec = {"preset": value} if isinstance(value, str) else value
    if not isinstance(spec, dict):
        raise MechanismError(f"{where}: skeleton must be a preset name or a table [skeleton], got {value!r}")
    extra = sorted(set(spec) - _SKELETON)
    if extra:
        raise MechanismError(f"{where}: unknown key(s) {extra} in [skeleton]; allowed {sorted(_SKELETON)}")
    name = spec.get("preset")
    presets = skeleton_presets()
    if not isinstance(name, str) or name not in presets:
        raise MechanismError(f"{where}: skeleton preset {name!r} is not one of {presets} (models/skeletons/)")
    path = skeletons_dir() / f"{name}.toml"
    raw = path.read_bytes()
    pre = tomllib.loads(raw.decode("utf-8"))
    bad = sorted(set(pre) - _SKELETON_FILE)
    if bad or pre.get("format") != FORMAT or sorted(set(pre.get("skeleton") or {}) - _SKELETON_META):
        raise MechanismError(f"{path}: a skeleton preset holds format = {FORMAT!r}, [skeleton] name/doc, "
                             f"[[reactions]] and [[parameters]] only")
    without = spec.get("without", [])
    kinds = [r.get("kind") for r in pre.get("reactions") or []]
    if not isinstance(without, list) or any(k not in kinds for k in without):
        raise MechanismError(f"{where}: [skeleton] without must list reaction kinds of the preset {name!r} "
                             f"({kinds}), got {without!r}")
    reactions, _ = _merged([r for r in pre.get("reactions") or [] if r.get("kind") not in without],
                           doc.get("reactions") or [], lambda r: (r.get("kind"), r.get("per")))
    parameters, _ = _merged(pre.get("parameters") or [], doc.get("parameters") or [], lambda g: g.get("id"))
    out = {k: v for k, v in doc.items() if k != "skeleton"}
    out["reactions"] = reactions
    if parameters:
        out["parameters"] = parameters
    return out, {"preset": name, "path": f"models/skeletons/{name}.toml", "sha256": hashlib.sha256(raw).hexdigest(),
                 "without": list(without)}


def _merged(preset: list, own: list, key) -> tuple[list, list]:
    """The preset's entries, each replaced by the file's own entry of the same ``key`` in its place, then the file's
    other entries; and per merged entry the number of the file's own entry it is (1-based), 0 for a preset entry."""
    left = list(range(len(own)))
    out, origin = [], []
    for e in preset:
        same = [j for j in left if key(own[j]) == key(e)]
        if same:  # the file's own entry of this key, in the preset's place
            left.remove(same[0])
            out.append(own[same[0]])
            origin.append(same[0] + 1)
        else:
            out.append(dict(e))
            origin.append(0)
    return out + [own[j] for j in left], origin + [j + 1 for j in left]


def _file_entry(path: Path, text: str, message: str) -> str:
    """``message`` with its first ``[[reactions]] #n`` / ``[[parameters]] #n`` (counted over the merged list of a
    file with a skeleton preset, the preset's entries first) renumbered as the file's own entry, so its line is found;
    a preset entry the file does not hold becomes the file's ``skeleton`` key. ``message`` unchanged otherwise."""
    import re

    m = re.search(r"\[\[(reactions|parameters)\]\] #(\d+)", message)
    if m is None:
        return message
    try:
        doc = tomllib.loads(text)
        spec = doc.get("skeleton")
        if spec is None:
            return message
        spec = {"preset": spec} if isinstance(spec, str) else dict(spec)
        pre = tomllib.loads((skeletons_dir() / f"{spec['preset']}.toml").read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError, KeyError, TypeError, ValueError):
        return message
    without = spec.get("without") or []
    if m.group(1) == "reactions":
        _, origin = _merged([r for r in pre.get("reactions") or [] if r.get("kind") not in without],
                            doc.get("reactions") or [], lambda r: (r.get("kind"), r.get("per")))
    else:
        _, origin = _merged(pre.get("parameters") or [], doc.get("parameters") or [], lambda g: g.get("id"))
    n = int(m.group(2))
    if not 1 <= n <= len(origin):
        return message
    if origin[n - 1] == 0:  # the preset's own entry: the line that takes the preset
        return "skeleton: " + message[m.end():]
    return message[:m.start()] + f"[[{m.group(1)}]] #{origin[n - 1]}" + message[m.end():]


def _fields(template: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(template) if f is not None}


def load(path) -> Mechanism:
    """Load and validate a mechanism file.

    Args:
        path (str | Path): The TOML file.

    Returns:
        Mechanism: The mechanism.

    Raises:
        MechanismError: On an invalid file (see the module docstring). The message starts with ``file:line:`` when
            the place it names (``[[reactions]] #3``, ``[ptm] name``) is found in the file (``model.toml_lines``).
    """
    try:
        return _load(path)
    except MechanismError as e:
        raise MechanismError(with_line(Path(path), str(e))) from e.__cause__


def with_line(path: Path, message: str) -> str:
    """``message`` (``"<path>: ..."``) as ``"<path>:<line>: ..."`` when the line of the place it names is found."""
    where = f"{path}: "
    if not message.startswith(where):
        return message
    import re

    parse = re.search(r"\(at line (\d+), column \d+\)", message)  # tomllib's own place of a syntax error
    if parse:
        return f"{path}:{parse.group(1)}: {message[len(where):]}"
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return message
    from phoskintime.networkmodel.model.toml_lines import locate_message, scan

    rest = message[len(where):]
    lines = scan(text)
    entry = _file_entry(path, text, rest)  # a skeleton file: the merged count, located at the file's own entry
    if entry.startswith("skeleton: "):
        line = lines.keys.get((None, "skeleton")) or lines.tables.get("skeleton")
    else:
        line = locate_message(lines, entry)
    return message if line is None else f"{path}:{line}: {rest}"


def _load(path) -> Mechanism:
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

    if doc.get("format") == FORMAT_1:
        raise MechanismError(f"{where}: format {FORMAT_1!r} is no longer read; convert the file with "
                             f"'phoskintime mechanism convert {path}' (writes {FORMAT!r})")
    unknown(doc, _TOP, "the file")
    if doc.get("format") != FORMAT:
        raise MechanismError(f"{where}: format must be {FORMAT!r}, got {doc.get('format')!r}")
    doc, skeleton = _with_skeleton(doc, where)
    mech = doc.get("mechanism") or {}
    unknown(mech, _MECH, "[mechanism]")
    family = str(mech.get("family") or mech.get("name") or path.stem)
    if not family.isidentifier():
        raise MechanismError(f"{where}: [mechanism] family must be an identifier (a label), got {family!r}")
    from phoskintime.networkmodel.model.forms import SETS, Forms

    forms_doc = doc.get("forms")
    ptm_all = doc.get("ptm") or {}
    ptm = {k: v for k, v in ptm_all.items() if not isinstance(v, dict)}  # [ptm.<type>]: the generator's types
    unknown(ptm, _PTM, "[ptm]")
    for key in sorted(_PTM):
        if not isinstance(ptm.get(key), str) or not ptm[key]:
            raise MechanismError(f"{where}: [ptm] {key} must be a non-empty string")
    if doc.get("site_groups"):
        forms = Forms.generated(_generator(doc, ptm_all, where, unknown))
    else:
        if not isinstance(forms_doc, dict) or "sets" not in forms_doc:
            raise MechanismError(f"{where}: [forms] sets is required (one of {list(SETS)}), or [[site_groups]] (the "
                                 "form generator)")
        unknown(forms_doc, _FORMS, "[forms]")
        if forms_doc["sets"] not in SETS:
            raise MechanismError(f"{where}: [forms] sets must be one of {list(SETS)}, got {forms_doc['sets']!r}")
        extra = sorted(k for k in ("max_forms_per_protein", "max_states") if k in forms_doc) + \
            sorted(f"[ptm.{k}]" for k, v in ptm_all.items() if isinstance(v, dict)) + \
            (["[[crosstalk]]"] if doc.get("crosstalk") else [])
        if extra:
            raise MechanismError(f"{where}: {extra} belong to the form generator ([[site_groups]]), not to [forms] "
                                 f"sets = {forms_doc['sets']!r}")
        forms = Forms.of(forms_doc["sets"])
    own = _own_symbols(doc)  # the file's own parameter groups and assignments: rate-law symbols too
    from phoskintime.networkmodel.model.formula import FormulaError, builtins, parse_functions

    try:  # [[functions]]: named functions the formulas may call (model.formula)
        functions = parse_functions(doc.get("functions") or [], where)
    except (FormulaError, ValueError) as err:
        raise MechanismError(str(err)) from None
    callable_ = {**builtins(), **functions}
    from phoskintime.networkmodel.model.templates import TemplateError, parse_species

    try:  # [[species]] (KNOWN_ISSUES V51): their ids are species symbols of every scope
        species = parse_species(doc.get("species"), where, set().union(*SYMBOLS.values()) | own["protein"]
                                | own["site"] | _kinase_symbols(doc) | {"drive", "deg", "kinase", "K"})
    except TemplateError as err:
        raise MechanismError(str(err)) from None
    sp_ids = {x.id for x in species}
    own_global = _own_global(doc)
    reactions = []
    seen = set()
    for n, r in enumerate(doc.get("reactions") or [], start=1):
        what = f"[[reactions]] #{n} ({r.get('kind', '?')})"
        unknown(r, _REACTION, what)
        per = r.get("per")
        if per == GLOBAL and not species:
            raise MechanismError(f"{where}: {what}: per = 'global' runs once per model on declared species; the file "
                                 "declares no [[species]]")
        if per not in (*SCOPES[forms.sets], GLOBAL):
            raise MechanismError(f"{where}: {what}: per must be one of {[*SCOPES[forms.sets], GLOBAL]} for [forms] "
                                 f"sets = {forms.sets!r}, got {per!r}")
        when = r.get("when")
        if (per == "state_site") != (when is not None) or when not in (None, "bit_set", "bit_clear"):
            raise MechanismError(f"{where}: {what}: 'when' (bit_set | bit_clear) is required for per = 'state_site' "
                                 "and not allowed otherwise")
        move_keys = _move_filters(r, per, forms, where, what)
        kind = r.get("kind")
        if not isinstance(kind, str) or not kind.isidentifier():
            raise MechanismError(f"{where}: {what}: kind must be an identifier, got {kind!r}")
        rate = r.get("rate")
        if not isinstance(rate, str) or not rate.strip():
            raise MechanismError(f"{where}: {what}: rate must be a formula")
        from phoskintime.networkmodel.model.formula import FormulaError, parse as _parse_formula

        try:  # the formula language (model.formula): syntax and functions, with the position of an error
            _parse_formula(rate, template=True, where=f"{where}: {what}: rate", functions=callable_)
        except FormulaError as err:
            raise MechanismError(str(err)) from None
        if per == GLOBAL:
            allowed = own_global | sp_ids
        else:
            allowed = SYMBOLS[per] | own["protein"] | (own["site"] if per in SITE_SCOPES else set()) | sp_ids
        bad = sorted(_fields(rate) - allowed)
        if bad:
            raise MechanismError(f"{where}: {what}: unknown symbol(s) {bad} in rate; allowed {sorted(allowed)}")
        species_symbols = SPECIES | sp_ids
        lists = {}
        for key in ("reactants", "products"):
            items = r.get(key, [])
            if not isinstance(items, list) or any(s not in allowed or s not in species_symbols for s in items):
                raise MechanismError(f"{where}: {what}: {key} must list species symbols of the scope "
                                     f"({sorted(allowed & species_symbols)}), got {items!r}")
            lists[key] = tuple(items)
        if per == GLOBAL and not (lists["reactants"] or lists["products"]):
            raise MechanismError(f"{where}: {what}: a global reaction changes a declared species (reactants or "
                                 "products)")
        mods = r.get("modifiers", [])
        if isinstance(mods, str) and per == GLOBAL:
            raise MechanismError(f"{where}: {what}: modifiers 'regulators' and 'site_kinases' need a protein or site "
                                 "scope")
        if isinstance(mods, str):
            if mods not in ("regulators", "site_kinases"):
                raise MechanismError(f"{where}: {what}: modifiers must be 'regulators', 'site_kinases' or a list")
            if mods == "site_kinases" and per not in SITE_SCOPES:
                raise MechanismError(f"{where}: {what}: modifiers 'site_kinases' needs a site scope")
        elif not isinstance(mods, list) or any(s not in allowed or s not in species_symbols for s in mods):
            raise MechanismError(f"{where}: {what}: modifiers must list species symbols of the scope, got {mods!r}")
        listed = set(lists["reactants"]) | set(lists["products"]) | (set(mods) if isinstance(mods, list) else set())
        used = (_fields(rate) & SPECIES) - listed
        if used:
            raise MechanismError(f"{where}: {what}: the rate uses species {sorted(used)} that the reaction does not "
                                 "list as reactant, product or modifier")
        key = (kind, per, when, *move_keys.values())
        if key in seen:
            raise MechanismError(f"{where}: {what}: a reaction of kind {kind!r} in scope {per!r} exists already")
        seen.add(key)
        reactions.append(Reaction(kind=kind, per=per, rate=rate, reactants=lists["reactants"],
                                  products=lists["products"], modifiers=mods if isinstance(mods, str) else tuple(mods),
                                  when=when, reversible_if_signed_drive=bool(r.get("reversible_if_signed_drive", False)),
                                  sbo=r.get("sbo"), go=r.get("go"), **move_keys))
    if not reactions:
        raise MechanismError(f"{where}: no [[reactions]]")
    if not any(r.kind == ptm["modification"] and r.modifiers == "site_kinases" for r in reactions):
        raise MechanismError(f"{where}: no reaction of the modification kind {ptm['modification']!r} with modifiers "
                             "'site_kinases' (the kinases' inflow S must drive the modification)")
    if forms.is_generated:
        _check_crosstalk_rates(forms.spec, reactions, ptm, own, callable_, where)
    bounds = _bounds(doc.get("parameters") or [], where, unknown)
    groups = _groups(doc.get("parameters") or [], where)
    derived = _derived(doc.get("parameters") or [], where)
    declared = _declared(doc.get("parameters") or [], where)
    starts = _starts(doc.get("parameters") or [], where)
    from phoskintime.networkmodel.model.inputs import InputError, parse_inputs

    try:
        inputs = parse_inputs(doc.get("inputs") or [], where, base=path.parent)
        from phoskintime.networkmodel.model.edges import parse_edges

        edges = parse_edges(doc.get("edges") or [], where, base=path.parent,
                            inputs=[i.id for i in inputs.values() if i.is_global])
        _check_edge_groups(where, edges, groups, inputs)
        from phoskintime.networkmodel.model.observables import parse_observables

        observables = parse_observables(doc.get("observables") or [], where)
        from phoskintime.networkmodel.model.assignments import parse_assignments

        assignments = parse_assignments(doc.get("assignments") or [], where,
                                        parameter_ids=[g.sbml for g in groups] if groups else (),
                                        functions=callable_, edge_sets=[e for e in edges if not e.builtin],
                                        gain=_gain_sbml(where, inputs, groups))
        from phoskintime.networkmodel.model.bound_select import parse_entries

        bound_entries = parse_entries(doc.get("bounds") or [], where)
    except (InputError, ValueError) as e:  # ObservablesError, EdgeError are ValueErrors
        raise MechanismError(str(e)) from None
    from phoskintime.networkmodel.model.templates import parse_templates

    try:  # species templates (model.templates): compartments with transport, kinase-substrate complexes
        templates = parse_templates(doc, where, own=own, callable_=callable_, reactions=reactions,
                                    scope_symbols=SYMBOLS, species_symbols=SPECIES, ptm=ptm,
                                    kinase_symbols=_kinase_symbols(doc), edges=edges,
                                    crosstalk=tuple(getattr(forms.spec, "crosstalk", ()) or ()), species=species)
    except TemplateError as err:
        raise MechanismError(str(err)) from None
    if templates is not None:
        import dataclasses as _dc

        forms = _dc.replace(forms, templates=templates)
    if groups:
        _check_declared_reads(where, groups, reactions, assignments, derived)
    _check_observable_groups(where, observables, groups)
    _check_pattern_states(where, observables, forms)
    declared_comps = [c.id for c in getattr(templates, "compartments", ())] if templates is not None else []
    for o in observables:  # [[observables]] compartment: a declared compartment (model.templates)
        if o.compartment and o.compartment not in declared_comps:
            raise MechanismError(f"{where}: [[observables]] {o.layer}: compartment {o.compartment!r} is not a "
                                 f"[[compartments]] entry ({declared_comps})")
    return Mechanism(name=str(mech.get("name") or path.stem), family=family, model_code=MODEL_CODES.get(family),
                     ptm=dict(ptm), reactions=tuple(reactions), path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                     doc=str(mech.get("doc", "")), bounds=bounds,
                     groups=groups, forms=forms, inputs=inputs, observables=observables,
                     assignments=assignments, declared=declared, starts=starts, bound_entries=bound_entries,
                     functions=functions, derived=derived, edges=edges, skeleton=skeleton)


def _check_pattern_states(where: str, observables, forms) -> None:
    """An observable ``sum(forms where site == <state>)`` names a state of the file's PTM types (``modified`` and
    ``unmodified`` always; the shipped form sets are two-state)."""
    from phoskintime.networkmodel.model.form_table import BINARY
    from phoskintime.networkmodel.model.observables import site_state

    spec = getattr(forms, "spec", None)
    ptms = tuple(spec.ptms) if spec is not None and spec.ptms else (BINARY,)
    known = {"modified", "unmodified", *(st for t in ptms for st in t.states)}
    for ob in observables or ():
        st = site_state(ob.value)
        if st is not None and st not in known:
            raise MechanismError(f"{where}: [[observables]] {ob.layer}: {ob.value!r} names the state {st!r}, which no "
                                 f"PTM type of the file has (states: {sorted(known)})")


def _states_of(value, where: str, what: str) -> tuple:
    """A state condition of a crosstalk rule: a state name, ``modified``, ``unmodified``, or a list of them."""
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not items or not all(isinstance(x, str) and x.isidentifier() for x in items):
        raise MechanismError(f"{where}: {what}: a condition is a state name, 'modified', 'unmodified' or a list of "
                             f"them, got {value!r}")
    return tuple(items)


def _names(value, where: str, what: str, key: str):
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(isinstance(x, str) and x for x in value):
        raise MechanismError(f"{where}: {what}: {key} must be a non-empty list of names, got {value!r}")
    return tuple(value)


def _generator(doc, ptm_all, where: str, unknown):
    """The form generator of a file (model.form_table.Spec): ``[ptm.<type>]``, ``[[site_groups]]``,
    ``[[crosstalk]]`` and the caps in ``[forms]``."""
    from phoskintime.networkmodel.model import form_table as ft

    forms_doc = doc.get("forms") or {}
    if not isinstance(forms_doc, dict):
        raise MechanismError(f"{where}: [forms] must be a table")
    unknown(forms_doc, _FORMS, "[forms]")
    if "sets" in forms_doc:
        raise MechanismError(f"{where}: [forms] sets and [[site_groups]] exclude each other: a file declares a shipped "
                             "form set or the generator's site groups")
    caps = {}
    for key, default in (("max_forms_per_protein", ft.MAX_FORMS_PER_PROTEIN), ("max_states", ft.MAX_STATES)):
        v = forms_doc.get(key, default)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise MechanismError(f"{where}: [forms] {key} must be a positive integer, got {v!r}")
        caps[key] = int(v)
    types = []
    for name, t in ptm_all.items():
        if not isinstance(t, dict):
            continue
        what = f"[ptm.{name}]"
        unknown(t, _PTM_TYPE, what)
        states = t.get("states")
        if not isinstance(states, list) or len(states) < 2 or len(set(states)) != len(states) \
                or not all(isinstance(x, str) and x.isidentifier() for x in states):
            raise MechanismError(f"{where}: {what}: states must list at least two distinct names (identifiers), the "
                                 f"first one unmodified; got {states!r}")
        if set(states) & {"modified"} and states.index("modified") == 0:
            raise MechanismError(f"{where}: {what}: the first state is the unmodified one; 'modified' cannot be it")
        moves = t.get("moves", "star")
        if moves not in ft.MOVE_STYLES:
            raise MechanismError(f"{where}: {what}: moves must be one of {list(ft.MOVE_STYLES)}, got {moves!r}")
        types.append(ft.PtmType(str(name), tuple(states), moves))
    if not types:  # binary sites, named after the file's PTM
        types = [ft.PtmType(str((ptm_all or {}).get("name") or "modification"), ft.BINARY_STATES, "star")]
    by_name = {t.name: t for t in types}
    entries = doc.get("site_groups")
    if not isinstance(entries, list):
        raise MechanismError(f"{where}: [[site_groups]] must be an array of tables")
    groups, ids = [], set()
    for n, e in enumerate(entries, start=1):
        what = f"[[site_groups]] #{n} ({e.get('id', '?')})"
        unknown(e, _SITE_GROUP, what)
        gid = e.get("id")
        if not isinstance(gid, str) or not gid.isidentifier() or gid in ids:
            raise MechanismError(f"{where}: {what}: id must be a new identifier, got {gid!r}")
        ids.add(gid)
        ptm_name = e.get("ptm", "")
        if not ptm_name and len(types) > 1:
            raise MechanismError(f"{where}: {what}: ptm is required when the file declares several PTM types "
                                 f"({sorted(by_name)})")
        if ptm_name and ptm_name not in by_name:
            raise MechanismError(f"{where}: {what}: ptm {ptm_name!r} is not a declared [ptm.<type>] ({sorted(by_name)})")
        ptype = by_name[ptm_name] if ptm_name else types[0]
        order = e.get("order")
        if order not in ft.ORDERS:
            raise MechanismError(f"{where}: {what}: order must be one of {list(ft.ORDERS)}, got {order!r}")
        initial = e.get("initial", "")
        if initial and initial not in ft.INITIAL:
            raise MechanismError(f"{where}: {what}: initial must be one of {list(ft.INITIAL)}, got {initial!r}")
        if not initial and order not in ft.DEFAULT_INITIAL:  # independent: no default rule (owner decision)
            allowed = [r for r in ft.INITIAL if (r != "chain" or ptype.radix == 2)]
            raise MechanismError(
                f"{where}: {what}: order = {order!r} has no default initial rule; the group must state it. Add the "
                f"line\n    initial = \"single_site\"\nto the entry (allowed: {allowed}; single_site: a site's initial "
                "mass on the form with that site alone in its first modified state; independent_product: the product "
                "of the sites' fractions" + ("; chain: the sequential family's rule" if "chain" in allowed else "")
                + ")")
        rule = initial or ft.DEFAULT_INITIAL[order]
        if rule == "chain" and ptype.radix != 2:
            raise MechanismError(f"{where}: {what}: initial = 'chain' needs two-state sites; the PTM type "
                                 f"{ptype.name!r} has {ptype.radix} states (set initial = 'single_site')")
        if rule == "independent_product" and order not in ("combinatorial", "independent"):
            raise MechanismError(f"{where}: {what}: initial = 'independent_product' needs order 'combinatorial' or "
                                 "'independent'")
        residues = _names(e.get("residues"), where, what, "residues")
        if residues is not None:
            residues = tuple(r.upper() for r in residues)
            if any(len(r) != 1 for r in residues):
                raise MechanismError(f"{where}: {what}: residues are one-letter codes (S, T, Y, K, ...), got "
                                     f"{list(residues)}")
        groups.append(ft.SiteGroup(gid, ptype.name, order, initial, _names(e.get("sites"), where, what, "sites"),
                                   residues, _names(e.get("proteins"), where, what, "proteins")))
    rules = []
    for n, e in enumerate(doc.get("crosstalk") or [], start=1):
        what = f"[[crosstalk]] #{n} ({e.get('site', '?')})"
        unknown(e, _CROSSTALK, what)
        site = e.get("site")
        if not isinstance(site, str) or not site:
            raise MechanismError(f"{where}: {what}: site (the site whose move the rule is about) is required")
        move = e.get("move", "modify")
        if move not in ft.MOVE_KINDS:
            raise MechanismError(f"{where}: {what}: move must be one of {list(ft.MOVE_KINDS)}, got {move!r}")
        conds = {}
        for key in ("requires", "forbid"):
            table = e.get(key, {})
            if not isinstance(table, dict):
                raise MechanismError(f"{where}: {what}: {key} must be a table {{site = state}}, got {table!r}")
            if site in table:
                raise MechanismError(f"{where}: {what}: {key} names the rule's own site {site!r}")
            conds[key] = tuple((str(k), _states_of(v, where, f"{what} {key} {k}")) for k, v in table.items())
        rate, kind = str(e.get("rate", "")), str(e.get("kind", ""))
        if kind and not rate:
            raise MechanismError(f"{where}: {what}: kind names the reaction whose rate the rule replaces; give rate")
        if not (conds["requires"] or conds["forbid"] or rate):
            raise MechanismError(f"{where}: {what}: a rule needs requires, forbid or rate")
        rules.append(ft.Crosstalk(site, move, str(e.get("to_state", "")), conds["requires"], conds["forbid"], kind,
                                  rate, _names(e.get("proteins"), where, what, "proteins")))
    return ft.Spec(ptms=tuple(types), groups=tuple(groups), crosstalk=tuple(rules), **caps)


def _move_filters(r: dict, per: str, forms, where: str, what: str) -> dict:
    """The move scope's keys of a reaction: ``move`` (required there), ``ptm``, ``from_state``, ``to_state``."""
    keys = {k: r.get(k, "") for k in ("move", "ptm", "from_state", "to_state")}
    if per != "move":
        given = sorted(k for k, v in keys.items() if v)
        if given:
            raise MechanismError(f"{where}: {what}: {given} belong to per = 'move'")
        return {}
    from phoskintime.networkmodel.model.form_table import BINARY, MOVE_KINDS

    if keys["move"] not in MOVE_KINDS:
        raise MechanismError(f"{where}: {what}: per = 'move' needs move = one of {list(MOVE_KINDS)}, got "
                             f"{keys['move']!r}")
    types = forms.spec.ptms if forms.is_generated else (BINARY,)
    named = [t for t in types if not keys["ptm"] or t.name == keys["ptm"]]
    if not named:
        raise MechanismError(f"{where}: {what}: ptm {keys['ptm']!r} is not a PTM type of the file "
                             f"({[t.name for t in types]})")
    for k in ("from_state", "to_state"):
        if keys[k] and not any(keys[k] in t.states for t in named):
            raise MechanismError(f"{where}: {what}: {k} {keys[k]!r} is not a state of "
                                 f"{[t.name for t in named]} ({sorted({x for t in named for x in t.states})})")
    return {k: str(v) for k, v in keys.items()}


def _check_crosstalk_rates(spec, reactions, ptm, own, callable_, where: str) -> None:
    """A crosstalk rule's rate replaces the rate of a ``per = "move"`` reaction (its ``kind``, by default the PTM's
    modification or demodification kind): that reaction exists, and the rate reads its symbols and species."""
    from phoskintime.networkmodel.model.formula import FormulaError, parse as _parse_formula

    for n, rule in enumerate(spec.crosstalk, start=1):
        if not rule.rate:
            continue
        what = f"[[crosstalk]] #{n} ({rule.site})"
        kind = rule.kind or ptm["modification" if rule.move == "modify" else "demodification"]
        rx = [r for r in reactions if r.per == "move" and r.kind == kind and r.move == rule.move]
        if not rx:
            raise MechanismError(f"{where}: {what}: no [[reactions]] entry with per = 'move', kind = {kind!r} and move "
                                 f"= {rule.move!r} whose rate the rule could replace")
        try:
            _parse_formula(rule.rate, template=True, where=f"{where}: {what}: rate", functions=callable_)
        except FormulaError as err:
            raise MechanismError(str(err)) from None
        allowed = SYMBOLS["move"] | own["protein"] | own["site"]
        bad = sorted(_fields(rule.rate) - allowed)
        if bad:
            raise MechanismError(f"{where}: {what}: unknown symbol(s) {bad} in rate; allowed {sorted(allowed)}")
        for r in rx:
            listed = set(r.reactants) | set(r.products) | (set(r.modifiers) if not isinstance(r.modifiers, str) else
                                                           set())
            used = (_fields(rule.rate) & SPECIES) - listed
            if used:
                raise MechanismError(f"{where}: {what}: the rate uses species {sorted(used)} that the reaction "
                                     f"{kind!r} does not list")


def _gain_sbml(where: str, inputs: dict, groups) -> str | None:
    """The SBML name of the kinase drive's gain, which a file's K must read: ``ck`` (the default, as v0.7.x), the
    named group's (``[[inputs]] kinase_drive gain``), or None (``gain = "none"``)."""
    from phoskintime.networkmodel.model.inputs import NO_GAIN

    gain = getattr(inputs.get("kinase_drive"), "gain", "")
    if not gain:
        return "ck"
    if gain == NO_GAIN:
        return None
    if groups:
        g = next((g for g in groups if g.id == gain), None)
        if g is None or g.per != "kinase":
            raise MechanismError(f"{where}: [[inputs]] kinase_drive gain = {gain!r} is not a per-kinase group of the "
                                 f"file's [[parameters]] ({[x.id for x in groups if x.per == 'kinase']}), nor "
                                 "\"none\"")
        return g.sbml
    if gain != "c_k":
        raise MechanismError(f"{where}: [[inputs]] kinase_drive gain = {gain!r}: a file without [[parameters]] has "
                             "the groups of its family; its per-kinase group is c_k (or gain = \"none\")")
    return PRESET_SBML[gain]


def _check_edge_groups(where: str, edges, groups, inputs) -> None:
    """The θ groups of a fitted edge set (λ option 4: v_<id>, kappa_<id>) are new names; an input id is not an edge
    set id."""
    ids = {g.id for g in groups} | set(PARAMETER_GROUPS)
    for e in edges:
        if e.estimated:
            clash = sorted({e.weight_group, e.kappa_group} & ids)
            if clash:
                raise MechanismError(f"{where}: [[edges]] {e.id}: weights = \"dirichlet\" adds the groups "
                                     f"{e.weight_group} and {e.kappa_group}; {clash} is already a parameter group")


def _check_observable_groups(where: str, observables, groups) -> None:
    """The scale and offset of an observable name a [[parameters]] group of the file, per global or per the layer's
    entity (``model.observables.SCALE_PER``), without ``where``."""
    from phoskintime.networkmodel.model.observables import SCALE_PER

    by_id = {g.id: g for g in groups}
    for o in observables:
        for key in ("scale", "offset"):
            gid = getattr(o, key, "")
            if not gid:
                continue
            g = by_id.get(gid)
            what = f"{where}: [[observables]] {o.layer!r}: {key} = {gid!r}"
            if g is None:
                raise MechanismError(f"{what} is no [[parameters]] group of the file; declare it (with its bounds and "
                                     "prior) in [[parameters]]")
            if g.per not in SCALE_PER[o.layer] or getattr(g, "where", ""):
                raise MechanismError(f"{what}: the group is per {g.per!r}{' where ' + g.where if g.where else ''}; "
                                     f"a {key} of layer {o.layer!r} is per one of {list(SCALE_PER[o.layer])}")


def _reads(text: str) -> set:
    import re

    out = set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", text))
    if "D_state" in out or "D_form" in out:  # a form's decay: D + the Dp of its modified sites (exchange.sbml)
        out |= {"D", "Dp"}
    return out


def _check_declared_reads(where: str, groups, reactions, assignments, derived) -> None:
    """A file with [[parameters]] declares every v0.7.x group its formulas read (named parameters: no group exists
    unless the file declares it)."""
    have = {g.sbml for g in groups}
    missing_of = {sb: gid for gid, sb in PRESET_SBML.items() if sb not in have}
    if not missing_of:
        return
    from phoskintime.networkmodel.model.assignments import is_shipped as is_default

    def fail(what, used, fix):
        names = ", ".join(f"{{{sb}}} ({missing_of[sb]})" for sb in sorted(used))
        raise MechanismError(f"{where}: {what} reads {names}, a parameter group the file does not declare; {fix}")

    def source(used):  # the shipped file that declares the groups: a skeleton preset, else the distributive file
        ids = {missing_of[sb] for sb in used}
        for name in skeleton_presets():
            pre = tomllib.loads((skeletons_dir() / f"{name}.toml").read_text(encoding="utf-8"))
            if ids <= {g.get("id") for g in pre.get("parameters") or []}:
                return f"models/skeletons/{name}.toml"
        return "models/distributive.toml"

    for n, r in enumerate(reactions, start=1):
        used = _reads(r.rate) & set(missing_of)
        if used:
            fail(f"[[reactions]] #{n} ({r.kind}): rate", used,
                 f"add its [[parameters]] entry (copy it from {source(used)}) or change the rate")
    for a in assignments:
        used = _reads(a.formula) & set(missing_of)
        if used and is_default(a):
            fail(f"the built-in assignment {a.id!r} ({a.formula})", used,
                 f"add the group's [[parameters]] entry, or give your own [[assignments]] entry with id = {a.id!r}")
        if used:
            fail(f"[[assignments]] {a.id!r}: formula", used, "add the group's [[parameters]] entry or change the formula")
    for gid, text in derived.items():
        used = _reads(text) & set(missing_of)
        if used:
            fail(f"[[parameters]] {gid!r}: initial", used, "add the group's [[parameters]] entry or change the formula")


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
        if gid not in PARAMETER_GROUPS and (not isinstance(gid, str) or not gid.isidentifier()
                                            or gid in _RESERVED_GROUPS):
            raise MechanismError(f"{where}: {what}: id must be one of {list(PARAMETER_GROUPS)} or a new group's name "
                                 f"(an identifier, not {list(_RESERVED_GROUPS)}), got {gid!r}")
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
    if rules:
        try:
            br._order(rules, with_data=True)
            br._order(rules, with_data=False)
        except br.BoundRuleError as err:
            raise MechanismError(f"{where}: [[parameters]]: {err}") from None
    return rules


def _derived(entries, where: str) -> dict:
    """The [[parameters]] entries with ``initial = "<template>"``: group -> template (per protein or global; the
    template reads the protein scope at t0 and not the group itself)."""
    from phoskintime.networkmodel.model.formula import FormulaError, parse

    out = {}
    for n, e in enumerate(entries, start=1):
        if "initial" not in e:
            continue
        what = f"[[parameters]] #{n} ({e.get('id', '?')})"
        text = e["initial"]
        if e.get("per") != "protein":
            raise MechanismError(f"{where}: {what}: initial is for a group per protein")
        if not isinstance(text, str) or not text.strip():
            raise MechanismError(f"{where}: {what}: initial must be a formula")
        if "{" + str(e.get("sbml")) + "}" in text:
            raise MechanismError(f"{where}: {what}: initial cannot read the group itself ({{{e.get('sbml')}}})")
        if "value" in e or "prior" in e or e.get("estimate") is not None:
            raise MechanismError(f"{where}: {what}: a group with initial is computed, not estimated: it takes no "
                                 "value, prior or estimate")
        try:
            parse(text, template=True, where=f"{where}: {what}: initial")
        except FormulaError as err:
            raise MechanismError(str(err)) from None
        out[e["id"]] = text
    return out


def _groups(entries, where: str) -> tuple:
    """The [[parameters]] entries as parameter_table.Group, in file order (θ order: model.params.theta_order)."""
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
        where_ = e.get("where", "")
        if where_ == "no_kinase" and (e["id"] in PARAMETER_GROUPS or per != "site"):
            raise MechanismError(f"{where}: {what}: where = \"no_kinase\" is for a file's own group per site (only the "
                                 f"sites whose kinase weights are all zero, sites_without_kinase = \"basal\"), got "
                                 f"per {per!r}")
        if where_ and where_ != "no_kinase" and (e["id"] in PARAMETER_GROUPS or where_ not in ("kinase", "tf")
                                                  or per not in ("protein", "site")):
            raise MechanismError(f"{where}: {what}: where = \"kinase\" or \"tf\" is for a file's own group per protein "
                                 f"or site (only the proteins that are kinases, or TFs, of the network, and their sites), "
                                 f"got where = {where_!r} per {per!r}")
        if BASAL_TAG in tags and (per != "site" or where_ != "no_kinase"):
            raise MechanismError(f"{where}: {what}: the tag {BASAL_TAG!r} (the basal rate of an unknown kinase, added "
                                 "to the site's S) is for a group per = \"site\" with where = \"no_kinase\"")
        from phoskintime.networkmodel.model.parameterisation import KINDS

        kind, interval = e.get("parameterisation", ""), e.get("interval")
        if kind not in ("", *KINDS):
            raise MechanismError(f"{where}: {what}: parameterisation must be one of {list(KINDS)}, got {kind!r}")
        if kind == "logit":
            ok = (isinstance(interval, list) and len(interval) == 2
                  and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in interval)
                  and 0.0 <= float(interval[0]) < float(interval[1]))
            if not ok:
                raise MechanismError(f"{where}: {what}: parameterisation = \"logit\" needs interval = [a, b] with "
                                     f"0 <= a < b (k = a + (b - a) / (1 + exp(-θ)); model parameters are positive: "
                                     f"priors, designs and the PEtab export work on ln θ), got {interval!r}")
        elif interval is not None:
            raise MechanismError(f"{where}: {what}: interval is for parameterisation = \"logit\"")
        out.append(Group(id=e["id"], per=per, sbml=sbml, unit=unit, tags=tuple(tags), label=str(label),
                         where=str(where_), parameterisation=str(kind),
                         interval=tuple(float(v) for v in interval) if kind == "logit" else ()))
    sbml = [g.sbml for g in out]
    if len(set(sbml)) != len(sbml):
        raise MechanismError(f"{where}: [[parameters]]: two groups share an sbml name ({sbml})")
    return tuple(out)


def _own_symbols(doc) -> dict:
    """The rate-law symbols a file adds: the SBML names of its own parameter groups and the ids of its assignments
    (with v0.7.1's), by scope: ``protein`` (per protein or global: every scope) and ``site`` (the site scopes)."""
    from phoskintime.networkmodel.model.assignments import DEFAULT

    out = {"protein": set(), "site": set()}
    for e in doc.get("parameters") or []:
        if isinstance(e, dict) and e.get("id") not in PARAMETER_GROUPS and isinstance(e.get("sbml"), str):
            if e.get("per") in ("protein", "global"):
                out["protein"].add(e["sbml"])
            elif e.get("per") == "site":
                out["site"].add(e["sbml"])
    entries = [(a.id, a.per) for a in DEFAULT]
    entries += [(e.get("id"), e.get("per")) for e in doc.get("assignments") or [] if isinstance(e, dict)]
    for aid, per in entries:
        if isinstance(aid, str) and per in ("protein", "global"):
            out["protein"].add(aid)
        elif isinstance(aid, str) and per == "site":
            out["site"].add(aid)
    return out


def _own_global(doc) -> set:
    """The rate-law symbols of the ``global`` scope a file adds: the SBML names of its global parameter groups and the
    ids of its global assignments."""
    from phoskintime.networkmodel.model.assignments import DEFAULT

    out = {e["sbml"] for e in doc.get("parameters") or [] if isinstance(e, dict) and e.get("per") == "global"
           and isinstance(e.get("sbml"), str)}
    entries = [(a.id, a.per) for a in DEFAULT] + [(e.get("id"), e.get("per")) for e in doc.get("assignments") or []
                                                  if isinstance(e, dict)]
    return out | {aid for aid, per in entries if isinstance(aid, str) and per == "global"}


def _kinase_symbols(doc) -> set:
    """The SBML names of the file's own parameter groups per kinase (the complexes' rate symbols, model.templates)."""
    return {e["sbml"] for e in doc.get("parameters") or [] if isinstance(e, dict) and e.get("per") == "kinase"
            and e.get("id") not in PARAMETER_GROUPS and isinstance(e.get("sbml"), str)}


def _declared(entries, where: str) -> dict:
    """The groups a file declares beyond the eight: group -> {"value": float, "prior": dict} (start value and prior).
    The prior's keys and values are checked by the fit (``fit.priors.with_declared``; this layer does not import the
    fitting stack)."""
    out = {}
    for n, e in enumerate(entries or [], start=1):
        gid = e.get("id")
        if gid in PARAMETER_GROUPS:
            if "prior" in e:
                raise MechanismError(f"{where}: [[parameters]] #{n} ({gid}): prior is for a file's own groups; the "
                                     f"prior of {gid} comes from the run (priors file)")
            continue  # its start value: _starts
        what = f"[[parameters]] #{n} ({gid})"
        value, prior, estimate = e.get("value"), e.get("prior"), e.get("estimate", True)
        if not isinstance(estimate, bool):
            raise MechanismError(f"{where}: {what}: estimate must be true or false, got {estimate!r}")
        source = value if isinstance(value, str) else None
        if source is not None and source not in VALUE_SOURCES:
            raise MechanismError(f"{where}: {what}: value must be a number > 0 or one of {list(VALUE_SOURCES)}, got "
                                 f"{value!r}")
        if source is None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0):
            raise MechanismError(f"{where}: {what}: a file's own group needs value = <its start value, > 0> (or one "
                                 f"of {list(VALUE_SOURCES)}), got {value!r}")
        if estimate and (not isinstance(prior, dict) or not prior.get("family") or not prior.get("source")):
            raise MechanismError(f"{where}: {what}: a file's own group needs prior = {{ family = ..., center = ..., "
                                 f"width = ..., source = \"...\" }} (a priors file's [group] entry), got {prior!r}; "
                                 "a group with estimate = false needs none")
        if not estimate and prior is not None:
            raise MechanismError(f"{where}: {what}: estimate = false holds the group at its value; it takes no prior")
        # where a value the fit does not estimate comes from (owner decision Q7: no default label)
        from phoskintime.networkmodel.model.provenance import ProvenanceError, entry as _entry

        vs = e.get("value_source")
        if source is not None and vs is not None:
            raise MechanismError(f"{where}: {what}: value = {source!r} has its provenance (from_tool); it takes no "
                                 "value_source")
        if not estimate and source is None and vs is None:
            raise MechanismError(f"{where}: {what}: estimate = false holds the group at value = {value!r}; say where "
                                 "it comes from: value_source = { label = \"literature\", reference = \"doi:...\" } "
                                 "(or estimate, placeholder, from_run, from_tool)")
        try:
            value_source = None if vs is None else _entry(vs, f"{where}: {what}: value_source")
        except ProvenanceError as err:
            raise MechanismError(str(err)) from None
        out[gid] = {"value": None if source else float(value), "source": source, "estimate": estimate,
                    "prior": dict(prior) if prior else None, "value_source": value_source}
    return out


def _starts(entries, where: str) -> dict:
    """The start values a file gives the eight groups: group -> {"value": float | None, "source": str | None}.

    ``value`` is a number > 0 or one of ``START_SOURCES`` ("kinopt_beta_or_one" only for a per = "kinase" group); an
    entry without ``value`` takes the start of the shipped file of the family (``start_values_of``).
    """
    out = {}
    for n, e in enumerate(entries or [], start=1):
        gid = e.get("id")
        if gid not in PARAMETER_GROUPS or "value" not in e:
            continue
        value, what = e["value"], f"{where}: [[parameters]] #{n} ({gid})"
        if isinstance(value, str):
            if value not in START_SOURCES:
                raise MechanismError(f"{what}: value must be a number > 0 or one of {list(START_SOURCES)}, got "
                                     f"{value!r}")
            if value == "kinopt_beta_or_one" and e.get("per") != "kinase":
                raise MechanismError(f"{what}: value = \"kinopt_beta_or_one\" is a kinase's start (per = \"kinase\"), "
                                     f"got per = {e.get('per')!r}")
            out[gid] = {"value": None, "source": value}
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            raise MechanismError(f"{what}: value must be a number > 0 or one of {list(START_SOURCES)}, got {value!r}")
        else:
            out[gid] = {"value": float(value), "source": None}
    return out


def start_values_of(mech: Mechanism) -> dict:
    """The start value of each of the eight groups the model has (``parameter_groups_of``): the file's ``value``, or,
    for an entry without one, that of the shipped file of the family (``models/<family>.toml``, which gives every
    group a value).

    Returns:
        dict: group -> {"value": float | None, "source": str | None}.

    Raises:
        MechanismError: A group without a value, and no shipped file of the family to take it from (a family of the
            file's own: give every group a ``value``).
    """
    own = dict(getattr(mech, "starts", None) or {})
    need = [g.id for g in parameter_groups_of(mech) if g.id in PARAMETER_GROUPS and g.id not in own]
    if need:
        if mech.family not in MODEL_CODES:
            raise MechanismError(f"{mech.path}: [[parameters]] {need} have no value, and the family {mech.family!r} "
                                 f"has no shipped file to take a start from ({sorted(MODEL_CODES)}); give each a "
                                 "value = <start, > 0> (or one of the start sources)")
        shipped = load(MODELS_DIR / f"{mech.family}.toml")
        for gid in need:
            if gid not in shipped.starts:
                raise MechanismError(f"{shipped.path}: the shipped file gives {gid} no value")
            own[gid] = dict(shipped.starts[gid])
    return own


def parameter_groups_of(mech: Mechanism) -> list:
    """The parameter groups (parameter_table.Group) of a mechanism: its own, or its family's built-in file's."""
    if mech.groups:
        return list(mech.groups)
    return list(_shipped_of(mech).groups)


#: SBML name of the opt-in fitted mRNA start group (per protein): R(0) of a gene without an mRNA point at t0 (N18)
RSTART_SBML = "Rstart"


def unused_groups(mech: Mechanism) -> list[str]:
    """The parameter groups (θ ids) that no rate law and no assignment of the file reads (``{<sbml name>}``): they
    have no effect on the model, and the fit holds them at their start values (``fit.problem``; T3's tf_scale, whose
    synth does not read the q of v0.7.1's).

    The shipped files read all eight groups.
    """
    import re

    read = set()
    texts = [r.rate for r in mech.reactions] + [a.formula for a in (mech.assignments or ())]
    texts += [a.delay[0] for a in (mech.assignments or ()) if getattr(a, "delay", ())]  # T2.3: a delay's mean
    templates = getattr(mech.forms, "templates", None)
    texts += templates.texts() if templates is not None else []  # model.templates: transport and complex rates
    spec = getattr(mech.forms, "spec", None)  # the generator's [[crosstalk]] rates (model.form_table)
    texts += [c.rate for c in (getattr(spec, "crosstalk", None) or ()) if c.rate]
    for text in texts:
        read |= _reads(text)  # {D_state} / {D_form}: D + the Dp of the modified sites (exchange.sbml.make_plan)
        # a dotted placeholder reads the group after the dot: {tf.Kd} is the TF's Kd (model.assignments)
        read.update(m.group(1) for m in re.finditer(r"\{[A-Za-z_][A-Za-z0-9_]*\.([A-Za-z_][A-Za-z0-9_]*)\}", text))
    observed = {g for o in (mech.observables or ()) for g in (getattr(o, "scale", ""), getattr(o, "offset", "")) if g}
    read.add(RSTART_SBML)  # the fitted mRNA start: read by the per-layer initial assignments (exchange.sbml; N18)
    # a group tagged basal_inflow is read by the site inflow S of exchange.sbml.make_plan, not by a formula (N32)
    return [g.id for g in parameter_groups_of(mech) if g.sbml not in read and g.id not in observed
            and BASAL_TAG not in g.tags]


def _shipped_of(mech: Mechanism) -> Mechanism:
    """The shipped file of a mechanism's family label (a file without [[parameters]] takes its rules and table)."""
    if mech.family not in MODEL_CODES:
        raise MechanismError(f"{mech.path}: no [[parameters]], and the family label {mech.family!r} is none of the "
                             f"shipped files' ({sorted(MODEL_CODES)}); declare [[parameters]] in the file")
    return load(MODELS_DIR / f"{mech.family}.toml")


def bound_rules_of(mech: Mechanism, *, log=None) -> dict:
    """The bound rules of a mechanism: its own, or (a file without [[parameters]]) the built-in file of its family's.

    Raises:
        MechanismError: When neither has rules.
    """
    if mech.bounds:
        return dict(mech.bounds)
    own = _shipped_of(mech)
    if not own.bounds:
        raise MechanismError(f"{own.path}: the built-in file of {mech.family!r} has no [[parameters]]")
    if log is not None:
        log.info("[Bounds] %s has no [[parameters]]: the bound rules of the built-in %s file are used (%s).",
                 mech.path, mech.family, own.path)
    return dict(own.bounds)


def builtin(model_code: int) -> Mechanism:
    """PhosKinTime's own mechanism of a model code (``models/<family>.toml``)."""
    for family, code in MODEL_CODES.items():
        if code == int(model_code):
            return load(MODELS_DIR / f"{family}.toml")
    raise MechanismError(f"unknown model code {model_code}; supported {sorted(MODEL_CODES.values())}")


def resolve_file(value, config_path=None, *, what: str = "file") -> str:
    """A configured file as an absolute path, looked up like ``resolve_path`` (raises MechanismError naming ``what``)."""
    if not value:
        return ""
    p = Path(value)
    cands = [p] if p.is_absolute() else ([Path(config_path).resolve().parent / p] if config_path else []) + \
        [Path.cwd() / p, MODELS_DIR.parent / p]
    for c in cands:
        if c.is_file():
            return str(c.resolve())
    raise MechanismError(f"{what} {value!r} not found (looked in: {', '.join(map(str, cands))})")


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
    ``model_code``. A file named in the config sets the run's family itself (``config_loader``), so this refuses only a
    file with another shipped family label than the run's, given on the command line (``--mechanism``).

    Raises:
        MechanismError: On an invalid file or a family that is not the run's model.
    """
    if not path:
        return builtin(model_code)
    mech = load(path)
    if mech.model_code is not None and mech.model_code != int(model_code):
        raise MechanismError(f"{path}: family {mech.family!r} (model code {mech.model_code}) is not the run's model "
                             f"(model code {model_code}); name the file in the config ([networkmodel] mechanism: the "
                             f"file is then the model) or set [networkmodel.models] default_model = {mech.family!r}")
    return mech


def convert(src, dst=None, *, overwrite: bool = False) -> Path:
    """Rewrite a ``phoskintime-mechanism/1`` file as ``phoskintime-mechanism/2`` (``phoskintime mechanism convert``).

    The text is edited, so comments and layout stay: the format line becomes format 2, a ``[forms]`` section is added
    before ``[ptm]`` (the form set of the file's ``family``: distributive and saturation -> singletons, sequential ->
    prefixes, combinatorial -> subsets) and, when the file has no ``[[parameters]]``, the entries of the shipped file
    of its family are appended (the bounds and the parameter table v0.7.1 used for it). The result is loaded, so a
    converted file is a valid one.

    Args:
        src: The format-1 file.
        dst: Where to write (default: ``src`` itself; then ``overwrite`` must be true).
        overwrite: Replace an existing ``dst``.

    Returns:
        Path: The written file.

    Raises:
        MechanismError: If ``src`` is not a format-1 file, its family is unknown, or ``dst`` exists.
    """
    from phoskintime.networkmodel.model.forms import OF_FAMILY

    src = Path(src)
    dst = Path(dst) if dst is not None else src
    text = src.read_text(encoding="utf-8")
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise MechanismError(f"{src}: not valid TOML ({e})") from None
    if doc.get("format") != FORMAT_1:
        raise MechanismError(f"{src}: format is {doc.get('format')!r}, not {FORMAT_1!r}; nothing to convert")
    family = (doc.get("mechanism") or {}).get("family")
    if family not in OF_FAMILY:
        raise MechanismError(f"{src}: [mechanism] family {family!r} is none of {sorted(OF_FAMILY)}")
    if dst.exists() and not overwrite:
        raise MechanismError(f"{dst} exists; pass overwrite=True (--overwrite) to replace it")
    lines = text.splitlines(keepends=True)
    out, done_format, done_forms = [], False, False
    for line in lines:
        bare = line.strip()
        if not done_format and bare.replace(" ", "") == f'format="{FORMAT_1}"':
            out.append(f'format = "{FORMAT}"\n')
            done_format = True
            continue
        if not done_forms and bare == "[ptm]":
            out.append(f'[forms]\nsets = "{OF_FAMILY[family]}"\n\n')
            done_forms = True
        out.append(line.replace(f"(format {FORMAT_1})", f"(format {FORMAT})"))
    if not (done_format and done_forms):
        raise MechanismError(f"{src}: no 'format = \"{FORMAT_1}\"' line or no [ptm] table to convert")
    new = "".join(out)
    if not doc.get("parameters"):
        shipped = (MODELS_DIR / f"{family}.toml").read_text(encoding="utf-8")
        at = shipped.find("\n[[parameters]]\n")
        if at < 0:
            raise MechanismError(f"the shipped {family} file has no [[parameters]]")
        head = shipped.rfind("\n# ---- parameter bounds", 0, at)
        new = new.rstrip("\n") + "\n\n" + (f"# [[parameters]] of the shipped {family}.toml (added by the converter)."
                                           + shipped[head if head >= 0 else at:]).lstrip("\n")
    tmp = dst.with_name(dst.name + ".converting")
    tmp.write_text(new, encoding="utf-8")
    try:
        load(tmp)
    except MechanismError as e:
        tmp.unlink()
        raise MechanismError(f"{src}: the converted file does not load: {e}") from None
    tmp.replace(dst)
    return dst
