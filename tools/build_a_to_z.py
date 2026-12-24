#!/usr/bin/env python3
"""Write the A-Z index of the documentation (docs/Documentation/a_to_z.md) from the code and the documentation pages.

The index lists, alphabetically, every

- concept (the glossary's words and the model concepts in ``CONCEPTS`` below),
- config key of the ``[networkmodel]`` table (the options registry ``phoskintime.networkmodel.run.options.OPTIONS``
  and the keys the config loader reads directly, ``phoskintime.config_loader._NETWORKMODEL_TOP_LEVEL_KEYS``),
- mechanism-file key: the top-level tables of a mechanism file (``model.mechanism._TOP``) and the keys each table
  accepts (the loader's own key sets, ``MECHANISM_TABLES`` below),
- command of the command line (``phoskintime.config.cli.app``, hidden commands left out), and
- table of the run bundle (the newest contract, ``phoskintime/common/bundle/contract/<version>/tables.json``),

each with one line and a link to the section of the documentation that describes it. The key lists come from the
code, so a new key appears here when the page is rebuilt; the line and the link come from the documentation's own
tables (the row whose first cell names the key), or from ``DESCRIPTIONS`` where no table row describes the key.
tests/test_a_to_z.py fails when the page is not current or a key of the code is missing from it.

    pixi run python tools/build_a_to_z.py           # write the page
    pixi run python tools/build_a_to_z.py --check   # exit 1 if the page is not current
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGE = DOCS / "Documentation" / "a_to_z.md"
CONTRACTS = ROOT / "phoskintime" / "common" / "bundle" / "contract"

MECH_PAGE = "Documentation/mechanisms.md"
#: the pages searched for a config key's table row, in this order
CONFIG_PAGES = ("Documentation/configuration.md", "Documentation/global/options_v0_7.md",
                "Documentation/external_tools.md", "Documentation/global/README.md", "Documentation/bundle.md")
#: sections whose tables are about something else than what a key means
CONFIG_SKIP = ("How relative paths are resolved",)


# ---------------------------------------------------------------------------------------------------------------
# The documentation pages: headings (with the anchors the site gives them) and table rows
# ---------------------------------------------------------------------------------------------------------------

def slugify(text: str) -> str:
    """The anchor of a heading, as Python-Markdown's ``toc`` extension makes it (the site's anchors)."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # a link: its text
    text = text.replace("`", "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


@dataclass(frozen=True)
class Section:
    """One heading of a page and the table rows below it (up to the next heading)."""

    page: str  # relative to docs/
    level: int
    title: str
    anchor: str
    rows: tuple  # (first cell, last cell) of each table row (header rows left out)
    text: str = ""  # the section's text, code blocks included


_PAGES: dict = {}


def sections(page: str) -> list:
    """The sections of a page, in order; code blocks are skipped (a ``#`` there is not a heading)."""
    if page in _PAGES:
        return _PAGES[page]
    out, seen, fence = [], {}, None
    level, title, anchor, rows, text = 1, page, "", [], []
    lines = (DOCS / page).read_text(encoding="utf-8").splitlines()
    separator = re.compile(r"^\|[\s:|-]+\|?\s*$")
    for i, line in enumerate(lines):
        m = re.match(r"^\s*(```+|~~~+)", line)
        if m:
            fence = None if fence and m.group(1).startswith(fence) else (fence or m.group(1))
        if fence or m:
            text.append(line)
            continue
        h = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if h:
            out.append(Section(page, level, title, anchor, tuple(rows), "\n".join(text)))
            level, title, rows, text = len(h.group(1)), h.group(2).strip(), [], []
            base = slugify(title)
            n = seen.get(base, 0)
            seen[base] = n + 1
            anchor = base if n == 0 else f"{base}_{n}"
            continue
        text.append(line)
        header = i + 1 < len(lines) and separator.match(lines[i + 1])
        if line.startswith("|") and not separator.match(line) and not header:
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
            if len(cells) >= 2:
                rows.append((cells[0], cells[-1]))
    out.append(Section(page, level, title, anchor, tuple(rows), "\n".join(text)))
    _PAGES[page] = out
    return out


def find_section(page: str, contains: str) -> Section:
    """The first section of a page whose heading contains the text (a ``KeyError`` names what is missing)."""
    for s in sections(page):
        if contains in s.title:
            return s
    raise KeyError(f"{page}: no heading contains {contains!r}")


def subtree(page: str, top: Section) -> list:
    """A section and its subsections (the headings below it of a deeper level, up to the next of its level)."""
    secs = sections(page)
    i = secs.index(top)
    out = [top]
    for s in secs[i + 1:]:
        if s.level <= top.level:
            break
        out.append(s)
    return out


def _names(cell: str) -> list:
    """The code spans of a table cell, e.g. ``['move', 'ptm']`` for '`move`, `ptm`'."""
    return re.findall(r"`([^`]+)`", cell)


def find_row(secs, key: str, *, prefix: bool = False):
    """The (section, description) of the first row whose first cell names the key (or starts with it)."""
    for s in secs:
        for first, last in s.rows:
            names = _names(first)
            if key in names or (prefix and any(n == key or n.startswith(key + " ") for n in names)):
                return s, last
    return None


def find_mention(secs, key: str):
    """The first section whose text names the key: `key` (or `[table] key`), ``key =`` in a TOML example or
    ``{ key = ...}``."""
    k = re.escape(key)
    pattern = re.compile(rf"`([^`\n]*[\s\]])?{k}`|`{k} =|^\s*#?\s*{k}\s*=|[{{,]\s*{k}\s*=", re.M)
    for s in secs:
        if pattern.search(s.text):
            return s
    return None


def link(s: Section) -> str:
    """A link from the A-Z page to a section."""
    rel = Path("../" + s.page).as_posix() if not s.page.startswith("Documentation/") else s.page[len("Documentation/"):]
    if s.page == "Documentation/a_to_z.md":
        rel = ""
    return rel + (f"#{s.anchor}" if s.anchor and s.level > 1 else "")


def where(s: Section) -> str:
    """The text of a link: the page's title and the section's heading."""
    page_title = _plain(sections(s.page)[1].title if len(sections(s.page)) > 1 else s.page)
    head = _plain(s.title)
    return page_title if s.level <= 1 or head == page_title else f"{page_title}: {head}"


def _plain(text: str) -> str:
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text).strip()


def one_line(text: str, limit: int = 200) -> str:
    """The first sentence of a description, without links, on one line (cut at a word with … beyond ``limit``)."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text.replace("\\|", "|"))
    text = " ".join(text.split())
    # the first sentence: ". " and an upper-case letter, outside code spans and parentheses
    end, code, depth = len(text), False, 0
    for i, ch in enumerate(text):
        if ch == "`":
            code = not code
        elif not code and ch in "([":
            depth += 1
        elif not code and ch in ")]":
            depth = max(0, depth - 1)
        elif not code and not depth and ch == "." and text[i + 1:i + 2] == " " and text[i + 2:i + 3].isupper():
            end = i + 1
            break
    line = text[:end].strip()
    if len(line) > limit:
        cut = line[:limit].rsplit(" ", 1)[0]
        if cut.count("`") % 2:
            cut = cut[:cut.rfind("`")].rstrip()
        line = cut.rstrip(",;:( ") + " …"
    return line


# ---------------------------------------------------------------------------------------------------------------
# What the index lists
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Example:
    """An entry's example, and what the tests run it through (``tests/test_a_to_z.py``)."""

    text: str  # what the page shows: a TOML line or snippet, a command line, a Python expression
    test: str  # "config" | "mechanism" | "command" | "bundle"
    source: str = ""  # mechanism: the model file (relative to the repository) or the docs block it comes from
    fragment: str = ""  # mechanism: the TOML fragment the tests merge into a model file and load ("" for a file)
    files: tuple = ()  # mechanism: (name, text) of files the fragment reads (an edge set's CSV)


@dataclass(frozen=True)
class Entry:
    term: str  # as shown (Markdown)
    key: str  # the name the entry is sorted by
    kind: str
    text: str
    link: str
    where: str
    example: Example | None = None


#: model concepts (beside the glossary's words): term, one line, page, a text its heading contains
CONCEPTS = (
    ("assignment", "a derived quantity (S, Ptotal, TFinput, q, synth or a file's own) written as an SBML "
     "assignment rule", MECH_PAGE, "Derived quantities"),
    ("bound rule", "a parameter bound as an expression (constant, data-derived or coupled to another bound)",
     MECH_PAGE, "Parameter bounds (`[[parameters]]`)"),
    ("bundle contract", "the versioned schema of a run bundle: its manifest, tables, arrays and rules",
     "Documentation/bundle.md", "Rules and versioning"),
    ("complex (kinase-substrate)", "a kinase bound to its substrate site, formed and resolved by mass action",
     MECH_PAGE, "Kinase–substrate complexes"),
    ("compartment", "a place a protein's forms can be in, with a size; the first is home", MECH_PAGE,
     "Compartments and transport"),
    ("condition (experimental)", "one setting of the experiment: its kinase drive, removed edges, initial amounts "
     "and perturbations", "Documentation/metrics.md", "Several conditions"),
    ("conservation law", "a total (kinase, substrate) that stays constant without synthesis and decay", MECH_PAGE,
     "Conservation laws"),
    ("crosstalk", "a site's move that requires (priming) or forbids other sites' states", MECH_PAGE,
     "Crosstalk (`[[crosstalk]]`)"),
    ("design file", "a declared experiment plan scored by its Fisher information; it may take several conditions",
     MECH_PAGE, "Experiment design from a design file"),
    ("edge set", "a named, weighted set of edges (input, kinase or protein to kinase, protein or site)", MECH_PAGE,
     "Edge sets (`[[edges]]`)"),
    ("declared species", "a species of the mechanism file's own (`[[species]]`): a drug, a ligand, one state per "
     "model", MECH_PAGE, "Declared species"),
    ("extra block (state vector)", "the states after the protein blocks: compartment copies, free kinases, "
     "complexes and declared species", MECH_PAGE, "The extra block of the state vector"),
    ("fold-change floor", "the floor of every model fold change (`fc_floor`)", "Documentation/configuration.md",
     "Objective"),
    ("form", "one state of a protein: a set of modified sites (with their PTM states)", MECH_PAGE,
     "Generated forms"),
    ("form table", "a protein's forms, their codes and the moves between them", MECH_PAGE, "Generated forms"),
    ("formula language", "the SBML Level 3 infix formulas of rate laws, assignments and functions", MECH_PAGE,
     "The formula language"),
    ("gain (of the kinase drive)", "the per-kinase group that scales the drive (`c_k`), or none", MECH_PAGE,
     "The kinase drive's gain"),
    ("generated forms", "forms built from PTM types and site groups instead of a fixed set", MECH_PAGE,
     "Generated forms"),
    ("global input", "one prescribed series for the whole model (`per = \"global\"`), the SBML boundary species "
     "`U_<id>`", MECH_PAGE, "Global inputs"),
    ("input (prescribed)", "a function of time that drives the model and is never observed", MECH_PAGE,
     "Inputs (`[[inputs]]`)"),
    ("kinase drive", "the kinase activity that feeds the site inflow: the data's curve, or a declared input",
     MECH_PAGE, "Inputs (`[[inputs]]`)"),
    ("Dirichlet weights (λ option 4)",
     "each site's kinase shares, or each gene's TF shares (signs kept), fitted on a simplex with a Dirichlet prior",
     MECH_PAGE, "Fitted weights on a simplex"),
    ("layer", "one kind of data the model observes (mRNA, protein, phospho); each is optional", MECH_PAGE,
     "Which layers a model observes"),
    ("mechanism format 2", "`phoskintime-mechanism/2`, the only format the library reads", MECH_PAGE,
     "Format `phoskintime-mechanism/2`"),
    ("model without data", "a mechanism file, a network and parameter values, built into SBML without fitting",
     MECH_PAGE, "A model without data"),
    ("move", "one step between two forms: a site modified or demodified", MECH_PAGE,
     "Reactions per form and per move"),
    ("named parameters", "θ ordered and named by the model's parameter table; a file declares any subset of groups",
     MECH_PAGE, "The parameter table"),
    ("noise model", "a layer's noise distribution on a transformation (PEtab's `noiseDistribution`, "
     "`observableTransformation`)", MECH_PAGE, "Noise models"),
    ("normalisation (of an observable)", "fold change, relative, absolute or none, with an optional scale and "
     "offset", MECH_PAGE, "Normalisation, scale and offset"),
    ("observable", "what a data layer measures, as a formula over the states", MECH_PAGE,
     "Observables (`[[observables]]`)"),
    ("parameter group", "one named block of θ (per protein, kinase, site or global)", MECH_PAGE,
     "The parameter table"),
    ("parameter table", "a model's parameter groups in θ order, with scope, SBML id, unit, tags and bounds",
     MECH_PAGE, "The parameter table"),
    ("parameterisation", "how a group's θ maps to its physical value (log, softplus, logit)", MECH_PAGE,
     "A group's own parameterisation"),
    ("provenance label", "where a parameter's value came from: fitted, from_tool, from_run, literature, estimate, "
     "placeholder, prior_draw or derived", MECH_PAGE, "Where a value comes from"),
    ("PTM type", "a modification with its states and moves (`[ptm.<type>]`)", MECH_PAGE, "PTM types"),
    ("run folder", "the folder a run writes: its settings, model, fit, analyses and bundle",
     "result_directory_contract.md", None),
    ("site group", "sites of a protein that share a PTM type and an order", MECH_PAGE,
     "Site groups and their orders"),
    ("skeleton preset", "the mRNA → protein reactions taken from `models/skeletons/<name>.toml`", MECH_PAGE,
     "Skeleton presets"),
    ("State column (MS input)", "a state pattern of a site (`me2`, `S_15:modified+T_18:modified`); empty is the "
     "marginal", MECH_PAGE, "Observing a state"),
    ("transport", "per protein, a copy of its forms in another compartment, with import and export rates",
     MECH_PAGE, "Compartments and transport"),
    ("weight adapter", "gives each built-in edge set's β and its provenance from the KinOpt and TFOpt workbooks",
     MECH_PAGE, "Where the built-in weights come from"),
)

def mechanism_tables() -> dict:
    """``{table: (shown as, headings of its sections, keys)}`` for every top-level key of a mechanism file and the
    sub-tables with keys of their own.

    The keys are the loader's own sets (``None``: a scalar key, ``format``). A key links to the first of the
    table's sections (and their subsections) that has a table row for it, else the first that names it, else the
    table's first section."""
    from phoskintime.networkmodel.model import (assignments, bound_select, edges, formula, inputs, mechanism,
                                                 observables, templates)
    m = mechanism
    fmt = "Format `phoskintime-mechanism/2`"
    return {
        "format": ("format", (fmt,), None),
        "mechanism": ("[mechanism]", (fmt,), m._MECH),
        "forms": ("[forms]", (fmt, "Generated forms"), m._FORMS),
        "ptm": ("[ptm]", (fmt, "PTM types"), m._PTM),
        "ptm.<type>": ("[ptm.<type>]", ("PTM types (`[ptm.<type>]`)",), m._PTM_TYPE),
        "reactions": ("[[reactions]]", ("`[[reactions]]` keys", "Reactions per form and per move"), m._REACTION),
        "parameters": ("[[parameters]]", ("Parameter bounds (`[[parameters]]`)", "The parameter table"),
                       m._PARAMETER),
        "inputs": ("[[inputs]]", ("Inputs (`[[inputs]]`)",), inputs._KEYS),
        "observables": ("[[observables]]", ("Observables (`[[observables]]`)", "Compartments and transport"),
                        observables._KEYS),
        "observables.states": ("[[observables.states]]", ("A State with no mass at its reference",),
                               observables._STATE_KEYS),
        "assignments": ("[[assignments]]", ("Derived quantities (`[[assignments]]`)",), assignments._KEYS),
        "bounds": ("[[bounds]]", ("Per-parameter bounds (`[[bounds]]`)",), bound_select._KEYS),
        "bounds.select": ("[[bounds]] select", ("Per-parameter bounds (`[[bounds]]`)",), bound_select._SELECT),
        "functions": ("[[functions]]", ("The formula language",), formula._FUNCTION_KEYS),
        "edges": ("[[edges]]", ("Edge sets (`[[edges]]`)",), edges._KEYS),
        "edges.kappa": ("[[edges]] kappa", ("Fitted weights on a simplex",), edges._KAPPA_KEYS),
        "site_groups": ("[[site_groups]]", ("Site groups and their orders",), m._SITE_GROUP),
        "crosstalk": ("[[crosstalk]]", ("Crosstalk (`[[crosstalk]]`)",), m._CROSSTALK),
        "skeleton": ("[skeleton]", ("Skeleton presets (`skeleton`)",), m._SKELETON),
        "compartments": ("[[compartments]]", ("Compartments and transport",), templates._COMPARTMENT),
        "protein_total": ("[protein_total]", ("Compartments and transport",), templates._PROTEIN_TOTAL),
        "transport": ("[[transport]]", ("Compartments and transport",), templates._TRANSPORT),
        "complexes": ("[[complexes]]", ("Kinase–substrate complexes",), templates._COMPLEX),
        "species": ("[[species]]", ("Declared species",), templates._SPECIES),
    }


_DOC = "a description, for the records"
#: one line per table, and per key that no table row of the documentation describes (or describes for another
#: table): (table, key) -> text. These take precedence over a row.
DESCRIPTIONS = {
    ("table", "format"): "the file's format, `phoskintime-mechanism/2`",
    ("table", "mechanism"): "the model's name, its family label and a description",
    ("table", "forms"): "which forms a protein can be in (`sets`) and the size caps of generated forms",
    ("table", "ptm"): "the modification and the reaction kinds of its forward and reverse steps",
    ("table", "ptm.<type>"): "a PTM type of generated forms: its states and its moves",
    ("table", "reactions"): "the reactions of one protein, repeated over the scope `per`",
    ("table", "parameters"): "the parameter groups of θ, in order, with scope, SBML id, unit, bounds and prior",
    ("table", "inputs"): "prescribed series: the kinase drive or a global input",
    ("table", "observables"): "what each data layer measures, its normalisation and its noise model",
    ("table", "assignments"): "derived quantities, written as SBML assignment rules",
    ("table", "bounds"): "per-parameter bounds and fixed values over the bound rules",
    ("table", "bounds.select"): "which parameters of the group a `[[bounds]]` entry selects (keys AND-ed)",
    ("table", "functions"): "named functions of the file, usable in its formulas",
    ("table", "edges"): "named, weighted edge sets, inline or from a CSV",
    ("table", "edges.kappa"): "the Dirichlet concentration κ of fitted weights (`weights = \"dirichlet\"`)",
    ("table", "site_groups"): "generated forms: sites of a PTM type with an order and an initial rule",
    ("table", "crosstalk"): "conditions on other sites' states for a move, and a move's own rate",
    ("table", "skeleton"): "the mRNA → protein reactions from a preset (`skeleton = \"<name>\"` or the table)",
    ("table", "compartments"): "compartments with sizes; the first is home",
    ("table", "transport"): "per protein, a copy of its forms in another compartment with import and export",
    ("table", "complexes"): "kinase-substrate complexes by mass action for an edge set",
    ("table", "species"): "a species of the file's own (a drug, a ligand), one state per model",
    ("mechanism", "doc"): _DOC,
    ("mechanism", "family"): "a label for the records (the model code of a shipped family, the SBML model id); "
                             "default: the name",
    ("mechanism", "initial_condition_policy"): "optional: the start the file's formulas need (per_layer, data or "
                                               "steady_state_all), used when the run leaves the policy at its default",
    ("mechanism", "name"): "the mechanism's name",
    ("forms", "doc"): _DOC,
    ("forms", "max_forms_per_protein"): "generated forms: at most this many forms per protein (default 4096)",
    ("forms", "max_states"): "generated forms: at most this many states per model (default 100000)",
    ("forms", "sets"): "the shipped form sets: `singletons`, `prefixes` or `subsets` (excludes `[[site_groups]]`)",
    ("ptm", "demodification"): "the reaction kind of the reverse step (the down moves)",
    ("ptm", "modification"): "the reaction kind of the forward step (the up moves)",
    ("ptm", "name"): "the modification's name",
    ("ptm.<type>", "doc"): _DOC,
    ("ptm.<type>", "moves"): "`star` (default: the unmodified state ↔ each other state) or `chain`",
    ("ptm.<type>", "states"): "the states of a site, the first one unmodified",
    ("parameters", "bounds"): "the group's lower and upper bound, as bound-rule expressions",
    ("parameters", "bounds_without_data"): "the bounds used when the model is built without data",
    ("parameters", "doc"): _DOC,
    ("parameters", "estimate"): "`false`: the group is a model constant, not in θ and without a prior",
    ("parameters", "id"): "the group's id: one of the eight preset groups (`A_i` … `Dp_i`) or the file's own",
    ("parameters", "initial"): "per protein: the group is computed at t0 by this formula (an SBML initial "
                               "assignment), not estimated",
    ("parameters", "prior"): "a file's own group: its prior, in the schema of a priors file's entry",
    ("parameters", "value"): "a file's own group: its start value, or `\"kinopt_beta\"` (from the KinOpt workbook)",
    ("parameters", "value_source"): "a held number's provenance label with its fields",
    ("parameters", "where"): "`kinase` or `tf`: values only for the network's kinases (and their sites) or TFs",
    ("inputs", "bundle"): "`ptmcurve`: the bundle folder, relative to the mechanism file",
    ("inputs", "condition"): "`ptmcurve`: the bundle's condition the curves come from",
    ("inputs", "doc"): _DOC,
    ("inputs", "draw"): "`ptmcurve`: a posterior sample (samples.csv) instead of the mean curve",
    ("inputs", "extrapolate"): "`pchip`: the value after the last knot, `hold` or `baseline`",
    ("inputs", "gain"): "the kinase drive's gain: a per-kinase group of the file, or `\"none\"`; default the group "
                        "tagged `kinase_gain`",
    ("inputs", "grid"): "`expr`: the times (minutes) at which the input is recorded",
    ("inputs", "tfs"): "`tf_drive`: the TFs without data it drives; default a table's keys, else every TF without "
                       "data",
    ("inputs", "id"): "`kinase_drive`, `tf_drive`, or a global input's own id",
    ("inputs", "kind"): "`data`, `expr`, `table`, `pchip`, `kinopt_activity`, `smoothing_spline` or `ptmcurve` (global "
                        "inputs: `expr`, `table`, `pchip`)",
    ("inputs", "kinases"): "the kinases the drive covers; the others read their protein data",
    ("inputs", "knots"): "`table`, `pchip`: the knot times",
    ("inputs", "lam"): "`smoothing_spline`: the smoothing λ (minutes³); default chosen by cross-validation",
    ("inputs", "per"): "`kinase` (the kinase drive), `tf` (the TF drive) or `global` (one series for the model)",
    ("inputs", "series"): "`ptmcurve`: the site_id of each kinase's series in the bundle",
    ("inputs", "source"): "where the values come from (a provenance word, e.g. `user`)",
    ("inputs", "value"): "`expr`: an expression in `t` (minutes)",
    ("inputs", "values"): "`table`, `pchip`: the values at the knots, one list or a table per kinase",
    ("table", "observables.states"): "phospho: the MS rows of one State with another reference than the layer's",
    ("observables", "states"): "phospho: per State, another reference (`[[observables.states]]`)",
    ("observables", "sheet"): "study folders: the data.xlsx sheet that feeds the layer (default: the layer's name)",
    ("observables", "bundle"): "study folders: the ptmcurve bundle that feeds the layer (its raw observations)",
    ("observables", "where"): "study folders: the rows of the sheet or bundle that feed the layer "
                              "(`{ ptm = \"phospho\" }`)",
    ("observables.states", "doc"): _DOC,
    ("observables.states", "state"): "the State as the MS input writes it (`me2`, `K_4:me2`)",
    ("observables.states", "normalise"): "`relative`, `absolute` or `none` (not the layer's fold change)",
    ("observables.states", "reference"): "`relative`: the value of another layer at the same time (`sum(forms)` "
                                         "or `R`)",
    ("observables", "baseline"): "`fold_change`: the layer's own baseline time in place of the run's",
    ("observables", "compartment"): "observe one compartment only; default the sum over every compartment",
    ("observables", "doc"): _DOC,
    ("observables", "layer"): "the data layer: `mrna`, `protein` or `phospho`",
    ("observables", "noise"): "`likelihood`: the noise distribution, `normal` or `laplace`",
    ("observables", "normalise"): "`fold_change` (default), `relative`, `absolute` or `none`",
    ("observables", "offset"): "a parameter group of the file added to the observable (`scale · h + offset`)",
    ("observables", "per"): "the layer's entity (`protein` for mRNA and protein, `site` for phospho); checked",
    ("observables", "reference"): "`relative`: what the value is divided by (`sum(forms)` or `R`)",
    ("observables", "scale"): "a parameter group of the file that multiplies the observable",
    ("observables", "transformation"): "`likelihood`: the scale of the noise, `lin`, `log` or `log10`",
    ("observables", "value"): "what the layer measures: `R`, `sum(forms)`, `sum(forms_with_site)` or "
                              "`sum(forms where site == <state>)`",
    ("assignments", "doc"): _DOC,
    ("assignments", "export"): "`true`: the run's post-run tables write the assignment (v0.7.1's S and synth)",
    ("assignments", "formula"): "SBML infix with `{placeholders}`, `sum(set, term)` / `prod(...)` over edge sets",
    ("assignments", "id"): "the assignment's id (`K`, `S`, `Ptotal`, `TFinput`, `q`, `synth` or a new one), read "
                           "as `{id}`",
    ("assignments", "per"): "`protein`, `site`, `kinase` or `global`",
    ("assignments", "unit"): "the assignment's unit, for the records",
    ("assignments", "where"): "`kinase` or `tf`: only for the proteins that are kinases (TFs) of the network",
    ("assignments", "delay"): "`{ mean, stages }`: the formula delayed by a chain of first-order stages (the linear "
                              "chain trick), mean delay `mean` in min",
    ("bounds", "fix"): "hold the parameter at this value (> 0): not estimated, no prior term",
    ("bounds", "id"): "one parameter: its SBML id or its name (`B_i[TP53]`)",
    ("bounds", "lower"): "the lower bound: a number or a bound-rule expression; one side may be inherited",
    ("bounds", "reason"): "why the entry changes the box (required)",
    ("bounds", "select"): "which parameters of the group: `protein`, `site`, `kinase`, `id`, `id_regex`, `tag`, "
                          "`edge`",
    ("bounds", "symbol"): "the group: its SBML name (`E`) or its id (`E_i`)",
    ("bounds", "upper"): "the upper bound: a number or a bound-rule expression; one side may be inherited",
    ("bounds.select", "edge"): "site parameters whose site has an edge from these kinases (`{ kinase = ... }`)",
    ("functions", "args"): "the names of the function's arguments",
    ("functions", "doc"): _DOC,
    ("functions", "formula"): "the body: reads only its arguments, may call the built-in functions and those above it",
    ("functions", "id"): "the function's name, called in formulas",
    ("edges", "doc"): _DOC,
    ("edges", "edges"): "inline edges: `{ source, target, weight }` (a site target: `protein`, `site`)",
    ("edges", "file"): "a CSV of the edges instead (relative to the mechanism file)",
    ("edges", "floor"): "`dirichlet`: the floor of the centre shares",
    ("edges", "id"): "the set's name, read as `sum(<id>, ...)`; `site_kinases` redeclares the built-in set",
    ("edges", "kappa"): "`dirichlet`: the concentration κ, with its start, bounds and prior",
    ("edges", "provenance"): "where the weights come from, for the records",
    ("edges", "source"): "the edges' sources: `input`, `kinase` or `protein`",
    ("edges", "target"): "the edges' targets: `kinase`, `protein` or `site`",
    ("edges", "weight_bounds"): "`dirichlet`: the box of each edge's parameter v",
    ("edges", "weights"): "`\"dirichlet\"`: fit each site's kinase shares, or each gene's TF shares, on a simplex "
                          "(λ option 4)",
    ("edges.kappa", "lower"): "the lower bound of κ",
    ("edges.kappa", "prior"): "κ's prior, in the schema of a priors file's entry",
    ("edges.kappa", "start"): "the start value of κ",
    ("edges.kappa", "upper"): "the upper bound of κ",
    ("site_groups", "doc"): _DOC,
    ("site_groups", "id"): "the group's name",
    ("site_groups", "initial"): "the initial rule: `single_site`, `chain` or `independent_product`; default by order, "
                                "none for `independent` (required)",
    ("site_groups", "order"): "which forms exist: `exclusive`, `sequential`, `combinatorial` or `independent`",
    ("site_groups", "proteins"): "limit the group to these proteins",
    ("site_groups", "ptm"): "a PTM type of the file; default binary sites",
    ("site_groups", "residues"): "the group's sites by residue (`[\"K\"]`)",
    ("site_groups", "sites"): "the group's sites by name (`[\"K_4\", \"K_9\"]`)",
    ("crosstalk", "doc"): _DOC,
    ("crosstalk", "forbid"): "no move while these sites are in these states",
    ("crosstalk", "kind"): "the reaction kind whose rate `rate` replaces; default the `[ptm]` (de)modification",
    ("crosstalk", "move"): "the moves the rule selects: `modify` or `demodify`",
    ("crosstalk", "proteins"): "limit the rule to these proteins",
    ("crosstalk", "rate"): "the selected moves' own rate (the move scope's symbols)",
    ("crosstalk", "requires"): "the move exists only in forms where these sites are in these states (priming)",
    ("crosstalk", "site"): "the site whose moves the rule selects",
    ("crosstalk", "to_state"): "only the moves into this state",
    ("skeleton", "doc"): _DOC,
    ("skeleton", "preset"): "the preset's name (`mrna_protein`, `models/skeletons/<name>.toml`)",
    ("skeleton", "without"): "reaction kinds of the preset to leave out",
    ("table", "protein_total"): "which compartments a protein's total (Ptotal, the TF activity) reads; required with "
                                "compartments",
    ("protein_total", "compartment"): "`all` or a compartment id: the forms `Ptotal` and every `sum(forms, ...)` read",
    ("protein_total", "doc"): _DOC,
    ("compartments", "doc"): _DOC,
    ("compartments", "id"): "the compartment's id; the first one declared is home",
    ("compartments", "size"): "the compartment's size",
    ("transport", "doc"): _DOC,
    ("transport", "export"): "the rate of copy → home form (amount per minute)",
    ("transport", "forms"): "which forms are copied: `all`, `unmodified` or `modified`",
    ("transport", "go"): "the reactions' GO term",
    ("transport", "id"): "the transport's name, in the reaction ids `rx_<id>_import_<form>`",
    ("transport", "import"): "the rate of home form → copy (amount per minute)",
    ("transport", "proteins"): "limit the transport to these proteins; default every protein",
    ("transport", "reactions"): "the file's reaction kinds that also act on the copies",
    ("transport", "sbo"): "the reactions' SBO term",
    ("transport", "to"): "the compartment the copies are in (not home)",
    ("complexes", "bind"): "the rate of Kfree + from → complex",
    ("complexes", "catalysis"): "the rate of complex → Kfree + to",
    ("complexes", "doc"): _DOC,
    ("complexes", "edges"): "the kinase → site edge set whose modifications become complexes",
    ("complexes", "enzyme_initial"): "each free kinase's initial amount (a positive number)",
    ("complexes", "go"): "the reactions' GO term",
    ("complexes", "id"): "the entry's name, in the reaction ids `rx_<id>_bind_...`",
    ("complexes", "sbo"): "the reactions' SBO term",
    ("complexes", "unbind"): "the rate of complex → Kfree + from",
    ("species", "compartment"): "the species' compartment (a `[[compartments]]` id); default home",
    ("species", "doc"): _DOC,
    ("species", "id"): "the species' symbol `{<id>}`; the SBML species `sp_<id>`",
    ("species", "initial"): "its amount at the start (a number >= 0)",
    ("species", "name"): "its SBML name; default the id",
    ("species", "sbo"): "its SBO term; default material entity",
    ("bundle", "knockouts"): "predicted values per protein, knockout, state, layer and time; a network-model "
                             "bundle declares it missing (not produced)",
    ("bundle", "multistart"): "one row per multistart repeat: its objective, whether it converged and was selected",
    ("bundle", "pareto"): "a front of solutions with their objectives; a network-model bundle declares it missing "
                          "(one scalar objective)",
    ("bundle", "perturbations"): "predicted values per protein, perturbation, state and time; a network-model "
                                 "bundle declares it missing (not produced)",
    ("bundle", "steady_state"): "per protein the states at the end of the long steady-state simulation (model "
                                "levels, not fold changes)",
    ("config", "dense_trajectory_points"): "write `model_trajectories_dense.csv` at this many evenly spaced times "
                                           "(and the observation times); `0`: not written",
    ("config", "parameterisation"): "the optimiser coordinate of every group that sets none: `softplus` (default) "
                                    "or `log`",
    ("config", "output_directory"): "former name of `output_dir`, still read",
    ("config", "steady_state_tol"): "tolerance of the steady-state solve (default `1e-8`)",
}


# ---------------------------------------------------------------------------------------------------------------
# Examples (tested by tests/test_a_to_z.py)
# ---------------------------------------------------------------------------------------------------------------

#: a config key that neither configs/config.toml nor the options registry sets: the loader's default
#: (phoskintime.config_loader.load_config_toml)
CONFIG_CODE_DEFAULTS = {"output_directory": "results_global", "parameterisation": "softplus", "steady_state_tol": 1e-8}


def config_default(key: str):
    """A ``[networkmodel]`` key's default: its value in ``configs/config.toml``, else the options registry's, else the
    config loader's (``CONFIG_CODE_DEFAULTS``)."""
    import tomllib

    from phoskintime.networkmodel.run.options import BY_KEY

    shipped = tomllib.loads((ROOT / "configs" / "config.toml").read_text(encoding="utf-8")).get("networkmodel", {})
    if key in shipped and not isinstance(shipped[key], dict):
        return shipped[key]
    if key in BY_KEY:
        return BY_KEY[key].default
    return CONFIG_CODE_DEFAULTS[key]


#: mechanism-file examples for the keys no model file and no example of the Mechanism files page uses:
#: (fragment, {file name: text}); each fragment loads merged into one of the model files (docs_examples.check_fragment)
EXTRA_MECHANISM_EXAMPLES = [
    ('''[[observables]]
layer = "phospho"
value = "sum(forms_with_site)"
bundle = "ptmcurve/sites"
where = { ptm = "phospho" }

[[observables]]
layer = "protein"
value = "sum(forms)"
sheet = "protein"
''', {}),
    ('''[[observables]]
layer = "phospho"
value = "sum(forms_with_site)"
normalise = "fold_change"

[[observables.states]]
state = "me2"
normalise = "relative"
reference = "sum(forms)"
doc = "me2 has no mass at the first time under initial = single_site (KNOWN_ISSUES V55)"
''', {}),
    ('''[protein_total]
compartment = "all"
doc = "the TF activity reads the protein in every compartment"
''', {}),
    ('''[[species]]
id = "L"
initial = 0.0
compartment = "nuc"
doc = "a ligand that only exists in the nucleus"
''', {}),
    ('''[forms]
max_states = 100000
''', {}),
    ('''[ptm.methyl]
states = ["me0", "me1", "me2", "me3"]
moves = "chain"
doc = "lysine methylation, one methyl group at a time"
''', {}),
    ('''[[reactions]]
kind = "methylation"
per = "move"
move = "modify"
from_state = "me0"
to_state = "me1"
reactants = ["from"]
products = ["to"]
modifiers = "site_kinases"
rate = "{S} * {from}"
''', {}),
    ('''[[inputs]]
id = "kinase_drive"
kind = "ptmcurve"
bundle = "ptmcurve/kinases"
series = { MAPK1 = "P28482" }
condition = "control"
draw = 12
''', {}),
    ('''[[inputs]]
id = "kinase_drive"
kind = "pchip"
knots = [0.0, 10.0, 30.0, 60.0]
values = [1.0, 2.5, 1.8, 1.2]
kinases = ["K1"]
extrapolate = "baseline"
''', {}),
    ('''[[inputs]]
id = "kinase_drive"
kind = "smoothing_spline"
lam = 100.0
''', {}),
    ('''[[observables]]
layer = "phospho"
per = "site"
value = "sum(forms_with_site)"
baseline = 0.0
''', {}),
    ('''[[bounds]]
symbol = "Dp"
select = { site = "S_15" }
upper = "0.5"
reason = "the site is stable"

[[bounds]]
symbol = "c_k"
select = { kinase = "AKT1" }
lower = "0.1"
reason = "AKT1 is active in every condition"

[[bounds]]
symbol = "E"
select = { id = "E_TP53" }
upper = "1"
reason = "slow phosphatase"

[[bounds]]
symbol = "E"
select = { id_regex = "^E_TP" }
upper = "2"
reason = "slow phosphatases"

[[bounds]]
symbol = "E"
select = { tag = "dephosphorylation" }
upper = "5"
reason = "dephosphorylation faster than 5/min not plausible here"
''', {}),
    ('''[[edges]]
id = "egf_receptor"
source = "input"
target = "kinase"
file = "egf_receptor.csv"
''', {"egf_receptor.csv": "source,target,weight\nEGF,K1,2.0\n"}),
    ('''[[site_groups]]
id = "lysines"
ptm = "methyl"
sites = ["K_4", "K_9"]
proteins = ["H3"]
order = "independent"
doc = "the two lysines of H3"
''', {}),
    ('''[[crosstalk]]
site = "S_2"
move = "modify"
to_state = "modified"
requires = { S_1 = "modified" }
kind = "phosphorylation"
rate = "{k_prime} * {S} * {from}"
proteins = ["A"]
''', {}),
    ('''[skeleton]
preset = "mrna_protein"
doc = "the shipped mRNA -> protein reactions"
''', {}),
    ('''[[transport]]
id = "nuclear"
to = "nuc"
forms = "all"
proteins = ["A", "B"]
import = "{k_import} * {form}"
export = "{k_export} * {copy}"
sbo = "SBO:0000185"
''', {}),
    ('''[[complexes]]
id = "ks"
edges = "site_kinases"
bind = "{kon} * {w} * {enzyme} * {from}"
unbind = "{koff} * {complex}"
catalysis = "{kcat} * {complex}"
enzyme_initial = 1.0
go = "GO:0006468"
''', {}),
]


def _examples_tools():
    # once: every call used to prepend tools/ again; thousands of copies on sys.path broke the next multiprocessing
    # forkserver of the same process (its child gets the parent's sys.path and died: BrokenPipeError)
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    import docs_examples

    return docs_examples


_MECH_SOURCES: list = []


def mechanism_sources() -> list:
    """``(rank, source, document, fragment, files)`` of every place a mechanism-file example can come from: the model
    files (rank 0), the TOML examples of the Mechanism files page (rank 1) and ``EXTRA_MECHANISM_EXAMPLES`` (rank 2)."""
    import tomllib

    if _MECH_SOURCES:
        return _MECH_SOURCES
    D = _examples_tools()
    for f in D.model_files():
        _MECH_SOURCES.append((0, f.relative_to(ROOT).as_posix(), tomllib.loads(f.read_text(encoding="utf-8")), "",
                              ()))
    for b in D.mechanism_blocks(MECH_PAGE):
        _MECH_SOURCES.append((1, f"{MECH_PAGE}:{b.line}", tomllib.loads(b.text), b.text, ()))
    for text, files in EXTRA_MECHANISM_EXAMPLES:
        _MECH_SOURCES.append((2, "tools/build_a_to_z.py", tomllib.loads(text), text, tuple(sorted(files.items()))))
    return _MECH_SOURCES


def _table_snippet(table: str, entry: dict, doc: dict) -> str:
    """A table's entry as TOML: its header and one line per key."""
    D = _examples_tools()
    if table == "format":
        return D.toml_line("format", doc["format"])
    if table.startswith("ptm."):
        name = next(k for k, v in doc["ptm"].items() if v is entry)
        header = f"[ptm.{name}]"
    elif table in ("bounds.select", "edges.kappa"):
        top, sub = table.split(".")
        return f"[[{top}]]\n" + D.toml_line(sub, entry)
    elif table == "observables.states":
        header = "[[observables.states]]"
    elif isinstance(doc.get(table), list):
        header = f"[[{table}]]"
    else:
        header = f"[{table}]"
    return "\n".join([header] + [D.toml_line(k, v) for k, v in entry.items() if k != "doc" or len(entry) == 1])


def mechanism_example(table: str, key: str | None = None) -> Example:
    """The example of a mechanism-file table (``key`` None) or key: the shortest from a model file, else from the
    Mechanism files page, else from ``EXTRA_MECHANISM_EXAMPLES``."""
    D = _examples_tools()
    best = None
    for order, (rank, source, doc, fragment, files) in enumerate(mechanism_sources()):
        if table == "format":
            found = [D.toml_line("format", doc["format"])] if "format" in doc else []
        elif key is None:
            found = [_table_snippet(table, e, doc) for e in D.entries(doc, table)]
        else:
            found = [D.toml_line(key, e[key]) for e in D.entries(doc, table) if key in e]
        for text in found:
            score = (rank, max(len(x) for x in text.splitlines()) > 100, len(text), order)
            if best is None or score < best[0]:
                best = (score, Example(text, "mechanism", source, fragment, files))
    if best is None:
        raise KeyError(f"no example of the mechanism-file key {table} {key}: add one to EXTRA_MECHANISM_EXAMPLES")
    return best[1]


def toml_line(key, value) -> str:
    return _examples_tools().toml_line(key, value)


#: one invocation per command of the command line (tests/test_a_to_z.py parses each against the command and runs
#: its --help; a group, and a command not listed here, shows its --help)
COMMAND_EXAMPLES = {
    "analyze": "phoskintime analyze ensemble --run results --conf config.toml",
    "app": "phoskintime app results",
    "bounds": "phoskintime bounds --help",
    "bounds show": "phoskintime bounds show config.toml --changed",
    "build": "phoskintime build --mechanism models/distributive.toml --kinase-edges kinase_edges.csv "
             "--parameters parameters.toml --out model",
    "bundle": "phoskintime bundle --help",
    "bundle create": "phoskintime bundle create results --zip",
    "bundle inspect": "phoskintime bundle inspect results.pkt.zip",
    "bundle verify": "phoskintime bundle verify results.pkt.zip",
    "clean": "phoskintime clean",
    "compare": "phoskintime compare results results_mm --out comparison",
    "convert-times": "phoskintime convert-times ms.csv --times 0,0.5,4,960 --out ms_times.csv",
    "example": "phoskintime example my-project --n-starts 2",
    "export": "phoskintime export petab --run results --out petab_export",
    "mechanism": "phoskintime mechanism --help",
    "mechanism check": "phoskintime mechanism check models/examples/acetylation_mm.toml",
    "mechanism convert": "phoskintime mechanism convert old_mechanism.toml --out mechanism.toml",
    "mechanism explain": "phoskintime mechanism explain models/distributive.toml",
    "run": "phoskintime run --conf config.toml",
    "simulate": "phoskintime simulate run --model results --preset knockout --target MAPK1 --out ko.pke.zip",
    "validate": "phoskintime validate --conf config.toml --verbose",
}

#: columns every bundle table starts with, left out of its example
_BUNDLE_COMMON = ("workflow", "scenario", "sample_id")


#: Columns only a multi-condition bundle has (contract 1.5); an example must read on every run's bundle.
_BUNDLE_MULTI_ONLY = ("condition",)


def bundle_columns(name: str) -> list:
    """The first three columns of a bundle table (newest contract) after the common ones and those only a
    multi-condition bundle has."""
    doc = json.loads((CONTRACTS / contract_version() / "tables.json").read_text(encoding="utf-8"))
    cols = [c["name"] for c in doc["tables"][name]["columns"]]
    return [c for c in cols if c not in _BUNDLE_COMMON and c not in _BUNDLE_MULTI_ONLY][:3]


def bundle_example(name: str) -> str:
    """How to read a bundle table: ``api.read_bundle`` and three of its columns."""
    cols = ", ".join(f'"{c}"' for c in bundle_columns(name))
    return f'api.read_bundle("run.pkt.zip")["tables"]["{name}"][[{cols}]]'


def _config_entries() -> list:
    from phoskintime.config_loader import _NETWORKMODEL_TOP_LEVEL_KEYS
    from phoskintime.networkmodel.run.options import BY_KEY

    out = []
    secs = [s for p in CONFIG_PAGES for s in sections(p) if not any(x in s.title for x in CONFIG_SKIP)]
    for key in sorted(_NETWORKMODEL_TOP_LEVEL_KEYS):
        hit = find_row(secs, key)
        if ("config", key) in DESCRIPTIONS:
            text = DESCRIPTIONS[("config", key)]
        elif key in BY_KEY:
            text = one_line(BY_KEY[key].help)
        else:
            text = one_line(hit[1]) if hit else ""
        sec = hit[0] if hit else (find_mention(secs, key)
                                  or find_section("Documentation/configuration.md", "`[networkmodel]`"))
        out.append(Entry(f"`{key}`", key, "config key, `[networkmodel]`", text, link(sec), where(sec),
                         Example(toml_line(key, config_default(key)), "config")))
    return out


def _mechanism_entries() -> list:
    out = []
    for table, (shown, headings, keys) in mechanism_tables().items():
        tops = [find_section(MECH_PAGE, h) for h in headings]
        secs = [s for t in tops for s in subtree(MECH_PAGE, t)]
        kind = "mechanism file, sub-table" if "." in table else "mechanism file, top-level"
        out.append(Entry(f"`{shown}`", shown.strip("[] ").split()[0], kind, DESCRIPTIONS[("table", table)],
                         link(tops[0]), where(tops[0]), mechanism_example(table)))
        for key in sorted(keys or ()):
            hit = find_row(secs, key)
            text = DESCRIPTIONS.get((table, key)) or (one_line(hit[1]) if hit else "")
            sec = hit[0] if hit else (find_mention(secs, key) or tops[0])
            out.append(Entry(f"`{key}`", key, f"mechanism file, `{shown}`", text, link(sec), where(sec),
                             mechanism_example(table, key)))
    return out


def cli_commands() -> list:
    """``(command, help)`` of every command of the command line that ``--help`` lists (hidden ones left out)."""
    import typer.main

    from phoskintime.config.cli import app

    out = []

    def walk(group, prefix=""):
        for name, cmd in sorted(group.commands.items()):
            if cmd.hidden:
                continue
            out.append((prefix + name, (cmd.help or "").strip()))
            if hasattr(cmd, "commands"):
                walk(cmd, prefix + name + " ")

    walk(typer.main.get_command(app))
    return out


def _cli_entries() -> list:
    out = []
    secs = sections("Documentation/cli.md")
    for cmd, help_ in cli_commands():
        hit = find_row(secs, cmd, prefix=True)
        sec = hit[0] if hit else secs[1]  # the page itself
        out.append(Entry(f"`phoskintime {cmd}`", cmd, "command", one_line(help_.replace("\n", " ")), link(sec),
                         where(sec), Example(COMMAND_EXAMPLES.get(cmd, f"phoskintime {cmd} --help"), "command")))
    return out


def contract_version() -> str:
    """The newest bundle contract (``phoskintime/common/bundle/contract/<version>/``)."""
    versions = [p.name for p in CONTRACTS.iterdir() if (p / "tables.json").is_file()]
    return max(versions, key=lambda v: tuple(int(x) for x in v.split(".")))


def bundle_tables() -> dict:
    """``{table: description}`` of the newest bundle contract."""
    doc = json.loads((CONTRACTS / contract_version() / "tables.json").read_text(encoding="utf-8"))
    return {name: t.get("description", "") for name, t in doc["tables"].items()}


def _bundle_entries() -> list:
    out = []
    for name, desc in sorted(bundle_tables().items()):
        sec = find_section("Documentation/bundle.md", f"`{name}`")
        desc = DESCRIPTIONS.get(("bundle", name)) or desc
        out.append(Entry(f"`{name}`", name, f"bundle table (contract {contract_version()})", one_line(desc),
                         link(sec), where(sec), Example(bundle_example(name), "bundle")))
    return out


def _concept_entries() -> list:
    out = []
    glossary = sections("Learn/glossary.md")
    for s in glossary:
        for first, last in s.rows:
            if first.lower() in ("word",):
                continue
            out.append(Entry(first, re.sub(r"`", "", first), "concept", one_line(last), link(s), where(s)))
    for term, text, page, heading in CONCEPTS:
        sec = find_section(page, heading) if heading else sections(page)[1]
        out.append(Entry(term, term, "concept", text, link(sec), where(sec)))
    return out


def entries() -> list:
    """Every entry of the index, sorted (case-insensitive, by the name without its brackets)."""
    every = _concept_entries() + _config_entries() + _mechanism_entries() + _cli_entries() + _bundle_entries()
    return sorted(every, key=lambda e: (_sort_key(e.key), e.kind, e.term))


def _sort_key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii") or name
    s = re.sub(r"^[^0-9A-Za-z]+", "", s).lower()
    return s or name.lower()


def _letter(e: Entry) -> str:
    ch = _sort_key(e.key)[:1].upper()
    if not ch.isascii() or not ch.isalpha():
        return "Other" if not ch.isdigit() else "0–9"
    return ch


def example_cell(ex: Example | None) -> str:
    """An example as one table cell: inline HTML code, one line per line, with the file it comes from."""
    import html

    if ex is None:
        return ""
    special = {"|": "&#124;", "*": "&#42;", "_": "&#95;", "`": "&#96;", "[": "&#91;", "]": "&#93;", "\\": "&#92;",
               "{": "&#123;", "}": "&#125;", "$": "&#36;"}
    lines = ["".join(special.get(ch, ch) for ch in html.escape(line, quote=False)) for line in ex.text.splitlines()]
    cell = "<code>" + "<br>".join(lines) + "</code>"
    if ex.test == "mechanism" and ex.source.startswith("models/"):
        cell += f"<br><small>{''.join(special.get(ch, ch) for ch in ex.source)}</small>"
    return cell


def build() -> str:
    """The text of the page."""
    from phoskintime.common.utils.display import markdown_table

    rows = entries()
    letters = []
    for e in rows:
        if _letter(e) not in letters:
            letters.append(_letter(e))
    lines = [
        "# A–Z index",
        "",
        "<!-- Generated by tools/build_a_to_z.py from the code and the documentation pages; do not edit by hand. "
        "Rebuild: pixi run python tools/build_a_to_z.py -->",
        "",
        "Every concept, `[networkmodel]` config key, mechanism-file key, command and run-bundle table of PhosKinTime, "
        "alphabetically, with one line each, an example and a link to where it is described. The keys come from the "
        "code: the options registry and the config loader, the mechanism loader's key sets, the command line and the "
        f"newest bundle contract ({contract_version()}). A word that is both a concept and a key has a row for each.",
        "",
        "The examples are tested (`tests/test_a_to_z.py`): a config key's line shows its default (the value of "
        "`configs/config.toml`, else the code's) and is read by the config loader; a mechanism-file key's line comes "
        "from the model file named under it, or from an example on the Mechanism files page, and the file it is in "
        "loads (`phoskintime mechanism check`); a command parses against the command line and its `--help` runs; a "
        "bundle table is read with `api.read_bundle` from a synthetic bundle.",
        "",
        " · ".join(f"[{L}](#{slugify(L)})" for L in letters),
        "",
    ]
    for L in letters:
        table = [{"term": e.term, "kind": e.kind, "what it is": e.text, "example": example_cell(e.example),
                  "where": f"[{e.where.replace('|', '\\|')}]({e.link})"}
                 for e in rows if _letter(e) == L]
        lines += [f"## {L}", "", markdown_table(table, max_rows=None, raw=("example", "where")), ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    text = build()
    if "--check" in argv:
        if PAGE.read_text(encoding="utf-8") != text:
            print(f"{PAGE.relative_to(ROOT)} is not current: run pixi run python tools/build_a_to_z.py")
            return 1
        return 0
    PAGE.write_text(text, encoding="utf-8")
    print(f"wrote {PAGE.relative_to(ROOT)} ({len(entries())} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
