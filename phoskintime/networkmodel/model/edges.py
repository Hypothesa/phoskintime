"""The edge sets of a model: named sets of weighted edges declared in the mechanism file (``[[edges]]``; no-hardcoding
run, phase 4).

An edge set joins source entities to target entities with a weight per edge. The formulas read it as a set of the
target's scope (``model.assignments``): ``sum(<id>, ({w}) * {source})`` sums over the edges into one target. Every
model has the two edge sets of v0.7.x (``DEFAULT``), which a file does not have to declare:

- ``site_kinases``: kinase -> site, the run's kinase network (the matrix W); placeholders ``{w}``, ``{abs_w}``,
  ``{K}`` (the kinase's activity), ``{kinase}``;
- ``regulators``: TF -> protein, the run's TF network (the TF matrix); ``{w}``, ``{abs_w}``, ``{driver}``,
  ``{source}``.

Their weights come from the run's weight adapter (``data.weight_adapter``: the result workbooks of the external
network-weight tools, through ``phoskintime.common.external_results``).

A file may add its own sets::

    [[edges]]
    id = "ligand_receptor"        # the set's name in the formulas
    source = "input"              # input (a [[inputs]] series per = "global") | kinase | protein
    target = "kinase"             # kinase | protein | site
    edges = [ { source = "EGF", target = "K1", weight = 1.0 } ]   # or file = "edges.csv" (source, target, weight)
    doc = "EGF stimulates the receptor kinase K1"

A site target is given as ``protein`` and ``site`` instead of ``target`` (``{ source = "K1", protein = "A",
site = "S_1", weight = 0.5 }``; a CSV has the columns ``source``, ``protein``, ``site``, ``weight``). In the
formulas a file's own set has ``{w}``, ``{abs_w}`` and ``{source}``: the source's SBML symbol (an input's species
``U_<id>``, a kinase's activity, a protein's total ``Ptotal_<protein>``). A set whose source is a kinase cannot
target a kinase (the activities would read each other).

``weights`` (optional) says how the weights enter the model:

- ``"given"`` (the default): the numbers of the file (a file's own set) or of the run (the built-in sets);
- ``"dirichlet"`` (λ option 4, opt-in; owner decision 2026-12-19): the weights of every target's edges are fitted on
  a simplex per row, with a Dirichlet prior centred on the given weights and a fitted concentration κ. See
  ``fit.dirichlet``. A built-in set may be redeclared with only ``id`` and ``weights = "dirichlet"`` (and its
  settings); its edges stay the run's. A run fits both built-in sets this way: ``site_kinases`` and (round 2)
  ``regulators``, whose signed weights are fitted as shares of |w| with each edge's sign kept.

Entry points: ``EdgeSet``, ``parse_edges`` (the loader), ``DEFAULT``, ``of`` (a mechanism's sets), ``record``.

The Dirichlet prior of ``weights = "dirichlet"`` and its references are in ``fit.dirichlet``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

#: the built-in edge sets (v0.7.x's two networks): id -> (source, target, the run's network)
BUILTIN = {"site_kinases": ("kinase", "site", "kinase"), "regulators": ("tf", "protein", "tf")}
SOURCES = ("input", "kinase", "protein")
TARGETS = ("kinase", "protein", "site")
WEIGHTS = ("given", "dirichlet")
#: the placeholders of a file's own set in the formulas
PLACEHOLDERS = ("w", "abs_w", "source")
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_KEYS = {"id", "source", "target", "edges", "file", "weights", "doc", "provenance", "kappa", "weight_bounds", "floor"}
_DIRICHLET_KEYS = {"kappa", "weight_bounds", "floor"}
_KAPPA_KEYS = {"start", "lower", "upper", "prior"}
#: reserved: the sets of model.assignments that are not edges
_NOT_EDGES = ("forms", "site_forms", "sites")


class EdgeError(ValueError):
    """An ``[[edges]]`` entry the library cannot use (the message names the entry and the problem)."""


@dataclass(frozen=True)
class Edge:
    """One edge of a file's own set: ``target`` is a protein or kinase name, or ``(protein, site)``.

    Attributes:
        source (str): The source entity (an input id, a kinase or a protein).
        target (str | tuple[str, str]): The target protein or kinase, or ``(protein, site)``.
        weight (float): The edge's weight.
    """

    source: str
    target: object
    weight: float


@dataclass(frozen=True)
class Dirichlet:
    """λ option 4 on one edge set (``fit.dirichlet``): the concentration κ (start, bounds, its own prior), the bounds
    of the per-edge parameters v and the floor of the centre.

    Attributes:
        kappa_start (float): The start of κ.
        kappa_lower (float): The lower bound of κ.
        kappa_upper (float): The upper bound of κ.
        kappa_prior (dict): κ's prior (a priors-file group entry: family, center, width, source).
        weight_bounds (tuple): The bounds of the per-edge parameters v.
        floor (float): The smallest centre share (``fit.dirichlet.centre``).
    """

    kappa_start: float
    kappa_lower: float
    kappa_upper: float
    kappa_prior: dict
    weight_bounds: tuple
    floor: float

    def record(self) -> dict:
        """The settings as recorded in the manifest and the model specification.

        Returns:
            dict: ``kappa`` (start, lower, upper, prior), ``weight_bounds``, ``floor``.
        """
        return {"kappa": {"start": self.kappa_start, "lower": self.kappa_lower, "upper": self.kappa_upper,
                          "prior": dict(self.kappa_prior)},
                "weight_bounds": list(self.weight_bounds), "floor": self.floor}


@dataclass(frozen=True)
class EdgeSet:
    """One edge set (see the module docstring).

    Attributes:
        id (str): The set's name in the formulas.
        source (str): ``input``, ``kinase``, ``protein`` (a file's own set) or ``tf`` (the built-in regulators).
        target (str): ``kinase``, ``protein`` or ``site``.
        network (str): ``kinase`` / ``tf`` (the run's network: a built-in set) or ``file`` (the file's edges).
        edges (tuple[Edge, ...]): The file's edges (empty for a built-in set).
        weights (str): ``given`` or ``dirichlet`` (λ option 4).
        dirichlet (Dirichlet | None): The settings of λ option 4.
        doc (str): The entry's ``doc``.
        provenance (str): Where the weights come from (the entry's ``provenance``).
    """

    id: str
    source: str
    target: str
    #: "kinase" / "tf": the run's network (a built-in set); "file": the edges of the file (``edges``)
    network: str
    edges: tuple = ()
    weights: str = "given"
    dirichlet: Dirichlet | None = None
    doc: str = field(default="", compare=False)
    provenance: str = field(default="", compare=False)

    @property
    def builtin(self) -> bool:
        """Whether this is one of v0.7.x's two networks (``BUILTIN``).

        Returns:
            bool: True for ``site_kinases`` and ``regulators``.
        """
        return self.id in BUILTIN

    @property
    def estimated(self) -> bool:
        """Whether the weights are fitted (λ option 4).

        Returns:
            bool: True for ``weights = "dirichlet"``.
        """
        return self.weights == "dirichlet"

    @property
    def scope(self) -> str:
        """The scope its formulas read it in (model.assignments): the target's.

        Returns:
            str: ``kinase``, ``protein`` or ``site``.
        """
        return self.target

    def placeholders(self) -> tuple:
        """The placeholders its formulas may use (a built-in set's from ``model.assignments.SETS``).

        Returns:
            tuple[str, ...]: e.g. ``("w", "abs_w", "source")`` for a file's own set.
        """
        from phoskintime.networkmodel.model.assignments import SETS

        return SETS[self.id][1] if self.builtin else PLACEHOLDERS

    @property
    def weight_group(self) -> str:
        """The θ group of the per-edge parameters v (λ option 4).

        Returns:
            str: ``v_<id>``.
        """
        return f"v_{self.id}"

    @property
    def kappa_group(self) -> str:
        """The θ group of the concentration κ (λ option 4).

        Returns:
            str: ``kappa_<id>``.
        """
        return f"kappa_{self.id}"


#: every model's edge sets: v0.7.x's two networks, their weights as given
DEFAULT = (EdgeSet("site_kinases", "kinase", "site", "kinase", doc="the run's kinase network (W)"),
           EdgeSet("regulators", "tf", "protein", "tf", doc="the run's TF network (the TF matrix)"))


def _number(v, what: str, *, positive: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise EdgeError(f"{what} must be a finite number, got {v!r}")
    if positive and not float(v) > 0:
        raise EdgeError(f"{what} must be > 0, got {v!r}")
    return float(v)


def _dirichlet(e: dict, what: str) -> Dirichlet:
    kappa = e.get("kappa")
    if not isinstance(kappa, dict) or set(kappa) - _KAPPA_KEYS or not {"start", "lower", "upper", "prior"} <= set(kappa):
        raise EdgeError(f"{what}: weights = \"dirichlet\" needs kappa = {{ start = ..., lower = ..., upper = ..., "
                        f"prior = {{ family = ..., center = ..., width = ..., source = \"...\" }} }} (the fitted "
                        f"concentration and its prior), got {kappa!r}")
    start, lo, hi = (_number(kappa[k], f"{what}: kappa.{k}", positive=True) for k in ("start", "lower", "upper"))
    if not lo <= start <= hi or not lo < hi:
        raise EdgeError(f"{what}: kappa needs lower <= start <= upper and lower < upper, got {lo:g}, {start:g}, {hi:g}")
    prior = kappa["prior"]
    if not isinstance(prior, dict) or not prior.get("family") or not prior.get("source"):
        raise EdgeError(f"{what}: kappa.prior must be a priors-file [group] entry with family and source, got {prior!r}")
    wb = e.get("weight_bounds")
    if not isinstance(wb, list) or len(wb) != 2:
        raise EdgeError(f"{what}: weights = \"dirichlet\" needs weight_bounds = [lower, upper] (the box of the per-edge "
                        f"parameters v; the weights are v / sum(v) per row), got {wb!r}")
    wlo, whi = (_number(v, f"{what}: weight_bounds", positive=True) for v in wb)
    if not wlo < whi:
        raise EdgeError(f"{what}: weight_bounds needs lower < upper, got {wb!r}")
    floor = _number(e.get("floor"), f"{what}: floor (the smallest centre weight, so every Dirichlet α > 0)",
                    positive=True)
    if not floor < 1.0:
        raise EdgeError(f"{what}: floor must be < 1, got {floor!r}")
    return Dirichlet(start, lo, hi, dict(prior), (wlo, whi), floor)


def _read_file(path: Path, target: str, what: str) -> list:
    import pandas as pd

    if not path.is_file():
        raise EdgeError(f"{what}: file {path} not found")
    df = pd.read_csv(path, dtype=str)
    cols = ("source", "protein", "site", "weight") if target == "site" else ("source", "target", "weight")
    if set(cols) - set(df.columns):
        raise EdgeError(f"{what}: {path} needs the columns {list(cols)}, has {list(df.columns)}")
    out = []
    for n, r in enumerate(df.to_dict("records"), start=2):
        entry = {k: r[k] for k in cols}
        try:
            entry["weight"] = float(entry["weight"])
        except (TypeError, ValueError):
            raise EdgeError(f"{what}: {path} line {n}: weight {entry['weight']!r} is not a number") from None
        out.append(entry)
    return out


def _edges(entries, source: str, target: str, what: str) -> tuple:
    if not isinstance(entries, list) or not entries:
        raise EdgeError(f"{what}: edges must be a non-empty list of {{ source = ..., target = ..., weight = ... }}")
    out, seen = [], set()
    for n, x in enumerate(entries, start=1):
        if not isinstance(x, dict):
            raise EdgeError(f"{what}: edge {n} must be a table, got {x!r}")
        keys = {"source", "protein", "site", "weight"} if target == "site" else {"source", "target", "weight"}
        if set(x) != keys:
            raise EdgeError(f"{what}: edge {n} needs exactly the keys {sorted(keys)}, got {sorted(x)}")
        names = [x["source"], *((x["protein"], x["site"]) if target == "site" else (x["target"],))]
        if not all(isinstance(v, str) and v.strip() for v in names):
            raise EdgeError(f"{what}: edge {n}: source and target must be names, got {names!r}")
        tgt = (x["protein"].strip(), x["site"].strip()) if target == "site" else x["target"].strip()
        w = _number(x["weight"], f"{what}: edge {n}: weight")
        key = (x["source"].strip(), tgt)
        if key in seen:
            raise EdgeError(f"{what}: edge {n}: {key} is listed twice")
        if source == "kinase" and target == "kinase" and key[0] == tgt:
            raise EdgeError(f"{what}: edge {n}: {key[0]} joined to itself")
        seen.add(key)
        out.append(Edge(key[0], tgt, w))
    return tuple(out)


def parse_edges(entries, where: str, *, base=None, inputs=()) -> tuple:
    """The edge sets of a file: ``DEFAULT`` with the file's redeclared built-in sets replacing them, then the file's
    own sets in file order (raises EdgeError naming ``where`` and the entry).

    Args:
        entries: The ``[[edges]]`` array of the file.
        where (str): The file (messages).
        base (Path | None): The folder a ``file = "..."`` is relative to (the mechanism file's).
        inputs (iterable): The ids of the file's global inputs (a set with source "input" reads them).

    Returns:
        tuple[EdgeSet, ...]: ``DEFAULT`` (built-in sets, redeclared ones in their place) then the file's own sets.

    Raises:
        EdgeError: An unknown key, a bad id, source, target or weight, an edge listed twice, a kinase joined to
            itself, an input that is not global, or a negative weight under ``weights = "dirichlet"``.
    """
    if not entries:
        return DEFAULT
    if not isinstance(entries, list):
        raise EdgeError(f"{where}: [[edges]] must be an array of tables")
    declared: dict[str, EdgeSet] = {}
    for n, e in enumerate(entries, start=1):
        what = f"{where}: [[edges]] #{n} ({e.get('id', '?')})"
        extra = sorted(set(e) - _KEYS)
        if extra:
            raise EdgeError(f"{what}: unknown key(s) {extra}; allowed {sorted(_KEYS)}")
        eid = e.get("id")
        if not isinstance(eid, str) or not _ID.match(eid):
            raise EdgeError(f"{what}: id must be a name (letters, digits, _; starting with a letter), got {eid!r}")
        if eid in declared:
            raise EdgeError(f"{what}: {eid!r} is declared twice")
        if eid in _NOT_EDGES:
            raise EdgeError(f"{what}: {eid!r} is a set of the formulas that is not an edge set; choose another id")
        weights = e.get("weights", "given")
        if weights not in WEIGHTS:
            raise EdgeError(f"{what}: weights must be one of {list(WEIGHTS)}, got {weights!r}")
        if weights != "dirichlet" and set(e) & _DIRICHLET_KEYS:
            raise EdgeError(f"{what}: {sorted(set(e) & _DIRICHLET_KEYS)} are for weights = \"dirichlet\"")
        dirichlet = _dirichlet(e, what) if weights == "dirichlet" else None
        common = dict(weights=weights, dirichlet=dirichlet, doc=str(e.get("doc", "")),
                      provenance=str(e.get("provenance", "")))
        if eid in BUILTIN:
            given = sorted(set(e) & {"source", "target", "edges", "file"})
            if given:
                raise EdgeError(f"{what}: {eid!r} is a built-in edge set (the run's network); it takes no {given} "
                                f"(only weights and their settings)")
            src, tgt, net = BUILTIN[eid]
            declared[eid] = EdgeSet(eid, src, tgt, net, **common)
            continue
        src, tgt = e.get("source"), e.get("target")
        if src not in SOURCES:
            raise EdgeError(f"{what}: source must be one of {list(SOURCES)}, got {src!r}")
        if tgt not in TARGETS:
            raise EdgeError(f"{what}: target must be one of {list(TARGETS)}, got {tgt!r}")
        if src == "kinase" and tgt == "kinase":
            raise EdgeError(f"{what}: a set from kinases to kinases would make the kinase activities read each "
                            "other; use target = \"protein\" or \"site\"")
        if ("edges" in e) == ("file" in e):
            raise EdgeError(f"{what}: give the edges either inline (edges = [...]) or as file = \"<csv>\"")
        if "file" in e:
            if not isinstance(e["file"], str) or not e["file"]:
                raise EdgeError(f"{what}: file must be a path")
            path = Path(e["file"])
            if not path.is_absolute() and base is not None:
                path = Path(base) / path
            raw = _read_file(path, tgt, what)
        else:
            raw = e["edges"]
        edges = _edges(raw, src, tgt, what)
        if src == "input":
            unknown = sorted({x.source for x in edges} - set(inputs))
            if unknown:
                raise EdgeError(f"{what}: source {unknown} is not a global input of the file ([[inputs]] with "
                                f"per = \"global\"; the file has {sorted(inputs)})")
        if weights == "dirichlet" and any(x.weight < 0 for x in edges):
            raise EdgeError(f"{what}: weights = \"dirichlet\" puts the weights of a row on a simplex; a negative "
                            "weight cannot be its centre")
        declared[eid] = EdgeSet(eid, src, tgt, "file", edges=edges, **common)
    merged = [declared.pop(s.id, s) for s in DEFAULT]
    return tuple(merged + list(declared.values()))


def of(mech) -> tuple:
    """The edge sets of a Mechanism (``DEFAULT`` for a mechanism without the attribute).

    Args:
        mech: A ``model.mechanism.Mechanism``.

    Returns:
        tuple[EdgeSet, ...]: Its edge sets.
    """
    return tuple(getattr(mech, "edges", None) or DEFAULT)


def own(mech) -> list:
    """The file's own edge sets (not the built-in ones).

    Args:
        mech: A ``model.mechanism.Mechanism``.

    Returns:
        list[EdgeSet]: The sets that are not ``BUILTIN``.
    """
    return [s for s in of(mech) if not s.builtin]


def estimated(mech) -> list:
    """The edge sets whose weights are fitted (λ option 4).

    Args:
        mech: A ``model.mechanism.Mechanism``.

    Returns:
        list[EdgeSet]: The sets with ``weights = "dirichlet"``.
    """
    return [s for s in of(mech) if s.estimated]


def get(mech, eid: str):
    """The edge set ``eid`` of a mechanism, or None.

    Args:
        mech: A ``model.mechanism.Mechanism``.
        eid (str): The set's id.

    Returns:
        EdgeSet | None: The set.
    """
    return next((s for s in of(mech) if s.id == eid), None)


def record(s: EdgeSet) -> dict:
    """What a model records about an edge set (manifest, spec).

    Args:
        s (EdgeSet): The set.

    Returns:
        dict: id, source, target, network, weights, doc, provenance; the edges of a file's own set and the
            Dirichlet settings when it has them.
    """
    rec = {"id": s.id, "source": s.source, "target": s.target, "network": s.network, "weights": s.weights,
           "doc": s.doc, "provenance": s.provenance}
    if s.edges:
        rec["edges"] = [{"source": x.source, **({"protein": x.target[0], "site": x.target[1]}
                                                 if isinstance(x.target, tuple) else {"target": x.target}),
                         "weight": x.weight} for x in s.edges]
    if s.dirichlet is not None:
        rec["dirichlet"] = s.dirichlet.record()
    return rec
