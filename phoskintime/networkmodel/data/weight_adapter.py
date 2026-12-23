"""The network-weight adapter: where the weights of the built-in edge sets, and the start values read from the same
results, come from (no-hardcoding run, phase 4).

PhosKinTime does not estimate the network weights of its two built-in edge sets (``model.edges``: ``site_kinases``,
the kinase network W; ``regulators``, the TF network). It reads them from the result workbooks (or run bundles) of
two external tools, through the file contract ``phoskintime.common.external_results`` (the only place that knows the
tools; ``data.io`` reads the sheets). This module is the one adapter between those results and the model: per edge
set it supplies

- the edge weights (α, already joined to the edges by ``data.io.load_data``; the matrices are built from them),
- the source-level β (one per kinase, or per TF): the start of the kinase drive's gain and the centre of its prior
  (``ck_prior_centre = "kinopt_beta"``), the sign and scale of a TF edge;
- the site-level β ((source, psite) -> β: a kinase's own sites for the ``kinopt_activity`` input and ``value =
  "kinopt_beta"`` groups, a TF's own sites for ``value = "tfopt_beta"`` groups, #87);
- where they come from (tool, sha256 of the file, sheet): the ``from_tool`` provenance of a value.

``ROLES``: the run input (the ``[networkmodel]`` key of the file) of each built-in edge set. The tool names come
from the file contract (``ToolContract.tool``). A file's own edge set (``model.edges``) has its weights in the
mechanism file and no adapter.

Entry points: ``WeightAdapter``, ``from_load`` (the adapter of a run's load).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

#: built-in edge set -> the run input that holds its weights (``[networkmodel]`` key; external_results' contract)
ROLES = {"site_kinases": "kinopt", "regulators": "tfopt"}
#: the sheet the β come from (the file contract's sheet name)
BETA_SHEET = "Beta Values"


@dataclass(frozen=True)
class EdgeWeights:
    """The adapter's results for one built-in edge set."""

    edge_set: str
    #: the run input (``kinopt`` / ``tfopt``) and the tool of its file contract
    role: str
    tool: str
    #: source -> β (kinase-level or TF-level)
    source_beta: dict = field(default_factory=dict)
    #: (source, psite) -> β (site-level: the source's own phosphosites)
    site_beta: dict = field(default_factory=dict)
    #: the input file (empty: absent)
    path: str = ""

    @property
    def sha256(self) -> str | None:
        """sha256 of the input file (None: absent), computed when asked."""
        return _sha256(self.path)


class WeightAdapter:
    """The network weights of a run, per built-in edge set (see the module docstring)."""

    def __init__(self, sets: dict):
        self._sets = dict(sets)

    def __contains__(self, edge_set: str) -> bool:
        return edge_set in self._sets

    def of(self, edge_set: str) -> EdgeWeights:
        if edge_set not in self._sets:
            raise KeyError(f"the weight adapter has no edge set {edge_set!r}; it has {sorted(self._sets)} (a file's own "
                           "edge set has its weights in the mechanism file)")
        return self._sets[edge_set]

    def source_beta(self, edge_set: str) -> dict:
        """source -> β of an edge set (empty when its file is absent)."""
        return dict(self.of(edge_set).source_beta)

    def site_beta(self, edge_set: str) -> dict:
        """(source, psite) -> site-level β (empty when absent or not given)."""
        return dict(self.of(edge_set).site_beta)

    def provenance(self, edge_set: str) -> dict | None:
        """``{"tool", "sheet", "sha256"}`` of the β of an edge set (model.provenance ``from_tool``), None when the
        file is absent."""
        w = self.of(edge_set)
        if w.sha256 is None:
            return None
        return {"tool": w.tool, "sheet": BETA_SHEET, "sha256": w.sha256}

    def record(self) -> dict:
        """edge set -> {role, tool, path, sha256, n_source_beta, n_site_beta} (metadata, the manifest)."""
        return {k: {"role": w.role, "tool": w.tool, "path": w.path, "sha256": w.sha256,
                    "n_source_beta": len(w.source_beta), "n_site_beta": len(w.site_beta)}
                for k, w in self._sets.items()}


def _sha256(path) -> str | None:
    if not path:
        return None
    p = Path(str(path))
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def from_load(args, *, source_beta: dict, site_beta: dict | None = None) -> WeightAdapter:
    """The adapter of a run's load (``data.io.load_data``'s β maps and the site-level β it read).

    Args:
        args: The run's inputs (``kinopt``, ``tfopt``: the files, possibly absent).
        source_beta (dict): edge set -> {source: β} (``site_kinases``: the kinase-level β; ``regulators``: the
            TF-level β).
        site_beta (dict | None): edge set -> {(source, psite): β} (the site-level β of each set's tool).
    """
    from phoskintime.common.external_results import KINOPT, TFOPT

    tools = {"kinopt": KINOPT.tool, "tfopt": TFOPT.tool}
    sets = {}
    for edge_set, role in ROLES.items():
        path = getattr(args, role, None) or ""
        sets[edge_set] = EdgeWeights(edge_set=edge_set, role=role, tool=tools[role],
                                     source_beta=dict(source_beta.get(edge_set) or {}),
                                     site_beta=dict((site_beta or {}).get(edge_set) or {}),
                                     path=str(path))
    return WeightAdapter(sets)
