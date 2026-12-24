"""The parameter table of a model: what each fitted parameter group is, declared in the mechanism file (mechanism v2,
step 4).

A ``[[parameters]]`` entry of a mechanism file declares, besides its bounds (``model.bound_rules``):

- ``per``: what one parameter of the group belongs to -- ``protein`` (one per model protein), ``kinase`` (one per
  kinase), ``site`` (one per phosphosite, named ``<protein>_<site>``) or ``global`` (one);
- ``sbml``: the SBML id -- a prefix for ``per`` other than global (``A`` gives ``A_<gene>``, ``Dp`` gives
  ``Dp_<gene>_<site>``, see ``exchange.sbml.sid``), the full id for ``global``;
- ``unit``: ``per_min`` or ``dimensionless``;
- ``tags``: what the group is, for the code that groups or selects parameters (``rate``, ``gain``, ``synthesis``,
  ``kinase_gain``, ``nonnegative``, ...): code asks the table for a tag instead of naming a group;
- ``label``: a short human-readable name (tables, the app);
- ``parameterisation`` (optional): the group's own optimiser coordinate, ``log``, ``softplus`` or ``logit`` (with
  ``interval = [a, b]``: k = a + (b - a) σ(θ), for a parameter bounded on both sides); without it the group follows the
  run's ``[networkmodel] parameterisation`` (``model.parameterisation``).

The file lists its groups in θ order (``params.init_raw_params`` follows the table). The weight-smoothing strengths
``lambda_kin`` and ``lambda_tf`` are not parameters of a mechanism (they are fitted only when the run asks for it,
``weight_smoothing_estimate``); the table appends them as global, dimensionless groups when asked (``with_aux``).

An edge set with fitted weights (``[[edges]] weights = "dirichlet"``, λ option 4; ``model.edges``) adds two groups
after the file's: ``v_<set>`` (``per = "edge"``, one positive parameter per edge of a row with two or more edges; the
weights are v / sum(v) per row) and ``kappa_<set>`` (global: the Dirichlet concentration). The edges of a ``per =
"edge"`` group are the run's (``idx.edge_entities[<set>]``: (row, source) pairs, set when the network is built).

Entry points: ``ParameterTable`` (``of(mech)``, ``default()``), with ``names``, ``sbml_ids``, ``entity``, ``tagged``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

PER = ("protein", "kinase", "site", "global")
#: the scope of the per-edge weight groups of λ option 4 (not declared in [[parameters]]; ``edge_groups``)
EDGE = "edge"
#: V71: a latent TF's knot (``idx.latent_entities``: "<tf>|[<condition>|]k<i>")
KNOT = "knot"
UNITS = ("per_min", "dimensionless", "min")  # min: a time, e.g. a delay (T2.3)
#: The smoothing strengths of the weight matrices (not mechanism parameters; params.AUX_SCALAR_GROUPS).
AUX = ("lambda_kin", "lambda_tf")
_NAME = re.compile(r"^(?P<group>[A-Za-z_][A-Za-z0-9_]*?)(?:\[(?P<entity>.+)\])?$")


@dataclass(frozen=True)
class Group:
    """One parameter group of the table."""

    id: str
    per: str
    sbml: str
    unit: str = "per_min"
    tags: tuple = ()
    label: str = ""
    #: "kinase": only the proteins that are kinases of the network, and their sites (a file's own group, T1's β)
    where: str = ""
    #: the group's own optimiser coordinate ("log", "softplus", "logit"; "" = the run's ``parameterisation``)
    parameterisation: str = ""
    #: logit: the interval (a, b) of k = a + (b - a) σ(θ)
    interval: tuple = ()

    def has(self, tag: str) -> bool:
        return tag in self.tags


@dataclass(frozen=True)
class ParameterTable:
    """The parameter groups of a model, in θ order (see the module docstring)."""

    groups: tuple

    # ---- construction ----------------------------------------------------------------------------------------------
    @staticmethod
    def of(mech) -> "ParameterTable":
        """The table of a Mechanism (its own groups, or the built-in file of its family's)."""
        from phoskintime.networkmodel.model.mechanism import parameter_groups_of

        return ParameterTable(groups=tuple(parameter_groups_of(mech)) + edge_groups(mech) + latent_groups(mech))

    @staticmethod
    def default() -> "ParameterTable":
        """The table of the shipped files (the four families share it)."""
        return _default()

    def with_aux(self, present) -> "ParameterTable":
        """The table plus the smoothing strengths in ``present`` (``AUX`` order, global, dimensionless)."""
        extra = tuple(Group(id=k, per="global", sbml=k, unit="dimensionless", tags=("weight_smoothing",),
                            label=f"weight smoothing ({k[7:]})") for k in AUX if k in set(present))
        return ParameterTable(groups=self.groups + tuple(g for g in extra if g.id not in self.ids))

    # ---- views -----------------------------------------------------------------------------------------------------
    @property
    def ids(self) -> list[str]:
        return [g.id for g in self.groups]

    def group(self, gid: str) -> Group:
        for g in self.groups:
            if g.id == gid:
                return g
        raise KeyError(f"no parameter group {gid!r}; the table has {self.ids}")

    def tagged(self, tag: str) -> list[Group]:
        """The groups with ``tag``, in θ order."""
        return [g for g in self.groups if tag in g.tags]

    def one(self, tag: str) -> Group:
        """The single group with ``tag`` (an error if there is none or more than one)."""
        hits = self.tagged(tag)
        if len(hits) != 1:
            raise KeyError(f"the parameter table has {len(hits)} groups tagged {tag!r} ({[g.id for g in hits]}); "
                           "exactly one is needed here")
        return hits[0]

    # ---- per-parameter names and ids ---------------------------------------------------------------------------------
    @staticmethod
    def entities(g: Group, idx) -> list:
        """The entities of one group, in θ order: proteins, kinases, (protein, site) pairs or [None]."""
        where = getattr(g, "where", "")
        if g.per == "edge":  # λ option 4: the edges of the set ``where`` (row, source), set with the network
            return list((getattr(idx, "edge_entities", None) or {}).get(where, []))
        if g.per == KNOT:  # V71: the latent TFs' fitted knots (model.latent_tf.entities), set with the network
            return list(getattr(idx, "latent_entities", None) or [])
        keep = set(map(str, idx.kinases)) if where == "kinase" else set(getattr(idx, "tfs", None) or ()) \
            if where == "tf" else None
        if g.per == "protein":
            return [p for p in idx.proteins if keep is None or str(p) in keep]
        if g.per == "kinase":
            return list(idx.kinases)
        if g.per == "site" and where == "no_kinase":  # N32: the sites with all kinase weights zero (Index order)
            flagged = {(str(p), str(s)) for p, s in (getattr(idx, "no_kinase_sites", None) or ())}
            if not flagged:
                return []
            return [(p, s) for p, sites in zip(idx.proteins, idx.sites) for s in sites if (str(p), str(s)) in flagged]
        if g.per == "site":
            return [(p, s) for p, sites in zip(idx.proteins, idx.sites) for s in sites if keep is None or str(p) in keep]
        if "tf_gain" in (getattr(g, "tags", None) or ()) and getattr(idx, "tfs", None) == []:
            return []  # V73 (2): a TF gain without a TF edge has no structural effect: no parameter
        return [None]

    def names_of(self, g: Group, idx) -> list[str]:
        """The parameter names of one group: ``<group>[<entity>]`` (a site as ``<protein>_<site>``), or the group id
        for a global group."""
        out = []
        for e in self.entities(g, idx):
            if e is None:
                out.append(g.id)
            elif g.per == "edge":
                out.append(f"{g.id}[{e[0]}|{e[1]}]")
            elif isinstance(e, tuple):
                out.append(f"{g.id}[{e[0]}_{e[1]}]")
            else:
                out.append(f"{g.id}[{e}]")
        return out

    def sbml_ids_of(self, g: Group, idx) -> list[str]:
        """The SBML parameter ids of one group (``exchange.sbml.sid``)."""
        from phoskintime.networkmodel.exchange.sbml import sid

        out = []
        for e in self.entities(g, idx):
            if e is None:
                out.append(g.sbml)
            elif g.per == KNOT:  # <tf>|[<condition>|]k<i> -> TFL_<tf>[_<condition>]_k<i>
                out.append(sid(g.sbml, *str(e).split("|")))
            elif isinstance(e, tuple):
                out.append(sid(g.sbml, e[0], e[1]))
            else:
                out.append(sid(g.sbml, e))
        return out

    def names(self, slices, idx) -> list[str]:
        """Parameter names in θ order for the slices of ``init_raw_params`` (the groups of ``slices`` only)."""
        n = max((int(sl.stop) for sl in slices.values()), default=0)
        names = [None] * n
        for gid, sl in slices.items():
            labels = self.names_of(self.group(gid), idx)
            if len(labels) != sl.stop - sl.start:
                raise ValueError(f"group {gid!r}: {len(labels)} names for a slice of {sl.stop - sl.start}")
            names[sl] = labels
        return names

    def sbml_ids(self, idx) -> dict[str, str]:
        """Parameter name -> SBML id, for every group of the table."""
        out = {}
        for g in self.groups:
            out.update(zip(self.names_of(g, idx), self.sbml_ids_of(g, idx)))
        return out

    def sbml_prefixes(self, *, tag: str | None = None) -> dict[str, str]:
        """group id -> SBML id prefix (global groups: their id), optionally only the groups with ``tag``."""
        return {g.id: g.sbml for g in self.groups if tag is None or tag in g.tags}

    def entity(self, name: str) -> dict:
        """What a parameter name belongs to: ``{"group", "kind", "protein", "psite", "kinase"}`` (kind: the group's
        ``per``); all None for a name of no group of the table (e.g. a noise sd ``sigma_rna``)."""
        out = {"group": None, "kind": None, "protein": None, "psite": None, "kinase": None}
        m = _NAME.match(str(name))
        if not m or m.group("group") not in self.ids:
            return out
        g = self.group(m.group("group"))
        ent = m.group("entity")
        out.update(group=g.id, kind=g.per)
        if g.per == "kinase":
            out["kinase"] = ent
        elif g.per == "site" and ent and "_" in ent:
            out["protein"], out["psite"] = ent.split("_", 1)
        elif g.per == "protein":
            out["protein"] = ent
        elif g.per == KNOT and ent:  # V71: <tf>|[<condition>|]k<i>, the latent TF
            out["protein"] = ent.split("|", 1)[0]
        elif g.per == EDGE and ent and "|" in ent and g.where == "regulators":  # λ option 4: <target>|<TF>
            out["protein"] = ent.split("|", 1)[0]  # the target; the TF is the name's second part
        elif g.per == EDGE and ent and "|" in ent:  # λ option 4: <protein>_<site>|<kinase> of site_kinases
            row, out["kinase"] = ent.split("|", 1)
            if "_" in row:
                out["protein"], out["psite"] = row.split("_", 1)
        return out


def edge_groups(mech) -> tuple:
    """The θ groups of the edge sets with fitted weights (λ option 4): ``v_<set>`` per edge, ``kappa_<set>``."""
    from phoskintime.networkmodel.model import edges as _edges

    out = []
    for e in _edges.estimated(mech):
        out.append(Group(id=e.weight_group, per=EDGE, sbml=e.weight_group, unit="dimensionless",
                         tags=("edge_weight", "nonnegative"), label=f"edge weight ({e.id}, before normalising)",
                         where=e.id))
        out.append(Group(id=e.kappa_group, per="global", sbml=e.kappa_group, unit="dimensionless",
                         tags=("concentration", "nonnegative"), label=f"Dirichlet concentration ({e.id})"))
    return tuple(out)


def latent_groups(mech) -> tuple:
    """V71: the latent TFs' knot values (``data_drive_fallback = "latent"``, ``model.latent_tf``): one positive,
    dimensionless parameter per fitted knot, on the log coordinate. Only on a run's copy of its mechanism."""
    if not getattr(mech, "latent_tf", False):
        return ()
    from phoskintime.networkmodel.model import latent_tf as L

    return (Group(id=L.GROUP, per=KNOT, sbml=L.SBML, unit="dimensionless", tags=("latent_tf", "nonnegative"),
                  label=f"latent TF knot value, {L.LABEL}", parameterisation="log"),)


@lru_cache(maxsize=1)
def _default() -> ParameterTable:
    from phoskintime.networkmodel.model import mechanism as _m

    return ParameterTable.of(_m.load(_m.MODELS_DIR / "distributive.toml"))


def table_of(obj=None, *, aux=()) -> ParameterTable:
    """The table of a System or Mechanism (``obj.mechanism`` or ``obj`` itself), else the shipped table; plus the
    smoothing strengths named in ``aux`` (e.g. the slices of θ)."""
    from phoskintime.networkmodel.model.mechanism import Mechanism

    mech = obj if isinstance(obj, Mechanism) else getattr(obj, "mechanism", None)
    t = ParameterTable.of(mech) if isinstance(mech, Mechanism) else ParameterTable.default()
    return t.with_aux(aux) if aux else t
