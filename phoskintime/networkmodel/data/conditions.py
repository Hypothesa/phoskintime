"""Experimental conditions of one fit: the condition set, its per-condition models and the objective summed over
them (GitHub issue #82).

A **condition** is one experiment of the input set: its own observations, its own kinase drive, its own initial
state and its own declared perturbations. The kinetic parameters are **shared** by every condition -- that is the
owner's decision of 2026-12-02 on this issue: *all kinetic parameters shared; each condition has its own data,
kinase drives and initial state, plus declared perturbations (e.g. a kinase inhibited to a fraction, a gene knocked
down) applied as known changes. Nothing new is fitted.* So θ keeps the layout a single-condition run has, and this
module adds no parameter to it.

Without a conditions table an input set is one implicit condition (``DEFAULT_CONDITION``) and everything behaves
exactly as it did: ``MultiConditionObjective`` over that one condition returns, bit for bit, what
``phoskintime.networkmodel.fit.objective_np.Objective`` returns (tests/test_multicondition.py).

What a condition owns, and where it comes from:

======================  =====================================================================================
per condition           built from
======================  =====================================================================================
observations            the rows of the protein/phospho/mRNA tables with that ``condition`` (``split``)
time axis               the union of that condition's own observation times and the baseline times (``axis``)
kinase drive            that condition's own protein fold changes (``KinaseInput`` on its rows)
initial state           that condition's own baseline rows (``System.set_initial_conditions``)
perturbations           the ``perturbation`` cell of the conditions table (``parse_perturbations``)
======================  =====================================================================================

A perturbation is **not** a second vocabulary: it is a
``phoskintime.networkmodel.sim.experiments.Perturbation``, the same intervention the experiment bundle and the
Explorer panels use, and the structural ones are read by the very parser the panels use
(``phoskintime.networkmodel.sim.panels_bundle.structural_spec``). They reach the model as parameter and drive
overrides on a ``System`` of the condition's own (``System.private``), never as a copy of the right-hand side:

======================  =====================================================================================
kind                    how the condition applies it
======================  =====================================================================================
``inhibit``/``knockout``  ``c_k`` of the kinase is multiplied by ``1 - fraction`` after every parameter update
``knockdown``             ``A_i`` of the gene is multiplied by ``1 - fraction`` after every parameter update
``set``                   the named group's entry is set to ``value`` after every parameter update
``remove_edge``           the weight leaves ``W_global`` / ``tf_mat`` once, before the condition's SBML is built
``pulse``                 the condition's drive relaxes to 1 after ``t_off`` with time constant ``tau``
======================  =====================================================================================

``t_on``/``t_off`` windows of ``inhibit``, ``knockdown`` and ``set`` are **not** applied here (the fit's objective
has no timed parameter change); a condition that declares one is refused, with the experiment bundle named as the
place that runs it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace

import numpy as np

#: The condition every observation belongs to when the input set declares none (issue #82: "Today's data form one
#: condition, 'default'").
DEFAULT_CONDITION = "default"
#: Perturbation kinds applied to the parameters after every update (the rest are applied once, at setup).
PARAMETER_KINDS = ("inhibit", "knockout", "knockdown", "set")
def set_groups(table=None) -> tuple:
    """The parameter groups a ``set`` perturbation may name (``set:<group>@<entity>=<value>``, e.g.
    ``set:D_i@PRKCA=0.3``): the groups of the parameter table with one parameter per protein or per kinase."""
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    return tuple(g.id for g in (table or ParameterTable.default()).groups if g.per in ("protein", "kinase"))


#: The shipped table's ``set`` groups (see ``set_groups``).
SET_GROUPS = set_groups()


# --------------------------------------------------------------------------------------------------------------------
# the conditions table
# --------------------------------------------------------------------------------------------------------------------
def parse_perturbations(text, *, dose=None, what: str = "a condition") -> tuple:
    """The perturbations a conditions-table cell declares, as ``Perturbation`` objects.

    Two written forms, both of the one experiment vocabulary
    (``phoskintime.networkmodel.sim.experiments.Perturbation``):

    - **compact**, one entry per ``;`` (or ``,``), as the Explorer's panels spell them:

      =========================  ====================================================================
      entry                      what it is
      =========================  ====================================================================
      ``inhibit:MAPK1@0.5``      the kinase MAPK1 inhibited to 50 % of its catalytic gain
      ``knockout:MAPK1``         the same with fraction 1
      ``knockdown:ABL2@0.7``     the gene ABL2's basal transcription reduced by 70 %
      ``set:D_i@ABL2=0.3``       the named parameter of the named entity set to 0.3
      ``pulse:EGFR@30/60``       the stimulus of EGFR withdrawn at 30 min, relaxing with tau 60 min (both required)
      ``MAPK1->EGFR_T_693``      the kinase MAPK1 leaves that site's inflow
      ``tf:MYC->ABL2``           the TF MYC leaves that gene's TF input
      =========================  ====================================================================

      A kind that takes a number and carries no ``@`` takes the row's ``dose``.

    - **JSON**, a list of perturbation objects (every field of ``Perturbation``), for anything the compact form
      does not spell: ``[{"kind": "inhibit", "target": "MAPK1", "fraction": 0.5}]``.

    Args:
        text (str | None): The cell; empty means no perturbation.
        dose (float | None): The row's ``dose``, used by an entry that names no number.
        what (str): What to name in an error message (the condition).

    Returns:
        tuple: The ``Perturbation`` objects, in the order written.

    Raises:
        SpecError: On an entry this vocabulary cannot read, or one with a ``t_on``/``t_off`` window (the fit has no
            timed parameter change; run it as an experiment bundle instead).
    """
    import json

    from phoskintime.networkmodel.sim.experiments import KINDS, Perturbation, SpecError

    cell = str("" if text is None or (isinstance(text, float) and np.isnan(text)) else text).strip()
    if not cell:
        return ()
    if cell.startswith("[") or cell.startswith("{"):
        try:
            raw = json.loads(cell)
        except json.JSONDecodeError as exc:
            raise SpecError(f"{what}: the perturbation cell is neither the compact form nor JSON ({exc})") from None
        items = raw if isinstance(raw, list) else [raw]
        out = tuple(Perturbation(**item) for item in items)
    else:
        parts = [p.strip() for chunk in cell.split(";") for p in chunk.split(",") if p.strip()]
        out = tuple(p for part in parts for p in _compact(part, dose=dose, what=what))
    for p in out:
        if p.kind in PARAMETER_KINDS and (p.t_on is not None or p.t_off is not None):
            raise SpecError(f"{what}: {p.kind} {p.target} declares a time window (t_on/t_off); a condition's "
                            "perturbation holds for the whole time course. A drug added and washed out is an "
                            "experiment, not a condition: run it with `phoskintime.networkmodel.sim` (the "
                            "experiment bundle), which applies timed parameter changes.")
        if p.kind not in KINDS:  # (Perturbation checks this too; kept so the message names the condition)
            raise SpecError(f"{what}: unknown perturbation kind {p.kind!r}")
    return out


def _compact(entry: str, *, dose, what: str) -> tuple:
    """One compact entry of ``parse_perturbations`` (see its table)."""
    from phoskintime.networkmodel.sim.experiments import Perturbation, SpecError

    low = entry.lower()
    if "->" in entry or low.startswith("pulse:"):  # the structural forms, read by the panels' own parser
        from phoskintime.networkmodel.sim.panels_bundle import structural_spec

        try:
            return tuple(p for _vid, _label, perts in structural_spec(entry) for p in perts)
        except ValueError as exc:
            raise SpecError(f"{what}: {exc}") from None
    kind, sep, body = (s.strip() for s in entry.partition(":"))
    if not sep:
        raise SpecError(f"{what}: {entry!r} is not a perturbation; write '<kind>:<target>[@<number>]', "
                        "'<kinase>-><gene>_<site>', 'tf:<tf>-><gene>' or 'pulse:<kinase>@<t_off>/<tau>'")
    # "<group>@<entity>=<value>" keeps its entity in the target; "<target>@<number>" does not
    target, number = ((body.rpartition("=")[0].strip(), body.rpartition("=")[2].strip()) if "=" in body
                      else tuple(s.strip() for s in body.partition("@"))[::2])
    value = None
    if number:
        try:
            value = float(number)
        except ValueError:
            raise SpecError(f"{what}: {entry!r} has no number after '@'") from None
    elif dose is not None and not (isinstance(dose, float) and np.isnan(dose)):
        value = float(dose)
    kind = kind.lower()
    if kind == "knockout":
        return (Perturbation("knockout", target, fraction=1.0),)
    if kind in ("inhibit", "knockdown"):
        if value is None:
            raise SpecError(f"{what}: {entry!r} needs a fraction, as '{kind}:{target}@0.5' or in the row's dose")
        return (Perturbation(kind, target, fraction=value),)
    if kind == "set":
        if value is None:
            raise SpecError(f"{what}: {entry!r} needs a value, as 'set:D_i@{target or 'GENE'}=0.3'")
        return (Perturbation("set", target, value=value),)
    raise SpecError(f"{what}: unknown perturbation kind {kind!r} in {entry!r}")


@dataclass(frozen=True)
class Condition:
    """One experimental condition of the fit.

    Attributes:
        id (str): Its identifier (the ``condition`` of the table and of the observations).
        stimulus (str): Free text: what was given.
        perturbations (tuple): The declared interventions (``parse_perturbations``).
        dose (float | None): The number of the row, when it has one.
        description (str): Free text.
        extra (dict): The table's further columns (extensible columns), unchanged.
    """

    id: str
    stimulus: str = ""
    perturbations: tuple = ()
    dose: float | None = None
    description: str = ""
    extra: dict = field(default_factory=dict)


def conditions_of(table, *, observed=()) -> tuple:
    """The conditions of an input set, as ``Condition`` objects.

    Args:
        table (pd.DataFrame | None): ``Dataset.conditions``; None means one implicit condition.
        observed (Iterable[str]): The condition ids the observations carry (used when there is no table).

    Returns:
        tuple: One ``Condition`` per declared id, in the table's order; ``(Condition(DEFAULT_CONDITION),)`` when
        there is no table and the observations name no condition.
    """
    if table is None or not len(table):
        ids = list(dict.fromkeys(str(c) for c in observed)) or [DEFAULT_CONDITION]
        return tuple(Condition(i) for i in ids)
    known = {"condition", "stimulus", "perturbation", "dose", "description"}
    out = []
    for row in table.to_dict("records"):
        cid = str(row["condition"])
        dose = row.get("dose")
        dose = None if dose is None or (isinstance(dose, float) and np.isnan(dose)) else float(dose)
        out.append(Condition(id=cid, stimulus=str(row.get("stimulus", "") or ""),
                             perturbations=parse_perturbations(row.get("perturbation", ""), dose=dose,
                                                               what=f"condition {cid}"),
                             dose=dose, description=str(row.get("description", "") or ""),
                             extra={k: v for k, v in row.items() if k not in known}))
    return tuple(out)


def split(df, condition: str):
    """The rows of an observation table that belong to ``condition``.

    A table without a ``condition`` column is one implicit condition: every row belongs to it. The ``condition``
    column is dropped from the result, so the frame is the shape every consumer already expects.

    Args:
        df (pd.DataFrame | None): protein, phospho or mRNA observations.
        condition (str): The condition id.

    Returns:
        pd.DataFrame: The condition's rows (a copy, index reset).
    """
    if df is None:
        return df
    if "condition" not in df.columns:
        return df.copy()
    out = df.loc[df["condition"].astype(str) == str(condition)].drop(columns=["condition"])
    return out.reset_index(drop=True)


def per_condition(df, transform):
    """``transform`` applied to each condition's rows on their own, the rows back in their original order.

    For a step that reads a series across its rows (``normalize_fc_steady`` divides each series by its value at
    t = 0): with several conditions each condition's series is its own. A table without a ``condition`` column, or
    with one condition, is ``transform(df)`` itself.

    Args:
        df (pd.DataFrame | None): An observation table.
        transform (Callable): Table -> table; it may drop rows and must keep the index of the rows it keeps.

    Returns:
        pd.DataFrame | None: The transformed rows.
    """
    import pandas as pd

    if df is None or "condition" not in df.columns or df["condition"].astype(str).nunique() < 2:
        return df if df is None else transform(df)
    keys = df["condition"].astype(str)
    parts = [transform(df[keys == c]) for c in dict.fromkeys(keys)]
    return pd.concat(parts).sort_index(kind="stable")


def axis(frames, *, dense=(), extra=()) -> np.ndarray:
    """The time axis a condition is solved on: the union of its observation times and the dense output points.

    Args:
        frames (Iterable[pd.DataFrame | None]): The condition's observation tables.
        dense (array-like): The dense output grid (the run's own grid; empty for the observation times alone).
        extra (array-like): Further times that must be on the axis (the baseline times of the observables).

    Returns:
        np.ndarray: The sorted, unique times.
    """
    times = [np.asarray(dense, float).ravel(), np.asarray(extra, float).ravel()]
    for df in frames:
        if df is not None and len(df):
            times.append(np.asarray(df["time"].to_numpy(), float))
    return np.unique(np.concatenate([t for t in times if t.size]))


# --------------------------------------------------------------------------------------------------------------------
# a condition's model
# --------------------------------------------------------------------------------------------------------------------
def _entity_index(sys_obj, kind: str, name: str) -> int:
    """The row of ``name`` in the kinase list (``kind`` "kinase") or the protein list, or -1."""
    idx = sys_obj.idx
    names = list(idx.kinases) if kind == "kinase" else list(idx.proteins)
    upper = [str(n).upper() for n in names]
    key = str(name).upper()
    return upper.index(key) if key in upper else -1


def structural_setup(sys_obj, perturbations) -> dict:
    """Apply a condition's structural perturbations to its own ``System``: remove the named edges from
    ``W_global`` / ``tf_mat`` and rebuild the CSR buffers the model is written from.

    Called once per condition, before its SBML model exists, so the removal is in the model itself (no RHS copy).
    ``remove_edge`` has the meaning of the in-silico experiment's (``sim.experiments``; KNOWN_ISSUES V56, V61, owner
    decision 2026-12-20): by default the removed edge's contribution is lost (a knockout of the interaction): the
    other weights of its row and a TF input's degree ``tf_deg`` stay as they are. With ``renormalise = true`` the
    other edges of the row take over its share: each remaining weight × Σ_row |w| / Σ_rest |w| (signs kept, the
    row's Σ|w| and so the TF degree kept); an edge that is the only one of its row, or whose other edges all have
    weight 0, is refused. Under λ option 4 (``fit.dirichlet``) a removed edge is recorded in
    ``sys_obj.removed_edges`` so that ``System.update`` never writes it back; ``renormalise`` on a fitted (λ-4) row
    is refused (its weights are rebuilt from the shares at every update).

    Args:
        sys_obj (System): The condition's own System (``System.private``).
        perturbations (Iterable): The condition's perturbations; only ``remove_edge`` acts here.

    Returns:
        dict: ``{"edges_removed": n, "entries": [...]}``.

    Raises:
        SpecError: An edge whose kinase/site or TF/gene the network does not have, or a ``renormalise`` that no
            other edge can take over.
    """
    from phoskintime.networkmodel.sim.experiments import SpecError

    entries = []
    idx = sys_obj.idx
    site_rows = {(str(g).upper(), str(s)): int(idx.offset_s[i]) + j
                 for i, g in enumerate(idx.proteins) for j, s in enumerate(idx.sites[i])}
    removed = {k: set(v) for k, v in (getattr(sys_obj, "removed_edges", None) or {}).items()}
    for p in perturbations:
        if p.kind != "remove_edge":
            continue
        if p.kinase and p.site:
            gene, _, site = str(p.site).rpartition("_")  # "<gene>_<residue>_<position>" as the panels spell it
            gene, residue = gene.rpartition("_")[0] or gene, gene.rpartition("_")[2]
            row = site_rows.get((gene.upper(), f"{residue}_{site}"))
            col = _entity_index(sys_obj, "kinase", p.kinase)
            if row is None or col < 0 or sys_obj.W_global[row, col] == 0.0:
                raise SpecError(f"remove_edge: the network has no edge {p.kinase} -> {p.site} (an edge whose weight "
                                "is already zero is not in the model either)")
            sys_obj.W_global = _remove(sys_obj.W_global, row, col, p, "site_kinases", sys_obj,
                                       f"{p.kinase} -> {p.site}", "kinase of the site")
            removed.setdefault("site_kinases", set()).add((int(row), int(col)))
            entries.append(f"{p.kinase}->{p.site}" + (" (renormalised)" if p.renormalise else ""))
        else:
            # the TF matrix is (targets x TFs), both indexed by idx.p2i (BuildMatrix.build_tf_matrix)
            row = _entity_index(sys_obj, "protein", p.gene)
            col = _entity_index(sys_obj, "protein", p.tf)
            if row < 0 or col < 0 or sys_obj.tf_mat[row, col] == 0.0:
                raise SpecError(f"remove_edge: the network has no TF edge {p.tf} -> {p.gene} (an edge whose weight "
                                "is already zero is not in the model either)")
            sys_obj.tf_mat = _remove(sys_obj.tf_mat, row, col, p, "regulators", sys_obj, f"tf {p.tf} -> {p.gene}",
                                     "TF of the gene")
            removed.setdefault("regulators", set()).add((int(row), int(col)))
            entries.append(f"tf:{p.tf}->{p.gene}" + (" (renormalised)" if p.renormalise else ""))
    if entries:
        sys_obj.removed_edges = {k: frozenset(v) for k, v in removed.items()}
        _refresh_buffers(sys_obj)
    return {"edges_removed": len(entries), "entries": entries}


def _remove(matrix, row: int, col: int, p, edge_set: str, sys_obj, edge: str, only: str):
    """``matrix`` without the edge (row, col); with ``p.renormalise`` the row's other edges scaled by
    Σ_row |w| / Σ_rest |w| (``structural_setup``)."""
    from phoskintime.networkmodel.sim.experiments import SpecError

    M = matrix.tolil()
    if p.renormalise:
        fitted = {r["row"] for r in ((getattr(sys_obj, "dirichlet", None) or {}).get(edge_set) or {}).get("rows", ())}
        if row in fitted:
            raise SpecError(f"remove_edge {edge} with renormalise: the row's weights are fitted shares (λ option 4, "
                            "fit.dirichlet) and are rebuilt from them at every parameter update, so a condition "
                            "cannot rescale them; remove it without renormalise (its contribution is lost), or run "
                            "the renormalised removal as an in-silico experiment (phoskintime simulate)")
        values = {int(c): float(v) for c, v in zip(M.rows[row], M.data[row])}
        rest = {c: v for c, v in values.items() if c != col and v != 0.0}
        if not rest:
            raise SpecError(f"remove_edge {edge} with renormalise: it is the only {only}, so no other edge can take "
                            "over its share; remove it without renormalise (its contribution is lost)")
        factor = sum(abs(v) for v in values.values()) / sum(abs(v) for v in rest.values())
        for c, v in rest.items():
            M[row, c] = v * factor
    M[row, col] = 0.0
    return M.tocsr()


def _refresh_buffers(sys_obj) -> None:
    """Rebuild the CSR buffers after a matrix of the System changed. The TF in-degree ``tf_deg`` is kept: a removed
    edge's contribution is lost (or, renormalised, taken over within the row's Σ|w|), never renormalised away
    (KNOWN_ISSUES V61)."""
    W = sys_obj.W_global.tocsr()
    sys_obj.W_indptr = W.indptr.astype(np.int32, copy=False)
    sys_obj.W_indices = W.indices.astype(np.int32, copy=False)
    sys_obj.W_data = W.data.astype(np.float64, copy=False)
    TF = sys_obj.tf_mat.tocsr()
    sys_obj.TF_indptr = TF.indptr.astype(np.int32, copy=False)
    sys_obj.TF_indices = TF.indices.astype(np.int32, copy=False)
    sys_obj.TF_data = TF.data.astype(np.float64, copy=False)
    sys_obj._sbml_model = None  # the model is written from these buffers; it is rebuilt on the next simulation


def pulse_drive(sys_obj, perturbations) -> int:
    """Withdraw the stimulus of every ``pulse`` perturbation from the condition's drive knots.

    The knot of a pulsed kinase at a time after ``t_off`` becomes ``1 + (v(t_off) - 1) exp(-(t - t_off) / tau)``,
    with ``v(t_off)`` its drive at the withdrawal time -- the relaxation ``experiments.apply_structure`` writes into
    the SBML. Applied to the knots, so the condition's model carries it with no rule rewriting.

    Args:
        sys_obj (System): The condition's own System.
        perturbations (Iterable): Its perturbations; only ``pulse`` acts here.

    Returns:
        int: How many drives were changed.
    """
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    n = 0
    for p in perturbations:
        if p.kind != "pulse":
            continue
        row = _entity_index(sys_obj, "kinase", p.target)
        if row < 0:
            from phoskintime.networkmodel.sim.experiments import SpecError

            raise SpecError(f"pulse: no kinase drive {p.target}; kinases: {', '.join(map(str, sys_obj.idx.kinases))}")
        grid = np.asarray(sys_obj.kin_grid, float)
        values = np.asarray(sys_obj.kin_Kmat, float).copy()
        at_off = float(KinaseDrive(grid, values).evaluate(float(p.t_off))[row])
        after = grid > float(p.t_off)
        values[row, after] = 1.0 + (at_off - 1.0) * np.exp(-(grid[after] - float(p.t_off)) / float(p.tau))
        sys_obj.kin_Kmat = np.ascontiguousarray(values, dtype=np.float64)
        sys_obj.kin.Kmat = sys_obj.kin_Kmat
        sys_obj._sbml_model = None
        n += 1
    return n


def parameter_overrides(sys_obj, perturbations) -> tuple:
    """The condition's parameter perturbations, resolved to ``(group, row, factor, value)`` once.

    ``factor`` multiplies the fitted value (``inhibit``, ``knockout``, ``knockdown``); ``value`` replaces it
    (``set``). Resolved against the System's own index, so applying them costs one multiplication per evaluation.

    Args:
        sys_obj (System): The condition's own System.
        perturbations (Iterable): Its perturbations.

    Returns:
        tuple: ``(group, row, factor, value)`` per parameter perturbation.

    Raises:
        SpecError: A target the model does not have, or a ``set`` without a known group.
    """
    from phoskintime.networkmodel.sim.experiments import SpecError

    out = []
    from phoskintime.networkmodel.model.parameter_table import table_of

    table = table_of(sys_obj)
    groups = set_groups(table)
    for p in perturbations:
        if p.kind not in PARAMETER_KINDS:
            continue
        if p.kind in ("inhibit", "knockout"):  # the kinase's gain (the group tagged kinase_gain)
            row = _entity_index(sys_obj, "kinase", p.target)
            if row < 0:
                raise SpecError(f"{p.kind}: {p.target} is not a kinase of the model")
            out.append((table.one("kinase_gain").id, row, 1.0 - float(p.fraction), None))
        elif p.kind == "knockdown":  # the gene's synthesis (the group tagged synthesis)
            row = _entity_index(sys_obj, "protein", p.target)
            if row < 0:
                raise SpecError(f"knockdown: {p.target} is not a gene of the model")
            out.append((table.one("synthesis").id, row, 1.0 - float(p.fraction), None))
        else:  # set:<group>@<entity>=<value>
            group, _, entity = str(p.target).partition("@")
            group = group.strip()
            if group not in groups:
                raise SpecError(f"set: {group!r} is not a parameter group ({', '.join(groups)}); write "
                                "'set:<group>@<entity>=<value>'")
            row = _entity_index(sys_obj, table.group(group).per, entity.strip())
            if row < 0:
                raise SpecError(f"set: {entity!r} is not an entity of the model")
            out.append((group, row, None, float(p.value)))
    return tuple(out)


def apply_overrides(sys_obj, overrides) -> None:
    """Apply resolved parameter overrides to the System's current parameters, in place.

    Called inside the condition's ``hold()``, right after ``update``, so the simulation that follows integrates the
    condition's own values.
    """
    for group, row, factor, value in overrides:
        arr = getattr(sys_obj, group)
        arr[row] = float(arr[row]) * float(factor) if value is None else float(value)


def condition_system(net, condition: Condition, *, frames, times, log=None):
    """A ``System`` of this condition's own: its drive, its initial state and its perturbations.

    The topology is the fit's (the matrices are shared until a removed edge copies one), every parameter array is
    the condition's own copy (``System.private``), so conditions can be simulated side by side.

    Args:
        net (SimpleNamespace): ``PosteriorObjective.build_run_system``'s result.
        condition (Condition): The condition.
        frames (dict): Its observation tables: ``prot``, ``rna``, ``pho`` and ``prot_raw`` (the unfiltered protein
            rows the drive is built from).
        times (Mapping): The run's time grids ("protein", "rna", "phospho").
        log (logging.Logger | None): Logger.

    Returns:
        tuple: ``(System, overrides, report)``.
    """
    from phoskintime.networkmodel.model.network import KinaseInput

    sys_obj = net.sys.private()
    idx = sys_obj.idx
    drive_rows = frames["prot_raw"]
    drive_rows = drive_rows[drive_rows["protein"].isin(idx.kinases)].copy()
    mech = getattr(sys_obj, "mechanism", None)
    from phoskintime.networkmodel.data import io as _io

    sys_obj.kin = KinaseInput(idx.kinases, drive_rows, grid=np.asarray(times["protein"], float),
                              inputs=(mech.inputs.get("kinase_drive") if mech is not None else None),
                              sites=frames.get("pho_raw"), kinase_beta=getattr(net, "kin_beta_map", None),
                              site_beta=dict(_io.KINOPT_SITE_BETA), proteins=idx.proteins, log=log,
                              site_driven=getattr(idx, "site_driven_kinases", ()))
    sys_obj.kin_grid = np.ascontiguousarray(sys_obj.kin.grid, dtype=np.float64)
    sys_obj.kin_Kmat = np.ascontiguousarray(sys_obj.kin.Kmat, dtype=np.float64)
    sys_obj._sbml_model = None
    drives = getattr(net, "tf_drives", None) or {}
    if condition.id in drives:  # the condition's own data-driven TFs (KNOWN_ISSUES V58; several conditions only)
        from phoskintime.networkmodel.data.tf_orphans import attach_tf_drive

        attach_tf_drive(sys_obj, idx, drives[condition.id])
    if getattr(net.sys, "tf_latent_spec", None):  # V71: this condition's latent curves (or the shared one)
        from phoskintime.networkmodel.model.latent_tf import for_condition

        sys_obj.tf_latent_drive = for_condition(net.sys.tf_latent_spec, condition.id)
    report = structural_setup(sys_obj, condition.perturbations)
    report["pulses"] = pulse_drive(sys_obj, condition.perturbations)
    sys_obj._ic_data = None  # a private System carries the fit's; this condition attaches its own rows
    sys_obj.custom_y0 = None
    if getattr(net.sys, "_ic_data", None) is not None:
        sys_obj.attach_initial_condition_data(df_prot=frames["prot"], df_rna=frames["rna"], df_pho=frames["pho"])
        sys_obj.set_initial_conditions()
    overrides = parameter_overrides(sys_obj, condition.perturbations)
    report.update({"condition": condition.id, "overrides": len(overrides),
                   "drive_kinases_with_data": int(drive_rows["protein"].nunique())})
    if log is not None:
        log.info("[Conditions] %s: %d observation row(s), %d parameter override(s), %d removed edge(s), %d pulse(s)",
                 condition.id, sum(len(frames[k]) for k in ("prot", "rna", "pho")), len(overrides),
                 report["edges_removed"], report["pulses"])
    return sys_obj, overrides, report


# --------------------------------------------------------------------------------------------------------------------
# the objective over the conditions
# --------------------------------------------------------------------------------------------------------------------
class MultiConditionObjective:
    """The objective of a fit over several conditions: the data terms summed, the prior term once.

    Each condition is solved on its own time axis with its own drive, initial state and declared perturbations, and
    contributes its own data term through ``phoskintime.networkmodel.fit.objective_np.Objective`` -- the single-condition
    objective, unchanged, on that condition's arrays. The prior and the σ prior belong to the parameters, not to a
    condition, so they are added once.

    Over one condition whose observations are the whole input set and whose perturbation list is empty, this returns
    exactly what ``Objective(problem)`` returns: the same arrays, the same solve, the same sum.

    Attributes:
        parts (tuple): ``(condition id, Objective, overrides)`` per condition.
        conditions (tuple): The ``Condition`` objects.
    """

    def __init__(self, problem, conditions=None, *, prior_off: bool = False, log=None):
        """Build one per-condition objective.

        Args:
            problem (Problem): The estimation problem (θ layout, bounds, prior; built from the pooled observations).
            conditions (Iterable[Condition] | None): The conditions; None reads them from the problem's network
                (``net.conditions``), else one implicit condition.
            prior_off (bool): Drop the prior term (the data term alone).
            log (logging.Logger | None): Logger.
        """
        from phoskintime.networkmodel.data.baselines import baseline_index
        from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
        from phoskintime.networkmodel.fit.objective_np import Objective

        net = problem.net
        self.problem = problem
        self.prior_off = bool(prior_off)
        if conditions is None:
            conditions = getattr(net, "conditions", None) or conditions_of(None)
        self.conditions = tuple(conditions)
        tp = problem.settings["time_points"]
        parts, self.reports = [], []
        for cond in self.conditions:
            frames = {"prot": split(net.df_prot, cond.id), "rna": split(net.df_rna, cond.id),
                      "pho": split(net.df_pho, cond.id), "prot_raw": split(net.df_prot_raw, cond.id),
                      **({"pho_raw": split(net.df_pho_raw, cond.id)} if getattr(net, "df_pho_raw", None) is not None
                         else {})}
            grid = axis((frames["prot"], frames["rna"], frames["pho"]),
                        dense=self._dense(problem, len(self.conditions)),
                        extra=[t for v in (getattr(net.sys, "baseline_times", None) or {}).values() for t in
                               np.atleast_1d(v)])
            sys_c, overrides, report = condition_system(net, cond, frames=frames, times=tp, log=log)
            ld = prepare_fast_loss_data(net.idx, frames["prot"], frames["rna"], frames["pho"], grid)
            for key, layer in (("prot_base_idx", "protein"), ("rna_base_idx", "rna"), ("pho_base_idx", "phospho")):
                ld[key] = baseline_index(grid, layer, net.sys.baseline_times)
            sub = SimpleNamespace(sys=sys_c, prior=problem.prior, lambdas=problem.lambdas, loss_data=ld,
                                  solver_times=np.asarray(grid, float), data_mode=problem.data_mode,
                                  layout=problem.layout, noise=problem.noise)
            part = Objective(sub, prior_off=True)
            if overrides:
                # the condition's known parameter changes, applied between every parameter update and the solve
                # (``Objective.param_hook``). Set once and kept, so *every* use of this objective -- its value, its
                # trajectory, its residual table -- is the condition's, not the unperturbed model's.
                part.param_hook = partial(apply_overrides, sys_c, overrides)
            parts.append((cond.id, part, overrides))
            self.reports.append(report | {"n_times": int(grid.size),
                                          "n_obs": {k: int(len(frames[k])) for k in ("prot", "rna", "pho")}})
        self.parts = tuple(parts)
        # the prior and the σ prior of the parameters, evaluated once (never a per-condition term)
        self._prior = Objective(SimpleNamespace(sys=net.sys, prior=problem.prior, lambdas=problem.lambdas,
                                                loss_data=problem.loss_data, solver_times=problem.solver_times,
                                                data_mode=problem.data_mode, layout=problem.layout,
                                                noise=problem.noise), prior_off=prior_off)

    @staticmethod
    def _dense(problem, n_conditions: int):
        """The output points added to every condition's own observation times.

        With one condition: the problem's own grid -- the union of the run's three time grids -- so the axis, and
        with it every number, is exactly the single-condition one (the bit-identity rail of issue #82). With
        several: none, so each condition is solved on the union of **its own** observation times and the baseline
        times, which is what the issue asks for ("one time axis per condition"). A condition measured at fewer
        times is solved at fewer output points; CVODE steps adaptively between them either way.
        """
        return np.asarray(problem.solver_times, float) if n_conditions == 1 else ()

    def terms(self, theta) -> dict:
        """objective, data_term, prior_term and the breakdown (per condition and summed) at raw ``theta``."""
        theta = np.asarray(theta, dtype=float)
        data, br = 0.0, {}
        for cid, obj, _overrides in self.parts:
            t = obj.terms(theta)
            data += float(t["data_term"])
            br[cid] = t["breakdown"]
            for key, value in t["breakdown"].items():
                if isinstance(value, float) and not key.startswith(("sigma_", "n_")):
                    br[key] = br.get(key, 0.0) + value
        prior_term = 0.0
        if not self.prior_off:
            prior_term = float(self._prior.prior_terms(theta, br))
        return {"objective": data + prior_term, "data_term": data, "prior_term": prior_term, "breakdown": br,
                "per_condition": {cid: dict(br[cid]) for cid, _o, _ov in self.parts}}

    def value(self, theta) -> float:
        """The objective at raw ``theta``."""
        return float(self.terms(theta)["objective"])

    # ---- the interface of the single-condition objective ---------------------------------------------------
    @property
    def sys(self):
        """The shared System (the parameters; every condition simulates its own, ``parts``)."""
        return self.problem.net.sys

    def trajectory(self, theta):
        """Refused: there is one trajectory per condition. Take ``parts[i][1].trajectory(theta)``."""
        raise NotImplementedError(
            f"this problem has {len(self.parts)} conditions ({', '.join(c.id for c in self.conditions)}), so it has "
            "one trajectory per condition: use parts[i][1].trajectory(theta) for the condition you mean, or "
            "MultiConditionObjective.terms(theta) for the objective (issue #82).")

    def residual_table(self, theta) -> dict:
        """Refused for the same reason as ``trajectory``; each condition's objective has its own."""
        raise NotImplementedError(
            "a multi-condition problem has one residual table per condition: use parts[i][1].residual_table(theta) "
            "(issue #82).")

    def report(self) -> dict:
        """What each condition contributes: its time axis, its observation counts and its perturbations."""
        return {"conditions": [dict(r) for r in self.reports],
                "shared_parameters": int(self.problem.n_model),
                "condition_specific_parameters": 0}
