"""SBGN-ML maps of a PhosKinTime model, written with libsbgnpy (R3, owner decision PHASE_FINAL_ADD4).

Two maps per model, built from the reaction plan of ``phoskintime.networkmodel.exchange.sbml.make_plan`` (every model family 0, 1,
2 and 4), each with a deterministic grid layout (every glyph has a bounding box) and validated with libsbgnpy:

- **Process Description** (``<stem>_pd.sbgn``, SBGN PD L1V2.1): one entity pool node per SBML species and one process
  node per SBML reaction.

  ================================  ===========================================================================
  plan                              SBGN PD
  ================================  ===========================================================================
  mRNA ``R_<gene>``                 nucleic acid feature "<gene>", unit of information "mt:mRNA"
  protein form ``P``/``X``/``M``    macromolecule "<gene>" with one state variable per site ("P" modified, empty
                                    unmodified; distributive and saturation: the form's own site only; sequential:
                                    the first j sites of the chain; combinatorial: the pattern's bits)
  generated form ``F``              macromolecule "<gene>" with one state variable per site: the site's state in the
                                    form (``me2``; empty unmodified; model.form_table)
  kinase drive ``K_<kinase>``       macromolecule "<kinase>", unit of information "ct:kinase drive"
  free kinase ``Kfree_<kinase>``    macromolecule "<kinase>", unit of information "ct:free kinase" ([[complexes]])
  complex ``Cx_<k>_<form>_<site>``  complex of two macromolecules: the kinase and the substrate's form (its modified
                                    sites as state variables) ([[complexes]])
  copy ``<form>_in_<compartment>``  the form's glyph inside the compartment's glyph ([[compartments]]; every glyph
                                    of a model with two or more compartments has its compartment)
  TF data drive ``TFD_<name>``      macromolecule "<name>", unit of information "ct:data drive"
  TF declared drive ``TFD_<name>``  macromolecule "<name>", unit of information "ct:declared drive" (TFOpt#31)
  reaction                          process (two ports); reactants by consumption arcs, products by production
                                    arcs; a reaction without reactants (synthesis) or products (decay) gets its own
                                    source and sink
  kinase drive as modifier          catalysis (the site's kinase drives of a modification)
  modifier of transcription         stimulation or inhibition by the sign of the TF weight in ``TFinput_<gene>``
                                    (modulation when no sign is found, and when the weight is exactly zero)
  other modifier (mRNA of a         necessary stimulation
  translation)
  ================================  ===========================================================================

- **Activity Flow** (``<stem>_af.sbgn``, SBGN AF L1V1.2): the regulatory view. Biological activity nodes for every kinase
  drive, every phosphosite ("<gene> <site>"), every gene's expression and every TF source that is a protein or a data
  drive; influence arcs kinase -> site from the site inflow ``S_<gene>_<site>`` (positive or negative influence by the
  sign of the weight) and TF source -> target expression from ``TFinput_<gene>`` (positive or negative influence by
  the sign of the weight, unknown influence when it cannot be read or is exactly zero).

Validation (``validate_map``): libsbgnpy's ``validate`` (the SBGN-ML XSD schema plus the specification rules of
``libsbgnpy.specification``) and ``validate_schematron`` (libsbgn's schematron rules of the map's language); rules
of role "error" count as errors.

Entry points: ``write_sbgn``, ``pd_map``, ``af_map``, ``validate_map``.

See Also:
    - [libsbgnpy](https://github.com/matthiaskoenig/libsbgnpy) ([König 2026](https://doi.org/10.5281/zenodo.25067948)):
      [docs](https://matthiaskoenig.github.io/libsbgnpy/)
    - [SBGN / LibSBGN](https://github.com/sbgn/libsbgn) ([Le Novère et al. 2009](https://doi.org/10.1038/nbt.1558); [van Iersel et al. 2012](https://doi.org/10.1093/bioinformatics/bts270)):
      [docs](https://sbgn.github.io/), [tutorial](https://sbgn.github.io/learning)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from phoskintime.networkmodel.exchange.sbml import sid

# ---------------------------------------------------------------------------------------------------------------------
# layout constants (deterministic grid)
# ---------------------------------------------------------------------------------------------------------------------
_EPN_W, _EPN_H = 120.0, 60.0
_PN_W = 20.0
_SS_W = 30.0
_SV_W, _SV_H = 40.0, 18.0
_COL = 220.0
_ROW = 110.0
_UNIT_W, _UNIT_H = 60.0, 16.0

# "(w) * id", or "(w) * (K_<kinase> * tf_activity_time)" / "(w) * (K_<kinase> / ck_<kinase>)" for a kinase-driven TF
_TERM = re.compile(r"\(\s*([-+0-9.eE]+)\s*\)\s*\*\s*\(?\s*([A-Za-z_][A-Za-z0-9_]*)")


def _lib():
    import libsbgnpy as L

    return L


def _terms(formula: str | None) -> dict[str, float]:
    """``{driver id: weight}`` of a weighted sum ``(w) * id + ...`` (the site inflow and TF input assignments)."""
    out: dict[str, float] = {}
    for w, name in _TERM.findall(formula or ""):
        try:
            out[name] = out.get(name, 0.0) + float(w)
        except ValueError:
            continue
    return out


def _species_roles(plan) -> dict[str, dict[str, Any]]:
    """Every species of the plan with its role: kind (mrna, protein, kinase, tf_drive), gene / name, and the
    modified sites of a protein form (``{site: True | False}``)."""
    roles: dict[str, dict[str, Any]] = {}
    for kinase in plan.kinases:
        roles[sid("K", kinase)] = {"kind": "kinase", "name": str(kinase)}
    for key in getattr(plan, "tf_drives", {}) or {}:
        roles.setdefault(key, {"kind": "tf_drive", "name": key[len("TFD_"):] if key.startswith("TFD_") else key})
    for key in getattr(plan, "declared_tf_drives", None) or {}:  # TFOpt#31: a TF without data, a declared curve
        roles.setdefault(key, {"kind": "tf_declared", "name": key[len("TFD_"):] if key.startswith("TFD_") else key})
    for key in getattr(plan, "latent_drives", None) or {}:  # V71: a latent TF (no data; a fitted curve)
        roles.setdefault(key, {"kind": "tf_latent", "name": key[len("TFD_"):] if key.startswith("TFD_") else key})
    from phoskintime.networkmodel.model.forms import forms_of_plan

    # a generated table's forms F_<gene>_<code> and their modified sites (ExportPlan.form_states, or the SBML names of
    # a model read back: app.sbgn); otherwise the mechanism file's [forms] (model.forms)
    generated = dict(getattr(plan, "form_states", None) or {})
    forms = None if generated else forms_of_plan(plan)
    for gene in plan.genes:
        sites = list(plan.sites.get(gene, []))
        roles[sid("R", gene)] = {"kind": "mrna", "gene": gene}
        if forms is None:  # generated forms (model.form_table): each site's state by name, "" unmodified
            prefix = sid("F", gene) + "_"
            for key, states in generated.items():
                if key.startswith(prefix) and key[len(prefix):].isdigit():
                    roles[key] = {"kind": "protein", "gene": gene,
                                  "state": {**{site: "" for site in sites}, **{k: str(v) for k, v in states.items()}}}
        elif forms.by_mask:
            for m in range(1 << len(sites)):
                roles[sid("M", gene, m)] = {"kind": "protein", "gene": gene,
                                            "state": {s: bool(m & (1 << j)) for j, s in enumerate(sites)}}
        else:
            roles[sid("P", gene)] = {"kind": "protein", "gene": gene, "state": {s: False for s in sites}}
            for j, site in enumerate(sites):
                if forms.sets == "prefixes":  # X_j carries the first j + 1 sites of the chain
                    state = {s: k <= j for k, s in enumerate(sites)}
                else:  # singletons: one form per site, carrying that site
                    state = {site: True}
                roles[sid("X", gene, site)] = {"kind": "protein", "gene": gene, "state": state}
    # the species templates' states (model.templates, ExportPlan.extras): a compartment copy has its form's role in
    # its compartment, a free kinase is the kinase itself, a complex holds the kinase and the substrate's form
    for key, e in (getattr(plan, "extras", None) or {}).items():
        if e["kind"] == "copy":
            roles[key] = {**roles.get(e["form"], {"kind": "protein", "gene": e["protein"], "state": {}}),
                          "compartment": e["compartment"]}
        elif e["kind"] == "enzyme":
            roles[key] = {"kind": "free_kinase", "name": e["kinase"]}
        elif e["kind"] == "species":  # a declared species ([[species]], KNOWN_ISSUES V51)
            roles[key] = {"kind": "declared", "name": (getattr(plan, "species_names", None) or {}).get(
                key, e.get("species", key)), "compartment": e["compartment"]}
        else:
            roles[key] = {"kind": "complex", "gene": e["protein"], "kinase": e["kinase"],
                          "state": dict(roles.get(e["form"], {}).get("state", {}))}
    missing = sorted(set(plan.species) - set(roles))
    for key in missing:  # anything the layout above does not know (kept, as an unspecified macromolecule)
        roles[key] = {"kind": "other", "name": key}
    return roles


def _state_value(mod) -> str:
    """The value of a site's state variable: "P" for a modified site of a shipped set (``True``), "" unmodified, a
    generated form's state name (``me2``)."""
    if isinstance(mod, str):
        return mod
    return "P" if mod else ""


def _bbox(L, x, y, w, h):
    return L.Bbox(x=float(x), y=float(y), w=float(w), h=float(h))


def _arc(L, aid, cls, source, target, start, end):
    return L.Arc(id=aid, class_value=cls, source=source, target=target,
                 start=L.Arc.Start(x=float(start[0]), y=float(start[1])),
                 end=L.Arc.End(x=float(end[0]), y=float(end[1])))


def _unit(L, gid, text, x, y, entity=None):
    g = L.Glyph(id=gid, class_value=L.GlyphClass.UNIT_OF_INFORMATION, label=L.Label(text=text),
                bbox=_bbox(L, x, y - _UNIT_H / 2, _UNIT_W, _UNIT_H))
    if entity is not None:
        g.entity = L.Glyph.Entity(name=entity)
    return g


def _centre(b):
    return (b.x + b.w / 2.0, b.y + b.h / 2.0)


def pd_map(plan, map_id: str = "pd"):
    """The Process Description map of a plan (see the module docstring).

    Args:
        plan: An ``ExportPlan``.
        map_id (str): Id of the map.

    Returns:
        libsbgnpy.Map: The map.
    """
    L = _lib()
    roles = _species_roles(plan)
    m = L.Map(id=map_id, version=L.LATEST[L.MapLanguage.PROCESS_DESCRIPTION])
    pos: dict[str, Any] = {}

    # entity pool nodes: the kinase drives in row 0 (and the free kinases of [[complexes]] after them), then one row
    # per gene (mRNA, then the protein forms and their complexes); a model with [[compartments]] then has one row per
    # gene for each further compartment, inside that compartment's glyph (model.templates)
    comps = list(getattr(plan, "compartments", None) or {})
    home = comps[0] if comps else None
    species = list(plan.species)
    if getattr(plan, "extras", None):  # a kinase drive no reaction reads ([[complexes]] rates without {K}): left out
        used = {x for rx in plan.reactions for x in (*rx.reactants, *rx.products, *rx.modifiers)}
        species = [x for x in species if roles[x]["kind"] != "kinase" or x in used]
    order = [sid("K", k) for k in plan.kinases] + list((getattr(plan, "tf_drives", {}) or {}).keys())
    order += list((getattr(plan, "declared_tf_drives", None) or {}).keys())  # TFOpt#31
    order += list((getattr(plan, "latent_drives", None) or {}).keys())  # V71
    order += [s for s in species if roles.get(s, {}).get("kind") == "free_kinase"]
    rows = [order]
    for gene in plan.genes:
        rows.append([s for s in species if roles.get(s, {}).get("gene") == gene
                     and roles[s].get("compartment", home) == home])
    comp_rows: dict = {}
    for comp in comps[1:]:
        start = len(rows)
        for gene in plan.genes:
            row = [s for s in species if roles.get(s, {}).get("gene") == gene
                   and roles[s].get("compartment") == comp]
            if row:
                rows.append(row)
        comp_rows[comp] = (start, len(rows))
    placed = set()
    for r, row in enumerate(rows):
        for c, s in enumerate(row):
            if s not in species or s in placed:
                continue
            placed.add(s)
            pos[s] = (c * _COL, r * 2 * _ROW)
    extra = [s for s in species if s not in placed]
    for c, s in enumerate(extra):
        pos[s] = (c * _COL, len(rows) * 2 * _ROW)

    gid = {s: f"glyph_{n}" for n, s in enumerate(species)}
    comp_gid = {}
    if len(comps) > 1:  # compartment glyphs: the home one around the first rows, each other one around its rows
        width = max(len(r) for r in rows) * _COL
        spans = {home: (0, len(rows) - sum(b - a for a, b in comp_rows.values())), **comp_rows}
        for n, comp in enumerate(comps):
            a, b = spans[comp]
            if b <= a:
                continue
            comp_gid[comp] = f"compartment_{n}"
            m.glyph.append(L.Glyph(id=comp_gid[comp], class_value=L.GlyphClass.COMPARTMENT,
                                   label=L.Label(text=comp), compartment_order=float(n),
                                   bbox=_bbox(L, -_COL / 4, a * 2 * _ROW - _ROW / 2, width,
                                              (b - a) * 2 * _ROW)))
    for s in species:
        role = roles[s]
        x, y = pos[s]
        box = _bbox(L, x, y, _EPN_W, _EPN_H)
        if role["kind"] == "complex":  # the kinase and the substrate's form, side by side
            g = L.Glyph(id=gid[s], class_value=L.GlyphClass.COMPLEX, bbox=box)
            half = _EPN_W / 2 - 4
            g.glyph.append(L.Glyph(id=f"{gid[s]}_k", class_value=L.GlyphClass.MACROMOLECULE,
                                   label=L.Label(text=role["kinase"]),
                                   bbox=_bbox(L, x + 2, y + 10, half, _EPN_H - 20)))
            sub = L.Glyph(id=f"{gid[s]}_s", class_value=L.GlyphClass.MACROMOLECULE, label=L.Label(text=role["gene"]),
                          bbox=_bbox(L, x + half + 6, y + 10, half, _EPN_H - 20))
            for j, (site, mod) in enumerate(role["state"].items()):
                if _state_value(mod):  # the substrate's modified sites only (the box is small)
                    sub.glyph.append(L.Glyph(id=f"{gid[s]}_s_sv{j}", class_value=L.GlyphClass.STATE_VARIABLE,
                                             state=L.Glyph.State(value=_state_value(mod), variable=str(site)),
                                             bbox=_bbox(L, x + half + 6, y + 10 - _SV_H / 2, _SV_W, _SV_H)))
            g.glyph.append(sub)
        elif role["kind"] == "mrna":
            g = L.Glyph(id=gid[s], class_value=L.GlyphClass.NUCLEIC_ACID_FEATURE, label=L.Label(text=role["gene"]),
                        bbox=box)
            g.glyph.append(_unit(L, f"{gid[s]}_ui", "mt:mRNA", x + 10, y))
        elif role["kind"] == "protein":
            g = L.Glyph(id=gid[s], class_value=L.GlyphClass.MACROMOLECULE, label=L.Label(text=role["gene"]),
                        bbox=box)
            for j, (site, mod) in enumerate(role["state"].items()):
                sx = x + (j % 3) * (_SV_W + 2)
                sy = y + _EPN_H - _SV_H / 2 if j < 3 else y - _SV_H / 2
                g.glyph.append(L.Glyph(id=f"{gid[s]}_sv{j}", class_value=L.GlyphClass.STATE_VARIABLE,
                                       state=L.Glyph.State(value=_state_value(mod), variable=str(site)),
                                       bbox=_bbox(L, sx, sy, _SV_W, _SV_H)))
        elif role["kind"] == "declared":  # a declared species ([[species]]): a simple chemical (a drug, a ligand)
            g = L.Glyph(id=gid[s], class_value=L.GlyphClass.SIMPLE_CHEMICAL, label=L.Label(text=role["name"]),
                        bbox=box)
        else:
            label = role.get("name", s)
            g = L.Glyph(id=gid[s], class_value=L.GlyphClass.MACROMOLECULE, label=L.Label(text=label), bbox=box)
            unit = {"kinase": "ct:kinase drive", "tf_drive": "ct:data drive", "tf_declared": "ct:declared drive",
                    "tf_latent": "ct:unobserved (latent)",
                    "free_kinase": "ct:free kinase"}.get(role["kind"])
            if unit:
                g.glyph.append(_unit(L, f"{gid[s]}_ui", unit, x + 10, y))
        if comp_gid:
            g.compartment_ref = comp_gid.get(role.get("compartment", home), comp_gid.get(home))
        m.glyph.append(g)

    tf_terms = {gene: _terms(plan.assignments.get(sid("TFinput", gene))) for gene in plan.genes}

    n_ss = 0
    for n, rx in enumerate(plan.reactions):
        pid = f"process_{n}"
        parts = list(rx.reactants) + list(rx.products)
        cx = sum(pos[p][0] for p in parts) / len(parts) + _EPN_W / 2 if parts else 0.0
        cy = (sum(pos[p][1] for p in parts) / len(parts) if parts else 0.0) + _ROW
        box = _bbox(L, cx - _PN_W / 2, cy - _PN_W / 2, _PN_W, _PN_W)
        p_in = L.Port(id=f"{pid}.1", x=cx - _PN_W, y=cy)
        p_out = L.Port(id=f"{pid}.2", x=cx + _PN_W, y=cy)
        m.glyph.append(L.Glyph(id=pid, class_value=L.GlyphClass.PROCESS, orientation=L.GlyphOrientation.HORIZONTAL,
                               label=L.Label(text=rx.name), bbox=box, port=[p_in, p_out]))
        n_glyphs = len(m.glyph)
        inputs = list(rx.reactants)
        outputs = list(rx.products)
        if not inputs:
            ss = f"sourcesink_{n_ss}"
            n_ss += 1
            m.glyph.append(L.Glyph(id=ss, class_value=L.GlyphClass.SOURCE_AND_SINK,
                                   bbox=_bbox(L, cx - 3 * _PN_W - _SS_W, cy - _SS_W / 2, _SS_W, _SS_W)))
            m.arc.append(_arc(L, f"{pid}_in0", L.ArcClass.CONSUMPTION, ss, p_in.id,
                              (cx - 3 * _PN_W, cy), (p_in.x, p_in.y)))
        for j, s in enumerate(inputs):
            m.arc.append(_arc(L, f"{pid}_in{j}", L.ArcClass.CONSUMPTION, gid[s], p_in.id,
                              _centre(_bbox(L, *pos[s], _EPN_W, _EPN_H)), (p_in.x, p_in.y)))
        if not outputs:
            ss = f"sourcesink_{n_ss}"
            n_ss += 1
            m.glyph.append(L.Glyph(id=ss, class_value=L.GlyphClass.SOURCE_AND_SINK,
                                   bbox=_bbox(L, cx + 3 * _PN_W, cy - _SS_W / 2, _SS_W, _SS_W)))
            m.arc.append(_arc(L, f"{pid}_out0", L.ArcClass.PRODUCTION, p_out.id, ss,
                              (p_out.x, p_out.y), (cx + 3 * _PN_W, cy)))
        for j, s in enumerate(outputs):
            m.arc.append(_arc(L, f"{pid}_out{j}", L.ArcClass.PRODUCTION, p_out.id, gid[s],
                              (p_out.x, p_out.y), _centre(_bbox(L, *pos[s], _EPN_W, _EPN_H))))
        if comp_gid:  # the process and its source or sink: in the compartment of its first species
            where = comp_gid.get(roles.get(parts[0], {}).get("compartment", home) if parts else home,
                                 comp_gid.get(home))
            for glyph in m.glyph[n_glyphs - 1:]:
                glyph.compartment_ref = where
        gene = next((g for g in plan.genes if rx.id == sid("rx", "transcription", g)), None)
        for j, s in enumerate(rx.modifiers):
            if gene is not None:  # transcription: the TF sources, by the sign of their weight
                w = _modifier_weight(s, roles, tf_terms[gene])
                # An exact zero carries no direction: the regulator is in the network but its fitted weight
                # removes it, which is modulation, not inhibition (owner decision, KNOWN_ISSUES V46).
                cls = (L.ArcClass.MODULATION if w is None or w == 0 else
                       L.ArcClass.STIMULATION if w > 0 else L.ArcClass.INHIBITION)
            elif roles.get(s, {}).get("kind") in ("kinase", "free_kinase"):  # the kinase drives of a modification
                cls = L.ArcClass.CATALYSIS
            else:  # the mRNA of a translation
                cls = L.ArcClass.NECESSARY_STIMULATION
            m.arc.append(_arc(L, f"{pid}_mod{j}", cls, gid[s], pid,
                              _centre(_bbox(L, *pos[s], _EPN_W, _EPN_H)), (cx, cy - _PN_W / 2)))
    return m


def _modifier_weight(species: str, roles: dict, terms: dict[str, float]) -> float | None:
    """The TF weight of a transcription modifier: its own driver term (kinase or data drive), or the term of the total
    protein of its gene (``Ptotal_<gene>``)."""
    if species in terms:
        return terms[species]
    gene = roles.get(species, {}).get("gene")
    if gene is not None:
        key = sid("Ptotal", gene)
        if key in terms:
            return terms[key]
    return None


def af_map(plan, map_id: str = "af"):
    """The Activity Flow map of a plan (see the module docstring).

    Args:
        plan: An ``ExportPlan``.
        map_id (str): Id of the map.

    Returns:
        libsbgnpy.Map: The map.
    """
    L = _lib()
    m = L.Map(id=map_id, version=L.LATEST[L.MapLanguage.ACTIVITY_FLOW])
    nodes: dict[str, str] = {}  # key -> glyph id
    boxes: dict[str, Any] = {}

    def node(key: str, label: str, unit: str, col: int, row: int):
        if key in nodes:
            return nodes[key]
        g_id = f"act_{len(nodes)}"
        x, y = col * _COL, row * 2 * _ROW
        box = _bbox(L, x, y, _EPN_W, _EPN_H)
        g = L.Glyph(id=g_id, class_value=L.GlyphClass.BIOLOGICAL_ACTIVITY, label=L.Label(text=label), bbox=box)
        g.glyph.append(_unit(L, f"{g_id}_ui", unit, x + 10, y, entity=L.EntityName.MACROMOLECULE
                             if unit != "mt:mRNA" else L.EntityName.NUCLEIC_ACID_FEATURE))
        m.glyph.append(g)
        nodes[key] = g_id
        boxes[key] = box
        return g_id

    for c, k in enumerate(plan.kinases):
        node(sid("K", k), str(k), "ct:kinase", c, 0)
    n_data = len(getattr(plan, "tf_drives", {}) or {})
    for c, key in enumerate((getattr(plan, "tf_drives", {}) or {}).keys()):
        node(key, key[len("TFD_"):] if key.startswith("TFD_") else key, "ct:data drive", len(plan.kinases) + c, 0)
    for c, key in enumerate((getattr(plan, "declared_tf_drives", None) or {}).keys()):  # TFOpt#31: a declared drive
        node(key, key[len("TFD_"):] if key.startswith("TFD_") else key, "ct:declared drive",
             len(plan.kinases) + n_data + c, 0)
    n_data += len(getattr(plan, "declared_tf_drives", None) or {})
    for c, key in enumerate((getattr(plan, "latent_drives", None) or {}).keys()):  # V71: a latent TF
        node(key, key[len("TFD_"):] if key.startswith("TFD_") else key, "ct:unobserved (latent)",
             len(plan.kinases) + n_data + c, 0)
    gene_by_ptotal = {sid("Ptotal", g): g for g in plan.genes}
    for r, gene in enumerate(plan.genes, start=1):
        node(f"expr:{gene}", f"{gene} expression", "mt:mRNA", 0, r)
        for c, site in enumerate(plan.sites.get(gene, []), start=1):
            node(f"site:{gene}:{site}", f"{gene} {site}", "ct:phosphosite", c, r)

    def influence(src_key: str, tgt_key: str, w: float | None, n: int):
        # Same rule as the process description's modifiers: an exact zero is a weight that removes the edge, so it
        # gets the map's own "no direction" class rather than a negative influence (V46).
        cls = (L.ArcClass.UNKNOWN_INFLUENCE if w is None or w == 0 else
               L.ArcClass.POSITIVE_INFLUENCE if w > 0 else L.ArcClass.NEGATIVE_INFLUENCE)
        m.arc.append(_arc(L, f"influence_{n}", cls, nodes[src_key], nodes[tgt_key],
                          _centre(boxes[src_key]), _centre(boxes[tgt_key])))

    n = 0
    for gene in plan.genes:
        for site in plan.sites.get(gene, []):
            for driver, w in _terms(plan.assignments.get(sid("S", gene, site))).items():
                if driver in nodes and w != 0.0:
                    influence(driver, f"site:{gene}:{site}", w, n)
                    n += 1
    extra_row = len(plan.genes) + 1
    for gene in plan.genes:
        for driver, w in _terms(plan.assignments.get(sid("TFinput", gene))).items():
            if driver in gene_by_ptotal:
                src = gene_by_ptotal[driver]
                driver = f"protein:{src}"
                node(driver, src, "ct:protein", sum(k.startswith("protein:") for k in nodes), extra_row)
            if driver not in nodes:
                continue
            influence(driver, f"expr:{gene}", w if w != 0.0 else None, n)
            n += 1
    return m


def validate_map(path: str | Path) -> dict[str, list[str]]:
    """Validate an SBGN-ML file with libsbgnpy: schema and specification rules (``validate``) and the schematron rules
    of the map's language (``sbgn_rules.validate_schematron``: libsbgnpy's rules in linear time; rules of role "error"
    are errors, others warnings).

    Returns:
        dict: ``{"errors": [...], "warnings": [...]}``.
    """
    L = _lib()
    path = Path(path)
    errors = [str(e) for e in L.validate(path)]
    warnings: list[str] = []
    if not errors:
        from phoskintime.networkmodel.exchange.sbgn_rules import validate_schematron

        for issue in validate_schematron(path):
            text = f"{issue.rule_id} ({issue.element_id}): {issue.message.strip()}"
            (errors if issue.severity == "error" else warnings).append(text)
    return {"errors": errors, "warnings": warnings}


def write_sbgn(plan, out_dir: str | Path, stem: str = "model") -> dict[str, Any]:
    """Write the PD and AF maps of a plan and validate them.

    Args:
        plan: An ``ExportPlan`` (``phoskintime.networkmodel.exchange.sbml.make_plan``).
        out_dir (str | Path): Output folder (created).
        stem (str): File stem: ``<stem>_pd.sbgn`` and ``<stem>_af.sbgn``.

    Returns:
        dict: ``{"files": [paths], "errors": [...], "warnings": [...], "maps": {"pd": {...}, "af": {...}}}`` with
        the validation of each map and its glyph and arc counts.

    See Also:
        - [libsbgnpy](https://github.com/matthiaskoenig/libsbgnpy) ([König 2026](https://doi.org/10.5281/zenodo.25067948)):
          [docs](https://matthiaskoenig.github.io/libsbgnpy/)
        - [SBGN / LibSBGN](https://github.com/sbgn/libsbgn) ([Le Novère et al. 2009](https://doi.org/10.1038/nbt.1558); [van Iersel et al. 2012](https://doi.org/10.1093/bioinformatics/bts270)):
          [docs](https://sbgn.github.io/), [tutorial](https://sbgn.github.io/learning)
    """
    L = _lib()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"files": [], "errors": [], "warnings": [], "maps": {}}
    for key, build in (("pd", pd_map), ("af", af_map)):
        mp = build(plan, map_id=f"{stem}_{key}")
        path = out / f"{stem}_{key}.sbgn"
        L.write_sbgn_to_file(L.Sbgn(map=[mp]), path)
        v = validate_map(path)
        result["files"].append(str(path))
        result["errors"] += [f"{path.name}: {e}" for e in v["errors"]]
        result["warnings"] += [f"{path.name}: {w}" for w in v["warnings"]]
        result["maps"][key] = {"file": str(path), "glyphs": len(mp.glyph), "arcs": len(mp.arc), **v}
    return result
