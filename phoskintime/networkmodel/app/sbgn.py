"""SBGN-ML maps of an Explorer experiment: the model of a scenario as simulated (``explorer.scenario_sbml``), drawn as
an SBGN Process Description map and an SBGN Activity Flow map.

The maps are written by PhosKinTime's own SBGN writer (``phoskintime.networkmodel.exchange.sbgn``, libsbgnpy), the one
``phoskintime export`` uses, and validated by it (SBGN-ML schema, specification and schematron rules); this module
only gives that writer what it reads, from the SBML instead of from a run's System: the genes, the sites of each gene
(the site inflows ``S_<gene>_<site>``, in model order), the kinase drives ``K_``, the TF data drives ``TFD_``, the
reactions with their reactants, products and modifiers, and the site inflow and TF input rules as weighted sums
``(w) * <driver>``. Those rules are linear in their drivers; they are expanded with the model's parameter values
(``Kt_<k> = ck_<k> * K_<k>``, divisions by constants, unit-bearing numbers), so the arcs of a map carry the signs of
the fitted weights. A rule that is not linear is left without arcs (the writer then draws "modulation" or no
influence), never guessed.

A scenario's structural changes (removed interactions, knockouts) and parameter changes are in its SBML, so its maps
show them: a removed kinase-site or TF-gene edge has no arc. Timed changes (SBML events) are not part of SBGN and are
not drawn. The layout is the writer's deterministic grid; a viewer such as Newt (https://newteditor.org) can lay the
map out again. Nothing is sent anywhere: libsbgnpy's ``render_sbgn`` (a web service) is not used.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

KINDS = {"pd": "Process Description", "af": "Activity Flow"}
_TERMINAL = ("K_", "TFD_", "Ptotal_")  # drivers the writer knows as nodes; not expanded further


def _linear(node, model, rules, depth=0):
    """``{name: coefficient}`` (``""``: the constant) of a formula that is linear in its non-parameter names, or None.

    Parameters with a value become numbers; assignment-rule variables are expanded unless they are drivers the writer
    draws (``_TERMINAL``)."""
    import libsbml

    if node is None or depth > 50:
        return None
    t = node.getType()
    if node.isNumber():
        return {"": float(node.getValue())}
    if t == libsbml.AST_NAME:
        name = node.getName()
        p = model.getParameter(name)
        if name in rules and not name.startswith(_TERMINAL):
            return _linear(rules[name], model, rules, depth + 1)
        if p is not None and p.isSetValue() and name not in rules:
            return {"": float(p.getValue())}
        return {name: 1.0}
    kids = [node.getChild(i) for i in range(node.getNumChildren())]
    if t == libsbml.AST_PLUS:
        terms, stack = [], list(reversed(kids))  # a long sum is a chain of binary + nodes: flattened, not recursed
        while stack:
            k = stack.pop()
            if k.getType() == libsbml.AST_PLUS:
                stack.extend(reversed([k.getChild(i) for i in range(k.getNumChildren())]))
            else:
                terms.append(k)
        out: dict = {}
        for k in terms:
            f = _linear(k, model, rules, depth + 1)
            if f is None:
                return None
            for n, c in f.items():
                out[n] = out.get(n, 0.0) + c
        return out
    if t == libsbml.AST_MINUS:
        fs = [_linear(k, model, rules, depth + 1) for k in kids]
        if any(f is None for f in fs):
            return None
        if len(fs) == 1:
            return {n: -c for n, c in fs[0].items()}
        out = dict(fs[0])
        for n, c in fs[1].items():
            out[n] = out.get(n, 0.0) - c
        return out
    if t == libsbml.AST_TIMES:
        out = {"": 1.0}
        for k in kids:
            f = _linear(k, model, rules, depth + 1)
            if f is None:
                return None
            if set(f) == {""}:
                out = {n: c * f[""] for n, c in out.items()}
            elif set(out) == {""}:
                out = {n: c * out[""] for n, c in f.items()}
            else:
                return None  # a product of two variables
        return out
    if t == libsbml.AST_DIVIDE and len(kids) == 2:
        num, den = _linear(kids[0], model, rules, depth + 1), _linear(kids[1], model, rules, depth + 1)
        if num is None or den is None or set(den) != {""} or den[""] == 0:
            return None
        return {n: c / den[""] for n, c in num.items()}
    return None


def _weighted_sum(node, model, rules) -> str | None:
    """A linear rule as the writer reads it: ``(w) * id + (w) * id`` (constant dropped), or None."""
    f = _linear(node, model, rules)
    if f is None:
        return None
    # exact zeros left out: the writer would draw a weight of 0 as inhibition (its test is w > 0); without a term the
    # arc is drawn as modulation (sign unknown)
    return " + ".join(f"({c!r}) * {n}" for n, c in f.items() if n and c == c and c != 0.0)


def _split(rest: str, genes: list[str]) -> tuple[str, str] | None:
    """``<gene>_<site>`` split at the longest known gene (gene names may hold ``_``)."""
    for g in sorted(genes, key=len, reverse=True):
        if rest.startswith(g + "_") and len(rest) > len(g) + 1:
            return g, rest[len(g) + 1:]
    return None


def plan_from_sbml(sbml: str, family: str | None = None) -> SimpleNamespace:
    """What ``exchange.sbgn.pd_map`` and ``af_map`` read of an ``ExportPlan``, from a PhosKinTime SBML model.

    Raises:
        ValueError: The SBML cannot be read, or it is not a PhosKinTime network model (no ``R_<gene>`` species).
    """
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    model = doc.getModel() if doc is not None else None
    if model is None:
        raise ValueError("the SBML of the scenario cannot be read")
    species = list(model.getListOfSpecies())
    ids = [s.getId() for s in species]
    genes = [i[2:] for i in ids if i.startswith("R_")]
    if not genes:
        raise ValueError("not a PhosKinTime network model (no mRNA species R_<gene>): no SBGN map")
    rules = {r.getVariable(): r.getMath() for r in model.getListOfRules() if r.isAssignment()}
    from phoskintime.networkmodel.model.mechanism import MODEL_CODES

    fam = family or model.getId().removeprefix("phoskintime_")
    sites: dict[str, list[str]] = {g: [] for g in genes}
    for var in rules:  # site inflows, in model order
        if var.startswith("S_"):
            gs = _split(var[2:], genes)
            if gs:
                sites[gs[0]].append(gs[1])
    assignments = {}
    for var, math in rules.items():
        if var.startswith(("S_", "TFinput_")):
            text = _weighted_sum(math, model, rules)
            if text:
                assignments[var] = text
    reactions = []
    for r in model.getListOfReactions():
        mods = list(dict.fromkeys(m.getSpecies() for m in r.getListOfModifiers()))
        name = r.getName() or r.getId()
        reactions.append(SimpleNamespace(id=r.getId(), name=name,
                                         reactants=tuple(x.getSpecies() for x in r.getListOfReactants()),
                                         products=tuple(x.getSpecies() for x in r.getListOfProducts()),
                                         modifiers=tuple(m for m in mods if m in ids)))
    # generated forms (F_<gene>_<code>, model.form_table): their modified sites from the species' names
    # ("K_4:me1 K_9:me2", "unmodified"), as exchange.sbml names them
    form_states = {}
    for sp in species:
        key = sp.getId()
        if key.startswith("F_") and _split(key[2:], genes) and _split(key[2:], genes)[1].isdigit():
            name = sp.getName() or ""
            form_states[key] = dict(t.split(":", 1) for t in name.split() if ":" in t)
    return SimpleNamespace(
        form_states=form_states,
        genes=genes, sites=sites, kinases=[i[2:] for i in ids if i.startswith("K_")],
        tf_drives={i: None for i in ids if i.startswith("TFD_")},
        species={s.getId(): (None if s.getId() in rules else s.getInitialAmount()) for s in species},
        assignments=assignments, reactions=reactions, model_code=MODEL_CODES.get(fam, 0),
        mechanism={"family": fam})  # its forms: model.forms.forms_of_plan


#: libsbgnpy's copyright notice (MIT), written into every map and shown with the download and the view
LIBSBGNPY_NOTICE = ("libsbgnpy (https://github.com/matthiaskoenig/libsbgnpy), MIT License, "
                    "Copyright (c) 2025 Matthias König")


def _with_notes(xml: bytes, text: str) -> bytes:
    """The map with an XHTML ``<notes>`` as its first child (where SBGN-ML puts it)."""
    from xml.sax.saxutils import escape

    i = xml.find(b"<map ")
    j = xml.find(b">", i)
    if i < 0 or j < 0:
        return xml
    notes = (f'<notes><body xmlns="http://www.w3.org/1999/xhtml"><p>{escape(text)}</p></body></notes>').encode()
    tag = xml[xml.rfind(b"<", 0, i + 1):j + 1]
    head = tag.split(b" ", 1)[0][1:]  # the element name with its prefix, if any
    ns = head.split(b":")[0] + b":" if b":" in head else b""
    notes = notes.replace(b"<notes>", b"<" + ns + b"notes>").replace(b"</notes>", b"</" + ns + b"notes>")
    return xml[:j + 1] + notes + xml[j + 1:]


def _view(mp) -> dict:
    """The map as the page draws it: glyphs (class, label, box, sub-glyphs) and arcs (class, ends, glyph ids)."""
    owner = {}
    glyphs = []
    for g in mp.glyph:
        for prt in g.port or []:
            owner[prt.id] = g.id
        b = g.bbox
        sub = []
        for c in g.glyph or []:
            text = c.label.text if c.label else ""
            if c.state is not None:
                text = f"{c.state.value or ''}@{c.state.variable or ''}" if c.state.variable else (c.state.value or "")
            sub.append({"c": c.class_value.value, "t": text, "b": [c.bbox.x, c.bbox.y, c.bbox.w, c.bbox.h]})
        glyphs.append({"id": g.id, "c": g.class_value.value, "t": g.label.text if g.label else "",
                       "b": [b.x, b.y, b.w, b.h], "s": sub})
    arcs = [{"c": a.class_value.value, "s": owner.get(a.source, a.source), "t": owner.get(a.target, a.target),
             "p": [a.start.x, a.start.y, a.end.x, a.end.y]} for a in mp.arc]
    return {"glyphs": glyphs, "arcs": arcs}


def maps(sbml: str, stem: str, family: str | None = None, note: str = "") -> dict:
    """The PD and AF maps of a model: ``{"pd": bytes, "af": bytes, "view": {"pd": .., "af": ..}, "report": {...}}``.

    Every map carries ``note`` and libsbgnpy's notice in its ``<notes>``. Each map is checked with libsbgnpy's
    ``validate`` (the SBGN-ML XSD schema and the specification rules); the schematron rules
    (``exchange.sbgn.validate_map``) are left to ``phoskintime export standards``: on a model of a few hundred genes
    they take minutes (223 s for the 206-gene benchmark model, 0 errors).

    Raises:
        ValueError: The SBML is not a PhosKinTime network model, or a map fails validation (the errors).
    """
    import libsbgnpy as L

    from phoskintime.networkmodel.exchange.sbgn import af_map, pd_map

    plan = plan_from_sbml(sbml, family)
    out: dict = {"report": {}, "view": {}}
    text = " ".join(x for x in (note, "Drawn by PhosKinTime (phoskintime.networkmodel.exchange.sbgn) with",
                                LIBSBGNPY_NOTICE + ".") if x)
    with tempfile.TemporaryDirectory(prefix="pkt-sbgn-") as tmp:
        for key, build in (("pd", pd_map), ("af", af_map)):
            mp = build(plan, map_id=f"{stem}_{key}")
            path = Path(tmp) / f"{key}.sbgn"
            path.write_bytes(_with_notes(L.write_sbgn_to_string(L.Sbgn(map=[mp])).encode("utf-8"), text))
            errors = [str(e) for e in L.validate(path)]
            if errors:
                raise ValueError(f"the SBGN {KINDS[key]} map is not valid: " + "; ".join(errors[:5]))
            out[key] = path.read_bytes()
            out["view"][key] = _view(mp)
            out["report"][key] = {"glyphs": len(mp.glyph), "arcs": len(mp.arc)}
    return out
