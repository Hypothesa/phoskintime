"""The app's Experiment Explorer: experiments on a run's fitted SBML model, simulated on a dense grid.

The server simulates with ``phoskintime.networkmodel.sim`` (sbmlsim, ``sim.run.TOLERANCES``) in a background thread,
one simulation at a time per app session, and keeps the last results in memory; the page asks for the series it draws
(``series``, ``impact``) and for exports: the data (CSV, Parquet, NumPy ``.npz``), a figure in the CBC 2026 style (PNG
300 dpi or PDF with embedded TrueType fonts) and, per scenario, the SBML model as simulated (structural changes, the
parameter values and the timed changes as events), checked with libSBML. Nothing is written into the run folder.

Variables: every state of the model (``sim.run.outputs``: mRNA, protein forms, total protein) and the assignment
rules of the drives and rates: ``S_<site>`` (phosphorylation drive of a site), ``K_<kinase>`` (kinase drive),
``Kt_<kinase>`` (kinase activity c_k·K), ``TFinput_<gene>`` (TF input), ``synth_<gene>`` (mRNA synthesis rate).

Custom experiments scale fitted parameter values (``Perturbation("set", value=factor × fitted)``), optionally within
a window ``t_on``–``t_off``, and remove interactions (``remove_edge``; an edge of ``spec["edges"]`` with
``"renormalise": true`` lets the row's other edges take over its share, ``sim.experiments``). "Dephosphorylation"
scales ``E_<gene>``; the TF knobs are the global TF drive ``tf_scale`` and removing a TF → gene interaction.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
import threading
from functools import lru_cache
import time as _time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.networkmodel.app.backend import BusyError, EXPERIMENT_PRESETS

#: control -> (SBML id prefix, label, kind of target)
CONTROLS = {
    "kinase_activity": ("ck_", "Kinase activity", "kinase"),
    "mrna_synthesis": ("A_", "mRNA synthesis", "gene"),
    "mrna_degradation": ("B_", "mRNA degradation", "gene"),
    "translation": ("C_", "Translation", "gene"),
    "protein_degradation": ("D_", "Protein degradation", "gene"),
    "dephosphorylation": ("E_", "Dephosphorylation", "gene"),
    "site_loss": ("Dp_", "Phosphosite loss", "site"),
    "tf_drive": ("tf_scale", "Global TF drive", "none"),
}
#: assignment-rule variables reported next to the states
RULE_PREFIXES = ("K", "Kt", "S", "TFinput", "synth")
#: where built sbmlsim-web bundles are kept under the workspace
WEBAPP_DIR = ".explorer_webapps"
#: content types of the files a web app serves
WEBAPP_TYPES = {".json": "application/json", ".js": "text/javascript", ".mjs": "text/javascript",
                ".wasm": "application/wasm", ".xml": "application/xml", ".md": "text/markdown",
                ".html": "text/html", ".css": "text/css", ".tsv": "text/tab-separated-values"}


def _token(text: str) -> str:
    """A web app's id as it may appear in a path: hex digits only."""
    out = "".join(c for c in str(text) if c in "0123456789abcdef")
    if not out or out != str(text):
        raise FileNotFoundError(f"{text!r} is no web app id")
    return out


GROUPS = {"R": "mrna", "P": "protein", "X": "site", "Xsite": "site", "M": "state", "F": "state", "Ptotal": "total",
          "Kfree": "free_kinase", "Cx": "complex", "sp": "declared",
          "S": "site_drive",
          "K": "kinase_drive", "Kt": "kinase_activity", "TFinput": "tf_input", "synth": "synthesis"}
QUANTITIES = ("value", "fold_change", "delta", "log2_ratio")
QUANTITY_LABELS = {"value": "Amount", "fold_change": "Fold change", "delta": "Δ vs predicted", "log2_ratio": "log₂ ratio"}
MAX_POINTS = 1_000_000  # time points of the fine grid (the plotted variables)
COARSE_POINTS = 2000  # time points of the coarse grid (every variable: impact panels, tables, other plots)
BLOCK_ELEMENTS = 250_000_000  # values one parallel block of scenarios may return (float64: 2 GB)
MAX_DRAW_BYTES = 1_000_000_000  # the float32 stack of one scenario's posterior draws
QUICK_DRAWS = 20  # draws of the first, quick band of the uncertain continuation (the full band follows)
MAX_ROWS_EXPORT = 20_000_000  # rows of a long-table export (CSV, Parquet)
MAX_ELEMENTS = 400_000_000  # values per result (float32: 1.6 GB)
CACHE_ELEMENTS = 600_000_000  # values kept over all cached results (float32: 2.4 GB)

# The CBC 2026 poster style (tools/cbc_dec_26.py)
BLUE, RUST, PURPLE = "#14667d", "#a34c23", "#795897"
SERIES_COLORS = [RUST, PURPLE, "#287962", "#9a7104", BLUE, "#b76a3b", "#3c3558", "#a62e63", "#007777", "#d0a600"]
BASELINE_COLOR = "#8a8f98"  # the grey of the other proteins in the change-over-time panel
PREDICTED_COLOR = "#c0392b"  # the unperturbed prediction (red)
PERTURBED_COLORS = [c for c in SERIES_COLORS if c != RUST]  # never the red-brown of the prediction
STYLE = {"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
         "pdf.fonttype": 42, "path.simplify": False}

_SITE = re.compile(r"^(.+)_([STY])_(\d+)$")


# ------------------------------------------------------------------------------------------------- labels

def site_label(site: str) -> str:
    """``EGFR_Y_1172`` -> ``EGFR pY1172`` (other site ids: underscores as spaces)."""
    m = _SITE.match(site)
    return f"{m.group(1)} p{m.group(2)}{m.group(3)}" if m else site.replace("_", " ")


def label(var: str) -> str:
    """A readable label of a variable id (see the module docstring)."""
    head, _, rest = var.partition("_")
    if not rest:
        return var
    if head == "R":
        return f"{rest} mRNA"
    if head == "P":
        return f"{rest} protein (unmodified)"
    if head in ("X", "Xsite"):
        return site_label(rest)
    if head == "M":
        gene, _, k = rest.rpartition("_")
        return f"{gene} state {k}" if gene else var
    if head == "F":  # a generated form (model.form_table); var_label names it by its sites' states
        gene, _, k = rest.rpartition("_")
        return f"{gene} form {k}" if gene and k.isdigit() else var
    if head == "Ptotal":
        return f"{rest} total protein"
    if head == "S":
        return f"{site_label(rest)} phosphorylation drive"
    if head == "K":
        return f"{rest} kinase drive"
    if head == "Kt":
        return f"{rest} kinase activity (c_k·K)"
    if head == "TFinput":
        return f"{rest} TF input"
    if head == "synth":
        return f"{rest} mRNA synthesis rate"
    return var


def var_label(var: str, variables, names=None) -> str:
    """``label``, with "(chain state)" for a raw state ``X_`` of a model whose sites are occupancies (``Xsite_``); a
    generated form ``F_<gene>_<code>`` with its SBML name (``names``: ``form_names``), "H3 K_4:me1 K_9:me2"."""
    if names and var in names:
        return names[var]
    text = label(var)
    return f"{text} (chain state)" if var.startswith("X_") and f"Xsite_{var[2:]}" in variables else text


def form_names(sbml: str) -> dict:
    """``{F_<gene>_<code>: "<gene> <name>"}`` of a model's generated forms (model.form_table), from the species' SBML
    names (``K_4:me1 K_9:me2``, ``unmodified``; ``exchange.sbml``); {} for a shipped form set."""
    import libsbml

    m = libsbml.readSBMLFromString(sbml).getModel()
    if m is None:
        return {}
    genes = sorted((s.getId()[2:] for s in m.getListOfSpecies() if s.getId().startswith("R_")), key=len, reverse=True)
    out = {}
    for sp in m.getListOfSpecies():
        key = sp.getId()
        if not key.startswith("F_"):
            continue
        gene = next((g for g in genes if key.startswith(f"F_{g}_") and key[len(g) + 3:].isdigit()), None)
        if gene is not None:
            out[key] = f"{gene} {sp.getName() or 'form ' + key[len(gene) + 3:]}"
    return out


def _compartment_copies(m) -> dict:
    """``{form id: [(copy id, compartment)]}`` of a model with ``[[compartments]]`` (model.templates): the species
    ``<form>_in_<compartment>`` outside the first compartment; {} for a model with one compartment."""
    comps = [c.getId() for c in m.getListOfCompartments()][1:]
    ids = {sp.getId() for sp in m.getListOfSpecies()}
    out: dict = {}
    for sp in m.getListOfSpecies():
        for comp in comps:
            key, suffix = sp.getId(), f"_in_{comp}"
            if sp.getCompartment() == comp and key.endswith(suffix) and key[:-len(suffix)] in ids:
                out.setdefault(key[:-len(suffix)], []).append((key, comp))
    return out


def template_names(sbml: str) -> dict:
    """``{species id: label}`` of the species templates' states (model.templates): a free kinase ``Kfree_<k>`` ("K1
    free kinase"), a complex ``Cx_...`` (its SBML name, "K1:P_A complex at S_1") and a compartment copy
    ``<form>_in_<compartment>`` (its form's label and the compartment, "A pS1 in nuc") and a declared species ``sp_<id>``
    (its SBML name); {} for other models."""
    import libsbml

    m = libsbml.readSBMLFromString(sbml).getModel()
    if m is None:
        return {}
    names = form_names(sbml)
    out = {}
    for sp in m.getListOfSpecies():
        key = sp.getId()
        if key.startswith("Kfree_"):
            out[key] = f"{key[len('Kfree_'):]} free kinase"
        elif key.startswith("Cx_"):
            out[key] = sp.getName() or key
        elif key.startswith("sp_"):  # a declared species ([[species]], KNOWN_ISSUES V51)
            out[key] = sp.getName() or key[len("sp_"):]
    for base, copies in _compartment_copies(m).items():
        for key, comp in copies:
            out[key] = f"{names.get(base, label(base))} in {comp}"
    return out


def generated_site_carriers(sbml: str) -> dict:
    """``{(gene, site): [F_ ids]}`` of a model with generated forms: the forms whose SBML name lists the site (in any
    modified state), in model order -- the site's marginal the fit compares with the data
    (``sum(forms_with_site)``); {} for a shipped form set."""
    import libsbml

    m = libsbml.readSBMLFromString(sbml).getModel()
    names = form_names(sbml)
    out: dict = {}
    for sp in m.getListOfSpecies() if m is not None else ():
        key = sp.getId()
        if key not in names:
            continue
        gene = names[key].split(" ", 1)[0]
        for term in (sp.getName() or "").split():
            site, sep, _state = term.partition(":")
            if sep:
                out.setdefault((gene, site), []).append(key)
    return out


def owner(var: str, genes) -> str | None:
    """The gene a variable belongs to: the longest gene id equal to, or a prefix (``gene_``) of, the id's rest."""
    rest = var.partition("_")[2]
    best = None
    for g in genes:
        if (rest == g or rest.startswith(g + "_")) and (best is None or len(g) > len(best)):
            best = g
    return best


def _uses(formula: str, identifier: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(identifier)}(?![A-Za-z0-9_])", formula) is not None


def _slug(text: str, limit: int) -> str:
    s = re.sub(r"[^A-Za-z0-9.+-]+", "-", str(text)).strip("-")
    return s[:limit].rstrip("-") or "x"


def _clean(a) -> list:
    """A float array as a JSON-safe list (NaN and ±inf -> None)."""
    a = np.asarray(a, dtype=float)
    return [x if np.isfinite(x) else None for x in a.tolist()] if a.ndim == 1 else [_clean(r) for r in a]


# --------------------------------------------------------------------------------------------- experiments

def dense_grid(t_end: float, n: int, spacing: str) -> tuple:
    """Output times: ``n`` points from 0 to ``t_end``, linear, or log-spaced from ``t_end`` · 1e-4 with t = 0 first."""
    t_end, n = float(t_end), int(n)
    if not t_end > 0:
        raise ValueError("the end time must be > 0 min")
    if not 2 <= n <= MAX_POINTS:
        raise ValueError(f"the number of time points must be in 2..{MAX_POINTS}")
    if spacing == "linear":
        t = np.linspace(0.0, t_end, n)
    elif spacing == "log":
        t = np.concatenate([[0.0], np.geomspace(t_end * 1e-4, t_end, n - 1)])
    else:
        raise ValueError("spacing must be 'linear' or 'log'")
    return tuple(float(x) for x in t)


def build_experiments(model, spec: dict, times: tuple) -> list:
    """The experiments of a spec (see ``Explorer.start``): the unperturbed baseline first, then the preset's or the
    custom experiment."""
    from phoskintime.networkmodel.sim.experiments import Experiment, Perturbation, SpecError, preset
    from phoskintime.networkmodel.sim.model import sbml_id

    name = str(spec.get("preset") or "custom")
    t_off = tau = None
    if name == "pulse":  # the preset adds t_off to its times: every scenario shares one grid
        if spec.get("t_off") in (None, "") or spec.get("tau") in (None, ""):
            raise SpecError("pulse: give the withdrawal time and tau (minutes; no time scale is built in)")
        t_off, tau = float(spec["t_off"]), float(spec["tau"])
        times = tuple(sorted(set(times) | {t_off}))
    out = [Experiment("baseline", times=times, description="the fitted model, unperturbed")]
    if name != "custom":
        if name not in EXPERIMENT_PRESETS:
            raise SpecError(f"unknown experiment {name!r}")
        if name == "timecourse":
            return out
        return out + preset(name, model, target=spec.get("target") or None, fraction=float(spec.get("fraction", 0.5)),
                            times=times, t_off=t_off, tau=tau)
    perts = []
    for c in spec.get("controls") or []:
        key = c.get("control")
        if key not in CONTROLS:
            raise SpecError(f"unknown control {key!r}")
        prefix, title, kind = CONTROLS[key]
        scale = float(c.get("scale", 1.0))
        if scale < 0:
            raise SpecError(f"{title}: the scale must be >= 0")
        window = {k: (float(c[k]) if c.get(k) not in (None, "") else None) for k in ("t_on", "t_off")}
        if window["t_on"] is not None and window["t_on"] < 0:
            raise SpecError(f"{title}: 'from' must be >= 0 min")
        if window["t_off"] is not None and not window["t_off"] > (window["t_on"] or 0.0):
            raise SpecError(f"{title}: 'to' must be later than 'from' (and > 0 min)")
        targets = [prefix] if kind == "none" else [prefix + sbml_id(t) for t in c.get("targets") or []]
        for pid in targets:
            if pid not in model.parameters:
                raise SpecError(f"{title}: the model has no parameter {pid}")
            perts.append(Perturbation("set", pid, value=scale * model.parameters[pid], **window))
    for e in spec.get("edges") or []:
        renorm = e.get("renormalise", False)  # the row's other edges take over its share (sim.experiments)
        if not isinstance(renorm, bool):
            raise SpecError(f"remove an interaction: renormalise must be true or false, not {renorm!r}")
        if e.get("kinase"):
            perts.append(Perturbation("remove_edge", kinase=str(e["kinase"]), site=str(e.get("site", "")),
                                      renormalise=renorm))
        else:
            perts.append(Perturbation("remove_edge", tf=str(e.get("tf", "")), gene=str(e.get("gene", "")),
                                      renormalise=renorm))
    if not perts:
        raise SpecError("the custom experiment has no perturbation: set a scale other than 1 or remove an interaction")
    return out + [Experiment("custom", tuple(perts), times, description=describe(spec))]


def describe(spec: dict) -> str:
    """The experiment in one short line (figure captions)."""
    name = str(spec.get("preset") or "custom")
    if name != "custom":
        bits = [name, str(spec.get("target") or "")]
        if name in ("inhibit", "knockdown"):
            bits.append(f"fraction {float(spec.get('fraction', 0.5)):g}")
        if name == "pulse":
            bits.append(f"withdrawn at {float(spec.get('t_off', 30.0)):g} min")
        return " ".join(b for b in bits if b)
    parts = []
    for c in spec.get("controls") or []:
        title = CONTROLS.get(c.get("control"), ("", c.get("control"), ""))[1]
        who = ",".join(c.get("targets") or []) or "all"
        win = f" [{c.get('t_on') or 0}–{c['t_off']} min]" if c.get("t_off") not in (None, "") else ""
        parts.append(f"{title} {who} ×{float(c.get('scale', 1)):g}{win}")
    for e in spec.get("edges") or []:
        parts.append((f"−{e['kinase']}→{e.get('site')}" if e.get("kinase") else f"−{e.get('tf')}→{e.get('gene')}")
                     + (" (renormalised)" if e.get("renormalise") is True else ""))
    return "custom: " + "; ".join(parts)


#: control -> (abbreviation, full form) for plot titles and captions
CONTROL_ABBR = {"kinase_activity": ("KA", "kinase activity c_k"), "mrna_synthesis": ("TX", "mRNA synthesis (basal transcription A)"),
                "mrna_degradation": ("RD", "mRNA degradation B"), "translation": ("TL", "translation C"),
                "protein_degradation": ("PD", "protein degradation D"), "dephosphorylation": ("DP", "dephosphorylation E"),
                "site_loss": ("SL", "phosphosite loss Dp"), "tf_drive": ("TF", "global TF drive tf_scale")}


def abbreviation(spec: dict) -> tuple[str, str]:
    """(short form for plot titles, full form for captions) of an experiment: KO, KD, INH, Inhibitor (dose
    response), PW (pulse withdrawal), D5, Fitted, and for a custom experiment one code per control (KA, TX, RD, TL, PD,
    DP, SL, TF) and ΔE per removed interaction; the targets follow the code."""
    name = str(spec.get("preset") or "custom")
    tgt = str(spec.get("target") or "")
    f = float(spec.get("fraction", 0.5))
    if name == "knockout":
        return f"KO-{tgt}", f"KO = knockout: catalytic activity c_k of {tgt} set to 0"
    if name == "knockdown":
        return f"KD-{tgt}", f"KD = knockdown: basal transcription A of {tgt} × {1 - f:g} (fraction {f:g} removed)"
    if name == "inhibit":
        return f"INH-{tgt}", f"INH = inhibitor: catalytic activity c_k of {tgt} × {1 - f:g} (fraction {f:g} inhibited)"
    if name == "dose_response":
        return (f"Inhibitor-{tgt}", f"Inhibitor = dose response: catalytic activity c_k of {tgt} inhibited by 0, 10, 25, "
                                    "50, 75, 90 and 100 %")
    if name == "pulse":
        return f"PW-{tgt}", f"PW = pulse withdrawal: the stimulus of {tgt} withdrawn at {float(spec.get('t_off', 30)):g} min"
    if name == "d5":
        return "D5", "D5 = design D5: every kinase inhibited to 50 % and every gene's transcription halved, one scenario each"
    if name == "timecourse":
        return "Fitted", "Fitted = the fitted model, unperturbed"
    short, full = [], []
    for c in spec.get("controls") or []:
        code, what = CONTROL_ABBR.get(c.get("control"), ("?", str(c.get("control"))))
        who = "+".join(c.get("targets") or []) or "all"
        sc = float(c.get("scale", 1))
        win = f" from {float(c.get('t_on') or 0):g} to {float(c['t_off']):g} min" if c.get("t_off") not in (None, "") else ""
        short.append(f"{code}×{sc:g}-{who}" if who != "all" else f"{code}×{sc:g}")
        full.append(f"{code} = {what} × {sc:g} for {who}{win}")
    edges = []
    for e in spec.get("edges") or []:
        a, b = (e.get("kinase"), site_label(str(e.get("site")))) if e.get("kinase") else (e.get("tf"), e.get("gene"))
        edges.append(f"{a}→{b}" + ("*" if e.get("renormalise") is True else ""))
    if edges:
        short.append("ΔE-" + "+".join(edges))
        full.append("ΔE = removed interaction(s): " + ", ".join(edges)
                    + ("; *: the other edges of its row take over its share (renormalised)"
                       if any(e.get("renormalise") is True for e in spec.get("edges") or []) else ""))
    return " · ".join(short) or "custom", "; ".join(full) or "custom experiment"


def scenario_label(name: str) -> str:
    """A scenario in a legend, without the experiment (the plot title carries it): "predicted" for the unperturbed
    model, a dose as "25 %", a D5 scenario as "ABL2 inhibited" / "MYC knocked down", any other as "perturbed"."""
    if name == "baseline":
        return "predicted"
    m = re.search(r"\[([0-9.eE+-]+)\]$", name)
    if m:
        return f"{round(float(m.group(1)) * 100):g} %"
    if name.startswith("d5_inhibit_"):
        return f"{name[len('d5_inhibit_'):]} inhibited"
    if name.startswith("d5_knockdown_"):
        return f"{name[len('d5_knockdown_'):]} knocked down"
    return "perturbed"


_DASHES = [(), (8, 3), (3, 3), (10, 3, 2, 3), (1, 3), (14, 4)]


def scenario_style(name: str, k: int) -> dict:
    """Matplotlib style of a scenario, as on the page: a dose in blues (darker = stronger inhibition) with a dash
    pattern per run and 0 % in grey; any other scenario in the next perturbed colour."""
    import colorsys

    m = re.search(r"\[([0-9.eE+-]+)\]$", name)
    if not m:
        return {"color": PERTURBED_COLORS[k % len(PERTURBED_COLORS)], "lw": 1.7}
    f = float(m.group(1))
    if f == 0:
        return {"color": "#555b66", "lw": 1.7}
    r_, g_, b_ = colorsys.hls_to_rgb(196 / 360, (70 - 45 * f) / 100, .72)
    dash = _DASHES[k % len(_DASHES)]
    return {"color": (r_, g_, b_), "lw": 1.7, **({"dashes": dash} if dash else {})}


def regulators_of(edges: dict, var: str) -> str:
    """Kinases on a site (its state or phosphorylation drive), TFs of a gene (mRNA, TF input, synthesis): the
    subtitle of a plot."""
    head, _, rest = var.partition("_")
    if head in ("S", "X", "Xsite"):
        xs = [k for k, s in edges.get("kinase_site", []) if s == rest]
        what = "kinases"
    elif head in ("TFinput", "R", "synth"):
        xs = [tf for tf, g in edges.get("tf_gene", []) if g == rest]
        what = "TFs"
    else:
        return ""
    if not xs:
        return ""
    return f"{what}: {', '.join(xs[:10])}" + (f" +{len(xs) - 10}" if len(xs) > 10 else "")


def short_name(spec: dict) -> str:
    """A short file-name part of a custom experiment: ``ck-EGFR-x0_rm-EGFR-Y1172`` (at most 32 characters)."""
    bits = []
    for c in spec.get("controls") or []:
        code = CONTROLS.get(c.get("control"), ("x_",))[0].rstrip("_")
        who = "+".join(c.get("targets") or []) or "all"
        bits.append(f"{code}-{who}-x{float(c.get('scale', 1)):g}")
    for e in spec.get("edges") or []:
        a, b = (e.get("kinase"), e.get("site")) if e.get("kinase") else (e.get("tf"), e.get("gene"))
        lab = site_label(str(b)) if e.get("kinase") else str(b)
        gene, _, rest = lab.partition(" ")
        bits.append(f"rm-{a}-{rest if rest and gene == a else lab.replace(' ', '-')}"
                    + ("-rn" if e.get("renormalise") is True else ""))
    name = "_".join(bits) or "custom"
    while len(name) > 40 and "_" in name:  # drop whole parts, never cut one in half
        name = name.rsplit("_", 1)[0]
    return _slug(name if len(name) <= 40 else name[:40], 40)


def interactions(model) -> dict:
    """Kinase → site edges (``S_<site>`` uses ``Kt_<kinase>``) and TF → gene edges (``TFinput_<gene>`` uses the TF's
    ``TFD_``, ``Ptotal_``, ``Kt_`` or ``K_``)."""
    rules = rules_of(model)
    regulators = sorted(set(model.genes) | set(model.kinases))
    tokens = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    ks, tg = [], []
    for var, f in rules.items():
        head, _, rest = var.partition("_")
        if head not in ("S", "TFinput"):
            continue
        names = set(tokens.findall(f))
        if head == "S":
            ks += [[k, rest] for k in model.kinases if f"Kt_{k}" in names]
        else:
            tg += [[t, rest] for t in regulators if any(f"{p}_{t}" in names for p in ("TFD", "Ptotal", "Kt", "K"))]
    return {"kinase_site": sorted(ks), "tf_gene": sorted(tg)}


def definitions_of(model) -> dict:
    """How each variable is defined, for the page (as sbml4humans shows an element's math and its references;
    MIT, © 2021-2026 Matthias König, https://github.com/matthiaskoenig/sbml4humans): the assignment rule of a rule variable; for a state its ODE as
    the reactions that produce (+) and consume (−) it, with their rate laws."""
    import libsbml

    out = dict(rules_of(model))
    m = libsbml.readSBMLFromString(model.sbml).getModel()
    terms: dict = {}
    for r in m.getListOfReactions():
        law = libsbml.formulaToL3String(r.getKineticLaw().getMath()) if r.isSetKineticLaw() else r.getId()
        for sign, refs in (("−", r.getListOfReactants()), ("+", r.getListOfProducts())):
            for ref in refs:
                st = ref.getStoichiometry() if ref.isSetStoichiometry() else 1.0
                coef = "" if st == 1 else f"{st:g}·"
                terms.setdefault(ref.getSpecies(), []).append(f"{sign} {coef}[{r.getId()}: {law}]")
    for sid, ts in terms.items():
        out[sid] = f"d{sid}/dt = " + " ".join(ts)
    return {k: readable(v) for k, v in out.items()}


_UNITS = re.compile(r"\s(dimensionless|min|per_min|item|mole|litre|second)\b")


def readable(formula: str) -> str:
    """A formula without its unit annotations and with · for products (as a textbook prints it; sbml4humans)."""
    f = _UNITS.sub("", formula)
    f = re.sub(r"\(time - 0\) / 1\b", "time", f)
    return f.replace(" * ", " · ")


def references(definitions: dict, ids) -> tuple[dict, dict]:
    """(uses, used_by): the variables and parameters a definition names, and the variables naming each id."""
    tokens = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    known = set(ids)
    uses = {v: sorted({x for x in tokens.findall(d.split("=", 1)[-1] if d.startswith("d") else d) if x in known and x != v})
            for v, d in definitions.items()}
    used_by: dict = {}
    for v, xs in uses.items():
        for x in xs:
            used_by.setdefault(x, []).append(v)
    return uses, {k: sorted(v) for k, v in used_by.items()}


def variables_of(model) -> list:
    """Every state (``sim.run.outputs``), the site occupancies (``Xsite_``, ``with_site_occupancy``) and the drive and
    rate rules (``RULE_PREFIXES``), in that order."""
    rules = rules_of(model)
    states = (list(model.species) + sorted(v for v in rules if v.startswith("Ptotal_"))  # sim.run.outputs
              + [v for v in rules if v.startswith("Xsite_")])
    seen = set(states)
    rules = sorted(v for v in rules_of(model) if v.partition("_")[0] in RULE_PREFIXES and v not in seen)
    return states + rules


def site_carriers(sbml: str) -> dict:
    """``{(gene, site): [state ids]}``: the states that carry each phosphosite, read from the model's phosphorylation
    reactions (``rx_phosphorylation_*``, the site from the drive ``S_<gene>_<site>`` in the rate law): the products of
    the site's reactions and every state reachable from them by further phosphorylation (a phosphorylation only adds
    sites). Distributive and saturation: the site's own state ``X_<gene>_<site>``; sequential: the chain from the site
    to its end (KNOWN_ISSUES N20); combinatorial: every pattern ``M_<gene>_<mask>`` with the site's bit; generated
    forms (``F_<gene>_<code>``): the forms whose SBML name lists the site (``generated_site_carriers``). The sum of
    these states is the site occupancy the fit compares with the data (``exchange.petab.series_formula``)."""
    import libsbml

    m = libsbml.readSBMLFromString(sbml).getModel()
    copies = _compartment_copies(m) if m is not None else {}
    generated = generated_site_carriers(sbml)  # generated forms: the forms that name the site
    if generated:
        return _with_copies(generated, copies)
    genes = sorted((s.getId()[2:] for s in m.getListOfSpecies() if s.getId().startswith("R_")), key=len, reverse=True)
    onward: dict = {}  # state -> states one phosphorylation further
    direct: dict = {}  # (gene, site) -> products of its phosphorylation reactions
    for r in m.getListOfReactions():
        if not r.getId().startswith("rx_phosphorylation_") or r.getNumReactants() != 1 or r.getNumProducts() != 1:
            continue
        a, b = r.getReactant(0).getSpecies(), r.getProduct(0).getSpecies()
        onward.setdefault(a, set()).add(b)
        law = libsbml.formulaToL3String(r.getKineticLaw().getMath()) if r.isSetKineticLaw() else ""
        drive = next((t for t in re.findall(r"\bS_[A-Za-z0-9_]+", law)), None)
        if drive is None:
            continue
        gene = next((g for g in genes if drive.startswith(f"S_{g}_")), None)
        if gene is not None:
            direct.setdefault((gene, drive[len(gene) + 3:]), []).append(b)
    out = {}
    for key, starts in direct.items():
        seen, stack = [], list(starts)
        while stack:
            x = stack.pop(0)
            if x not in seen:
                seen.append(x)
                stack.extend(sorted(onward.get(x, ())))
        out[key] = seen
    return _with_copies(out, copies)


def _with_copies(carriers: dict, copies: dict) -> dict:
    """The carriers with each carrier's compartment copies after it ([[compartments]]: a site's observable sums the
    form over every compartment by default, model.templates); ``carriers`` unchanged without copies."""
    if not copies:
        return carriers
    return {key: [*states, *(c for x in states for c, _comp in copies.get(x, ()))] for key, states in carriers.items()}


def site_is_its_own_state(carriers) -> bool:
    """True when every phosphosite is carried only by its own state ``X_<gene>_<site>`` (the distributive family).

    Such a model needs no occupancy rule -- the state *is* the occupancy -- so ``with_site_occupancy`` returns it
    unchanged and no ``Xsite_<gene>_<site>`` exists in it. Anything that names a site's variable must ask here
    first: a panel that assumes ``Xsite_`` asks a distributive model for a selection it does not have, and the
    engine refuses the whole request (every curve comes back null).

    Args:
        carriers (dict): ``site_carriers(model.sbml)``.

    Returns:
        bool: Whether the sites are their own states.
    """
    return all(states == [f"X_{g}_{site}"] for (g, site), states in carriers.items())


def occupancy_id(gene: str, site: str, *, own_state: bool) -> str:
    """The id of the variable holding a site's occupancy, for a model ``with_site_occupancy`` has returned.

    Args:
        gene (str): The gene.
        site (str): The site.
        own_state (bool): ``site_is_its_own_state(carriers)`` of that model.

    Returns:
        str: ``X_<gene>_<site>`` when the site is its own state, else ``Xsite_<gene>_<site>``.
    """
    return f"X_{gene}_{site}" if own_state else f"Xsite_{gene}_{site}"


def with_site_occupancy(model):
    """The model with one assignment rule per phosphosite, ``Xsite_<gene>_<site>`` = the sum of the states carrying it
    (``site_carriers``), when a site is carried by more than its own state (sequential, combinatorial); the model
    unchanged otherwise. The rules only report: no rate law reads them, so every simulation is the model's own. The
    Explorer shows them as the phosphosites, with the observed points, as the fit does; the raw states stay
    available as states."""
    import libsbml

    from phoskintime.networkmodel.sim.model import FittedModel

    carriers = site_carriers(model.sbml)
    if site_is_its_own_state(carriers):
        return model
    doc = libsbml.readSBMLFromString(model.sbml)
    m = doc.getModel()
    for (g, site), states in carriers.items():
        pid = f"Xsite_{g}_{site}"
        if m.getElementBySId(pid) is not None:
            continue
        p = m.createParameter()
        p.setId(pid)
        p.setName(f"{g} {site} site occupancy")
        p.setConstant(False)
        sp = m.getSpecies(states[0])
        if sp is not None and sp.isSetSubstanceUnits():
            p.setUnits(sp.getSubstanceUnits())
        rule = m.createAssignmentRule()
        rule.setVariable(pid)
        rule.setMath(libsbml.parseL3Formula(" + ".join(states)))
    return FittedModel.from_sbml(libsbml.writeSBMLToString(doc), model.source)


_RULES: OrderedDict = OrderedDict()


def rules_of(model) -> dict:
    """``model.rules()`` (assignment rules as formulas), parsed once per model (by sha256; the last 2 kept)."""
    if model.sha256 not in _RULES:
        _RULES[model.sha256] = model.rules()
        while len(_RULES) > 2:
            _RULES.popitem(last=False)
    return _RULES[model.sha256]


# -------------------------------------------------------------------------------------------- simulation


def _last_observed(model) -> float:
    """The run's last observed time (minutes): the default end of a simulation (no time is built into the engine)."""
    times = tuple(getattr(model, "times", ()) or ())
    if not times or times[-1] <= 0:
        raise ValueError("the run has no observation tables (observations_scaled/); give the simulation's end "
                         "(grid.t_end)")
    return float(times[-1])

class _Stopped(Exception):
    pass


def new_result(scenarios, perturbations, variables, coarse, focus, fine) -> dict:
    """An empty result (NaN until a scenario is simulated): the coarse grid for every variable, the fine grid for
    the focus variables (None when the grid needs no fine level)."""
    S = len(scenarios)
    res = {"time": np.asarray(coarse, float), "scenarios": list(scenarios), "perturbations": dict(perturbations),
           "variables": list(variables), "values": np.full((S, len(coarse), len(variables)), np.nan, np.float32),
           "ready": np.zeros(S, bool), "bands": None, "fine": None}
    if fine is not None:
        res["fine"] = {"time": np.asarray(fine, float), "values": {v: np.full((S, len(fine)), np.nan, np.float32)
                                                                     for v in focus}, "ready": {v: np.zeros(S, bool) for v in focus}}
    return res


def after_data(sbml: str, after: dict | None) -> str:
    """The model's input curves after their last data point, for the Explorer's simulations only (the fit and the
    run's model are not changed).

    Every kinase drive ``K_<kinase>`` and every data-driven TF drive ``TFD_<tf>`` is a piecewise curve through the
    measured fold changes that ends with a constant: the value at the last data time t_last is held ("hold", the
    run's default: a sustained stimulus). With ``after = {"mode": "baseline", "tau": τ}`` that constant becomes a
    return to fold change 1, ``1 + (K(t_last) − 1)·exp(−(t − t_last)/τ)`` (a stimulus that fades), the curve the
    run's ``drive_extrapolation = "baseline"`` would write. Rules without such a final constant are left as they are.
    """
    if not after or after.get("mode", "hold") == "hold":
        return sbml
    mode = after.get("mode")
    if mode == "gp":  # uncertain continuation: the model follows the GP mean (draws: _groups and run_gp_bands)
        from phoskintime.networkmodel.app.extrapolation import continuation

        return continuation(sbml, float(after["t_end"]), scheme=after.get("scheme", "per_drive"))[0]
    tau = float(after.get("tau", 60.0))
    if mode == "baseline" and not tau > 0:
        raise ValueError("the time constant of the return to baseline must be > 0 min")
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    m = doc.getModel()
    for r in m.getListOfRules():
        var = r.getVariable() if r.isAssignment() else ""
        if not (var.startswith("K_") or var.startswith("TFD_")):
            continue
        node = r.getMath()
        n = node.getNumChildren()
        if node.getType() != libsbml.AST_FUNCTION_PIECEWISE or n < 3 or n % 2 == 0:
            continue  # no "otherwise" value: nothing is held
        other = node.getChild(n - 1)
        if not other.isNumber():  # a held value is a plain number (a pulse's decay, for one, is left alone)
            continue
        last = re.search(r"time\s*<=?\s*([0-9.eE+-]+)", libsbml.formulaToL3String(node.getChild(n - 2)))
        if not last:
            continue
        t_last, v = float(last.group(1)), float(other.getValue())
        if mode == "fit":  # τ fitted to the last measured values; hold when they do not head for baseline
            tau = _fit_tau(_knots(node, libsbml), t_last, v)
            if tau is None:
                continue
        if mode == "slope":  # τ from the curve's own slope at t_last; hold when it does not head for baseline
            slope = _end_slope(libsbml.formulaToL3String(node.getChild(n - 3)), t_last)
            if slope is None or abs(slope) < 1e-12 or (v - 1.0) * slope >= 0 or abs(v - 1.0) < 1e-9:
                continue
            tau = min(max(-(v - 1.0) / slope, 0.1), 10.0 * max(t_last, 1.0))
        tail = libsbml.parseL3FormulaWithModel(
            f"1 dimensionless + ({v!r} dimensionless - 1 dimensionless) * exp(-(time - {t_last!r} min) / {tau!r} min)", m)
        if tail is None:
            raise ValueError(f"cannot rewrite {var}: {libsbml.getLastParseL3Error()}")
        new = node.deepCopy()
        new.replaceChild(n - 1, tail)
        r.setMath(new)
    return libsbml.writeSBMLToString(doc)


_SEGMENT = re.compile(r"^[0-9eE.+\-*/()^ time]+$")


def _poly(segment: str):
    """A drive's cubic piece as a function of time (units stripped); None when it is not a plain polynomial."""
    expr = re.sub(r"\s*\b(dimensionless|min)\b", "", segment).replace("^", "**")
    if not _SEGMENT.match(expr.replace("**", "^")):
        return None
    return lambda x: float(eval(expr, {"__builtins__": {}}, {"time": x}))  # noqa: S307 - digits, operators, time


def _knots(node, libsbml) -> list:
    """(time, value) of the measured points of a drive rule: each cubic piece evaluated at its start time (the knot it
    begins at) and the last piece at the last data time."""
    n = node.getNumChildren()
    out = []
    starts = [0.0]
    for i in range(1, n - 1, 2):
        m = re.search(r"time\s*<=?\s*([0-9.eE+-]+)", libsbml.formulaToL3String(node.getChild(i)))
        if m:
            starts.append(float(m.group(1)))
    for i in range(0, n - 1, 2):  # piece i holds from starts[i // 2] to starts[i // 2 + 1]
        k = i // 2
        if k + 1 >= len(starts):
            break
        f = _poly(libsbml.formulaToL3String(node.getChild(i)))
        if f is None:
            continue
        try:
            out.append((starts[k], f(starts[k])))
            if k + 1 == len(starts) - 1:
                out.append((starts[k + 1], f(starts[k + 1])))
        except (ArithmeticError, SyntaxError, ValueError):
            continue
    return sorted(set((float(a), float(b)) for a, b in out if a >= 0))


def _fit_tau(knots, t_last: float, v: float, last: int = 4) -> float | None:
    """τ of ``1 + (v − 1)·exp(−(t − t_last)/τ)`` that best fits the last ``last`` measured values (least squares in
    log τ, bounded like the slope-matched τ); None (hold) when the values are not converging on baseline."""
    pts = [(a, b) for a, b in knots if a <= t_last][-last:]
    if len(pts) < 3 or abs(v - 1.0) < 1e-9:
        return None
    earlier = [b for a, b in pts[:-1]]
    if not all((b - 1.0) * (v - 1.0) > 0 for b in earlier) or np.mean([abs(b - 1.0) for b in earlier]) <= abs(v - 1.0):
        return None  # crossing baseline, or not getting closer to it: no decay rate in the data
    t = np.array([a for a, _ in pts]); y = np.array([b for _, b in pts])
    lo, hi = np.log(0.1), np.log(10.0 * max(t_last, 1.0))
    def sse(x):  # a very short τ overflows for the earlier points: an infinitely bad fit
        with np.errstate(over="ignore", invalid="ignore"):
            e = float(np.sum((y - 1.0 - (v - 1.0) * np.exp(-(t - t_last) / np.exp(x))) ** 2))
        return e if np.isfinite(e) else np.inf

    grid = np.linspace(lo, hi, 400)
    g = grid[int(np.argmin([sse(x) for x in grid]))]
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(sse, bounds=(max(lo, g - .1), min(hi, g + .1)), method="bounded")
    return float(np.exp(r.x))


def _end_slope(segment: str, t_last: float) -> float | None:
    """dK/dt at ``t_last`` of the last cubic piece of a drive rule (a formula in ``time``, units stripped), by a backward
    difference on the polynomial; None when the formula is not a plain polynomial in time."""
    expr = re.sub(r"\s*\b(dimensionless|min)\b", "", segment).replace("^", "**")
    if not _SEGMENT.match(expr.replace("**", "^")):
        return None
    f = lambda x: float(eval(expr, {"__builtins__": {}}, {"time": x}))  # noqa: E731, S307 - digits, operators, time
    h = max(abs(t_last), 1.0) * 1e-6
    try:
        return (f(t_last) - f(t_last - h)) / h
    except (ArithmeticError, SyntaxError, ValueError):
        return None


_LOADED: OrderedDict = OrderedDict()  # the simulation process's loaded models, by the SHA-256 of their SBML
LOADED_MODELS = 4


def _load(simulator, sbml: str, tmp: Path):
    """The model of ``sbml`` loaded by ``simulator``, kept for the next jobs (loading a large model takes seconds)."""
    h = hashlib.sha256(sbml.encode()).hexdigest()
    if h in _LOADED:
        _LOADED.move_to_end(h)
        return _LOADED[h]
    f = tmp / f"{h[:16]}.xml"
    f.write_text(sbml, encoding="utf-8")
    _LOADED[h] = simulator.load(f)
    while len(_LOADED) > LOADED_MODELS:
        _LOADED.popitem(last=False)
    return _LOADED[h]


def _groups(model, scenarios, perturbations, tmp: Path, simulator, after=None) -> list:
    """Scenarios grouped by model structure: [(loaded model, [scenario indices], GP draws)], the baseline's group
    first. GP draws (``{"values": {parameter id: values}, "graph": dependencies}``, after-data mode "gp" with draws)
    belong to a structure: a knockout may remove a drive."""
    from phoskintime.networkmodel.sim.experiments import apply_structure

    gp = after if after and after.get("mode") == "gp" else None
    groups: dict = {}
    for i, name in enumerate(scenarios):
        structure = apply_structure(model, perturbations[name])
        if gp:
            from phoskintime.networkmodel.app.extrapolation import continuation

            key = hashlib.sha256(structure.encode()).hexdigest()
            if key not in groups:
                sbml, values, report = continuation(structure, float(gp["t_end"]), int(gp.get("draws", 0)),
                                                    int(gp.get("seed", 0)), gp.get("scheme", "per_drive"))
                draws = {"values": values, "graph": report["graph"]} if values else {}
        else:
            sbml, draws = after_data(structure, after), {}
            key = hashlib.sha256(sbml.encode()).hexdigest()
        if key not in groups:
            groups[key] = (_load(simulator, sbml, tmp), [], draws)
        groups[key][1].append(i)
    return sorted(groups.values(), key=lambda g: g[1][0])


def run_scenarios(model, res: dict, keep: list, grid, target, *, t_end: float, stop, progress, simulator, groups):
    """Simulate every scenario of ``res`` as parallel sbmlsim scans (one per model structure, in blocks of
    scenarios), keeping ``keep`` on ``grid``; ``target(indices, block)`` stores each block (block[var]: [n, T]).
    Scenarios of a block are simulated on the engine's threads (all CPUs)."""
    from sbmlsim.simulation import Dimension, Scan

    from phoskintime.networkmodel.sim.experiments import parameter_changes
    from phoskintime.networkmodel.sim.run import _simulation

    grid = np.asarray(grid, float)
    per_point = max(1, len(grid) * len(keep))
    block = max(1, min(256, BLOCK_ELEMENTS // per_point))
    for loaded, idx, _draws in groups:
        sims = {}
        for i in idx:
            before, timed = parameter_changes(model, res["perturbations"][res["scenarios"][i]])
            # the output grid itself: sbmlsim reports the solution at these times (with time= alone it would only
            # interpolate between the simulation's own output times)
            sims[str(i)] = _simulation(tuple(grid), before, timed)
        scan = Scan(simulation=next(iter(sims.values())), dimensions=(Dimension("scenario", simulations=sims),))
        for a in range(0, len(idx), block):
            if stop():
                raise _Stopped()
            b = min(len(idx), a + block)
            r = simulator.run(loaded, scan, keep=list(keep), time=grid, points=range(a, b))
            target(idx[a:b], {v: np.asarray(r.ds[v].values, dtype=np.float32).reshape(b - a, len(grid)) for v in keep})
            progress(b - a)


def engine_threads() -> int:
    """Threads of the simulation engine: every CPU but two, which stay free for the app's server."""
    import os

    return max(1, (os.cpu_count() or 3) - 2)


def _worker_main(conn, stop_event) -> None:
    """The simulation process (one per app session, started on first use): it keeps one sbmlsim Simulator and its
    compiled models between jobs, runs the jobs the app sends and streams their results back block by block. The app's
    server never runs the engine itself, so it keeps answering while a scan runs."""
    from sbmlsim.simulator import Simulator

    from phoskintime.networkmodel.sim.model import FittedModel
    from phoskintime.networkmodel.sim.run import TOLERANCES

    import sbmlsim.parallel

    # sbmlsim takes any child process of multiprocessing for a worker of one of its pools and gives its scans one
    # core; this process is the app's only simulation process and starts no pool: its scans use engine_threads()
    sbmlsim.parallel.in_worker = lambda: False
    sim = Simulator(n_workers=engine_threads())
    sim.set_integrator_settings(**TOLERANCES)
    folder = tempfile.TemporaryDirectory(prefix="phoskintime_explorer_")  # the files of the loaded models
    keep_dir = Path(folder.name)
    models: OrderedDict = OrderedDict()
    pending: list = []
    while True:
        try:
            msg = pending.pop(0) if pending else conn.recv()
        except (EOFError, OSError):
            return
        if msg[0] == "quit":
            return
        if msg[0] == "warm":  # a run was opened: load its model, and fit its drives' GPs on the side
            try:
                text = Path(msg[1]).read_text(encoding="utf-8")
                _load(sim, text, keep_dir)
                from phoskintime.networkmodel.app.extrapolation import prepare_fits

                threading.Thread(target=prepare_fits, args=(text,), daemon=True).start()
            except Exception:  # noqa: BLE001, S110 - only a head start
                pass
            continue
        if msg[0] == "prepare_gp":  # the uncertain continuation was chosen: build and load its model for this end time
            try:
                from phoskintime.networkmodel.app.extrapolation import extend

                _load(sim, extend(Path(msg[1]).read_text(encoding="utf-8"), float(msg[2]),
                                  msg[3] if len(msg) > 3 else "per_drive")["sbml"], keep_dir)
            except Exception:  # noqa: BLE001, S110 - only a head start
                pass
            continue
        if msg[0] != "run":
            continue
        job = msg[1]

        def stop():  # set by the app (a shared flag: it does not wait for this process to read anything)
            return stop_event.is_set()

        try:
            if job["sha"] not in models:
                models[job["sha"]] = FittedModel.from_sbml(job["sbml"], job.get("source", "model.xml"))
                while len(models) > 2:
                    models.popitem(last=False)
            model = models[job["sha"]]
            res = {"scenarios": job["scenarios"], "perturbations": job["perturbations"],
                   "variables": job["variables"], "time": np.asarray(job["coarse"], float)}
            progress = lambda n: conn.send(("progress", int(n)))  # noqa: E731
            groups = _groups(model, res["scenarios"], res["perturbations"], keep_dir, sim, job.get("after"))
            if not job["refine_only"]:
                run_scenarios(model, res, res["variables"], res["time"],
                              lambda idx, block: conn.send(("coarse", idx, np.stack(
                                  [block[v] for v in res["variables"]], axis=-1))),
                              t_end=job["t_end"], stop=stop, progress=progress, simulator=sim, groups=groups)
            gp = any(g[2] for g in groups) and not job["refine_only"] and job["draws"] is None
            n = int((job.get("after") or {}).get("draws", 0))
            if gp and n > QUICK_DRAWS:  # a quick band right after the curves; the full one comes last
                conn.send(("bands", run_gp_bands(model, res, groups, job.get("band_vars") or [], sim, stop,
                                                 progress, first=QUICK_DRAWS), QUICK_DRAWS))
            if job["focus"]:
                run_scenarios(model, res, job["focus"], job["fine"],
                              lambda idx, block: conn.send(("fine", idx, block)),
                              t_end=job["t_end"], stop=stop, progress=progress, simulator=sim, groups=groups)
            if job["draws"] is not None:
                conn.send(("bands", run_bands(model, res, job["draws"], groups, sim, stop)))
                progress(len(res["scenarios"]))
            elif gp:
                conn.send(("bands", run_gp_bands(model, res, groups, job.get("band_vars") or [], sim, stop,
                                                 progress), n))
            conn.send(("done",))
        except _Stopped:
            conn.send(("stopped",))
        except Exception as exc:  # noqa: BLE001 - reported to the app
            conn.send(("error", f"{type(exc).__name__}: {exc}"))


def run_gp_bands(model, res: dict, groups, keep: list, simulator, stop, progress, first: int | None = None) -> dict:
    """Bands of the GP continuations (after-data mode "gp"): for each scenario every draw of its structure's input
    continuations, as one parallel scan on the coarse grid (the draws are the scan's parameter values, on top of the
    scenario's own changes), of the variables ``keep`` (the plotted ones); returns
    ``{scenario: {quantile: [T, V] array}}`` like ``run_bands`` (NaN for the variables not kept). Only the quantiles
    leave the simulation process. ``first``: only the first draws (a quick band before the full one); its scenarios
    are not counted as progress."""
    from sbmlsim.simulation import Dimension, Scan

    from phoskintime.networkmodel.app.extrapolation import vary
    from phoskintime.networkmodel.sim.experiments import parameter_changes
    from phoskintime.networkmodel.sim.run import _simulation

    grid = np.asarray(res["time"], float)
    keep = [v for v in keep if v in res["variables"]]
    cols = [res["variables"].index(v) for v in keep]
    qs = (0.025, 0.1, 0.5, 0.9, 0.975)
    bands = {}
    for loaded, idx, gp in groups:
        if not gp or not keep:
            continue
        draws = {pid: a[:first] for pid, a in vary(gp["values"], gp["graph"], keep).items()}  # upstream drives only
        D = len(next(iter(gp["values"].values()))[:first])
        if not draws:  # nothing upstream varies: one simulation (a drive that is not upstream), every quantile the same
            pid = next(iter(gp["values"]))
            draws, D = {pid: gp["values"][pid][:1]}, 1
        block = max(1, min(D, BLOCK_ELEMENTS // max(1, len(grid) * len(keep))))
        for i in idx:
            name = res["scenarios"][i]
            stack = np.empty((D, len(grid), len(keep)), np.float32)
            before, timed = parameter_changes(model, res["perturbations"][name])
            scan = Scan(simulation=_simulation(tuple(grid), before, timed),
                        dimensions=(Dimension("draw", values=dict(draws)),))
            for a in range(0, D, block):
                if stop():
                    raise _Stopped()
                b = min(D, a + block)
                r = simulator.run(loaded, scan, keep=list(keep), time=grid, points=range(a, b))
                for k, v in enumerate(keep):
                    stack[a:b, :, k] = np.asarray(r.ds[v].values, dtype=np.float32).reshape(b - a, len(grid))
            q = np.nanquantile(stack, qs, axis=0)
            out = {}
            for k, x in enumerate(qs):
                full = np.full((len(grid), len(res["variables"])), np.nan, np.float32)
                full[:, cols] = q[k]
                out[f"{x:g}"] = full
            bands[name] = out
            if first is None:
                progress(1)
    return bands


def run_bands(model, res: dict, draws, groups, simulator, stop):
    """Posterior bands (2.5, 50, 97.5 % of the value) on the coarse grid, draw by draw (presets only)."""
    from phoskintime.networkmodel.sim.run import QUANTILES, _simulate_one

    times = tuple(res["time"])
    bands = {}
    for loaded, idx, _draws in groups:
        for i in idx:
            name = res["scenarios"][i]
            stack = np.empty((len(draws), len(times), len(res["variables"])), dtype=np.float32)
            for d, row in enumerate(draws.to_dict("records")):
                if stop():
                    raise _Stopped()
                stack[d] = _simulate_one(simulator, loaded, model, times, res["perturbations"][name], res["variables"],
                                         values=dict(row))[1]
            q = np.nanquantile(stack, QUANTILES, axis=0)
            bands[name] = {f"{x:g}": q[k].astype(np.float32) for k, x in enumerate(QUANTILES)}
    return bands


def baseline_index(time, variables, baseline_times: dict) -> np.ndarray:
    """Per variable, the grid index of its fold-change reference: the run's baseline time of its layer (mRNA:
    ``rna``, e.g. 4 min; sites ``X_``/``Xsite_``: ``phospho``; everything else: ``protein``; usually 0), as the fit
    and its data use it."""
    t = np.asarray(time, float)
    bt = {k: float(v) for k, v in (baseline_times or {}).items()}
    at = lambda x: int(np.argmin(np.abs(t - x)))  # noqa: E731
    rna, other = at(bt.get("rna", 0.0)), at(bt.get("protein", 0.0))
    pho = at(bt.get("phospho", bt.get("protein", 0.0)))  # sites: the phospho baseline (simulate.py pho_b)
    return np.array([rna if v.startswith(("R_", "synth_", "TFinput_")) else pho if v.startswith(("X_", "Xsite_"))
                     else other for v in variables], dtype=int)


def derive(q: str, v, base, ref_index: int):
    """A derived quantity (``QUANTITIES``) of a curve ``v`` against the baseline curve ``base`` (in their own float
    type: float32 curves stay float32)."""
    v, base = np.asarray(v), np.asarray(base)
    with np.errstate(divide="ignore", invalid="ignore"):
        if q == "value":
            return v
        if q == "fold_change":
            ref = v[int(ref_index)]
            return v / np.where(np.abs(ref) > 1e-12, ref, np.nan)
        if q == "delta":
            return v - base
        if q == "log2_ratio":
            return np.log2(v / base)
    raise ValueError(f"quantity must be one of {QUANTITIES}")


def quantity(result: dict, q: str, scenario_index: int, var_index) -> np.ndarray:
    """One derived quantity of a scenario on the coarse grid, [T] or [T, V'] for the given variable indices."""
    v = result["values"][scenario_index][:, var_index].astype(float)
    base = result["values"][0][:, var_index].astype(float)
    if q == "fold_change":
        idx = np.asarray(result["fc_index"])[var_index]
        ref = v[idx, np.arange(v.shape[1])] if v.ndim > 1 else v[int(idx)]
        with np.errstate(divide="ignore", invalid="ignore"):
            return v / np.where(np.abs(ref) > 1e-12, ref, np.nan)
    return derive(q, v, base, 0)


def curve(result: dict, var: str, scenario: str):
    """(time, values, source) of one variable and scenario: the fine grid when it holds the variable for the
    scenario and the baseline, else the coarse grid."""
    si = result["scenarios"].index(scenario)
    fine = result.get("fine")
    if fine and var in fine["values"] and fine["ready"][var][si] and fine["ready"][var][0]:
        return fine["time"], fine["values"][var][si], fine["values"][var][0], "fine"
    vi = result["variables"].index(var)
    return result["time"], result["values"][si][:, vi], result["values"][0][:, vi], "coarse"


def m4(t, curves, t0=None, t1=None, px: int = 1200):
    """Indices to draw ``curves`` (arrays on ``t``) within [t0, t1] with at most ~4 points per pixel column: the
    first, last, minimum and maximum of every column of every curve (M4 decimation), so peaks survive. Vectorised over
    the curves (one pass over [curves, columns, points per column])."""
    t = np.asarray(t, float)
    lo = 0 if t0 is None else max(0, int(np.searchsorted(t, t0, "left")) - 1)
    hi = t.size if t1 is None else min(t.size, int(np.searchsorted(t, t1, "right")) + 1)
    n = hi - lo
    cols = max(16, int(px))
    if n <= 4 * cols:
        return np.arange(lo, hi)
    L = n // cols  # the last n - cols * L points join the last column through its end index
    seg = np.stack([np.asarray(c)[lo:lo + cols * L] for c in curves]).reshape(len(curves), cols, L)
    bad = np.isnan(seg)
    if bad.any():
        mn = np.where(bad, np.inf, seg).argmin(axis=2)
        mx = np.where(bad, -np.inf, seg).argmax(axis=2)
    else:
        mn, mx = seg.argmin(axis=2), seg.argmax(axis=2)
    base = lo + np.arange(cols) * L
    keep = np.concatenate([base, base + L - 1, [hi - 1], (base + mn).ravel(), (base + mx).ravel()])
    return np.unique(keep)


# --------------------------------------------------------------------------------------------- the session

class Explorer:
    """The explorer of one app session (see the module docstring)."""

    CACHE = 4
    MODELS = 2

    def __init__(self, session):
        self.session = session
        self._lock = threading.Lock()
        self._models: OrderedDict = OrderedDict()  # LRU of parsed models (MODELS)
        self._model_lock = threading.Lock()
        self.impact = lru_cache(maxsize=8)(self._impact)
        threading.Thread(target=_warm_matplotlib, daemon=True).start()  # PDF export without the first-import wait
        self._results: OrderedDict = OrderedDict()
        self._curves: OrderedDict = OrderedDict()  # derived curves of recent plots (LRU)
        self._engine = None  # (process, connection, stop flag) of the simulation process (_worker_main)
        self._last_model = None  # the model last opened: a new simulation process compiles it straight away
        self._send_lock = threading.Lock()
        self._sbgn: OrderedDict = OrderedDict()  # SBGN maps of recent (result, scenario) pairs (LRU, SBGN_CACHE)
        self._sbgn_lock = threading.Lock()
        self._webapp: OrderedDict = OrderedDict()  # exported sbmlsim-web bundles by run (LRU, WEBAPP_CACHE)
        self._webapp_lock = threading.Lock()
        self._job = {"key": None, "state": "idle", "done": 0, "total": 0, "message": "", "thread": None,
                     "stop": False}
        from phoskintime.networkmodel.app.latex import Store
        self._latex = Store()  # the models' formulas in LaTeX (SBML2LaTeX, when installed)

    # ---------------------------------------------------------------------------------------- the model

    def _source(self, run, bundle=None) -> tuple[Path, str]:
        """(run folder, run name): a run folder the app was started on (``Session.open_run``), or a run bundle
        opened from the command line or in the page (``Session.open_bundle``), whose folder holds the same files."""
        if bundle:
            return self.session.bundle_dir(bundle)
        return self.session.run_folder(run), run

    def _model(self, run, bundle=None):
        """(run folder, FittedModel, its metadata), cached by the model file's mtime."""
        from phoskintime.networkmodel import sim

        run_dir, _name = self._source(run, bundle)
        path = run_dir / "model" / "model.xml"
        if not path.is_file():
            raise FileNotFoundError(f"run {run} has no model/model.xml")
        key = (str(path), path.stat().st_mtime_ns)
        with self._model_lock:
            if key in self._models:
                self._models.move_to_end(key)
                return self._models[key]
            model = with_site_occupancy(sim.load(run_dir))  # sequential, combinatorial: sites as the fit sees them
            genes = sorted(set(model.genes) | set(model.kinases))
            variables = variables_of(model)
            variable_set = set(variables)
            occupancy = any(v.startswith("Xsite_") for v in variables)
            forms = form_names(model.sbml)  # generated forms F_<gene>_<code> by their SBML names
            forms.update(template_names(model.sbml))  # free kinases, complexes, compartment copies (model.templates)
            definitions = definitions_of(model)
            uses, used_by = references(definitions, list(variables) + list(model.parameters))
            params: dict = {}
            for pid, val in model.parameters.items():
                g = owner(pid, genes)
                if g:
                    params.setdefault(g, {})[pid] = val
            info = {"kinases": model.kinases, "genes": model.genes,
                    "sites": sorted(k[3:] for k in model.parameters if k.startswith("Dp_")),
                    "variables": [{"id": v, "label": var_label(v, variable_set, forms),
                                   "group": "state" if occupancy and v.startswith("X_") else
                                   GROUPS.get(v.partition("_")[0], "other"),
                                   "gene": owner(v, genes), "definition": definitions.get(v, ""),
                                   "uses": uses.get(v, []), "used_by": used_by.get(v, [])}
                                  for v in variables],
                    "parameters": params,
                    "controls": [{"key": k, "label": t, "target": kind} for k, (_, t, kind) in CONTROLS.items()],
                    "edges": interactions(model), "presets": list(EXPERIMENT_PRESETS), "quantities": list(QUANTITIES),
                    "draws": (run_dir / "posterior" / "posterior_samples.csv").is_file(),
                    "family": _family(run_dir, model)}
            self._models[key] = (run_dir, model, info)
            self._last_model = str(path)
            self._latex.start(path, model.sha256)  # in the background, once per model
            threading.Thread(target=self._send, args=(("warm", str(path)),), daemon=True).start()
            while len(self._models) > self.MODELS:
                self._models.popitem(last=False)
            return self._models[key]

    def model_info(self, run, bundle=None) -> dict:
        info = self._model(run, bundle)[2]
        return {**info, "run": self._source(run, bundle)[1] if bundle else run, "bundle": bundle or None}

    def latex(self, run, variable, bundle=None) -> dict:
        """A variable's definition in LaTeX (SBML2LaTeX): {state, latex}; see ``latex.Store.get``."""
        _, model, info = self._model(run, bundle)
        plottable = {v["id"] for v in info["variables"]}
        if variable not in plottable:
            raise KeyError(f"no variable {variable!r}")
        return self._latex.get(model.sha256, variable, plottable)

    # ------------------------------------------------------------------------------------------ the job

    def start(self, spec: dict) -> dict:
        """Start a simulation of ``spec``: ``{run | bundle, preset, target, fraction, t_off, controls, edges,
        grid: {t_end, n, spacing}, bands, focus}``; returns ``{key, state}``. ``focus``: the plotted variables,
        simulated on the fine grid when ``n`` exceeds ``COARSE_POINTS`` (every variable on the coarse grid). A result in
        memory is reused; focus variables it lacks are added (``refine``)."""
        if not isinstance(spec, dict):
            raise ValueError("the request body must be an experiment")
        run, bundle = spec.get("run"), spec.get("bundle") or None
        run_dir, model, info = self._model(run, bundle)
        if bundle:  # the run's own name (figure and data file names)
            run = self._source(run, bundle)[1]
            spec = {**spec, "run": run}
        grid = spec.get("grid") or {}
        t_end = float(grid["t_end"]) if grid.get("t_end") is not None else _last_observed(model)
        n, spacing = int(grid.get("n", 1000)), grid.get("spacing", "log")
        fine = dense_grid(t_end, n, spacing) if n > COARSE_POINTS else None
        coarse = dense_grid(t_end, min(n, COARSE_POINTS), spacing)
        experiments = build_experiments(model, spec, coarse)
        coarse = experiments[0].times  # with a pulse's withdrawal time
        after = spec.get("after_data") or {"mode": "hold"}
        if after.get("mode") not in ("hold", "baseline", "slope", "fit", "gp", "gp_mixed"):
            raise ValueError("after the data: 'hold', 'baseline', 'slope', 'fit', 'gp' or 'gp_mixed'")
        if after.get("mode") == "baseline" and not float(after.get("tau", 0)) > 0:
            raise ValueError("the time constant of the return to baseline must be > 0 min")
        if after["mode"] in ("gp", "gp_mixed"):
            n_draws = int(after.get("draws", 100))
            if not 0 <= n_draws <= 1000:
                raise ValueError("draws of the uncertain continuation: 0 to 1000")
            mixed = after["mode"] == "gp_mixed"  # experimental: TF drives share length scale and noise
            after = {"mode": "gp", "draws": n_draws, "seed": int(after.get("seed", 0)), "t_end": t_end,
                     **({"scheme": "mixed"} if mixed else {})}
        elif after["mode"] != "baseline":
            after = {"mode": after["mode"]}
        spec = {**spec, "after_data": after}
        canon = {k: spec.get(k) for k in ("run", "bundle", "preset", "target", "fraction", "t_off", "controls", "after_data",
                                          "edges", "grid", "bands")}
        key = hashlib.sha256(json.dumps({**canon, "model": model.sha256}, sort_keys=True, default=str).encode()
                             ).hexdigest()[:16]
        names = {v["id"] for v in info["variables"]}
        plotted = [v for v in (spec.get("focus") or []) if v in names][:48]
        focus = plotted if fine is not None else []
        with self._lock:
            if self._job["state"] == "running":
                raise BusyError("a simulation is already running: stop it first")
            if key in self._results:
                self._results.move_to_end(key)
                r = self._results[key]
                missing = [v for v in focus if not (r["fine"] and v in r["fine"]["values"])]
                if r["ready"].all() and not missing:
                    self._job.update(key=key, state="finished", done=1, total=1, message="from memory", stop=False)
                    return {"key": key, "state": "finished"}
                if r["ready"].all():
                    return self._refine_locked(key, r, missing)
            draws = None
            if spec.get("bands") and spec.get("preset", "custom") != "custom" and info["draws"]:
                from phoskintime.networkmodel.sim.run import load_draws
                draws = load_draws(run_dir, "laplace", n=200)
            scen = [(nm, pt) for e in experiments for nm, pt in e.scenarios()]
            variables = [v["id"] for v in info["variables"]]
            S = len(scen)
            size = S * len(coarse) * len(variables) * (4 if draws is not None else 1) + S * (len(fine or ())) * len(focus)
            if size > MAX_ELEMENTS:
                raise ValueError(f"{S} scenario(s) × {len(focus)} plotted variable(s) × {len(fine or ()):,} points need "
                                 f"{size:,} values (limit {MAX_ELEMENTS:,}): plot fewer variables, or use fewer time points")
            if draws is not None and len(draws) * len(coarse) * len(variables) * 4 > MAX_DRAW_BYTES:
                raise ValueError("posterior bands need too much memory: use fewer time points")
            gp_draws = spec["after_data"].get("draws", 0) if spec["after_data"]["mode"] == "gp" else 0
            if gp_draws and draws is None:
                size += 5 * S * len(coarse) * len(variables)
            if gp_draws and gp_draws * len(coarse) * max(1, len(plotted)) * 4 > MAX_DRAW_BYTES:
                raise ValueError("bands of the uncertain continuation need too much memory: use fewer draws, plotted "
                                 "variables or time points")
            res = new_result([s[0] for s in scen], dict(scen), variables, coarse, focus, fine)
            abbr, abbr_long = abbreviation(spec)
            if spec["after_data"]["mode"] == "baseline":
                abbr_long += (f"; after the last data point every kinase and TF drive returns to baseline "
                              f"(time constant {float(spec['after_data']['tau']):g} min)")
            elif spec["after_data"]["mode"] == "fit":
                abbr_long += ("; after the last data point each kinase and TF drive converging on baseline continues "
                              "there at the rate fitted to its last four measured values; the others are held")
            elif spec["after_data"]["mode"] == "gp":
                abbr_long += ("; after the last data point each kinase and TF drive continues along a Gaussian process "
                              "fitted to its measured values (log fold change, returning to baseline far from the data"
                              + ("; experimental: the TF drives share one length scale and noise level, the kinase drives "
                                 "have their own" if spec["after_data"].get("scheme") == "mixed" else "")
                              + "): the line follows its mean"
                              + (f", the bands span {gp_draws} drawn continuations (2.5–97.5 %)" if gp_draws else ""))
            elif spec["after_data"]["mode"] == "slope":
                abbr_long += ("; after the last data point each kinase and TF drive heading for baseline continues "
                              "there at its own final rate (slope-matched); the others are held")
            meta = {"spec": canon, "description": describe(spec), "run": run, "family": info["family"],
                    "abbr": abbr, "abbr_long": abbr_long,
                    "baseline_times": _baseline_times(run_dir), "t_end": t_end,
                    "model_sha256": model.sha256, "created": datetime.now().isoformat(timespec="seconds")}
            res.update(meta=meta, model=model, experiments=experiments, plotted=plotted,
                       fc_index=baseline_index(res["time"], variables, meta["baseline_times"]))
            self._insert(key, res)
            total = S * (2 if focus else 1) + (S if draws is not None or (gp_draws and plotted) else 0)
            t = threading.Thread(target=self._work, args=(key, res, focus, draws), daemon=True)
            self._job.update(key=key, state="running", done=0, total=total, message="", stop=False, thread=t)
            t.start()
        return {"key": key, "state": "running"}

    def _refine_locked(self, key, r, missing):
        """Add focus variables to a finished result's fine grid (the caller holds ``self._lock``)."""
        S, Tf = len(r["scenarios"]), len(r["fine"]["time"])
        if _elements(r) + S * Tf * len(missing) > MAX_ELEMENTS:
            raise ValueError(f"{len(missing)} more variable(s) at full resolution would need {S * Tf * len(missing):,} more values "
                             f"(limit {MAX_ELEMENTS:,} per result): plot fewer variables, or use fewer time points")
        for v in missing:
            r["fine"]["values"][v] = np.full((S, Tf), np.nan, np.float32)
            r["fine"]["ready"][v] = np.zeros(S, bool)
        t = threading.Thread(target=self._work, args=(key, r, missing, None, True), daemon=True)
        self._job.update(key=key, state="running", done=0, total=S, message="", stop=False, thread=t)
        t.start()
        return {"key": key, "state": "running"}

    def _insert(self, key, res):
        """Keep a result (the caller holds ``self._lock``); evict the oldest beyond ``CACHE`` or ``CACHE_ELEMENTS``."""
        self._results[key] = res
        evicted = False
        while len(self._results) > self.CACHE or (len(self._results) > 1 and sum(
                _elements(r) for r in self._results.values()) > CACHE_ELEMENTS):
            self._results.popitem(last=False)
            evicted = True
        if evicted:
            self.impact.cache_clear()  # its entries may belong to an evicted result

    def _conn(self):
        """The connection to the simulation process, started (spawned) when there is none or it has ended."""
        with self._send_lock:
            if self._engine is None or not self._engine[0].is_alive():
                import multiprocessing as mp

                ctx = mp.get_context("spawn")
                mine, theirs = ctx.Pipe()
                event = ctx.Event()
                proc = ctx.Process(target=_worker_main, args=(theirs, event), daemon=True,
                                   name="phoskintime-explorer-engine")
                proc.start()
                theirs.close()
                self._engine = (proc, mine, event)
            return self._engine[1]

    def _send(self, msg) -> None:
        conn = self._conn()
        with self._send_lock:
            conn.send(msg)

    def _work(self, key, res, focus, draws, refine_only=False):
        """Send the job to the simulation process and store the blocks it streams back (this thread only waits)."""
        t0 = _time.perf_counter()
        model = res["model"]
        job = {"sha": model.sha256, "sbml": model.sbml, "source": model.source, "scenarios": res["scenarios"],
               "perturbations": res["perturbations"], "variables": res["variables"], "coarse": res["time"],
               "fine": res["fine"]["time"] if res["fine"] else None, "focus": list(focus), "t_end": res["meta"]["t_end"],
               "refine_only": refine_only, "draws": draws, "after": res["meta"]["spec"].get("after_data"),
               "band_vars": list(res.get("plotted") or ())}
        outcome, message = "failed", ""
        try:
            conn = self._conn()
            engine = self._engine
            engine[2].clear()
            if self._job["stop"]:  # Stop pressed before the job reached the simulation process
                raise _Stopped()
            with self._send_lock:
                conn.send(("run", job))
            while True:
                msg = conn.recv()
                kind = msg[0]
                if kind == "progress":
                    self._progress(msg[1])
                elif kind == "coarse":
                    idx, arr = msg[1], msg[2]
                    res["values"][idx] = arr
                    res["ready"][idx] = True
                elif kind == "fine":
                    idx, block = msg[1], msg[2]
                    for v in focus:
                        res["fine"]["values"][v][idx] = block[v]
                        res["fine"]["ready"][v][idx] = True
                elif kind == "bands":
                    res["bands"] = msg[1]
                    res["bands_n"] = msg[2] if len(msg) > 2 else None
                    res["bands_version"] = res.get("bands_version", 0) + 1
                elif kind == "done":
                    outcome = "finished"
                    break
                elif kind == "stopped":
                    outcome, message = "stopped", "stopped"
                    break
                elif kind == "error":
                    message = self.session._hide(msg[1])
                    break
        except _Stopped:
            outcome, message = "stopped", "stopped"
        except (EOFError, OSError) as exc:  # the simulation process ended: stopped by Stop, or killed / out of memory
            if self._job["stop"]:
                outcome, message = "stopped", "stopped"
            else:
                message = f"the simulation process ended unexpectedly ({type(exc).__name__}); run the experiment again"
            self._engine = None
        if outcome != "finished":
            with self._lock:
                if not res["ready"].all():
                    self._results.pop(key, None)
            self._job.update(state=outcome, message=message or outcome)
            return
        fine_n = len(res["fine"]["time"]) if res["fine"] else 0
        msg = (f"{len(res['scenarios'])} scenario(s), {res['time'].size} times"
               + (f" (plotted variables: {fine_n:,})" if fine_n else "")
               + (f", bands from {res['bands_n']} draws" if res.get("bands_n") else "") + f", {_time.perf_counter() - t0:.1f} s")
        self._job.update(state="finished", message=msg)

    def _progress(self, n):
        self._job.update(done=self._job["done"] + int(n))

    def status(self) -> dict:
        """The job, and how many scenarios of its result are ready (the page fetches the result only when it grows)."""
        out = {k: v for k, v in self._job.items() if k not in ("thread", "stop")}
        r = self._results.get(out.get("key"))
        out["ready"] = int(r["ready"].sum()) if r is not None else 0
        out["bands"] = int(r.get("bands_version", 0)) if r is not None else 0
        out["bands_n"] = r.get("bands_n") if r is not None else None
        return out

    def prepare(self, spec: dict) -> dict:
        """Prepare the uncertain continuation (after-data mode "gp") of a run for an end time in the simulation process,
        before it is simulated: its model is built and loaded there (the drives' GPs are fitted when the run is
        opened). Returns at once."""
        _run_dir, model, _info = self._model(spec.get("run"), spec.get("bundle") or None)
        given = (spec.get("grid") or {}).get("t_end", spec.get("t_end"))
        t_end = float(given) if given is not None else _last_observed(model)
        scheme = "mixed" if (spec.get("after_data") or {}).get("mode") == "gp_mixed" else "per_drive"
        path = self._last_model
        if path and t_end > 0:
            threading.Thread(target=self._send, args=(("prepare_gp", path, t_end, scheme),), daemon=True).start()
        return {"state": "preparing", "t_end": t_end}

    def stop(self) -> dict:
        """Stop the running simulation: the simulation process is asked to stop between blocks, and ended if it has
        not stopped a second later (a block of a large scan can take long); the next experiment starts a new one."""
        if self._job["state"] == "running":
            self._job["stop"] = True
            engine = self._engine
            if engine is not None:
                engine[2].set()  # no lock and no pipe: Stop never waits for a busy simulation process
            threading.Timer(1.0, self._kill_if_running, args=(self._job.get("key"),)).start()
        return self.status()

    def _kill_if_running(self, key) -> None:
        if self._job["state"] == "running" and self._job.get("key") == key and self._engine is not None:
            proc = self._engine[0]
            proc.terminate()
            proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join(2)
            if self._last_model:  # a fresh simulation process, compiling the open model before the next experiment
                threading.Timer(0.5, lambda: self._send(("warm", self._last_model))).start()

    def impact_json(self, key, scenario, modality) -> dict:
        """``impact`` for the page: the 15 strongest Δ curves and an envelope of the others (no full curves)."""
        return {k: v for k, v in self.impact(key, scenario, modality).items() if k != "delta_full"}

    def _result(self, key) -> dict:
        if key not in self._results:
            raise KeyError("this result is no longer in memory: run the experiment again")
        return self._results[key]

    # -------------------------------------------------------------------------------------------- queries

    def result_info(self, key) -> dict:
        r = self._result(key)
        fine = r["fine"]
        return {"key": key, "scenarios": r["scenarios"], "ready": [s for s, ok in zip(r["scenarios"], r["ready"]) if ok],
                "variables": r["variables"], "n_times": int(r["time"].size), "t_end": float(r["time"][-1]),
                "fine": {"n_times": int(fine["time"].size), "variables": list(fine["values"])} if fine else None,
                "bands": r["bands"] is not None, "meta": r["meta"]}

    def plot_data(self, key, variables, q, scenarios, t0=None, t1=None, px=1200, observed=False) -> list:
        """Per variable, the curves to draw: baseline and ``scenarios`` (those simulated so far), the quantity ``q``,
        decimated to ``px`` pixel columns within [t0, t1] (``m4``) from the finest grid that holds them; bands and
        observed points when present. Returns [{var, label, source, n_total, time, series: {name: array}, bands,
        observed}]."""
        r = self._result(key)
        if not r["ready"][0]:
            return []
        names = set(r["variables"])
        scen = [s for s in scenarios if s in r["scenarios"] and s != "baseline"] or r["scenarios"][1:2]
        scen = [s for s in scen if r["ready"][r["scenarios"].index(s)]]
        run_dir = _run_dir(self, r) if observed and q == "fold_change" else None
        obs = observed_points(run_dir, variables) if run_dir else {}
        obs = {k: o for k, o in obs.items() if not (k.startswith("X_") and f"Xsite_{k[2:]}" in names)}  # chain states
        out = []
        for v in [x for x in variables if x in names]:
            curves, source = {}, "coarse"
            tt = None
            for s in ["baseline", *scen]:
                t, y, base, src = curve(r, v, s)
                if tt is None or t.size > tt.size:
                    tt, source = t, src
                curves[s] = (t, y, base)
            vi = r["variables"].index(v)
            ref_t = r["time"][int(r["fc_index"][vi])]
            series = self._derived(key, v, q, tuple(curves), source, tt.size, lambda: {
                s: derive(q, *((y, base) if t.size == tt.size else (np.interp(tt, t, y).astype(np.float32),
                                                                         np.interp(tt, t, base).astype(np.float32))),
                          int(np.argmin(np.abs(tt - ref_t)))).astype(np.float32, copy=False)
                for s, (t, y, base) in curves.items()})
            idx = m4(tt, list(series.values()), t0, t1, px)
            item = {"var": v, "label": var_label(v, names), "source": source, "n_total": int(tt.size), "time": tt[idx],
                    "series": {s: a[idx].astype(np.float32) for s, a in series.items()}, "bands": {},
                    "observed": obs.get(v)}
            if r["bands"] and q in ("value", "fold_change"):
                gp = r["meta"]["spec"].get("after_data", {}).get("mode") == "gp"  # the prediction's own band too
                for s in (["baseline", *scen] if gp else scen):
                    b = r["bands"].get(s)
                    if b:
                        lo = _band(b["0.025"][:, vi], r, s, vi, q)
                        hi = _band(b["0.975"][:, vi], r, s, vi, q)
                        item["bands"][s] = (np.interp(item["time"], r["time"], hi).astype(np.float32),
                                            np.interp(item["time"], r["time"], lo).astype(np.float32))
            out.append(item)
        return out

    def _derived(self, key, var, q, scenarios, source, n, compute) -> dict:
        """Derived curves of one plot, kept for the last few plots (panning and zooming reuse them)."""
        k = (key, var, q, scenarios, source, n)
        with self._lock:
            if k in self._curves:
                self._curves.move_to_end(k)
                return self._curves[k]
        val = compute()
        with self._lock:
            self._curves[k] = val
            while len(self._curves) > 64 or sum(a.size for d in self._curves.values() for a in d.values()) > 60_000_000:
                self._curves.popitem(last=False)
        return val

    def plot_binary(self, *args, **kwargs) -> bytes:
        """``plot_data`` as one binary message: a little-endian uint32 header length, the JSON header (padded to 8
        bytes) and, per plot, its times (float64), its curves and its band edges (float32, each padded to 8 bytes),
        in the order the header lists them."""
        plots = self.plot_data(*args, **kwargs)
        blobs, header = [], []
        for p in plots:
            n = int(p["time"].size)
            blobs.append(np.ascontiguousarray(p["time"], dtype="<f8").tobytes())
            for s in p["series"]:
                blobs.append(_pad8(np.ascontiguousarray(p["series"][s], dtype="<f4").tobytes()))
            for s in p["bands"]:
                for edge in p["bands"][s]:
                    blobs.append(_pad8(np.ascontiguousarray(edge, dtype="<f4").tobytes()))
            header.append({"var": p["var"], "label": p["label"], "source": p["source"], "n_total": p["n_total"],
                           "n": n, "series": list(p["series"]), "bands": list(p["bands"]), "observed": p["observed"]})
        head = _pad8(json.dumps({"plots": header}, separators=(",", ":")).encode(), b" ")
        return len(head).to_bytes(4, "little") + b"\0" * 4 + head + b"".join(blobs)

    def _impact(self, key, scenario, modality) -> dict:
        """Per-gene end-point log2 ratio, area of |Δ| and Δ over time (memoised per key, scenario and layer as
        ``self.impact``; a key names one simulated result, so a cached answer never goes stale)."""
        r = self._result(key)
        if scenario not in r["scenarios"] or scenario == "baseline":
            scenario = r["scenarios"][1] if len(r["scenarios"]) > 1 else "baseline"
        si, idx, t = r["scenarios"].index(scenario), {v: i for i, v in enumerate(r["variables"])}, r["time"]
        if not (r["ready"][si] and r["ready"][0]):
            raise FileNotFoundError(f"{scenario} is still being simulated")
        model = r["model"]
        rows, delta = [], {}
        for g in model.genes:
            v = f"R_{g}" if modality == "mrna" else (f"Ptotal_{g}" if f"Ptotal_{g}" in idx else f"P_{g}")
            if v not in idx:
                continue
            p, b = r["values"][si][:, idx[v]].astype(float), r["values"][0][:, idx[v]].astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                l2 = float(np.log2(p[-1] / b[-1]))
            d = p - b
            area = float(np.trapezoid(np.abs(d), t))
            rows.append({"gene": g, "log2_end": l2 if np.isfinite(l2) else None,
                         "area": area if np.isfinite(area) else None})
            delta[g] = d
        rows.sort(key=lambda x: -abs(x["log2_end"] or 0.0))
        mags = {g: float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else 0.0 for g, d in delta.items()}
        lines = sorted(mags, key=lambda g: -mags[g])[:15]
        rest = [delta[g] for g in delta if g not in set(lines)]
        with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            env = (np.nanmin(rest, axis=0), np.nanmax(rest, axis=0)) if rest else None
        return {"scenario": scenario, "modality": modality, "time": _clean(t), "rows": rows, "top": rows[:15],
                "delta": {g: _clean(delta[g]) for g in lines}, "delta_full": delta,
                "envelope": {"lo": _clean(env[0]), "hi": _clean(env[1]), "n": len(rest)} if env else None}

    # -------------------------------------------------------------------------------------------- exports

    def _stem(self, r: dict, scenario: str | None = None) -> str:
        m = r["meta"]
        spec = m["spec"]
        if scenario and scenario not in ("custom",):
            what = scenario
        elif (spec.get("preset") or "custom") == "custom":
            what = short_name(spec)
        else:
            what = "-".join(str(x) for x in (spec["preset"], spec.get("target")) if x)
        return f"{_slug(m['run'], 22)}_{_slug(m['family'], 14)}_{_slug(what, 28)}"

    def export_data(self, key, fmt, variables=None) -> tuple[bytes, str, str]:
        r = self._result(key)
        idx = {v: i for i, v in enumerate(r["variables"])}
        variables = [v for v in (variables or r["variables"]) if v in idx]
        cols = [idx[v] for v in variables]
        if fmt == "npz":
            buf = io.BytesIO()
            extra = {}
            if r["fine"]:  # the plotted variables at full resolution
                fv = [v for v in r["fine"]["values"] if v in set(variables)]
                if fv:
                    extra = {"fine_time": r["fine"]["time"], "fine_variables": np.array(fv),
                             "fine_values": np.stack([r["fine"]["values"][v] for v in fv], axis=-1)}
            np.savez_compressed(buf, time=r["time"], values=r["values"][:, :, cols], scenarios=np.array(r["scenarios"]),
                                variables=np.array(variables), labels=np.array([var_label(v, set(r["variables"])) for v in variables]),
                                info_json=np.array(json.dumps(r["meta"], default=str)), **extra)
            return buf.getvalue(), f"{self._stem(r)}.npz", "application/octet-stream"
        T = r["time"].size
        rows = len(r["scenarios"]) * T * len(cols)
        if rows > MAX_ROWS_EXPORT:
            raise ValueError(f"{rows:,} rows are too many for a table export (limit {MAX_ROWS_EXPORT:,}): save NumPy, or "
                             "CSV of the plotted variables only")
        frames = []
        for s, name in enumerate(r["scenarios"]):
            q = {k: quantity(r, k, s, cols) for k in QUANTITIES}
            frames.append(pd.DataFrame({"scenario": name, "time": np.repeat(r["time"], len(cols)),
                                        "variable": np.tile(variables, T),
                                        "label": np.tile([var_label(v, set(r["variables"])) for v in variables], T),
                                        **{k: a.ravel() for k, a in q.items()}}))
        df = pd.concat(frames, ignore_index=True)
        if fmt == "csv":
            return df.to_csv(index=False).encode(), f"{self._stem(r)}.csv", "text/csv; charset=utf-8"
        if fmt == "parquet":
            buf = io.BytesIO()
            df.to_parquet(buf, index=False)
            return buf.getvalue(), f"{self._stem(r)}.parquet", "application/vnd.apache.parquet"
        raise ValueError("format must be csv, parquet or npz")

    def export_sbml(self, key, scenario) -> tuple[bytes, str, str]:
        """The SBML model of a scenario as simulated: structure, parameter values, timed changes as events; checked
        with libSBML (errors refuse the export)."""
        r = self._result(key)
        if scenario not in r["perturbations"]:
            raise KeyError(f"no scenario {scenario!r}")
        text = scenario_sbml(r["model"], r["perturbations"][scenario], r["meta"], scenario)
        return text.encode(), f"{self._stem(r, scenario)}.xml", "application/xml"

    SBGN_CACHE = 4

    def _sbgn_maps(self, key, scenario) -> dict:
        """The SBGN maps of a scenario as simulated (``sbgn.maps`` of ``scenario_sbml``), kept for the last few."""
        from phoskintime.networkmodel.app import sbgn

        r = self._result(key)
        if scenario not in r["perturbations"]:
            raise KeyError(f"no scenario {scenario!r}")
        with self._sbgn_lock:
            hit = self._sbgn.get((key, scenario))
            if hit is not None:
                self._sbgn.move_to_end((key, scenario))
                return hit
            m = r["meta"]
            text = scenario_sbml(r["model"], r["perturbations"][scenario], m, scenario, check=False)
            note = (f"Run {m['run']} ({m['family']} model), scenario {scenario}: {m['description']}. The model of the "
                    "scenario as the PhosKinTime Explorer simulated it; timed changes (SBML events) are not drawn.")
            out = sbgn.maps(text, stem="map", family=m["family"], note=note)
            self._sbgn[(key, scenario)] = out
            while len(self._sbgn) > self.SBGN_CACHE:
                self._sbgn.popitem(last=False)
            return out

    WEBAPP_CACHE = 2
    #: genes a web app declares a page for, unless the caller asks for others
    WEBAPP_GENES = 12

    def webapp(self, run, bundle=None, genes=None, points: int = 300) -> dict:
        """Build (or reuse) the static sbmlsim-web bundle of a run and report what it holds.

        The bundle is written under the workspace, once per run and gene selection, and served by the app
        (``/api/explorer/webapp_file``). Nothing is fetched from the network: the page loads the engine, the
        compiled model and the custom elements of sbmlsim-web from that directory, which the app's CSP allows
        because it is the app's own origin.

        Args:
            run (str | None): The name of an opened run folder (``Session.open_run``), or None with a bundle.
            bundle (str | None): An opened run bundle instead of a run folder.
            genes (list | None): The genes to give a page; by default ``panels.build``'s own choice (up to
                ``DEFAULT_MAX_GENES``, genes with phosphosites first).
            points (int): Points per curve.

        Returns:
            dict: ``{"id", "contract", "title", "pages", "panels", "bytes", "seconds", "files", "web"}``.
        """
        from phoskintime.networkmodel.sim import panels_bundle

        run_dir, name = self._source(run, bundle)
        chosen = tuple(genes) if genes else None
        # the fingerprint of the export recipe belongs in the key: a bundle is derived, and verify() accepts a
        # stale one as sound, so without it a change to the declaration is served from an old directory for ever
        recipe = panels_bundle.recipe_fingerprint()
        # and the structural variants it carries: they are named in the environment for this build
        # (``PHOSKINTIME_WEBAPP_VARIANTS``), and a key without them serves the bundle of the old selection
        variants = tuple(vid for vid, _label, _perts in panels_bundle.structural_default())
        token = hashlib.sha256(f"{run_dir}|{chosen}|{points}|{variants}|{recipe}".encode()).hexdigest()[:12]
        with self._webapp_lock:
            hit = self._webapp.get(token)
            if hit is not None:
                self._webapp.move_to_end(token)
                return hit
            out_dir = self.session.workspace / WEBAPP_DIR / token
            built = out_dir / panels_bundle.MODEL_ID
            try:  # a build left half-written (an interrupted export) is built again, not served
                info = panels_bundle.verify(built)
            except (OSError, ValueError):
                _, model, _info = self._model(run, bundle)
                panels_bundle.export(run_dir, out_dir, genes=list(chosen) if chosen else None, points=int(points),
                                     model=model)
                info = panels_bundle.verify(built)
            web = built / "web" / "VERSION.json"
            out = {**info, "id": token, "run": name,
                   "web": json.loads(web.read_text(encoding="utf-8")) if web.is_file() else {}}
            self._webapp[token] = out
            while len(self._webapp) > self.WEBAPP_CACHE:
                self._webapp.popitem(last=False)
            self._prune_webapps(keep=token)
            return out

    def _prune_webapps(self, *, keep: str) -> list[str]:
        """Delete built bundles beyond ``WEBAPP_CACHE``, newest kept, never ``keep``.

        The key of a bundle carries the recipe fingerprint, so every change of the export leaves the earlier
        directories unreachable; each is tens of megabytes. They are derived files under the workspace and are
        rebuilt on demand.

        Args:
            keep (str): The token that must survive whatever its age.

        Returns:
            list: The tokens removed.
        """
        import re
        import shutil

        root = self.session.workspace / WEBAPP_DIR
        if not root.is_dir():
            return []
        kept = re.compile(r"^[0-9a-f]{12}$")
        here = [d for d in root.iterdir() if d.is_dir() and kept.match(d.name)]
        here.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        gone = []
        for d in here[max(1, self.WEBAPP_CACHE):]:
            if d.name == keep:
                continue
            try:
                shutil.rmtree(d)
                gone.append(d.name)
            except OSError:  # in use on another platform, or already gone: it is only a cache
                pass
        return gone

    def webapp_file(self, token: str, name: str) -> tuple[bytes, str]:
        """One file of a built web app: its bytes and its content type.

        Args:
            token (str): The ``id`` ``webapp`` returned.
            name (str): The file, relative to the bundle directory.

        Returns:
            tuple: ``(bytes, content type)``.

        Raises:
            FileNotFoundError: No such file in that bundle.
        """
        from phoskintime.networkmodel.sim import panels_bundle

        root = (self.session.workspace / WEBAPP_DIR / _token(token) / panels_bundle.MODEL_ID).resolve()
        path = (root / name).resolve()
        if not str(path).startswith(str(root) + os.sep) or not path.is_file():
            raise FileNotFoundError(f"{name} is no file of the web app {token}")
        return path.read_bytes(), WEBAPP_TYPES.get(path.suffix, "application/octet-stream")

    def webapp_archive(self, token: str) -> tuple[bytes, str, str]:
        """A built web app as one zip: the portable copy, ready to unpack and open anywhere.

        It is the same directory the page itself is served from, which `panels_bundle.write_standalone` already
        made self-contained: its own `index.html`, the custom elements, the compiled model and the engine, every
        path inside it relative and no token in any of them. The solver is WebAssembly, so the unpacked copy
        simulates exactly as this page does with no Python, no server of ours and no network -- only a static
        file server, because a browser refuses WebAssembly and workers over `file://` (the README says so).

        Args:
            token (str): The ``id`` ``webapp`` returned.

        Returns:
            tuple: ``(the zip, its file name, its content type)``.

        Raises:
            FileNotFoundError: No such built app.
        """
        import io
        import zipfile

        from phoskintime.networkmodel.sim import panels_bundle

        root = (self.session.workspace / WEBAPP_DIR / _token(token) / panels_bundle.MODEL_ID).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"the web app {token} is not built")
        top = f"phoskintime-webapp-{_token(token)}"
        buf = io.BytesIO()
        # stored, not deflated: the bulk is the wasm engine and the compiled model, which do not compress much,
        # and a 20 MB deflate stalls the request for seconds
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    zf.write(path, f"{top}/{path.relative_to(root).as_posix()}")
        return buf.getvalue(), f"{top}.zip", "application/zip"

    def export_sbgn(self, key, scenario, kind) -> tuple[bytes, str, str]:
        """A scenario's SBGN-ML map: ``kind`` pd (Process Description) or af (Activity Flow)."""
        from phoskintime.networkmodel.app.sbgn import KINDS

        if kind not in KINDS:
            raise ValueError("SBGN map: pd (Process Description) or af (Activity Flow)")
        out = self._sbgn_maps(key, scenario)
        return out[kind], f"{self._stem(self._result(key), scenario)}_{kind}.sbgn", "application/xml"

    def sbgn_view(self, key, scenario, kind) -> dict:
        """A scenario's SBGN map as the page draws it: glyphs, arcs, counts, the map's name and libsbgnpy's notice."""
        from phoskintime.networkmodel.app.sbgn import KINDS, LIBSBGNPY_NOTICE

        if kind not in KINDS:
            raise ValueError("SBGN map: pd (Process Description) or af (Activity Flow)")
        out = self._sbgn_maps(key, scenario)
        counts = {f"n_{k}": n for k, n in out["report"][kind].items()}  # n_glyphs, n_arcs (glyphs/arcs: the lists)
        return {**out["view"][kind], **counts, "kind": kind, "name": KINDS[kind], "scenario": scenario,
                "notice": LIBSBGNPY_NOTICE}

    def export_figure(self, req: dict) -> tuple[bytes, str, str]:
        r = self._result(req.get("key"))
        fmt = req.get("fmt", "png")
        if fmt not in ("png", "pdf"):
            raise ValueError("format must be png or pdf")
        data = figure(self, r, req, fmt)
        return data, f"{figure_name(r, req)}.{fmt}", "image/png" if fmt == "png" else "application/pdf"


def figure_name(r: dict, req: dict) -> str:
    """A figure's file name: run and model family, then the figure's title and the experiment as suffixes, e.g.
    ``run-01_combinatorial_EGFR-mRNA_KO-EGFR`` (one plot), ``..._6-plots_KO-EGFR``, ``..._change-over-time-mRNA_KO-EGFR``."""
    m = r["meta"]
    panel = req.get("panel", "trajectories")
    if panel == "trajectories":
        names = [v for v in req.get("vars") or [] if v in r["variables"]][:12]
        title = var_label(names[0], r["variables"]) if len(names) == 1 else f"{len(names)}-plots"
    else:
        mod = "mRNA" if req.get("modality", "mrna") == "mrna" else "protein"
        title = f"{'change-over-time' if panel == 'delta' else 'impact'}-{mod}"
        if req.get("scenario") and req.get("scenario") not in ("custom", r["meta"]["spec"].get("preset")):
            title += f"-{req['scenario']}"
    experiment = m.get("abbr") or "experiment"
    return f"{_slug(m['run'], 22)}_{_slug(m['family'], 14)}_{_slug(title, 40)}_{_slug(experiment, 32)}"


def _pad8(b: bytes, fill: bytes = b"\0") -> bytes:
    return b + fill * (-len(b) % 8)


def _band(arr, r, scenario, vi, q):
    if q == "fold_change":
        v0 = float(r["values"][r["scenarios"].index(scenario)][int(r["fc_index"][vi]), vi])
        return arr / (v0 if abs(v0) > 1e-12 else np.nan)
    return arr


def _warm_matplotlib() -> None:
    """Import Matplotlib once in the background (several seconds the first time)."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: F401
        from matplotlib.figure import Figure  # noqa: F401
    except Exception:  # noqa: BLE001, S110 - only a head start
        pass


def _baseline_times(run_dir: Path) -> dict:
    """The run's baseline times per layer (``model_spec/spec.json``), {} when not recorded."""
    try:
        spec = json.loads((Path(run_dir) / "model_spec" / "spec.json").read_text(encoding="utf-8"))
        return dict((spec.get("settings") or {}).get("baseline_times") or {})
    except (OSError, ValueError):
        return {}


def _family(run_dir: Path, model) -> str:
    try:
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        fam = (meta.get("effective_settings") or {}).get("model")
        if fam:
            return str(fam)
    except (OSError, ValueError):
        pass
    import libsbml
    m = libsbml.readSBMLFromString(model.sbml).getModel()
    return (m.getId() if m else "model").removeprefix("phoskintime_")


def observed_points(run_dir, variables) -> dict:
    """Observed fold changes of the run (``observations_scaled/``) for ``R_``, ``Ptotal_`` and ``X_`` variables."""
    out = {}
    folder = Path(run_dir) / "observations_scaled"
    stamp = tuple(f.stat().st_mtime_ns if f.is_file() else 0 for f in (folder / f"{n}.csv" for n in ("rna", "protein", "phospho")))
    tables = _observed_tables(str(folder), stamp)
    for v in variables:
        head, _, rest = v.partition("_")
        if head == "R" and "rna" in tables:
            d = tables["rna"][tables["rna"]["protein"].astype(str) == rest]
        elif head == "Ptotal" and "protein" in tables:
            d = tables["protein"][tables["protein"]["protein"].astype(str) == rest]
        elif head in ("X", "Xsite") and "phospho" in tables:
            p = tables["phospho"]
            d = p[(p["protein"].astype(str) + "_" + p["psite"].astype(str)) == rest]
        else:
            continue
        if len(d):
            d = d.sort_values("time")
            out[v] = {"time": _clean(d["time"]), "fc": _clean(d["fc"])}
    return out


# ---------------------------------------------------------------------------------------------------- SBML

def scenario_sbml(model, perturbations, meta: dict, scenario: str, check: bool = True) -> str:
    """The scenario's SBML: ``apply_structure``, then the initial parameter changes as values and the timed changes as
    events (trigger ``time >= t``, persistent, no delay); libSBML consistency errors raise ``ValueError``."""
    import libsbml

    from phoskintime.networkmodel.sim.experiments import apply_structure, parameter_changes

    doc = libsbml.readSBMLFromString(after_data(apply_structure(model, perturbations), meta["spec"].get("after_data")))
    m = doc.getModel()
    before, timed = parameter_changes(model, perturbations)
    for pid, val in before.items():
        m.getParameter(pid).setValue(float(val))
    for k, (t, changes) in enumerate(timed):
        ev = m.createEvent()
        ev.setId(f"explorer_change_{k}")
        ev.setUseValuesFromTriggerTime(True)
        trig = ev.createTrigger()
        trig.setInitialValue(False)
        trig.setPersistent(True)
        trig.setMath(libsbml.parseL3FormulaWithModel(f"time >= {float(t)!r} min", m))
        for pid, val in changes.items():
            p = m.getParameter(pid)
            p.setConstant(False)
            ea = ev.createEventAssignment()
            ea.setVariable(pid)
            unit = p.getUnits() or "dimensionless"
            ea.setMath(libsbml.parseL3FormulaWithModel(f"{float(val)!r} {unit}", m))
    m.setId(_slug(f"{m.getId()}_{scenario}", 60).replace("-", "_").replace(".", "_").replace("+", "_"))
    note = (f"<body xmlns=\"http://www.w3.org/1999/xhtml\"><p>PhosKinTime Explorer: run {meta['run']}, scenario "
            f"{scenario} ({meta['description']}); fitted model sha256 {meta['model_sha256']}; {meta['created']}.</p></body>")
    m.appendNotes(note)
    if not check:  # the SBGN maps: validated as SBGN; sbmlutils' unit check takes minutes on a large model
        return libsbml.writeSBMLToString(doc)
    from sbmlutils.validation import ValidationOptions, validate_doc

    import contextlib

    with contextlib.redirect_stdout(io.StringIO()):  # sbmlutils prints a one-line report
        # units_consistency off: it is the whole cost of validating a model of this size and it finds nothing.
        # Measured on a 206-gene run (6.5 MB): the unit category alone 650.9 s and 0 messages, every other
        # category together 1.08 s and 0 messages (V47; the same check and the same figure as
        # `exchange.sbml_model.validate_sbml`, which skips it for the export, the fit and every simulated
        # System). The scenario differs from the fitted model only in parameter values and event assignments,
        # which carry the unit of the parameter they set, so there is no new unit for the check to look at.
        # backend "libsbml": libSBML's full verdict, as before sbmlutils 0.27 made its partial Rust check the
        # default (a clean partial report does not establish that the model is valid).
        result = validate_doc(doc, options=ValidationOptions(log_errors=False, modeling_practice=False,
                                                             units_consistency=False, backend="libsbml"),
                              title=scenario)
    if not result.is_valid():
        errors = [doc.getError(i).getMessage().strip() for i in range(doc.getNumErrors())
                  if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR]
        raise ValueError(f"the scenario's SBML is not valid (sbmlutils: {result.error_count} error(s)): "
                         f"{(errors or ['see sbmlutils'])[0][:300]}")
    return libsbml.writeSBMLToString(doc)


# -------------------------------------------------------------------------------------------------- figures

def figure(explorer, r: dict, req: dict, fmt: str) -> bytes:
    """A panel as PNG (300 dpi) or PDF in the CBC 2026 style, with the view of the page (scales, ranges)."""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    panel = req.get("panel", "trajectories")
    q = req.get("quantity", "value")
    with matplotlib.rc_context(STYLE):
        if panel == "trajectories":
            idx = {v: i for i, v in enumerate(r["variables"])}
            variables = [v for v in req.get("vars") or [] if v in idx][:12]
            if not variables:
                raise ValueError("choose at least one variable")
            scen = [s for s in req.get("scenarios") or [] if s in r["scenarios"] and s != "baseline"]
            fig = Figure(figsize=(6.2, 3.1 * len(variables)))
            fig.subplots_adjust(left=.14, right=.96, top=1 - .5 / (3.1 * len(variables)), bottom=.5 / (3.1 * len(variables)),
                                hspace=.75)
            axs = fig.subplots(len(variables), 1, sharex=True, squeeze=False)[:, 0]
            xl = req.get("xlim") or [None, None]
            plots = explorer.plot_data(req.get("key"), variables, q, scen, xl[0], xl[1], px=1500,
                                       observed=bool(req.get("observed")))
            edges = _edges_of(explorer, r)
            found = req.get("changepoints") if isinstance(req.get("changepoints"), dict) else {}
            for ax, p in zip(axs, plots):
                t = p["time"]
                colors = {"baseline": PREDICTED_COLOR, "observed": "#222222"}
                ax.plot(*_xy(t, p["series"]["baseline"], req), color=PREDICTED_COLOR, lw=1.5, ls="--", label="predicted")
                if "baseline" in p["bands"]:  # uncertain continuation of the inputs (after-data mode "gp")
                    hi, lo = p["bands"]["baseline"]
                    tt, lo2 = _xy(t, lo, req)
                    ax.fill_between(tt, lo2, _xy(t, hi, req)[1], color=PREDICTED_COLOR, alpha=.15, lw=0)
                for k, s in enumerate(x for x in p["series"] if x != "baseline"):
                    st = scenario_style(s, k)
                    c = st["color"]
                    colors[s] = c
                    ax.plot(*_xy(t, p["series"][s], req), label=scenario_label(s), **st)
                    if s in p["bands"]:
                        hi, lo = p["bands"][s]
                        tt, lo2 = _xy(t, lo, req)
                        ax.fill_between(tt, lo2, _xy(t, hi, req)[1], color=c, alpha=.2, lw=0)
                if p["observed"]:
                    ax.scatter(*_xy(np.asarray(p["observed"]["time"], float), np.asarray(p["observed"]["fc"], float), req),
                               color="#222222", s=18, zorder=4, label="observed")
                regs = regulators_of(edges, p["var"])
                ax.set_title(f"{p['label']} · {r['meta'].get('abbr', '')}", loc="left", weight="bold", pad=16 if regs else 6)
                if regs:
                    ax.text(0, 1.015, regs, transform=ax.transAxes, fontsize=8, color="#555555", ha="left", va="bottom")
                ax.set_ylabel(QUANTITY_LABELS[q])
                _axes(ax, req, t)
                _changepoints(ax, found.get(p["var"]), colors)
            axs[-1].set_xlabel(_xlabel(req))
            for ax in axs:
                _legend(fig, ax, fontsize=8)
        elif panel == "delta":
            imp = explorer.impact(req.get("key"), req.get("scenario"), req.get("modality", "mrna"))
            t = r["time"]
            fig = Figure(figsize=(7.2, 4.4))
            fig.subplots_adjust(left=.12, right=.96, top=.9, bottom=.13)
            ax = fig.subplots()
            top = set(imp["delta"])  # the 15 strongest, as on the page
            k = 0
            for g, d in imp["delta_full"].items():
                d = np.asarray(d, dtype=float)
                if g in top:
                    ax.plot(*_xy(t, d, req), color=PERTURBED_COLORS[k % len(PERTURBED_COLORS)], lw=1.6, label=g)
                    k += 1
                else:
                    ax.plot(*_xy(t, d, req), color=BASELINE_COLOR, lw=.7, alpha=.3)
            ax.axhline(0, color=".6", lw=.6)
            ax.set_ylabel(f"Δ {'mRNA' if imp['modality'] == 'mrna' else 'protein'} vs predicted")
            ax.set_xlabel(_xlabel(req))
            ax.set_title(f"Change over time · {r['meta'].get('abbr', '')}", loc="left", weight="bold")
            _axes(ax, req, t)
            _legend(fig, ax, fontsize=7, ncol=2)
        elif panel == "impact":
            imp = explorer.impact(req.get("key"), req.get("scenario"), req.get("modality", "mrna"))
            rows = [x for x in imp["rows"] if x["log2_end"] is not None and x["area"] is not None]
            fig = Figure(figsize=(6.4, 5.0), layout="constrained")
            ax = fig.subplots()
            x = np.array([x["log2_end"] for x in rows], float)
            y = np.array([x["area"] for x in rows], float)
            lim = float(np.nanmax(np.abs(x))) if x.size and np.nanmax(np.abs(x)) > 0 else 1.0
            sc = ax.scatter(x, y, c=x, cmap="RdBu_r", vmin=-lim, vmax=lim, s=26, edgecolors="none")
            for row in rows[:15]:
                ax.annotate(row["gene"], (row["log2_end"], row["area"]), xytext=(4, 3), textcoords="offset points",
                            fontsize=8)
            ax.axvline(0, color=".6", lw=.6)
            ax.set_xlabel("log₂ ratio at the end time")
            ax.set_ylabel("Area of |Δ| over time")
            ax.set_title(f"Impact · {r['meta'].get('abbr', '')} · {imp['modality']}", loc="left", weight="bold")
            fig.colorbar(sc, ax=ax, shrink=.8, label="log₂ ratio")
            _axes(ax, {**req, "xscale": "linear"}, None)
        else:
            raise ValueError("panel must be trajectories, delta or impact")
        buf = io.BytesIO()
        FigureCanvasAgg(fig)
        fig.savefig(buf, format=fmt, dpi=300, bbox_inches="tight", pad_inches=.08)
    return buf.getvalue()


@lru_cache(maxsize=4)
def _observed_tables(folder: str, stamp: tuple) -> dict:
    """The run's observation tables, read once per folder and file times (``stamp``)."""
    tables = {}
    for name in ("rna", "protein", "phospho"):
        f = Path(folder) / f"{name}.csv"
        if f.is_file():
            tables[name] = pd.read_csv(f)
    return tables


def _run_dir(explorer, r):
    """The run folder of a result (its model in the model cache)."""
    with explorer._model_lock:
        for run_dir, model, _ in explorer._models.values():
            if model.sha256 == r["meta"]["model_sha256"]:
                return run_dir
    return None


def _elements(r: dict) -> int:
    """Values a result holds: its trajectories (both grids) and its band quantiles."""
    bands = r.get("bands") or {}
    fine = sum(a.size for a in (r.get("fine") or {}).get("values", {}).values())
    return int(r["values"].size + fine + sum(a.size for b in bands.values() for a in b.values()))


def _xy(t, y, req):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if req.get("xscale") == "log":
        keep = t > 0
        return t[keep], y[keep]
    return t, y


def _xlabel(req) -> str:
    return "Time (min, log)" if req.get("xscale") in ("log", "symlog") else "Time (min)"


def _edges_of(explorer, r) -> dict:
    """The interactions of a result's model (for the kinase/TF subtitles)."""
    with explorer._model_lock:
        for _, model, info in explorer._models.values():
            if model.sha256 == r["meta"]["model_sha256"]:
                return info["edges"]
    return interactions(r["model"])


def _legend(fig, ax, **kw) -> None:
    """A legend inside the axes where it covers no data; when every inside place would, beside the axes (right),
    so the plotting area keeps its size (the PDF is cropped to its content)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    canvas = fig.canvas if isinstance(fig.canvas, FigureCanvasAgg) else FigureCanvasAgg(fig)
    fig.draw_without_rendering()  # the axis limits and transforms as they will be drawn
    renderer = canvas.get_renderer()
    pts = []
    for line in ax.get_lines():
        xy = np.asarray(line.get_xydata(), float)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy):
            pts.append(ax.transData.transform(xy))
    for col in ax.collections:
        off = np.asarray(col.get_offsets(), float)
        if off.size:
            pts.append(ax.transData.transform(off))
    for txt in ax.texts:  # changepoint labels: points along each label
        bb = txt.get_window_extent(renderer)
        f = np.linspace(0, 1, 7)
        pts.append(np.column_stack([bb.x0 + f * bb.width, bb.y0 + f * bb.height]))
    pts = np.concatenate(pts) if pts else np.zeros((0, 2))
    for loc in ("upper right", "upper left", "lower right", "lower left", "center right", "center left"):
        leg = ax.legend(loc=loc, frameon=False, **kw)
        bb = leg.get_window_extent(renderer).expanded(1.04, 1.08)  # a little room around the text
        inside = (pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)
        if not inside.any():
            return
        leg.remove()
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, frameon=False, **kw)


def _fmt_time(t: float) -> str:
    """A changepoint time as the page writes it: whole minutes from 100 min, else three significant digits."""
    return str(round(t)) if abs(t) >= 100 else f"{t:.3g}"


def _changepoints(ax, curves, colors: dict) -> None:
    """The changepoints the page found for a plot (cpdust.wasm; ``[{"curve", "times"}]``): every second segment of the
    first curve with changepoints (the prediction when it has any) lightly shaded, a thin dashed line per changepoint in
    its curve's colour, and "t = …" in small type along the line, only where it touches no other label."""
    if not isinstance(curves, list):
        return
    lo, hi = ax.get_xlim()
    logx = ax.get_xscale() == "log"
    clean = []
    for c in curves[:20]:
        if not isinstance(c, dict) or c.get("curve") not in colors or not isinstance(c.get("times"), list):
            continue
        ts = sorted(float(x) for x in c["times"][:500] if isinstance(x, (int, float)) and np.isfinite(x)
                    and not (logx and x <= 0))
        if ts:
            clean.append((c["curve"], ts))
    if not clean:
        return
    clean.sort(key=lambda c: c[0] != "baseline")  # the prediction first (shading, label priority)
    edges = clean[0][1]
    for j in range(0, len(edges), 2):
        a, b = max(edges[j], lo), (min(edges[j + 1], hi) if j + 1 < len(edges) else hi)
        if b > a:
            ax.axvspan(a, b, color="#1b1f27", alpha=.06, lw=0, zorder=0)
    trans = ax.get_xaxis_transform()
    gap = 5.5 * 1.35 * ax.figure.dpi / 72  # the height of a label line, in display units
    lines = []
    for curve, ts in clean:
        inside = [x for x in ts if lo < x < hi]
        if inside:
            ax.vlines(inside, 0, 1, transform=trans, colors=colors[curve], lw=.6, linestyles=(0, (3, 2)), alpha=.9,
                      zorder=1.5)
            lines += [(ax.transData.transform((x, 1.0))[0], x, curve) for x in inside]
    taken, labelled = [], []  # (from, to) in display x of the labels placed; their lines
    for px, x, curve in lines:
        if any(abs(px - q) < 1 for q in labelled):  # curves changing at the same time: one label
            continue
        for side in (-1, 1):  # left of the line, else right of it: where no other line or label is
            a, b = sorted((px, px + side * gap))
            if any(a - .5 < q < b + .5 for q, _, _ in lines if abs(q - px) >= 1) or any(a < v and u < b for u, v in taken):
                continue
            taken.append((a, b))
            labelled.append(px)
            ax.annotate(f"t = {_fmt_time(x)}", (x, .985), xycoords=trans, xytext=(1.2 * side, 0),
                        textcoords="offset points", rotation=90, ha="right" if side < 0 else "left", va="top",
                        fontsize=5.5, color=colors[curve])
            break
    ax.set_xlim(lo, hi)


def _axes(ax, req, t):
    xs, ys = req.get("xscale", "linear"), req.get("yscale", "linear")
    if t is not None:
        if xs == "log":
            ax.set_xscale("log")
        elif xs == "symlog":
            pos = np.asarray(t, float)[np.asarray(t, float) > 0]
            ax.set_xscale("symlog", linthresh=float(pos.min()) if pos.size else 1.0)
    if ys == "log":
        ax.set_yscale("log")
    elif ys == "symlog":
        lo, hi = ax.get_ylim()
        ax.set_yscale("symlog", linthresh=max(1e-3 * max(abs(lo), abs(hi)), 1e-12))
    for lim, setter in ((req.get("xlim"), ax.set_xlim), (req.get("ylim"), ax.set_ylim)):
        if lim and len(lim) == 2 and all(v is not None for v in lim):
            setter(float(lim[0]), float(lim[1]))
    ax.grid(axis="y", alpha=.2)
    ax.minorticks_off()
