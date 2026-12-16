"""The sbmlsim-web declaration of a finished run: its model as an interactive app of panels.

``build(run_dir)`` reads a run folder (or anything ``explorer._source`` resolves, a bundle included) and returns the
``sbmlsim.panel`` tree the web app is built from: an ``App`` with its pages, and the ``Panel`` of every page. The
declaration is written in Python, not into the model: ``sbmlsim.project.Project`` takes ``panels`` as "the override
for a model whose SBML carries no" annotation, so **the run's own ``model/model.xml`` is never touched** (hard rule
1). Only the copy ``exchange.panels_sbml.enriched`` writes carries the extra rules the panels read.

The pages of a network model are generated, not enumerated: a run has hundreds of genes, so each gene gets its own
page of three panels (mRNA, total protein, phosphosites) and the kinase and TF drives share one. A phosphosite is
the occupancy the fit uses (``Xsite_<gene>_<site>``, ``explorer.with_site_occupancy``), never a single chain state
or pattern, so what the app draws is what ``model_trajectories.csv`` holds.

Nothing here simulates, reads the network or writes a file: the builder is pure, so a test can build the tree of
every model family from a small synthetic model.
"""
from __future__ import annotations

import json
from pathlib import Path

#: panels of one gene, in the order its page shows them
LAYERS = ("mrna", "protein", "phospho")
#: y label per layer and for a drive
Y_LABELS = {"mrna": "mRNA (fold change)", "protein": "total protein (fold change)",
            "phospho": "site occupancy (fold change)", "drive": "activity (fold change)"}
#: the observation table of a layer, in ``observations_scaled/``
DATASETS = {"mrna": "rna", "protein": "protein", "phospho": "phospho"}
#: how many genes one app declares by default (a page each); the rest are reachable by rebuilding with ``genes``
DEFAULT_MAX_GENES = 50


def _slug(text: str) -> str:
    """``text`` as a panel or page id: letters, digits and underscores."""
    return "".join(c if (c.isalnum() or c == "_") else "_" for c in str(text))


def baseline_values(model) -> dict:
    """The value every curve starts at, from the model's initial amounts.

    The run's observations are fold changes against the first measured time, so a panel must deliver fold changes
    too or the points and the curve are on different scales (the fit compares the same ratio,
    ``baselines.model_fold_change``). The curves are therefore divided by the value they start at, which for the
    initial state is the sum of the initial amounts of the species behind each one.

    Args:
        model: The fitted model, already carrying the occupancy rules (``explorer.with_site_occupancy``).

    Returns:
        dict: ``{curve id: initial value}`` for the mRNA, protein, site and drive curves that have one.
    """
    import libsbml

    from phoskintime.networkmodel.app.explorer import site_carriers

    m = libsbml.readSBMLFromString(model.sbml).getModel()
    if m is None:
        return {}
    amount = {}
    for s in m.getListOfSpecies():
        v = s.getInitialAmount()
        amount[s.getId()] = float(v) if v == v else 0.0
    out = {}
    for sid, value in amount.items():
        if sid.startswith(("R_", "K_", "TFD_")):
            out[sid] = value
    for (gene, site), states in site_carriers(model.sbml).items():
        out[f"Xsite_{gene}_{site}"] = sum(amount.get(s, 0.0) for s in states)
    for gene in model.genes:  # total protein: the unmodified form and every modified one
        total = sum(v for sid, v in amount.items()
                    if sid == f"P_{gene}" or sid.startswith((f"X_{gene}_", f"M_{gene}_")))
        if total:
            out[f"Ptotal_{gene}"] = total
    return out


def _curve(cid: str, label: str, base: dict | None):
    """A curve delivered as a fold change against its own start, when its baseline is known."""
    from sbmlsim.panel import LinearConversion, PanelCurve

    value = (base or {}).get(cid)
    if not value or abs(value) < 1e-12:
        return PanelCurve(id=cid, label=label)
    return PanelCurve(id=cid, label=label, unit="dimensionless",
                      conversion=LinearConversion(factor=1.0 / float(value)))


def gene_panels(gene: str, sites, end: float, *, start: float = 0.0, points: int = 300,
                data: bool = True, have: dict | None = None, base: dict | None = None) -> list:
    """The three panels of one gene: mRNA, total protein and its phosphosites.

    Args:
        gene (str): The gene id.
        sites (list): Its site ids, in model order (empty: no phospho panel).
        end (float): The last time of the run (minutes).
        start (float): The first time.
        points (int): Points of the simulated curve.
        data (bool): Attach the run's observed points (``PanelData``).
        have (dict | None): The series the run measured (``observed_index``); without it every series is declared.
        base (dict | None): The value each curve starts at (``baseline_values``), to deliver fold changes.

    Returns:
        list: The panels, as ``sbmlsim.panel.Panel``.
    """
    from sbmlsim.panel import Panel, PanelSimulation

    from phoskintime.networkmodel.app.explorer import site_label

    sim = PanelSimulation(start=float(start), end=float(end), points=int(points))
    out = []
    for layer in LAYERS:
        if layer == "phospho" and not sites:
            continue
        if layer == "mrna":
            curves = [_curve(f"R_{gene}", f"{gene} mRNA", base)]
        elif layer == "protein":
            curves = [_curve(f"Ptotal_{gene}", f"{gene} total protein", base)]
        else:
            curves = [_curve(f"Xsite_{gene}_{s}", site_label(f"{gene}_{s}"), base) for s in sites]
        panel = Panel(id=f"{_slug(gene)}_{layer}", title=f"{gene} {layer}", curves=curves, simulation=sim,
                      x_label="time (min)", y_label=Y_LABELS[layer])
        if data:
            points_of = _panel_data(gene, layer, sites, have)
            if points_of:
                panel = panel.model_copy(update={"data": points_of})
        out.append(panel)
    return out


def observed_index(run_dir) -> dict:
    """Which series a run actually measured, so no panel claims data the tables have not.

    A gene is in a layer only when ``observations_scaled/<table>.csv`` has a row for it; the reader of the bundle
    refuses a selection no row matches, so a declaration must not make one.

    Args:
        run_dir (Path | None): The run folder.

    Returns:
        dict: ``{"mrna": {gene}, "protein": {gene}, "phospho": {(gene, site)}}``; empty sets without a run.
    """
    import pandas as pd

    out: dict = {"mrna": set(), "protein": set(), "phospho": set()}
    if run_dir is None:
        return out
    for layer, table in DATASETS.items():
        f = Path(run_dir) / "observations_scaled" / f"{table}.csv"
        if not f.is_file():
            continue
        try:
            frame = pd.read_csv(f)
        except (OSError, ValueError):
            continue
        if layer == "phospho":
            if {"protein", "psite"} <= set(frame.columns):
                out[layer] = {(str(a), str(b)) for a, b in zip(frame["protein"], frame["psite"], strict=False)}
        elif "protein" in frame.columns:
            out[layer] = {str(a) for a in frame["protein"]}
    return out


def _panel_data(gene: str, layer: str, sites, have: dict | None = None) -> list:
    """The observed points of one gene and layer, as ``PanelData`` over ``observations_scaled/<table>.csv``.

    Only the series ``have`` (``observed_index``) lists are declared; without it every series is.
    """
    from sbmlsim.panel import PanelData

    table = DATASETS[layer]
    if layer == "phospho":
        keep = [s for s in sites if have is None or (gene, s) in have["phospho"]]
        return [PanelData(id=f"{_slug(gene)}_{_slug(s)}_obs", label=f"{gene} {s} (measured)", dataset=table,
                          x="time", y="fc", sel={"protein": gene, "psite": s}, curve=f"Xsite_{gene}_{s}")
                for s in keep]
    if have is not None and gene not in have[layer]:
        return []
    curve = f"R_{gene}" if layer == "mrna" else f"Ptotal_{gene}"
    return [PanelData(id=f"{_slug(gene)}_{layer}_obs", label=f"{gene} (measured)", dataset=table, x="time", y="fc",
                      sel={"protein": gene}, curve=curve)]


def drive_panel(kinases, tf_drives, end: float, *, start: float = 0.0, points: int = 300, base: dict | None = None):
    """One panel of the kinase activities ``K_`` and the TF data drives ``TFD_`` (at most ``MAX_CURVES`` curves)."""
    from sbmlsim.panel import MAX_CURVES, Panel, PanelSimulation

    curves = ([_curve(f"K_{k}", f"{k} kinase activity", base) for k in kinases]
              + [_curve(f"TFD_{t}", f"{t} TF drive", base) for t in tf_drives])
    return Panel(id="drives", title="Kinase and TF drives", curves=curves[:MAX_CURVES],
                 simulation=PanelSimulation(start=float(start), end=float(end), points=int(points)),
                 x_label="time (min)", y_label=Y_LABELS["drive"])


#: the two single-target presets a knob can drive: the knob prefix, the parameter of its target and the label
PRESETS = {"inhibit": ("ck_", "inhibited kinase", "catalytic activity"),
           "knockdown": ("A_", "knocked-down gene", "basal transcription")}


def experiment_knobs(targets, *, kind: str = "inhibit", max_grid: int = 64, steps: int = 8) -> list:
    """The knobs of the experiment panel: which kinase is inhibited, and by how much.

    A knob here sets no target: the formulas of ``derived_targets`` read it, which is how a knob reaches a parameter
    the model computes from several of them (``PanelSimulation.derived``). The grid the bundle precomputes is the
    product over the knobs and is bounded by ``sbmlsim.panel.MAX_GRID`` (64), so the targets offered are capped: the
    page answers a knob between grid points by interpolating, never by simulating, which is what makes it free to
    drag.

    Args:
        targets (list): What may be perturbed (kinases to inhibit, genes to knock down), in index order.
        kind (str): ``inhibit`` or ``knockdown`` (``PRESETS``).
        max_grid (int): The most grid points one request of the panel may cost.
        steps (int): Steps of the fraction knob.

    Returns:
        list: The knobs, as ``sbmlsim.panel.Knob`` (empty without a target).
    """
    from sbmlsim.panel import Choice, Knob

    if not targets:
        return []
    _prefix, what, _ = PRESETS[kind]
    keep = list(targets)[:max(1, int(max_grid) // max(1, int(steps)))]
    return [Knob(id=f"{kind}_target", label=what, default=0, kind="choice",
                 choices=[Choice(label=str(k), value=i) for i, k in enumerate(keep)]),
            Knob(id=f"{kind}_fraction", label="reduced by", default=0.0, kind="range",
                 min=0.0, max=1.0, steps=int(steps), unit="dimensionless")]


def derived_targets(model, targets, *, kind: str = "inhibit") -> dict:
    """``{parameter: formula}``: the catalytic activity of each offered kinase, as the knobs set it.

    The Explorer's ``inhibit`` preset multiplies ``ck_<kinase>`` by ``1 - fraction`` (``sim.experiments``), and
    ``knockout`` is the fraction 1. The same arithmetic is written here as a formula of the knobs, so the engine
    applies it and nothing is computed in JavaScript: a kinase is scaled only while it is the selected target.

    Args:
        model: The fitted model (for each parameter's fitted value).
        targets (list): What the knobs offer, in index order.
        kind (str): ``inhibit`` (scales ``ck_<kinase>``) or ``knockdown`` (scales ``A_<gene>``).

    Returns:
        dict: The formula of every parameter of ``targets`` that the model has.
    """
    prefix = PRESETS[kind][0]
    out = {}
    for i, name in enumerate(targets):
        pid = f"{prefix}{name}"
        base = model.parameters.get(pid)
        if base is None:
            continue
        out[pid] = (f"{float(base)!r} * (1 - {kind}_fraction * "
                    f"piecewise(1, {kind}_target == {i}, 0))")
    return out


def experiment_panel(gene: str, sites, end: float, model, targets, *, kind: str = "inhibit",
                     start: float = 0.0, points: int = 300, max_grid: int = 64, steps: int = 8,
                     base: dict | None = None):
    """The experiment panel: one gene's site occupancies under a kinase inhibition the knobs set.

    Only this panel carries knobs, so only it pays for the precomputed grid; the gene panels stay a single run each.

    Returns:
        tuple: ``(Panel, [Knob])``, or ``(None, [])`` when the model offers no kinase or the gene no site.
    """
    from sbmlsim.panel import Panel, PanelSimulation

    from phoskintime.networkmodel.app.explorer import site_label

    knobs = experiment_knobs(targets, kind=kind, max_grid=max_grid, steps=steps)
    if not knobs or not sites:
        return None, []
    offered = [c.label for c in knobs[0].choices]
    derived = derived_targets(model, offered, kind=kind)
    if not derived:
        return None, []
    sim = PanelSimulation(start=float(start), end=float(end), points=int(points), derived=derived)
    curves = [_curve(f"Xsite_{gene}_{s}", site_label(f"{gene}_{s}"), base) for s in sites]
    what = "a kinase inhibited" if kind == "inhibit" else "a gene knocked down"
    panel = Panel(id=f"experiment_{kind}", title=f"{gene}: {what}", curves=curves, simulation=sim,
                  x_label="time (min)", y_label=Y_LABELS["phospho"], knobs=knobs,
                  subtitle=f"the knobs set {PRESETS[kind][2]}; the page simulates the model as the Explorer does")
    return panel, knobs


def build(run_dir, *, genes=None, end: float | None = None, points: int = 300, data: bool = True,
          model=None, family: str | None = None, title: str | None = None, experiments: bool = True):
    """The app declaration of a run: ``(App, {panel id: Panel})``.

    Args:
        run_dir (Path | None): The run folder, for the title, the family and the observed points. ``None`` builds
            from ``model`` alone (a test, or a model without a run).
        genes (list | None): The genes to give a page, in order. ``None`` takes the model's first
            ``DEFAULT_MAX_GENES``.
        end (float | None): The last time (minutes); the run's observed last time when it can be read, else 960.
        points (int): Points per curve.
        data (bool): Attach the observed points.
        model: A ``FittedModel``; read from ``run_dir`` when omitted.
        family (str | None): The model family, for the subtitle.
        title (str | None): The app title; the run's name by default.
        experiments (bool): Add the experiment page, whose knobs cost a precomputed grid.

    Returns:
        tuple: ``(sbmlsim.panel.App, dict[str, sbmlsim.panel.Panel])``.
    """
    from sbmlsim.panel import App, AppPage

    from phoskintime.networkmodel.app.explorer import site_carriers, with_site_occupancy

    run_dir = Path(run_dir) if run_dir is not None else None
    if model is None:
        from phoskintime.networkmodel import sim

        model = sim.load(run_dir)
    model = with_site_occupancy(model)
    carriers = site_carriers(model.sbml)
    sites: dict[str, list] = {}
    for gene, site in carriers:
        sites.setdefault(gene, []).append(site)
    all_genes = list(model.genes)
    chosen = [g for g in (genes if genes is not None else all_genes[:DEFAULT_MAX_GENES]) if g in set(all_genes)]
    if end is None:
        end = _last_time(run_dir)
    if family is None and run_dir is not None:
        family = _family_of(run_dir, model)
    have = observed_index(run_dir) if (data and run_dir is not None) else None
    base = baseline_values(model)  # the curves are delivered as fold changes, as the data and the fit are
    panels: dict = {}
    pages = []
    for gene in chosen:
        ps = gene_panels(gene, sites.get(gene, []), end, points=points,
                         data=data and run_dir is not None, have=have, base=base)
        for p in ps:
            panels[p.id] = p
        pages.append(AppPage(id=_slug(gene), title=gene, panels=[p.id for p in ps]))
    drives = drive_panel(model.kinases, _tf_drives(model), end, points=points, base=base)
    panels[drives.id] = drives
    pages.append(AppPage(id="drives", title="Drives", panels=[drives.id]))
    if experiments and chosen:
        gene = chosen[0]
        shown = []
        for kind, offered in (("inhibit", model.kinases), ("knockdown", all_genes)):
            panel, _knobs = experiment_panel(gene, sites.get(gene, []), end, model, offered, kind=kind,
                                             points=points, base=base)
            if panel is not None:
                panels[panel.id] = panel
                shown.append(panel.id)
        if shown:
            pages.append(AppPage(id="experiment", title="Experiment", panels=shown))
    name = title or (run_dir.name if run_dir is not None else "PhosKinTime model")
    subtitle = f"{family} model" if family else None
    app = App(title=name, pages=pages, **({"subtitle": subtitle} if subtitle else {}))
    return app, panels


def _tf_drives(model) -> list:
    """The TF data drives ``TFD_<tf>`` of a model, from its species ids."""
    import libsbml

    m = libsbml.readSBMLFromString(model.sbml).getModel()
    ids = [s.getId() for s in m.getListOfSpecies()] if m is not None else []
    return [i[4:] for i in ids if i.startswith("TFD_")]


def _last_time(run_dir) -> float:
    """The last observed time of a run (minutes); 960 when it cannot be read."""
    if run_dir is None:
        return 960.0
    import pandas as pd

    best = 0.0
    for name in ("phospho", "protein", "rna"):
        f = Path(run_dir) / "observations_scaled" / f"{name}.csv"
        if f.is_file():
            try:
                best = max(best, float(pd.read_csv(f)["time"].max()))
            except (OSError, ValueError, KeyError):
                continue
    return best or 960.0


def _family_of(run_dir, model) -> str:
    """The model family of a run (``metadata.json``, else the SBML model id)."""
    try:
        meta = json.loads((Path(run_dir) / "metadata.json").read_text(encoding="utf-8"))
        fam = (meta.get("effective_settings") or {}).get("model")
        if fam:
            return str(fam)
    except (OSError, ValueError):
        pass
    import libsbml

    m = libsbml.readSBMLFromString(model.sbml).getModel()
    return (m.getId() if m else "model").removeprefix("phoskintime_")
