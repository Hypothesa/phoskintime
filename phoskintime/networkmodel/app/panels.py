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


def gene_panels(gene: str, sites, end: float, *, start: float = 0.0, points: int = 300,
                data: bool = True, have: dict | None = None) -> list:
    """The three panels of one gene: mRNA, total protein and its phosphosites.

    Args:
        gene (str): The gene id.
        sites (list): Its site ids, in model order (empty: no phospho panel).
        end (float): The last time of the run (minutes).
        start (float): The first time.
        points (int): Points of the simulated curve.
        data (bool): Attach the run's observed points (``PanelData``).
        have (dict | None): The series the run measured (``observed_index``); without it every series is declared.

    Returns:
        list: The panels, as ``sbmlsim.panel.Panel``.
    """
    from sbmlsim.panel import Panel, PanelCurve, PanelSimulation

    from phoskintime.networkmodel.app.explorer import site_label

    sim = PanelSimulation(start=float(start), end=float(end), points=int(points))
    out = []
    for layer in LAYERS:
        if layer == "phospho" and not sites:
            continue
        if layer == "mrna":
            curves = [PanelCurve(id=f"R_{gene}", label=f"{gene} mRNA")]
        elif layer == "protein":
            curves = [PanelCurve(id=f"Ptotal_{gene}", label=f"{gene} total protein")]
        else:
            curves = [PanelCurve(id=f"Xsite_{gene}_{s}", label=site_label(f"{gene}_{s}")) for s in sites]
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


def drive_panel(kinases, tf_drives, end: float, *, start: float = 0.0, points: int = 300):
    """One panel of the kinase activities ``K_`` and the TF data drives ``TFD_`` (at most ``MAX_CURVES`` curves)."""
    from sbmlsim.panel import MAX_CURVES, Panel, PanelCurve, PanelSimulation

    curves = ([PanelCurve(id=f"K_{k}", label=f"{k} kinase activity") for k in kinases]
              + [PanelCurve(id=f"TFD_{t}", label=f"{t} TF drive") for t in tf_drives])
    return Panel(id="drives", title="Kinase and TF drives", curves=curves[:MAX_CURVES],
                 simulation=PanelSimulation(start=float(start), end=float(end), points=int(points)),
                 x_label="time (min)", y_label=Y_LABELS["drive"])


def experiment_knobs(kinases, genes) -> list:
    """The knobs of the experiment page: which kinase is inhibited and by how much, and which gene is knocked down.

    A choice knob carries a number (``sbmlsim.panel.Choice``), so a target is selected by its index in the lists
    below and the SBML copy switches on that index (``exchange.panels_sbml``); nothing is evaluated in JavaScript.
    A target knob is not ``optional``: an optional knob sets no target, and these drive a parameter. Nothing is
    perturbed until a fraction leaves 0, so a selected target alone changes no result.
    The fraction is a range, so moving it costs no simulation inside a fetched grid. Together they are the
    Explorer's ``inhibit``, ``knockout`` (fraction 1) and ``knockdown`` presets, and the dose response is the
    fraction scanned (``AppPage.scan``).

    Args:
        kinases (list): The model's kinases, in the order the index refers to.
        genes (list): The model's genes, likewise.

    Returns:
        list: The knobs, as ``sbmlsim.panel.Knob``.
    """
    from sbmlsim.panel import Choice, Knob

    out = [Knob(id="inhibit_fraction", label="kinase inhibited by", default=0.0, kind="range", target="inhibit_fraction",
                min=0.0, max=1.0, steps=20, unit="dimensionless"),
           Knob(id="knockdown_fraction", label="transcription halved by", default=0.0, kind="range",
                target="knockdown_fraction", min=0.0, max=1.0, steps=20, unit="dimensionless")]
    if kinases:
        out.insert(0, Knob(id="inhibit_target", label="inhibited kinase", default=0, kind="choice",
                           target="inhibit_target",
                           choices=[Choice(label=str(k), value=i) for i, k in enumerate(kinases)]))
    if genes:
        out.insert(2, Knob(id="knockdown_target", label="knocked-down gene", default=0, kind="choice",
                           target="knockdown_target",
                           choices=[Choice(label=str(g), value=i) for i, g in enumerate(genes)]))
    return out


def build(run_dir, *, genes=None, end: float | None = None, points: int = 300, data: bool = True,
          model=None, family: str | None = None, title: str | None = None):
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
    panels: dict = {}
    pages = []
    for gene in chosen:
        ps = gene_panels(gene, sites.get(gene, []), end, points=points,
                         data=data and run_dir is not None, have=have)
        for p in ps:
            panels[p.id] = p
        pages.append(AppPage(id=_slug(gene), title=gene, panels=[p.id for p in ps]))
    drives = drive_panel(model.kinases, _tf_drives(model), end, points=points)
    panels[drives.id] = drives
    pages.append(AppPage(id="drives", title="Drives", panels=[drives.id]))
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
