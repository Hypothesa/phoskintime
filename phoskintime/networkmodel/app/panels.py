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

    from phoskintime.networkmodel.app.explorer import occupancy_id, site_carriers, site_is_its_own_state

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
    carriers = site_carriers(model.sbml)
    own_state = site_is_its_own_state(carriers)
    for (gene, site), states in carriers.items():
        out[occupancy_id(gene, site, own_state=own_state)] = sum(amount.get(s, 0.0) for s in states)
    for gene in model.genes:  # total protein: the unmodified form and every modified one (F_: generated forms)
        total = sum(v for sid, v in amount.items()
                    if sid == f"P_{gene}" or sid.startswith((f"X_{gene}_", f"M_{gene}_", f"F_{gene}_")))
        if total:
            out[f"Ptotal_{gene}"] = total
    return out


#: how many draws of the fit a panel samples for its band, and the interval the band covers. The draws cost one
#: simulation each in the same engine, so the number is kept low enough that a knob stays responsive.
# The ceiling on the draws of a band, which is also the height of the draw matrix the bundle carries: the
# export precomputes `max_draws` x (parameters with a distribution) and copies that block into *every* panel's
# recipe, so 64 draws over 308 parameters cost 0.43 MB per panel and 25 MB over 59 of them. A reader's default
# is 16 either way (`PanelUncertainty.draws`), so the ceiling buys a smoother band nobody asked for at four
# times the download. Measured: 64 -> 50.9 MB bundle, 16 -> see tests/test_panels.py.
UNCERTAINTY_DRAWS = 16
UNCERTAINTY_LEVEL = 0.9
#: the namespace of the SBML distrib package; a model declares it only when a parameter carries a distribution
DISTRIB_NS = "sbml/level3/version1/distrib"


def model_uncertainty(model, *, carries: bool | None = None):
    """The band declaration for a model that carries the uncertainty of its parameters, else ``None``.

    sbmlsim-web draws the band itself, and samples it only from the ``distrib`` uncertainty the SBML carries
    (``sbmlsim.simulation.sampling.model_distributions``) -- never from anything a panel states. A run fitted
    without profiles or a posterior therefore has nothing to shade, and a panel must then declare no uncertainty
    at all: asking for draws a model cannot give would only make every panel fail.

    Writing those distributions into the exported copy (from ``profile_parameters`` or ``posterior_parameters``) is
    what switches the bands, and the spread columns of the parameter table, on for every panel at once.

    Args:
        model: A ``FittedModel``.
        carries (bool | None): Whether the SBML the panels will run on carries distributions. ``None`` reads it
            off ``model.sbml``. The export writes the distributions into its *copy* of the model, after the
            model was loaded and before the panels are built, so there it says so instead of sniffing a string
            that describes the wrong file.

    Returns:
        PanelUncertainty | None: The declaration, or None when the model carries no distributions.
    """
    from sbmlsim.panel import PanelUncertainty

    if carries is None:
        sbml = getattr(model, "sbml", "") or ""
        # the namespace URI of the package, which a model declares only when it carries a distribution. Not the
        # bare word "distrib": every family name of this project contains it ("distributive").
        carries = DISTRIB_NS in sbml
    if not carries:
        return None
    return PanelUncertainty(max_draws=UNCERTAINTY_DRAWS, level=UNCERTAINTY_LEVEL)


def _site_var(gene: str, site: str, own_state: bool) -> str:
    """The id of the site's occupancy variable in the enriched model (``explorer.occupancy_id``)."""
    from phoskintime.networkmodel.app.explorer import occupancy_id

    return occupancy_id(gene, site, own_state=own_state)


def _curve(cid: str, label: str, base: dict | None):
    """A curve delivered as a fold change against its own start, when its baseline is known."""
    from sbmlsim.panel import LinearConversion, PanelCurve

    value = (base or {}).get(cid)
    if not value or abs(value) < 1e-12:
        return PanelCurve(id=cid, label=label)
    return PanelCurve(id=cid, label=label, unit="dimensionless",
                      conversion=LinearConversion(factor=1.0 / float(value)))


def gene_panels(gene: str, sites, end: float, *, start: float = 0.0, points: int = 300,
                data: bool = True, have: dict | None = None, base: dict | None = None,
                own_state: bool = False, uncertainty=None) -> list:
    """The three panels of one gene: mRNA, total protein and its phosphosites.

    Args:
        gene (str): The gene id.
        sites (list): Its site ids, in model order (empty: no phospho panel).
        end (float): The last time of the run (minutes).
        start (float): The first time.
        points (int): Points of the simulated curve.
        own_state (bool): ``explorer.site_is_its_own_state`` of the model, which decides whether the site curves
            name ``X_<gene>_<site>`` (distributive) or ``Xsite_<gene>_<site>``.
        data (bool): Attach the run's observed points (``PanelData``).
        have (dict | None): The series the run measured (``observed_index``); without it every series is declared.
        base (dict | None): The value each curve starts at (``baseline_values``), to deliver fold changes.

    Returns:
        list: The panels, as ``sbmlsim.panel.Panel``.
    """
    from sbmlsim.panel import Panel, PanelSimulation

    from phoskintime.networkmodel.app.explorer import site_label

    sim = PanelSimulation(start=float(start), end=float(end), points=int(points), uncertainty=uncertainty)
    out = []
    for layer in LAYERS:
        if layer == "phospho" and not sites:
            continue
        if layer == "mrna":
            curves = [_curve(f"R_{gene}", f"{gene} mRNA", base)]
        elif layer == "protein":
            curves = [_curve(f"Ptotal_{gene}", f"{gene} total protein", base)]
        else:
            curves = [_curve(_site_var(gene, s, own_state), site_label(f"{gene}_{s}"), base) for s in sites]
        panel = Panel(id=f"{_slug(gene)}_{layer}", title=f"{gene} {layer}", curves=curves, simulation=sim,
                      x_label="time (min)", y_label=Y_LABELS[layer])
        if data:
            points_of = _panel_data(gene, layer, sites, have, own_state=own_state)
            if points_of:
                panel = panel.model_copy(update={"data": points_of})
        out.append(panel)
    return out


def observed_index(run_dir, condition: str | None = None) -> dict:
    """Which series a run actually measured, so no panel claims data the tables have not.

    A gene is in a layer only when ``observations_scaled/<table>.csv`` has a row for it; the reader of the bundle
    refuses a selection no row matches, so a declaration must not make one.

    Args:
        run_dir (Path | None): The run folder.
        condition (str | None): Only the rows of this experimental condition (the tables' ``condition`` column);
            None reads every row.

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
            frame = _rows_of(pd.read_csv(f), condition)
        except (OSError, ValueError):
            continue
        if layer == "phospho":
            if {"protein", "psite"} <= set(frame.columns):
                out[layer] = {(str(a), str(b)) for a, b in zip(frame["protein"], frame["psite"], strict=False)}
        elif "protein" in frame.columns:
            out[layer] = {str(a) for a in frame["protein"]}
    return out


def _panel_data(gene: str, layer: str, sites, have: dict | None = None, *, own_state: bool = False) -> list:
    """The observed points of one gene and layer, as ``PanelData`` over ``observations_scaled/<table>.csv``.

    Only the series ``have`` (``observed_index``) lists are declared; without it every series is.
    """
    from sbmlsim.panel import PanelData

    table = DATASETS[layer]
    if layer == "phospho":
        keep = [s for s in sites if have is None or (gene, s) in have["phospho"]]
        return [PanelData(id=f"{_slug(gene)}_{_slug(s)}_obs", label=f"{gene} {s} (measured)", dataset=table,
                          x="time", y="fc", sel={"protein": gene, "psite": s},
                          curve=_site_var(gene, s, own_state))
                for s in keep]
    if have is not None and gene not in have[layer]:
        return []
    curve = f"R_{gene}" if layer == "mrna" else f"Ptotal_{gene}"
    return [PanelData(id=f"{_slug(gene)}_{layer}_obs", label=f"{gene} (measured)", dataset=table, x="time", y="fc",
                      sel={"protein": gene}, curve=curve)]


def drive_panel(kinases, tf_drives, end: float, *, start: float = 0.0, points: int = 300, base: dict | None = None,
                uncertainty=None):
    """One panel of the kinase activities ``K_`` and the TF data drives ``TFD_`` (at most ``MAX_CURVES`` curves)."""
    from sbmlsim.panel import MAX_CURVES, Panel, PanelSimulation

    curves = ([_curve(f"K_{k}", f"{k} kinase activity", base) for k in kinases]
              + [_curve(f"TFD_{t}", f"{t} {_drive_word(t, tf_drives)}", base) for t in tf_drives])
    return Panel(id="drives", title="Kinase and TF drives", curves=curves[:MAX_CURVES],
                 simulation=PanelSimulation(start=float(start), end=float(end), points=int(points),
                                            uncertainty=uncertainty),
                 x_label="time (min)", y_label=Y_LABELS["drive"])


#: how many panels of a page the shell lets simulate by themselves; the rest wait for a reader to show them.
#:
#: `AppPage.shown` is not this: it is the subset picked from the figure of a page and the schema refuses it
#: without one. The limit is the shell's own, applied where it creates the elements, because a page of
#: twenty-seven panels would otherwise queue twenty-seven runs at the engine the moment it opened.
MATRIX_SHOWN = 6
#: the most panels one matrix page may hold
MATRIX_MAX = 48


def drive_panels(kinases, tf_drives, end: float, *, start: float = 0.0, points: int = 300,
                 base: dict | None = None, uncertainty=None, limit: int = MATRIX_MAX) -> list:
    """One panel per driving entity: a matrix of one-curve plots instead of one plot of every drive.

    Twenty-seven kinase activities in a single frame is a thicket -- the curves share a y axis they do not share
    a range with, and the legend is longer than the figure. One entity per panel reads, and each panel is one
    simulation, so the page costs what the combined panel cost.

    Args:
        kinases (list): The kinases, in model order.
        tf_drives (list): The TF data drives.
        end (float): The last time (minutes).
        start (float): The first time.
        points (int): Points per curve.
        base (dict | None): The baseline of each variable, for the fold change.
        uncertainty: The band of the fit, or None.
        limit (int): The most panels to make.

    Returns:
        list: The panels, kinases first.
    """
    from sbmlsim.panel import Panel, PanelSimulation

    def one(vid: str, name: str, what: str, y: str):
        return Panel(id=f"drive_{_slug(vid)}", title=name, subtitle=what,
                     curves=[_curve(vid, f"{name} {what}", base)],
                     simulation=PanelSimulation(start=float(start), end=float(end), points=int(points),
                                                uncertainty=uncertainty),
                     x_label="time (min)", y_label=y)

    out = [one(f"K_{k}", k, "kinase activity", Y_LABELS["drive"]) for k in kinases]
    out += [one(f"TFD_{t}", t, _drive_word(t, tf_drives), Y_LABELS["drive"]) for t in tf_drives]
    return out[:max(1, int(limit))]


#: the two single-target presets a knob can drive: the knob prefix, the parameter of its target and the label
PRESETS = {"inhibit": ("ck_", "inhibited kinase", "catalytic activity"),
           "knockdown": ("A_", "knocked-down gene", "basal transcription")}


def experiment_knobs(targets, *, kind: str = "inhibit", max_grid: int = 64, steps: int = 8,
                     eid: str | None = None, label: str | None = None, fraction: str | None = None) -> list:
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
    eid = eid or kind
    what = label or PRESETS[kind][1]
    # a fixed fraction spends no grid of its own, so the whole budget goes to the choice of target
    budget = int(max_grid) if fraction is not None else int(max_grid) // max(1, int(steps))
    keep = list(targets)[:max(1, budget)]
    out = [Knob(id=f"{eid}_target", label=what, default=0, kind="choice",
                choices=[Choice(label=str(k), value=i) for i, k in enumerate(keep)])]
    if fraction is None:
        out.append(Knob(id=f"{eid}_fraction", label="reduced by", default=0.0, kind="range",
                        min=0.0, max=1.0, steps=int(steps), unit="dimensionless"))
    return out


def derived_targets(model, targets, *, kind: str = "inhibit", eid: str | None = None,
                    fraction: str | None = None, offset: int = 0) -> dict:
    """``{parameter: formula}``: the catalytic activity of each offered kinase, as the knobs set it.

    The Explorer's ``inhibit`` preset multiplies ``ck_<kinase>`` by ``1 - fraction`` (``sim.experiments``), and
    ``knockout`` is the fraction 1. The same arithmetic is written here as a formula of the knobs, so the engine
    applies it and nothing is computed in JavaScript: a kinase is scaled only while it is the selected target.

    Args:
        model: The fitted model (for each parameter's fitted value).
        targets (list): What the knobs offer, in index order.
        kind (str): ``inhibit`` (scales ``ck_<kinase>``) or ``knockdown`` (scales ``A_<gene>``).
        eid (str | None): The experiment's id, which names its knobs; ``kind`` by default.
        fraction (str | None): The fraction as an expression; the ``<eid>_fraction`` knob by default.
        offset (int): Added to the index each target is matched on, for a choice spanning two presets.

    Returns:
        dict: The formula of every parameter of ``targets`` that the model has.
    """
    prefix = PRESETS[kind][0]
    eid = eid or kind
    frac = fraction if fraction is not None else f"{eid}_fraction"
    out = {}
    for i, name in enumerate(targets):
        pid = f"{prefix}{name}"
        base = model.parameters.get(pid)
        if base is None:
            continue
        out[pid] = (f"{float(base)!r} * (1 - ({frac}) * "
                    f"piecewise(1, {eid}_target == {i + int(offset)}, 0))")
    return out


def experiment_panel(gene: str, sites, end: float, model, targets, *, kind: str = "inhibit",
                     start: float = 0.0, points: int = 300, max_grid: int = 64, steps: int = 8,
                     base: dict | None = None, own_state: bool = False, uncertainty=None):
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
    sim = PanelSimulation(start=float(start), end=float(end), points=int(points), derived=derived,
                          uncertainty=uncertainty)
    curves = [_curve(_site_var(gene, s, own_state), site_label(f"{gene}_{s}"), base) for s in sites]
    what = "a kinase inhibited" if kind == "inhibit" else "a gene knocked down"
    panel = Panel(id=f"experiment_{kind}", title=f"{gene}: {what}", curves=curves, simulation=sim,
                  x_label="time (min)", y_label=Y_LABELS["phospho"], knobs=knobs,
                  subtitle=f"the knobs set {PRESETS[kind][2]}; the page simulates the model as the Explorer does")
    return panel, knobs


#: the experiments the app offers, mirroring the Explorer's presets (`phoskintime.networkmodel.sim.experiments`).
#:
#: ``(id, what the page is called, the preset whose parameter is scaled, the fraction, the doses to scan)``. A
#: fraction of ``None`` gives the panel a fraction knob; a literal spends no grid on one. ``pulse`` and
#: ``remove_edge`` are absent on purpose: see `experiment_panels`.
EXPERIMENTS = (
    ("inhibit", "Inhibit", "inhibit", None, ()),
    ("knockout", "Knockout", "inhibit", "1", ()),
    ("knockdown", "Knockdown", "knockdown", None, ()),
    ("dose_response", "Dose-response", "inhibit", None, (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)),
    ("d5", "Design D5", "d5", "0.5", ()),
)

#: what each experiment does, for the subtitle of its panels
EXPERIMENT_NOTES = {
    "inhibit": "the catalytic activity of the chosen kinase is reduced by the fraction",
    "knockout": "the catalytic activity of the chosen kinase is set to zero",
    "knockdown": "the basal transcription of the chosen gene is reduced by the fraction",
    "dose_response": "one curve per dose: the catalytic activity reduced by each fraction in turn",
    "d5": "design D5: the chosen kinase inhibited to 50 %, or the chosen gene's transcription halved",
}


def experiment_panels(gene: str, sites, end: float, model, *, start: float = 0.0, points: int = 300,
                      max_grid: int = 64, steps: int = 8, base: dict | None = None, own_state: bool = False,
                      uncertainty=None, suffix: str | None = None) -> list:
    """The experiment pages: one page per experiment, each one panel carrying every site of the gene.

    ``pulse`` and ``remove_edge`` are not here, and cannot be until the exported SBML changes. The kinase drive
    ``K_<kinase>`` is a boundary species written by an assignment rule whose body is a literal piecewise
    interpolation of the measured drive over time -- there is no parameter in it to turn, and a timed change
    (`PanelSimulation.changes`) is overwritten by the rule at the next step. Withdrawing a stimulus would need
    the exporter to write the drive as a gated expression, which is the model, not the app.

    Args:
        gene (str): The gene whose sites the panels draw.
        sites (list): Its phosphosites.
        end (float): The last time (minutes).
        start (float): The first time.
        points (int): Points per curve.
        max_grid (int): The most grid points one request may cost.
        steps (int): Steps of a fraction knob.
        base (dict | None): The baseline of each variable, for the fold change.
        own_state (bool): Whether a site is its own state (the distributive family).
        uncertainty: Accepted and deliberately unused; see the note on the band in the body.
        suffix (str | None): Appended to every panel id as ``__<suffix>`` -- the gene's slug when an app carries the
            experiments of several genes (``build``), so a page can open the one of the gene a reader chose.

    Returns:
        list: ``(page id, page title, [Panel], (PageScan, ...))`` per experiment -- one panel each, carrying every
            site of the gene -- and the empty list when the model offers nothing to perturb or the gene no site.
    """
    from sbmlsim.panel import PageScan, Panel, PanelSimulation

    from phoskintime.networkmodel.app.explorer import site_label

    if not sites:
        return []
    out = []
    for eid, title, preset, fraction, doses in EXPERIMENTS:
        if preset == "d5":
            # one choice over both interventions: the kinases first, then the genes, in one index space
            offered = list(model.kinases)[:max(1, max_grid // 2)]
            genes = [g for g in model.genes if g not in set(offered)][:max(0, max_grid - len(offered))]
            knobs = experiment_knobs(offered + genes, kind="inhibit", eid=eid, max_grid=max_grid, steps=steps,
                                     label="intervention", fraction=fraction)
            if not knobs:
                continue
            derived = derived_targets(model, offered, kind="inhibit", eid=eid, fraction=fraction)
            derived.update(derived_targets(model, genes, kind="knockdown", eid=eid, fraction=fraction,
                                           offset=len(offered)))
        else:
            offered = list(model.kinases) if preset == "inhibit" else list(model.genes)
            knobs = experiment_knobs(offered, kind=preset, eid=eid, max_grid=max_grid, steps=steps,
                                     fraction=fraction)
            if not knobs:
                continue
            chosen = [c.label for c in knobs[0].choices]
            derived = derived_targets(model, chosen, kind=preset, eid=eid, fraction=fraction)
        if not derived:
            continue
        # No band on a panel with knobs. Measured on the exported bundle: the draws are run once, at the knob
        # defaults, and the band never moves again -- at `inhibit_fraction` 0 the curve is inside its band at
        # 301 of 301 points, and at 0.25, 0.5 and 1.0 the band stays at exactly [1.1432, 1.1497] while the curve
        # walks away, so it is inside at 1 of 301. A band the reader's own curve sits outside of is worse than
        # no band, so these panels declare none until the draws follow a derived target.
        sim = PanelSimulation(start=float(start), end=float(end), points=int(points), derived=derived)
        note = EXPERIMENT_NOTES[eid]
        # One panel, every site of the gene on it, and one set of knobs that moves all of them together. A panel
        # per site repeated the same knobs down the page and gave each curve a frame too small to read; the point
        # of the page is how the sites respond to one intervention, which is a comparison within one plot.
        curves = [_curve(_site_var(gene, t, own_state), site_label(f"{gene}_{t}"), base) for t in sites]
        pid = f"experiment_{eid}" + (f"__{suffix}" if suffix else "")
        made = [Panel(id=pid, title=f"{gene}: {title.lower()}", curves=curves, simulation=sim,
                      x_label="time (min)", y_label=Y_LABELS["phospho"], knobs=knobs, subtitle=note)]
        # `on=False`: the page opens as the other experiments do, one curve at the current setting, and the
        # reader switches the doses on. Opened with the scan already running it drew seven curves and a legend
        # of seven doses before anyone had touched a knob, which is not what a page opens with.
        scan = (PageScan(knob=f"{eid}_fraction", values=tuple(float(d) for d in doses), on=False),) if doses else ()
        out.append((f"experiment_{eid}" if eid != "inhibit" else "experiment", title, made, scan))
    return out


def default_genes(all_genes, sites, cap: int | None = None) -> list:
    """The genes an app gives a page when none are named: those with phosphosites first, each group in order.

    Only a gene with phosphosites has experiments. On the 206-gene benchmark run 17 of 206 genes have sites, and the model's own
    order put one of them among the first twelve, so the Experiment view offered almost nothing.

    Args:
        all_genes (list): The model's genes, in its order.
        sites (dict): Gene -> its phosphosites.
        cap (int | None): How many; ``DEFAULT_MAX_GENES`` when omitted.

    Returns:
        list: At most ``cap`` genes.
    """
    cap = DEFAULT_MAX_GENES if cap is None else cap
    return ([g for g in all_genes if sites.get(g)] + [g for g in all_genes if not sites.get(g)])[:cap]


def build(run_dir, *, genes=None, end: float | None = None, points: int = 300, data: bool = True,
          model=None, family: str | None = None, title: str | None = None, experiments: bool = True,
          uncertainty: bool | None = None, condition: str | None = None):
    """The app declaration of a run: ``(App, {panel id: Panel})``.

    Args:
        run_dir (Path | None): The run folder, for the title, the family and the observed points. ``None`` builds
            from ``model`` alone (a test, or a model without a run).
        genes (list | None): The genes to give a page, in order. ``None`` takes up to ``DEFAULT_MAX_GENES``, the
            genes with phosphosites first (only they have experiments), each group in the model's order.
        end (float | None): The last time (minutes); None: the run's last observed time (required without a run).
        points (int): Points per curve.
        data (bool): Attach the observed points.
        model: A ``FittedModel``; read from ``run_dir`` when omitted.
        family (str | None): The model family, for the subtitle.
        title (str | None): The app title; the run's name by default.
        experiments (bool): Add the experiment page, whose knobs cost a precomputed grid.
        uncertainty (bool | None): Whether the SBML the panels run on carries distrib distributions, and so
            whether every panel declares a band. ``None`` reads it off ``model.sbml``.
        condition (str | None): One experimental condition of a multi-condition run: the observed points and the
            last time are that condition's rows (pass its own ``model``); None reads every row.

    Returns:
        tuple: ``(sbmlsim.panel.App, dict[str, sbmlsim.panel.Panel])``.
    """
    from sbmlsim.panel import App, AppPage

    from phoskintime.networkmodel.app.explorer import (site_carriers, site_is_its_own_state,
                                                       with_site_occupancy)

    run_dir = Path(run_dir) if run_dir is not None else None
    if model is None:
        from phoskintime.networkmodel import sim

        model = sim.load(run_dir)
    model = with_site_occupancy(model)
    carriers = site_carriers(model.sbml)
    # the distributive family has no Xsite_ variables: its sites are their own states, and a panel that asked for
    # Xsite_ would make the engine refuse the whole request (every curve null)
    own_state = site_is_its_own_state(carriers)
    sites: dict[str, list] = {}
    for gene, site in carriers:
        sites.setdefault(gene, []).append(site)
    all_genes = list(model.genes)
    if genes is None:
        genes = default_genes(all_genes, sites)
    chosen = [g for g in genes if g in set(all_genes)]
    if end is None:
        end = _last_time(run_dir, condition)
    if family is None and run_dir is not None:
        family = _family_of(run_dir, model)
    have = observed_index(run_dir, condition) if (data and run_dir is not None) else None
    base = baseline_values(model)  # the curves are delivered as fold changes, as the data and the fit are
    # the band of the fit, drawn by the panel's own figure from the distrib draws the bundle carries; None
    # leaves every panel unshaded. A panel with knobs declares none: see `experiment_panels`.
    band = model_uncertainty(model, carries=uncertainty)
    panels: dict = {}
    pages = []
    for gene in chosen:
        ps = gene_panels(gene, sites.get(gene, []), end, points=points,
                         data=data and run_dir is not None, have=have, base=base, own_state=own_state,
                         uncertainty=band)
        for p in ps:
            panels[p.id] = p
        pages.append(AppPage(id=_slug(gene), title=gene, panels=[p.id for p in ps]))
    # one panel per driving entity, as a matrix; only the first few simulate by themselves, because a page of
    # twenty-seven panels would otherwise queue twenty-seven runs at the engine the moment it opened
    drives = drive_panels(model.kinases, _tf_drives(model), end, points=points, base=base, uncertainty=band)
    for p in drives:
        panels[p.id] = p
    drive_ids = [p.id for p in drives]
    pages.append(AppPage(id="drives", title="Drives", panels=drive_ids))
    if experiments and chosen:
        # The experiments of every gene the app carries, not only the first: a reader who picks a gene in the
        # diagram or in the page's gene list expects that gene's experiment. A page per experiment holds the panel
        # of each gene, ``experiment_<kind>__<gene slug>``, and the page shows the one of the gene chosen. The
        # knobs and derived targets are model-wide; only the curves (the gene's sites) differ, so a gene costs one
        # more panel per experiment. Measured on the 206-gene benchmark run, 12 genes with phosphosites: 60 experiment panels,
        # 0.5 MB of the bundle's 10.1 MB of answers, and an export no slower (42.7 s against 44.5 s). A gene without
        # a phosphosite gets none: the experiments draw the gene's sites, and it has none to draw.
        exp_pages: dict = {}
        for gene in chosen:
            for page_id, page_title, made, scan in experiment_panels(
                    gene, sites.get(gene, []), end, model, points=points, base=base, own_state=own_state,
                    uncertainty=band, suffix=_slug(gene)):
                for p in made:
                    panels[p.id] = p
                entry = exp_pages.setdefault(page_id, (page_title, [], scan))
                entry[1].extend(p.id for p in made)
        for page_id, (page_title, ids, scan) in exp_pages.items():
            pages.append(AppPage(id=page_id, title=page_title, panels=ids, scan=scan))
    # the network as a block diagram a reader clicks to pick panels, and a page that shows it
    from phoskintime.networkmodel.app.figure import model_figure

    drawing = model_figure(model, chosen, sites, panels)
    if drawing is not None:
        shown = [p for p in drawing.panels.get(next(iter(drawing.panels)), ()) if p in panels]
        pages.insert(0, AppPage(id="model", title="Model", panels=sorted(panels), figure=True,
                                shown=shown, controls="both"))
    name = title or (run_dir.name if run_dir is not None else "PhosKinTime model")
    subtitle = f"{family} model" if family else None
    app = App(title=name, pages=pages, figure=drawing,
              **({"subtitle": subtitle} if subtitle else {}))
    return app, panels


class TFDrives(list):
    """The TF drives of a model (names), with ``latent``: those that are latent TFs (V71: the species' name says
    "unobserved (latent)")."""

    latent: frozenset = frozenset()


def _drive_word(tf: str, tf_drives) -> str:
    """How a TF drive is labelled: "TF drive", or "TF, unobserved (latent)" for a latent TF (V71)."""
    return "TF, unobserved (latent)" if tf in getattr(tf_drives, "latent", ()) else "TF drive"


def _tf_drives(model) -> list:
    """The TF drives ``TFD_<tf>`` of a model, from its species ids (``TFDrives``: the latent ones marked)."""
    import libsbml

    m = libsbml.readSBMLFromString(model.sbml).getModel()
    species = list(m.getListOfSpecies()) if m is not None else []
    out = TFDrives(s.getId()[4:] for s in species if s.getId().startswith("TFD_"))
    out.latent = frozenset(s.getId()[4:] for s in species
                           if s.getId().startswith("TFD_") and "unobserved (latent)" in (s.getName() or ""))
    return out


def _last_time(run_dir, condition: str | None = None) -> float:
    """The last observed time of a run, or of one of its conditions (minutes).

    Raises:
        ValueError: Without a run folder or its observation tables (pass ``end``; no time is built into the engine).
    """
    if run_dir is None:
        raise ValueError("no run folder: give the panel's end time (minutes)")
    import pandas as pd

    best = 0.0
    for name in ("phospho", "protein", "rna"):
        f = Path(run_dir) / "observations_scaled" / f"{name}.csv"
        if f.is_file():
            try:
                times = _rows_of(pd.read_csv(f), condition)["time"]
                if len(times):
                    best = max(best, float(times.max()))
            except (OSError, ValueError, KeyError):
                continue
    if not best:
        raise ValueError(f"{run_dir}: no observed times in observations_scaled/; give the panel's end time (minutes)")
    return best


def _rows_of(frame, condition: str | None):
    """The rows of an observation table that belong to ``condition`` (its ``condition`` column); all of them for
    None.

    Raises:
        ValueError: A condition asked of a table without a ``condition`` column.
    """
    if condition is None:
        return frame
    if "condition" not in frame.columns:
        raise ValueError(f"the observations have no condition column, so no rows of condition {condition!r}")
    return frame[frame["condition"].astype(str) == str(condition)]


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
