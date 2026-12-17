"""The model network as a block diagram the reader clicks to pick panels (``App.figure``).

The glimepiride example of sbmlsim-web opens on a drawing of a patient whose organs are clickable: a click picks
the panels of that organ, and the knobs of a region are the knobs of the page. The same mechanism carries any
drawing the model package wants (`sbmlsim.panel.AppFigure`): the SVG's ``data-k`` attributes name the parts a
reader clicks, and ``panels`` maps a part's key path to the panel ids its click selects.

What an organ is here is a **block of the fitted network**, in the three layers the model itself has:

    kinase drives  ->  genes (mRNA, protein)  ->  phosphosites

A kinase block picks the drive panel of that kinase; a gene block picks the gene's three panels; a site block picks
the gene's phospho panel, which is where that site is drawn. Edges are the model's own: a kinase is joined to a
site when it appears in that site's kinase inflow, so the drawing is read off the fitted model and is not a
picture of what the network was meant to be.

The drawing is deliberately plain. It is blocks and straight lines, laid out in columns, because the point of it
is to say which part of a 206-gene network a panel belongs to, not to be a pathway diagram: a reader who wants the
reactions has the SBGN maps of the Explorer, which are drawn by a real layout engine.

Only the genes the app gives a page are drawn (`phoskintime.networkmodel.app.panels.build`'s selection) together
with the kinases that reach their sites. A figure of all 206 genes would be neither readable nor under
`sbmlsim.panel.MAX_FIGURE_BYTES`.
"""
from __future__ import annotations

from xml.sax.saxutils import escape

#: the size of one block, in the user units of the drawing
BLOCK_W = 150
BLOCK_H = 30
#: the gap between two blocks of a column, and between two columns
GAP_Y = 10
GAP_X = 90
#: room above the blocks for the column headings
HEAD_H = 34
#: the most blocks a column may hold before it is cut, so the drawing stays readable and small
MAX_PER_COLUMN = 14


def _rows(items, limit: int = MAX_PER_COLUMN) -> list:
    """The items a column shows: the first ``limit``, and a block saying what was left out."""
    items = list(items)
    if len(items) <= limit:
        return [(x, False) for x in items]
    return [(x, False) for x in items[: limit - 1]] + [(f"+{len(items) - limit + 1} more", True)]


def _block(x: int, y: int, label: str, key: str | None, kind: str) -> str:
    """One block: a rectangle and its label, clickable when it carries a key path."""
    attrs = f'class="pkt-block pkt-{kind}"'
    if key is not None:
        # data-k is what a reader clicks; the key path of a part is these attributes from the outside in
        attrs += f' data-k="{escape(key, {chr(34): "&quot;"})}"'
    text = escape(label)
    return (f'<g {attrs}>'
            f'<rect x="{x}" y="{y}" width="{BLOCK_W}" height="{BLOCK_H}" rx="4"/>'
            f'<text x="{x + BLOCK_W / 2:.0f}" y="{y + BLOCK_H / 2 + 4:.0f}" text-anchor="middle">{text}</text>'
            f'</g>')


def _edge(x1: int, y1: int, x2: int, y2: int) -> str:
    """A link between two blocks, as a flat cubic so crossings stay legible."""
    mid = (x1 + x2) / 2
    return f'<path class="pkt-edge" d="M{x1} {y1} C{mid} {y1} {mid} {y2} {x2} {y2}"/>'


def site_kinases(model) -> dict:
    """``{site id: [kinase]}`` from the model's own rules.

    `phoskintime.networkmodel.app.explorer.interactions` reads which kinases a site's inflow ``S_<site>`` uses, so
    the edges of the drawing are the edges of the fitted model and not of the network it was built from.

    Args:
        model: A ``FittedModel``.

    Returns:
        dict: The kinases of every site that has any.
    """
    from phoskintime.networkmodel.app.explorer import interactions

    out: dict = {}
    for kinase, site in interactions(model)["kinase_site"]:
        out.setdefault(str(site), []).append(str(kinase))
    return out


def model_figure(model, genes, sites, panels, *, title: str = "The fitted network"):
    """The ``AppFigure`` of a run: kinase drives, the genes of the app and their phosphosites.

    Args:
        model: A ``FittedModel``.
        genes (list): The genes the app gives a page, in order.
        sites (dict): ``{gene: [site]}`` as ``panels.build`` derived them from the model's carriers.
        panels (dict): ``{panel id: Panel}``; only ids in it are bound, so a click never names a panel the app
            does not carry (``App`` checks that too, and refuses the figure otherwise).
        title (str): The title shown above the drawing.

    Returns:
        sbmlsim.panel.AppFigure | None: The figure, or None when there is nothing to draw.
    """
    from sbmlsim.panel import MAX_FIGURE_BYTES, AppFigure

    from phoskintime.networkmodel.app.panels import _slug

    genes = [g for g in genes if any(p.startswith(f"{_slug(g)}_") for p in panels)]
    if not genes:
        return None

    # the sites of the drawn genes, and the kinases whose inflow reaches them
    drawn = [(g, str(s)) for g in genes for s in (sites.get(g) or [])]
    by_site = site_kinases(model)
    kinases: list = []
    for gene, site in drawn:
        for k in by_site.get(f"{gene}_{site}", []) + by_site.get(site, []):
            if k not in kinases:
                kinases.append(k)

    columns = [("drives", "Kinase drives", _rows(kinases)),
               ("genes", "Genes", _rows(genes)),
               ("sites", "Phosphosites", _rows([f"{g} {s}" for g, s in drawn]))]
    columns = [c for c in columns if c[2]]
    height = HEAD_H + max((len(c[2]) for c in columns), default=1) * (BLOCK_H + GAP_Y)
    width = len(columns) * BLOCK_W + max(0, len(columns) - 1) * GAP_X

    bind: dict = {}
    parts: list = []
    at: dict = {}
    for col, (cid, heading, rows) in enumerate(columns):
        x = col * (BLOCK_W + GAP_X)
        parts.append(f'<text class="pkt-heading" x="{x}" y="20">{escape(heading)}</text>')
        for row, (label, overflow) in enumerate(rows):
            y = HEAD_H + row * (BLOCK_H + GAP_Y)
            key = None
            if not overflow:
                key = f"{cid}:{_slug(label)}"
                chosen = _panels_for(cid, label, genes, panels)
                if chosen:
                    bind[key] = tuple(chosen)
                else:
                    key = None                      # a block that opens nothing is not offered as a click
            parts.append(_block(x, y, label, key, "overflow" if overflow else cid))
            at[(cid, label)] = (x, y + BLOCK_H / 2)

    for gene, site in drawn:
        here = at.get(("sites", f"{gene} {site}"))
        there = at.get(("genes", gene))
        if here and there:
            parts.append(_edge(int(there[0] + BLOCK_W), int(there[1]), int(here[0]), int(here[1])))
        for k in by_site.get(f"{gene}_{site}", []) + by_site.get(site, []):
            left = at.get(("drives", k))
            if left and there:
                parts.append(_edge(int(left[0] + BLOCK_W), int(left[1]), int(there[0]), int(there[1])))

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}" role="img">'
           f'<style>'
           f'.pkt-block rect{{fill:var(--sbmlsim-bg-card,#fff);stroke:var(--sbmlsim-line,#dde1e7)}}'
           f'.pkt-block text{{fill:var(--sbmlsim-fg,#1b1f27);font-size:12px}}'
           f'.pkt-block[data-k]{{cursor:pointer}}'
           f'.pkt-drives rect{{stroke:var(--sbmlsim-accent,#3e3a8f)}}'
           f'.pkt-overflow text{{fill:var(--sbmlsim-fg-soft,#5f6776)}}'
           f'.pkt-edge{{fill:none;stroke:var(--sbmlsim-line,#dde1e7);stroke-width:1}}'
           f'.pkt-heading{{fill:var(--sbmlsim-fg-soft,#5f6776);font-size:11px}}'
           f'</style>'
           + "".join(reversed(parts))           # edges under the blocks: they are drawn last and painted first
           + '</svg>')
    if len(svg.encode("utf-8")) > MAX_FIGURE_BYTES or not bind:
        return None
    return AppFigure(svg=svg, title=title, panels=bind,
                     credit="drawn from the fitted model's own kinase inputs")


def _panels_for(column: str, label: str, genes, panels) -> list:
    """The panels a block selects: the drive of a kinase, a gene's three, or the phospho panel of a site."""
    from phoskintime.networkmodel.app.panels import _slug

    if column == "drives":
        pid = f"drive_K_{_slug(label)}"
        return [pid] if pid in panels else []
    if column == "genes":
        return [p for p in (f"{_slug(label)}_mrna", f"{_slug(label)}_protein", f"{_slug(label)}_phospho")
                if p in panels]
    gene = next((g for g in genes if label.startswith(f"{g} ")), None)
    pid = f"{_slug(gene)}_phospho" if gene else ""
    return [pid] if pid in panels else []
