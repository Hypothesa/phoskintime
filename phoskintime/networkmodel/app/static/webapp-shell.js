/* The page frame around sbmlsim-web's panels, and the parameter table under them.

   The app is composed here instead of with <sbmlsim-app> for one reason: a table of parameters needs the curves a
   panel drew, and only a panel *element* hands them out. <sbmlsim-app> renders its panels as internal components,
   and the only event it emits about them, `sbmlsim-shown`, carries the knob values and not the curves. A
   <sbmlsim-panel> element carries `drawn()`, which is the same route the sbmlsim-web examples take for their own
   tables. So the panels, their chrome, their controls and their styling are still entirely sbmlsim-web's: this file
   adds the page around them (title, the row of pages, the grid) and reads what they drew.

   The kernels are below in `kinetics`. They are deliberately our own and not a pharmacokinetic library's:

     - the curves are **fold changes** against the run's first measured time, not concentrations, so Cmax/AUC/t-half
       of a non-compartmental analysis describe the wrong thing. AUC over the whole window is dominated by the
       baseline (a curve that starts and ends near 1), and a terminal half-life assumes a log-linear decay towards
       zero, while these curves settle on a *new plateau*: the fit then either refuses (no negative slope) or
       reports the approach to that plateau as if it were elimination.
     - they cost one pass over the curve the panel already drew. No fit, no extra simulation, no WebAssembly to
       download: a few hundred points is microseconds, and the table follows every knob for free.

   The spread columns (SD, CV and the box) stay empty until the model carries `distrib` uncertainty: a band and its
   draws come only from the distributions in the SBML (`PanelUncertainty` draws from those and from nothing a panel
   states), and a run without profiles or a posterior has none to give. The columns are wired, so they fill the day
   a run carries them -- nothing here needs changing then. */
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  /** How many panels of a page simulate by themselves; the rest wait for the reader's button. */
  const AUTO_RUN = 6;

  // ------------------------------------------------------------------------------------------- the kernels

  /** One pass over a drawn curve: the quantities that describe a fold-change response.
   *
   * @param {number[]} t the output times, in the x unit of the panel
   * @param {Array<number|null>} y the values of one curve at those times
   * @returns {object|null} the quantities, or null when fewer than two points are finite
   */
  function kinetics(t, y) {
    const p = [];
    for (let i = 0; i < y.length; i += 1) {
      const a = t[i];
      const b = y[i];
      if (Number.isFinite(a) && b !== null && Number.isFinite(b)) p.push([a, b]);
    }
    if (p.length < 2) return null;

    const y0 = p[0][1];
    const yEnd = p[p.length - 1][1];
    let peak = p[0];
    let trough = p[0];
    for (const q of p) {
      if (q[1] > peak[1]) peak = q;
      if (q[1] < trough[1]) trough = q;
    }
    // a response may be a fall as well as a rise: the extreme furthest from the baseline is the response
    const far = Math.abs(peak[1] - y0) >= Math.abs(y0 - trough[1]) ? peak : trough;

    // the area of the response, not of the window: without subtracting the baseline this measures how long the
    // window is, since a curve that starts and ends at 1 encloses the window under it
    let area = 0;
    for (let i = 1; i < p.length; i += 1) {
      area += (p[i][0] - p[i - 1][0]) * ((p[i - 1][1] - y0) + (p[i][1] - y0)) / 2;
    }

    // the time at half the response, interpolated between the two points that straddle it; no fit
    const half = y0 + (far[1] - y0) / 2;
    let tHalf = null;
    for (let i = 1; i < p.length; i += 1) {
      const [t0, v0] = p[i - 1];
      const [t1, v1] = p[i];
      if (t1 > far[0]) break;
      if ((v0 - half) === 0) { tHalf = t0; break; }
      if ((v0 < half) !== (v1 < half)) {
        tHalf = v1 === v0 ? t0 : t0 + (half - v0) * (t1 - t0) / (v1 - v0);
        break;
      }
    }

    // when the curve has settled: the first time after the extreme from which it stays within 5% of the distance
    // from the extreme to where it ends. No model and no assumption of an exponential approach.
    const room = Math.abs(far[1] - yEnd) * 0.05;
    let tSettle = null;
    if (room > 0) {
      for (let i = 0; i < p.length; i += 1) {
        if (p[i][0] < far[0]) continue;
        let ok = true;
        for (let k = i; k < p.length; k += 1) {
          if (Math.abs(p[k][1] - yEnd) > room) { ok = false; break; }
        }
        if (ok) { tSettle = p[i][0]; break; }
      }
    }
    return { baseline: y0, peak: far[1], tPeak: far[0], area, tHalf, plateau: yEnd, tSettle };
  }

  /** The quantities of the table, in order: how each is read out of `kinetics` and what its unit is. */
  const QUANTITIES = [
    { key: 'peak', label: 'peak fold change', unit: () => 'fold change',
      title: 'the value furthest from the baseline, so a fall counts as well as a rise' },
    { key: 'tPeak', label: 'time to peak', unit: (x) => x,
      title: 'the time of that extreme' },
    { key: 'tHalf', label: 'time to half the response', unit: (x) => x,
      title: 'when the curve first reaches half way from its baseline to its extreme, interpolated; no fit' },
    { key: 'area', label: 'response area', unit: (x) => `fold change · ${x}`,
      title: 'the area between the curve and its own baseline, so the window does not dominate it' },
    { key: 'plateau', label: 'plateau', unit: () => 'fold change',
      title: 'the value the curve ends on' },
    { key: 'tSettle', label: 'settling time', unit: (x) => x,
      title: 'from when the curve stays within 5% of the distance from its extreme to where it ends' },
  ];

  /** A number for a cell: four significant digits, or an exponent when that would read badly. */
  function show(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return '—';
    const m = Math.abs(v);
    if (m !== 0 && (m < 1e-3 || m >= 1e5)) return v.toExponential(2);
    return String(Number(v.toPrecision(4)));
  }

  /** The spread of a set of draws of one quantity: the statistics the table shows beside the model's own value. */
  function spread(values) {
    const v = values.filter((x) => Number.isFinite(x)).slice().sort((a, b) => a - b);
    if (v.length < 2) return null;
    const mean = v.reduce((a, b) => a + b, 0) / v.length;
    const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1));
    const at = (q) => {
      const i = (v.length - 1) * q;
      const lo = Math.floor(i);
      const hi = Math.ceil(i);
      return lo === hi ? v[lo] : v[lo] + (i - lo) * (v[hi] - v[lo]);
    };
    return { n: v.length, mean, sd, cv: mean === 0 ? null : (sd / Math.abs(mean)) * 100,
             min: v[0], q1: at(0.25), median: at(0.5), q3: at(0.75), max: v[v.length - 1] };
  }

  /** A small box of a spread, drawn against its own median so one cell needs no shared axis. */
  function boxOf(s) {
    const w = 64;
    const h = 14;
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    svg.setAttribute('width', String(w));
    svg.setAttribute('height', String(h));
    svg.setAttribute('class', 'pkt-box');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label',
      `median ${show(s.median)}, quartiles ${show(s.q1)} to ${show(s.q3)}, range ${show(s.min)} to ${show(s.max)}`);
    const span = s.max - s.min;
    const x = (v) => (span > 0 ? ((v - s.min) / span) * (w - 2) + 1 : w / 2);
    const line = (x1, x2, y, cls) => {
      const l = document.createElementNS(NS, 'line');
      l.setAttribute('x1', String(x1)); l.setAttribute('x2', String(x2));
      l.setAttribute('y1', String(y)); l.setAttribute('y2', String(y));
      l.setAttribute('class', cls);
      svg.append(l);
    };
    line(x(s.min), x(s.max), h / 2, 'pkt-whisker');
    const r = document.createElementNS(NS, 'rect');
    r.setAttribute('x', String(x(s.q1)));
    r.setAttribute('width', String(Math.max(1, x(s.q3) - x(s.q1))));
    r.setAttribute('y', '3');
    r.setAttribute('height', String(h - 6));
    r.setAttribute('class', 'pkt-iqr');
    svg.append(r);
    const med = document.createElementNS(NS, 'line');
    med.setAttribute('x1', String(x(s.median))); med.setAttribute('x2', String(x(s.median)));
    med.setAttribute('y1', '2'); med.setAttribute('y2', String(h - 2));
    med.setAttribute('class', 'pkt-median');
    svg.append(med);
    return svg;
  }

  //: viridis, the ramp sbmlsim-web samples when a page declares no other, for when the tokens cannot be read
  const RAMP = ['#440154', '#414487', '#2a788e', '#22a884', '#7ad151', '#fde725'];

  /** The six ramp stops as `#rrggbb`, read off the element so a page's own theme wins. */
  function rampOf(node) {
    const style = getComputedStyle(node);
    return RAMP.map((fallback, i) => {
      const seen = (style.getPropertyValue(`--sbmlsim-ramp-${i + 1}`) || '').trim();
      return /^#[0-9a-fA-F]{6}$/.test(seen) ? seen : fallback;
    });
  }

  /** The colour of curve `i` of `n`, sampled off the ramp as `seriesColour` samples it, for the table's swatch. */
  const rampColour = (ramp, i, n) => ramp[Math.min(ramp.length - 1,
    Math.max(0, n <= 1 ? 0 : Math.round((i / (n - 1)) * (ramp.length - 1))))];

  // ------------------------------------------------------------------------------------------- the frame

  const el = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') e.className = v;
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
    }
    for (const c of kids.flat()) if (c !== null && c !== undefined) e.append(c instanceof Node ? c : String(c));
    return e;
  };

  /**
   * Mount the app: the page row, the panels of a page and the quantities table under them.
   *
   * @param {object} o
   * @param {string} o.endpoint the registered endpoint name, `local:` prefix included
   * @param {string} o.model the model id of the bundle
   * @param {object} o.app the app declaration (`title`, `subtitle`, `pages`, `variants`, `variant`)
   * @param {(id: string, variant: string) => Promise<object>} o.panelOf the declaration of one panel in a variant
   *   (the empty string for the bundle's default), for its curve labels and units
   * @param {HTMLElement} o.host where to mount
   * @param {(() => void)|null} [o.onExport] what the Export button does, or null for no button
   * @returns {object} `{ page, variant }`, the page shown and the structural variant it is simulated in
   */
  function mount(o) {
    const { endpoint, model, app, panelOf, host, onExport = null } = o;
    const pages = (app.pages || []).filter((p) => (p.panels || []).length);
    const url = new URL(location.href);
    let current = url.searchParams.get('page') || (pages[0] && pages[0].id) || '';

    // The structural variants of the model, which the picker below switches the panels between. A removed
    // interaction is a *model* and not a knob -- its SBML has that regulator's term zeroed in the rule that
    // carries it -- so the export compiles one model per variant and the reader chooses among the ones it
    // carries; `app.variants` is what the bundle declares and `app.variant` the one its default answers are.
    // An export without variants declares none, and then there is nothing to pick and no picker.
    const variants = (app.variants || []).filter((v) => v && v.id);
    const home = app.variant || (variants[0] && variants[0].id) || '';
    let variant = url.searchParams.get('variant') || home;
    if (!variants.some((v) => v.id === variant)) variant = home;
    // the variant a request names; the bundle answers a request without one with its default anyway
    const asked = () => (variant && variant !== home ? variant : '');

    const tabs = el('div', { class: 'pkt-tabs', role: 'navigation', 'aria-label': 'what to show' });
    const subtabs = el('div', { class: 'pkt-subtabs', role: 'tablist' });
    const drawing = el('div', { class: 'pkt-figure' });
    const grid = el('div', { class: 'pkt-grid' });
    const table = el('div', { class: 'pkt-table-wrap' });
    const page = el('div', { class: 'pkt-page' },
      el('div', { class: 'pkt-head' },
        el('h1', {}, app.title || 'Model'),
        app.subtitle ? el('p', { class: 'pkt-sub' }, app.subtitle) : null),
      tabs, subtabs, drawing, grid, table);
    host.replaceChildren(page);

    // What the reader looks at is chosen from three lists instead of a row of tabs (a tab per gene buried the
    // others): the view -- the model, a gene, the drives, an experiment --, the gene, and the experiment. The
    // gene is one choice shared by every view, so a block clicked in the diagram is the gene the Experiment view
    // opens; it rides in the URL with the page, so a reload keeps both.
    const isExp = (id) => id === 'experiment' || id.startsWith('experiment_');
    const fixed = new Set(['model', 'drives']);
    const genePages = pages.filter((q) => !fixed.has(q.id) && !isExp(q.id));
    const expPages = pages.filter((q) => isExp(q.id));
    const has = (id) => pages.some((q) => q.id === id);
    const VIEWS = [['model', 'Model'], ['gene', 'Gene'], ['drives', 'Drives'], ['experiment', 'Experiment']]
      .filter(([v]) => (v === 'gene' ? genePages.length : v === 'experiment' ? expPages.length : has(v)));
    const viewOf = (id) => (isExp(id) ? 'experiment' : fixed.has(id) ? id : 'gene');
    const slugs = genePages.map((q) => q.id).sort((a, b) => b.length - a.length);   // longest first
    /** The gene a panel id belongs to: ``<gene>_mrna`` and the like, or the ``__<gene>`` of an experiment. */
    const geneOf = (pid) => {
      const tail = pid.lastIndexOf('__');
      if (tail >= 0) return pid.slice(tail + 2);
      return slugs.find((g) => pid === g || pid.startsWith(`${g}_`)) || '';
    };
    /** The experiment panels of a page for the chosen gene. An export from before experiments were made per gene
     * tags none of them: it carries one gene's, and they are all shown, as they always were. */
    const tagged = (page) => (page.panels || []).filter((x) => x.includes('__'));
    const expGenes = [...new Set(expPages.flatMap((q) => tagged(q).map(geneOf)))];
    const expFor = (page) => (tagged(page).length
      ? tagged(page).filter((x) => geneOf(x) === gene) : (page.panels || []));
    const titleOf = (slug) => (genePages.find((q) => q.id === slug) || {}).title || slug;
    let gene = url.searchParams.get('gene') || '';
    if (!genePages.some((q) => q.id === gene)) gene = genePages.length ? genePages[0].id : '';
    if (genePages.some((q) => q.id === current)) gene = current;

    /** What every panel of the page drew: its rows for the table, and the data its figure redraws from. */
    const seen = new Map();   // panel id -> { label, rows, got, labels, xUnit }

    /** One table per panel: a row per curve, a column per quantity. */
    function render() {
      const parts = [];
      for (const [, entry] of seen) {
        if (!entry.rows.length) continue;
        const any = entry.rows.some((r) => r.cells.some((c) => c.spread));
        parts.push(el('div', { class: 'pkt-table-scroll' }, el('table', { class: 'pkt-table' },
          el('caption', {}, `${entry.label}: what the curves do`),
          el('thead', {}, el('tr', {},
            el('th', { scope: 'col' }, 'curve'),
            QUANTITIES.map((q) => el('th', { scope: 'col', class: 'pkt-num', title: q.title },
              q.label, el('span', { class: 'pkt-unit' }, q.unit(entry.xUnit)))))),
          el('tbody', {}, entry.rows.map((r) => el('tr', {},
            // the swatch is the colour our log-x figure gives this curve; the library picks its own off the
            // same ramp, which is the same stop for six curves or fewer
            el('th', { scope: 'row' },
              el('span', { class: 'pkt-swatch', style: `background:${r.colour}` }),
              r.label),
            r.cells.map((c) => el('td', { class: 'pkt-num' },
              show(c.value),
              c.spread ? boxOf(c.spread) : null))))))));
        if (any) {
          parts.push(el('p', { class: 'pkt-hint' },
            'The box under a number is the spread of the draws of the fit: median, quartiles and range.'));
        }
      }
      if (!parts.length) {
        parts.push(el('p', { class: 'pkt-hint' },
          'the quantities of each curve appear here once a panel has drawn'));
      } else {
        parts.push(el('p', { class: 'pkt-hint' },
          'Computed from the curves these panels drew, in this page: one pass each, no fit and no extra '
          + 'simulation. The spread of a quantity describes the draws of the fit, so it stays empty until the '
          + 'model carries the uncertainty of its parameters.'));
      }
      table.replaceChildren(...parts);
    }

    /**
     * Show the app's figure on a page that asks for it, and let a click on a block pick that block's panels.
     *
     * `AppPage.figure` is honoured by `<sbmlsim-app>`, which composes its own panels; this page composes them
     * itself, so the drawing is ours to place and ours to wire. The contract is the library's: a part a reader
     * clicks carries `data-k`, and its key path -- those attributes from the outside in, joined by `/` -- is the
     * key of `App.figure.panels`. The SVG is the model package's own markup and goes in as it is.
     *
     * @param {object} page the page being shown
     * @param {(ids: string[]) => void} pick called with the panel ids a click selected
     * @returns {string[]|null} the panels to open with, or null when this page shows no figure
     */
    function figureFor(page, pick) {
      const fig = app.figure;
      if (!(page.figure || isExp(page.id)) || !fig || !fig.svg) { drawing.replaceChildren(); return null; }
      const box = el('figure', { class: 'pkt-figure-box' });
      box.innerHTML = fig.svg;                 // trusted markup from the package that built the app
      const caption = el('figcaption', {},
        el('strong', {}, fig.title || 'The model'),
        fig.credit ? el('span', { class: 'pkt-credit' }, ` ${fig.credit}`) : null,
        el('span', { class: 'pkt-hint' }, isExp(page.id)
          ? ' — click a gene or a phosphosite to run the experiment on that gene'
          : ' — click a block to open its panels'));
      box.addEventListener('click', (e) => {
        const parts = [];
        for (let node = e.target; node && node !== box; node = node.parentNode) {
          const k = node.getAttribute && node.getAttribute('data-k');
          if (k) parts.unshift(k);
        }
        if (!parts.length) return;
        const key = parts.join('/');
        const ids = (fig.panels || {})[key];
        if (ids && ids.length) {
          for (const g of box.querySelectorAll('[data-k][aria-current]')) g.removeAttribute('aria-current');
          const hit = e.target.closest && e.target.closest('[data-k]');
          if (hit) hit.setAttribute('aria-current', 'true');
          pick([...ids], key);
        }
      });
      drawing.replaceChildren(box, caption);
      // the chosen gene's block is the one marked, whichever view drew the diagram
      for (const g of box.querySelectorAll(`[data-k="genes:${gene}"]`)) g.setAttribute('aria-current', 'true');
      const mine = (fig.panels || {})[`genes:${gene}`];
      return mine && mine.length && !isExp(page.id) ? [...mine] : [...(page.shown || [])];
    }

    /** The gene a click on the diagram names: a gene's block, a phosphosite's, or a kinase that is also a gene. */
    function geneOfKey(key, ids) {
      const [column, slug] = key.split('/').pop().split(':');
      if (column === 'genes' && genePages.some((q) => q.id === slug)) return slug;
      if (column === 'drives') return genePages.some((q) => q.id === slug) ? slug : '';
      return ids.map(geneOf).find(Boolean) || '';
    }

    /** The scan a page declares, or null; and which pages have it switched on. */
    const scanOf = (page) => (page.scan || []).find((q) => q && q.knob && (q.values || []).length) || null;
    const scanOn = new Set(pages.filter((q) => (scanOf(q) || {}).on).map((q) => q.id));

    async function readPanel(node, id) {
      if (typeof node.drawn !== 'function') return;          // an older build of the elements
      let got = null;
      try { got = node.drawn(); } catch { got = null; }
      if (!got || !Array.isArray(got.x)) return;
      let decl = null;
      try { decl = await panelOf(id, asked()); } catch { decl = null; }
      const labels = new Map();
      for (const c of (decl && decl.declaration && decl.declaration.curves) || []) {
        labels.set(c.id, c.label || c.id);
      }
      const xUnit = (got.units && got.units.x) || 'min';
      const ramp = rampOf(node);          // the same stops the figure gives these curves
      const ids = Object.keys(got.curves || {});
      const out = [];
      // A scanned panel hands out one array per value of the scan. The quantities below describe the first of
      // them, so the caption says so rather than letting seven doses look like one answer.
      let scanned = false;
      ids.forEach((cid, i) => {
        const series = got.curves[cid];
        if (Array.isArray(series[0])) scanned = true;
        const values = Array.isArray(series[0]) ? series[0] : series;
        const k = kinetics(got.x, values);
        if (k === null) return;
        // No spread. `drawn()` hands out the curve, its `bands` and its `predictions` but never the individual
        // draws, and a band is a percentile at each time -- the parameters of a percentile curve are the
        // parameters of no draw, so no spread can be recovered from one. The columns stay empty until a route
        // to the draws exists; the panel's own figure is what shades the band itself.
        out.push({
          id: cid,
          label: labels.get(cid) || cid,
          colour: rampColour(ramp, i, ids.length),
          cells: QUANTITIES.map((q) => ({ value: k[q.key], spread: null })),
        });
      });
      const title = (decl && decl.declaration && decl.declaration.panel && decl.declaration.panel.title) || id;
      seen.set(id, { label: scanned ? `${title}, at the first value of the scan` : title,
                     rows: out, got, labels, xUnit });
      render();
      // our settings live in the panel's own control row, beside the library's "logarithmic y"
    }

    /**
     * One cell of the grid: the library's panel, and under it our own chrome.
     *
     * @param {string} pid the panel id
     * @param {number} i where it sits on the page, which decides whether it runs by itself
     * @param {object} page the page it belongs to, for its layout and its scan
     * @returns {HTMLElement} the cell
     */
    function cellOf(pid, i, page) {
      const alone = (page.panels || []).length === 1;
      const node = document.createElement('sbmlsim-panel');
      node.setAttribute('endpoint', endpoint);
      node.setAttribute('model', model);
      node.setAttribute('panel', pid);
      // The variant the reader picked. The element takes it as a property and asks the endpoint for the
      // declaration and the simulation of that variant, which the bundle answers from the model compiled for
      // it. It is left off for the bundle's own default, so an export without variants is unchanged.
      if (asked()) node.setAttribute('variant', asked());
      // A page of one panel stacks: the knobs in a row on top and the figure the full width of the window under
      // them, which is the whole point of giving an intervention a page. Panels that share a row keep the knobs
      // in a sidebar, because a column of controls over a 320px figure leaves nothing for the figure.
      node.setAttribute('layout', alone ? 'stacked' : 'sidebar');
      node.setAttribute('heading-level', '2');
      // The scan is a page's, and `<sbmlsim-app>` is what normally hands it down; a panel element takes it as
      // JSON on `scan` and then draws one curve per value, as one grid request. Without this the dose-response
      // page declared a scan nobody read and drew exactly what the inhibit page drew.
      //
      // Only when it is switched on, though. `PageScan.on` says whether a page *opens* with its scan running,
      // and these declare `false`: a page that opens mid-scan shows a legend of seven doses before the reader
      // has touched anything.
      const scan = scanOf(page);
      if (scan && scanOn.has(page.id)) {
        node.setAttribute('scan', JSON.stringify({ knob: scan.knob, values: scan.values }));
      }
      // `auto` is what makes the element simulate once it is mounted. Its default is false: without it the
      // panel mounts, waits to be activated and never draws, so `sbmlsim-shown` never fires and the table
      // below waits for curves that are never computed. sbmlsim's own page template sets it too.
      //
      // Only the first few panels of a page get it. A page of twenty-seven drives would otherwise queue
      // twenty-seven runs at the engine the moment it opened, and the reader waits for all of them to see the
      // first. The rest carry a button that calls `activate()`, which the element exposes for exactly this.
      const auto = i < AUTO_RUN;
      if (auto) node.setAttribute('auto', '');
      node.addEventListener('sbmlsim-shown', () => { readPanel(node, pid); });
      const cell = el('div', { class: 'pkt-cell' });
      if (!auto) {
        const show = el('button', {
          type: 'button', class: 'pkt-show',
          onclick: () => {
            show.disabled = true;
            show.textContent = 'simulating …';
            try { node.activate(); } catch { show.textContent = 'this panel could not be started'; }
          },
        }, 'Simulate this panel');
        node.addEventListener('sbmlsim-shown', () => { show.remove(); }, { once: true });
        cell.append(show);
      }
      cell.append(node);
      return cell;
    }

    /**
     * The picker of the structural variant, or null when the export carries only the model itself.
     *
     * Switching it rebuilds the panels of the page rather than retargeting the elements: a panel reads its
     * variant where it mounts, and a fresh element is the one path this shell already exercises on every page
     * change. The choice holds across pages -- it is the model being simulated, not a setting of one page --
     * and rides in the URL, so a reload opens on the same structure.
     *
     * @returns {HTMLElement|null} the label with its select
     */
    function variantPicker() {
      if (variants.length < 2) return null;
      const select = el('select', {
        class: 'pkt-variant-select', name: 'variant', 'aria-label': 'the structure of the model',
        onchange: (e) => { variant = e.target.value; show_page(current); },
      }, variants.map((v) => el('option', { value: v.id }, v.label || v.id)));
      select.value = variant;
      return el('label', { class: 'pkt-variant' },
        el('span', { class: 'pkt-variant-label' }, 'Structure'), select);
    }

    /** A labelled dropdown of the navigation; ``value`` is selected, or a "Choose…" line when it is none of them. */
    function nav(label, name, options, value, onchange) {
      const chosen = options.some(([v]) => v === value);
      const select = el('select', { class: `pkt-variant-select pkt-nav-${name}`, name, 'aria-label': label, onchange },
        chosen ? null : el('option', { value: '' }, 'Choose…'),
        options.map(([v, t]) => el('option', { value: v }, t)));
      select.value = chosen ? value : '';
      return el('label', { class: 'pkt-nav' }, el('span', { class: 'pkt-nav-label' }, label), select);
    }

    /** The page a view opens: the gene's own page, the last experiment shown, or the view's one page. */
    let lastExp = expPages.length ? expPages[0].id : '';
    const pageOfView = (v) => (v === 'gene' ? gene : v === 'experiment' ? lastExp : v);

    function navigation(view, here) {
      const items = [nav('View', 'view', VIEWS, view, (e) => show_page(pageOfView(e.target.value)))];
      if (view === 'gene' || view === 'experiment') {
        const offered = view === 'experiment' && expGenes.length ? expGenes : genePages.map((q) => q.id);
        items.push(nav('Gene', 'gene', offered.map((g) => [g, titleOf(g)]), gene, (e) => {
          if (!e.target.value) return;
          gene = e.target.value;
          show_page(view === 'gene' ? gene : here.id);
        }));
      }
      if (view === 'experiment' && expPages.length > 1) {
        items.push(nav('Experiment', 'experiment', expPages.map((q) => [q.id, q.title || q.id]), here.id,
          (e) => show_page(e.target.value)));
      }
      // (replaceChildren writes a null as the text "null", which el() would have dropped: push, do not pass null)
      if (onExport) {
        items.push(el('button', {
          type: 'button', class: 'pkt-tab pkt-export', onclick: onExport,
          title: 'download this app as a folder that runs in any browser, with no server',
        }, 'Export ↓'));
      }
      tabs.replaceChildren(...items);
    }

    function show_page(id) {
      const p = pages.find((q) => q.id === id) || pages[0];
      if (!p) { tabs.replaceChildren(); grid.replaceChildren(); return; }
      current = p.id;
      const view = viewOf(current);
      if (view === 'gene') gene = current;
      if (view === 'experiment') lastExp = current;
      navigation(view, p);

      const tabsOf = [];
      const scan = scanOf(p);
      if (scan) {
        // the panels read the scan from an attribute they are given once, so switching it rebuilds them
        tabsOf.push(el('label', { class: 'pkt-scan' },
          el('input', {
            type: 'checkbox',
            checked: scanOn.has(current),
            onchange: (e) => {
              if (e.target.checked) scanOn.add(current); else scanOn.delete(current);
              show_page(current);
            },
          }),
          el('span', {}, `one curve per ${scan.values.length} values of ${scan.knob.replace(/_/g, ' ')}`)));
      }
      const picker = variantPicker();
      if (picker) tabsOf.push(picker);
      subtabs.replaceChildren(...tabsOf);
      // (there is nothing to dispose of here: a panel element is removed with the grid below, and `seen` is the
      // only state a page leaves behind. A loop over an undeclared `handles` stood here and threw a
      // ReferenceError out of mount() on the very first page, so the page showed its error line and no panels.)
      seen.clear();
      render();
      const open = (ids) => {
        const panels = ids || [];
        // three or four panels sit abreast in one row; more than that fill the window as a matrix
        grid.dataset.fit = panels.length <= 2 ? 'wide' : (panels.length <= 4 ? 'row' : 'matrix');
        seen.clear();
        render();
        grid.replaceChildren(...panels.map((pid, i) => cellOf(pid, i, p)));
      };
      const pick = (ids, key) => {
        const g = geneOfKey(key || '', ids);
        if (view === 'experiment') {         // a click picks the gene the experiment runs on
          if (g && g !== gene) { gene = g; show_page(current); }
          return;
        }
        if (g) gene = g;
        open(ids);
      };
      const start = figureFor(p, pick);
      if (view === 'experiment') {
        const ids = expFor(p);
        if (ids.length) open(ids);
        else {
          open([]);
          grid.replaceChildren(el('p', { class: 'pkt-empty' },
            `${titleOf(gene) || 'This gene'} has no phosphosite in the model, so no experiment acts on it here. `
            + 'Choose a gene in the list above, or click one in the diagram.'));
        }
      } else {
        // a page with a figure opens on the panels it names and waits for a click; any other shows all of its own
        open(start === null ? (p.panels || []) : start);
      }
      const u = new URL(location.href);
      u.searchParams.set('page', current);
      if (gene) u.searchParams.set('gene', gene);
      if (variants.length > 1) u.searchParams.set('variant', variant);
      history.replaceState(null, '', u);
    }

    show_page(pages.some((p) => p.id === current) ? current : (pages[0] && pages[0].id));
    return { page: current, variant, gene };
  }

  window.pktShell = { mount, kinetics, spread, QUANTITIES };
})();
