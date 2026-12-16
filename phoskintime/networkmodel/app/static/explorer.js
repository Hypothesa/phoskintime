// PhosKinTime app, step 6: the Experiment Explorer. Plain JavaScript, no build step; plots with uPlot (MIT,
// Leon Sorokin). The server simulates (phoskintime.networkmodel.app.explorer); this page asks for the series it draws.
// Variable details (definition with linked symbols, references, scoped search) follow SBML4Humans
// (https://github.com/matthiaskoenig/sbml4humans, MIT, © 2021-2026 Matthias König).
'use strict';

(() => {
  const TOKEN = new URLSearchParams(location.search).get('token') || '';
  const COLORS = ['#a34c23', '#795897', '#287962', '#9a7104', '#14667d', '#b76a3b', '#3c3558', '#a62e63', '#007777',
    '#d0a600'];
  const BASE = '#8a8f98';
  const RED = '#c0392b'; // the unperturbed prediction
  const OBS = () => css('--pkv-ink', '#222222'); // observed points: the theme's ink (dark in light mode, light in dark)
  const MAX_PLOTS = 24;
  const QLABEL = { value: 'Amount (a.u.)', fold_change: 'Fold change (vs the run\'s baseline time)', delta: 'Δ vs baseline',
    log2_ratio: 'log₂(perturbed / baseline)' };
  const AXIS = { value: 'Amount', fold_change: 'Fold change', delta: 'Δ vs predicted', log2_ratio: 'log₂ ratio' };
  const XLABEL = () => (['log', 'symlog'].includes(X.view.xscale) ? 'Time (min, log)' : 'Time (min)');
  const PERTURBED = COLORS.filter((c) => c !== '#a34c23'); // never the red-brown next to the red prediction
  const GROUP_LABEL = { mrna: 'mRNA', protein: 'Protein (unmodified)', site: 'Phosphosites', state: 'States',
    total: 'Total protein', site_drive: 'Phosphorylation drive', kinase_drive: 'Kinase drive',
    kinase_activity: 'Kinase activity', tf_input: 'TF input', synthesis: 'mRNA synthesis', other: 'Other' };
  const PRESET_TARGET = { inhibit: 'kinases', knockout: 'kinases', dose_response: 'kinases', pulse: 'kinases',
    knockdown: 'genes' };

  const X = { app: null, info: null, key: null, result: null, selected: [], plots: [], timer: null,
    view: { quantity: 'value', xscale: 'linear', yscale: 'linear', scenarios: [], observed: false, modality: 'mrna',
      impactScenario: null, changepoints: true }, cps: {} };

  // ------------------------------------------------------------------------------------------------ helpers

  const $ = (sel, root = document) => root.querySelector(sel);

  function el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') e.className = v;
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
    }
    for (const c of children.flat()) if (c !== null && c !== undefined) e.append(c instanceof Node ? c : String(c));
    return e;
  }

  const qs = (o) => Object.entries(o).map(([k, v]) => `${k}=${encodeURIComponent(v ?? '')}`).join('&');

  async function api(path, { method = 'GET', body = null } = {}) {
    const headers = { 'X-PhosKinTime-Token': TOKEN };
    if (body !== null) headers['Content-Type'] = 'application/json';
    const r = await fetch(path, { method, headers, body: body === null ? null : JSON.stringify(body) });
    if (!r.ok) {
      const data = await r.json().catch(() => ({}));
      throw new Error(data.error || `${r.status} ${r.statusText}`);
    }
    return r;
  }
  const getJSON = async (path) => (await api(path)).json();

  async function download(path, opts = {}) {
    try {
      const r = await api(path, opts);
      const cd = r.headers.get('Content-Disposition') || '';
      const name = (cd.match(/filename="([^"]+)"/) || [])[1] || 'download';
      const url = URL.createObjectURL(await r.blob());
      const a = el('a', { href: url, download: name });
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      status(`saved ${name}`, 'ok');
    } catch (e) { status(e.message, 'error'); }
  }

  function status(text, kind = '') {
    $('#xp-status').replaceChildren(text ? el('div', { class: `msg ${kind}` }, text) : '');
    const chip = $('#xp-chip');
    if (chip && text) { chip.textContent = text; chip.className = `xp-chip ${kind}`; }
  }

  const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  const label = (id) => (X.info.variables.find((v) => v.id === id) || { label: id }).label;
  const variable = (id) => X.info.variables.find((v) => v.id === id);

  function select(id, options, value, attrs = {}) {
    return el('select', { id, ...attrs }, options.map(([v, t]) => el('option', { value: v, selected: v === value }, t)));
  }

  // ------------------------------------------------------------------------------------------------- page

  // the model the Explorer works on: a run of the selected project, or a run bundle dropped on the page
  const source = () => (X.app && X.app.bundle ? { bundle: X.app.bundle.bundle } : { project: X.app.project, run: X.app.run });
  const sourceKey = (a) => (a.bundle ? `bundle:${a.bundle.bundle}` : `${a.project}/${a.run}`);

  async function show(appState) {
    X.app = appState;
    const root = $('#explorer-root');
    if (X.info && root.dataset.run === sourceKey(appState)) return;
    root.dataset.run = sourceKey(appState);
    root.replaceChildren(el('p', { class: 'hint' }, 'loading the model …'));
    try {
      X.info = await getJSON(`/api/explorer/model?${qs(source())}`);
    } catch (e) { root.replaceChildren(el('div', { class: 'msg error' }, e.message)); return; }
    X.key = null; X.result = null; X.selected = [];
    root.replaceChildren(layout());
    renderForm();
    renderPicker();
    for (const ev of ['input', 'change', 'click']) $('#xp-drawer').addEventListener(ev, () => setTimeout(updateStart, 0));
    drawer('exp');
  }

  function layout() {
    const credit = el('p', { class: 'hint xp-credit' }, 'Plots: uPlot (MIT, © Leon Sorokin). Definitions, linked symbols, references and scoped search follow ',
      el('a', { href: 'https://github.com/matthiaskoenig/sbml4humans', target: '_blank', rel: 'noopener noreferrer' },
        'SBML4Humans'), ' (MIT, © 2021-2026 Matthias König).');
    const close = (id) => el('button', { type: 'button', class: 'xp-close', title: 'close (Esc)', onclick: () => drawer(null) }, '×');
    return el('div', { class: 'xp' },
      el('div', { class: 'xp-bar' },
        el('button', { type: 'button', class: 'primary', id: 'xp-select', title: 'the experiment and the variables to plot (Ctrl+K: variables)',
          onclick: () => drawer(X.tab || 'exp') }, 'Select'),
        el('button', { type: 'button', id: 'xp-stop-bar', class: 'xp-stop', disabled: true, onclick: stop,
          title: 'stop the simulation now (ends the simulation process if it does not stop by itself within a second)' }, '■ Stop'),
        el('span', { id: 'xp-chip', class: 'xp-chip' }, 'no simulation yet'),
        el('span', { id: 'xp-toolbar', class: 'xp-tools' })),
      el('details', { id: 'xp-cps', class: 'card xp-cps', hidden: true, open: true }),
      el('div', { id: 'xp-plots', class: 'xp-grid' }),
      el('div', { class: 'card', id: 'xp-impact', hidden: true }),
      credit,
      el('div', { class: 'xp-scrim', id: 'xp-scrim', hidden: true, onclick: () => drawer(null) }),
      el('aside', { class: 'xp-drawer card', id: 'xp-drawer', hidden: true },
        el('div', { class: 'xp-drawer-head' },
          el('div', { class: 'xp-tabs', role: 'tablist' },
            el('button', { type: 'button', role: 'tab', id: 'xp-tab-exp', onclick: () => drawer('exp') }, 'Experiment'),
            el('button', { type: 'button', role: 'tab', id: 'xp-vars-btn', onclick: () => drawer('vars') }, 'Variables')),
          close()),
        el('div', { class: 'xp-panel', id: 'xp-panel-exp', role: 'tabpanel' },
        el('label', {}, 'Experiment ', select('xp-preset', [['custom', 'Custom (several perturbations)'],
          ...X.info.presets.map((p) => [p, p])], 'custom', { onchange: renderForm })),
        el('div', { id: 'xp-form' }),
        el('h2', {}, 'Time grid'),
        el('div', { class: 'xp-row' },
          el('label', {}, 'End (min) ', el('input', { id: 'xp-tend', type: 'number', min: '1', step: 'any', value: '960',
            onchange: () => { if ($('#xp-after') && ['gp', 'gp_mixed'].includes($('#xp-after').value)) prepareGP(); } })),
          el('label', {}, 'Points ', el('input', { id: 'xp-n', type: 'number', min: '2', max: '1000000', step: '1', value: '1000',
            title: 'up to 1,000,000: above 2,000 the plotted variables get every point, all others 2,000 (impact panels, tables)' })),
          el('label', {}, 'Spacing ', select('xp-spacing', [['log', 'log'], ['linear', 'linear']], 'log'))),
        el('h2', {}, 'After the last data point', typeof info === 'function' ? info('The kinase drives and the drives of TFs without sites follow the measured time course; after its last time point their curve has to be assumed. Hold: the value at the last time point stays (the stimulus is sustained, as the fit assumes). Return to baseline: each drive decays back to its unstimulated level (fold change 1) with the time constant τ, as when the stimulus fades or is removed. Follow the trend: a drive that is already heading back to baseline at the last data point continues there smoothly at its own final rate (τ from its end slope); a drive that is flat or moving away is held, since the data give no rate for it. Fitted to the last points: the same, but the rate is the one that best matches the last four measured values instead of the slope at the very last point, which is less sensitive to that one point. Uncertain (Gaussian process): instead of one assumption, each drive gets a smooth statistical continuation learned from its own measured values (a Gaussian process on its log fold change over log time, which returns to baseline far from the data). The line follows its mean; the band shows where the draws of these continuations put each plotted variable (2.5–97.5 %), first from 20 draws, then from all. Only drives that can affect a plotted variable are varied, so the band matches what is plotted. The fitted parameters stay fixed: the band shows the uncertainty of the input after the data, not of the fit. Shared GP for TF drives (experimental): the same, but the TF drives, which have fewer measured time points, share one length scale and noise level fitted jointly over all of them, with an amplitude each (the kinase drives keep their own); in a test on held-out last time points this forecast the TF drives better and gave honest 95 % intervals, with wider bands. Kinase activity, phosphorylation drives, TF inputs and all states follow. Only these simulations change: the fit and the run stay as they are.') : ''),
        el('div', { class: 'xp-row' },
          el('label', {}, select('xp-after', [['hold', 'hold (sustained stimulus)'], ['baseline', 'return to baseline (stimulus fades)'],
            ['slope', 'follow the trend (slope-matched)'], ['fit', 'follow the trend (fitted to the last points)'],
            ['gp', 'uncertain (Gaussian process)'], ['gp_mixed', 'uncertain, shared GP for TF drives (experimental)']], 'hold',
            { onchange: () => {
              const m = $('#xp-after').value;
              $('#xp-tau-box').hidden = m !== 'baseline';
              $('#xp-draws-box').hidden = m !== 'gp' && m !== 'gp_mixed';
              if (m === 'gp' || m === 'gp_mixed') prepareGP();
            } })),
          el('label', { id: 'xp-tau-box', hidden: true }, 'τ (min) ', el('input', { id: 'xp-tau', type: 'number', min: '0.1', step: 'any', value: '60' })),
          el('label', { id: 'xp-draws-box', hidden: true, title: 'continuations drawn for the band: a first band from 20 draws appears right away, then the band from all' },
            'draws ', el('input', { id: 'xp-draws', type: 'number', min: '1', max: '1000', step: '1', value: '100' }))),
        X.info.draws ? el('label', {}, el('input', { id: 'xp-bands', type: 'checkbox' }),
          ' Bands over the posterior (presets)') : null),
        el('div', { class: 'xp-panel', id: 'xp-panel-vars', role: 'tabpanel', hidden: true }, el('div', { id: 'xp-picker' })),
        el('div', { class: 'actions xp-actions' },
          el('button', { type: 'button', class: 'xp-start', id: 'xp-run', disabled: true,
            title: 'simulate the experiment (green when it is complete)', onclick: () => { drawer(null); run(false); } }, 'Start'),
          el('button', { type: 'button', class: 'xp-stop', id: 'xp-stop', onclick: stop, disabled: true }, 'Stop'),
          el('span', { id: 'xp-why', class: 'hint' })),
        el('div', { id: 'xp-status' })));
  }

  function drawer(which) { // the panel over a blurred page, on its Experiment or Variables tab; Esc or a click outside closes it
    $('#xp-drawer').hidden = !which;
    $('#xp-scrim').hidden = !which;
    $('#xp-stop-bar').hidden = !!which; // Stop is in the panel while it is open, in the bar while it is closed
    if (which) {
      X.tab = which;
      for (const d of ['exp', 'vars']) {
        $(`#xp-panel-${d}`).hidden = d !== which;
        $(d === 'exp' ? '#xp-tab-exp' : '#xp-vars-btn').setAttribute('aria-selected', String(d === which));
      }
      updateStart();
    }
  }

  // ------------------------------------------------------------------------------------------------- form

  function targetOptions(kind) {
    if (kind === 'kinase') return X.info.kinases;
    if (kind === 'gene') return X.info.genes;
    if (kind === 'site') return X.info.sites;
    return [];
  }

  function renderForm() {
    const p = $('#xp-preset').value;
    const form = $('#xp-form');
    if (p !== 'custom') {
      const needs = PRESET_TARGET[p];
      form.replaceChildren(...[
        needs ? el('label', {}, 'Target ', select('xp-target', X.info[needs].map((n) => [n, n]), X.info[needs][0])) : null,
        ['inhibit', 'knockdown'].includes(p) ? el('label', {}, 'Fraction ',
          el('input', { id: 'xp-fraction', type: 'number', min: '0', max: '1', step: '0.05', value: '0.5' })) : null,
        p === 'pulse' ? el('label', {}, 'Withdraw at (min) ',
          el('input', { id: 'xp-toff', type: 'number', min: '1', step: 'any', value: '30' })) : null,
        p === 'd5' ? el('p', { class: 'hint' }, 'Every kinase inhibited to 50 % and every gene\'s transcription halved, one scenario each.') : null,
      ].filter(Boolean));
      return;
    }
    const rows = X.info.controls.map((c) => {
      const opts = targetOptions(c.target);
      const filter = el('input', { type: 'search', placeholder: 'filter', class: 'xp-filter' });
      const list = el('select', { multiple: true, size: '4', 'data-control': c.key, class: 'xp-targets' },
        opts.map((n) => el('option', { value: n }, n)));
      filter.addEventListener('input', () => {
        const f = filter.value.toLowerCase();
        for (const o of list.options) o.hidden = !o.value.toLowerCase().includes(f);
      });
      const num = el('input', { type: 'number', min: '0', max: '10', step: '0.01', value: '1', class: 'xp-scale-num' });
      const range = el('input', { type: 'range', min: '0', max: '2', step: '0.01', value: '1', class: 'xp-scale' });
      const reset = el('button', { type: 'button', class: 'xp-reset', title: 'back to the fitted value (1)', hidden: true }, '↺');
      const det = el('details', { class: 'xp-control', 'data-control': c.key, open: c.key === 'kinase_activity' });
      const mark = () => { // direction against the fitted value, as SBML4Humans marks changed inputs
        const v = Number(num.value);
        const dir = v === 1 ? '' : v === 0 ? 'blocked' : v < 1 ? 'below' : 'above';
        det.classList.toggle('changed', dir !== '');
        det.dataset.dir = dir;
        reset.hidden = dir === '';
        num.title = dir ? `${dir === 'blocked' ? 'blocked (0)' : `${dir} the fitted value`}: ×${v} · fitted ×1` : 'fitted value';
      };
      range.addEventListener('input', () => { num.value = range.value; mark(); });
      num.addEventListener('input', () => { range.value = num.value; mark(); });
      reset.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); num.value = '1'; range.value = '1'; mark(); });
      det.append(el('summary', {}, c.label, ' ', reset),
        c.target === 'none' ? el('p', { class: 'hint' }, 'Scales tf_scale (all TF → gene inputs).') : el('div', {}, filter, list),
        el('div', { class: 'xp-row' }, el('label', {}, 'Scale (1 = fitted) ', range, num)),
        el('div', { class: 'xp-row' },
          el('label', {}, 'From (min) ', el('input', { type: 'number', min: '0', step: 'any', class: 'xp-ton', placeholder: '0' })),
          el('label', {}, 'to (min) ', el('input', { type: 'number', min: '0', step: 'any', class: 'xp-toff', placeholder: 'end' }))));
      return det;
    });
    const ks = X.info.edges.kinase_site, tg = X.info.edges.tf_gene;
    const edges = el('ul', { class: 'plain', id: 'xp-edges' });
    const addEdge = (kind, value) => {
      if (!value) return;
      const [a, b] = JSON.parse(value);
      const obj = kind === 'k' ? { kinase: a, site: b } : { tf: a, gene: b };
      edges.append(el('li', { 'data-edge': JSON.stringify(obj) }, `${a} → ${b} `,
        el('button', { type: 'button', onclick: (ev) => ev.target.parentElement.remove() }, 'remove')));
    };
    const kSel = select('xp-ks', [['', `kinase → site (${ks.length})`], ...ks.map((e) => [JSON.stringify(e), `${e[0]} → ${e[1]}`])], '');
    const tSel = select('xp-tg', [['', `TF → gene (${tg.length})`], ...tg.map((e) => [JSON.stringify(e), `${e[0]} → ${e[1]}`])], '');
    kSel.addEventListener('change', () => { addEdge('k', kSel.value); kSel.value = ''; });
    tSel.addEventListener('change', () => { addEdge('t', tSel.value); tSel.value = ''; });
    const resetAll = el('button', { type: 'button', onclick: () => {
      for (const b of form.querySelectorAll('.xp-reset')) b.click();
      for (const s of form.querySelectorAll('select.xp-targets')) for (const o of s.options) o.selected = false;
      edges.replaceChildren();
    } }, 'Reset all inputs');
    form.replaceChildren(resetAll, el('p', { class: 'hint' }, 'Scale fitted parameters of chosen targets (0 blocks, 1 = fitted), optionally only from–to (a drug added and washed out); remove interactions.'),
      ...rows, el('details', { class: 'xp-control', open: true }, el('summary', {}, 'Remove interactions'), kSel, tSel, edges));
  }

  function afterData() {
    const m = $('#xp-after').value;
    if (m === 'baseline') return { mode: 'baseline', tau: Number($('#xp-tau').value) };
    if (m === 'gp' || m === 'gp_mixed') return { mode: m, draws: Number($('#xp-draws').value) };
    return { mode: m };
  }

  function prepareGP() { // build and load the uncertain continuation's model in the background, before Simulate
    api('/api/explorer/prepare', { method: 'POST', body: { ...source(),
      grid: { t_end: Number($('#xp-tend').value) }, after_data: { mode: $('#xp-after').value } } }).catch(() => {});
  }

  // Start: green and enabled when the experiment is complete and no simulation runs; else why not
  function updateStart() {
    const b = $('#xp-run'), why = $('#xp-why');
    if (!b) return;
    let reason = '';
    if (X.running) reason = 'a simulation is running';
    else {
      try {
        const s = spec();
        if (s.preset === 'custom' && !s.controls.length && !s.edges.length) reason = 'set a scale other than 1 or remove an interaction';
        if (!(s.grid.t_end > 0) || !(s.grid.n >= 2)) reason = 'set the end time and the number of points';
      } catch (e) { reason = e.message; }
    }
    b.disabled = !!reason;
    b.classList.toggle('ready', !reason);
    if (why) why.textContent = reason;
  }

  function spec() {
    const p = $('#xp-preset').value;
    const s = { ...source(), preset: p,
      grid: { t_end: Number($('#xp-tend').value), n: Number($('#xp-n').value), spacing: $('#xp-spacing').value },
      after_data: afterData(),
      bands: !!($('#xp-bands') && $('#xp-bands').checked) };
    if (p !== 'custom') {
      if ($('#xp-target')) s.target = $('#xp-target').value;
      if ($('#xp-fraction')) s.fraction = Number($('#xp-fraction').value);
      if ($('#xp-toff')) s.t_off = Number($('#xp-toff').value);
      return s;
    }
    s.controls = [];
    for (const d of document.querySelectorAll('#xp-form details.xp-control[data-control]')) {
      const key = d.dataset.control;
      const scale = Number($('.xp-scale-num', d).value);
      const list = $('.xp-targets', d);
      const targets = list ? [...list.selectedOptions].map((o) => o.value) : [];
      if (scale === 1) continue;
      if (list && !targets.length) throw new Error(`${$('summary', d).firstChild.textContent}: choose at least one target, or set the scale back to 1`);
      const ton = $('.xp-ton', d).value, toff = $('.xp-toff', d).value;
      s.controls.push({ control: key, targets, scale, t_on: ton === '' ? null : Number(ton), t_off: toff === '' ? null : Number(toff) });
    }
    s.edges = [...document.querySelectorAll('#xp-edges li')].map((li) => JSON.parse(li.dataset.edge));
    return s;
  }

  // ---------------------------------------------------------------------------------------------- the job

  async function run(refine = false) {
    let s;
    try { s = refine && X.spec ? { ...X.spec } : spec(); } catch (e) { status(e.message, 'error'); return; }
    if (!refine) { X.spec = s; if (!X.selected.length) defaultSelection(); X.shown = 0; X.bandsShown = 0; }
    s.focus = X.selected.slice();
    X.running = true; updateStart();
    status('simulating …');
    try {
      const r = await (await api('/api/explorer/simulate', { method: 'POST', body: s })).json();
      X.key = r.key;
      X.wasRefine = refine;
      X.spec = s;
      X.refining = refine;
      $('#xp-stop').disabled = r.state !== 'running';
      $('#xp-stop-bar').disabled = r.state !== 'running';
      poll();
    } catch (e) {
      status(e.message.includes('already running') ? 'a simulation is already running' : e.message, 'error');
      X.running = false; updateStart();
    }
  }

  async function poll() {
    clearTimeout(X.timer);
    let st;
    try { st = await getJSON('/api/explorer/status'); } catch (e) { status(e.message, 'error'); return; }
    for (const b of ['#xp-stop', '#xp-stop-bar']) if ($(b)) $(b).disabled = st.state !== 'running';
    if (st.state === 'running') {
      if (!X.running) { X.running = true; updateStart(); }
      status(st.done === 0 ? 'preparing the model …'
        : X.refining ? `adding the newly plotted variables at full resolution … ${st.done} / ${st.total}`
          : `simulating … ${st.done} / ${st.total}` + (st.bands_n ? ` · band from ${st.bands_n} draws, more coming` : ''));
      // draw the scenarios finished so far (results arrive block by block), and a first band as soon as it is there
      const newBand = (st.bands || 0) > (X.bandsShown || 0);
      if (!X.refining && ((st.ready > (X.shown || 0) && st.ready >= 2) || (newBand && st.ready >= 1))
          && (newBand || Date.now() - (X.lastDraw || 0) > 1500)) {
        try {
          const ri = await getJSON(`/api/explorer/result?${qs({ key: st.key })}`);
          X.shown = st.ready; X.lastDraw = Date.now(); X.bandsShown = st.bands || 0;
          if (!X.result || X.result.key !== ri.key) { X.result = ri; adopt(); } else X.result = ri;
          drawAll(false);
        } catch (e) { /* not in memory yet */ }
      }
      X.timer = setTimeout(poll, 500);
      return;
    }
    X.running = false; updateStart();
    $('#xp-stop').disabled = true;
    if (st.state !== 'finished') { status(st.message || st.state, st.state === 'failed' ? 'error' : 'warning'); return; }
    status(st.message, 'ok');
    X.key = st.key;
    const fresh = !X.result || X.result.key !== X.key;
    try { X.result = await getJSON(`/api/explorer/result?${qs({ key: X.key })}`); } catch (e) { status(e.message, 'error'); return; }
    if (fresh) adopt();
    X.refining = false;
    await drawAll(!X.wasRefine);
  }

  function adopt() { // a new result: its scenarios, the toolbar and the picker
    const scen = X.result.scenarios.filter((x) => x !== 'baseline');
    X.view.scenarios = X.spec && X.spec.preset === 'dose_response' ? scen : scen.slice(0, 1);
    X.view.impactScenario = scen[0] || 'baseline';
    if (!X.selected.length) defaultSelection();
    renderToolbar();
    renderPicker();
  }

  function ensureFine() { // a plotted variable not yet on the fine grid: simulate it at full resolution
    const f = X.result && X.result.fine;
    if (!f || X.refining || !X.selected.some((v) => !f.variables.includes(v))) return;
    X.wasRefine = true;
    run(true);
  }

  async function stop() {
    status('stopping …', 'warning');
    try { await api('/api/explorer/stop', { method: 'POST', body: {} }); } catch (e) { status(e.message, 'error'); }
    poll();
  }

  function defaultSelection() {
    const s = X.spec || {};
    let gene = s.target;
    if (!gene && s.controls && s.controls.length) gene = (s.controls[0].targets || [])[0];
    if (!gene && s.edges && s.edges.length) gene = s.edges[0].kinase || s.edges[0].gene;
    if (gene && !X.info.genes.includes(gene) && !X.info.kinases.includes(gene)) {
      const v = X.info.variables.find((x) => x.id.includes(gene));
      gene = v && v.gene;
    }
    const vars = X.info.variables.filter((v) => v.gene === gene).map((v) => v.id);
    X.selected = (vars.length ? vars : X.info.variables.slice(0, 4).map((v) => v.id)).slice(0, MAX_PLOTS);
  }

  // ----------------------------------------------------------------------------------- variable picker

  function renderPicker() {
    const box = $('#xp-picker');
    const genes = [...new Set(X.info.variables.map((v) => v.gene).filter(Boolean))].sort();
    const protein = select('xp-protein', [['', 'add all variables of a protein…'], ...genes.map((g) => [g, g])], '');
    protein.addEventListener('change', () => {
      const add = X.info.variables.filter((v) => v.gene === protein.value).map((v) => v.id);
      X.selected = [...new Set([...X.selected, ...add])].slice(0, MAX_PLOTS);
      protein.value = '';
      renderPicker(); drawAll(false); ensureFine();
    });
    const search = el('input', { type: 'search', placeholder: 'search, e.g. EGFR  type:site  gene:MAPK1', id: 'xp-search',
      title: 'words match labels, ids and definitions; type:<group> (mrna, protein, site, total, site_drive, kinase_drive, kinase_activity, tf_input, synthesis) and gene:<name> narrow the list' });
    const list = el('div', { class: 'xp-varlist' });
    const fill = () => {
      const f = search.value.toLowerCase().trim();
      const words = f.split(/\s+/).filter(Boolean);
      const groups = {};
      for (const v of X.info.variables) {
        const ok = words.every((w) => {
          if (w.startsWith('type:')) return v.group.startsWith(w.slice(5));
          if (w.startsWith('gene:')) return (v.gene || '').toLowerCase() === w.slice(5);
          return `${v.label} ${v.id} ${v.definition || ''}`.toLowerCase().includes(w);
        });
        if (!ok) continue;
        (groups[v.group] = groups[v.group] || []).push(v);
      }
      const plain = words.filter((w) => !w.includes(':'));
      const rank = (v) => { // exact, then prefix, then substring (SBML4Humans' ranking)
        if (!plain.length) return 0;
        const l = v.label.toLowerCase(), i = v.id.toLowerCase(), w = plain.join(' ');
        return l === w || i === w ? 0 : l.startsWith(w) || i.startsWith(w) ? 1 : 2;
      };
      for (const g of Object.values(groups)) g.sort((a, b) => rank(a) - rank(b));
      const shown = Object.values(groups).flat();
      count.textContent = `${X.selected.length} of ${X.info.variables.length} plotted · ${shown.length} listed`;
      selectShown.onclick = () => {
        X.selected = [...new Set([...X.selected, ...shown.map((v) => v.id)])].slice(0, MAX_PLOTS);
        renderPicker(); drawAll(false); ensureFine();
      };
      list.replaceChildren(...Object.entries(groups).map(([g, vs]) => el('details', { open: !!f },
        el('summary', {}, `${GROUP_LABEL[g] || g} (${vs.length})`),
        vs.slice(0, 400).map((v) => el('label', { class: 'xp-var', title: v.definition || v.id },
          el('input', { type: 'checkbox', checked: X.selected.includes(v.id), onchange: (ev) => toggle(v.id, ev.target.checked) }),
          ` ${v.label}`)))));
    };
    search.addEventListener('input', () => { clearTimeout(X.st); X.st = setTimeout(fill, 150); });
    search.addEventListener('keydown', (e) => { if (e.key === 'Escape') { search.value = ''; fill(); } });
    const count = el('span', { class: 'hint' });
    const selectShown = el('button', { type: 'button', title: `add the listed variables (at most ${MAX_PLOTS} plots)` }, 'Select listed');
    const chips = el('div', { class: 'xp-chips' }, X.selected.map((id) => el('button', { type: 'button', class: 'badge',
      title: 'remove', onclick: () => toggle(id, false) }, `${label(id)} ×`)));
    const vb = $('#xp-vars-btn'); if (vb) vb.textContent = `Variables (${X.selected.length})`;
    box.replaceChildren(protein, search, chips, el('div', { class: 'xp-row' }, count, selectShown,
      X.selected.length ? el('button', { type: 'button', onclick: () => { X.selected = []; renderPicker(); drawAll(false); ensureFine(); } }, 'Deselect all') : null),
      list);
    fill();
  }

  // sbml4humans-style details (MIT, © 2021-2026 Matthias König): the definition with linked symbols, what uses the
  // variable, and the fitted parameters of its protein
  function linked(text) {
    const known = new Set(X.info.variables.map((x) => x.id));
    return text.split(/([A-Za-z_][A-Za-z0-9_]*)/).map((tok) => (known.has(tok)
      ? el('a', { href: '#', class: 'xp-sym', title: `plot ${label(tok)}`, onclick: (e) => { e.preventDefault(); toggle(tok, true); } }, tok)
      : tok));
  }

  // KaTeX (bundled in static/katex, MIT), loaded the first time a definition is opened
  let katexLoading = null;
  function katexLoad() {
    if (!katexLoading) {
      katexLoading = new Promise((resolve, reject) => {
        const tok = `?token=${encodeURIComponent(TOKEN)}`;
        document.head.append(el('link', { rel: 'stylesheet', href: `/static/katex/katex.min.css${tok}` }));
        const sc = el('script', { src: `/static/katex/katex.min.js${tok}` });
        sc.onload = () => resolve(window.katex);
        sc.onerror = () => { katexLoading = null; reject(new Error('KaTeX could not be loaded')); };
        document.head.append(sc);
      });
    }
    return katexLoading;
  }

  // a definition typeset in LaTeX (from SBML2LaTeX, made by the server once per model), its plottable symbols
  // clickable; the plain formula until it is there, or when SBML2LaTeX is not installed
  async function typeset(box, v) {
    if (box._done || box._busy) return;
    box._busy = true;
    try {
      const r = await getJSON(`/api/explorer/latex?${qs({ ...source(), id: v.id })}`);
      if (r.state === 'running') {
        box.dataset.note = 'the LaTeX of this model is being made by SBML2LaTeX (once per model) …';
        box._retry = setTimeout(() => { box._busy = false; if (box.isConnected && box.closest('details').open) typeset(box, v); }, 4000);
        return;
      }
      if (r.state !== 'ready' || !r.latex) {
        box.dataset.note = r.state === 'unavailable' ? 'LaTeX: install SBML2LaTeX (pixi run install-sbml2latex) to see the formulas typeset'
          : r.state.startsWith('failed') ? `LaTeX: ${r.state}` : '';
        box._done = true; return;
      }
      const katex = await katexLoad();
      const out = el('div', { class: 'xp-tex' });
      katex.render(r.latex, out, { displayMode: true, throwOnError: false, strict: 'ignore',
        trust: (c) => c.command === '\\htmlData' });
      for (const s of out.querySelectorAll('[data-sym]')) {
        const sym = s.dataset.sym;
        s.classList.add('xp-sym'); s.title = `plot ${label(sym)}`;
        s.addEventListener('click', (e) => { e.preventDefault(); toggle(sym, true); });
      }
      box.replaceChildren(out, el('p', { class: 'hint xp-tex-by' }, 'typeset from SBML2LaTeX (Dräger et al. 2009) with KaTeX'));
      box._done = true;
    } catch (e) { box.dataset.note = `LaTeX: ${e.message}`; box._done = true; }
    finally { if (box._done) box._busy = false; }
  }

  function definitionPanel(id) {
    const v = variable(id);
    if (!v) return null;
    const params = (X.info.parameters || {})[v.gene] || {};
    const used = v.used_by || [];
    const box = el('div', { class: 'xp-defmath' }, v.definition ? el('code', {}, ...linked(v.definition)) : el('p', { class: 'hint' }, 'no rule or reaction'));
    const det = el('details', { class: 'xp-def' }, el('summary', {}, `${id}: definition and references`),
      box,
      (v.uses || []).length ? el('p', {}, 'Reads: ', ...v.uses.flatMap((u, i) => [i ? ', ' : '', ...linked(u)])) : null,
      used.length ? el('p', {}, 'Used by: ', ...used.flatMap((u, i) => [i ? ', ' : '', ...linked(u)])) : null,
      Object.keys(params).length ? el('p', { class: 'hint' }, `Fitted parameters of ${v.gene}: `,
        Object.entries(params).map(([k, x]) => `${k} = ${Number(x).toPrecision(4)}`).join(' · ')) : null);
    if (v.definition) det.addEventListener('toggle', () => { if (det.open) typeset(box, v); });
    return det;
  }

  function toggle(id, on) {
    if (on && !X.selected.includes(id)) {
      if (X.selected.length >= MAX_PLOTS) { status(`at most ${MAX_PLOTS} plots at a time`, 'warning'); renderPicker(); return; }
      X.selected.push(id);
    }
    if (!on) X.selected = X.selected.filter((x) => x !== id);
    renderPicker();
    drawAll(false);
    ensureFine();
  }

  // -------------------------------------------------------------------------------------------- toolbar

  function renderToolbar() {
    const bar = $('#xp-toolbar');
    bar.hidden = false;
    const scen = X.result.scenarios.filter((x) => x !== 'baseline');
    const scenSel = el('select', { multiple: scen.length > 1, size: scen.length > 1 ? '1' : null, class: 'xp-scen' },
      scen.map((n) => el('option', { value: n, selected: X.view.scenarios.includes(n) }, n)));
    scenSel.addEventListener('change', () => {
      X.view.scenarios = [...scenSel.selectedOptions].map((o) => o.value);
      X.view.impactScenario = X.view.scenarios[0] || X.view.impactScenario;
      drawAll();
    });
    const set = (k) => (ev) => {
      X.view[k] = ev.target.type === 'checkbox' ? ev.target.checked : ev.target.value;
      if (k === 'observed' && X.view.observed && X.view.quantity !== 'fold_change') { // data are fold changes
        X.view.quantity = 'fold_change'; $('#xp-q').value = 'fold_change';
        status('observed data are fold changes: quantity switched to fold change', 'ok');
      }
      if (k === 'observed' && X.view.observed) { // protein data are total protein: show it next to the unmodified form
        const ids = new Set(X.info.variables.map((x) => x.id));
        const out = [];
        for (const v of X.selected) {
          out.push(v);
          const tot = `Ptotal_${v.slice(2)}`;
          if (v.startsWith('P_') && ids.has(tot) && !X.selected.includes(tot)) out.push(tot);
        }
        if (out.length !== X.selected.length) {
          X.selected = out.slice(0, MAX_PLOTS);
          renderPicker(); ensureFine();
          status('protein data are total protein: its plots were added next to the unmodified protein', 'ok');
        }
      }
      if (k === 'quantity' && X.view.quantity !== 'fold_change' && X.view.observed) status('observed data are shown with fold change only', 'warning');
      drawAll();
    };
    const sbmlSel = select('xp-sbml-scenario', X.result.scenarios.map((n) => [n, n]), scen[0] || 'baseline');
    const sel = (id, opts, v, k) => select(id, opts, v, { onchange: set(k) });
    const scales = [['linear', 'linear'], ['log', 'log'], ['symlog', 'symlog']];
    const menu = el('details', { class: 'xp-menu' }, el('summary', {}, 'Save'),
      el('div', { class: 'xp-menu-body card' },
        el('div', {}, el('b', {}, 'Data '), ...['csv', 'parquet', 'npz'].map((f) => el('button', { type: 'button', onclick: () => saveData(f, false) }, f === 'npz' ? 'NumPy (+ full resolution)' : f.toUpperCase())),
          el('button', { type: 'button', title: 'only the plotted variables', onclick: () => saveData('csv', true) }, 'CSV (plotted)')),
        el('div', {}, el('b', {}, 'SBML of '), sbmlSel,
          el('button', { type: 'button', onclick: () => download(`/api/explorer/sbml?${qs({ key: X.key, scenario: sbmlSel.value })}`) }, 'Save')),
        el('div', { title: 'the scenario\'s model as SBGN-ML maps (PhosKinTime\'s writer, libsbgnpy): structure and fitted signs; timed changes are not drawn' },
          el('b', {}, 'SBGN of that scenario '),
          el('button', { type: 'button', onclick: () => sbgnView(sbmlSel.value, 'pd') }, 'View'),
          el('button', { type: 'button', onclick: () => sbgnSave(sbmlSel.value, 'pd') }, 'Process Description'),
          el('button', { type: 'button', onclick: () => sbgnSave(sbmlSel.value, 'af') }, 'Activity Flow')),
        el('div', { title: 'the run as an interactive sbmlsim-web app: panels of every gene, simulated in this page' },
          el('b', {}, 'Web app of the run '),
          el('button', { type: 'button', onclick: () => webApp(null) }, 'Open'),
          el('button', { type: 'button', title: 'only the genes plotted now',
            onclick: () => webApp([...new Set(X.selected.map((v) => (X.info.variables.find((w) => w.id === v) || {}).gene)
              .filter(Boolean))]) }, 'Open (plotted genes)')),
        el('p', { class: 'hint xp-credit' }, 'SBGN maps with libsbgnpy (MIT, © 2025 Matthias König); '
          + 'web app with sbmlsim-web (MIT, © Matthias König).'),
        el('div', {}, el('b', {}, 'All plots (CBC 2026 style) '),
          el('button', { type: 'button', onclick: () => saveFigure('trajectories', X.selected, 'pdf') }, 'PDF'))));
    bar.replaceChildren(
      scen.length > 1 ? el('label', { title: 'scenarios drawn' }, scenSel) : null,
      el('label', {}, sel('xp-q', Object.entries(QLABEL), X.view.quantity, 'quantity')),
      el('label', { title: 'x axis' }, 'x ', sel('xp-xs', scales, X.view.xscale, 'xscale')),
      el('label', { title: 'y axis' }, 'y ', sel('xp-ys', scales, X.view.yscale, 'yscale')),
      el('label', {}, el('input', { type: 'checkbox', checked: X.view.observed, onchange: set('observed') }), ' observed'),
      el('label', { title: 'changepoints: where a curve or the observed points change level (exact Gaussian mean changes, MBIC penalty; in the figures too)' },
        el('input', { type: 'checkbox', checked: X.view.changepoints, onchange: set('changepoints') }), ' changepoints'),
      el('button', { type: 'button', onclick: drawAll, title: 'drag: pan · wheel: zoom x (Shift+wheel: y) · Shift+drag: box zoom' }, 'Reset zoom'),
      menu);
    status(`${X.result.meta.abbr || ''} · ${X.result.scenarios.length} scenario(s) to ${X.result.t_end} min · ${X.result.fine
      ? `plotted ${X.result.fine.n_times.toLocaleString()} points, others ${X.result.n_times.toLocaleString()}`
      : `${X.result.n_times.toLocaleString()} points`}`, 'ok');
  }

  function saveData(fmt, plotted) {
    download(`/api/explorer/data?${qs({ key: X.key, fmt, vars: plotted ? X.selected.join(',') : '' })}`);
  }

  function saveFigure(panel, vars, fmt, plot) {
    const sc = plot ? plot.scales : null;
    const lim = (s) => (s && Number.isFinite(s.min) && Number.isFinite(s.max) ? [s.min, s.max] : null);
    if (vars.length > 12) status('the figure shows the first 12 plotted variables (each plot has its own PDF button)', 'warning');
    download('/api/explorer/figure', { method: 'POST', body: { key: X.key, panel, vars: vars.slice(0, 12),
      scenarios: X.view.scenarios, scenario: X.view.impactScenario, quantity: X.view.quantity, modality: X.view.modality,
      xscale: panel === 'impact' ? 'linear' : X.view.xscale, yscale: panel === 'impact' ? 'linear' : X.view.yscale,
      observed: X.view.observed, xlim: sc ? lim(sc.x) : null, ylim: sc ? lim(sc.y) : null, fmt,
      changepoints: panel === 'trajectories' && X.view.changepoints ? cpPayload(vars.slice(0, 12)) : null } });
  }

  // ---------------------------------------------------------------------------------------------- plots

  function scale(kind, values) {
    if (kind === 'log') return { distr: 3 };
    if (kind === 'symlog') {
      const pos = values.filter((v) => v !== null && Math.abs(v) > 0).map(Math.abs);
      return { distr: 4, asinh: pos.length ? Math.max(Math.min(...pos), 1e-12) : 1 };
    }
    return { distr: 1 };
  }

  // an axis in its own scale: linear, log (distr 3) or asinh/symlog (distr 4), so panning is exact on every axis
  function axisMap(sc) {
    if (sc.distr === 3) return [(v) => Math.log10(v), (u) => 10 ** u];
    if (sc.distr === 4) { const k = sc.asinh || 1; return [(v) => Math.asinh(v / k), (u) => Math.sinh(u) * k]; }
    return [(v) => v, (u) => u];
  }

  function interactions(plot) {
    // wheel: zoom x around the cursor (Shift: y); left-drag: pan (x and y); Shift+drag: box zoom; middle button: pan
    const over = plot.over;
    over.addEventListener('wheel', (e) => {
      e.preventDefault();
      const f = e.deltaY < 0 ? 0.8 : 1.25;
      const rect = over.getBoundingClientRect();
      const axis = e.shiftKey ? 'y' : 'x';
      const size = axis === 'x' ? rect.width : rect.height;
      const pos = axis === 'x' ? e.clientX - rect.left : e.clientY - rect.top;
      const a = plot.posToVal(pos - pos * f, axis), b = plot.posToVal(pos + (size - pos) * f, axis);
      plot.setScale(axis, { min: Math.min(a, b), max: Math.max(a, b) });
    }, { passive: false });
    over.addEventListener('mousedown', (e) => {
      if (!((e.button === 0 && !e.shiftKey) || e.button === 1)) return; // Shift+left: uPlot's box zoom
      e.preventDefault(); e.stopPropagation();
      const rect = over.getBoundingClientRect();
      const x0 = e.clientX, y0 = e.clientY;
      const start = {};
      for (const k of ['x', 'y']) {
        const sc = plot.scales[k], [to, from] = axisMap(sc);
        start[k] = { to, from, a: to(sc.min), b: to(sc.max) };
      }
      over.style.cursor = 'grabbing';
      const move = (m) => {
        const dx = (m.clientX - x0) / rect.width, dy = (m.clientY - y0) / rect.height;
        const X0 = start.x, Y0 = start.y;
        const sx = -dx * (X0.b - X0.a), sy = dy * (Y0.b - Y0.a);
        plot.batch(() => {
          plot.setScale('x', { min: X0.from(X0.a + sx), max: X0.from(X0.b + sx) });
          plot.setScale('y', { min: Y0.from(Y0.a + sy), max: Y0.from(Y0.b + sy) });
        });
      };
      const up = () => { over.style.cursor = ''; window.removeEventListener('mousemove', move); window.removeEventListener('mouseup', up); };
      window.addEventListener('mousemove', move);
      window.addEventListener('mouseup', up);
    }, true);
  }


  function axes(xlabel, ylabel) {
    const ink = css('--pkv-ink', '#1b1f27'), grid = css('--pkv-border', '#dde1e7');
    const ax = (lab) => ({ stroke: ink, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid }, label: lab,
      labelSize: 22, font: '11px DejaVu Sans, sans-serif', labelFont: '12px DejaVu Sans, sans-serif', size: 52 });
    return [ax(xlabel), ax(ylabel)];
  }

  // kinases on a site (its phosphorylation drive, the site itself) and TFs of a gene (TF input, mRNA, synthesis)
  function regulators(v) {
    const head = v.split('_', 1)[0], rest = v.slice(head.length + 1);
    const list = (xs, what) => (xs.length ? `${what}: ${xs.slice(0, 10).join(', ')}${xs.length > 10 ? ` +${xs.length - 10}` : ''}` : '');
    if (head === 'S' || head === 'X') return list(X.info.edges.kinase_site.filter((e) => e[1] === rest).map((e) => e[0]), 'kinases');
    if (['TFinput', 'R', 'synth'].includes(head)) return list(X.info.edges.tf_gene.filter((e) => e[1] === rest).map((e) => e[0]), 'TFs');
    return '';
  }

  // a scenario in a legend, without the experiment (the title carries it): a dose as "25 %" in blues with dash
  // patterns, a D5 scenario by its target, any other as "perturbed" (SBML4Humans colours scan runs similarly)
  function scanStyle(name, k) {
    const m = name.match(/\[([0-9.eE+-]+)\]$/);
    if (!m) {
      const d5 = name.match(/^d5_(inhibit|knockdown)_(.+)$/);
      const lab = d5 ? `${d5[2]} ${d5[1] === 'inhibit' ? 'inhibited' : 'knocked down'}` : 'perturbed';
      return { label: lab, stroke: PERTURBED[(k - 1) % PERTURBED.length], width: 1.8 };
    }
    const f = Number(m[1]);
    const dashes = [[], [8, 3], [3, 3], [10, 3, 2, 3], [1, 3], [14, 4]];
    const light = Math.round(70 - 45 * f); // stronger inhibition, darker blue
    return { label: `${Math.round(f * 100)} %`, stroke: f === 0 ? '#555b66' : `hsl(196 72% ${light}%)`,
      width: 1.8, dash: f === 0 ? [] : dashes[(k - 1) % dashes.length] };
  }

  // ---------------------------------------------------------------------------------------------- changepoints
  // cpdust.wasm (rust/cpdust): the exact changepoints in the mean of a series. Gaussian cost on the series scaled by a
  // robust noise estimate (MAD of its differences, at least CP_FLOOR × its range, so a smooth simulated curve is cut
  // only where its level moves by a visible amount), MBIC penalty, DUST pruning. Any series: a simulated curve or the
  // observed points. Found on the series as first drawn (whole time range), so zooming does not move them; the PDF
  // draws the same ones.
  const CP_FLOOR = 0.1;
  const CP = { exports: null, loading: null };

  function cpLoad() {
    if (!CP.loading) {
      CP.loading = fetch(`/static/cpdust.wasm?token=${encodeURIComponent(TOKEN)}`)
        .then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.arrayBuffer(); })
        .then((b) => WebAssembly.instantiate(b))
        .then(({ instance }) => { CP.exports = instance.exports; })
        .catch((e) => status(`changepoints unavailable (cpdust.wasm: ${e.message})`, 'warning'));
    }
    return CP.loading;
  }

  // changes of level of (t, y): [{t, from, to, before, after}]. t: the first time after a step, or for a gradual change
  // (a ramp: steps the same way with no plateau between) the first time past its half-way level; from–to: the times
  // it spans; before/after: the mean levels around it
  function detectChanges(t, y) {
    const W = CP.exports;
    if (!W || !t || !y) return [];
    const idx = [];
    for (let i = 0; i < y.length; i++) if (y[i] !== null && Number.isFinite(y[i]) && Number.isFinite(t[i])) idx.push(i);
    const n = idx.length;
    if (n < 4) return [];
    const p = W.cp_alloc(n);
    const buf = new Float64Array(W.memory.buffer, p, n);
    for (let k = 0; k < n; k++) buf[k] = y[idx[k]];
    const o = W.cp_alloc(3 * n);
    const m = W.cp_detect(p, n, 0, CP_FLOOR, o);
    const r = Array.from(new Float64Array(W.memory.buffer, o, 3 * m)); // a new view: the memory may have grown
    W.cp_free(p, n); W.cp_free(o, 3 * n);
    const ch = [];
    for (let j = 0; j < m; j++) ch.push({ at: r[3 * j], from: r[3 * j + 1], to: r[3 * j + 2] });
    const mean = (a, b) => { let s = 0; for (let k = a; k < b; k++) s += y[idx[k]]; return b > a ? s / (b - a) : NaN; };
    return ch.map((c, j) => ({ t: t[idx[c.at]], from: t[idx[Math.max(0, c.from - 1)]], to: t[idx[c.to]],
      before: mean(j ? ch[j - 1].to : 0, c.from), after: mean(c.to, j + 1 < m ? ch[j + 1].from : n), ramp: c.to > c.from }));
  }

  // the curves of a plot with their changepoints: the prediction, each drawn scenario, the observed points
  function cpCurves(p) {
    const out = Object.keys(p.series).map((n, k) => {
      const st = n === 'baseline' ? { label: 'predicted', stroke: RED } : scanStyle(n, k);
      return { curve: n, label: st.label, color: st.stroke, cps: detectChanges(p.time, p.series[n]) };
    });
    if (p.observed) out.push({ curve: 'observed', label: 'observed', color: OBS(), cps: detectChanges(p.observed.time, p.observed.fc) });
    return out;
  }

  const fmtT = (t) => (Math.abs(t) >= 100 ? String(Math.round(t)) : String(Number(t.toPrecision(3))));
  const fmtV = (v) => (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? v.toExponential(2) : String(Number(v.toPrecision(3))));

  function cpPayload(vars) {
    const out = {};
    for (const v of vars) if (X.cps[v]) out[v] = X.cps[v].map((c) => ({ curve: c.curve, times: c.cps.map((x) => x.t) }));
    return out;
  }

  // uPlot draw hook: every second segment of the first curve with changepoints (the prediction when it has any) lightly
  // shaded, a dashed line per changepoint in its curve's colour, "t = …" written along the line where there is room
  function cpDraw(curves) {
    return (u) => {
      if (!X.view.changepoints || !curves || !curves.some((c) => c.cps.length)) return;
      const ctx = u.ctx, { left, top, width, height } = u.bbox, r = uPlot.pxRatio || 1;
      const xs = u.scales.x;
      const pos = (t) => Math.min(left + width, Math.max(left, u.valToPos(t, 'x', true)));
      const inside = (t) => t > xs.min && t < xs.max && !(xs.distr === 3 && t <= 0);
      ctx.save();
      ctx.beginPath(); ctx.rect(left, top, width, height); ctx.clip();
      const main = curves.find((c) => c.cps.length);
      const edges = main.cps.map((x) => x.t).filter((t) => !(xs.distr === 3 && t <= 0));
      ctx.fillStyle = css('--pkv-ink', '#1b1f27');
      ctx.globalAlpha = 0.06;
      for (let j = 0; j < edges.length; j += 2) {
        const a = pos(edges[j]), b = j + 1 < edges.length ? pos(edges[j + 1]) : left + width;
        if (b > a) ctx.fillRect(a, top, b - a, height);
      }
      ctx.globalAlpha = 0.9;
      ctx.lineWidth = r;
      ctx.setLineDash([4 * r, 3 * r]);
      ctx.font = `${9 * r}px DejaVu Sans, sans-serif`;
      const lines = [];
      for (const c of [main, ...curves.filter((x) => x !== main)]) {
        ctx.strokeStyle = c.color;
        for (const x of c.cps) {
          if (!inside(x.t)) continue;
          const px = Math.round(u.valToPos(x.t, 'x', true)) + 0.5;
          ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, top + height); ctx.stroke();
          lines.push({ px, t: x.t, color: c.color });
        }
      }
      // a label left of its line, else right of it, where no other line or label is; none where neither side is free
      const gap = 11 * r, taken = [], labelled = [];
      for (const ln of lines) {
        if (labelled.some((q) => Math.abs(q - ln.px) < 1)) continue; // curves changing at the same time: one label
        for (const side of [-1, 1]) {
          const a = Math.min(ln.px, ln.px + side * gap), b = Math.max(ln.px, ln.px + side * gap);
          if (lines.some((q) => Math.abs(q.px - ln.px) >= 1 && q.px > a - 0.5 && q.px < b + 0.5) || taken.some(([u0, u1]) => a < u1 && u0 < b)) continue;
          taken.push([a, b]); labelled.push(ln.px);
          ctx.save(); ctx.fillStyle = ln.color; ctx.translate(ln.px + side * 2 * r, top + 4 * r); ctx.rotate(-Math.PI / 2);
          ctx.textAlign = 'right'; ctx.textBaseline = side < 0 ? 'bottom' : 'top';
          ctx.fillText(`t = ${fmtT(ln.t)}`, 0, 0); ctx.restore();
          break;
        }
      }
      ctx.restore();
    };
  }

  // the changepoint table as CSV, made in the page (every row, with the run, the experiment and the quantity)
  function cpCsv(rows) {
    const m = X.result.meta || {};
    const q = (v) => { const t = v === null || v === undefined ? '' : String(v); return /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t; };
    const head = ['t_min', 'from_min', 'to_min', 'gradual', 'variable', 'label', 'curve', 'level_before', 'level_after', 'change',
      'change_percent', 'quantity', 'experiment', 'run', 'family', 'model_sha256'];
    const lines = [head.join(',')];
    for (const { v, c, x } of rows) {
      const pct = x.before !== 0 ? 100 * (x.after - x.before) / Math.abs(x.before) : '';
      lines.push([x.t, x.from, x.to, x.ramp ? 1 : 0, v, label(v), c.label, x.before, x.after, x.after - x.before, pct,
        X.view.quantity, m.abbr || '', m.run || '', m.family || '', m.model_sha256 || ''].map(q).join(','));
    }
    const slug = (t) => String(t || '').replace(/[^A-Za-z0-9.+-]+/g, '-').replace(/^-+|-+$/g, '') || 'x';
    const name = `${slug(m.run)}_${slug(m.abbr)}_changepoints_${slug(X.view.quantity)}.csv`;
    const url = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/csv' }));
    const a = el('a', { href: url, download: name });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    status(`saved ${name}`, 'ok');
  }

  // the summary over the plotted variables: which changed at what time, in time order
  async function cpSummary(id) {
    const box = $('#xp-cps');
    if (!X.view.changepoints || !X.selected.length || !X.result) { box.hidden = true; return; }
    await cpLoad();
    if (!CP.exports || id !== X.drawId) { box.hidden = true; return; }
    const missing = X.selected.filter((v) => !X.cps[v]);
    if (missing.length) {
      let plots;
      try { plots = await fetchPlots(missing, null, null, plotPx()); } catch (e) { return; }
      if (id !== X.drawId) return;
      for (const p of plots) if (!X.cps[p.var]) X.cps[p.var] = cpCurves(p);
    }
    const rows = [];
    for (const v of X.selected) for (const c of X.cps[v] || []) for (const x of c.cps) rows.push({ v, c, x });
    rows.sort((a, b) => a.x.t - b.x.t || a.v.localeCompare(b.v));
    const changed = new Set(rows.map((r) => r.v));
    const go = (v) => { const card = [...$('#xp-plots').children].find((c) => c.v === v); if (card) card.scrollIntoView({ behavior: 'smooth', block: 'center' }); };
    const shown = rows.slice(0, 400);
    box.replaceChildren(
      el('summary', {}, el('b', {}, 'Changepoints'), ` · ${rows.length} in ${changed.size} of ${X.selected.length} plotted variable(s)`
        + (rows.length ? ` · first at t = ${fmtT(rows[0].x.t)} min` : '')),
      rows.length ? el('div', { class: 'xp-cps-body' }, el('table', { class: 'data' },
        el('thead', {}, el('tr', {}, ...['t (min)', 'over (min)', 'variable', 'curve', 'level before → after', 'change'].map((h) => el('th', {}, h)))),
        el('tbody', {}, ...shown.map(({ v, c, x }) => {
          const up = x.after > x.before;
          const dot = el('span', { class: 'xp-cps-dot' });
          dot.style.background = c.color; // a property, not a style attribute (the page's CSP allows no inline styles)
          const rel = x.before !== 0 ? ` (${up ? '+' : ''}${fmtV(100 * (x.after - x.before) / Math.abs(x.before))} %)` : '';
          return el('tr', { class: 'xp-cps-row', title: 'show the plot', onclick: () => go(v) },
            el('td', { class: 'num' }, fmtT(x.t)),
            el('td', { class: 'num', title: x.ramp ? 'a gradual change: the time span of the ramp' : 'a step between two time points' },
              `${fmtT(x.from)}–${fmtT(x.to)}`),
            el('td', {}, label(v)),
            el('td', {}, dot, ` ${c.label}`),
            el('td', { class: 'num' }, `${fmtV(x.before)} → ${fmtV(x.after)}`),
            el('td', {}, `${up ? '↑' : '↓'}${rel}`));
        }))), shown.length < rows.length ? el('p', { class: 'hint' }, `the first ${shown.length} of ${rows.length} are listed`) : null)
        : el('p', { class: 'hint' }, 'none: no plotted curve changes its level by more than its noise (and 10 % of its range).'),
      rows.length ? el('div', { class: 'xp-cps-actions' }, el('button', { type: 'button', title: 'every changepoint of the plotted variables, as a table',
        onclick: () => cpCsv(rows) }, 'Save CSV')) : null,
      el('p', { class: 'hint' }, 'Exact changepoints in the mean of each curve (Gaussian cost, MBIC penalty, DUST pruning; noise from the differences of the series, at least 10 % of its range); a gradual change, which this model fits as several steps the same way with no plateau between, counts as one. Found in this page by cpdust.wasm on the curves as drawn. t: the first time point after a step, or past the half-way level of a gradual change; over: the time points it lies between, or the span of the gradual change.'));
    box.hidden = false;
  }

  // full window: the card itself (title, notes, definitions as they are) covers the page's window and its plot is
  // resized to it; the plot keeps its data and its view (no new request, nothing drawn twice); Esc or the button returns.
  // Not the browser's full screen: that resizes the window, and a resize redraws the cards.
  function fullButton(cardOf) { // cardOf: () => the card (the button is made before its card exists)
    return el('button', { type: 'button', class: 'xp-full', title: 'fill the window (Esc to return)', 'aria-label': 'fill the window',
      onclick: () => maximize(cardOf()) }, '⛶');
  }

  function maximize(card) { // toggle: the card covers the window, or returns to its place
    const was = X.maxCard;
    if (was) {
      was.classList.remove('xp-max');
      document.body.classList.remove('xp-has-max');
      X.maxCard = null;
      fitFull(was);
      if (X.resized) { X.resized = false; drawAll(); } // the window changed meanwhile: the other plots follow it
    }
    if (!card || card === was) return;
    X.maxCard = card;
    card.classList.add('xp-max');
    document.body.classList.add('xp-has-max');
    card.scrollTop = 0;
    fitFull(card);
  }

  function fitFull(card) {
    const u = card.plot;
    if (!u) return;
    if (card === X.maxCard) {
      if (!u._small) u._small = { width: u.width, height: u.height };
      const others = [...card.children].reduce((h, c) => h + (c.contains(u.root) ? 0 : c.getBoundingClientRect().height), 0);
      const height = Math.max(240, Math.min(window.innerHeight - others - 90, Math.round(window.innerHeight * 0.85)));
      u._busy = true; u.setSize({ width: Math.max(320, card.clientWidth - 40), height }); u._busy = false;
    } else if (u._small) {
      u._busy = true; u.setSize(u._small); u._busy = false;
      u._small = null;
    }
  }

  function makePlot(target, opts, data) {
    const width = Math.max(320, target.clientWidth - 8);
    const plot = new uPlot({ width, height: 260, cursor: { drag: { x: true, y: true, uni: 20 } }, legend: { live: true },
      ...opts }, data, target);
    interactions(plot);
    plot._opts = opts;
    X.plots.push(plot);
    return plot;
  }

  // the binary plot message of the server (Explorer.plot_binary): uint32 header length, JSON header, then per plot
  // float64 times and float32 curves and band edges, each padded to 8 bytes
  async function fetchPlots(vars, t0, t1, px) {
    const r = await api(`/api/explorer/plot?${qs({ key: X.key, vars: vars.join(','), quantity: X.view.quantity,
      scenarios: X.view.scenarios.join(','), observed: X.view.observed ? 1 : 0, t0: t0 ?? '', t1: t1 ?? '', px: Math.round(px) })}`);
    const buf = await r.arrayBuffer();
    const hl = new DataView(buf).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hl)));
    let off = 8 + hl;
    const f32 = (n) => { const a = new Float32Array(buf, off, n); off += 4 * n + ((8 - (4 * n) % 8) % 8); return a; };
    return head.plots.map((p) => {
      const time = new Float64Array(buf, off, p.n); off += 8 * p.n;
      const series = {}; for (const n of p.series) series[n] = f32(p.n);
      const bands = {}; for (const n of p.bands) bands[n] = [f32(p.n), f32(p.n)];
      return { ...p, time, series, bands };
    });
  }

  const gaps = (a) => { for (let i = 0; i < a.length; i++) if (Number.isNaN(a[i])) return Array.from(a, (x) => (Number.isNaN(x) ? null : x)); return a; };

  function columns(p, logx) { // uPlot data of a plot: drop t <= 0 on a log axis, NaN as gaps, observed points joined
    let start = 0;
    if (logx) while (start < p.time.length && p.time[start] <= 0) start++;
    const cut = (a) => gaps(a.subarray(start));
    let cols = [p.time.subarray(start), ...p.series && Object.values(p.series).map(cut)];
    for (const n of Object.keys(p.bands)) cols.push(cut(p.bands[n][0]), cut(p.bands[n][1]));
    if (p.observed) {
      const ot = [], oy = [];
      p.observed.time.forEach((x, i) => { if (!(logx && x <= 0) && p.observed.fc[i] !== null) { ot.push(x); oy.push(p.observed.fc[i]); } });
      if (ot.length) cols = uPlot.join([cols.map((c) => Array.from(c)), [ot, oy]]);
    }
    return { cols, hidden: start };
  }

  // plots load as they come into view (a few screens of margin), in batches: only what is seen crosses the network
  function plotPx() {
    const w = $('#xp-plots').clientWidth || 900;
    return Math.max(240, Math.round((w > 1100 ? w / 2 : w) / 1.4)); // ~3 points per pixel column after M4
  }

  function makeCard(v) {
    const meta = X.result.meta || {};
    const regs = regulators(v);
    const holder = el('div', { class: 'xp-plot' });
    const note = el('p', { class: 'hint xp-res' }, 'loading …');
    const card = el('div', { class: 'card xp-card' },
      el('div', { class: 'xp-card-head' },
        el('div', {}, el('h3', {}, label(v), el('span', { class: 'xp-abbr', title: meta.abbr_long || '' }, meta.abbr ? ` ${meta.abbr}` : '')),
          regs ? el('div', { class: 'xp-regs' }, regs) : null),
        el('span', {}, el('button', { type: 'button', title: 'PDF, vector (CBC 2026 style)', onclick: () => saveFigure('trajectories', [v], 'pdf', card.plot) }, 'PDF'),
          ' ', fullButton(() => card))),
      holder, note, el('p', { class: 'hint xp-caption' }, meta.abbr_long || ''),
      el('p', { class: 'hint xp-caption' }, `Run ${meta.run} · ${meta.family} · model sha256 ${(meta.model_sha256 || '').slice(0, 12)} · ${(meta.created || '').replace('T', ' ')}`),
      definitionPanel(v));
    card.holder = holder; card.note = note; card.v = v;
    return card;
  }

  async function drawAll(impactToo = true) {
    const id = (X.drawId = (X.drawId || 0) + 1); // a newer call supersedes this one
    if (X.maxCard) { X.maxCard.classList.remove('xp-max'); document.body.classList.remove('xp-has-max'); X.maxCard = null; }
    for (const p of X.plots) p.destroy();
    X.plots = [];
    X.cps = {};
    if (X.io) X.io.disconnect();
    const box = $('#xp-plots');
    if (!X.key || !X.result) { box.replaceChildren(); $('#xp-cps').hidden = true; return; }
    if (X.view.changepoints) { await cpLoad(); if (id !== X.drawId) return; }
    cpSummary(id);
    if (!X.selected.length) { box.replaceChildren(el('p', { class: 'hint' }, 'Choose variables (Variables).')); }
    else {
      const cards = X.selected.map(makeCard);
      box.replaceChildren(...cards);
      let queue = [], timer = null;
      const flush = async () => {
        const batch = queue; queue = []; timer = null;
        if (!batch.length || id !== X.drawId) return;
        let plots;
        try { plots = await fetchPlots(batch.map((c) => c.v), null, null, plotPx()); } catch (e) { status(e.message, 'error'); return; }
        if (id !== X.drawId) return;
        for (const p of plots) {
          const card = batch.find((c) => c.v === p.var);
          if (card) renderCard(card, p, id);
        }
      };
      X.io = new IntersectionObserver((entries) => {
        for (const e of entries) {
          if (!e.isIntersecting || e.target._requested) continue;
          e.target._requested = true;
          queue.push(e.target);
        }
        if (queue.length && !timer) timer = setTimeout(flush, 40);
      }, { rootMargin: '600px 0px' });
      for (const c of cards) X.io.observe(c);
    }
    if (impactToo && id === X.drawId) await drawImpact(id);
  }

  function renderCard(card, p, id) {
    const logx = X.view.xscale === 'log';
    const v = p.var;
    const names = p.series;
    const { cols, hidden } = columns(p, logx);
    const series = [{}, ...Object.keys(names).map((n, k) => (n === 'baseline'
      ? { label: 'predicted', stroke: RED, dash: [6, 4], width: 1.5 }
      : scanStyle(n, k)))];
    const bands = [];
    for (const n of Object.keys(p.bands)) {
      const c = n === 'baseline' ? RED : PERTURBED[Math.max(0, Object.keys(names).indexOf(n) - 1) % PERTURBED.length];
      series.push({ label: `${n} 97.5 %`, stroke: c, width: 0, points: { show: false } },
        { label: `${n} 2.5 %`, stroke: c, width: 0, points: { show: false } });
      bands.push({ series: [series.length - 2, series.length - 1], fill: `${c}33` });
    }
    if (p.observed && cols.length > series.length) {
      series.push({ label: 'observed', stroke: OBS(), paths: () => null, points: { show: true, size: 7, fill: OBS() } });
    }
    const resNote = (q) => `${q.source === 'fine' ? 'full resolution' : 'coarse grid'} · ${q.n.toLocaleString()} of ${q.n_total.toLocaleString()} points drawn`
      + (hidden ? ' · t = 0 not shown on the log axis' : '');
    card.note.textContent = resNote(p);
    if (X.view.observed && v.startsWith('P_')) {
      card.append(el('p', { class: 'hint' }, `measured protein is total protein (unmodified + phosphorylated forms, as the fit compares it): see "${label(`Ptotal_${v.slice(2)}`)}"`));
    }
    const ally = [];
    for (const c of cols.slice(1)) for (let i = 0; i < c.length; i += Math.max(1, Math.floor(c.length / 2000))) if (c[i] !== null) ally.push(c[i]);
    const t = cols[0], full = [t[0], t[t.length - 1]];
    const refetch = async (u) => { // zoom or pan: the visible range at full detail
      const { min, max } = u.scales.x;
      const span = full[1] - full[0];
      if (Math.abs(min - full[0]) <= 1e-9 * span && Math.abs(max - full[1]) <= 1e-9 * span && !u._zoomed) return;
      u._zoomed = true;
      let q;
      try { [q] = await fetchPlots([v], min, max, u.width / 1.4); } catch (e) { return; }
      if (!q || id !== X.drawId) return;
      u._busy = true; u.setData(columns(q, logx).cols, false); u._busy = false;
      card.note.textContent = resNote(q);
    };
    let curves = null;
    if (X.view.changepoints && CP.exports) {
      curves = X.cps[v] || (X.cps[v] = cpCurves(p));
      const parts = curves.filter((c) => c.cps.length).map((c) => `${c.label}: t = ${c.cps.map((x) => fmtT(x.t)).join(', ')}`);
      card.holder.after(el('p', { class: 'hint xp-cpnote' }, parts.length ? `changepoints (min) · ${parts.join(' · ')}` : 'no changepoints'));
    }
    card.plot = makePlot(card.holder, {
      scales: { x: { time: false, ...scale(X.view.xscale, Array.from(cols[0])) }, y: scale(X.view.yscale, ally) },
      axes: axes(XLABEL(), AXIS[X.view.quantity]),
      series, bands,
      hooks: { draw: [cpDraw(curves)], setScale: [(u, key) => { if (key === 'x' && u._ready && !u._busy) { clearTimeout(u._zt); u._zt = setTimeout(() => refetch(u), 150); } }] },
    }, cols);
    card.plot._ready = true;
    card.p = p;
  }

  // --------------------------------------------------------------------------------------------- impact

  async function drawImpact(id) {
    const box = $('#xp-impact');
    const scen = X.result.scenarios.filter((x) => x !== 'baseline');
    if (!scen.length) { box.hidden = true; return; }
    box.hidden = false;
    let r;
    try {
      r = await getJSON(`/api/explorer/impact?${qs({ key: X.key, scenario: X.view.impactScenario, modality: X.view.modality })}`);
    } catch (e) { status(e.message, 'error'); return; }
    if (id !== X.drawId) return;
    const modSel = select('xp-mod', [['mrna', 'mRNA'], ['protein', 'protein']], X.view.modality,
      { onchange: (ev) => { X.view.modality = ev.target.value; drawAll(); } });
    const scenSel = select('xp-impact-scen', scen.map((n) => [n, n]), r.scenario,
      { onchange: (ev) => { X.view.impactScenario = ev.target.value; drawAll(); } });
    const deltaHolder = el('div', { class: 'xp-plot' }), scatterHolder = el('div', { class: 'xp-plot' });
    const deltaCard = el('div', { class: 'xp-card' }, el('div', { class: 'xp-card-head' }, el('h3', {}, 'Change over time (perturbed − baseline)'),
      el('span', {}, el('button', { type: 'button', onclick: () => saveFigure('delta', [], 'pdf', deltaCard.plot) }, 'PDF'), ' ', fullButton(() => deltaCard))), deltaHolder);
    const scatterCard = el('div', { class: 'xp-card' }, el('div', { class: 'xp-card-head' }, el('h3', {}, 'Impact: end-point log₂ ratio against area of |Δ|'),
      el('span', {}, el('button', { type: 'button', onclick: () => saveFigure('impact', [], 'pdf') }, 'PDF'), ' ', fullButton(() => scatterCard))), scatterHolder);
    const table = el('table', {}, el('thead', {}, el('tr', {}, ['Gene', 'log₂ ratio (end)', 'Area |Δ|'].map((h) => el('th', { scope: 'col' }, h)))),
      el('tbody', {}, r.top.map((x) => el('tr', {}, el('td', {}, x.gene),
        el('td', {}, x.log2_end === null ? '–' : x.log2_end.toFixed(3)), el('td', {}, x.area === null ? '–' : x.area.toPrecision(4))))));
    box.replaceChildren(el('h2', {}, 'Impact across proteins'),
      el('div', { class: 'xp-row' }, el('label', {}, 'Scenario ', scenSel), el('label', {}, 'Layer ', modSel)),
      el('div', { class: 'xp-grid2' }, deltaCard, scatterCard), el('h3', {}, 'Top 15 by |log₂ ratio| at the end time'), table);

    // Δ over time: the 15 largest |Δ| in colour, the rest grey
    const logx = X.view.xscale === 'log';
    const keep = r.time.map((t) => !(logx && t <= 0));
    const t = r.time.filter((_, i) => keep[i]);
    const genes = Object.keys(r.delta); // the 15 strongest; the others as one grey band (min–max)
    const series = [{}, ...genes.map((g, k) => ({ label: g, stroke: COLORS[k % COLORS.length], width: 1.6 }))];
    const cols = [t, ...genes.map((g) => r.delta[g].filter((_, i) => keep[i]))];
    const bands = [];
    if (r.envelope) {
      cols.push(r.envelope.hi.filter((_, i) => keep[i]), r.envelope.lo.filter((_, i) => keep[i]));
      series.push({ label: `other ${r.envelope.n} (max)`, stroke: `${BASE}88`, width: 0.6 },
        { label: `other ${r.envelope.n} (min)`, stroke: `${BASE}88`, width: 0.6 });
      bands.push({ series: [series.length - 2, series.length - 1], fill: `${BASE}33` });
    }
    deltaCard.plot = makePlot(deltaHolder, { scales: { x: { time: false, ...scale(X.view.xscale, t) }, y: scale(X.view.yscale, cols.slice(1).flat()) },
      axes: axes(XLABEL(), `Δ ${X.view.modality === 'mrna' ? 'mRNA' : 'protein'} vs predicted`),
      series, bands, legend: { show: false } }, cols);

    // impact scatter (x sorted for uPlot), the top 15 labelled
    const pts = r.rows.filter((x) => x.log2_end !== null && x.area !== null).sort((a, b) => a.log2_end - b.log2_end);
    const labelled = new Set(r.top.map((x) => x.gene));
    const ink = css('--pkv-ink', '#1b1f27');
    scatterCard.plot = makePlot(scatterHolder, {
      scales: { x: { time: false }, y: {} }, legend: { show: false },
      axes: axes('log₂(perturbed / baseline) at the end time', 'Area of |Δ| over time'),
      series: [{}, { label: 'genes', stroke: '#14667d', paths: () => null, points: { show: true, size: 6, fill: '#14667d' } }],
      hooks: { draw: [(u) => {
        const ctx = u.ctx;
        ctx.save(); ctx.fillStyle = ink; ctx.font = `${10 * devicePixelRatio}px DejaVu Sans, sans-serif`;
        pts.forEach((p) => {
          if (!labelled.has(p.gene)) return;
          ctx.fillText(p.gene, u.valToPos(p.log2_end, 'x', true) + 5, u.valToPos(p.area, 'y', true) - 4);
        });
        ctx.restore();
      }] } }, [pts.map((p) => p.log2_end), pts.map((p) => p.area)]);
  }

  // ------------------------------------------------------------------------------------------------- SBGN maps

  // A scenario's SBGN map (sbgn_view): drawn here as SVG, in the writer's grid layout (pan: drag, zoom: wheel; search
  // centres a node; a click marks its arcs). Glyph shapes and arc ends follow SBGN PD L1V2 and AF L1V1.
  const SVG = 'http://www.w3.org/2000/svg';
  function sv(tag, attrs = {}, ...children) {
    const e = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) e.setAttribute(k, v);
    for (const c of children.flat()) if (c !== null && c !== undefined) e.append(c instanceof Node ? c : String(c));
    return e;
  }
  const SBGN_END = { // arc class -> marker at the target end
    production: 'filled', catalysis: 'circle', stimulation: 'open', 'necessary stimulation': 'necessary',
    inhibition: 'bar', modulation: 'diamond', 'positive influence': 'open', 'negative influence': 'bar',
    'unknown influence': 'diamond', 'absolute inhibition': 'bar', 'absolute stimulation': 'open' };
  const SBGN_TONE = { inhibition: 'neg', 'negative influence': 'neg', stimulation: 'pos', 'positive influence': 'pos',
    catalysis: 'pos', 'necessary stimulation': 'pos' };

  function sbgnSave(scenario, kind) {
    download(`/api/explorer/sbgn?${qs({ key: X.key, scenario, kind })}`);
  }

  function sbgnMarkers() {
    const m = (id, path, fill, w = 10) => sv('marker', { id, viewBox: `0 0 ${w} 10`, refX: w, refY: 5, markerWidth: w,
      markerHeight: 10, orient: 'auto', markerUnits: 'userSpaceOnUse' }, sv('path', { d: path, class: fill ? 'sg-fill' : 'sg-open' }));
    return sv('defs', {},
      m('sg-filled', 'M0,0 L10,5 L0,10 z', true), m('sg-open', 'M0,0 L10,5 L0,10 z', false),
      m('sg-circle', 'M5,1 A4,4 0 1 1 5,9 A4,4 0 1 1 5,1 z', false), m('sg-bar', 'M8,0 L8,10 M7,0 L7,10', false, 8),
      m('sg-diamond', 'M0,5 L5,0 L10,5 L5,10 z', false), m('sg-necessary', 'M2,0 L2,10 M6,0 L16,5 L6,10 z', false, 16));
  }

  function sbgnGlyph(g) {
    const [x, y, w, h] = g.b;
    const r = Math.min(10, h / 3);
    let shape;
    switch (g.c) {
      case 'macromolecule': shape = sv('rect', { x, y, width: w, height: h, rx: r, ry: r }); break;
      case 'nucleic acid feature': shape = sv('path', { d: `M${x},${y} h${w} v${h - r} a${r},${r} 0 0 1 -${r},${r} h-${w - 2 * r} a${r},${r} 0 0 1 -${r},-${r} z` }); break;
      case 'process': case 'omitted process': case 'uncertain process': shape = sv('rect', { x, y, width: w, height: h }); break;
      case 'source and sink': shape = sv('g', {}, sv('circle', { cx: x + w / 2, cy: y + h / 2, r: w / 2 }),
        sv('line', { x1: x, y1: y + h, x2: x + w, y2: y })); break;
      case 'simple chemical': case 'unspecified entity': shape = sv('ellipse', { cx: x + w / 2, cy: y + h / 2, rx: w / 2, ry: h / 2 }); break;
      default: shape = sv('rect', { x, y, width: w, height: h, rx: 3, ry: 3 }); // biological activity and others
    }
    const node = sv('g', { class: `sg-g sg-${g.c.replace(/\s+/g, '-')}`, 'data-id': g.id }, shape);
    if (g.t && g.c !== 'process') {
      const t = g.t.length > 18 ? `${g.t.slice(0, 17)}…` : g.t;
      node.append(sv('text', { x: x + w / 2, y: y + h / 2, class: 'sg-label' }, t), sv('title', {}, `${g.t} (${g.c})`));
    } else if (g.t) node.append(sv('title', {}, `${g.t} (process)`));
    for (const c of g.s || []) { // state variables (stadium) and units of information (box)
      const [cx, cy, cw, ch] = c.b;
      node.append(c.c === 'state variable' ? sv('rect', { x: cx, y: cy, width: cw, height: ch, rx: ch / 2, ry: ch / 2, class: 'sg-sub' })
        : sv('rect', { x: cx, y: cy, width: cw, height: ch, class: 'sg-sub' }));
      if (c.t) node.append(sv('text', { x: cx + cw / 2, y: cy + ch / 2, class: 'sg-sublabel' }, c.t.length > 8 ? `${c.t.slice(0, 7)}…` : c.t));
    }
    return node;
  }

  async function sbgnView(scenario, kind) {
    document.getElementById('xp-sbgn')?.remove();
    const msgBox = el('div', { class: 'hint' }, 'drawing the map (the first time for a scenario takes a few seconds) …');
    const host = el('div', { class: 'xp-sbgn-canvas' }, msgBox);
    const info = el('div', { class: 'xp-sbgn-info hint' });
    const kinds = select('xp-sbgn-kind', [['pd', 'Process Description'], ['af', 'Activity Flow']], kind,
      { onchange: (e) => sbgnView(scenario, e.target.value) });
    const search = el('input', { type: 'search', placeholder: 'find a gene or kinase', 'aria-label': 'find a node' });
    const close = () => { document.getElementById('xp-sbgn')?.remove(); document.body.classList.remove('xp-has-max'); };
    const box = el('div', { id: 'xp-sbgn', class: 'xp-sbgn card', role: 'dialog', 'aria-label': 'SBGN map' },
      el('div', { class: 'xp-sbgn-bar' }, el('b', {}, `SBGN · ${scenario}`), kinds, search,
        el('button', { type: 'button', onclick: () => fit() }, 'Fit'),
        el('button', { type: 'button', onclick: () => sbgnSave(scenario, kinds.value) }, 'Save .sbgn'),
        el('button', { type: 'button', class: 'ghost', onclick: close, 'aria-label': 'close' }, '✕')),
      host, info);
    document.body.append(box); document.body.classList.add('xp-has-max');
    let v;
    try { v = await getJSON(`/api/explorer/sbgn_view?${qs({ key: X.key, scenario, kind })}`); } catch (e) {
      msgBox.replaceChildren(el('div', { class: 'msg error' }, e.message)); return;
    }
    if (!document.body.contains(box)) return;
    const byId = new Map(v.glyphs.map((g) => [g.id, g]));
    let minX = Infinity; let minY = Infinity; let maxX = -Infinity; let maxY = -Infinity;
    for (const g of v.glyphs) {
      const [x, y, w, h] = g.b; minX = Math.min(minX, x); minY = Math.min(minY, y); maxX = Math.max(maxX, x + w); maxY = Math.max(maxY, y + h);
    }
    const arcs = sv('g', { class: 'sg-arcs' }, v.arcs.map((a, i) => {
      const end = SBGN_END[a.c];
      return sv('line', { x1: a.p[0], y1: a.p[1], x2: a.p[2], y2: a.p[3], 'data-i': i, 'data-s': a.s, 'data-t': a.t,
        class: `sg-arc ${SBGN_TONE[a.c] ? `sg-${SBGN_TONE[a.c]}` : ''}`, 'marker-end': end ? `url(#sg-${end})` : null },
      sv('title', {}, a.c));
    }));
    const nodes = sv('g', {}, v.glyphs.map(sbgnGlyph));
    const world = sv('g', {}, arcs, nodes);
    const svg = sv('svg', { class: 'xp-sbgn-svg', role: 'img', 'aria-label': `${v.name} map of ${scenario}` }, sbgnMarkers(), world);
    host.replaceChildren(svg);
    let tf = { k: 1, x: 0, y: 0 };
    const apply = () => world.setAttribute('transform', `translate(${tf.x},${tf.y}) scale(${tf.k})`);
    const fit = () => {
      const r = svg.getBoundingClientRect();
      const k = Math.min(r.width / (maxX - minX + 80), r.height / (maxY - minY + 80));
      tf = { k, x: (r.width - (maxX - minX) * k) / 2 - minX * k, y: (r.height - (maxY - minY) * k) / 2 - minY * k };
      apply();
    };
    const centre = (g, k = 1.2) => {
      const r = svg.getBoundingClientRect();
      tf = { k, x: r.width / 2 - (g.b[0] + g.b[2] / 2) * k, y: r.height / 2 - (g.b[1] + g.b[3] / 2) * k };
      apply();
    };
    fit();
    svg.addEventListener('wheel', (e) => {
      e.preventDefault();
      const r = svg.getBoundingClientRect(); const px = e.clientX - r.left; const py = e.clientY - r.top;
      const f = Math.exp(-e.deltaY * 0.0015); const k = Math.max(0.01, Math.min(8, tf.k * f));
      tf = { k, x: px - (px - tf.x) * (k / tf.k), y: py - (py - tf.y) * (k / tf.k) }; apply();
    }, { passive: false });
    let drag = null;
    svg.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, tx: tf.x, ty: tf.y, moved: false }; svg.setPointerCapture(e.pointerId); });
    svg.addEventListener('pointermove', (e) => {
      if (!drag) return;
      if (Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y) > 3) drag.moved = true;
      tf.x = drag.tx + e.clientX - drag.x; tf.y = drag.ty + e.clientY - drag.y; apply();
    });
    const mark = (id) => {
      for (const n of svg.querySelectorAll('.sg-on')) n.classList.remove('sg-on');
      if (!id) { info.textContent = `${v.name}: ${v.glyphs.length.toLocaleString()} glyphs, ${v.arcs.length.toLocaleString()} arcs · ${v.notice}`; return; }
      const g = byId.get(id);
      svg.querySelector(`[data-id="${CSS.escape(id)}"]`)?.classList.add('sg-on');
      const near = new Set();
      for (const a of arcs.children) {
        if (a.dataset.s === id || a.dataset.t === id) { a.classList.add('sg-on'); near.add(a.dataset.s === id ? a.dataset.t : a.dataset.s); }
      }
      for (const n of near) svg.querySelector(`[data-id="${CSS.escape(n)}"]`)?.classList.add('sg-on');
      const names = [...near].map((n) => byId.get(n)).filter((x) => x && x.t).map((x) => x.t);
      info.textContent = `${g.t || g.id} (${g.c}): ${near.size} connected${names.length ? ` — ${[...new Set(names)].slice(0, 12).join(', ')}${names.length > 12 ? ' …' : ''}` : ''}`;
    };
    svg.addEventListener('pointerup', (e) => {
      const moved = drag && drag.moved; drag = null;
      if (moved) return;
      const g = e.target.closest('.sg-g'); mark(g ? g.dataset.id : null);
    });
    search.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter') return;
      const q = search.value.trim().toLowerCase(); if (!q) return;
      const hit = v.glyphs.find((g) => (g.t || '').toLowerCase() === q) || v.glyphs.find((g) => (g.t || '').toLowerCase().startsWith(q));
      if (hit) { centre(hit); mark(hit.id); } else info.textContent = `no node "${search.value}"`;
    });
    mark(null);
    new ResizeObserver(() => fit()).observe(host);
  }

  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (document.getElementById('xp-webapp')) { document.getElementById('xp-webapp').remove(); document.body.classList.remove('xp-has-max'); }
    else if (document.getElementById('xp-sbgn')) { document.getElementById('xp-sbgn').remove(); document.body.classList.remove('xp-has-max'); }
    else if (document.getElementById('xp-scrim') && !$('#xp-scrim').hidden) drawer(null);
    else if (X.maxCard) maximize(null);
  });
  document.addEventListener('keydown', (e) => { // Ctrl/Cmd+K: search variables (as in SBML4Humans)
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k' && document.getElementById('xp-search')
        && !document.querySelector('section[data-panel="explorer"]').hidden) {
      e.preventDefault(); drawer('vars'); document.getElementById('xp-search').focus();
    }
  });
  window.addEventListener('resize', () => {
    if (X.maxCard) { X.resized = true; fitFull(X.maxCard); return; } // the covering card follows; the rest on return
    if (X.result) clearTimeout(X.rs), X.rs = setTimeout(drawAll, 250);
  });
  window.addEventListener('pkt-layout', () => { if (X.result && !X.maxCard) clearTimeout(X.rs), X.rs = setTimeout(drawAll, 50); });
  // the theme changes: redraw, so the colours that follow it (observed points, axes) follow too
  new MutationObserver(() => { if (X.result && !$('section[data-panel="explorer"]').hidden) drawAll(false); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  // ------------------------------------------------------------------- the sbmlsim-web app of the run

  // one endpoint name per built app; the elements are defined once
  let webAppReady = false;

  function loadScript(src) {
    return new Promise((ok, bad) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = () => ok();
      s.onerror = () => bad(new Error(`cannot load ${src}`));
      document.head.appendChild(s);
    });
  }

  async function webAppFiles(id, names) {
    // the endpoint answers from memory, so the files it may ask for are fetched once, from our own origin
    const out = {};
    await Promise.all(names.map(async (name) => {
      // a bare fetch carries no header, so the session token goes in the URL (as the wasm and KaTeX loads do)
      const r = await fetch(`/api/explorer/webapp_file?${qs({ id, file: name, token: TOKEN })}`);
      if (!r.ok) return;                       // a file the bundle does not carry is simply not offered
      out[name] = new Uint8Array(await r.arrayBuffer());
    }));
    return out;
  }

  async function webApp(genes) {
    document.getElementById('xp-webapp')?.remove();
    const msg = el('div', { class: 'hint' }, 'building the app of this run (the first time takes about a minute) …');
    const host = el('div', { class: 'xp-webapp-canvas' }, msg);
    const info = el('div', { class: 'xp-webapp-info hint' });
    const close = () => { document.getElementById('xp-webapp')?.remove(); document.body.classList.remove('xp-has-max'); };
    const box = el('div', { id: 'xp-webapp', class: 'xp-sbgn card', role: 'dialog', 'aria-label': 'web app' },
      el('div', { class: 'xp-sbgn-bar' }, el('b', {}, 'Web app'),
        el('span', { class: 'hint' }, 'the model as interactive panels, simulated in this page'),
        el('button', { type: 'button', class: 'ghost', onclick: close, 'aria-label': 'close' }, '✕')),
      host, info);
    document.body.appendChild(box);
    document.body.classList.add('xp-has-max');
    try {
      const q = { ...source(), points: 300 };
      if (genes && genes.length) q.genes = genes.join(',');
      const built = await getJSON(`/api/explorer/webapp?${qs(q)}`);
      // <script src> and bare fetch send no header: every one of these URLs carries the session token
      const file = (name) => `/api/explorer/webapp_file?${qs({ id: built.id, file: name, token: TOKEN })}`;
      if (!webAppReady) {
        await loadScript(file('models/default/sbmlsim-core.js'));
        await loadScript(file('web/sbmlsim-web.iife.js'));
        webAppReady = true;
      }
      const [bundle, engine, mathlib, plot] = await Promise.all([
        fetch(file('bundle.json')).then((r) => r.text()),
        fetch(file('models/default/engine.wasm')).then((r) => r.arrayBuffer()),
        fetch(file('models/default/mathlib.wasm')).then((r) => r.arrayBuffer()),
        fetch(file('models/default/plot.wasm')).then((r) => r.arrayBuffer()),
      ]);
      // The elements wait for a renderer before they draw: without one a panel simulates and shows nothing.
      // A renderer is not the Plot alone — sbmlsim-web uses it as `r.attachFigure(figure, r.plot, spec)` and checks
      // that its boxStats and histogram are functions — so it is this object of four pieces of sbmlsim-core.
      const drawer = await window.sbmlsimCore.loadPlot(new Uint8Array(plot));
      window.sbmlsimWeb.registerRenderer({
        plot: drawer,
        attachFigure: window.sbmlsimCore.attachFigure,
        boxStats: window.sbmlsimCore.boxStats,
        histogram: window.sbmlsimCore.histogram,
      });
      const files = await webAppFiles(built.id,
        ['models/default/model.wasm', 'models/default/model.json', 'models/default/model.xml']);
      const endpoint = window.sbmlsimCore.createInlineEndpoint({
        bundle, files, engine: new Uint8Array(engine), mathlib: new Uint8Array(mathlib),
      });
      // the registered name carries the 'local:' prefix itself, and the element names the very same string
      const name = `local:phoskintime-${built.id}`;
      window.sbmlsimWeb.registerEndpoint(name, endpoint);
      const app = document.createElement('sbmlsim-app');
      app.setAttribute('endpoint', name);
      app.setAttribute('model', 'model');
      host.replaceChildren(app);
      const web = built.web || {};
      info.textContent = `${built.pages} pages, ${built.panels} panels · ${(built.bytes / 1e6).toFixed(1)} MB`
        + ` · ${built.contract}${web.version ? ` · sbmlsim-web ${web.version}` : ''}`
        + ' · drawn and simulated in this page, nothing is sent anywhere';
    } catch (err) {
      msg.textContent = `the web app could not be built: ${err.message}`;
      msg.classList.add('warning');
    }
  }

  window.explorer = { show };
})();
