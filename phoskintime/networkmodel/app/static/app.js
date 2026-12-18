// PhosKinTime app: plain JavaScript, no build step (as TFOpt's and KinOpt's apps). Every request carries the
// session token.
'use strict';

const TOKEN = new URLSearchParams(location.search).get('token') || '';
const STEPS = ['project', 'setup', 'validation', 'run', 'results', 'explorer'];
const LABELS = {
  default_model: 'Phosphorylation model', fit_engine: 'Fitting method', n_starts: 'Number of fits', cores: 'CPU cores',
  seed: 'Random seed', profile_likelihood: 'Check parameter identifiability', tf_data_drive_measurement: 'Data that drives TFs without sites',
  observation_model: 'How model and data are compared', fit_tolerance: 'Fit precision', tf_kinase_input: 'TFs that are kinases',
  tf_orphan_policy: 'TFs without sites', data_drive_fallback: 'TFs without the chosen data', weight_smoothing_kin: 'Kinase-weight smoothing',
  weight_smoothing_tf: 'TF-weight smoothing', weight_smoothing_signed: 'Smoothing of negative weights', weight_smoothing_estimate: 'Fit the smoothing',
  missing_alpha_policy: 'Links without a weight', ck_prior_centre: 'Kinase activity starting point', tf_sign_source: 'TF sign (activating/repressing)',
  tf_sign_policy_missing: 'Links without a sign', kinopt_alpha_source: 'KinOpt weights used', kinopt_ensemble_tol: 'KinOpt ensemble window',
  kinopt_ensemble_member: 'KinOpt solution', noise_sigma: 'Noise level', noise_delta_protein: 'Protein noise', noise_delta_mrna: 'mRNA noise',
  noise_delta_phospho: 'Phosphosite noise', profile_walk: 'Profile stepping', profile_restarts: 'Restarts per profile step',
  n_eff_rule: 'Independent data points', observable_reference: 'Fold change relative to', sigma_prior_sd: 'Noise freedom',
};
const TABLES = [['parameters', 'Parameters and labels'], ['multistart', 'Multistart'], ['missing', 'Not in this run']];

const state = { step: 'project', meta: null, project: null, info: null, settings: {}, run: null, runState: null,
  bundle: null, results: null, table: 'parameters', timer: null, analysis: null, analysisTimer: null };

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}

async function api(path, { method = 'GET', body = null, raw = null } = {}) {
  const headers = { 'X-PhosKinTime-Token': TOKEN };
  let payload = null;
  if (raw !== null) payload = raw;
  else if (body !== null) { headers['Content-Type'] = 'application/json'; payload = JSON.stringify(body); }
  const r = await fetch(path, { method, headers, body: payload });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

const qs = (o) => Object.entries(o).map(([k, v]) => `${k}=${encodeURIComponent(v ?? '')}`).join('&');

function msg(target, kind, text) {
  $(target).replaceChildren(text ? el('div', { class: `msg ${kind}`, role: kind === 'error' ? 'alert' : 'status' }, text) : '');
}

function fmt(v) {
  if (v === null || v === undefined) return '–';
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return String(v);
    const a = Math.abs(v);
    return a !== 0 && (a < 1e-3 || a >= 1e6) ? v.toExponential(4) : v.toPrecision(6).replace(/\.?0+$/, '');
  }
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  return String(v);
}

function table(columns, rows, total) {
  const head = el('tr', {}, columns.map((c) => el('th', { scope: 'col' }, c)));
  const body = rows.map((r) => el('tr', {}, r.map((v) => el('td', {
    class: v === null ? 'null' : typeof v === 'number' ? 'num' : '' }, fmt(v)))));
  const more = total !== undefined && total > rows.length ? el('p', { class: 'hint' }, `first ${rows.length} of ${total} rows`) : '';
  return el('div', {}, el('div', { class: 'tbl-wrap' }, el('table', { class: 'data' }, el('thead', {}, head),
    el('tbody', {}, body))), more);
}

function stats(target, pairs) {
  $(target).replaceChildren(...pairs.map(([k, v, why]) => el('div', { class: Array.isArray(v) ? 'stat wide' : 'stat' },
    el('div', { class: 'k' }, k, why ? info(why) : ''),
    el('div', { class: 'v' }, Array.isArray(v) ? el('ul', {}, v.map((x) => el('li', {}, x))) : typeof v === 'string' ? v : fmt(v)))));
}

// an ⓘ next to a label: its explanation shows on hover or focus, and stays open after a click
function info(text) {
  if (!text) return '';
  const pop = el('span', { class: 'info-pop', role: 'tooltip' }, text);
  const b = el('button', { type: 'button', class: 'info', 'aria-label': 'explanation' }, 'i');
  const wrap = el('span', { class: 'info-wrap' }, b, pop);
  b.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); wrap.classList.toggle('open'); });
  return wrap;
}
document.addEventListener('click', (e) => { for (const w of $$('.info-wrap.open')) if (!w.contains(e.target)) w.classList.remove('open'); });

function badge(s) { return el('span', { class: `badge ${String(s || 'unknown').replace(/ /g, '-')}` }, s || 'unknown'); }

// ------------------------------------------------------------------------------------------------ steps

function reachable(step) {
  switch (step) {
    case 'project': return true;
    case 'setup': case 'validation': case 'run': case 'results': return state.project !== null;
    case 'explorer': return state.bundle !== null || (state.project !== null && state.run !== null);
    default: return false;
  }
}

function go(step) {
  if (!reachable(step)) return;
  state.step = step;
  for (const s of $$('[data-panel]')) s.hidden = s.dataset.panel !== step;
  renderSteps();
  if (step === 'project') loadProjects();
  if (step === 'setup') loadProject();
  if (step === 'run') pollRun();
  if (step === 'results') loadRuns();
  if (step === 'explorer') window.explorer?.show(state);
}

function renderSteps() {
  for (const b of $$('#steps button')) {
    const s = b.dataset.step;
    b.disabled = !reachable(s);
    b.classList.toggle('current', s === state.step);
    if (s === state.step) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
  }
  $('#project-chip').replaceChildren(state.project ? el('span', { class: 'badge running' }, state.project) : '',
    state.bundle ? el('span', { class: 'badge', title: `run bundle ${state.bundle.file}` }, `bundle: ${state.bundle.run}`) : '');
}

// ------------------------------------------------------------------------------------- run bundle (Explorer)

// A run bundle (.pkt.zip, phoskintime bundle create --zip) dropped anywhere on the page, or chosen in step 6, opens in
// the Explorer: the server checks it against its contract and unpacks what the Explorer reads; no project is needed.
async function openBundle(file) {
  const fail = (text) => { // shown in step 6, or as an alert when the bundle was dropped on another step
    if (state.step === 'explorer') msg('#xp-bundle-msg', 'error', text); else window.alert(text);
  };
  if (!file || !/\.zip$/i.test(file.name)) {
    fail(`${file ? file.name : 'the file'}: a run bundle is a .zip file (phoskintime bundle create --zip)`);
    return;
  }
  if (state.step === 'explorer') msg('#xp-bundle-msg', 'ok', `opening ${file.name} …`);
  document.body.classList.add('busy');
  try {
    const b = await api(`/api/explorer/bundle?${qs({ filename: file.name })}`, { method: 'POST', raw: file });
    state.bundle = b;
    msg('#xp-bundle-msg', '', '');
    go('explorer');
  } catch (e) { fail(`${file.name}: ${e.message}`); } finally { document.body.classList.remove('busy'); }
}

function bundleDrop() {
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
  window.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault(); // a file dropped on the page is not opened by the browser in place of the app
    const zip = [...(e.dataTransfer.items || [])].some((i) => i.kind === 'file');
    e.dataTransfer.dropEffect = zip ? 'copy' : 'none';
    document.body.classList.add('dropping');
  });
  window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('dropping'); });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    document.body.classList.remove('dropping');
    if (e.target.closest && e.target.closest('input[type=file]')) return; // a file input takes its own drop
    const file = [...e.dataTransfer.files].find((f) => /\.zip$/i.test(f.name)) || e.dataTransfer.files[0];
    openBundle(file);
  });
  $('#bundle-file').addEventListener('change', (e) => { openBundle(e.target.files[0]); e.target.value = ''; });
}

// ---------------------------------------------------------------------------------------------- project

async function loadProjects() {
  try {
    const s = await api('/api/state');
    state.meta = s;
    $('#workspace').textContent = s.workspace;
    $('#no-projects').hidden = s.projects.length > 0;
    $('#projects').replaceChildren(...s.projects.map((p) => el('button', {
      type: 'button', class: p.project === state.project ? 'current' : '', onclick: () => choose(p.project) },
    el('span', {}, p.project), el('span', { class: 'hint' }, `${p.runs} run${p.runs === 1 ? '' : 's'}`))));
  } catch (e) { msg('#project-msg', 'error', e.message); }
}

function choose(project) {
  state.project = project;
  state.bundle = null;
  state.info = null; state.run = null; state.runState = null; state.results = null;
  msg('#project-msg', '', '');
  go('setup');
}

async function create(example) {
  const name = $('#new-name').value.trim();
  try {
    await api('/api/project', { method: 'POST', body: { project: name, example } });
    choose(name);
  } catch (e) { msg('#project-msg', 'error', e.message); }
}

// ---------------------------------------------------------------------------------------- inputs/settings

async function loadProject() {
  try {
    const info = await api(`/api/project?${qs({ project: state.project })}`);
    applyProject(info);
    const c = await api(`/api/config?${qs({ project: state.project })}`);
    $('#config-text').textContent = c.text;
  } catch (e) { msg('#setup-msg', 'error', e.message); }
}

function applyProject(info) {
  state.info = info;
  state.settings = structuredClone(info.settings);
  renderInputs();
  renderSettings();
}

function renderInputs() {
  const cards = Object.entries(state.info.inputs).map(([role, i]) => {
    const file = el('input', { type: 'file', accept: i.suffix, class: 'file', id: `file-${role}` });
    file.addEventListener('change', () => upload(role, file));
    const status = i.path ? (i.exists ? el('span', { class: 'badge ok' }, 'uploaded') : el('span', { class: 'badge error' }, 'file missing'))
      : el('span', { class: `badge ${i.required ? 'error' : 'neutral'}` }, i.required ? 'required' : 'optional');
    const remove = !i.required && i.path ? el('button', { type: 'button', class: 'ghost', onclick: () => setInput(role, '') }, 'Remove') : '';
    return el('div', { class: `input-card ${i.exists ? 'done' : ''}` },
      el('div', { class: 'head' }, el('strong', {}, i.title || role), info(i.info), status),
      el('p', { class: 'hint' }, i.short || i.label),
      el('div', { class: 'file-line' }, i.file ? el('span', { class: 'file-name', title: i.file }, i.file) : el('span', { class: 'hint' }, `no file (${i.suffix})`)),
      el('div', { class: 'ctl' }, el('label', { class: 'button-like', for: `file-${role}` }, i.file ? 'Replace …' : 'Upload …'), file, remove));
  });
  $('#inputs').replaceChildren(...cards);
}

async function upload(role, input) {
  const file = input.files[0];
  if (!file) return;
  msg('#setup-msg', '', `uploading ${file.name} …`);
  try {
    const info = await api(`/api/upload?${qs({ project: state.project, role, filename: file.name })}`, { method: 'POST', raw: file });
    applyProject(info);
    msg('#setup-msg', 'ok', `${role}: ${file.name} stored in the project's data/ folder.`);
    loadConfigText();
  } catch (e) { msg('#setup-msg', 'error', `${role}: ${e.message}`); }
}

async function setInput(role, path) {
  try {
    const info = await api('/api/project/input', { method: 'POST', body: { project: state.project, role, path } });
    applyProject(info);
    msg('#setup-msg', 'ok', path ? `${role} set to ${path}.` : `${role} cleared.`);
    loadConfigText();
  } catch (e) { msg('#setup-msg', 'error', `${role}: ${e.message}`); }
}

async function loadConfigText() {
  try { $('#config-text').textContent = (await api(`/api/config?${qs({ project: state.project })}`)).text; } catch (e) { /* shown elsewhere */ }
}

function field(spec) {
  const name = spec.key;
  const value = state.settings[name];
  let input;
  if (spec.kind === 'choice') {
    input = el('select', { name }, spec.choices.map((c) => el('option', { value: c, selected: c === value }, c)));
  } else if (spec.kind === 'bool') {
    input = el('select', { name }, el('option', { value: 'true', selected: value === true }, 'yes'),
      el('option', { value: 'false', selected: value !== true }, 'no'));
  } else {
    input = el('input', { name, type: 'number', value, step: spec.kind === 'int' ? '1' : 'any',
      min: spec.low ?? null, max: spec.high ?? null });
  }
  input.addEventListener('change', () => {
    const raw = input.value;
    if (spec.kind === 'bool') state.settings[name] = raw === 'true';
    else if (spec.kind === 'int' || spec.kind === 'float') state.settings[name] = Number(raw);
    else state.settings[name] = raw;
  });
  return el('div', { class: 'setting' },
    el('label', { for: `set-${name}` }, LABELS[name] || name.replace(/_/g, ' '), info(spec.info)),
    Object.assign(input, { id: `set-${name}` }), el('span', { class: 'hint' }, spec.help || ''));
}

function renderSettings() {
  const schema = state.meta.schema;
  $('#basic').replaceChildren(...schema.filter((s) => s.main).map(field));
  $('#advanced').replaceChildren(...schema.filter((s) => !s.main).map(field));
}

function changedSettings() {
  const out = {};
  for (const [k, v] of Object.entries(state.settings)) {
    if (JSON.stringify(v) !== JSON.stringify(state.info.settings[k])) out[k] = v;
  }
  return out;
}

async function save() {
  const settings = changedSettings();
  if (!Object.keys(settings).length) { msg('#setup-msg', 'ok', 'Nothing changed.'); return; }
  try {
    const info = await api('/api/settings', { method: 'POST', body: { project: state.project, settings } });
    applyProject(info);
    msg('#setup-msg', 'ok', `Saved: ${Object.keys(settings).map((k) => LABELS[k] || k).join(', ')}.`);
    loadConfigText();
  } catch (e) { msg('#setup-msg', 'error', e.message); }
}

// ------------------------------------------------------------------------------------------- validation

async function validate() {
  msg('#validation-msg', '', '');
  for (const id of ['#errors-card', '#warnings-card', '#counts-card']) $(id).hidden = true;
  $('#validate').disabled = true;
  $('#validate-busy').textContent = 'checking …';
  try {
    const r = await api('/api/validate', { method: 'POST', body: { project: state.project } });
    $('#errors').replaceChildren(...r.errors.map((x) => el('li', {}, x)));
    $('#errors-card').hidden = !r.errors.length;
    $('#warnings').replaceChildren(...r.warnings.map((x) => el('li', {}, x)));
    $('#warnings-card').hidden = !r.warnings.length;
    const counts = Object.entries(r.counts || {});
    const flat = (v) => (v && typeof v === 'object' ? Object.entries(v).map(([a, b]) => `${a.replace(/_/g, ' ')}: ${b && typeof b === 'object' ? JSON.stringify(b) : b}`).join(' · ') : v);
    $('#counts').replaceChildren(table(['What', 'Count'], counts.map(([k, v]) => [k.replace(/_/g, ' '), flat(v)])));
    $('#counts-card').hidden = !counts.length;
    if (r.ok) msg('#validation-msg', 'ok', 'Everything needed for a run is in place.' + (r.warnings.length ? ' Have a look at the notes below.' : ''));
    else msg('#validation-msg', 'error', 'Some problems need fixing first (listed below): change the files or settings in step 2 and check again.');
  } catch (e) { msg('#validation-msg', 'error', e.message); }
  $('#validate').disabled = false;
  $('#validate-busy').textContent = '';
}

// -------------------------------------------------------------------------------------------------- run

async function start() {
  msg('#run-msg', '', '');
  try {
    const s = await api('/api/run', { method: 'POST', body: { project: state.project, name: $('#run-name').value.trim() } });
    state.run = s.run;
    state.bundle = null;
    state.results = null;
    showRun(s);
    pollRun();
  } catch (e) { msg('#run-msg', 'error', e.message); }
}

function showRun(s) {
  state.runState = s.state;
  $('#run-state').replaceWith(Object.assign(badge(s.state), { id: 'run-state' }));
  $('#run-chip').replaceChildren(badge(`${s.run}: ${s.state}`));
  $('#run-chip').firstChild.className = `badge ${s.state}`;
  const when = (x) => (x ? x.replace('T', ' ').slice(0, 16) : '');
  $('#run-text').textContent = `${s.run}` + (s.started ? ` · started ${when(s.started)}` : '') +
    (s.finished ? ` · ended ${when(s.finished)}` : '') + (s.state === 'failed' && s.exit_code !== null ? ` · exit code ${s.exit_code}` : '');
  state.runStarted = s.started ? new Date(s.started) : null;
  state.runEnded = s.finished ? new Date(s.finished) : null;
  tickElapsed();
  flowLog($('#log'), s.log || [], s.state !== 'running');
  $('#stop').disabled = s.state !== 'running';
  $('#start').disabled = s.state === 'running';
  $('#to-results').disabled = s.state !== 'finished';
  if (s.state === 'failed') msg('#run-msg', 'error', 'The run stopped with an error: the last lines of the progress below say why.');
  else if (s.state === 'stopped') msg('#run-msg', 'warning', 'The run was stopped.');
  else if (s.state === 'finished') msg('#run-msg', 'ok', 'The run finished: see its results in step 5.');
  else msg('#run-msg', '', '');
}

// elapsed time of the shown run, updated every second while it runs
function tickElapsed() {
  clearTimeout(state.elapsedTimer);
  if (!state.runStarted) { $('#run-elapsed').textContent = ''; return; }
  const sec = Math.max(0, Math.round(((state.runEnded || new Date()) - state.runStarted) / 1000));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), x = sec % 60;
  $('#run-elapsed').textContent = ` · ${h ? `${h} h ` : ''}${m} min ${x} s`;
  if (!state.runEnded) state.elapsedTimer = setTimeout(tickElapsed, 1000);
}

// a log that flows: new lines are added at a steady pace (the backlog is shown within about a second),
// and the view follows the end unless the reader scrolled up
function flowLog(box, lines, finished) {
  const f = box._flow || (box._flow = { shown: [], queue: [], timer: null });
  const last = f.shown.length ? f.shown[f.shown.length - 1] : null;
  let start = 0;
  if (last !== null) {
    const k = lines.lastIndexOf(last);
    start = k >= 0 ? k + 1 : 0;
    if (k < 0) { f.shown = []; box.textContent = ''; }
  }
  const fresh = lines.slice(start).filter((x) => !f.queue.includes(x));
  if (!f.shown.length && fresh.length > 60) { // first view: the earlier part at once, the last lines flowing
    f.shown = fresh.slice(0, -20); box.textContent = f.shown.join('\n'); fresh.splice(0, fresh.length - 20);
  }
  f.queue.push(...fresh);
  const step = () => {
    if (!f.queue.length) { f.timer = null; return; }
    const n = finished ? f.queue.length : Math.max(1, Math.ceil(f.queue.length / 15));
    const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 8;
    const add = f.queue.splice(0, n);
    f.shown.push(...add);
    if (f.shown.length > 2000) f.shown.splice(0, f.shown.length - 2000);
    box.textContent = f.shown.join('\n');
    if (atEnd) box.scrollTop = box.scrollHeight;
    f.timer = setTimeout(step, 70);
  };
  if (!f.timer) step();
}

async function pollRun() {
  clearTimeout(state.timer);
  if (!state.run && state.project) {  // a run started earlier (page reloaded): show it while it runs
    try {
      const r = await api(`/api/runs?${qs({ project: state.project })}`);
      const running = r.runs.find((x) => x.state === 'running');
      if (running) state.run = running.run;
    } catch (e) { /* shown below */ }
  }
  if (!state.run || state.step !== 'run') return;
  try {
    const s = await api(`/api/job?${qs({ project: state.project, run: state.run, lines: 400 })}`);
    showRun(s);
    if (s.state === 'running') state.timer = setTimeout(pollRun, 1000);
  } catch (e) {
    msg('#run-msg', 'error', e.message);
    state.timer = setTimeout(pollRun, 4000);
  }
}

async function stopRun() {
  $('#stop').disabled = true;
  try { showRun(await api('/api/stop', { method: 'POST', body: { project: state.project, run: state.run } })); } catch (e) { msg('#run-msg', 'error', e.message); }
}

// ---------------------------------------------------------------------------------------------- results

async function loadRuns() {
  try {
    const r = await api(`/api/runs?${qs({ project: state.project })}`);
    $('#no-runs').hidden = r.runs.length > 0;
    $('#runs').replaceChildren(...r.runs.map((x) => el('button', {
      type: 'button', class: x.run === state.run ? 'current' : '', onclick: () => { state.run = x.run; state.bundle = null; state.results = null; loadRuns(); } },
    el('span', {}, x.run), el('span', {}, badge(x.state), ' ', el('span', { class: 'hint' },
      x.objective === null ? '' : `objective ${fmt(x.objective)}`, x.bundle ? ' · bundle' : '')))));
    if (state.run && r.runs.some((x) => x.run === state.run)) loadResults();
    else $('#results-body').hidden = true;
    renderSteps();
  } catch (e) { msg('#results-msg', 'error', e.message); }
}

async function loadResults() {
  msg('#results-msg', '', '');
  if (!state.results || state.results.run !== state.run) {
    try {
      state.results = await api(`/api/results?${qs({ project: state.project, run: state.run })}`);
    } catch (e) {
      $('#results-body').hidden = true;
      msg('#results-msg', 'warning', e.message);
      return;
    }
  }
  const r = state.results;
  $('#results-body').hidden = false;
  const s = r.summary;
  const labels = Object.entries(s.labels || {}).map(([k, v]) => `${v} × ${k}`);
  stats('#summary', [
    ['Best fit (objective)', s.objective, 'How far the best fit is from the data: lower is better. Compare it only between runs of the same data and settings.'],
    ['Fits started', s.starts, 'How many times the fit was started from different values.'],
    ['Fits that converged', s.converged, 'Fits the optimiser finished properly. Many failures can mean the model is hard to fit; the best of the converged ones is kept.'],
    ['Nearly converged', s.near_converged, 'Fits that stopped just short of a clean finish.'],
    ['Fits accepted', s.accepted, 'Converged fits that passed the checks and were considered for the best fit.'],
    ['Phosphorylation model', s.model], ['Fitting method', s.fit_engine], ['Model–data comparison', s.observation_model],
    ['Parameters', labels.length ? labels : '–', 'How many parameters the data determine (two-sided), only bound from one side, or leave free. Without the identifiability check they are "not assessed".'],
  ]);
  renderBundle(r.bundle);
  $('#tabs').replaceChildren(...TABLES.filter(([n]) => r.tables[n]).map(([n, label]) => el('button', {
    type: 'button', role: 'tab', 'aria-selected': n === state.table ? 'true' : 'false',
    onclick: () => { state.table = n; loadResults(); } }, label)));
  const t = r.tables[state.table];
  $('#table').replaceChildren(t ? table(t.columns, t.rows, t.total) : '');
  renderAnalyses(r.analyses);
  watchAnalyses();
}

function renderBundle(name) {
  const dl = $('#download');
  if (name) {
    dl.href = `/api/bundle?${qs({ project: state.project, run: state.run, token: TOKEN })}`;
    dl.textContent = `Download ${name}`;
    dl.hidden = false;
  } else dl.hidden = true;
}

async function makeBundle() {
  $('#make-bundle').disabled = true;
  msg('#bundle-msg', '', 'writing and checking the bundle …');
  try {
    const b = await api('/api/bundle', { method: 'POST', body: { project: state.project, run: state.run } });
    renderBundle(b.bundle);
    const extra = [...b.errors, ...b.warnings].join('; ');
    msg('#bundle-msg', b.ok ? 'ok' : 'error', `${b.bundle} (${b.bytes.toLocaleString()} bytes): check ${b.ok ? 'passed' : 'FAILED'}${extra ? ` — ${extra}` : ''}.`);
    if (state.results) state.results.bundle = b.bundle;
  } catch (e) { msg('#bundle-msg', 'error', e.message); }
  $('#make-bundle').disabled = false;
}

function renderAnalyses(list) {
  const cli = state.meta.cli_only_analyses || [];
  $('#cli-only').textContent = cli.length ? `Also available on the command line (they work on the input files, not on a run): ${cli.join(', ')}.` : '';
  $('#analyses').replaceChildren(...list.map((a) => el('div', { class: `analysis-card ${a.state}` },
    el('div', { class: 'head' }, el('strong', {}, a.title || a.name), info(`Results go to ${a.writes} in the run folder.`), badge(a.state)),
    el('p', {}, a.description),
    el('p', { class: 'hint' }, a.why),
    el('p', { class: 'hint' }, a.duration ? `Takes ${a.duration}.` : '',
      a.available ? '' : ` Not available for this run: it needs ${a.needs.join(', ')}.`),
    el('div', { class: 'row' },
      el('button', { type: 'button', class: 'primary', disabled: !a.available || ['running', 'queued'].includes(a.state), onclick: () => startAnalysis(a.name) },
        a.state === 'finished' ? 'Run again' : 'Run'),
      el('button', { type: 'button', class: 'ghost', disabled: a.state === 'not started', onclick: () => showAnalysis(a.name) }, 'Progress'),
      ['running', 'queued'].includes(a.state) ? el('button', { type: 'button', class: 'ghost', onclick: () => stopAnalysisNamed(a.name) }, a.state === 'queued' ? 'Cancel' : 'Stop') : ''))));
}

// while an analysis runs or waits, its state is refreshed every few seconds
async function watchAnalyses() {
  clearTimeout(state.watchTimer);
  if (!state.results || state.step !== 'results') return;
  const busy = state.results.analyses.filter((a) => ['running', 'queued'].includes(a.state));
  if (!busy.length) return;
  let changed = false;
  for (const a of busy) {
    try {
      const s = await api(`/api/job?${qs({ project: state.project, run: state.run, name: a.name, lines: 0 })}`);
      if (s.state !== a.state) { a.state = s.state; changed = true; }
    } catch (e) { /* next round */ }
  }
  if (changed) renderAnalyses(state.results.analyses);
  state.watchTimer = setTimeout(watchAnalyses, 3000);
}

async function stopAnalysisNamed(name) {
  try { await api('/api/stop', { method: 'POST', body: { project: state.project, run: state.run, name } }); } catch (e) { msg('#results-msg', 'error', e.message); }
  const a = state.results.analyses.find((x) => x.name === name);
  if (a) { try { a.state = (await api(`/api/job?${qs({ project: state.project, run: state.run, name, lines: 0 })}`)).state; } catch (e) { /* shown next round */ } }
  renderAnalyses(state.results.analyses);
  if (state.analysis === name) showAnalysis(name);
}

async function startAnalysis(name) {
  try {
    const s = await api('/api/analysis', { method: 'POST', body: { project: state.project, run: state.run, name } });
    const a = state.results.analyses.find((x) => x.name === name);
    if (a) a.state = s.state;
    renderAnalyses(state.results.analyses);
    if (s.state === 'queued') msg('#results-msg', 'ok', `${a ? a.title : name} waits: it starts when the analysis before it has finished.`);
    else showAnalysis(name);
    watchAnalyses();
  } catch (e) { msg('#results-msg', 'error', `${name}: ${e.message}`); }
}

async function showAnalysis(name) {
  clearTimeout(state.analysisTimer);
  state.analysis = name;
  try {
    const s = await api(`/api/job?${qs({ project: state.project, run: state.run, name, lines: 300 })}`);
    $('#analysis-log-title').hidden = false;
    const a = state.results && state.results.analyses.find((x) => x.name === name);
    $('#analysis-log-title').replaceChildren(`Progress: ${a ? a.title : name} `, badge(s.state));
    $('#analysis-log').hidden = false;
    const box = $('#analysis-log');
    if (box._for !== name) { box._flow = null; box.textContent = ''; box._for = name; }
    flowLog(box, s.log || [], s.state !== 'running');
    $('#analysis-ctl').hidden = s.state !== 'running';
    if (s.state === 'running' || s.state === 'queued') state.analysisTimer = setTimeout(() => showAnalysis(name), 1500);
    else if (state.results) {
      const a = state.results.analyses.find((x) => x.name === name);
      if (a && a.state !== s.state) { a.state = s.state; renderAnalyses(state.results.analyses); }
    }
  } catch (e) { msg('#results-msg', 'error', e.message); }
}

async function stopAnalysis() {
  try {
    await api('/api/stop', { method: 'POST', body: { project: state.project, run: state.run, name: state.analysis } });
  } catch (e) { msg('#results-msg', 'error', e.message); }
  showAnalysis(state.analysis);
}

// ------------------------------------------------------------------------------------------------- init

async function init() {
  // the steps bar (1–6): hidden or shown with ☰, remembered; the Explorer fits its plots to the new width
  const shell = document.querySelector('.shell'), sideBtn = $('#side-toggle');
  const setSide = (hidden) => {
    shell.classList.toggle('side-hidden', hidden);
    sideBtn.setAttribute('aria-expanded', String(!hidden));
    sideBtn.title = hidden ? 'Show the steps (1–6)' : 'Hide the steps (1–6)';
    sideBtn.setAttribute('aria-label', hidden ? 'Show the steps' : 'Hide the steps');
  };
  setSide(localStorage.getItem('phoskintime-side') === 'hidden');
  sideBtn.addEventListener('click', () => {
    const hidden = !shell.classList.contains('side-hidden');
    setSide(hidden);
    localStorage.setItem('phoskintime-side', hidden ? 'hidden' : 'shown');
    window.dispatchEvent(new Event('pkt-layout'));
  });
  const saved = localStorage.getItem('phoskintime-theme');
  if (saved) document.documentElement.dataset.theme = saved;
  $('#theme').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('phoskintime-theme', next);
  });
  for (const b of $$('#steps button')) b.addEventListener('click', () => go(b.dataset.step));
  bundleDrop();
  for (const b of $$('[data-goto]')) b.addEventListener('click', () => go(b.dataset.goto));
  $('#new-example').addEventListener('click', () => create(true));
  $('#new-own').addEventListener('click', () => create(false));
  $('#save').addEventListener('click', save);
  $('#revert').addEventListener('click', () => { if (state.info) applyProject(state.info); });
  $('#validate').addEventListener('click', validate);
  $('#start').addEventListener('click', start);
  $('#stop').addEventListener('click', stopRun);
  $('#to-results').addEventListener('click', () => go('results'));
  $('#make-bundle').addEventListener('click', makeBundle);
  $('#analysis-stop').addEventListener('click', stopAnalysis);
  await loadProjects();
  if (state.meta) $('#vis-link').href = state.meta.vis_url;
  go('project');
}

document.addEventListener('DOMContentLoaded', init);
