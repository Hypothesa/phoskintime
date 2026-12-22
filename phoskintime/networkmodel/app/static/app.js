// PhosKinTime app: the Experiment Explorer and the web app of one finished run. Plain JavaScript, no build step (as
// TFOpt's and KinOpt's apps). Every request carries the session token.
//
// The run comes from the command line (phoskintime app RUN_FOLDER | RUN.pkt.zip) or from a run bundle dropped on
// the page. Without one the page says how to open one, and lists the commands that do what the app does not
// (set up, validate and run a project, results and bundle, analyses, experiments).
'use strict';

const TOKEN = new URLSearchParams(location.search).get('token') || '';

// what the Explorer works on: { run: {run, path} } or { bundle: {bundle, run, family, draws, file} }, or null
const state = { source: null };

const $ = (sel, root = document) => root.querySelector(sel);

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}

async function api(path, { method = 'GET', raw = null } = {}) {
  const r = await fetch(path, { method, headers: { 'X-PhosKinTime-Token': TOKEN }, body: raw });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

const qs = (o) => Object.entries(o).map(([k, v]) => `${k}=${encodeURIComponent(v ?? '')}`).join('&');

function msg(target, kind, text) {
  $(target).replaceChildren(text ? el('div', { class: `msg ${kind}`, role: kind === 'error' ? 'alert' : 'status' }, text) : '');
}

// ------------------------------------------------------------------------------------------------- views

function show() {
  const open = state.source !== null;
  $('section[data-panel="open"]').hidden = open;
  $('section[data-panel="explorer"]').hidden = !open;
  const s = state.source;
  $('#source-chip').replaceChildren(!s ? '' : s.bundle
    ? el('span', { class: 'badge', title: `run bundle ${s.bundle.file}` }, `bundle: ${s.bundle.run}`)
    : el('span', { class: 'badge', title: s.run.path }, `run: ${s.run.run}`));
  if (!open) return;
  // explorer.js reads { run } or { bundle: { bundle } }
  window.explorer?.show(s.bundle ? { bundle: s.bundle } : { run: s.run.run });
}

// ------------------------------------------------------------------------------------- run bundle (Explorer)

// A run bundle (.pkt.zip, phoskintime bundle create --zip) dropped anywhere on the page, or chosen with "choose a
// file", opens in the Explorer: the server checks it against its contract and unpacks what the Explorer reads.
async function openBundle(file) {
  const where = state.source ? '#xp-bundle-msg' : '#open-msg';
  if (!file || !/\.zip$/i.test(file.name)) {
    msg(where, 'error', `${file ? file.name : 'the file'}: a run bundle is a .zip file (phoskintime bundle create --zip)`);
    return;
  }
  msg(where, 'ok', `opening ${file.name} …`);
  document.body.classList.add('busy');
  try {
    const b = await api(`/api/explorer/bundle?${qs({ filename: file.name })}`, { method: 'POST', raw: file });
    state.source = { bundle: b };
    msg(where, '', '');
    show();
  } catch (e) { msg(where, 'error', `${file.name}: ${e.message}`); } finally { document.body.classList.remove('busy'); }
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
  for (const id of ['#bundle-file', '#bundle-file-2']) {
    $(id).addEventListener('change', (e) => { openBundle(e.target.files[0]); e.target.value = ''; });
  }
}

// ------------------------------------------------------------------------------------------------- init

async function init() {
  const saved = localStorage.getItem('phoskintime-theme');
  if (saved) document.documentElement.dataset.theme = saved;
  $('#theme').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('phoskintime-theme', next);
  });
  bundleDrop();
  try {
    state.source = (await api('/api/state')).source || null;
  } catch (e) { msg('#open-msg', 'error', e.message); }
  show();
}

document.addEventListener('DOMContentLoaded', init);
