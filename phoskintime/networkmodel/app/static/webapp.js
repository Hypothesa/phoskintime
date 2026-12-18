/* The sbmlsim-web app of a run, in a window of its own.

   This is the browser glue the Explorer used to run inside a dialog: it asks the app to export the run as a static
   sbmlsim-web bundle, hands sbmlsim-core the bundle from memory as an in-page endpoint, registers the renderer and
   mounts <sbmlsim-app>. Nothing is fetched from the network -- every URL below is this app's own origin -- and
   nothing is sent anywhere: the simulations run in this page, in Web Workers sbmlsim-core builds itself.

   Why a page and not a dialog: sbmlsim-web lays its shell out from the width it is given (its own documentation:
   every length is px, the panel grid goes to two columns above about 976px), so the app wants the window.

   Four things here are load-bearing and each cost a debugging session:
     - every URL carries the session token in the query. A <script src> and a bare fetch() send no header.
     - the endpoint name carries the `local:` prefix itself, and the element names the very same string.
     - a renderer is not the Plot alone. sbmlsim-web calls `r.attachFigure(figure, r.plot, spec)` and checks that
       boxStats and histogram are functions, so it is the object of four pieces below. Registered wrongly, a panel
       simulates and draws nothing, silently.
     - the CSP must allow inline styles (`style-src 'unsafe-inline'`): sbmlsim-web installs its component CSS as
       <style> in each shadow root and writes every curve's paint as a style= attribute. Refused, the whole app
       mounts, simulates, and paints nothing. */
(() => {
  const P = new URLSearchParams(location.search);
  const TOKEN = P.get('token') || '';
  const qs = (o) => Object.entries(o).map(([k, v]) => `${k}=${encodeURIComponent(v ?? '')}`).join('&');
  const $ = (s) => document.querySelector(s);
  const msg = $('#msg');
  const host = $('#host');

  // the theme the app window was opened with, and the same toggle as the main page (one origin, one key)
  const saved = localStorage.getItem('phoskintime-theme');
  if (saved) document.documentElement.dataset.theme = saved;
  $('#theme').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('phoskintime-theme', next);
  });

  // what run to build: whatever the Explorer put in the query (a project run, or an opened bundle)
  const source = () => {
    const out = {};
    for (const k of ['project', 'run', 'bundle', 'points', 'genes']) {
      const v = P.get(k);
      if (v !== null && v !== '') out[k] = v;
    }
    return out;
  };

  function loadScript(src) {
    return new Promise((ok, bad) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = () => ok();
      s.onerror = () => bad(new Error(`cannot load ${src}`));
      document.head.appendChild(s);
    });
  }

  async function files(id, names) {
    // the endpoint answers from memory, so the files it may ask for are fetched once, from our own origin
    const out = {};
    await Promise.all(names.map(async (name) => {
      const r = await fetch(`/api/explorer/webapp_file?${qs({ id, file: name, token: TOKEN })}`);
      if (!r.ok) return;                       // a file the bundle does not carry is simply not offered
      out[name] = new Uint8Array(await r.arrayBuffer());
    }));
    return out;
  }

  async function mount() {
    const r = await fetch(`/api/explorer/webapp?${qs({ ...source(), token: TOKEN })}`);
    if (!r.ok) throw new Error((await r.text()).slice(0, 300) || `the export failed (${r.status})`);
    const built = await r.json();
    const file = (name) => `/api/explorer/webapp_file?${qs({ id: built.id, file: name, token: TOKEN })}`;

    await loadScript(file('models/default/sbmlsim-core.js'));
    await loadScript(file('web/sbmlsim-web.iife.js'));

    const [bundle, engine, mathlib, plot] = await Promise.all([
      fetch(file('bundle.json')).then((x) => x.text()),
      fetch(file('models/default/engine.wasm')).then((x) => x.arrayBuffer()),
      fetch(file('models/default/mathlib.wasm')).then((x) => x.arrayBuffer()),
      fetch(file('models/default/plot.wasm')).then((x) => x.arrayBuffer()),
    ]);

    const drawer = await window.sbmlsimCore.loadPlot(new Uint8Array(plot));
    window.sbmlsimWeb.registerRenderer({
      plot: drawer,
      attachFigure: window.sbmlsimCore.attachFigure,
      boxStats: window.sbmlsimCore.boxStats,
      histogram: window.sbmlsimCore.histogram,
    });

    // One compiled model per structural variant the export carries, each under the path the bundle names for it:
    // the endpoint answers from memory, so every one of them has to be here before a reader switches to it.
    const dirs = ['models/default'];
    for (const entry of Object.values(JSON.parse(bundle).models || {})) {
      const dir = String((entry || {}).compiled || '').replace(/\/+$/, '');
      if (dir && !dirs.includes(dir)) dirs.push(dir);
    }

    const endpoint = window.sbmlsimCore.createInlineEndpoint({
      bundle,
      files: await files(built.id,
        dirs.flatMap((d) => [`${d}/model.wasm`, `${d}/model.json`, `${d}/model.xml`])),
      engine: new Uint8Array(engine),
      mathlib: new Uint8Array(mathlib),
    });
    const name = `local:phoskintime-${built.id}`;
    window.sbmlsimWeb.registerEndpoint(name, endpoint);

    // The page is composed from <sbmlsim-panel> elements rather than <sbmlsim-app>: only a panel element hands out
    // the curves it drew (drawn()), which the parameter table reads. The panels themselves, with their chrome and
    // controls, are still sbmlsim-web's -- see static/webapp-shell.js.
    const MODEL = 'model';
    const BASE = 'https://phoskintime.invalid';   // the inline endpoint matches on the path, not the host
    const ask = async (path) => {
      const r = await endpoint(`${BASE}${path}`);
      if (!r.ok) throw new Error(`${path} (${r.status})`);
      return r.json();
    };
    const declaration = await ask(`/api/models/${MODEL}/app`);
    const seen = new Map();
    // the declaration of a panel in the variant shown: the labels and units of the model being simulated
    const panelOf = (id, variant) => {
      const key = `${variant || ''} ${id}`;
      if (!seen.has(key)) {
        seen.set(key, ask(`/api/models/${MODEL}/panels/${encodeURIComponent(id)}`
          + (variant ? `?variant=${encodeURIComponent(variant)}` : '')));
      }
      return seen.get(key);
    };
    msg.remove();
    // Export: the built directory, zipped. It is already the portable copy -- every path in it relative, no
    // token anywhere, the solver WebAssembly -- so the download simulates exactly as this page does, with no
    // Python and no server of ours. A browser will not run WebAssembly or a worker over file://, so the README
    // inside says to serve the folder (`python -m http.server`).
    const onExport = () => {
      const a = document.createElement('a');
      a.href = `/api/explorer/webapp_archive?${qs({ id: built.id, token: TOKEN })}`;
      a.download = '';
      a.style.display = 'none';
      document.body.append(a);
      a.click();
      a.remove();
    };
    window.pktShell.mount({ endpoint: name, model: MODEL, app: declaration, panelOf, host, onExport });

    document.title = `${built.run || 'web app'} — PhosKinTime`;
    $('#title').textContent = built.run || 'Web app';
    const web = built.web || {};
    $('#note').textContent = `${built.pages} pages, ${built.panels} panels`
      + ` · ${(built.bytes / 1e6).toFixed(1)} MB · ${built.contract}`
      + `${web.version ? ` · sbmlsim-web ${web.version}` : ''}`
      + ' · drawn and simulated in this page, nothing is sent anywhere';
  }

  mount().catch((err) => {
    msg.textContent = `the web app could not be built: ${err.message}`;
    msg.classList.add('warning');
  });
})();
