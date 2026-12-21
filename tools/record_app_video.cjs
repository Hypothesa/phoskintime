// Record the app video (docs/assets/video/phoskintime-app.{webm,mp4}): the Experiment Explorer and the web app of a
// finished run, on the synthetic example only (invented curves, so neither the fit nor any prediction means anything).
// Maintainer tool, modelled on KinOpt's tools/record_app_video.cjs.
//
// Needs Node with Playwright and its Chromium, ffmpeg, and the pixi default environment. From the repository root,
// with W a new, empty work folder that holds a finished run of the synthetic example and its run bundle
// ($W/example-run/ and $W/example-run.pkt.zip, from `phoskintime example` and a run of it; the e2e tests' helper
// tests.synthetic_network.run_networkmodel writes the same run):
//   pixi run phoskintime app --workspace $W/phoskintime-app --no-browser --port 0 > $W/app.log   # keep it running
//   PLAYWRIGHT=/path/to/node_modules/playwright node tools/record_app_video.cjs "<URL printed by the app>" $W
//   (stop the app)
//   PLAYWRIGHT=/path/to/node_modules/playwright node tools/video_terminal.cjs $W/pages.json $W
//   python3 tools/video_assemble.py $W
// This script records the app ($W/seg-app.webm, with the waits to cut in $W/marks.json) and writes $W/pages.json: the
// title card, the app's start on the console (its real output, $W/app.log, the token replaced by "…") and the closing
// card, which tools/video_terminal.cjs draws. tools/video_assemble.py cuts the waits and joins the segments.
//
// The captions are drawn by this script, not by the app. No local path is shown: the work folder, the repository and
// the home folder are replaced in every text of the page. The session token is never shown (the address bar is not
// recorded, and the console output has it replaced). The drag of the bundle from the desktop is drawn by this script;
// the dragover and drop events it then dispatches carry the bundle file, as the browser's own do.
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || 'playwright');
const [url, workDir] = process.argv.slice(2);
if (!url || !workDir) { console.error('usage: node tools/record_app_video.cjs <app URL> <work folder>'); process.exit(2); }
const W = 1280, H = 720;
const work = path.resolve(workDir);
const bundleFile = path.join(work, 'example-run.pkt.zip');
const hidden = [[path.join(work, 'phoskintime-app'), '~/phoskintime-app'], [work, '~/phoskintime-demo'],
  [path.resolve(__dirname, '..'), '~/phoskintime'], [require('os').homedir(), '~']];
const hide = (s) => hidden.reduce((t, [real, name]) => t.split(real).join(name), s);

function pages() { // the title card, the app's start on the console, the closing card (tools/video_terminal.cjs)
  const log = fs.existsSync(path.join(work, 'app.log')) ? fs.readFileSync(path.join(work, 'app.log'), 'utf8') : '';
  const output = hide(log).replace(/token=[A-Za-z0-9_-]+/g, 'token=…').trim();
  if (/token=(?!…)/.test(output)) throw new Error('the token would be shown');
  return { pages: [
    { segment: 'intro', type: 'card', seconds: 7, title: 'The PhosKinTime app',
      lines: ['The Experiment Explorer and the web app of a finished network-model run, in the browser.',
        'Everything else (set up, check, run, bundle, analyses) is the command line.',
        'Synthetic example only: the curves are invented, so no fit or prediction here means anything.'] },
    { segment: 'intro', type: 'terminal', title: 'Starting the app', commands: [
      { cmd: 'pixi run phoskintime app --workspace ~/phoskintime-app --no-browser --port 0', output, seconds: 1,
        hold: 6, clear: true,
        caption: 'Without a run the page says how to open one; phoskintime app RUN_FOLDER or RUN.pkt.zip opens it at once' }] },
    { segment: 'outro', type: 'card', seconds: 7, title: 'One run, two views',
      lines: ['phoskintime app RUN_FOLDER  ·  phoskintime app RUN.pkt.zip  ·  or drop a bundle on the page',
        'The app reads the run and writes nothing into it.',
        'Documentation: The PhosKinTime app, The interactive web app of a run, Command line.'] },
  ] };
}

(async () => {
  if (!fs.existsSync(bundleFile)) throw new Error(`no run bundle ${bundleFile}`);
  const spec = JSON.stringify(pages(), null, 1);
  for (const bad of [require('os').homedir(), work, '/tmp/']) {
    if (spec.includes(bad)) throw new Error(`a private path would be shown: ${bad}`);
  }
  fs.writeFileSync(path.join(work, 'pages.json'), spec);
  const browser = await chromium.launch({ slowMo: 60, args: ['--lang=en-US'],
    env: { ...process.env, LANG: 'en_US.UTF-8', LANGUAGE: 'en_US', LC_ALL: 'en_US.UTF-8' } });
  const raw = path.join(work, 'raw-app');
  fs.rmSync(raw, { recursive: true, force: true });
  const context = await browser.newContext({ viewport: { width: W, height: H }, locale: 'en-US', colorScheme: 'light',
    acceptDownloads: true, recordVideo: { dir: raw, size: { width: W, height: H } } });
  const page = await context.newPage();
  page.on('pageerror', (e) => console.error('page error:', e.message));
  const t0 = Date.now();
  // Show no local path: replace the work folder, the repository and the home folder in every text of the page, also
  // where a long path is wrapped over several lines.
  await page.addInitScript((pairs) => {
    const rules = pairs.map(([real, name]) => [new RegExp([...real]
      .map((c) => c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('\\n?'), 'g'), name]);
    const clean = (s) => rules.reduce((t, [re, name]) => t.replace(re, name), s);
    const fix = () => {
      const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      for (let n = walk.nextNode(); n; n = walk.nextNode()) {
        const t = clean(n.textContent); if (t !== n.textContent) n.textContent = t;
      }
    };
    document.addEventListener('DOMContentLoaded', () => {
      fix(); new MutationObserver(fix).observe(document.body, { childList: true, subtree: true, characterData: true });
    });
  }, hidden);
  const now = () => (Date.now() - t0) / 1000;
  const marks = { start: 0, cuts: [] };
  const wait = (ms) => page.waitForTimeout(ms);
  // Wait for something long and mark the middle of the wait to be cut out.
  const cut = async (until, keepStart = 1.5, keepEnd = 1) => {
    const a = now() + keepStart;
    await until();
    const b = now() - keepEnd;
    if (b - a > 1) marks.cuts.push([a, b]);
    await wait(300);
  };
  // Caption bar drawn by this recording script (not part of the app).
  const caption = async (text, ms = 3500) => {
    await page.evaluate((t) => {
      let el = document.getElementById('__caption');
      if (!el) {
        el = document.createElement('div'); el.id = '__caption';
        Object.assign(el.style, { position: 'fixed', left: '50%', bottom: '18px', transform: 'translateX(-50%)',
          width: 'max-content', maxWidth: '1100px', background: 'rgba(27,31,39,0.93)', color: '#fff',
          padding: '10px 18px', borderRadius: '8px', font: '500 17px system-ui, sans-serif', zIndex: 99999,
          textAlign: 'center', boxShadow: '0 6px 24px rgba(0,0,0,0.3)', pointerEvents: 'none' });
        document.body.appendChild(el);
      }
      el.textContent = t;
    }, text);
    await wait(ms);
  };
  const scrollTo = (sel, block = 'start') => page.evaluate(([s, b]) => document.querySelector(s)
    .scrollIntoView({ block: b, behavior: 'smooth' }), [sel, block]).then(() => wait(900));
  const enabled = (sel) => page.waitForFunction((s) => !document.querySelector(s).disabled, sel, { timeout: 600000 });
  // Start, and wait (cut) until the simulation has finished and its plots are drawn
  const simulate = async () => {
    await enabled('#xp-run');
    await page.click('#xp-run');
    // disabled while it runs (a result already in memory comes back at once)
    await page.waitForFunction(() => document.querySelector('#xp-run').disabled, null, { timeout: 3000 }).catch(() => {});
    await cut(() => page.waitForFunction(() => !document.querySelector('#xp-run').disabled
      && document.querySelectorAll('#xp-plots .uplot canvas').length > 0, null, { timeout: 900000 }), 2, 0.5);
  };
  // a link the page clicks (the web app) is recorded instead of opening a window the recording would not show
  const captureLinks = () => page.evaluate(() => {
    window.__links = [];
    const click = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function () {
      if (this.getAttribute('target') === '_blank') window.__links.push(this.getAttribute('href'));
      else click.call(this);
    };
  });

  await page.goto(url);
  await page.waitForSelector('section[data-panel="open"] table.cli tbody tr');
  await wait(500);
  marks.start = now();
  await caption('The app without a run: how to open one, and the commands for everything else', 4500);
  await scrollTo('#cli-card', 'center');
  await caption('Set up, check and run a project, the bundle, the analyses: commands, not panels', 3500);
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'smooth' }));
  await wait(600);

  // ---- the run bundle, dragged from the desktop and dropped on the page
  await caption('A run bundle (phoskintime bundle create RUN_FOLDER --zip) is dragged onto the page …', 2500);
  const b64 = fs.readFileSync(bundleFile).toString('base64');
  await page.evaluate(async ([data, name]) => {
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const chip = document.createElement('div');
    chip.textContent = name;
    Object.assign(chip.style, { position: 'fixed', left: '70px', top: '560px', zIndex: 99998, padding: '14px 18px',
      background: '#fff', border: '1px solid #9aa3b2', borderRadius: '6px', font: '600 15px system-ui, sans-serif',
      color: '#1b1f27', boxShadow: '0 8px 24px rgba(0,0,0,0.25)', transition: 'transform 1.8s ease-in-out',
      pointerEvents: 'none' });
    document.body.appendChild(chip);
    await sleep(400);
    chip.style.transform = 'translate(460px, -300px) rotate(-3deg)';
    await sleep(1900);
    const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    const dt = new DataTransfer();
    dt.items.add(new File([bytes], name, { type: 'application/zip' }));
    const target = document.querySelector('section[data-panel="open"] h1');
    target.dispatchEvent(new DragEvent('dragover', { bubbles: true, cancelable: true, dataTransfer: dt }));
    await sleep(1800);
    chip.remove();
    target.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
  }, [b64, path.basename(bundleFile)]);
  await cut(() => page.waitForSelector('#xp-preset', { timeout: 300000 }), 1, 0.5);
  await caption('… and opens in the Experiment Explorer: the bundle is checked against its contract and unpacked', 4500);
  await captureLinks();

  // ---- an experiment: the time course with uncertain drives after the data
  await caption('Select: one panel with the experiment and the variables to plot', 3000);
  await page.selectOption('#xp-preset', 'timecourse');
  await caption('Presets: the time course, kinase inhibition or knockout, dose response, pulse, knockdown, D5', 3500);
  await page.selectOption('#xp-after', 'gp');
  await page.fill('#xp-draws', '50');
  await page.fill('#xp-tend', '2880');
  await page.press('#xp-tend', 'Tab');
  await caption('Two days, past the data (16 h): after it each drive is uncertain, a Gaussian process with a band', 4500);
  await page.click('#xp-vars-btn');
  await page.fill('#xp-search', 'gene:B');
  await wait(700);
  await caption('Variables: any state or rule of the model, with search (Ctrl+K)', 3000);
  await page.click('#xp-picker button:text-is("Select listed")');
  await wait(800);
  await caption('Every variable of gene B: mRNA, protein, its phosphosite, total protein, drives', 3000);
  await simulate();
  await caption('Simulated with sbmlsim: the line follows the mean, the band 2.5–97.5 % of 50 continuations', 4500);
  await scrollTo('#xp-cps');
  await caption('Changepoints: where each curve changes its level, found in the page by cpdust.wasm', 4500);
  await scrollTo('#xp-plots');
  await page.click('#xp-toolbar label:has-text("observed") input');
  await wait(1200);
  await caption('observed: the run\'s measured fold changes on their curves', 3500);
  await page.evaluate(() => window.scrollBy({ top: 420, behavior: 'smooth' }));
  await wait(1500);

  // ---- a formula, a plot covering the window
  const def = page.locator('#xp-plots .xp-card details.xp-def').first();
  await def.locator('summary').scrollIntoViewIfNeeded();
  await def.locator('summary').click();
  const typeset = await page.waitForSelector('#xp-plots .xp-card details.xp-def[open] .katex', { timeout: 240000 })
    .then(() => true, () => false);
  await caption(typeset ? 'A variable\'s definition, typeset in LaTeX (SBML2LaTeX, KaTeX); each symbol adds its plot'
    : 'A variable\'s definition, with its symbols linked: each adds its plot', 4500);
  await page.locator('#xp-plots .xp-card .xp-full').first().click();
  await caption('⛶: a plot covers the window, with its data and view; Esc returns', 3500);
  await page.keyboard.press('Escape');
  await wait(800);

  // ---- the SBGN map and saving
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'smooth' }));
  await wait(700);
  await page.click('#xp-toolbar details.xp-menu summary');
  await caption('Save: the data (CSV, Parquet, NumPy), the SBML of each scenario, SBGN maps, PDF figures', 4000);
  await page.click('#xp-toolbar details.xp-menu button:text-is("View")');
  await page.waitForSelector('#xp-sbgn .sg-g', { timeout: 120000 });
  await caption('The scenario\'s SBGN Process Description map, drawn in the page', 3000);
  await page.fill('#xp-sbgn input[type=search]', 'K1');
  await page.press('#xp-sbgn input[type=search]', 'Enter');
  await caption('Find a node, see its arcs and neighbours; Save .sbgn writes the file', 3500);
  await page.keyboard.press('Escape');
  await page.click('#xp-toolbar details.xp-menu summary'); // the Save menu closes
  await wait(600);
  const pdf = page.waitForEvent('download');
  await page.locator('#xp-plots .xp-card .xp-card-head button:text-is("PDF")').first().click();
  await (await pdf).path();
  await caption('A PDF figure of a plot, with the page\'s view and the changepoints', 3000);

  // ---- a knockout and its impact
  await page.click('#xp-select');
  await page.click('#xp-tab-exp');
  await page.selectOption('#xp-preset', 'knockout');
  await page.selectOption('#xp-target', 'K1');
  await page.selectOption('#xp-after', 'hold');
  await caption('Knockout of the kinase K1, against the fitted model', 3000);
  await simulate();
  await caption('The knockout (coloured) against the prediction (red, dashed)', 3500);
  await scrollTo('#xp-impact');
  await caption('Impact across proteins: the change of every gene over time, and at the end', 4500);
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'smooth' }));
  await wait(700);

  // ---- the web app
  await page.click('#xp-webapp-open');
  await caption('Web app ↗: the run as an interactive sbmlsim-web app, in a window of its own', 3500);
  const href = await page.evaluate(() => window.__links[window.__links.length - 1]);
  if (!href || !href.startsWith('/webapp?')) throw new Error(`no web app link: ${href}`);
  await page.goto(new URL(href, url).toString());
  await caption('The model is compiled to WebAssembly and simulated in this page (the first time takes a while)', 2500);
  await cut(() => page.waitForFunction(() => [...document.querySelectorAll('sbmlsim-panel')].some(
    (p) => p.shadowRoot && p.shadowRoot.querySelectorAll('svg path, canvas').length), null, { timeout: 900000 }), 2, 0.5);
  await wait(1500);
  await caption('A page per gene: mRNA, total protein and phosphosites, with the run\'s observed points', 4500);
  await page.mouse.wheel(0, 500);
  await wait(1500);
  await caption('Synthetic example: invented curves, so this fit itself means nothing', 3500);
  const video = page.video();
  await context.close();
  fs.renameSync(await video.path(), path.join(work, 'seg-app.webm'));
  fs.rmSync(raw, { recursive: true, force: true });
  await browser.close();
  fs.writeFileSync(path.join(work, 'marks.json'), JSON.stringify(marks, null, 2));
  console.log(JSON.stringify(marks));
})().catch((e) => { console.error(e); process.exit(1); });
