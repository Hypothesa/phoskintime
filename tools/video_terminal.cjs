// Record the title cards and the console card of the video tutorial from the pages.json written by
// tools/record_app_video.cjs (the app's real console output): a local HTML page that looks like a terminal, drawn and
// recorded with Playwright. Maintainer tool; see tools/record_app_video.cjs for the whole recipe.
//
//   PLAYWRIGHT=/path/to/node_modules/playwright node tools/video_terminal.cjs <work>/pages.json <work>
// writes <work>/seg-<segment>.webm for every segment of pages.json.
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || 'playwright');
const [specFile, outDir] = process.argv.slice(2);
const W = 1280, H = 720;

const HTML = `<!DOCTYPE html><html><head><meta charset="utf-8"><style>
  html,body{margin:0;height:100%;background:#12151b;color:#e6e9ef;font-family:system-ui,sans-serif;overflow:hidden}
  #bar{position:fixed;top:0;left:0;right:0;height:34px;background:#222733;display:flex;align-items:center;gap:8px;
    padding:0 14px;font-size:14px;color:#b8bfcc}
  #bar i{width:11px;height:11px;border-radius:50%;background:#3d4556;display:inline-block}
  #body{position:fixed;top:34px;left:0;right:0;bottom:92px;overflow:hidden;padding:10px 16px}
  pre{margin:0;font:13.5px/1.38 'DejaVu Sans Mono',Menlo,Consolas,monospace;white-space:pre-wrap;word-break:break-all}
  .prompt{color:#8fe0a9}.cmd{color:#fff;font-weight:bold}.wait{color:#9aa3b2;font-style:italic}
  .c90{color:#8a93a3}.c91{color:#ff8f8f}.c92{color:#8fe0a9}.c93{color:#ffdd8a}.c94{color:#9ec1ff}
  .c95{color:#e3a6ff}.c96{color:#8fe3e8}.b{font-weight:bold}
  .kw{color:#c7a6ff}.str{color:#a8e0a0}.com{color:#8a93a3}
  #caption{position:fixed;left:50%;bottom:30px;transform:translateX(-50%);max-width:1100px;width:max-content;
    background:#e6e9ef;color:#12151b;padding:9px 18px;border-radius:8px;font:500 17px system-ui,sans-serif;
    text-align:center}
  #note{position:fixed;left:0;right:0;bottom:6px;text-align:center;font-size:12px;color:#8a93a3}
  #card{position:fixed;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;
    background:#1b1a33;text-align:center;padding:0 80px}
  #card h1{font-size:42px;margin:0 0 28px}#card p{font-size:21px;color:#d6d4f5;margin:7px;white-space:pre-wrap}
  img{display:block;margin:46px auto 0;max-width:1220px;max-height:500px;border-radius:6px}
  [hidden]{display:none!important}
</style></head><body><div id="bar"><i></i><i></i><i></i><span id="title"></span></div><div id="body"></div>
<div id="caption" hidden></div><div id="note"></div><div id="card" hidden></div></body></html>`;

const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
function ansi(s) {
  let open = 0;
  const html = esc(s).replace(/\x1b\[([0-9;]*)m/g, (_, codes) => codes.split(';').map((c) => {
    if (c === '' || c === '0') { const close = '</span>'.repeat(open); open = 0; return close; }
    if (c === '1') { open++; return '<span class="b">'; }
    if (/^(3|9)[0-7]$/.test(c)) { open++; return `<span class="c9${c[1]}">`; }
    return '';
  }).join('')).replace(/\x1b\[[0-?]*[ -\/]*[@-~]/g, '');
  return html + '</span>'.repeat(open);
}
function python(src) {
  return src.split('\n').map((line) => esc(line).replace(
    /("""[^]*?"""|"[^"]*"|'[^']*')|(#.*$)|\b(from|import|def|if|for|in|True|False|as)\b/g,
    (m, str, com, kw) => str ? `<span class="str">${str}</span>` : com ? `<span class="com">${com}</span>`
      : `<span class="kw">${kw}</span>`)).join('\n');
}

(async () => {
  const { pages } = JSON.parse(fs.readFileSync(specFile, 'utf8'));
  const browser = await chromium.launch();
  for (const segment of [...new Set(pages.map((p) => p.segment))]) {
    const tmp = path.join(outDir, `raw-${segment}`);
    fs.rmSync(tmp, { recursive: true, force: true });
    const context = await browser.newContext({ viewport: { width: W, height: H },
      recordVideo: { dir: tmp, size: { width: W, height: H } } });
    const page = await context.newPage();
    await page.setContent(HTML);
    const wait = (s) => page.waitForTimeout(s * 1000);
    const set = (o) => page.evaluate((v) => {
      const $ = (i) => document.getElementById(i);
      if ('title' in v) $('title').textContent = v.title;
      if ('caption' in v) { $('caption').textContent = v.caption; $('caption').hidden = !v.caption; }
      if ('note' in v) $('note').textContent = v.note;
      if ('card' in v) { $('card').innerHTML = v.card; $('card').hidden = !v.card; }
      if ('body' in v) { $('body').innerHTML = v.body; $('body').scrollTop = 0; }
    }, o);
    for (const p of pages.filter((q) => q.segment === segment)) {
      if (p.type === 'card') {
        await set({ card: `<h1>${esc(p.title)}</h1>` + p.lines.map((l) => `<p>${esc(l)}</p>`).join(''), caption: '' });
        await wait(p.seconds);
      } else if (p.type === 'code') {
        await set({ card: '', title: p.title, caption: p.caption, note: 'the script as it is in the repository',
          body: `<pre>${python(p.text)}</pre>` });
        await wait(5);
        const steps = Math.round((p.seconds - 9) * 25);
        for (let i = 1; i <= steps; i++) {
          await page.evaluate((f) => { const b = document.getElementById('body');
            b.scrollTop = f * (b.scrollHeight - b.clientHeight); }, i / steps);
          await page.waitForTimeout(40);
        }
        await wait(4);
      } else if (p.type === 'image') {
        const data = fs.readFileSync(p.src).toString('base64');
        await set({ card: '', title: p.title, caption: p.caption, note: 'synthetic example: invented curves, not data',
          body: `<img src="data:image/png;base64,${data}">` });
        await wait(p.seconds);
      } else {
        await set({ card: '', title: `${p.title} — synthetic example (invented curves)`, body: '<pre id="t"></pre>',
          note: 'real output of the commands shown; home paths shortened to ~, long log stretches left out, waits cut' });
        for (const c of p.commands) {
          await set({ caption: c.caption });
          await page.evaluate((clear) => { const t = document.getElementById('t'); if (clear) t.innerHTML = '';
            const line = document.createElement('span');
            line.innerHTML = '<span class="prompt">~/phoskintime$ </span><span class="cmd" id="now"></span>\n';
            t.appendChild(line); }, c.clear);
          const typing = Math.min(1.6, c.cmd.length * 0.018);
          const n = Math.max(1, Math.round(typing / 0.04));
          for (let i = 1; i <= n; i++) {
            await page.evaluate((s) => { document.getElementById('now').textContent = s;
              const b = document.getElementById('body'); b.scrollTop = b.scrollHeight; },
            c.cmd.slice(0, Math.ceil(c.cmd.length * i / n)));
            await page.waitForTimeout(40);
          }
          await wait(0.4);
          if (c.seconds > 3) {
            await page.evaluate((s) => { const w = document.createElement('span'); w.className = 'wait'; w.id = 'w';
              w.textContent = `(running: ${s} s, cut)\n`; document.getElementById('t').appendChild(w);
              const b = document.getElementById('body'); b.scrollTop = b.scrollHeight; }, Math.round(c.seconds));
            await wait(1.2);
          }
          const lines = c.output.split('\n').map(ansi);
          const chunk = Math.max(1, Math.ceil(lines.length / 20));
          await page.evaluate(() => { document.getElementById('now').removeAttribute('id');
            const w = document.getElementById('w'); if (w) w.remove(); });
          for (let i = 0; i < lines.length; i += chunk) {
            await page.evaluate((h) => { const s = document.createElement('span'); s.innerHTML = h;
              document.getElementById('t').appendChild(s);
              const b = document.getElementById('body'); b.scrollTop = b.scrollHeight; },
            lines.slice(i, i + chunk).join('\n') + '\n');
            await page.waitForTimeout(60);
          }
          await wait(c.hold);
        }
      }
    }
    const video = page.video();
    await context.close();
    fs.renameSync(await video.path(), path.join(outDir, `seg-${segment}.webm`));
    fs.rmSync(tmp, { recursive: true, force: true });
    console.log('recorded', segment);
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
