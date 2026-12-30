// Paints p5.brush programs in headless Chromium, offline. A long-lived worker: one JSON job a line in, one JSON answer a line out.
//   in   {"id": ..., "code": "...", "out": "/abs/file.png"}
//   out  {"id", "ok", "why", "infra", "secs"}     infra: OUR failure (browser died), to be left out, never scored 0
// The same program always gives the same picture: Math.random is seeded from the program before the libraries load.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path'), readline = require('readline'), crypto = require('crypto');
const LANES = +(process.env.LANES || 4), LIMIT = +(process.env.LIMIT_S || 60) * 1000, SIZE = 512;
const lib = f => fs.readFileSync(path.join(__dirname, 'lib', f), 'utf8').replace(/<\/script/g, '<\\/script');
const P5 = lib('p5.min.js'), BRUSH = lib('p5.brush.js');
const ARGS = ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--disable-dev-shm-usage'];

function page_of(code) {
  const seed = parseInt(crypto.createHash('sha1').update(code).digest('hex').slice(0, 8), 16);
  return `<body style="margin:0"><script>
  window.__done = false; window.__why = null;
  (function () { var a = ${seed}; Math.random = function () { a = (a + 0x6D2B79F5) | 0; var t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; })();
  window.addEventListener('error', function (e) { window.__why = window.__why || String(e.message || e.error); });
  </script><script>${P5}</script><script>${BRUSH}</script>
  <script>window.brush.noLoop = function () {};</script>
  <script>${code.replace(/<\/script/g, '<\\/script')}</script>
  <script>(function () {
    var paint = window.setup, frame = window.draw; window.draw = undefined;
    if (typeof paint !== 'function') { window.__why = window.__why || 'no setup() function'; window.__done = true; return; }
    window.setup = function () {
      try { paint(); if (typeof frame === 'function') frame(); noLoop(); brush.reBlend(); brush.reDraw(); }
      catch (e) { window.__why = window.__why || String((e && e.message) || e); }
      requestAnimationFrame(function () { requestAnimationFrame(function () { window.__done = true; }); });
    };
  })();</script></body>`;
}

async function once(lane, job) {
  let ctx;
  try {
    if (!lane.browser || !lane.browser.isConnected()) lane.browser = await chromium.launch({ args: ARGS });
    ctx = await lane.browser.newContext({ viewport: { width: SIZE, height: SIZE }, deviceScaleFactor: 1, offline: true });
    const page = await ctx.newPage();
    const work = (async () => {
      await page.setContent(page_of(job.code), { timeout: LIMIT });
      await page.waitForFunction('window.__done === true', null, { timeout: LIMIT });
      return page.evaluate(`(() => { const c = document.querySelector('canvas'); return { why: window.__why, w: c && c.width, h: c && c.height, png: c && c.toDataURL('image/png') }; })()`);
    })();
    work.catch(() => {});
    let timer;  // a program stuck in an endless loop blocks the page itself, so the clock runs out here
    const got = await Promise.race([work, new Promise((_, no) => { timer = setTimeout(() => no(new Error('Timeout')), LIMIT + 2000); })]).finally(() => clearTimeout(timer));
    if (got.why) return { ok: false, why: got.why.slice(0, 200) };
    if (!got.png) return { ok: false, why: 'no canvas' };
    if (got.w !== SIZE || got.h !== SIZE) return { ok: false, why: `canvas is ${got.w} x ${got.h}` };
    fs.writeFileSync(job.out, Buffer.from(got.png.split(',')[1], 'base64'));
    return { ok: true };
  } catch (e) {
    const m = String(e.message || e).split('\n')[0].slice(0, 160), slow = /Timeout/.test(m);
    if (slow) { const b = lane.browser; lane.browser = null; try { b.process && b.process(); } catch {} Promise.race([b && b.close(), new Promise(r => setTimeout(r, 3000))]).catch(() => {}); }
    return { ok: false, slow, infra: !slow, why: slow ? 'too slow' : 'renderer: ' + m };
  } finally { if (ctx && lane.browser) await Promise.race([ctx.close(), new Promise(r => setTimeout(r, 3000))]).catch(() => {}); }
}

const queue = [], waiting = [];
let ended = false;
const next = () => queue.length ? Promise.resolve(queue.shift()) : ended ? Promise.resolve(null) : new Promise(r => waiting.push(r));
readline.createInterface({ input: process.stdin }).on('line', l => { const j = JSON.parse(l); waiting.length ? waiting.shift()(j) : queue.push(j); })
  .on('close', () => { ended = true; waiting.splice(0).forEach(r => r(null)); });
Promise.all(Array.from({ length: LANES }, async () => {
  const lane = {}; let n = 0;
  for (let job; (job = await next());) {
    const t = Date.now();
    let r = await once(lane, job);
    if (r.slow || r.infra) r = await once(lane, job);  // once more; a second time-out is the program's own fault
    console.log(JSON.stringify({ id: job.id, ok: r.ok, why: r.why || '', infra: !!r.infra, secs: (Date.now() - t) / 1000 }));
    if (++n % 200 === 0 && lane.browser) { await lane.browser.close().catch(() => {}); lane.browser = null; }  // fresh browser: no slow leak
  }
  if (lane.browser) await lane.browser.close().catch(() => {});
})).then(() => process.exit(0));
