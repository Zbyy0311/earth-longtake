import { chromium } from 'playwright-core';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { build } from './build.mjs';
import { serve } from './serve.mjs';

const { values } = parseArgs({
  options: {
    times: { type: 'string' },
    start: { type: 'string' },
    end: { type: 'string' },
    step: { type: 'string' },
    width: { type: 'string', default: '512' },
    height: { type: 'string', default: '200' },
    fps: { type: 'string', default: '60' },
    browser: { type: 'string' },
    software: { type: 'boolean' }
  }
});

function parseTimes() {
  if (values.times) {
    return values.times.split(',').map((s) => Number(s.trim())).filter(Number.isFinite);
  }
  const start = Number(values.start ?? 0);
  const end = Number(values.end ?? 54);
  const step = Number(values.step ?? 3);
  const list = [];
  for (let t = start; t <= end + 1e-6; t += step) list.push(Number(t.toFixed(4)));
  return list;
}

const w = Number(values.width);
const h = Number(values.height);
const fps = Number(values.fps);
const times = parseTimes();
const chrome = values.browser ?? [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/usr/bin/google-chrome', '/usr/bin/chromium'
].find(existsSync);

const html = await build();
const local = await serve(html);
let browser;
try {
  browser = await chromium.launch({
    executablePath: chrome, headless: true, args: [
      '--ignore-gpu-blocklist', '--use-gl=angle', values.software ? '--use-angle=swiftshader' : '--use-angle=d3d11',
      '--enable-unsafe-swiftshader', '--enable-webgl', '--disable-background-timer-throttling'
    ]
  });
  const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: 1 });
  await page.goto(local.url + '?render=1');
  await page.waitForFunction(() => window.earthShot || window.earthShotError, null, { timeout: 20_000 });
  const init = await page.evaluate(() => ({ gpu: window.earthShot?.gpu, error: window.earthShotError }));
  if (init.error) throw new Error(init.error);

  async function captureOrder(order) {
    const out = new Map();
    for (const t of order) {
      const b64 = await page.evaluate(({ t, w, h, fps }) => {
        const shot = window.earthShot;
        shot.draw(t, w, h, fps);
        const px = new Uint8Array(w * h * 4);
        shot.gl.readPixels(0, 0, w, h, shot.gl.RGBA, shot.gl.UNSIGNED_BYTE, px);
        let s = '';
        for (let i = 0; i < px.length; i += 0x8000) {
          s += String.fromCharCode(...px.subarray(i, i + 0x8000));
        }
        return btoa(s);
      }, { t, w, h, fps });
      const buf = Buffer.from(b64, 'base64');
      out.set(t, { buf, hash: createHash('sha256').update(buf).digest('hex').slice(0, 16) });
    }
    return out;
  }

  const forward = await captureOrder(times);
  const reverse = await captureOrder([...times].reverse());
  // Deterministic pseudo-random jump order
  const jumped = [...times].sort((a, b) => Math.sin(a * 12.9898) - Math.sin(b * 12.9898));
  const randomMap = await captureOrder(jumped);

  let mismatches = 0;
  for (const t of times) {
    const f = forward.get(t);
    const r = reverse.get(t);
    const j = randomMap.get(t);
    let maxDiff = 0, diffPixels = 0;
    for (const other of [r.buf, j.buf]) {
      let curDiffPx = 0;
      for (let i = 0; i < f.buf.length; i += 4) {
        const d = Math.max(
          Math.abs(f.buf[i] - other[i]),
          Math.abs(f.buf[i + 1] - other[i + 1]),
          Math.abs(f.buf[i + 2] - other[i + 2])
        );
        if (d > 0) curDiffPx++;
        if (d > maxDiff) maxDiff = d;
      }
      diffPixels = Math.max(diffPixels, curDiffPx);
    }
    const ok = f.hash === r.hash && f.hash === j.hash;
    if (!ok) mismatches++;
    console.log(`t=${t.toFixed(2).padStart(5, '0')}s  fwd=${f.hash}  rev=${r.hash}  jmp=${j.hash}  maxDiff=${maxDiff}  diffPx=${diffPixels}  ${ok ? 'OK' : 'DIFF'}`);
  }
  console.log(`Checked ${times.length} timestamps on ${init.gpu}: ${mismatches === 0 ? 'PASS (byte-identical)' : `FAIL (${mismatches} mismatches)`}`);
  if (mismatches > 0) process.exitCode = 1;
} finally {
  await browser?.close();
  local.close();
}
