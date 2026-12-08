/**
 * Render exact Three.js 1024x400 reference frames (both production film & clean whitebox)
 * for Milestone B Pilot 1 & Pilot 2 verification. Never modifies src/.
 *
 * Usage:
 *   node bridge/render_three_pilot.mjs \
 *     --mode film|whitebox|silhouette \
 *     --scene haul|engine \
 *     --frame-start 870 --frame-end 1050 \
 *     --frames 871,901,931 \   # optional comma-separated 1-based Blender frames
 *     --out output/blender/bridge-pilot-r7/pilot1_three_film
 */

import { chromium } from 'playwright-core';
import { existsSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { build as esbuild } from 'esbuild';
import { serve } from '../scripts/serve.mjs';

const PROJECT_ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));

async function buildHarnessHtml() {
  const result = await esbuild({
    entryPoints: ['bridge/three_whitebox_harness.js'],
    absWorkingDir: PROJECT_ROOT,
    bundle: true,
    write: false,
    format: 'iife',
    minify: false,
    target: ['chrome115'],
  });
  const js = result.outputFiles[0].text.replaceAll('</script', '<\\/script');
  return `<!doctype html><html><body style="margin:0;background:#000"><canvas id="picture" width="1024" height="400"></canvas><script>\n${js}\n</script></body></html>`;
}

async function main() {
  const { values } = parseArgs({
    options: {
      mode: { type: 'string', default: 'film' }, // film | whitebox | silhouette
      scene: { type: 'string', default: 'haul' },
      'frame-start': { type: 'string', default: '870' },
      'frame-end': { type: 'string', default: '1050' },
      frames: { type: 'string' },
      out: { type: 'string', required: true },
      width: { type: 'string', default: '1024' },
      height: { type: 'string', default: '400' },
      fps: { type: 'string', default: '60' },
      software: { type: 'boolean', default: false },
    },
  });

  const W = Number(values.width);
  const H = Number(values.height);
  const fps = Number(values.fps);
  const fStart = Number(values['frame-start']);
  const fEnd = Number(values['frame-end']);
  const outDir = resolve(values.out);
  await mkdir(outDir, { recursive: true });

  const frameList = values.frames
    ? values.frames.split(',').map((s) => Number(s.trim())).filter(Number.isFinite)
    : Array.from({ length: fEnd - fStart }, (_, k) => fStart + 1 + k);

  const chrome = [
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
  ].find(existsSync);
  if (!chrome) throw new Error('Chrome/Edge executable not found.');

  const html = await buildHarnessHtml();
  let local, browser;
  try {
    local = await serve(html, null);
    browser = await chromium.launch({
      executablePath: chrome,
      headless: true,
      args: [
        '--ignore-gpu-blocklist',
        '--use-gl=angle',
        values.software ? '--use-angle=swiftshader' : '--use-angle=d3d11',
        '--enable-unsafe-swiftshader',
        '--enable-webgl',
        '--disable-background-timer-throttling',
      ],
    });
    const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto(local.url);
    await page.waitForFunction(() => window.bridgePilot || window.bridgePilotError, null, { timeout: 30_000 });
    const init = await page.evaluate(() => ({ gpu: window.bridgePilot?.gpu, err: window.bridgePilotError }));
    if (init.err) throw new Error(init.err);
    console.log(`[three-pilot] GPU: ${init.gpu} | mode=${values.mode} | scene=${values.scene} | frames=${frameList.length}`);

    const t0 = performance.now();
    for (let idx = 0; idx < frameList.length; idx++) {
      const bf = frameList[idx];
      const i = bf - 1;
      const t = i / fps;
      const b64 = await page.evaluate(
        ({ mode, scene, t, W, H, fps }) => {
          const bp = window.bridgePilot;
          const cvs =
            mode === 'film'
              ? bp.drawFilm(t, W, H, fps)
              : bp.drawWhitebox(scene, t, W, H, mode === 'whitebox' ? 'normal' : mode);
          return cvs.toDataURL('image/png').split(',')[1];
        },
        { mode: values.mode, scene: values.scene, t, W, H, fps }
      );
      await writeFile(join(outDir, `f${String(bf).padStart(5, '0')}.png`), Buffer.from(b64, 'base64'));
      if ((idx + 1) % 30 === 0 || idx + 1 === frameList.length) {
        const dt = (performance.now() - t0) / 1000;
        console.log(`[three-pilot] ${idx + 1}/${frameList.length} (${((idx + 1) / dt).toFixed(1)} fps)`);
      }
    }
    if (errors.length) throw new Error(errors.join('\n'));
    console.log(`[three-pilot] Saved to ${outDir}`);
  } finally {
    await browser?.close();
    local?.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
