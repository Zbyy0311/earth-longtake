import { chromium } from 'playwright-core';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, rename, rm, rmdir, writeFile } from 'node:fs/promises';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { build, root } from './build.mjs';
import { serve } from './serve.mjs';
import { openBrowserEncoder, sendBrowserFrames } from './encode-browser.mjs';
import { duration, frameRate as defaultFrameRate, height, width } from '../src/film.js';
import { wave } from '../src/score.js';

const { values } = parseArgs({ options: {
  width: { type: 'string' }, height: { type: 'string' }, start: { type: 'string' }, end: { type: 'string' },
  stills: { type: 'string' }, directory: { type: 'string' }, output: { type: 'string' },
  browser: { type: 'string' }, software: { type: 'boolean' }, overlay: { type: 'boolean' },
  fps: { type: 'string' }, encoder: { type: 'string' }
} });
const overlay = Boolean(values.overlay);
const w = overlay ? 1024 : Number(values.width ?? width), h = overlay ? 400 : Number(values.height ?? height);
const outW = overlay ? 920 : w, outH = overlay ? 360 : h;
const frameRate = Number(values.fps ?? defaultFrameRate);
if (!Number.isSafeInteger(frameRate) || frameRate < 1) throw new Error('Use a positive integer frame rate.');
const encoderName = values.encoder ?? 'libx264';
if (!['libx264','webcodecs'].includes(encoderName)) throw new Error('Use libx264 or webcodecs.');
const start = Math.round(Number(values.start ?? 0)*frameRate);
const end = Math.round(Number(values.end ?? duration)*frameRate);
if (!Number.isInteger(w) || !Number.isInteger(h) || w < 4 || h < 4 || w%2 || h%2) {
  throw new Error('Use positive even pixel dimensions.');
}
if (!(start >= 0 && end > start && end <= Math.round(duration * frameRate))) {
  throw new Error('The requested frame range is outside the film.');
}
const chrome = values.browser ?? [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/usr/bin/google-chrome', '/usr/bin/chromium'
].find(existsSync);
const takes = values.stills?.split(',').map(Number);
if (takes?.some((t) => !(t >= 0 && t <= duration))) throw new Error('A still timestamp is outside the film.');
const output = resolve(values.output ?? join(root,'output','earth-longtake.mp4'));
const useBrowserEncoder = encoderName === 'webcodecs';
const frameBytes = w * h * 4;
const batchFrames = 96;
const packetTime = '1/(' + frameRate + '*TB)';
const renderOverlaySequence = overlay && !takes;
let temp, soundtrack, workVideo, encoder, encoderStatus, local, browser;
let received = 0;
const begin = performance.now();

try {
  const content = await build();
  const dir = resolve(values.directory ?? join(tmpdir(),overlay ? 'earth-longtake-overlay-frames' : 'earth-longtake-stills'));
  if (renderOverlaySequence) await mkdir(dir,{ recursive: true });
  if (!takes && !renderOverlaySequence) {
    await mkdir(resolve(output,'..'),{ recursive: true });
    temp = await mkdtemp(join(tmpdir(),'earth-longtake-'));
    soundtrack = join(temp,'score.wav');
    workVideo = output + '.working-' + process.pid + '.mp4';
    await writeFile(soundtrack,Buffer.from(wave()));
    encoder = spawn('ffmpeg', [
      '-hide_banner','-loglevel','warning','-nostdin','-y',
      ...(useBrowserEncoder
        ? ['-f','h264','-framerate',String(frameRate),'-probesize','16M','-i','pipe:0']
        : ['-f','rawvideo','-pixel_format','rgba','-video_size',w+'x'+h,'-framerate',String(frameRate),'-i','pipe:0']),
      '-ss',String(start/frameRate),'-i',soundtrack,
      '-map','0:v:0','-map','1:a:0',
      ...(useBrowserEncoder
        ? ['-c:v','copy','-bsf:v','setts=pts=N*'+packetTime+':dts=N*'+packetTime+':duration='+packetTime] :
        ['-vf','vflip,scale=out_color_matrix=bt709,setsar=1','-c:v','libx264','-preset','fast','-crf','17','-threads','6',
          '-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709']),
      '-c:a','aac','-b:a','224k','-shortest','-movflags','+faststart',
      '-metadata','title=地表至轨道 / From Surface to Orbit',workVideo
    ],{ stdio:['pipe','ignore','inherit'], windowsHide: true });
    encoderStatus = once(encoder,'close');
    encoderStatus.catch(() => {});
    encoder.stdin.on('error',(error) => console.error('FFmpeg pipe:',error.message));
  }
  local = await serve(content, encoder ? async (bytes, declaredFrames) => {
    const count = useBrowserEncoder ? Number(declaredFrames) : bytes.length / frameBytes;
    if (!Number.isInteger(count) || count < 1 || count > (useBrowserEncoder ? batchFrames : 1)
      || received+count > end-start || !bytes.length) {
      throw new Error('Received an invalid frame batch.');
    }
    if (!encoder.stdin.write(bytes)) await once(encoder.stdin,'drain');
    received += count;
    if (received % batchFrames < count || received === end-start) {
      const fps = received/((performance.now()-begin)/1000);
      console.log([received,end-start].join('/') + ' frames · ' + fps.toFixed(1) + ' fps');
    }
  } : renderOverlaySequence ? async (bytes, frameIndex) => {
    const index = Number(frameIndex);
    if (!Number.isSafeInteger(index) || index < 0 || index >= end-start || !bytes.length) {
      throw new Error('Received an invalid overlay frame.');
    }
    await writeFile(join(dir,`frame-${String(index).padStart(5,'0')}.png`),bytes);
    received++;
    if (received % 60 === 0 || received === end-start) {
      const fps = received/((performance.now()-begin)/1000);
      console.log([received,end-start].join('/') + ' transparent frames · ' + fps.toFixed(1) + ' fps');
    }
  } : null);
  browser = await chromium.launch({
    executablePath: chrome, headless: true, args: [
      '--ignore-gpu-blocklist','--use-gl=angle',values.software?'--use-angle=swiftshader':'--use-angle=d3d11',
      '--enable-unsafe-swiftshader','--enable-webgl','--disable-background-timer-throttling',
      '--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows'
    ]
  });
  const page = await browser.newPage({ viewport: { width: w,height: h }, deviceScaleFactor: 1 });
  const failures = [];
  page.on('pageerror',(error) => failures.push(error.message));
  page.on('console',(event) => {
    if (event.type() === 'error' && !event.text().includes('favicon.ico')) failures.push(event.text());
  });
  await page.goto(local.url+'?render=1');
  await page.waitForFunction(() => window.earthShot || window.earthShotError,null,{ timeout: 20_000 });
  const init = await page.evaluate(() => ({ gpu: window.earthShot?.gpu, error: window.earthShotError }));
  if (init.error) throw new Error(init.error);
  console.log(init.gpu);

  if (takes) {
    await mkdir(dir,{ recursive: true });
    for (const [index,at] of takes.entries()) {
      const { image, ms } = await page.evaluate(({ at,w,h,fps,overlay }) => {
        const start = performance.now();
        const canvas = overlay
          ? window.earthShot.drawOverlay(at,{ width: w,height: h,outputWidth: 920,outputHeight: 360 })
          : (window.earthShot.draw(at,w,h,fps),document.querySelector('canvas'));
        const image = overlay
          ? canvas.toDataURL('image/png').split(',')[1]
          : canvas.toDataURL('image/jpeg',.94).split(',')[1];
        return { image,ms:performance.now()-start };
      },{ at,w,h,fps:frameRate,overlay });
      const name = overlay
        ? `t${at.toFixed(4).padStart(7,'0').replace('.','_')}-${String(index).padStart(3,'0')}.png`
        : 't'+at.toFixed(2).padStart(5,'0')+'.jpg';
      await writeFile(join(dir,name),Buffer.from(image,'base64'));
      console.log(at.toFixed(2) + 's · ' + ms.toFixed(0) + 'ms');
    }
    if (overlay) {
      const overlayStats = await page.evaluate(() => window.earthShot.overlayStats);
      console.log(`Overlay roots=${overlayStats.roots} sourceMeshes=${overlayStats.sourceMeshes} lineInstances=${overlayStats.lineSegments}`);
    }
    console.log(dir);
  } else if (renderOverlaySequence) {
    for (let first=start;first<end;first+=24) {
      const last = Math.min(end,first+24);
      await page.evaluate(async ({ first,last,sequenceStart,fps,localUrl }) => {
        for (let frame=first;frame<last;frame++) {
          const canvas = window.earthShot.drawOverlay(frame/fps,{
            width: 1024,height: 400,outputWidth: 920,outputHeight: 360,
          });
          const png = await (await fetch(canvas.toDataURL('image/png'))).arrayBuffer();
          const result = await fetch(localUrl+'frame',{ method:'POST',headers:{'x-frame-count':String(frame-sequenceStart)},body:png });
          if (!result.ok) throw new Error(await result.text());
        }
      },{ first,last,sequenceStart:start,fps:frameRate,localUrl:local.url });
      if (failures.length) throw new Error(failures.join('\n'));
    }
    if (received !== end-start) throw new Error('The overlay render missed frames.');
    const overlayStats = await page.evaluate(() => window.earthShot.overlayStats);
    console.log(`Overlay roots=${overlayStats.roots} sourceMeshes=${overlayStats.sourceMeshes} lineInstances=${overlayStats.lineSegments}`);
    console.log(dir);
  } else {
    if (useBrowserEncoder) {
      const config = await openBrowserEncoder(page,{ w,h,fps:frameRate });
      console.log(config.codec + ' · ' + (config.bitrate/1e6).toFixed(1) + ' Mbps target');
    }
    for (let first=start;first<end;first+=batchFrames) {
      const chunk = { first,last:Math.min(end,first+batchFrames),start,fps:frameRate,w,h };
      if (useBrowserEncoder) {
        const colorSpace = await sendBrowserFrames(page,chunk);
        if (first === start && colorSpace) console.log('Encoder color space',colorSpace);
      } else {
        await page.evaluate(async ({ first,last,fps,w,h }) => {
          const shot = window.earthShot;
          const pixels = new Uint8Array(w*h*4);
          for (let i=first;i<last;i++) {
            shot.draw(i/fps,w,h,fps);
            shot.gl.readPixels(0,0,w,h,shot.gl.RGBA,shot.gl.UNSIGNED_BYTE,pixels);
            if (shot.gl.isContextLost()) throw new Error('WebGL context was lost during rendering.');
            const result = await fetch('/frame',{ method:'POST',body:pixels });
            if (!result.ok) throw new Error(await result.text());
          }
        },chunk);
      }
      if (failures.length) throw new Error(failures.join('\n'));
    }
    if (received !== end-start) throw new Error('The video render missed frames.');
    encoder.stdin.end();
    const [code] = await encoderStatus;
    if (code !== 0) throw new Error('FFmpeg exited with code '+code);
    await rename(workVideo,output);
    workVideo = null;
    console.log(output);
  }
  if (failures.length) throw new Error(failures.join('\n'));
} finally {
  await browser?.close();
  local?.close();
  if (encoder?.exitCode === null) {
    encoder.kill();
    await encoderStatus;
  }
  if (workVideo) await rm(workVideo,{ force:true });
  if (soundtrack) await rm(soundtrack,{ force:true });
  if (temp) await rmdir(temp);
}
