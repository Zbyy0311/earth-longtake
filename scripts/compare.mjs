import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

export const DEFAULT_REF = 'E:/workspace/downloadworker/downloads/Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4';
export const REF_FPS = 24;
export const REF_WIDTH = 920;
export const REF_HEIGHT = 360;
export const REF_MAX_FRAME = 1300;

const root = fileURLToPath(new URL('../', import.meta.url));
const fontFile = 'C\\:/Windows/Fonts/consola.ttf';

function run(cmd, args, label) {
  const res = spawnSync(cmd, args, { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, windowsHide: true });
  if (res.error) throw new Error(`${label}: ${res.error.message}`);
  if (res.status !== 0) {
    throw new Error(`${label} failed (exit ${res.status}):\n${res.stderr || res.stdout}`);
  }
  return res.stdout;
}

function probeVideo(videoPath) {
  const out = run('ffprobe', [
    '-v', 'error', '-select_streams', 'v:0',
    '-show_entries', 'stream=width,height,r_frame_rate,nb_frames,duration',
    '-of', 'json', videoPath
  ], `ffprobe ${videoPath}`);
  const stream = JSON.parse(out).streams[0];
  const [num, den] = stream.r_frame_rate.split('/').map(Number);
  return {
    width: stream.width,
    height: stream.height,
    fps: num / (den || 1),
    nbFrames: Number(stream.nb_frames || 0),
    duration: Number(stream.duration || 0)
  };
}

function parseTimes(values) {
  if (values.times) {
    return values.times.split(',').map((s) => Number(s.trim())).filter((n) => Number.isFinite(n));
  }
  const start = Number(values.start ?? 0);
  const end = Number(values.end ?? 54);
  const step = Number(values.step ?? 1);
  if (!(step > 0 && end >= start)) throw new Error('Invalid --start/--end/--step range.');
  const list = [];
  const count = Math.floor((end - start) / step + 1e-6);
  for (let i = 0; i <= count; i++) {
    list.push(Number((start + i * step).toFixed(4)));
  }
  if (end - list.at(-1) > step * 0.25) list.push(Number(end.toFixed(4)));
  return list;
}

function escText(s) {
  return s.replaceAll('\\', '\\\\').replaceAll(':', '\\:').replaceAll("'", "\\'");
}

function extractRefFrames(refPath, frameIndices, outDir, tileW, tileH) {
  const unique = [...new Set(frameIndices)].sort((a, b) => a - b);
  const expr = unique.map((n) => `eq(n\\,${n})`).join('+');
  const pattern = join(outDir, 'ref-seq-%05d.png');
  run('ffmpeg', [
    '-hide_banner', '-loglevel', 'error', '-y',
    '-i', refPath,
    '-vf', `select='${expr}',crop=${REF_WIDTH}:${REF_HEIGHT}:0:0,scale=${tileW}:${tileH}:flags=lanczos`,
    '-fps_mode', 'passthrough',
    pattern
  ], 'extract reference frames');
  const map = new Map();
  unique.forEach((frameIndex, i) => {
    map.set(frameIndex, join(outDir, `ref-seq-${String(i + 1).padStart(5, '0')}.png`));
  });
  return map;
}

function extractRemakeFromVideo(videoPath, videoStart, times, outDir, tileW, tileH) {
  const files = [];
  for (let i = 0; i < times.length; i++) {
    const t = Math.max(0, times[i] - videoStart);
    const outPath = join(outDir, `remake-${String(i).padStart(5, '0')}.png`);
    run('ffmpeg', [
      '-hide_banner', '-loglevel', 'error', '-y',
      '-ss', t.toFixed(6),
      '-i', videoPath,
      '-frames:v', '1',
      '-vf', `scale=${tileW}:${tileH}:flags=lanczos`,
      outPath
    ], `extract remake frame at t=${times[i]}`);
    files.push(outPath);
  }
  return files;
}

function renderRemakeStills(times, outDir, tileW, tileH, fps, software) {
  const stillDir = join(outDir, 'stills');
  const args = [
    join(root, 'scripts', 'render.mjs'),
    `--width=${tileW}`,
    `--height=${tileH}`,
    `--fps=${fps}`,
    `--stills=${times.map((t) => t.toFixed(4)).join(',')}`,
    `--directory=${stillDir}`
  ];
  if (software) args.push('--software');
  run(process.execPath, args, 'render remake stills');
  // render.mjs writes tXX.XX.jpg; if duplicate rounded timestamps exist, verify each exists
  return times.map((t) => {
    const p = join(stillDir, `t${t.toFixed(2).padStart(5, '0')}.jpg`);
    if (!existsSync(p)) throw new Error(`Expected rendered still not found: ${p}`);
    return p;
  });
}

async function buildSheets(values) {
  const refPath = resolve(values.ref ?? DEFAULT_REF);
  const times = parseTimes(values);
  if (!times.length) throw new Error('No timestamps provided.');
  const tileW = Number(values['tile-width'] ?? 640);
  const tileH = Math.round((tileW * REF_HEIGHT) / REF_WIDTH / 2) * 2;
  const cols = Number(values.cols ?? 2);
  const rows = Number(values.rows ?? 3);
  const perPage = cols * rows;
  const headerH = 26;
  const dividerH = 2;
  const pad = 6;
  const outPrefix = resolve(values.output ?? join(root, 'output', 'compare-sheet.jpg'));
  await mkdir(dirname(outPrefix), { recursive: true });
  const temp = await mkdtemp(join(tmpdir(), 'earth-compare-'));
  try {
    const refIndices = times.map((t) => Math.min(REF_MAX_FRAME, Math.max(0, Math.round(t * REF_FPS))));
    const refMap = extractRefFrames(refPath, refIndices, temp, tileW, tileH);
    let remakeFiles;
    if (values.render) {
      remakeFiles = renderRemakeStills(times, temp, tileW, tileH, Number(values.fps ?? 60), Boolean(values.software));
    } else {
      const videoPath = resolve(values.video ?? join(root, 'output', 'earth-longtake-continuous-dolly-4k60.mp4'));
      const videoStart = Number(values['video-start'] ?? 0);
      remakeFiles = extractRemakeFromVideo(videoPath, videoStart, times, temp, tileW, tileH);
    }

    const pairFiles = [];
    for (let i = 0; i < times.length; i++) {
      const t = times[i];
      const f = refIndices[i];
      const refFile = refMap.get(f);
      const remakeFile = remakeFiles[i];
      const pairPath = join(temp, `pair-${String(i).padStart(5, '0')}.png`);
      const label = escText(`t=${t.toFixed(2)}s  (ref f${f} ${(f / REF_FPS).toFixed(3)}s)   TOP: ORIGINAL   BOTTOM: REMAKE`);
      const filter = [
        `[0:v]scale=${tileW}:${tileH}:flags=lanczos,pad=${tileW}:${tileH + headerH}:0:${headerH}:#10161e,` +
          `drawtext=fontfile='${fontFile}':text='${label}':fontcolor=#e8eef5:fontsize=14:x=8:y=6[top]`,
        `[1:v]scale=${tileW}:${tileH}:flags=lanczos,pad=${tileW}:${tileH + dividerH}:0:${dividerH}:#3c5670[bot]`,
        `[top][bot]vstack=inputs=2,pad=${tileW + pad * 2}:${headerH + tileH * 2 + dividerH + pad * 2}:${pad}:${pad}:#070a0f[out]`
      ].join(';');
      run('ffmpeg', [
        '-hide_banner', '-loglevel', 'error', '-y',
        '-i', refFile, '-i', remakeFile,
        '-filter_complex', filter, '-map', '[out]',
        '-frames:v', '1', pairPath
      ], `compose pair ${i}`);
      pairFiles.push(pairPath);
    }

    const totalPages = Math.ceil(pairFiles.length / perPage);
    const outputs = [];
    for (let page = 0; page < totalPages; page++) {
      const slice = pairFiles.slice(page * perPage, (page + 1) * perPage);
      const pageRows = Math.ceil(slice.length / cols);
      const pageCols = Math.min(cols, slice.length);
      const inputArgs = [];
      for (const p of slice) inputArgs.push('-i', p);
      let outPath = outPrefix;
      if (totalPages > 1) {
        const dot = outPrefix.lastIndexOf('.');
        const base = dot > 0 ? outPrefix.slice(0, dot) : outPrefix;
        const ext = dot > 0 ? outPrefix.slice(dot) : '.jpg';
        outPath = `${base}-${String(page + 1).padStart(2, '0')}${ext}`;
      }
      if (slice.length === 1) {
        run('ffmpeg', [
          '-hide_banner', '-loglevel', 'error', '-y',
          '-i', slice[0], '-q:v', '2', outPath
        ], `write page ${page + 1}`);
      } else {
        const refs = slice.map((_, idx) => `[${idx}:v]`).join('');
        const filter = `${refs}concat=n=${slice.length}:v=1:a=0,tile=${pageCols}x${pageRows}:color=#070a0f`;
        run('ffmpeg', [
          '-hide_banner', '-loglevel', 'error', '-y',
          ...inputArgs,
          '-filter_complex', filter,
          '-frames:v', '1', '-q:v', '2', outPath
        ], `write page ${page + 1}`);
      }
      outputs.push(outPath);
    }
    for (const p of outputs) console.log(p);
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}

async function buildVideo(values) {
  const refPath = resolve(values.ref ?? DEFAULT_REF);
  const start = Number(values.start ?? 0);
  const end = Number(values.end ?? 54.2083);
  const outFps = Number(values.fps ?? 24);
  const firstFrame = Math.round(start * outFps), endFrame = Math.round(end * outFps);
  if (!Number.isSafeInteger(outFps) || outFps < 1 || !(firstFrame >= 0 && endFrame > firstFrame)) {
    throw new Error('Comparison needs a positive integer --fps and a valid --start/--end range.');
  }
  const outputFrames = endFrame - firstFrame;
  const normalizedStart = firstFrame / outFps;
  const duration = outputFrames / outFps;
  const outPath = resolve(values.output ?? join(root, 'output', 'compare-video.mp4'));
  await mkdir(dirname(outPath), { recursive: true });
  const temp = await mkdtemp(join(tmpdir(), 'earth-compare-vid-'));
  try {
    let videoPath;
    let videoStart;
    if (values.render) {
      videoPath = join(temp, 'segment.mp4');
      videoStart = normalizedStart;
      const args = [
        join(root, 'scripts', 'render.mjs'),
        `--width=${Number(values['render-width'] ?? 1024)}`,
        `--height=${Number(values['render-height'] ?? 400)}`,
        `--fps=${Number(values['render-fps'] ?? 60)}`,
        `--encoder=${values.encoder ?? 'webcodecs'}`,
        `--start=${normalizedStart}`,
        `--end=${endFrame / outFps}`,
        `--output=${videoPath}`
      ];
      if (values.software) args.push('--software');
      run(process.execPath, args, 'render remake segment');
    } else {
      videoPath = resolve(values.video ?? join(root, 'output', 'earth-longtake-continuous-dolly-4k60.mp4'));
      videoStart = Number(values['video-start'] ?? 0);
    }

    const remakeOffset = Math.max(0, normalizedStart - videoStart);
    const tcFilter = values.header
      ? `,pad=${REF_WIDTH}:${REF_HEIGHT * 2 + 28}:0:28:#0d121a,` +
        `drawtext=fontfile='${fontFile}':text='TOP\\: ORIGINAL  BOTTOM\\: REMAKE   t=%{eif\\:(t+${normalizedStart})\\:d}.%{eif\\:mod(floor((t+${normalizedStart})*100)\\,100)\\:d\\:2}s':fontcolor=#e8eef5:fontsize=15:x=10:y=6`
      : '';
    const filter = [
      `${referenceAtFrames(firstFrame, outputFrames, outFps)}[top]`,
      `[1:v]trim=start=${remakeOffset.toFixed(8)},setpts=PTS-STARTPTS,scale=${REF_WIDTH}:${REF_HEIGHT}:flags=lanczos,` +
        `fps=${outFps},trim=end_frame=${outputFrames},setpts=N/(${outFps}*TB)[bot]`,
      `[top][bot]vstack=inputs=2${tcFilter},setsar=1[out]`
    ].join(';');
    run('ffmpeg', [
      '-hide_banner', '-loglevel', 'warning', '-y',
      '-i', refPath,
      '-i', videoPath,
      '-filter_complex', filter,
      '-map', '[out]',
      '-map', '1:a:0?',
      '-af', `atrim=start=${remakeOffset.toFixed(8)},asetpts=PTS-STARTPTS,apad,atrim=duration=${duration.toFixed(8)}`,
      '-frames:v', String(outputFrames), '-fps_mode', 'cfr',
      '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
      '-pix_fmt', 'yuv420p',
      '-c:a', 'aac', '-b:a', '192k',
      '-movflags', '+faststart',
      outPath
    ], 'encode comparison video');
    const info = probeVideo(outPath);
    if (info.fps !== outFps || info.nbFrames !== outputFrames) {
      throw new Error(`Comparison frame contract failed: ${JSON.stringify(info)} expected ${outFps}fps ${outputFrames} frames.`);
    }
    console.log(outPath);
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}

function referenceAtFrames(firstFrame, outputFrames, fps) {
  const firstNative = Math.min(REF_MAX_FRAME, Math.max(0, Math.round(firstFrame * REF_FPS / fps) - 1));
  const lastNative = Math.min(REF_MAX_FRAME + 1, Math.round((firstFrame + outputFrames - 1) * REF_FPS / fps) + 2);
  // A source frame becomes the nearest one half a native frame before its PTS.
  // Round upward onto the output grid so video and native stills use the same clock.
  const offset = `${firstNative}/${REF_FPS}-${firstFrame}/${fps}-1/${2 * REF_FPS}`;
  return `[0:v]trim=start_frame=${firstNative}:end_frame=${lastNative},settb=1/120000,` +
    `setpts=PTS-STARTPTS+(${offset})/TB,crop=${REF_WIDTH}:${REF_HEIGHT}:0:0,` +
    `fps=${fps}:start_time=0:round=up,tpad=stop_mode=clone:stop_duration=0.09,` +
    `trim=end_frame=${outputFrames},setpts=N/(${fps}*TB),setsar=1`;
}

async function buildOverlayVideo(values) {
  const refPath = resolve(values.ref ?? DEFAULT_REF);
  const start = Number(values.start ?? 13.5);
  const end = Number(values.end ?? 20.3);
  const fps = Number(values.fps ?? 60);
  if (!Number.isSafeInteger(fps) || fps < 1 || !(start >= 0 && end > start)) {
    throw new Error('Overlay video needs a positive integer --fps and a valid --start/--end range.');
  }
  const firstFrame = Math.round(start * fps);
  const endFrame = Math.round(end * fps);
  if (endFrame <= firstFrame) throw new Error('The requested overlay range contains no output frames.');
  const normalizedStart = firstFrame / fps;
  const normalizedEnd = endFrame / fps;
  const duration = (endFrame - firstFrame) / fps;
  const outputFrames = endFrame - firstFrame;
  const outPath = resolve(values.output ?? join(root, 'output', 'stage3-overlay.mp4'));
  await mkdir(dirname(outPath), { recursive: true });
  const temp = await mkdtemp(join(tmpdir(), 'earth-compare-overlay-'));
  try {
    const overlayDir = join(temp, 'overlay');
    const renderArgs = [
      join(root, 'scripts', 'render.mjs'),
      '--overlay',
      `--fps=${fps}`,
      `--start=${normalizedStart.toFixed(8)}`,
      `--end=${normalizedEnd.toFixed(8)}`,
      `--directory=${overlayDir}`,
    ];
    if (values.software) renderArgs.push('--software');
    run(process.execPath, renderArgs, 'render transparent structural overlays');

    const filter = [
      `${referenceAtFrames(firstFrame, outputFrames, fps)}[base]`,
      `[1:v]trim=end_frame=${outputFrames},setpts=N/(${fps}*TB),format=rgba[wire]`,
      `[base][wire]overlay=x=0:y=0:shortest=1:format=auto,format=yuv420p[outv]`,
    ].join(';');
    run('ffmpeg', [
      '-hide_banner', '-loglevel', 'warning', '-y',
      '-i', refPath,
      '-framerate', String(fps), '-start_number', '0', '-i', join(overlayDir, 'frame-%05d.png'),
      '-filter_complex', filter,
      '-map', '[outv]', '-map', '0:a:0?',
      '-af', `atrim=start=${normalizedStart.toFixed(8)}:duration=${duration.toFixed(8)},asetpts=PTS-STARTPTS`,
      '-frames:v', String(outputFrames), '-r', String(fps), '-fps_mode', 'cfr',
      '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
      '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
      '-metadata', `title=Haul structural overlay ${normalizedStart.toFixed(2)}-${normalizedEnd.toFixed(2)}s`,
      outPath,
    ], 'composite transparent structural overlay over reference');
    const info = probeVideo(outPath);
    if (info.width !== REF_WIDTH || info.height !== REF_HEIGHT || info.fps !== fps || info.nbFrames !== outputFrames) {
      throw new Error(`Overlay composite frame contract failed: ${JSON.stringify(info)} expected ${REF_WIDTH}x${REF_HEIGHT} ${fps}fps ${outputFrames} frames.`);
    }
    console.log(`${outPath}\n${info.width}x${info.height} @ ${info.fps}fps · ${info.nbFrames} frames · [${normalizedStart.toFixed(6)},${normalizedEnd.toFixed(6)})`);
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}

const { values } = parseArgs({
  options: {
    mode: { type: 'string', default: 'sheet' },
    ref: { type: 'string' },
    video: { type: 'string' },
    'video-start': { type: 'string' },
    render: { type: 'boolean' },
    overlay: { type: 'boolean' },
    software: { type: 'boolean' },
    times: { type: 'string' },
    start: { type: 'string' },
    end: { type: 'string' },
    step: { type: 'string' },
    cols: { type: 'string' },
    rows: { type: 'string' },
    'tile-width': { type: 'string' },
    fps: { type: 'string' },
    'render-width': { type: 'string' },
    'render-height': { type: 'string' },
    'render-fps': { type: 'string' },
    encoder: { type: 'string' },
    header: { type: 'boolean' },
    output: { type: 'string' }
  }
});

if (values.mode === 'video') {
  if (values.overlay) await buildOverlayVideo(values);
  else await buildVideo(values);
} else if (values.mode === 'sheet') {
  await buildSheets(values);
} else if (values.mode === 'probe') {
  console.log(JSON.stringify({
    ref: probeVideo(resolve(values.ref ?? DEFAULT_REF)),
    video: values.video ? probeVideo(resolve(values.video)) : null
  }, null, 2));
} else {
  throw new Error(`Unknown --mode=${values.mode}. Use sheet, video, or probe.`);
}
