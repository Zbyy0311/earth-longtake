import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { dirname, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';

const scriptRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DEFAULT_FPS = 60;
const WIDTH = 1024;
const HEIGHT = 400;
const SCENE_NAMES = ['haul', 'engine', 'orbit', 'station'];
const PROJECTION_FIELDS = Array.from({ length: 16 }, (_, i) => `projection${i}`);
const DERIVATIVE_FIELDS = ['x', 'y', 'z', 'pitch', 'yaw', 'roll', 'fov', 'effectiveFovX', 'effectiveFovY'];

// These limits are intentionally conservative: a 20 degree camera rotation in
// one 60 Hz frame is a visible snap; a 60 degree velocity-direction change is
// a kink when even a near-stop incoming motion (0.3 m/s) turns into a fast
// outgoing move (30 m/s). The low incoming threshold prevents that case from
// disappearing behind a speed mask.
const LIMITS = {
  maxQuaternionStepDegPerFrame: 20,
  abruptDirectionDeg: 60,
  directionIncomingMinSpeedMPerFrame: 0.005,
  directionOutgoingMinSpeedMPerFrame: 0.5,
  downwardStepMPerFrame: 0.25,
  downwardVelocityChangeMPerFrame2: 0.30,
  downwardAccelerationMPerFrame2: 1.0,
  robustWindowFrames: 10,
  robustMadMultiplier: 8,
  minimumDownwardOutlierMPerFrame: 0.25,
  minimumDownwardAccelOutlierMPerFrame2: 0.5,
  minimumHorizontalReversalSpeedMPerFrame: 0.08,
  fastHorizontalReversalGapFrames: 4,
  fastHorizontalReversalExcursionM: 0.25,
  sCurveWindowFrames: 96,
  sCurveWindowStride: 12,
  sCurveMinChordM: 6,
  sCurveMinLateralStepM: .06,
  sCurveMinExcursionM: .65,
  sCurveMinLegFrames: 5,
  maxEffectiveFovStepDegPerFrame: 4,
  localAngularDeadbandDegPerFrame: 0.005,
  localAngularNoiseFloorDeg: 0.40,
  localAngularMinLegFrames: 5,
  localYawOscillationMinExcursionDeg: 5.0,
  localYawOscillationMaxGapSeconds: 0.50,
  localYawOscillationMaxMiddleLegSeconds: 3.5,
  localYawOscillationMinPeakRateDegPerSecond: 5.0,
  localRollOscillationMinExcursionDeg: 4.0,
  localRollOscillationMaxGapSeconds: 0.50,
  localRollOscillationMaxMiddleLegSeconds: 3.5,
  localRollOscillationMinPeakRateDegPerSecond: 4.0,
  orbitRadialWindowStartSec: 31.0,
  orbitRadialWindowEndSec: 43.0,
  orbitMinRadialRateMPerSecond: 0.0,
  orbitFovBreathingWindowStartSec: 33.5,
  orbitFovBreathingWindowEndSec: 38.5,
  orbitFovReboundWindowEndSec: 41.0,
  orbitMaxFovDipDeg: 2.0,
  orbitMaxTranslationTurnDeg: 15.0,
  orbitTurnMinSpeedMPerFrame: 0.005,
  stationMaxQuaternionStepDegPerFrame: 1.5,
};

function parseArgs(argv) {
  const options = { baseline: null, window: null, csv: null, report: null, policy: null, scanRoot: scriptRoot, wholeFilmLock: false, frozenBranches: null };
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith('--')) {
      positional.push(arg);
      continue;
    }
    const equal = arg.indexOf('=');
    const key = equal >= 0 ? arg.slice(2, equal) : arg.slice(2);
    let value = equal >= 0 ? arg.slice(equal + 1) : null;
    if (value === null && ['baseline', 'window', 'csv', 'report', 'policy', 'scan-root', 'frozen-branches'].includes(key) && argv[i + 1] && !argv[i + 1].startsWith('--')) {
      value = argv[++i];
    }
    if (key === 'baseline') options.baseline = value;
    else if (key === 'window') options.window = value;
    else if (key === 'csv') options.csv = value ?? '';
    else if (key === 'report') options.report = value ?? '';
    else if (key === 'policy') options.policy = value;
    else if (key === 'scan-root') options.scanRoot = value;
    else if (key === 'frozen-branches') options.frozenBranches = value ? value.split(',').map(s => s.trim()).filter(Boolean) : [];
    else if (key === 'whole-film-lock') options.wholeFilmLock = true;
    else if (key === 'help' || key === 'h') options.help = true;
    else throw new Error(`Unknown argument: ${arg}`);
  }
  if (positional.length) throw new Error(`Unexpected positional arguments: ${positional.join(' ')}`);
  return options;
}

function usage() {
  return [
    'Usage: node scripts/check-film-motion.mjs [options]',
    '  --baseline=<unpacked-project-root>  Compare frozen poses outside the allowed window',
    '  --window=<start>:<end>              Exempt only the haul camera inside this inclusive interval',
    '  --frozen-branches=<a,b,...>         Require bit-exact baseline lock on only these branches (e.g. haul,orbit)',
    '  --csv[=<path>]                      Write one row per active scene and 60 Hz frame',
    '  --report[=<path>]                   Write structured JSON evidence',
    '  --policy=<path>                      Apply an explicit release debt policy; requires --baseline',
    '  --whole-film-lock                    Compare every active camera sample, including the haul edit window',
    '  --scan-root=<project-root>          Scan a project root instead of this script\'s root',
  ].join('\n');
}

function splitRoot(value) {
  return resolve(value);
}

function parseWindow(value) {
  if (!value) return null;
  const match = value.match(/^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*[:,/]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$/);
  if (!match) throw new Error(`Invalid --window '${value}'. Use START:END in seconds.`);
  const start = Number(match[1]), end = Number(match[2]);
  if (!(Number.isFinite(start) && Number.isFinite(end) && start <= end)) throw new Error(`Invalid --window '${value}'.`);
  return { start, end };
}

function absoluteModule(root, relativePath) {
  return pathToFileURL(resolve(root, relativePath)).href;
}

async function loadThree(root) {
  const candidates = [
    resolve(root, 'node_modules/three/build/three.module.js'),
    resolve(root, 'node_modules/three/build/three.cjs'),
  ];
  const path = candidates.find(candidate => candidate.endsWith('.js'));
  return import(pathToFileURL(path).href);
}

function parseArrayAfter(source, expression) {
  const start = source.search(expression);
  if (start < 0) return null;
  const open = source.indexOf('[', start);
  let depth = 0, quote = null, lineComment = false, blockComment = false;
  for (let i = open; i < source.length; i++) {
    const ch = source[i], next = source[i + 1];
    if (lineComment) { if (ch === '\n') lineComment = false; continue; }
    if (blockComment) { if (ch === '*' && next === '/') { blockComment = false; i++; } continue; }
    if (quote) {
      if (ch === '\\') i++;
      else if (ch === quote) quote = null;
      continue;
    }
    if (ch === '/' && next === '/') { lineComment = true; i++; continue; }
    if (ch === '/' && next === '*') { blockComment = true; i++; continue; }
    if (ch === '"' || ch === "'" || ch === '`') { quote = ch; continue; }
    if (ch === '[') depth++;
    if (ch === ']') {
      depth--;
      if (depth === 0) return source.slice(open, i + 1);
    }
  }
  throw new Error(`Could not read array after ${expression}`);
}

async function importJoinsFromSource(root) {
  const filmPath = resolve(root, 'src/film.js');
  const source = await readFile(filmPath, 'utf8');
  const raw = parseArrayAfter(source, /\b(?:const|let)\s+(?:filmJoins|joins)\s*=/);
  if (!raw) throw new Error(`Could not find joins in ${filmPath}`);
  const dollyRoute = await import(absoluteModule(root, 'src/dolly-route.js'));
  const expression = raw.replace(/\bdollyEnd\b/g, String(dollyRoute.dollyEnd));
  const joins = JSON.parse(expression);
  if (!Array.isArray(joins) || joins.some(join => !Array.isArray(join) || join.length !== 2 || !join.every(Number.isFinite))) {
    throw new Error(`Film joins in ${filmPath} did not resolve to finite [start,end] pairs`);
  }
  return joins;
}

async function createFromFilmExports(root, { allowAdapter = false } = {}) {
  const filmModule = await import(absoluteModule(root, 'src/film.js'));
  let scenes = null;
  let joins = filmModule.filmJoins;
  let sourceKind = 'createFilmScenes';
  if (typeof filmModule.createFilmScenes === 'function') {
    scenes = filmModule.createFilmScenes();
  } else if (allowAdapter) {
    sourceKind = 'constructor adapter';
    const constructors = await Promise.all([
      import(absoluteModule(root, 'src/haul-scene.js')),
      import(absoluteModule(root, 'src/engine.js')),
      import(absoluteModule(root, 'src/orbit.js')),
      import(absoluteModule(root, 'src/station.js')),
    ]);
    scenes = [
      constructors[0].haulScene(), constructors[1].engineScene(),
      constructors[2].orbitScene(), constructors[3].stationScene(),
    ];
  } else {
    throw new Error(`${root}/src/film.js does not export createFilmScenes()`);
  }
  if (!Array.isArray(scenes)) throw new Error(`createFilmScenes() in ${root} must return the runtime scene array`);
  if (!Array.isArray(joins)) joins = await importJoinsFromSource(root);
  const rows = scenes.map((scene, index) => {
    if (!scene?.camera || !scene?.world || typeof scene?.seek !== 'function') {
      throw new Error(`Scene ${index} from ${root}/src/film.js must have camera, world, and seek()`);
    }
    return { name: SCENE_NAMES[index] ?? `scene${index}`, camera: scene.camera, world: scene.world, seek: scene.seek };
  });
  if (rows.length !== 4) throw new Error(`${sourceKind} from ${root} returned ${rows.length} scenes, expected 4`);
  return { root, scenes: rows, joins, sourceKind };
}

async function readWindowFromHaulPath(root) {
  const module = await import(absoluteModule(root, 'src/haul-path.js'));
  if (Number.isFinite(module.haulCameraWindow?.start) && Number.isFinite(module.haulCameraWindow?.end)) {
    return { start: module.haulCameraWindow.start, end: module.haulCameraWindow.end, source: 'haulCameraWindow export' };
  }
  if (Number.isFinite(module.quarryEntryStart) && Number.isFinite(module.quarryPitchJoin)) {
    return { start: module.quarryEntryStart, end: module.quarryPitchJoin, source: 'haul-path exports' };
  }
  const source = await readFile(resolve(root, 'src/haul-path.js'), 'utf8');
  const entry = source.match(/\b(?:const|let)\s+(?:entryStart|quarryEntryStart)\s*=\s*([\d.]+)/);
  const join = source.match(/\b(?:const|let)\s+(?:collarJoin|quarryPitchJoin)\s*=\s*([\d.]+)/);
  if (!entry || !join) return null;
  return { start: Number(entry[1]), end: Number(join[1]), source: 'haul-path declaration adapter' };
}

async function readStage3Frame(root) {
  const module = await import(absoluteModule(root, 'src/haul-path.js'));
  const frame = module.stage3Frame;
  if (!frame?.origin || !Number.isFinite(frame.yaw) || !Number.isFinite(frame.scale)) return null;
  return { origin: frame.origin.toArray(), yaw: frame.yaw, scale: frame.scale };
}

function frameTime(frame, fps) { return frame / fps; }

function activeSceneIndexes(frame, fps, joins, sceneCount) {
  const t = frameTime(frame, fps);
  let index = 0;
  while (index < joins.length && t >= joins[index][1]) index++;
  const active = [index];
  const join = joins[index];
  if (join && t > join[0] && index + 1 < sceneCount) active.push(index + 1);
  return active;
}

function vectorArray(vector) { return [vector.x, vector.y, vector.z]; }

function getSnapshot(THREE, scene, frame, fps) {
  const t = frameTime(frame, fps);
  scene.seek(t, WIDTH / HEIGHT, HEIGHT);
  scene.world.updateMatrixWorld(true);
  scene.camera.updateMatrixWorld(true);
  const worldPosition = scene.camera.getWorldPosition(scene.camera.position.clone());
  const worldQuaternion = scene.camera.getWorldQuaternion(scene.camera.quaternion.clone()).normalize();
  const euler = new THREE.Euler().setFromQuaternion(worldQuaternion, 'YXZ');
  const pitch = THREE.MathUtils.radToDeg(euler.x);
  const yaw = THREE.MathUtils.radToDeg(euler.y);
  const roll = THREE.MathUtils.radToDeg(euler.z);
  const projection = scene.camera.projectionMatrix.elements.slice();
  const effectiveFov = (scale, offset) => THREE.MathUtils.radToDeg(
    Math.atan((1 + offset) / scale) - Math.atan((-1 + offset) / scale));
  const camera = scene.camera;
  return {
    frame, t, branch: scene.name,
    x: worldPosition.x, y: worldPosition.y, z: worldPosition.z,
    qx: worldQuaternion.x, qy: worldQuaternion.y, qz: worldQuaternion.z, qw: worldQuaternion.w,
    pitch, yaw, roll, fov: camera.fov, aspect: camera.aspect, near: camera.near, far: camera.far,
    effectiveFovX: effectiveFov(projection[0], projection[8]),
    effectiveFovY: effectiveFov(projection[5], projection[9]),
    zoom: camera.zoom, filmGauge: camera.filmGauge, filmOffset: camera.filmOffset,
    focus: camera.focus ?? null,
    ...Object.fromEntries(PROJECTION_FIELDS.map((field, i) => [field, projection[i]])),
  };
}

function isFiniteSnapshot(row) {
  return [row.x, row.y, row.z, row.qx, row.qy, row.qz, row.qw, row.pitch, row.yaw, row.roll,
    row.fov, row.effectiveFovX, row.effectiveFovY, row.aspect, row.near, row.far, row.zoom, row.filmGauge, row.filmOffset,
    ...PROJECTION_FIELDS.map(field => row[field])].every(Number.isFinite);
}

function wrapDegrees(value) {
  let wrapped = value;
  while (wrapped > 180) wrapped -= 360;
  while (wrapped < -180) wrapped += 360;
  return wrapped;
}

function unwrapRows(rows, field) {
  if (!rows.length) return [];
  const result = [rows[0][field]];
  for (let i = 1; i < rows.length; i++) result.push(result[i - 1] + wrapDegrees(rows[i][field] - rows[i - 1][field]));
  return result;
}

function makeDerivatives(values) {
  const n = values.length;
  const rate = Array(n).fill(null), acceleration = Array(n).fill(null);
  if (n >= 2) {
    for (let i = 0; i < n - 1; i++) rate[i] = values[i + 1] - values[i];
    rate[n - 1] = values[n - 1] - values[n - 2];
  }
  if (n >= 3) {
    acceleration[0] = values[2] - 2 * values[1] + values[0];
    for (let i = 1; i < n - 1; i++) acceleration[i] = values[i + 1] - 2 * values[i] + values[i - 1];
    acceleration[n - 1] = values[n - 1] - 2 * values[n - 2] + values[n - 3];
  }
  return { rate, acceleration };
}

function median(values) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function robustCenterScale(values) {
  const center = median(values);
  const mad = median(values.map(value => Math.abs(value - center)));
  return { center, scale: mad * 1.4826 };
}

function localValues(values, index, radius, excludeCenter = true) {
  const selected = [];
  for (let i = Math.max(0, index - radius); i <= Math.min(values.length - 1, index + radius); i++) {
    if (excludeCenter && i === index) continue;
    if (Number.isFinite(values[i])) selected.push(values[i]);
  }
  return selected;
}

function quaternionStepDeg(a, b) {
  let bx = b.qx, by = b.qy, bz = b.qz, bw = b.qw;
  const dot = a.qx * bx + a.qy * by + a.qz * bz + a.qw * bw;
  if (dot < 0) { bx = -bx; by = -by; bz = -bz; bw = -bw; }
  const rx = a.qw * bx - a.qx * bw - a.qy * bz + a.qz * by;
  const ry = a.qw * by + a.qx * bz - a.qy * bw - a.qz * bx;
  const rz = a.qw * bz - a.qx * by + a.qy * bx - a.qz * bw;
  const rw = a.qw * bw + a.qx * bx + a.qy * by + a.qz * bz;
  return 2 * Math.atan2(Math.hypot(rx, ry, rz), Math.abs(rw)) * 180 / Math.PI;
}

function localAngularStepDeg(a, b) {
  let bx = b.qx, by = b.qy, bz = b.qz, bw = b.qw;
  const dot = a.qx * bx + a.qy * by + a.qz * bz + a.qw * bw;
  if (dot < 0) { bx = -bx; by = -by; bz = -bz; bw = -bw; }
  const rx = a.qw * bx - a.qx * bw - a.qy * bz + a.qz * by;
  const ry = a.qw * by + a.qx * bz - a.qy * bw - a.qz * bx;
  const rz = a.qw * bz - a.qx * by + a.qy * bx - a.qz * bw;
  const rw = a.qw * bw + a.qx * bx + a.qy * by + a.qz * bz;
  const vmag = Math.hypot(rx, ry, rz);
  if (vmag < 1e-12) return { lx: 0, ly: 0, lz: 0 };
  const angleDeg = 2 * Math.atan2(vmag, Math.abs(rw)) * 180 / Math.PI * (rw < 0 ? -1 : 1);
  return { lx: angleDeg * rx / vmag, ly: angleDeg * ry / vmag, lz: angleDeg * rz / vmag };
}

function detectLocalAngularOscillations(rows, stepsDegPerFrame, fps, {
  type, minExcursionDeg, maxGapSeconds, maxMiddleLegSeconds, minPeakRateDegPerSecond,
}) {
  const runs = [];
  let cur = null;
  for (let i = 1; i < rows.length; i++) {
    const val = stepsDegPerFrame[i];
    if (!Number.isFinite(val) || Math.abs(val) < LIMITS.localAngularDeadbandDegPerFrame) continue;
    const sign = Math.sign(val);
    const absRateDegPerSec = Math.abs(val) * fps;
    if (cur && cur.sign === sign) {
      cur.end = i;
      cur.steps++;
      cur.excursion += Math.abs(val);
      cur.peakRate = Math.max(cur.peakRate, absRateDegPerSec);
    } else {
      cur = { sign, start: i, end: i, steps: 1, excursion: Math.abs(val), peakRate: absRateDegPerSec };
      runs.push(cur);
    }
  }
  const significant = runs.filter(r => r.excursion >= LIMITS.localAngularNoiseFloorDeg && r.steps >= LIMITS.localAngularMinLegFrames);
  const merged = [];
  for (const run of significant) {
    if (merged.length && merged.at(-1).sign === run.sign) {
      const prev = merged.at(-1);
      prev.end = run.end;
      prev.steps += run.steps;
      prev.excursion += run.excursion;
      prev.peakRate = Math.max(prev.peakRate, run.peakRate);
    } else {
      merged.push({ ...run });
    }
  }
  const matches = [];
  for (let i = 0; i + 2 < merged.length; i++) {
    const [a, b, c] = [merged[i], merged[i + 1], merged[i + 2]];
    if (a.sign === b.sign || b.sign === c.sign) continue;
    if (Math.min(a.excursion, b.excursion, c.excursion) < minExcursionDeg) continue;
    const gapAB = rows[b.start].t - rows[a.end].t;
    const gapBC = rows[c.start].t - rows[b.end].t;
    const middleDur = rows[b.end].t - rows[b.start].t;
    if (gapAB > maxGapSeconds || gapBC > maxGapSeconds) continue;
    if (middleDur > maxMiddleLegSeconds) continue;
    if (b.peakRate < minPeakRateDegPerSecond) continue;
    matches.push({
      type,
      branch: rows[0].branch,
      frame: rows[b.start].frame,
      t: rows[b.start].t,
      fromFrame: rows[a.start].frame,
      toFrame: rows[c.end].frame,
      fromTime: rows[a.start].t,
      toTime: rows[c.end].t,
      value: b.excursion,
      unit: 'deg',
      excursionsDeg: [a.sign * a.excursion, b.sign * b.excursion, c.sign * c.excursion],
      gapsSeconds: [gapAB, gapBC],
      middleDurationSeconds: middleDur,
      middlePeakRateDegPerSecond: b.peakRate,
    });
  }
  return matches;
}

function directionAngleDeg(a, b) {
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const ma = Math.hypot(...a), mb = Math.hypot(...b);
  if (ma < 1e-9 || mb < 1e-9) return null;
  return { angle: Math.acos(Math.max(-1, Math.min(1, dot / (ma * mb)))) * 180 / Math.PI, incomingSpeed: ma, outgoingSpeed: mb };
}

function transformToStage3Local(position, frame) {
  if (!frame) return null;
  const dx = position[0] - frame.origin[0], dy = position[1] - frame.origin[1], dz = position[2] - frame.origin[2];
  const c = Math.cos(frame.yaw), s = Math.sin(frame.yaw);
  return [(c * dx - s * dz) / frame.scale, dy / frame.scale, (s * dx + c * dz) / frame.scale];
}

function detectHorizontalSBends(rows) {
  const matches = [];
  const { sCurveWindowFrames: size, sCurveWindowStride: stride } = LIMITS;
  for (let start = 0; start + size < rows.length; start += stride) {
    const from = rows[start], to = rows[start + size];
    const dx = to.x - from.x, dz = to.z - from.z;
    const chord = Math.hypot(dx, dz);
    if (!Number.isFinite(chord) || chord < LIMITS.sCurveMinChordM) continue;
    const lateralLimit = Math.max(LIMITS.sCurveMinLateralStepM, .10 * chord / size);
    let travel = 0;
    const runs = [];
    for (let i = start; i < start + size; i++) {
      const a = rows[i], b = rows[i + 1];
      const x = b.x - a.x, z = b.z - a.z;
      travel += Math.hypot(x, z);
      const lateral = (dz * x - dx * z) / chord;
      if (Math.abs(lateral) < lateralLimit || !Number.isFinite(lateral)) continue;
      const sign = Math.sign(lateral);
      if (runs.at(-1)?.sign === sign) {
        runs.at(-1).steps++;
        runs.at(-1).excursion += Math.abs(lateral);
        runs.at(-1).end = b;
      } else runs.push({ sign, start: a, end: b, steps: 1, excursion: Math.abs(lateral) });
    }
    if (travel > 1.25 * chord) continue;
    for (let i = 0; i + 2 < runs.length; i++) {
      const legs = runs.slice(i, i + 3);
      if (!legs.every(leg => leg.steps >= LIMITS.sCurveMinLegFrames && leg.excursion >= LIMITS.sCurveMinExcursionM)) continue;
      const [a, b, c] = legs;
      if (matches.at(-1)?.toFrame >= a.start.frame) continue;
      matches.push({ type: 'horizontal_s_bend', branch: from.branch, frame: b.start.frame, t: b.start.t,
        fromFrame: a.start.frame, toFrame: c.end.frame, fromTime: a.start.t, toTime: c.end.t,
        excursionsM: legs.map(leg => leg.sign * leg.excursion), chordM: chord });
    }
  }
  return matches;
}

function analyseBranch(rows, stage3Frame, window) {
  const n = rows.length;
  const names = ['x', 'y', 'z'];
  const channels = Object.fromEntries(names.map(field => [field, rows.map(row => row[field])]));
  for (const field of ['pitch', 'yaw', 'roll']) channels[field] = unwrapRows(rows, field);
  for (const field of ['fov', 'effectiveFovX', 'effectiveFovY']) channels[field] = rows.map(row => row[field]);
  const derivatives = Object.fromEntries(Object.entries(channels).map(([field, values]) => [field, makeDerivatives(values)]));
  const local = rows.map(row => transformToStage3Local([row.x, row.y, row.z], stage3Frame));
  const localX = local.map(value => value?.[0] ?? null);
  const localXRate = makeDerivatives(localX.map(value => value ?? NaN)).rate;
  const velocity = rows.map((_, i) => names.map(field => derivatives[field].rate[i] ?? NaN));
  const accelerations = rows.map((_, i) => names.map(field => derivatives[field].acceleration[i] ?? NaN));
  const turnAngle = Array(n).fill(null);
  const turnSpeed = Array(n).fill(null);
  for (let i = 1; i < n; i++) {
    const turn = directionAngleDeg(velocity[i - 1], velocity[i]);
    if (turn) {
      turnAngle[i] = turn.angle;
      turnSpeed[i] = { incoming: turn.incomingSpeed, outgoing: turn.outgoingSpeed };
    }
  }
  const qStep = Array(n).fill(null);
  const localYawStep = Array(n).fill(null);
  const localRollStep = Array(n).fill(null);
  for (let i = 1; i < n; i++) {
    qStep[i] = quaternionStepDeg(rows[i - 1], rows[i]);
    const localStep = localAngularStepDeg(rows[i - 1], rows[i]);
    localYawStep[i] = localStep.ly;
    localRollStep[i] = localStep.lz;
  }

  const anomalies = [
    ...detectHorizontalSBends(rows),
    ...detectLocalAngularOscillations(rows, localYawStep, DEFAULT_FPS, {
      type: 'local_yaw_oscillation',
      minExcursionDeg: LIMITS.localYawOscillationMinExcursionDeg,
      maxGapSeconds: LIMITS.localYawOscillationMaxGapSeconds,
      maxMiddleLegSeconds: LIMITS.localYawOscillationMaxMiddleLegSeconds,
      minPeakRateDegPerSecond: LIMITS.localYawOscillationMinPeakRateDegPerSecond,
    }),
    ...detectLocalAngularOscillations(rows, localRollStep, DEFAULT_FPS, {
      type: 'local_roll_oscillation',
      minExcursionDeg: LIMITS.localRollOscillationMinExcursionDeg,
      maxGapSeconds: LIMITS.localRollOscillationMaxGapSeconds,
      maxMiddleLegSeconds: LIMITS.localRollOscillationMaxMiddleLegSeconds,
      minPeakRateDegPerSecond: LIMITS.localRollOscillationMinPeakRateDegPerSecond,
    }),
  ];
  for (let i = 0; i < n; i++) {
    const row = rows[i];
    if (!isFiniteSnapshot(row)) anomalies.push({ type: 'non_finite_pose_or_projection', branch: row.branch, frame: row.frame, t: row.t });
    const qStepLimit = row.branch === 'station'
      ? LIMITS.stationMaxQuaternionStepDegPerFrame
      : LIMITS.maxQuaternionStepDegPerFrame;
    if (qStep[i] !== null && qStep[i] > qStepLimit) {
      anomalies.push({ type: 'harsh_orientation_step', branch: row.branch, frame: row.frame, t: row.t,
        value: qStep[i], limit: qStepLimit, unit: 'deg/frame' });
    }
    for (const axis of ['effectiveFovX', 'effectiveFovY']) {
      const rate = derivatives[axis].rate[i];
      if (Math.abs(rate) > LIMITS.maxEffectiveFovStepDegPerFrame) {
        anomalies.push({ type: 'harsh_effective_fov_step', branch: row.branch, frame: row.frame, t: row.t,
          axis, value: rate, limit: LIMITS.maxEffectiveFovStepDegPerFrame, unit: 'deg/frame' });
      }
    }
    if (turnAngle[i] !== null && turnAngle[i] > LIMITS.abruptDirectionDeg &&
        turnSpeed[i].incoming >= LIMITS.directionIncomingMinSpeedMPerFrame &&
        turnSpeed[i].outgoing >= LIMITS.directionOutgoingMinSpeedMPerFrame) {
      anomalies.push({ type: 'abrupt_translation_direction', branch: row.branch, frame: row.frame, t: row.t,
        value: turnAngle[i], limit: LIMITS.abruptDirectionDeg, unit: 'deg',
        incomingSpeedMPerFrame: turnSpeed[i].incoming, outgoingSpeedMPerFrame: turnSpeed[i].outgoing });
    }

    const yRate = derivatives.y.rate[i];
    if (yRate !== null && yRate < -LIMITS.downwardStepMPerFrame) {
      const previousYRate = i > 0 ? derivatives.y.rate[i - 1] : null;
      const neighborhood = localValues(derivatives.y.rate, i, LIMITS.robustWindowFrames);
      const { center, scale } = robustCenterScale(neighborhood);
      const excess = center - yRate;
      const downwardOnset = Number.isFinite(previousYRate) && previousYRate - yRate >= LIMITS.downwardVelocityChangeMPerFrame2;
      const isolatedDrop = excess > Math.max(LIMITS.minimumDownwardOutlierMPerFrame, LIMITS.robustMadMultiplier * scale);
      if (downwardOnset || isolatedDrop) {
        anomalies.push({ type: 'downward_velocity_spike', branch: row.branch, frame: row.frame, t: row.t,
          value: yRate, previousRate: previousYRate,
          velocityChangeMPerFrame2: Number.isFinite(previousYRate) ? previousYRate - yRate : null,
          localMedian: center, localRobustScale: scale, onset: downwardOnset, isolatedDrop, unit: 'm/frame' });
      }
    }
    const yAccel = derivatives.y.acceleration[i];
    if (yAccel !== null && yAccel < -LIMITS.downwardAccelerationMPerFrame2) {
      const neighborhood = localValues(derivatives.y.acceleration, i, LIMITS.robustWindowFrames);
      const { center, scale } = robustCenterScale(neighborhood);
      const excess = center - yAccel;
      if (excess > Math.max(LIMITS.minimumDownwardAccelOutlierMPerFrame2, LIMITS.robustMadMultiplier * scale)) {
        anomalies.push({ type: 'downward_acceleration_spike', branch: row.branch, frame: row.frame, t: row.t,
          value: yAccel, localMedian: center, localRobustScale: scale, unit: 'm/frame^2' });
      }
    }
  }

  const horizontalReversals = [];
  let orbitMinRadialRateMPerSecond = null;
  let orbitMaxFovDipDeg = null;
  if (rows[0]?.branch === 'orbit') {
    // 1. Radial altitude monotonicity across 31.0-43.0s (dr/dt >= 0, no plunge toward Earth)
    let retreatRun = null;
    const flushRetreat = () => {
      if (!retreatRun) return;
      anomalies.push({
        type: 'orbit_radial_retreat',
        branch: 'orbit',
        frame: retreatRun.minFrame,
        t: retreatRun.minTime,
        fromFrame: retreatRun.fromFrame,
        toFrame: retreatRun.toFrame,
        fromTime: retreatRun.fromTime,
        toTime: retreatRun.toTime,
        value: retreatRun.minDrPerSec,
        limit: LIMITS.orbitMinRadialRateMPerSecond,
        unit: 'm/s',
      });
      retreatRun = null;
    };
    for (let i = 1; i < n; i++) {
      const row = rows[i];
      if (row.t < LIMITS.orbitRadialWindowStartSec || row.t > LIMITS.orbitRadialWindowEndSec) {
        flushRetreat();
        continue;
      }
      const rPrev = Math.hypot(rows[i - 1].x, rows[i - 1].y, rows[i - 1].z);
      const rCur = Math.hypot(row.x, row.y, row.z);
      const drPerSec = (rCur - rPrev) * DEFAULT_FPS;
      if (orbitMinRadialRateMPerSecond === null || drPerSec < orbitMinRadialRateMPerSecond) {
        orbitMinRadialRateMPerSecond = drPerSec;
      }
      if (drPerSec < LIMITS.orbitMinRadialRateMPerSecond - 1e-6) {
        if (!retreatRun) {
          retreatRun = { fromFrame: row.frame, toFrame: row.frame, fromTime: row.t, toTime: row.t, minFrame: row.frame, minTime: row.t, minDrPerSec: drPerSec };
        } else {
          retreatRun.toFrame = row.frame;
          retreatRun.toTime = row.t;
          if (drPerSec < retreatRun.minDrPerSec) {
            retreatRun.minDrPerSec = drPerSec;
            retreatRun.minFrame = row.frame;
            retreatRun.minTime = row.t;
          }
        }
      } else {
        flushRetreat();
      }
    }
    flushRetreat();

    // 2. Apparent zoom-in / effective FOV reverse breathing across 33.5-38.5s
    let peakFovY = -Infinity, peakFrame = null, peakTime = null;
    let worstDip = 0, troughIndex = -1, troughPeakFrame = null, troughPeakTime = null, troughFovY = null;
    for (let i = 0; i < n; i++) {
      const row = rows[i];
      if (row.t < LIMITS.orbitFovBreathingWindowStartSec || row.t > LIMITS.orbitFovBreathingWindowEndSec) continue;
      if (row.effectiveFovY > peakFovY) {
        peakFovY = row.effectiveFovY;
        peakFrame = row.frame;
        peakTime = row.t;
      }
      const dip = peakFovY - row.effectiveFovY;
      if (dip > worstDip) {
        worstDip = dip;
        troughIndex = i;
        troughPeakFrame = peakFrame;
        troughPeakTime = peakTime;
        troughFovY = row.effectiveFovY;
      }
    }
    orbitMaxFovDipDeg = worstDip;
    if (troughIndex >= 0 && worstDip > LIMITS.orbitMaxFovDipDeg) {
      let maxAfter = troughFovY, reboundFrame = rows[troughIndex].frame, reboundTime = rows[troughIndex].t;
      for (let j = troughIndex + 1; j < n; j++) {
        if (rows[j].t > LIMITS.orbitFovReboundWindowEndSec) break;
        if (rows[j].effectiveFovY > maxAfter) {
          maxAfter = rows[j].effectiveFovY;
          reboundFrame = rows[j].frame;
          reboundTime = rows[j].t;
        }
      }
      const rebound = maxAfter - troughFovY;
      if (rebound > LIMITS.orbitMaxFovDipDeg) {
        anomalies.push({
          type: 'orbit_fov_reverse_breathing',
          branch: 'orbit',
          frame: rows[troughIndex].frame,
          t: rows[troughIndex].t,
          fromFrame: troughPeakFrame,
          toFrame: reboundFrame,
          fromTime: troughPeakTime,
          toTime: reboundTime,
          value: worstDip,
          reboundDeg: rebound,
          troughFovYDeg: troughFovY,
          limit: LIMITS.orbitMaxFovDipDeg,
          unit: 'deg',
        });
      }
    }

    // 3. Tighter orbit translation direction kink gate (prevents 69 deg kinks)
    for (let i = 1; i < n; i++) {
      const row = rows[i];
      if (turnAngle[i] !== null && turnAngle[i] > LIMITS.orbitMaxTranslationTurnDeg &&
          turnSpeed[i].incoming >= LIMITS.orbitTurnMinSpeedMPerFrame &&
          turnSpeed[i].outgoing >= LIMITS.orbitTurnMinSpeedMPerFrame) {
        anomalies.push({
          type: 'orbit_abrupt_translation_turn',
          branch: 'orbit',
          frame: row.frame,
          t: row.t,
          value: turnAngle[i],
          limit: LIMITS.orbitMaxTranslationTurnDeg,
          unit: 'deg',
          incomingSpeedMPerFrame: turnSpeed[i].incoming,
          outgoingSpeedMPerFrame: turnSpeed[i].outgoing,
        });
      }
    }
  }
  if (stage3Frame && window && rows[0]?.branch === 'haul') {
    const relevant = rows.map((row, i) => ({ row, i, vx: localXRate[i] }))
      .filter(item => item.row.t >= window.start && item.row.t <= window.end && Number.isFinite(item.vx));
    let previous = null;
    for (const item of relevant) {
      if (Math.abs(item.vx) < LIMITS.minimumHorizontalReversalSpeedMPerFrame) continue;
      if (previous && Math.sign(previous.vx) !== Math.sign(item.vx)) {
        const gapFrames = item.row.frame - previous.row.frame;
        const excursion = Math.abs(localX[item.i] - localX[previous.i]);
        const reversal = {
          branch: 'haul', fromFrame: previous.row.frame, toFrame: item.row.frame,
          fromTime: previous.row.t, toTime: item.row.t, fromLocalXSpeedMPerFrame: previous.vx,
          toLocalXSpeedMPerFrame: item.vx, gapFrames, excursionM: excursion,
          fast: gapFrames <= LIMITS.fastHorizontalReversalGapFrames && excursion >= LIMITS.fastHorizontalReversalExcursionM,
        };
        horizontalReversals.push(reversal);
        if (reversal.fast) anomalies.push({ type: 'fast_horizontal_local_corridor_reversal', ...reversal });
      }
      previous = item;
    }
  }

  const derivedRows = rows.map((row, i) => {
    const values = { ...row, stage3LocalX: localX[i], stage3LocalY: local[i]?.[1] ?? null, stage3LocalZ: local[i]?.[2] ?? null,
      quaternionStepDegPerFrame: qStep[i], translationTurnDeg: turnAngle[i] };
    for (const [field, derivative] of Object.entries(derivatives)) {
      values[`${field}RatePerFrame`] = derivative.rate[i];
      values[`${field}AccelPerFrame2`] = derivative.acceleration[i];
    }
    values.stage3LocalXRatePerFrame = localXRate[i];
    values.accelerationMagnitudeMPerFrame2 = Math.hypot(...accelerations[i]);
    return values;
  });

  const maxima = {};
  for (const field of DERIVATIVE_FIELDS) {
    const values = derivatives[field].rate.filter(Number.isFinite);
    const accels = derivatives[field].acceleration.filter(Number.isFinite);
    maxima[`${field}RateAbsPerFrame`] = values.length ? Math.max(...values.map(Math.abs)) : null;
    maxima[`${field}AccelAbsPerFrame2`] = accels.length ? Math.max(...accels.map(Math.abs)) : null;
  }
  maxima.quaternionStepDegPerFrame = qStep.filter(Number.isFinite).length ? Math.max(...qStep.filter(Number.isFinite)) : null;
  maxima.translationTurnDeg = turnAngle.filter(Number.isFinite).length ? Math.max(...turnAngle.filter(Number.isFinite)) : null;
  maxima.accelerationMagnitudeMPerFrame2 = derivedRows.length ? Math.max(...derivedRows.map(row => row.accelerationMagnitudeMPerFrame2).filter(Number.isFinite)) : null;
  if (orbitMinRadialRateMPerSecond !== null) maxima.orbitMinRadialRateMPerSecond = orbitMinRadialRateMPerSecond;
  if (orbitMaxFovDipDeg !== null) maxima.orbitMaxFovDipDeg = orbitMaxFovDipDeg;
  return { rows: derivedRows, anomalies, horizontalReversals, maxima };
}

async function sampleProject(project, { fps, frameCount, stage3Frame, window }) {
  const byBranch = new Map(project.scenes.map(scene => [scene.name, []]));
  const activeByFrame = new Map();
  const three = await loadThree(project.root);
  const started = performance.now();
  for (let frame = 0; frame < frameCount; frame++) {
    const indexes = activeSceneIndexes(frame, fps, project.joins, project.scenes.length);
    activeByFrame.set(frame, indexes.map(index => project.scenes[index].name));
    for (const index of indexes) {
      const scene = project.scenes[index];
      byBranch.get(scene.name).push(getSnapshot(three, scene, frame, fps));
    }
  }
  const sampledMs = performance.now() - started;
  const branches = Object.fromEntries([...byBranch].map(([name, rows]) => [name, analyseBranch(rows, stage3Frame, window)]));
  const allAnomalies = Object.values(branches).flatMap(result => result.anomalies);
  const totalSamples = Object.values(branches).reduce((sum, result) => sum + result.rows.length, 0);
  return { branches, activeByFrame, allAnomalies, totalSamples, sampledMs };
}

const POSITION_FIELDS = ['x', 'y', 'z'];
const QUATERNION_FIELDS = ['qx', 'qy', 'qz', 'qw'];
const LENS_FIELDS = ['fov', 'aspect', 'near', 'far', 'zoom', 'filmGauge', 'filmOffset', 'focus'];
const CAMERA_FINGERPRINT_FIELDS = [...POSITION_FIELDS, ...QUATERNION_FIELDS, ...LENS_FIELDS,
  'effectiveFovX', 'effectiveFovY', ...PROJECTION_FIELDS];

function cameraFingerprint(sample) {
  const hash = createHash('sha256');
  for (const [frame, active] of sample.activeByFrame) hash.update(`frame:${frame}:${active.join('|')}\n`);
  for (const branch of SCENE_NAMES) {
    for (const row of sample.branches[branch]?.rows ?? []) {
      hash.update(JSON.stringify([branch, row.frame, ...CAMERA_FINGERPRINT_FIELDS.map(field => row[field])]));
      hash.update('\n');
    }
  }
  return hash.digest('hex');
}

function compareSnapshots(live, frozen) {
  const positionAbs = Math.max(...POSITION_FIELDS.map(field => Math.abs(live[field] - frozen[field])));
  const lensAbs = Math.max(...LENS_FIELDS.map(field => Math.abs(live[field] - frozen[field])));
  const projectionAbs = Math.max(...PROJECTION_FIELDS.map(field => Math.abs(live[field] - frozen[field])));
  const quaternionAbs = Math.max(...QUATERNION_FIELDS.map(field => Math.abs(live[field] - frozen[field])));
  const quaternionAngleDeg = quaternionAbs === 0 ? 0 : quaternionStepDeg(live, frozen);
  return { positionAbs, quaternionAbs, quaternionAngleDeg, lensAbs, projectionAbs };
}

function strictRegression(liveSample, frozenSample, window, { wholeFilmLock = false, frozenBranches = null } = {}) {
  const tolerances = { positionAbs: 0, quaternionAbs: 0, quaternionAngleDeg: 0, lensAbs: 0, projectionAbs: 0 };
  const frozenSet = Array.isArray(frozenBranches) && frozenBranches.length ? new Set(frozenBranches) : null;
  const frozenRows = new Map();
  for (const branch of Object.keys(frozenSample.branches)) {
    for (const row of frozenSample.branches[branch].rows) frozenRows.set(`${row.frame}:${branch}`, row);
  }
  const liveRows = new Map();
  for (const branch of Object.keys(liveSample.branches)) {
    for (const row of liveSample.branches[branch].rows) liveRows.set(`${row.frame}:${branch}`, row);
  }
  const failures = [];
  const mismatchedActiveFrames = [];
  const metrics = { wholeFilmLock, frozenBranches: frozenSet ? [...frozenSet] : null, checkedPairs: 0, allowedWindowPairs: 0, outsideWindowPairs: 0,
    maxOutsideWindow: { positionAbs: 0, quaternionAbs: 0, quaternionAngleDeg: 0, lensAbs: 0, projectionAbs: 0, frame: null, branch: null },
    maxAllowedWindowChange: { positionAbs: 0, quaternionAbs: 0, quaternionAngleDeg: 0, lensAbs: 0, projectionAbs: 0, frame: null, branch: null },
    maxDiffOutsideByField: {}, };
  for (const frame of liveSample.activeByFrame.keys()) {
    const liveNames = liveSample.activeByFrame.get(frame) ?? [];
    const frozenNames = frozenSample.activeByFrame.get(frame) ?? [];
    if (liveNames.join(',') !== frozenNames.join(',')) {
      mismatchedActiveFrames.push({ frame, time: frame / DEFAULT_FPS, live: liveNames, frozen: frozenNames });
    }
  }
  if (mismatchedActiveFrames.length) failures.push({ type: 'active_scene_set_mismatch', count: mismatchedActiveFrames.length, examples: mismatchedActiveFrames.slice(0, 8) });

  for (const [key, live] of liveRows) {
    const frozen = frozenRows.get(key);
    if (!frozen) {
      failures.push({ type: 'missing_frozen_frame', key });
      continue;
    }
    const isAllowed = frozenSet
      ? !frozenSet.has(live.branch)
      : (!wholeFilmLock && live.branch === 'haul' && window && live.t >= window.start && live.t <= window.end);
    const delta = compareSnapshots(live, frozen);
    metrics.checkedPairs++;
    const bucket = isAllowed ? metrics.maxAllowedWindowChange : metrics.maxOutsideWindow;
    if (isAllowed) metrics.allowedWindowPairs++;
    else metrics.outsideWindowPairs++;
    for (const [field, value] of Object.entries(delta)) {
      if (value > bucket[field]) {
        Object.assign(bucket, { [field]: value, frame: live.frame, branch: live.branch, time: live.t });
      }
      if (!isAllowed && value !== 0) {
        metrics.maxDiffOutsideByField[field] ??= { count: 0, max: 0, frame: null, branch: null, time: null };
        const record = metrics.maxDiffOutsideByField[field];
        record.count++;
        if (value > record.max) Object.assign(record, { max: value, frame: live.frame, branch: live.branch, time: live.t });
      }
    }
  }
  for (const [key] of frozenRows) if (!liveRows.has(key)) failures.push({ type: 'missing_live_frame', key });
  for (const [field, stats] of Object.entries(metrics.maxDiffOutsideByField)) {
    failures.push({ type: 'frozen_frame_regression', field, ...stats, tolerance: tolerances[field] });
  }
  return { status: failures.length ? 'FAIL' : 'PASS', tolerances, metrics, failures };
}

function stableJson(value) {
  if (Array.isArray(value)) return `[${value.map(stableJson).join(',')}]`;
  if (value && typeof value === 'object') {
    return `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}:${stableJson(value[key])}`).join(',')}}`;
  }
  return JSON.stringify(value);
}

function eventKey(event) {
  const base = `${event.branch}|${event.type}|${event.frame}`;
  return (event.type === 'horizontal_s_bend' || event.type === 'local_yaw_oscillation' || event.type === 'local_roll_oscillation'
    || event.type === 'orbit_radial_retreat' || event.type === 'orbit_fov_reverse_breathing')
    ? `${base}|${event.fromFrame}|${event.toFrame}` : base;
}

function eventSpan(event) {
  return (event.type === 'horizontal_s_bend' || event.type === 'local_yaw_oscillation' || event.type === 'local_roll_oscillation'
    || event.type === 'orbit_radial_retreat' || event.type === 'orbit_fov_reverse_breathing')
    ? [event.fromFrame, event.toFrame] : [event.frame, event.frame];
}

function severity(event) {
  if (Array.isArray(event.excursionsM)) return Math.max(...event.excursionsM.map(Math.abs));
  return Number.isFinite(event.value) ? Math.abs(event.value) : 0;
}

function policyExpectedEvents(policy) {
  const expected = [];
  for (const debt of policy.historicalDebtWindows ?? []) {
    for (const spec of debt.expectedEvents ?? []) {
      const frames = spec.frames ?? [spec.frame];
      for (const frame of frames) {
        expected.push({
          debtId: debt.id,
          debtWindow: debt,
          branch: spec.branch ?? debt.branch,
          type: spec.type,
          frame,
          fromFrame: spec.fromFrame,
          toFrame: spec.toFrame,
          key: eventKey({ branch: spec.branch ?? debt.branch, type: spec.type, frame,
            fromFrame: spec.fromFrame, toFrame: spec.toFrame }),
        });
      }
    }
  }
  return expected;
}

const FOCUSED_KINEMATIC_METRICS = {
  yawRateAbsDegPerSecond: { field: 'yawRatePerFrame', scale: fps => fps, mode: 'maxAbs', unit: 'deg/s' },
  yawAccelAbsDegPerSecondSquared: { field: 'yawAccelPerFrame2', scale: fps => fps ** 2, mode: 'maxAbs', unit: 'deg/s^2' },
  pitchRateAbsDegPerSecond: { field: 'pitchRatePerFrame', scale: fps => fps, mode: 'maxAbs', unit: 'deg/s' },
  pitchAccelAbsDegPerSecondSquared: { field: 'pitchAccelPerFrame2', scale: fps => fps ** 2, mode: 'maxAbs', unit: 'deg/s^2' },
  rollRateAbsDegPerSecond: { field: 'rollRatePerFrame', scale: fps => fps, mode: 'maxAbs', unit: 'deg/s' },
  rollAccelAbsDegPerSecondSquared: { field: 'rollAccelPerFrame2', scale: fps => fps ** 2, mode: 'maxAbs', unit: 'deg/s^2' },
  fovRateAbsDegPerSecond: { field: 'fovRatePerFrame', scale: fps => fps, mode: 'maxAbs', unit: 'deg/s' },
  fovAccelAbsDegPerSecondSquared: { field: 'fovAccelPerFrame2', scale: fps => fps ** 2, mode: 'maxAbs', unit: 'deg/s^2' },
  minimumUpAxisRateMPerSecond: { field: 'yRatePerFrame', scale: fps => fps, mode: 'min', unit: 'm/s' },
  upAxisAccelAbsMPerSecondSquared: { field: 'yAccelPerFrame2', scale: fps => fps ** 2, mode: 'maxAbs', unit: 'm/s^2' },
};

function evaluateScopedKinematicLimits({ limits, liveSample, editScope, fps, frameCount }) {
  const failures = [];
  const scope = limits?.scopeEditWindowFrames;
  const result = { status: 'PASS', scope: scope ?? null, metrics: {}, failures };
  if (!limits || limits.version !== 1 || !scope || !Number.isInteger(scope.startFrame) ||
      !Number.isInteger(scope.endFrame) || scope.startFrame > scope.endFrame || scope.branch !== 'haul' ||
      scope.startFrame < 0 || scope.endFrame >= frameCount ||
      !editScope || scope.branch !== editScope.branch || scope.startFrame < editScope.startFrame || scope.endFrame > editScope.endFrame) {
    failures.push({ type: 'invalid_focused_kinematic_scope', scope: scope ?? null, editScope: editScope ?? null });
    result.status = 'FAIL';
    return result;
  }

  const branchRows = liveSample.branches[scope.branch]?.rows ?? [];
  const editHaulRows = branchRows.filter(row => row.frame >= editScope.startFrame && row.frame <= editScope.endFrame);
  if (!editHaulRows.length || scope.startFrame !== editHaulRows[0].frame || scope.endFrame !== editHaulRows.at(-1).frame) {
    failures.push({ type: 'focused_kinematic_scope_does_not_cover_all_editable_haul_samples',
      editScope, expectedStartFrame: editHaulRows[0]?.frame ?? null, expectedEndFrame: editHaulRows.at(-1)?.frame ?? null,
      actualStartFrame: scope.startFrame, actualEndFrame: scope.endFrame });
  }
  const scopedRows = branchRows.filter(row => row.frame >= scope.startFrame && row.frame <= scope.endFrame);
  const expectedSampleCount = scope.endFrame - scope.startFrame + 1;
  if (scopedRows.length !== expectedSampleCount) {
    failures.push({ type: 'focused_kinematic_sample_count_mismatch', branch: scope.branch,
      startFrame: scope.startFrame, endFrame: scope.endFrame, expected: expectedSampleCount, actual: scopedRows.length });
  }

  const configuredLimits = limits.limits;
  if (!configuredLimits || typeof configuredLimits !== 'object' || Array.isArray(configuredLimits)) {
    failures.push({ type: 'missing_focused_kinematic_limits' });
    result.status = 'FAIL';
    return result;
  }
  const requiredMetrics = [...Object.keys(FOCUSED_KINEMATIC_METRICS), 'translationDirectionMaxDegPerFrame'];
  for (const name of requiredMetrics) {
    if (!Object.hasOwn(configuredLimits, name)) failures.push({ type: 'missing_focused_kinematic_limit', metric: name });
  }
  for (const [name, bound] of Object.entries(configuredLimits)) {
    if (!Number.isFinite(bound) || (!FOCUSED_KINEMATIC_METRICS[name] && name !== 'translationDirectionMaxDegPerFrame')) {
      failures.push({ type: 'invalid_focused_kinematic_limit', metric: name, value: bound });
    }
  }

  for (const [name, definition] of Object.entries(FOCUSED_KINEMATIC_METRICS)) {
    if (!Object.hasOwn(configuredLimits, name)) continue;
    const points = [];
    for (const row of scopedRows) {
      const raw = row[definition.field];
      if (Number.isFinite(raw)) points.push({ value: raw * definition.scale(fps), frame: row.frame, t: row.t });
    }
    const bound = configuredLimits[name];
    const selected = points.reduce((best, point) => {
      const score = definition.mode === 'min' ? point.value : Math.abs(point.value);
      const bestScore = best ? (definition.mode === 'min' ? best.value : Math.abs(best.value)) : null;
      return !best || (definition.mode === 'min' ? score < bestScore : score > bestScore) ? point : best;
    }, null);
    if (!selected) {
      failures.push({ type: 'focused_kinematic_metric_has_no_samples', metric: name, branch: scope.branch,
        startFrame: scope.startFrame, endFrame: scope.endFrame });
      result.metrics[name] = { limit: bound, unit: definition.unit, sampleCount: 0, status: 'FAIL' };
      continue;
    }
    const breached = definition.mode === 'min' ? selected.value < bound : Math.abs(selected.value) > bound;
    result.metrics[name] = { value: selected.value, frame: selected.frame, t: selected.t,
      limit: bound, unit: definition.unit, sampleCount: points.length, status: breached ? 'FAIL' : 'PASS' };
    if (breached) failures.push({ type: 'focused_kinematic_limit_exceeded', metric: name, branch: scope.branch,
      frame: selected.frame, t: selected.t, value: selected.value, limit: bound, unit: definition.unit });
  }
  if (Object.hasOwn(configuredLimits, 'translationDirectionMaxDegPerFrame')) {
    // Translation direction is a step metric, evaluated only while both adjacent
    // velocity vectors exceed the explicit moving-speed threshold.
    const name = 'translationDirectionMaxDegPerFrame';
    const points = [];
    const minimumSpeed = limits.movingSpeedThresholdMPerFrame;
    if (!Number.isFinite(minimumSpeed) || minimumSpeed < 0) {
      failures.push({ type: 'invalid_focused_direction_speed_threshold', value: minimumSpeed });
    } else {
      for (let i = 1; i < branchRows.length - 1; i++) {
        const row = branchRows[i];
        if (row.frame < scope.startFrame || row.frame > scope.endFrame || !Number.isFinite(row.translationTurnDeg)) continue;
        const incoming = Math.hypot(row.x - branchRows[i - 1].x, row.y - branchRows[i - 1].y, row.z - branchRows[i - 1].z);
        const outgoing = Math.hypot(branchRows[i + 1].x - row.x, branchRows[i + 1].y - row.y, branchRows[i + 1].z - row.z);
        if (incoming >= minimumSpeed && outgoing >= minimumSpeed) points.push({ value: row.translationTurnDeg, frame: row.frame, t: row.t });
      }
    }
    const selected = points.reduce((best, point) => !best || point.value > best.value ? point : best, null);
    const bound = configuredLimits[name];
    if (!selected) {
      failures.push({ type: 'focused_kinematic_metric_has_no_samples', metric: name, branch: scope.branch,
        startFrame: scope.startFrame, endFrame: scope.endFrame });
      result.metrics[name] = { limit: bound, unit: 'deg/frame', sampleCount: 0, status: 'FAIL' };
    } else {
      const breached = selected.value > bound;
      result.metrics[name] = { value: selected.value, frame: selected.frame, t: selected.t,
        limit: bound, unit: 'deg/frame', sampleCount: points.length, status: breached ? 'FAIL' : 'PASS' };
      if (breached) failures.push({ type: 'focused_kinematic_limit_exceeded', metric: name, branch: scope.branch,
        frame: selected.frame, t: selected.t, value: selected.value, limit: bound, unit: 'deg/frame' });
    }
  }
  if (failures.length) result.status = 'FAIL';
  return result;
}

function classifyRelease({ policy, liveSample, frozenSample, regression, liveFingerprint, baselineFingerprint, liveTopology, baselineTopology, haulSourceLock, fps, frameCount }) {
  const failures = [];
  const events = { expectedCount: 0, baselineCount: 0, liveCount: 0, classifiedDebtCount: 0,
    newEventCount: 0, worsenedEventCount: 0, unclassifiedBaselineCount: 0, modifiedKnownDebtCount: 0,
    editableScopeBaselineAnomalyCount: 0 };
  if (!policy || policy.version !== 1) failures.push({ type: 'unsupported_or_missing_policy_version', version: policy?.version ?? null });
  if (typeof policy?.wholeFilmPoseLock !== 'boolean') failures.push({ type: 'policy_requires_explicit_whole_film_pose_lock_setting' });
  if (policy?.fps !== fps || policy?.frameCount !== frameCount) failures.push({ type: 'policy_film_timeline_mismatch', expectedFps: policy?.fps, actualFps: fps, expectedFrameCount: policy?.frameCount, actualFrameCount: frameCount });
  if (!policy?.baselineCameraFingerprint || baselineFingerprint !== policy.baselineCameraFingerprint) {
    failures.push({ type: 'baseline_camera_fingerprint_mismatch', expected: policy?.baselineCameraFingerprint ?? null, actual: baselineFingerprint });
  }
  if (haulSourceLock && !haulSourceLock.matches) {
    failures.push({ type: 'frozen_haul_camera_source_mismatch', ...haulSourceLock });
  }
  if (regression?.status !== 'PASS' || regression?.metrics?.checkedPairs !== liveSample.totalSamples ||
      (policy?.wholeFilmPoseLock === true && regression?.metrics?.wholeFilmLock !== true)) {
    failures.push({ type: 'declared_pose_lock_scope_failed', regressionStatus: regression?.status ?? 'MISSING',
      wholeFilmLock: regression?.metrics?.wholeFilmLock ?? null,
      checkedPairs: regression?.metrics?.checkedPairs ?? 0, liveSamples: liveSample.totalSamples });
  }

  const scope = policy?.scopeEditWindowFrames;
  if (!scope || !Number.isInteger(scope.startFrame) || !Number.isInteger(scope.endFrame) || scope.startFrame > scope.endFrame) {
    failures.push({ type: 'invalid_edit_scope_frame_range' });
  } else if (scope.branch !== 'haul' || scope.startFrame < 0 || scope.endFrame >= frameCount) {
    failures.push({ type: 'invalid_edit_scope_branch_or_timeline', branch: scope.branch,
      startFrame: scope.startFrame, endFrame: scope.endFrame, frameCount });
  }

  let topologyCheck = null;
  if (policy?.expectedTopology) {
    const expectedTopology = policy.expectedTopology;
    const liveMatches = stableJson(liveTopology) === stableJson(expectedTopology);
    const baselineMatches = stableJson(baselineTopology) === stableJson(expectedTopology);
    topologyCheck = { liveMatches, baselineMatches, expected: expectedTopology, live: liveTopology, baseline: baselineTopology };
    if (!liveMatches) failures.push({ type: 'live_timeline_topology_mismatch', expected: expectedTopology, actual: liveTopology });
    if (!baselineMatches) failures.push({ type: 'baseline_timeline_topology_mismatch', expected: expectedTopology, actual: baselineTopology });
  }
  const debtWindows = policy?.historicalDebtWindows ?? [];
  for (const debt of debtWindows) {
    if (!['engine', 'station'].includes(debt.branch) || !Number.isInteger(debt.startFrame) || !Number.isInteger(debt.endFrame) || debt.startFrame > debt.endFrame) {
      failures.push({ type: 'invalid_or_unbounded_historical_debt_window', debtId: debt.id });
      continue;
    }
    if (scope && debt.startFrame <= scope.endFrame && debt.endFrame >= scope.startFrame) {
      failures.push({ type: 'historical_debt_overlaps_edit_scope', debtId: debt.id,
        debtFrames: [debt.startFrame, debt.endFrame], scopeFrames: [scope.startFrame, scope.endFrame] });
    }
    if (debt.endFrame - debt.startFrame > 120) failures.push({ type: 'historical_debt_window_too_wide', debtId: debt.id, frameCount: debt.endFrame - debt.startFrame + 1 });
  }

  const expected = policyExpectedEvents(policy);
  events.expectedCount = expected.length;
  const expectedByKey = new Map(expected.map(item => [item.key, item]));
  if (expectedByKey.size !== expected.length) failures.push({ type: 'duplicate_policy_event_signature' });
  const baselineEvents = new Map(frozenSample.allAnomalies.map(event => [eventKey(event), event]));
  const liveEvents = new Map(liveSample.allAnomalies.map(event => [eventKey(event), event]));
  events.baselineCount = baselineEvents.size;
  events.liveCount = liveEvents.size;

  for (const item of expected) {
    const debt = item.debtWindow;
    const frozen = baselineEvents.get(item.key);
    const live = liveEvents.get(item.key);
    if (!debt || item.branch !== debt.branch || item.frame < debt.startFrame || item.frame > debt.endFrame) {
      failures.push({ type: 'policy_event_outside_declared_debt_window', key: item.key, debtId: item.debtId });
    }
    if (item.type === 'horizontal_s_bend' &&
        (!Number.isInteger(item.fromFrame) || !Number.isInteger(item.toFrame) ||
         item.fromFrame < debt.startFrame || item.toFrame > debt.endFrame || item.fromFrame > item.frame || item.toFrame < item.frame)) {
      failures.push({ type: 'policy_s_bend_span_outside_debt_window', key: item.key, debtId: item.debtId });
    }
    if (!frozen) {
      failures.push({ type: 'expected_historical_event_missing_from_baseline', key: item.key, debtId: item.debtId });
      continue;
    }
    if (!live) {
      failures.push({ type: 'expected_historical_event_missing_from_live', key: item.key, debtId: item.debtId });
      continue;
    }
    if (frozen.branch !== item.branch || frozen.type !== item.type || frozen.frame !== item.frame ||
        (item.type === 'horizontal_s_bend' && (frozen.fromFrame !== item.fromFrame || frozen.toFrame !== item.toFrame))) {
      failures.push({ type: 'baseline_event_signature_mismatch', key: item.key, debtId: item.debtId });
      continue;
    }
    if (stableJson(live) !== stableJson(frozen)) {
      events.modifiedKnownDebtCount++;
      if (severity(live) > severity(frozen)) events.worsenedEventCount++;
      failures.push({ type: 'historical_event_changed_from_frozen_baseline', key: item.key, debtId: item.debtId,
        baselineSeverity: severity(frozen), liveSeverity: severity(live), worsened: severity(live) > severity(frozen) });
      continue;
    }
    events.classifiedDebtCount++;
  }

  for (const [key, event] of baselineEvents) {
    const expectedEvent = expectedByKey.get(key);
    if (!expectedEvent) {
      const [first, last] = eventSpan(event);
      const editableBaselineExemption = policy?.allowBaselineAnomaliesInEditScope === true && scope &&
        event.branch === scope.branch && first >= scope.startFrame && last <= scope.endFrame;
      if (editableBaselineExemption) {
        events.editableScopeBaselineAnomalyCount++;
        continue;
      }
      events.unclassifiedBaselineCount++;
      failures.push({ type: 'unclassified_baseline_anomaly', key, branch: event.branch, anomaly: event.type, frame: event.frame });
      continue;
    }
    const [first, last] = eventSpan(event);
    if (first < expectedEvent.debtWindow.startFrame || last > expectedEvent.debtWindow.endFrame) {
      failures.push({ type: 'baseline_anomaly_outside_declared_debt_window', key, debtId: expectedEvent.debtId, spanFrames: [first, last] });
    }
  }
  for (const [key, event] of liveEvents) {
    if (!expectedByKey.has(key)) {
      events.newEventCount++;
      failures.push({ type: 'new_or_unclassified_live_anomaly', key, branch: event.branch, anomaly: event.type, frame: event.frame });
    }
  }

  const classifiedBaselineCount = baselineEvents.size - events.editableScopeBaselineAnomalyCount;
  if (classifiedBaselineCount !== expected.length) failures.push({ type: 'baseline_historical_event_count_mismatch', expected: expected.length, actual: classifiedBaselineCount });
  if (liveEvents.size !== expected.length) failures.push({ type: 'live_historical_event_count_mismatch', expected: expected.length, actual: liveEvents.size });

  const focusedKinematicCheck = policy?.scopedKinematicLimits
    ? evaluateScopedKinematicLimits({ limits: policy.scopedKinematicLimits, liveSample, editScope: scope, fps, frameCount })
    : null;
  if (policy?.scopedKinematicLimits && focusedKinematicCheck?.status !== 'PASS') {
    failures.push(...(focusedKinematicCheck?.failures ?? [{ type: 'focused_kinematic_limits_missing_or_invalid' }]));
  }
  return { status: failures.length ? 'BLOCKED' : 'PASS', policyId: policy?.id ?? null,
    baselineCameraFingerprint: { expected: policy?.baselineCameraFingerprint ?? null, actual: baselineFingerprint, matches: baselineFingerprint === policy?.baselineCameraFingerprint },
    liveCameraFingerprint: liveFingerprint, wholeFilmLock: regression?.metrics?.wholeFilmLock ?? false,
    topologyCheck, focusedKinematicCheck, haulSourceLock,
    zeroNewEvents: events.newEventCount === 0, zeroWorsenedEvents: events.worsenedEventCount === 0,
    exactExpectedDebtEvents: events.classifiedDebtCount === events.expectedCount, events, failures };
}

function csvEscape(value) {
  if (value === null || value === undefined || (typeof value === 'number' && !Number.isFinite(value))) return '';
  const string = String(value);
  return /[",\r\n]/.test(string) ? `"${string.replaceAll('"', '""')}"` : string;
}

function serializeCsv(branches, fps) {
  const fields = [
    'branch', 'frame', 't', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'pitch', 'yaw', 'roll',
    'fov', 'effectiveFovX', 'effectiveFovY', 'aspect', 'near', 'far', 'zoom', 'filmGauge', 'filmOffset', 'focus', ...PROJECTION_FIELDS,
    'stage3LocalX', 'stage3LocalY', 'stage3LocalZ', 'stage3LocalXRatePerFrame',
    'quaternionStepDegPerFrame', 'translationTurnDeg', 'accelerationMagnitudeMPerFrame2',
    ...DERIVATIVE_FIELDS.flatMap(field => [`${field}RatePerFrame`, `${field}AccelPerFrame2`]),
    ...DERIVATIVE_FIELDS.flatMap(field => [`${field}RatePerSecond`, `${field}AccelPerSecondSquared`]),
  ];
  const lines = [fields.join(',')];
  for (const name of SCENE_NAMES) {
    const rows = branches[name]?.rows ?? [];
    for (const row of rows) {
      const rate = field => row[`${field}RatePerFrame`];
      const accel = field => row[`${field}AccelPerFrame2`];
      const seconds = Object.fromEntries(DERIVATIVE_FIELDS.flatMap(field => [
        [`${field}RatePerSecond`, Number.isFinite(rate(field)) ? rate(field) * fps : null],
        [`${field}AccelPerSecondSquared`, Number.isFinite(accel(field)) ? accel(field) * fps ** 2 : null],
      ]));
      lines.push(fields.map(field => csvEscape(row[field] ?? seconds[field])).join(','));
    }
  }
  return `${lines.join('\n')}\n`;
}

function summarizeActiveTopology(project, frameCount, fps) {
  const counts = Object.fromEntries(project.scenes.map(scene => [scene.name, 0]));
  let pairedFrames = 0;
  for (let frame = 0; frame < frameCount; frame++) {
    const active = activeSceneIndexes(frame, fps, project.joins, project.scenes.length);
    if (active.length > 1) pairedFrames++;
    for (const index of active) counts[project.scenes[index].name]++;
  }
  return { joins: project.joins, activeCameraSamplesByScene: counts, uniqueFrameIndices: frameCount, pairedDissolveFrameCount: pairedFrames };
}

function round(value, digits = 6) {
  if (!Number.isFinite(value)) return value;
  const scale = 10 ** digits;
  return Math.round(value * scale) / scale;
}

function summarizeMotion(sample) {
  const branches = {};
  for (const [name, result] of Object.entries(sample.branches)) {
    branches[name] = {
      samples: result.rows.length,
      maxima: Object.fromEntries(Object.entries(result.maxima).map(([field, value]) => [field, round(value)])),
      anomalyCount: result.anomalies.length,
      horizontalLocalCorridorReversals: result.horizontalReversals.map(item => ({ ...item,
        fromTime: round(item.fromTime, 5), toTime: round(item.toTime, 5),
        fromLocalXSpeedMPerFrame: round(item.fromLocalXSpeedMPerFrame), toLocalXSpeedMPerFrame: round(item.toLocalXSpeedMPerFrame),
        excursionM: round(item.excursionM) })),
    };
  }
  return { totalActiveCameraSamples: sample.totalSamples, status: sample.allAnomalies.length ? 'FAIL' : 'PASS', branches,
    anomalies: sample.allAnomalies.map(item => Object.fromEntries(Object.entries(item).map(([key, value]) => [key, typeof value === 'number' ? round(value) : value]))) };
}

function outputPath(value, defaultName) {
  if (value === null) return null;
  return value ? resolve(value) : resolve(tmpdir(), 'earth-longtake-evidence', defaultName);
}

function frameRangeForWindow(window, fps) {
  const epsilon = 1e-9;
  return { startFrame: Math.ceil(window.start * fps - epsilon), endFrame: Math.floor(window.end * fps + epsilon) };
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  if (options.help) { console.log(usage()); return 0; }
  if (options.policy && !options.baseline) throw new Error('--baseline is required when --policy is used.');
  const liveRoot = splitRoot(options.scanRoot);
  const baselineRoot = options.baseline ? splitRoot(options.baseline) : null;
  const policy = options.policy ? JSON.parse(await readFile(resolve(options.policy), 'utf8')) : null;
  const fps = DEFAULT_FPS;
  const startTime = performance.now();
  const restoreDocument = (await import(absoluteModule(liveRoot, 'scripts/check-continuity.mjs'))).installHeadlessCanvas();
  try {
    const liveProject = await createFromFilmExports(liveRoot, { allowAdapter: true });
    const defaultWindow = await readWindowFromHaulPath(liveRoot);
    const window = parseWindow(options.window) ?? (defaultWindow && { start: defaultWindow.start, end: defaultWindow.end });
    if (!window) throw new Error('No Stage 3 allowed window supplied; pass --window=START:END.');
    const stage3Frame = await readStage3Frame(liveRoot);
    if (!stage3Frame) throw new Error(`Could not read Stage 3 corridor frame from ${liveRoot}/src/haul-path.js`);
    const durationModule = await import(absoluteModule(liveRoot, 'src/film.js'));
    const duration = Number.isFinite(durationModule.duration) ? durationModule.duration : 54.25;
    const frameCount = Math.ceil(duration * fps);
    const windowSource = options.window ? 'command line' : defaultWindow?.source ?? 'fallback';
    if (policy) {
      const computedScope = frameRangeForWindow(window, fps);
      if (policy.scopeEditWindowFrames?.startFrame !== computedScope.startFrame ||
          policy.scopeEditWindowFrames?.endFrame !== computedScope.endFrame) {
        throw new Error(`Release policy edit scope ${JSON.stringify(policy.scopeEditWindowFrames)} does not match active window samples ${JSON.stringify(computedScope)}.`);
      }
      const scopeSeconds = policy.scopeEditWindowFrames?.seconds;
      if (Array.isArray(scopeSeconds) &&
          (Math.abs(scopeSeconds[0] - window.start) > 1e-9 || Math.abs(scopeSeconds[1] - window.end) > 1e-9)) {
        throw new Error(`Release policy edit scope seconds ${JSON.stringify(scopeSeconds)} do not match active window ${JSON.stringify([window.start, window.end])}.`);
      }
      if (policy.scopeEditWindowFrames?.branch !== 'haul') {
        throw new Error(`Release policy edit scope must name branch 'haul', got ${JSON.stringify(policy.scopeEditWindowFrames?.branch)}.`);
      }
    }
    const liveSample = await sampleProject(liveProject, { fps, frameCount, stage3Frame, window });
    const liveTopology = summarizeActiveTopology(liveProject, frameCount, fps);
    const frozenProject = baselineRoot ? await createFromFilmExports(baselineRoot, { allowAdapter: true }) : null;
    let frozenSample = null, regression = null, baselineTopology = null;
    if (frozenProject) {
      const frozenStage3Frame = await readStage3Frame(baselineRoot);
      frozenSample = await sampleProject(frozenProject, { fps, frameCount, stage3Frame: frozenStage3Frame, window });
      baselineTopology = summarizeActiveTopology(frozenProject, frameCount, fps);
      const wholeFilmLock = Boolean(policy?.wholeFilmPoseLock || options.wholeFilmLock);
      regression = strictRegression(liveSample, frozenSample, window, { wholeFilmLock, frozenBranches: options.frozenBranches });
    }
    const liveFingerprint = cameraFingerprint(liveSample);
    const baselineFingerprint = frozenSample ? cameraFingerprint(frozenSample) : null;
    let haulSourceLock = null;
    if (policy && Object.hasOwn(policy, 'haulCameraSourceSha256')) {
      const expected = policy.haulCameraSourceSha256;
      const digestTrack = async root => createHash('sha256')
        .update(await readFile(resolve(root, 'src/haul-path.js'))).digest('hex');
      const [live, baseline] = await Promise.all([digestTrack(liveRoot), digestTrack(baselineRoot)]);
      haulSourceLock = { expected, live, baseline, matches: live === expected && baseline === expected };
    }
    const releaseClassification = policy
      ? classifyRelease({ policy, liveSample, frozenSample, regression, liveFingerprint, baselineFingerprint,
        liveTopology, baselineTopology, haulSourceLock, fps, frameCount })
      : null;

    const report = {
      tool: 'check-film-motion.mjs',
      version: 1,
      run: {
        liveRoot, baselineRoot,
        liveSceneSource: liveProject.sourceKind,
        baselineSceneSource: frozenProject?.sourceKind ?? null,
        policyPath: options.policy ? resolve(options.policy) : null,
        mode: policy ? 'release-policy' : options.wholeFilmLock ? 'raw-whole-film-lock' : 'raw',
        wholeFilmLock: Boolean(policy?.wholeFilmPoseLock || options.wholeFilmLock),
        liveCameraFingerprint: liveFingerprint,
        baselineCameraFingerprint: baselineFingerprint,
        fps, width: WIDTH, height: HEIGHT, aspect: WIDTH / HEIGHT,
        durationSeconds: duration, frameCount, lastFrame: frameCount - 1, lastFrameTimeSeconds: (frameCount - 1) / fps,
        window: { ...window, source: windowSource, inclusive: true, exemptBranch: 'haul' },
        lensAndProjection: 'Perspective camera lens parameters plus all 16 column-major projectionMatrix elements recorded after each scene.seek(t,1024/400,400). Effective FOV uses the off-axis frame edge rays for X and Y.',
        horizontalCheck: 'Every scene uses overlapping horizontal chord windows; three sustained alternating lateral excursions constitute an S-bend. The quarry corridor additionally uses its fixed local axis in the edit window.',
        derivativeDefinition: 'Euler angles are YXZ world degrees, unwrapped per branch. Rates use adjacent 60 Hz forward differences except for the last frame. Accelerations use adjacent second differences, one-sided at each end. The CSV also reports derivatives in units per second and units per second squared. Translation turns and downward onset are evaluated against the thresholds below.',
        topology: liveTopology,
        thresholds: LIMITS,
      },
      live: summarizeMotion(liveSample),
      baseline: frozenSample ? summarizeMotion(frozenSample) : null,
      strictFrozenFrameRegression: regression,
      releaseClassification,
      timingsMs: {
        liveSampling: round(liveSample.sampledMs, 1),
        baselineSampling: frozenSample ? round(frozenSample.sampledMs, 1) : null,
        total: round(performance.now() - startTime, 1),
      },
    };

    const csvPath = outputPath(options.csv, 'full-film-motion.csv');
    const reportPath = outputPath(options.report, 'full-film-motion.json');
    if (csvPath) {
      await mkdir(dirname(csvPath), { recursive: true });
      await writeFile(csvPath, serializeCsv(liveSample.branches, fps), 'utf8');
      report.outputs ??= {};
      report.outputs.csv = csvPath;
    }
    if (reportPath) {
      await mkdir(dirname(reportPath), { recursive: true });
      report.outputs ??= {};
      report.outputs.report = reportPath;
      await writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
    }

    console.log(`Film motion raw scan ${liveSample.allAnomalies.length ? 'FAIL' : 'PASS'} scenes=${liveProject.scenes.length} joins=${JSON.stringify(liveProject.joins)} fps=${fps} uniqueFrames=${frameCount} activeSamples=${liveSample.totalSamples}`);
    for (const [branch, summary] of Object.entries(report.live.branches)) {
      console.log(`  ${branch} samples=${summary.samples} qStepMax=${summary.maxima.quaternionStepDegPerFrame}deg/frame turnMax=${summary.maxima.translationTurnDeg}deg anomalies=${summary.anomalyCount}`);
    }
    for (const issue of report.live.anomalies.slice(0, 30)) {
      console.log(`  anomaly ${issue.type} branch=${issue.branch} t=${issue.t ?? issue.fromTime ?? ''} frame=${issue.frame ?? issue.fromFrame ?? ''} value=${issue.value ?? issue.excursionM ?? ''}`);
    }
    if (report.live.anomalies.length > 30) console.log(`  ... ${report.live.anomalies.length - 30} more live kinematic anomaly record(s) in JSON`);
    if (regression) {
      console.log(`Frozen baseline kinematic scan ${report.baseline.status} anomalies=${frozenSample.allAnomalies.length}`);
      for (const issue of frozenSample.allAnomalies.slice(0, 12)) {
        console.log(`  baseline anomaly ${issue.type} branch=${issue.branch} t=${issue.t ?? issue.fromTime ?? ''} frame=${issue.frame ?? issue.fromFrame ?? ''} value=${issue.value ?? issue.excursionM ?? ''}`);
      }
      console.log(`Frozen-frame regression ${regression.status} wholeFilmLock=${regression.metrics.wholeFilmLock} checked=${regression.metrics.checkedPairs} outside=${regression.metrics.outsideWindowPairs} allowedWindow=${regression.metrics.allowedWindowPairs}`);
      console.log(`  max outside delta position=${regression.metrics.maxOutsideWindow.positionAbs}m quaternion=${regression.metrics.maxOutsideWindow.quaternionAngleDeg}deg lens=${regression.metrics.maxOutsideWindow.lensAbs} projection=${regression.metrics.maxOutsideWindow.projectionAbs}`);
      console.log(`  max allowed-window change position=${regression.metrics.maxAllowedWindowChange.positionAbs}m quaternion=${regression.metrics.maxAllowedWindowChange.quaternionAngleDeg}deg lens=${regression.metrics.maxAllowedWindowChange.lensAbs} projection=${regression.metrics.maxAllowedWindowChange.projectionAbs}`);
      for (const failure of regression.failures.slice(0, 20)) console.log(`  regression issue ${failure.type} ${failure.field ?? ''} ${failure.key ?? ''}`);
    }
    if (releaseClassification) {
      console.log(`Release classification ${releaseClassification.status} policy=${releaseClassification.policyId} fingerprint=${releaseClassification.baselineCameraFingerprint.matches ? 'MATCH' : 'MISMATCH'} wholeFilmLock=${releaseClassification.wholeFilmLock} classifiedDebt=${releaseClassification.events.classifiedDebtCount}/${releaseClassification.events.expectedCount} new=${releaseClassification.events.newEventCount} worsened=${releaseClassification.events.worsenedEventCount}`);
      for (const failure of releaseClassification.failures.slice(0, 20)) console.log(`  release blocker ${failure.type} ${failure.key ?? failure.debtId ?? ''}`);
    }
    console.log(`Camera fingerprint live=${liveFingerprint} baseline=${baselineFingerprint ?? 'n/a'}`);
    if (csvPath) console.log(`CSV ${csvPath}`);
    if (reportPath) console.log(`JSON ${reportPath}`);
    console.log(`Sampling ms live=${report.timingsMs.liveSampling} baseline=${report.timingsMs.baselineSampling ?? 'n/a'} total=${report.timingsMs.total}`);
    if (releaseClassification) return releaseClassification.status === 'PASS' ? 0 : 1;
    return (liveSample.allAnomalies.length || regression?.status === 'FAIL') ? 1 : 0;
  } finally {
    restoreDocument();
  }
}

const isMain = process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url;
if (isMain) {
  try {
    process.exitCode = await main();
  } catch (error) {
    console.error(error.stack ?? error);
    process.exitCode = 2;
  }
}
