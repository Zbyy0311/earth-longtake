import * as THREE from 'three';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildHeadlessHaulScene, CHECK_ASPECT, CHECK_HEIGHT } from './check-continuity.mjs';
import { terrainHeightSampler } from './terrain-surface.mjs';

const scriptPath = fileURLToPath(import.meta.url);
const workspaceRoot = resolve(dirname(scriptPath), '..');
const SCREEN_X = [-.96, -.76, -.56, -.36, -.16];
const SCREEN_Y = [.96, .76, .56, .36, .16];
const TIRE_SINK_ALLOWANCE = .12;
const TIRE_MAX_GAP = .12;
const TIRE_SUPPORT_BAND = .08;

function usage() {
  return `Usage: node scripts/check-haul-stage2-terrain.mjs [options]

Audit terrain contacts tagged with userData.terrainCheck and actual terrain
triangles over a 60 Hz sampled time window. The default also rays the upper-left
40% of the screen from 8.40 through 10.00 seconds.

Options:
  --window=START:END       Contact window in seconds (default 6.5:14.0)
  --time-step=SECONDS      Contact sampling interval (default 0.05)
  --screen-window=START:END Screen terrain window (default 8.4:10.0)
  --screen-step=SECONDS    Screen terrain sampling interval (default 0.2)
  --cell-size=METERS       Terrain height index cell size (default 4)
  --surface-spacing=METERS Maximum mesh surface sample spacing (default 1.5)
  --ray-step=METERS        Screen-ray march spacing (default 2)
  --json=PATH              JSON output path (default output/audits/haul-stage2-terrain.json)
  --log=PATH               Text log path (default output/audits/haul-stage2-terrain.log)
  --help                   Show this help
`;
}

function finitePositive(value, label) {
  const number = Number(value);
  if (!Number.isFinite(number) || number <= 0) throw new Error(`${label} must be a finite positive number.`);
  return number;
}

function parseWindow(value) {
  const match = String(value).match(/^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*[:,/]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$/);
  if (!match) throw new Error(`Invalid --window '${value}'. Use START:END seconds.`);
  const start = Number(match[1]), end = Number(match[2]);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start > end || end > 26.25) {
    throw new Error(`Invalid --window '${value}'. Valid seconds are 0..26.25.`);
  }
  return { start, end };
}

function parseArgs(argv) {
  const options = {
    window: { start: 6.5, end: 14 },
    screenWindow: { start: 8.4, end: 10 },
    timeStep: .05,
    screenStep: .2,
    cellSize: 4,
    surfaceSpacing: 1.5,
    rayStep: 2,
    jsonPath: 'output/audits/haul-stage2-terrain.json',
    logPath: 'output/audits/haul-stage2-terrain.log',
    help: false,
  };
  const numericFlags = new Map([
    ['--time-step', 'timeStep'], ['--screen-step', 'screenStep'], ['--cell-size', 'cellSize'],
    ['--surface-spacing', 'surfaceSpacing'], ['--ray-step', 'rayStep'],
  ]);
  const pathFlags = new Map([['--json', 'jsonPath'], ['--log', 'logPath']]);
  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index];
    if (arg === '--help' || arg === '-h') { options.help = true; continue; }
    if (arg.startsWith('--window=')) { options.window = parseWindow(arg.slice('--window='.length)); continue; }
    if (arg.startsWith('--screen-window=')) { options.screenWindow = parseWindow(arg.slice('--screen-window='.length)); continue; }
    const equals = arg.indexOf('=');
    const flag = equals >= 0 ? arg.slice(0, equals) : arg;
    const inlineValue = equals >= 0 ? arg.slice(equals + 1) : null;
    const key = numericFlags.get(flag) ?? pathFlags.get(flag);
    if (!key) throw new Error(`Unknown argument: ${arg}`);
    const value = inlineValue ?? argv[++index];
    if (!value || value.startsWith('--')) throw new Error(`${flag} needs a value.`);
    options[key] = numericFlags.has(flag) ? finitePositive(value, flag) : value;
  }
  options.jsonPath = resolve(workspaceRoot, options.jsonPath);
  options.logPath = resolve(workspaceRoot, options.logPath);
  options.startFrame = Math.ceil(options.window.start * 60 - 1e-9);
  options.endFrame = Math.floor(options.window.end * 60 + 1e-9);
  if (options.endFrame < options.startFrame) throw new Error('The window must include at least one 60 Hz sample.');
  options.stepFrames = Math.max(1, Math.round(options.timeStep * 60));
  options.screenStartFrame = Math.ceil(options.screenWindow.start * 60 - 1e-9);
  options.screenEndFrame = Math.floor(options.screenWindow.end * 60 + 1e-9);
  if (options.screenEndFrame < options.screenStartFrame) throw new Error('The screen window must include at least one 60 Hz sample.');
  options.screenStepFrames = Math.max(1, Math.round(options.screenStep * 60));
  return options;
}

function sampleFrames(options) {
  const frames = [];
  for (let frame = options.startFrame; frame <= options.endFrame; frame += options.stepFrames) frames.push(frame);
  if (frames.at(-1) !== options.endFrame) frames.push(options.endFrame);
  return frames;
}

function screenFrames(options) {
  const frames = [];
  for (let frame = options.screenStartFrame; frame <= options.screenEndFrame; frame += options.screenStepFrames) frames.push(frame);
  if (frames.at(-1) !== options.screenEndFrame) frames.push(options.screenEndFrame);
  return frames;
}

function displayVector(vector, digits = 3) {
  return vector.toArray().map(value => Number.isFinite(value) ? Number(value.toFixed(digits)) : null);
}

function makeObjectPath(object) {
  const names = [];
  for (let current = object; current; current = current.parent) {
    if (current.name) names.unshift(current.name);
  }
  return names.join('/');
}

function isNonPhysicalMaterial(material) {
  return material?.transparent === true || (Number.isFinite(material?.opacity) && material.opacity < .98)
    || material?.alphaTest > 0 || material?.alphaHash === true || material?.alphaToCoverage === true;
}

function terrainTargets(world) {
  const targets = [];
  const invalidTags = [];
  world.traverse(object => {
    const check = object.userData?.terrainCheck;
    if (!check) return;
    if (check.role !== 'foot' && check.role !== 'clearance') {
      invalidTags.push({ name: object.name || '(unnamed)', path: makeObjectPath(object), role: check.role ?? null });
      return;
    }
    targets.push({ object, name: object.name || '(unnamed)', path: makeObjectPath(object), role: check.role,
      check, synthetic: false, forceGeometry: false });
  });

  const truckRoots = ['stage2OreTruck', 'stage2ForegroundOreTruck'].flatMap(name => {
    const root = world.getObjectByName(name);
    return root ? [root] : [];
  });
  for (const truckRoot of truckRoots) {
    const existing = targets.find(target => target.object === truckRoot);
    if (existing) {
      existing.role = 'clearance';
      existing.forceGeometry = true;
      existing.name = truckRoot.name;
    } else {
      targets.push({ object: truckRoot, name: truckRoot.name, path: makeObjectPath(truckRoot), role: 'clearance',
        check: { minGap: 0 }, synthetic: true, forceGeometry: true });
    }
  }

  for (const target of targets) {
    target.categories = [];
    const label = `${target.path}/${target.name}`;
    if (/stage2ForegroundBoom/i.test(label)) target.categories.push('front boom');
    if (/transfer conveyor|stage2(?:Loader|Transfer).*Conveyor|transfer/i.test(label)) target.categories.push('transfer conveyor');
    if (/quarry crossing|stage2Crossing/i.test(label)) target.categories.push('crossing');
    if (/buildQuarryRig|stage2RigGroup|stage2(?:Yard|RedTransfer|EastTransfer)/i.test(label)) target.categories.push('rig');
    if (/stage2Reveal.*Foot/i.test(label)) target.categories.push('reveal feet');
  }
  return { targets, truckRoots, invalidTags };
}

function targetCoverageCategories(targets) {
  const required = ['front boom', 'transfer conveyor', 'crossing', 'rig', 'reveal feet'];
  const present = new Set(targets.flatMap(target => target.categories));
  return { required, present: required.filter(category => present.has(category)), missing: required.filter(category => !present.has(category)) };
}

function boundsForObject(object, pointScratch = new THREE.Vector3()) {
  const bounds = new THREE.Box3().setFromObject(object);
  if (bounds.isEmpty()) {
    object.getWorldPosition(pointScratch);
    bounds.expandByPoint(pointScratch);
  }
  return bounds;
}

function rayBoxInterval(ray, box) {
  let near = -Infinity, far = Infinity;
  for (const axis of ['x', 'y', 'z']) {
    const origin = ray.origin[axis], direction = ray.direction[axis];
    const minimum = box.min[axis], maximum = box.max[axis];
    if (Math.abs(direction) < 1e-12) {
      if (origin < minimum || origin > maximum) return null;
      continue;
    }
    let a = (minimum - origin) / direction, b = (maximum - origin) / direction;
    if (a > b) [a, b] = [b, a];
    near = Math.max(near, a);
    far = Math.min(far, b);
    if (far < near) return null;
  }
  if (far < 0) return null;
  return { start: Math.max(0, near), end: far };
}

function screenRays(camera, terrainBounds) {
  camera.updateMatrixWorld(true);
  const rays = [];
  const raycaster = new THREE.Raycaster();
  for (const y of SCREEN_Y) for (const x of SCREEN_X) {
    raycaster.setFromCamera(new THREE.Vector2(x, y), camera);
    const interval = rayBoxInterval(raycaster.ray, terrainBounds);
    rays.push({ ndcX: x, ndcY: y, ray: raycaster.ray.clone(), interval });
  }
  return rays;
}

function collectSamplerBounds(scene, terrainBounds, targets, frames, viewFrames, options) {
  const bounds = new THREE.Box3();
  const point = new THREE.Vector3();
  for (const frame of frames) {
    const time = frame / 60;
    scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
    scene.world.updateMatrixWorld(true);
    for (const target of targets) bounds.union(boundsForObject(target.object, point));
  }
  for (const frame of viewFrames) {
    scene.seek(frame / 60, CHECK_ASPECT, CHECK_HEIGHT);
    for (const sample of screenRays(scene.camera, terrainBounds)) {
      if (!sample.interval) continue;
      const start = sample.ray.at(sample.interval.start, point);
      bounds.expandByPoint(start);
      const end = sample.ray.at(Math.min(sample.interval.end, scene.camera.far), point);
      bounds.expandByPoint(end);
    }
  }
  if (bounds.isEmpty()) bounds.copy(terrainBounds);
  bounds.expandByScalar(Math.max(options.cellSize, options.surfaceSpacing));
  return bounds;
}

function targetTransformSignature(object) {
  const rows = [];
  object.traverseVisible(child => {
    if (!child.isMesh) return;
    rows.push(child.uuid, child.matrixWorld.elements.map(value => value.toFixed(6)).join(','));
    if (child.isInstancedMesh) rows.push(`instances:${child.count}:v${child.instanceMatrix.version}`);
  });
  if (!rows.length) rows.push(object.matrixWorld.elements.map(value => value.toFixed(6)).join(','));
  return rows.join('|');
}

function sampleTriangle(a, b, c, spacing, point, visit) {
  const longest = Math.max(a.distanceTo(b), b.distanceTo(c), c.distanceTo(a));
  const steps = Math.max(1, Math.min(64, Math.ceil(longest / spacing)));
  for (let i = 0; i <= steps; i++) {
    const u = i / steps;
    for (let j = 0; j <= steps - i; j++) {
      const v = j / steps, w = 1 - u - v;
      point.set(a.x * w + b.x * u + c.x * v,
        a.y * w + b.y * u + c.y * v,
        a.z * w + b.z * u + c.z * v);
      visit(point);
    }
  }
  return longest / steps;
}

function scanTerrainTarget(target, heightAt, spacing, time) {
  const result = { name: target.name, path: target.path, role: target.role,
    categories: target.categories, synthetic: target.synthetic, time,
    sampleCount: 0, missingSamples: 0, minGap: Infinity, maxGap: -Infinity,
    maxAbsGap: 0, worstPoint: null, worstTime: null, coarsestSpacing: 0,
    visibleMeshes: 0, instances: 0 };
  const point = new THREE.Vector3();
  const addPoint = p => {
    const ground = heightAt(p.x, p.z);
    result.sampleCount++;
    if (!Number.isFinite(ground)) { result.missingSamples++; return; }
    const gap = p.y - ground;
    if (gap < result.minGap) {
      result.minGap = gap;
      result.minGapPoint = displayVector(p);
      result.minGapGroundY = ground;
      result.minGapTime = time;
    }
    result.maxGap = Math.max(result.maxGap, gap);
    if (Math.abs(gap) > result.maxAbsGap) {
      result.maxAbsGap = Math.abs(gap);
      result.worstPoint = displayVector(p);
      result.worstTime = time;
    }
  };

  if (target.role === 'foot' && !target.forceGeometry) {
    target.object.getWorldPosition(point);
    addPoint(point);
    result.visibleMeshes = 0;
    result.instances = 0;
    result.coarsestSpacing = 0;
    return result;
  }

  const meshes = [];
  target.object.traverseVisible(object => {
    if (!object.isMesh) return;
    if (target.forceGeometry && object.name === 'haulTruckTires') return;
    const materials = Array.isArray(object.material) ? object.material : [object.material];
    if (materials.length && materials.every(isNonPhysicalMaterial)) return;
    meshes.push(object);
  });

  if (!meshes.length) {
    target.object.getWorldPosition(point);
    addPoint(point);
    return result;
  }

  result.visibleMeshes = meshes.length;
  const matrix = new THREE.Matrix4();
  const instanceMatrix = new THREE.Matrix4();
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  for (const mesh of meshes) {
    const geometry = mesh.geometry;
    const position = geometry?.getAttribute?.('position');
    if (!position) { result.missingGeometry = (result.missingGeometry ?? 0) + 1; continue; }
    const index = geometry.getIndex();
    const elementCount = index?.count ?? position.count;
    const drawStart = Math.max(0, geometry.drawRange?.start ?? 0);
    const drawCount = geometry.drawRange?.count ?? Infinity;
    const start = Math.ceil(drawStart / 3) * 3;
    const end = Math.min(elementCount, drawStart + drawCount);
    if (end - start < 3) { result.missingGeometry = (result.missingGeometry ?? 0) + 1; continue; }
    const instanceCount = mesh.isInstancedMesh ? mesh.count : 1;
    result.instances += instanceCount;
    for (let instance = 0; instance < instanceCount; instance++) {
      matrix.copy(mesh.matrixWorld);
      if (mesh.isInstancedMesh) {
        mesh.getMatrixAt(instance, instanceMatrix);
        matrix.multiply(instanceMatrix);
      }
      for (let offset = start; offset + 2 < end; offset += 3) {
        const ia = index ? index.getX(offset) : offset;
        const ib = index ? index.getX(offset + 1) : offset + 1;
        const ic = index ? index.getX(offset + 2) : offset + 2;
        a.fromBufferAttribute(position, ia).applyMatrix4(matrix);
        b.fromBufferAttribute(position, ib).applyMatrix4(matrix);
        c.fromBufferAttribute(position, ic).applyMatrix4(matrix);
        result.coarsestSpacing = Math.max(result.coarsestSpacing,
          sampleTriangle(a, b, c, spacing, point, addPoint));
      }
    }
  }
  return result;
}

function scanTireContact(tires, heightAt, time) {
  const positions = tires?.geometry.getAttribute('position');
  if (!tires?.isInstancedMesh || !positions?.count) return [];
  const instance = new THREE.Matrix4(), world = new THREE.Matrix4();
  const point = new THREE.Vector3();
  const samples = [];
  for (let i = 0; i < tires.count; i++) {
    tires.getMatrixAt(i, instance);
    world.multiplyMatrices(tires.matrixWorld, instance);
    let bottom = Infinity;
    for (let j = 0; j < positions.count; j++) {
      bottom = Math.min(bottom, point.fromBufferAttribute(positions, j).applyMatrix4(world).y);
    }
    let minGap = Infinity, missingSamples = 0;
    let contact = null;
    for (let j = 0; j < positions.count; j++) {
      point.fromBufferAttribute(positions, j).applyMatrix4(world);
      if (point.y > bottom + TIRE_SUPPORT_BAND) continue;
      const ground = heightAt(point.x, point.z);
      if (!Number.isFinite(ground)) { missingSamples++; continue; }
      const gap = point.y - ground;
      if (gap >= minGap) continue;
      minGap = gap;
      contact = displayVector(point);
    }
    samples.push({ time, tire: i, gap: finite(minGap), contact, missingSamples });
  }
  return samples;
}

function tireSummary(samples) {
  const validSamples = samples.filter(sample => Number.isFinite(sample.gap));
  const lowest = validSamples.reduce((minimum, sample) => sample.gap < (minimum?.gap ?? Infinity) ? sample : minimum, null);
  const highest = validSamples.reduce((maximum, sample) => sample.gap > (maximum?.gap ?? -Infinity) ? sample : maximum, null);
  const failures = samples.filter(sample => !Number.isFinite(sample.gap) || sample.missingSamples
    || sample.gap < -TIRE_SINK_ALLOWANCE || sample.gap > TIRE_MAX_GAP);
  return { samples: samples.length, lowest, highest, failures,
    acceptableGapMeters: [-TIRE_SINK_ALLOWANCE, TIRE_MAX_GAP], supportBandMeters: TIRE_SUPPORT_BAND };
}

function combineTargetRows(rows, target, options) {
  const minGap = Math.min(...rows.map(row => row.minGap));
  const maxGap = Math.max(...rows.map(row => row.maxGap));
  const maxAbsGap = Math.max(...rows.map(row => row.maxAbsGap));
  const missingSamples = rows.reduce((sum, row) => sum + row.missingSamples, 0);
  const sampleCount = rows.reduce((sum, row) => sum + row.sampleCount, 0);
  const missingGeometry = rows.reduce((sum, row) => sum + (row.missingGeometry ?? 0), 0);
  const coarsestSpacing = Math.max(...rows.map(row => row.coarsestSpacing));
  const threshold = target.role === 'foot'
    ? finiteThreshold(target.check.tolerance, .3)
    : finiteThreshold(target.check.minGap, 0);
  const passesGap = target.role === 'foot' ? maxAbsGap <= threshold + 1e-8 : minGap >= threshold - 1e-8;
  const pass = rows.length > 0 && sampleCount > 0 && missingSamples === 0 && missingGeometry === 0 && passesGap;
  const worst = target.role === 'foot'
    ? rows.reduce((best, row) => row.maxAbsGap > (best?.maxAbsGap ?? -Infinity) ? row : best, null)
    : rows.reduce((best, row) => row.minGap < (best?.minGap ?? Infinity) ? row : best, null);
  return {
    name: target.name, path: target.path, role: target.role, categories: target.categories,
    synthetic: target.synthetic, thresholdMeters: threshold, frameSamples: rows.length,
    sampleCount, missingSamples, missingGeometry, minGap: finite(minGap), maxGap: finite(maxGap),
    maxAbsGap: finite(maxAbsGap), closestPoint: target.role === 'foot'
      ? worst?.worstPoint ?? null : worst?.minGapPoint ?? null,
    closestGroundY: target.role === 'foot' ? null : finite(worst?.minGapGroundY ?? NaN),
    worstPoint: target.role === 'foot' ? worst?.worstPoint ?? null : worst?.minGapPoint ?? null,
    worstTime: target.role === 'foot' ? worst?.worstTime ?? null : worst?.minGapTime ?? null,
    coarsestSpacing: finite(coarsestSpacing), visibleMeshes: Math.max(...rows.map(row => row.visibleMeshes)),
    instances: Math.max(...rows.map(row => row.instances)), pass,
  };
}

function finiteThreshold(value, fallback) {
  return Number.isFinite(value) ? value : fallback;
}

function finite(value) {
  return Number.isFinite(value) ? Number(value.toFixed(6)) : null;
}

function findTerrainHit(ray, interval, heightAt, step) {
  if (!interval) return null;
  const start = interval.start;
  const end = interval.end;
  const point = new THREE.Vector3();
  let previous = null;
  for (let distance = start; distance <= end + 1e-8; distance += step) {
    const t = Math.min(distance, end);
    ray.at(t, point);
    const ground = heightAt(point.x, point.z);
    if (!Number.isFinite(ground)) { previous = null; if (t === end) break; continue; }
    const gap = point.y - ground;
    if (gap <= 0) {
      let hitDistance = t;
      if (previous && previous.gap > 0) {
        let lo = previous.distance, hi = t;
        const refine = new THREE.Vector3();
        for (let iteration = 0; iteration < 18 && hi - lo > .025; iteration++) {
          const mid = (lo + hi) * .5;
          ray.at(mid, refine);
          const h = heightAt(refine.x, refine.z);
          if (Number.isFinite(h) && refine.y - h > 0) lo = mid;
          else hi = mid;
        }
        hitDistance = hi;
      }
      const hit = ray.at(hitDistance, point).clone();
      const terrainY = heightAt(hit.x, hit.z);
      return { distance: hitDistance, point: displayVector(new THREE.Vector3(hit.x, terrainY, hit.z)),
        rayPoint: displayVector(hit), terrainY: finite(terrainY), startUnderSurface: !previous };
    }
    previous = { distance: t, gap };
    if (t === end) break;
  }
  return null;
}

function scanScreenTerrain(scene, frames, terrainBounds, heightAt, options) {
  const camera = scene.camera;
  const all = [];
  const raycaster = new THREE.Raycaster();
  for (const frame of frames) {
    const time = frame / 60;
    scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
    scene.world.updateMatrixWorld(true);
    camera.updateMatrixWorld(true);
    for (const ndcY of SCREEN_Y) for (const ndcX of SCREEN_X) {
      raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), camera);
      const interval = rayBoxInterval(raycaster.ray, terrainBounds);
      if (interval) interval.end = Math.min(interval.end, camera.far);
      const hit = findTerrainHit(raycaster.ray, interval, heightAt, options.rayStep);
      all.push({ frame, time, ndcX, ndcY,
        screenPercent: { x: Number(((ndcX + 1) * 50).toFixed(1)), y: Number(((1 - ndcY) * 50).toFixed(1)) },
        interval: interval ? { start: finite(interval.start), end: finite(interval.end) } : null,
        hit });
    }
  }
  const hits = all.filter(sample => sample.hit);
  const distances = hits.map(sample => sample.hit.distance).sort((a, b) => a - b);
  const median = distances.length ? distances[Math.floor(distances.length / 2)] : null;
  const byTime = frames.map(frame => {
    const rows = all.filter(sample => sample.frame === frame);
    const timeHits = rows.filter(sample => sample.hit).map(sample => sample.hit.distance).sort((a, b) => a - b);
    return { frame, time: frame / 60, rays: rows.length, hits: timeHits.length,
      misses: rows.length - timeHits.length, nearestMeters: finite(timeHits[0] ?? Infinity),
      medianMeters: finite(timeHits.length ? timeHits[Math.floor(timeHits.length / 2)] : Infinity),
      farthestMeters: finite(timeHits.at(-1) ?? -Infinity) };
  });
  return { region: 'upper-left 40% of frame', grid: { columns: SCREEN_X.length, rows: SCREEN_Y.length,
      ndcX: SCREEN_X, ndcY: SCREEN_Y }, rayStepMeters: options.rayStep,
    rays: all.length, hits: hits.length, misses: all.length - hits.length,
    nearestMeters: finite(distances[0] ?? Infinity), medianMeters: finite(median ?? Infinity),
    farthestMeters: finite(distances.at(-1) ?? -Infinity), byTime, samples: all };
}

function formatTarget(target) {
  return `Terrain ${target.role} ${target.name} samples=${target.sampleCount} frames=${target.frameSamples}`
    + ` min=${target.minGap?.toFixed(3) ?? 'n/a'}m max=${target.maxGap?.toFixed(3) ?? 'n/a'}m`
    + ` maxAbs=${target.maxAbsGap?.toFixed(3) ?? 'n/a'}m threshold=${target.thresholdMeters.toFixed(3)}m`
    + ` missing=${target.missingSamples} ${target.pass ? 'PASS' : 'FAIL'}`;
}

async function run(options) {
  const failures = [];
  const built = buildHeadlessHaulScene();
  const { scene, restoreDocument } = built;
  try {
    const world = scene.world;
    const frames = sampleFrames(options);
    const viewFrames = screenFrames(options);
    const baseTerrain = world.getObjectByName('terrain');
    if (!baseTerrain?.isMesh) throw new Error("The haul scene is missing the 'terrain' mesh.");
    const terrainBounds = new THREE.Box3().setFromObject(baseTerrain);
    const { targets, truckRoots, invalidTags } = terrainTargets(world);
    const categories = targetCoverageCategories(targets);
    const bounds = collectSamplerBounds(scene, terrainBounds, targets, frames, viewFrames, options);
    const heightAt = terrainHeightSampler(world, bounds, options.cellSize);

    const targetCache = new Map();
    const rowsByTarget = new Map(targets.map(target => [target.object.uuid, []]));
    const trucks = truckRoots.map(root => ({ name: root.name, tires: root.getObjectByName('haulTruckTires'), samples: [] }));
    for (const frame of frames) {
      const time = frame / 60;
      scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
      world.updateMatrixWorld(true);
      for (const truck of trucks) truck.samples.push(...scanTireContact(truck.tires, heightAt, time));
      for (const target of targets) {
        const signature = targetTransformSignature(target.object);
        const cached = targetCache.get(target.object.uuid);
        let row;
        if (cached?.signature === signature) {
          row = { ...cached.row, time, worstTime: cached.row.worstTime };
        } else {
          row = scanTerrainTarget(target, heightAt, options.surfaceSpacing, time);
          targetCache.set(target.object.uuid, { signature, row });
        }
        rowsByTarget.get(target.object.uuid).push(row);
      }
    }

    const targetResults = targets.map(target => combineTargetRows(rowsByTarget.get(target.object.uuid), target, options));
    const screen = scanScreenTerrain(scene, viewFrames, terrainBounds, heightAt, options);
    const tireContactByTruck = Object.fromEntries(trucks.map(truck => [truck.name, tireSummary(truck.samples)]));
    const tireContact = tireContactByTruck.stage2OreTruck ?? tireSummary([]);
    if (!tireContactByTruck.stage2OreTruck) failures.push("required scene root 'stage2OreTruck' is missing");
    for (const truck of trucks) {
      const failuresCount = tireContactByTruck[truck.name].failures.length;
      if (truck.tires?.count !== 12 || truck.samples.length !== frames.length * 12) {
        failures.push(`could not audit all 12 tires on ${truck.name}`);
      }
      if (failuresCount) failures.push(`${failuresCount} tire samples on ${truck.name} fail ground contact`);
    }
    if (screen.misses) failures.push(`${screen.misses} sampled upper-left rays miss the rendered terrain`);
    if (categories.missing.length) failures.push(`tagged terrain coverage is missing ${categories.missing.join(', ')}`);
    for (const invalid of invalidTags) failures.push(`invalid terrainCheck role on ${invalid.path}: ${invalid.role ?? 'missing'}`);
    for (const target of targetResults) {
      if (!target.pass) failures.push(`${target.role} target '${target.name}' failed its terrain check`);
    }

    const hitPositions = screen.samples.filter(sample => sample.hit).map(sample => sample.hit.point);
    const hitBounds = new THREE.Box3();
    for (const position of hitPositions) hitBounds.expandByPoint(new THREE.Vector3(...position));
    const classCoverage = Object.fromEntries(categories.required.map(category => [category,
      targetResults.filter(target => target.categories.includes(category)).map(target => target.name)]));
    const report = {
      audit: 'Haul Stage 1/2 terrain contact and upper-left terrain scan',
      status: failures.length ? 'FAIL' : 'PASS',
      window: { start: options.window.start, end: options.window.end,
        startFrame: options.startFrame, endFrame: options.endFrame,
        sampleFrames: frames, actualStepSeconds: options.stepFrames / 60 },
      terrainSampler: { method: 'terrainHeightSampler over actual rendered terrain triangles',
        cellSizeMeters: options.cellSize,
        queryBounds: { min: displayVector(bounds.min), max: displayVector(bounds.max) },
        mainTerrainBounds: { min: displayVector(terrainBounds.min), max: displayVector(terrainBounds.max) } },
      tagCoverage: { taggedTargets: targets.filter(target => !target.synthetic).length,
        syntheticRoots: targets.filter(target => target.synthetic).map(target => target.name),
        requiredCategories: categories.required, coveredCategories: categories.present,
        missingCategories: categories.missing, byCategory: classCoverage,
        invalidTags, stage2OreTruckRootFound: Boolean(tireContactByTruck.stage2OreTruck) },
      targets: targetResults,
      tireContact,
      tireContactByTruck,
      upperLeftScreenTerrain: { ...screen, hitBounds: hitBounds.isEmpty() ? null : {
        min: displayVector(hitBounds.min), max: displayVector(hitBounds.max) } },
      failures,
      settings: { surfaceSpacingMeters: options.surfaceSpacing, rayStepMeters: options.rayStep },
    };

    const lines = [
      `Haul Stage 1/2 terrain audit window=${options.window.start.toFixed(2)}–${options.window.end.toFixed(2)}s frames=${options.startFrame}–${options.endFrame} samples=${frames.length} step=${(options.stepFrames / 60).toFixed(3)}s`,
      `Terrain sampler=actual rendered triangles cell=${options.cellSize.toFixed(2)}m queryX=${bounds.min.x.toFixed(2)}..${bounds.max.x.toFixed(2)} queryZ=${bounds.min.z.toFixed(2)}..${bounds.max.z.toFixed(2)}`,
      `Tag coverage tagged=${report.tagCoverage.taggedTargets} truckRoot=${report.tagCoverage.stage2OreTruckRootFound ? 'present' : 'MISSING'} missingCategories=${categories.missing.join(',') || 'none'} invalidTags=${invalidTags.length}`,
      ...targetResults.map(formatTarget),
      ...Object.entries(tireContactByTruck).map(([name, result]) =>
        `${name} tires samples=${result.samples} lowest=${result.lowest?.gap ?? 'n/a'}m highest=${result.highest?.gap ?? 'n/a'}m breaches=${result.failures.length}`),
      `Upper-left screen terrain region=${screen.region} rays=${screen.rays} hits=${screen.hits} misses=${screen.misses} nearest=${screen.nearestMeters?.toFixed(2) ?? 'n/a'}m median=${screen.medianMeters?.toFixed(2) ?? 'n/a'}m farthest=${screen.farthestMeters?.toFixed(2) ?? 'n/a'}m`,
      ...screen.byTime.map(row => `  Screen terrain t=${row.time.toFixed(3)}s hits=${row.hits}/${row.rays} nearest=${row.nearestMeters?.toFixed(2) ?? 'n/a'}m median=${row.medianMeters?.toFixed(2) ?? 'n/a'}m farthest=${row.farthestMeters?.toFixed(2) ?? 'n/a'}m`),
      ...failures.map(reason => `FAIL ${reason}`),
      `Terrain audit result ${report.status} failures=${failures.length}`,
      `JSON=${options.jsonPath}`,
    ];
    const log = lines.join('\n') + '\n';
    await mkdir(dirname(options.jsonPath), { recursive: true });
    await mkdir(dirname(options.logPath), { recursive: true });
    await writeFile(options.jsonPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
    await writeFile(options.logPath, log, 'utf8');
    process.stdout.write(log);
    return report;
  } finally {
    restoreDocument();
  }
}

let options;
try {
  options = parseArgs(process.argv.slice(2));
  if (options.help) {
    process.stdout.write(usage());
  } else {
    const report = await run(options);
    if (report.status !== 'PASS') process.exitCode = 1;
  }
} catch (error) {
  process.stderr.write(`${error.stack ?? error}\n${usage()}`);
  process.exitCode = 1;
}
