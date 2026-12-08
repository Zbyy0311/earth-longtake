import * as THREE from 'three';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { buildHeadlessHaulScene } from './check-continuity.mjs';
import { seekHaulCamera as v14Seek } from '../src/haul-path.js';

const REF_WIDTH = 920, REF_HEIGHT = 360, ASPECT = 1024 / 400, HEIGHT = 400;
const FPS = 60, NATIVE_FPS = 24, DT = 1 / 1200, FOCUS_T = 19.79;
const landmarks = ['stage3FarBridgeCoping', 'stage3ForeEaveBend', 'stage3BeaconL', 'stage3BeaconR'];
const cameraKeys = ['worldY', 'pitch', 'fov'];
const cases = [
  { id: 'C13_G13', camera: 0, layout: 0 },
  { id: 'C14_G13', camera: 1, layout: 0 },
  { id: 'C13_G14', camera: 0, layout: 1 },
  { id: 'C14_G14', camera: 1, layout: 1 },
];
const modulePath = (root, file) => pathToFileURL(resolve(root, file)).href;

function project(camera, position) {
  const depth = -position.clone().applyMatrix4(camera.matrixWorldInverse).z;
  if (depth <= camera.near) return { projectionState: 'behind-or-near-clipped', depth };
  const point = position.clone().project(camera);
  const u = (point.x + 1) * .5, v = (1 - point.y) * .5;
  const inFrame = Math.abs(point.x) <= 1 && Math.abs(point.y) <= 1 && Math.abs(point.z) <= 1;
  return { projectionState: inFrame ? 'inside' : 'offscreen-or-far-clipped', depth, u, v,
    x: u * REF_WIDTH, y: v * REF_HEIGHT };
}

function worldPoint(scene, id) {
  const anchor = scene.world.getObjectByName(id);
  if (!anchor) throw new Error('Missing 3D structure landmark ' + id);
  return anchor.getWorldPosition(new THREE.Vector3());
}

function closestScreenSegment(first, second, measure) {
  if (first.u === undefined || second.u === undefined) return null;
  const dx = second.x - first.x, dy = second.y - first.y, length = dx * dx + dy * dy;
  if (length < 1e-10) return null;
  const targetX = measure.x + .5, targetY = measure.y + .5;
  let start = 0, end = 1;
  if (measure.featureType === 'screen_space_outline_sample') {
    for (const [position, delta, limit] of [[first.x, dx, REF_WIDTH], [first.y, dy, REF_HEIGHT]]) {
      if (Math.abs(delta) < 1e-9) {
        if (position < 0 || position > limit) return null;
        continue;
      }
      const a = -position / delta, b = (limit - position) / delta;
      start = Math.max(start, Math.min(a, b));
      end = Math.min(end, Math.max(a, b));
      if (start > end) return null;
    }
  }
  const t = THREE.MathUtils.clamp(((targetX - first.x) * dx + (targetY - first.y) * dy) / length, start, end);
  const x = first.x + dx * t, y = first.y + dy * t;
  const inFrame = x >= -1e-8 && x <= REF_WIDTH + 1e-8 && y >= -1e-8 && y <= REF_HEIGHT + 1e-8;
  return { projectionState: inFrame ? 'inside' : 'offscreen-or-far-clipped', x, y,
    u: x / REF_WIDTH, v: y / REF_HEIGHT, depth: 1 / ((1 - t) / first.depth + t / second.depth) };
}

const edgeCache = new WeakMap();

function modelEdges(mesh) {
  if (!edgeCache.has(mesh.geometry)) {
    const edges = new THREE.EdgesGeometry(mesh.geometry, 23);
    edgeCache.set(mesh.geometry, edges.getAttribute('position'));
    edges.dispose();
  }
  return edgeCache.get(mesh.geometry);
}

function nearestProjectedEdge(scene, node, measure) {
  const positions = modelEdges(node);
  const a = new THREE.Vector3(), b = new THREE.Vector3();
  const targetX = measure.x + .5, targetY = measure.y + .5;
  let closest, distance = Infinity;
  for (let i = 0; i < positions.count; i += 2) {
    const first = project(scene.camera, a.fromBufferAttribute(positions, i).applyMatrix4(node.matrixWorld));
    const second = project(scene.camera, b.fromBufferAttribute(positions, i + 1).applyMatrix4(node.matrixWorld));
    const sample = closestScreenSegment(first, second, measure);
    if (!sample) continue;
    const residual = Math.hypot(sample.x - targetX, sample.y - targetY);
    if (residual >= distance) continue;
    distance = residual;
    closest = sample;
  }
  return closest ?? { projectionState: 'behind-or-near-clipped' };
}

function measureProjection(scene, marker) {
  if (!marker.proxy) return project(scene.camera, worldPoint(scene, marker.id));
  const { object, kind, index, point, endpoints } = marker.proxy;
  if (kind === 'not-in-version') return { projectionState: 'absent-in-version' };
  if (kind === 'projected-line' && endpoints?.length === 2) {
    const [a, b] = endpoints.map(endpoint => typeof endpoint === 'string'
      ? worldPoint(scene, endpoint) : new THREE.Vector3(...endpoint));
    return closestScreenSegment(project(scene.camera, a), project(scene.camera, b), marker)
      ?? { projectionState: 'behind-or-near-clipped' };
  }
  if (kind === 'world-point' && point?.length === 3 && point.every(Number.isFinite)) {
    return project(scene.camera, new THREE.Vector3(...point));
  }
  const mesh = scene.world.getObjectByName(object);
  if (kind === 'object-local' && mesh && point?.length === 3 && point.every(Number.isFinite)) {
    return project(scene.camera, mesh.localToWorld(new THREE.Vector3(...point)));
  }
  if (kind === 'mesh-edge' && mesh?.isMesh && !mesh.isInstancedMesh) return nearestProjectedEdge(scene, mesh, marker);
  if (kind === 'instance-center' && mesh?.isInstancedMesh && Number.isInteger(index) && index >= 0 && index < mesh.count) {
    const matrix = new THREE.Matrix4();
    mesh.getMatrixAt(index, matrix);
    return project(scene.camera, new THREE.Vector3().setFromMatrixPosition(matrix).applyMatrix4(mesh.matrixWorld));
  }
  throw new Error('Invalid projection proxy for ' + marker.id + ' on ' + object);
}

function reprojection(scene, marker) {
  const p = measureProjection(scene, marker);
  if (p.u === undefined) return p;
  const du = p.u - (marker.x + .5) / REF_WIDTH;
  const dv = p.v - (marker.y + .5) / REF_HEIGHT;
  return { ...p, du, dv, dist: Math.hypot(du, dv), dxPx: du * REF_WIDTH, dyPx: dv * REF_HEIGHT,
    distPx: Math.hypot(du * REF_WIDTH, dv * REF_HEIGHT) };
}

function buildAnchorComparison(spec, before, after, compareCameraVersions) {
  const frames = spec.anchors.map(anchor => {
    const { nativeFrame, nativeTimeSeconds: t, requestedTimeSeconds, markers } = anchor;
    if (nativeFrame !== Math.round(requestedTimeSeconds * NATIVE_FPS) || t !== nativeFrame / NATIVE_FPS) {
      throw new Error('Reference frame or native time is inconsistent at ' + requestedTimeSeconds + 's');
    }
    for (const scene of [before, after]) scene.seek(t, ASPECT, HEIGHT);
    for (const prop of ['position', 'quaternion', 'projectionMatrix']) {
      if (!compareCameraVersions && !before.camera[prop].equals(after.camera[prop])) {
        throw new Error('Before/after geometry comparison uses different camera ' + prop + ' at ' + t);
      }
    }
    return { ...anchor, markers: markers.map(marker => {
      const { x, y } = marker;
      if (![x, y].every(Number.isInteger) || x < 0 || x >= REF_WIDTH || y < 0 || y >= REF_HEIGHT) {
        throw new Error('Invalid manual reference position for ' + marker.id + ' at frame ' + nativeFrame);
      }
      return { ...marker, nativeFrame, asset: spec.assetGroups?.[marker.id],
        referenceU: (x + .5) / REF_WIDTH, referenceV: (y + .5) / REF_HEIGHT,
        before: reprojection(before, marker.beforeProxy ? { ...marker, proxy: marker.beforeProxy } : marker),
        after: reprojection(after, marker) };
    }) };
  });
  const all = frames.flatMap(frame => frame.markers);
  const paired = all.filter(marker => Number.isFinite(marker.before.distPx) && Number.isFinite(marker.after.distPx));
  const summarize = key => {
    const values = paired.map(marker => marker[key].distPx).sort((a, b) => a - b);
    if (!values.length) throw new Error('No common valid landmarks for before/after comparison');
    return { meanPx: values.reduce((total, value) => total + value, 0) / values.length,
      rmsPx: Math.hypot(...values) / Math.sqrt(values.length),
      medianPx: (values[(values.length - 1) >> 1] + values[values.length >> 1]) / 2,
      maxPx: values.at(-1) };
  };
  return { frames, summary: { frames: frames.length, marks: all.length, compared: paired.length,
    distinct: new Set(all.map(marker => marker.id)).size,
    newlyProjected: all.filter(marker => !Number.isFinite(marker.before.distPx) && Number.isFinite(marker.after.distPx)).length,
    before: summarize('before'), after: summarize('after'),
    improved: paired.filter(marker => marker.after.distPx < marker.before.distPx).length } };
}

export function checkAssetRegression(alignment, spec) {
  if (!spec.assetGroups) return null;
  const observed = alignment.frames.flatMap(frame => frame.markers);
  const assets = new Map(), failures = [];
  const limits = { alignedWithinPx: 40, assetMeanDriftPx: 5, anchorDriftPx: 8, uncertaintyMultiplier: 1.5 };
  for (const [id, asset] of Object.entries(spec.assetGroups)) {
    if (!assets.has(asset)) assets.set(asset, []);
    if (!observed.some(marker => marker.id === id)) failures.push(`missing registered observation ${id}`);
  }
  for (const marker of observed) {
    if (!assets.has(marker.asset)) {
      failures.push(`observation ${marker.id} has no core asset assignment`);
      continue;
    }
    assets.get(marker.asset).push(marker);
  }
  const results = {};
  const mean = values => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  for (const [asset, rows] of assets) {
    const required = spec.requiredNativeFrames?.[asset] ?? [];
    const covered = new Set(rows.map(marker => marker.nativeFrame));
    for (const frame of required) {
      if (!covered.has(frame)) failures.push(`${asset} lacks required frame ${frame}`);
    }
    const paired = rows.filter(({ before, after }) => Number.isFinite(before.distPx) && Number.isFinite(after.distPx));
    const beforeMeanPx = mean(paired.map(marker => marker.before.distPx));
    const afterMeanPx = mean(paired.map(marker => marker.after.distPx));
    const changePx = afterMeanPx === null ? null : afterMeanPx - beforeMeanPx;
    const recoveries = rows.filter(({ before, after, allowBaselineClipping }) => allowBaselineClipping
      && !Number.isFinite(before.distPx) && after.projectionState === 'inside');
    if (paired.length + recoveries.length !== rows.length) failures.push(`${asset} loses comparable projections`);
    if (changePx > limits.assetMeanDriftPx) failures.push(`${asset} mean error increases by ${changePx.toFixed(2)} px`);
    let protectedCount = 0;
    for (const marker of paired) {
      const { before, after, uncertaintyPx, id, nativeFrame } = marker;
      if (before.projectionState !== 'inside' || before.distPx > limits.alignedWithinPx) continue;
      protectedCount++;
      const limit = Math.max(limits.anchorDriftPx, (uncertaintyPx ?? 0) * limits.uncertaintyMultiplier);
      const difference = after.distPx - before.distPx;
      if (after.projectionState !== 'inside' || difference > limit) {
        failures.push(`${asset}/${id} at f${nativeFrame} regresses by ${difference.toFixed(2)} px or leaves the frame`);
      }
    }
    results[asset] = { observations: rows.length, paired: paired.length, recovered: recoveries.length,
      protectedCount, beforeMeanPx, afterMeanPx, changePx };
  }
  if (!(alignment.summary.after.meanPx < alignment.summary.before.meanPx)) failures.push('the overall mean does not improve');
  return { status: failures.length ? 'FAIL' : 'PASS', limits, assets: results, failures };
}

function csv(value) {
  if (value === undefined || value === null) return '';
  if (typeof value === 'number') return value.toFixed(9);
  return /[",\r\n]/.test(value) ? '"' + value.replaceAll('"', '""') + '"' : value;
}

function anchorCsv(alignment) {
  const fields = ['projectionState', 'depth', 'u', 'v', 'du', 'dv', 'dist', 'dxPx', 'dyPx', 'distPx'];
  const header = ['requested_time_s', 'native_frame24', 'native_time_s', 'asset', 'landmark', 'label', 'measurement',
    'reference_x_idx', 'reference_y_idx', 'reference_u', 'reference_v', 'uncertainty_px', 'flags',
    ...['before', 'after'].flatMap(phase => fields.map(field => phase + '_' + field))];
  const rows = alignment.frames.flatMap(frame => frame.markers.map(marker => [
    frame.requestedTimeSeconds, frame.nativeFrame, frame.nativeTimeSeconds, marker.asset, marker.id, marker.label,
    marker.proxy?.kind ?? 'fixed-3d-landmark',
    marker.x, marker.y, marker.referenceU, marker.referenceV, marker.uncertaintyPx,
    marker.occlusionFlags?.join('|'), ...['before', 'after'].flatMap(phase => fields.map(field => marker[phase][field])),
  ]));
  return [header, ...rows].map(row => row.map(csv).join(',')).join('\n') + '\n';
}

function segmentCsv(alignment) {
  const phases = ['before', 'after'];
  const fields = ['lengthPx', 'lengthRatio', 'tiltDeg', 'tiltErrorDeg'];
  const header = ['native_frame24', 'native_time_s', 'segment', 'measurement', 'reference_length_px', 'reference_tilt_deg',
    ...phases.flatMap(phase => fields.map(field => phase + '_' + field))];
  const shape = (a, b) => ({
    lengthPx: Math.hypot(b.x - a.x, b.y - a.y),
    tiltDeg: Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI,
  });
  const rows = alignment.frames.flatMap(frame => {
    const byId = new Map(frame.markers.map(marker => [marker.id, marker]));
    return (frame.segments ?? []).map(segment => {
      const [a, b] = segment.endpoints.map(id => byId.get(id));
      if (!a || !b) throw new Error('Missing endpoints for segment ' + segment.id + ' at frame ' + frame.nativeFrame);
      const reference = shape(a, b);
      const measurements = phases.flatMap(phase => {
        if (!Number.isFinite(a[phase].x) || !Number.isFinite(b[phase].x)) return Array(fields.length).fill(null);
        const measured = shape(a[phase], b[phase]);
        const tiltError = (measured.tiltDeg - reference.tiltDeg + 540) % 360 - 180;
        return [measured.lengthPx, reference.lengthPx > 0 ? measured.lengthPx / reference.lengthPx : null,
          measured.tiltDeg, tiltError];
      });
      return [frame.nativeFrame, frame.nativeTimeSeconds, segment.id, segment.diagnosticOnly ? 'screen outline' : 'fixed endpoints',
        reference.lengthPx, reference.tiltDeg, ...measurements];
    });
  });
  return [header, ...rows].map(row => row.map(csv).join(',')).join('\n') + '\n';
}

function diagnose(before, after, v13Seek) {
  const geometry = [before, after].map(scene => {
    scene.seek(FOCUS_T, ASPECT, HEIGHT);
    return Object.fromEntries(landmarks.map(id => [id, worldPoint(scene, id)]));
  });
  // Verify that the experiment separates fixed structure from camera motion.
  // Use the scene's actual near and far values in this fully settled section.
  const cameras = [before, after].map(({ camera }) => camera.clone());
  for (const [index, scene] of [before, after].entries()) {
    for (const t of [19, 20.50]) {
      scene.seek(t, ASPECT, HEIGHT);
      if (landmarks.some(id => geometry[index][id].distanceTo(worldPoint(scene, id)) > 1e-7)) {
        throw new Error('The B diagnostic requires fixed world landmarks');
      }
    }
  }
  const poseAt = (index, time) => {
    const g = cameras[index];
    const seek = [v13Seek, v14Seek][index];
    seek(g, time, ASPECT);
    const e = new THREE.Euler().setFromQuaternion(g.quaternion, 'YXZ');
    const pose = { worldY: g.position.y, pitch: THREE.MathUtils.radToDeg(e.x), fov: g.fov };
    return { camera: g, pose };
  };
  const sample = (time, exposure) => {
    const { camera, pose } = poseAt(exposure.camera, time);
    return { ...pose, landmarks: Object.fromEntries(landmarks.map(id => [id,
      project(camera, geometry[exposure.layout][id])])) };
  };
  const entries = [...Array.from({ length: 91 }, (_, i) => (1140 + i) / FPS), FOCUS_T].sort((a, b) => a - b);
  const samples = entries.flatMap(time => cases.map(exposure => {
    const previous = sample(time - DT, exposure), measured = sample(time, exposure), next = sample(time + DT, exposure);
    const rates = Object.fromEntries(cameraKeys.map(key => [key, (next[key] - previous[key]) / (2 * DT)]));
    const points = Object.fromEntries(landmarks.map(id => {
      const a = previous.landmarks[id], b = next.landmarks[id];
      return [id, { ...measured.landmarks[id], vPxPerSecond: a.y !== undefined && b.y !== undefined ? (b.y - a.y) / (2 * DT) : null }];
    }));
    return { time, case: exposure.id, camera: measured, rates, landmarks: points };
  }));
  const focus = samples.filter(sample => sample.time === FOCUS_T);
  const contribution = {};
  for (const id of landmarks) {
    const values = focus.map(row => row.landmarks[id].vPxPerSecond);
    if (values.some(x => !Number.isFinite(x))) continue;
    const [old, cameraOnly, geometryOnly, both] = values.map(Math.abs);
    const total = old - both;
    const cameraReduction = ((old - cameraOnly) + (geometryOnly - both)) / 2;
    const geometryReduction = ((old - geometryOnly) + (cameraOnly - both)) / 2;
    contribution[id] = { speedBeforePxPerSecond: old, speedAfterPxPerSecond: both, reductionPxPerSecond: total,
      cameraReduction, geometryReduction, cameraPercentOfReduction: total ? 100 * cameraReduction / total : null,
      geometryPercentOfReduction: total ? 100 * geometryReduction / total : null };
  }
  return { focusTime: FOCUS_T, derivativeHalfWindowSeconds: DT, units: 'v increases downward; rates in 920×360 px/s',
    geometry: geometry.map(points => Object.fromEntries(Object.entries(points).map(([key, p]) => [key, p.toArray()]))),
    focus, contribution, samples };
}

function diagnosisCsv(data) {
  const pointFields = ['u', 'v', 'x', 'y', 'depth', 'vPxPerSecond', 'projectionState'];
  const header = ['time_s', 'case', 'world_y_m', 'pitch_deg', 'fov_deg', 'world_y_mps', 'pitch_degps', 'fov_degps',
    ...landmarks.flatMap(id => pointFields.map(field => id + '_' + field))];
  const rows = data.samples.map(({ time, case: label, camera, rates, landmarks: points }) => [
    time, label, ...cameraKeys.map(key => camera[key]), ...cameraKeys.map(key => rates[key]),
    ...landmarks.flatMap(id => pointFields.map(field => points[id][field])),
  ]);
  return [header, ...rows].map(row => row.map(csv).join(',')).join('\n') + '\n';
}

async function main() {
  const { values } = parseArgs({ options: {
    before: { type: 'string' }, v13: { type: 'string' }, observations: { type: 'string' }, out: { type: 'string' },
    'compare-camera-versions': { type: 'boolean' },
  } });
  if (!values.before || !values.out) {
    throw new Error('Use --before=<frozen project with the locked camera> --out=<evidence dir>.');
  }
  const defaultFile = values.v13 ? 'stage3-v14-landmarks.json' : 'stage3-v15-landmarks.json';
  const observationPath = values.observations ?? fileURLToPath(new URL(defaultFile, import.meta.url));
  const spec = JSON.parse(await readFile(observationPath, 'utf8'));
  const out = resolve(values.out);
  const { buildHeadlessHaulScene: buildBefore } = await import(modulePath(values.before, 'scripts/check-continuity.mjs'));
  const before = buildBefore();
  const after = buildHeadlessHaulScene();
  try {
    const compareCameraVersions = Boolean(values['compare-camera-versions']);
    const alignment = buildAnchorComparison(spec, before.scene, after.scene, compareCameraVersions);
    const assetGate = checkAssetRegression(alignment, spec);
    const hash = createHash('sha256').update(await readFile(new URL('../src/haul-path.js', import.meta.url))).digest('hex');
    await mkdir(out, { recursive: true });
    const files = {
      'reprojection.csv': anchorCsv(alignment),
      'reprojection.json': JSON.stringify({ version: spec.version, layoutLabels: spec.layoutLabels,
        cameraSHA256: hash, compareCameraVersions, ...alignment, assetGate }, null, 2) + '\n',
    };
    if (alignment.frames.some(frame => frame.segments?.length)) files['reprojection-segments.csv'] = segmentCsv(alignment);
    if (values.v13) {
      const { seekHaulCamera: v13Seek } = await import(modulePath(values.v13, 'src/haul-path.js'));
      const diagnosis = diagnose(before.scene, after.scene, v13Seek);
      files['handoff-b-four-way.csv'] = diagnosisCsv(diagnosis);
      files['handoff-b-four-way.json'] = JSON.stringify(diagnosis, null, 2) + '\n';
      console.log('B at 19.79s · eave and bridge:', JSON.stringify(diagnosis.contribution));
    }
    await Promise.all(Object.entries(files).map(([name, text]) => writeFile(resolve(out, name), text)));
    console.log(JSON.stringify(alignment.summary, null, 2));
    if (assetGate) {
      for (const [name, row] of Object.entries(assetGate.assets)) console.log(name, JSON.stringify(row));
      for (const failure of assetGate.failures) console.log('FAIL ' + failure);
      console.log('Per-asset alignment gate ' + assetGate.status);
    }
    return assetGate?.status === 'FAIL' ? 1 : 0;
  } finally {
    after.restoreDocument();
    before.restoreDocument();
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  process.exitCode = await main();
}
