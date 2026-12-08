import * as THREE from 'three';
import {
  buildHeadlessHaulScene,
  cameraHorizonSlopeDeg,
  projectWorldPoint,
  resolveWheelObjects,
  CHECK_ASPECT,
  CHECK_HEIGHT,
} from './check-continuity.mjs';

const failures = [];
const warnings = [];
const points = new Map();
const camera = new THREE.PerspectiveCamera(42, CHECK_ASPECT, .072, 15000);
const wheelTargetRows = [
  { time: 15.50, role: 'L' },
  { time: 15.50, role: 'M', x: [18, 64], y: [0, 90] },
  { time: 15.50, role: 'R', x: [84, 100] },
  { time: 15.63, role: 'L' },
  { time: 15.63, role: 'M', x: [53, 64] },
  { time: 15.63, role: 'R', x: [82, 100] },
  { time: 16.00, role: 'L', x: [13, 46], y: [0, 69] },
  { time: 16.00, role: 'M', x: [45, 77], y: [0, 87] },
  { time: 16.00, role: 'R', x: [76, 100], y: [0, 92] },
  { time: 17.00, role: 'L', x: [49, 58], y: [0, 46] },
  { time: 17.00, role: 'M', x: [64, 73], y: [0, 47] },
  { time: 17.00, role: 'R', x: [71, 81], y: [0, 45] },
  { time: 17.50, role: 'L', x: [55, 62], y: [16, 43] },
  { time: 17.50, role: 'M', x: [61, 69], y: [10, 43] },
  { time: 17.50, role: 'R', x: [67, 74], y: [16, 42] },
];

function fail(message) {
  failures.push(message);
  console.log(`FAIL ${message}`);
}

function warn(message) {
  warnings.push(message);
  console.log(`WARN ${message}`);
}

function getLandmark(world, name) {
  if (points.has(name)) return points.get(name);
  const object = world.getObjectByName(name);
  points.set(name, object ?? null);
  return object;
}

function projectedObject(cameraToUse, object) {
  return projectWorldPoint(cameraToUse, object);
}

function projectWheelCylinder(cameraToUse, wheel) {
  const center = wheel.object.getWorldPosition(new THREE.Vector3());
  const axis = new THREE.Vector3(0, 0, 1).transformDirection(wheel.object.matrixWorld).normalize();
  const radialX = new THREE.Vector3(1, 0, 0).transformDirection(wheel.object.matrixWorld).normalize();
  const radialY = new THREE.Vector3().crossVectors(axis, radialX).normalize();
  const { radius, halfWidth } = wheel.clearance;
  const samples = [];
  for (let axialIndex = 0; axialIndex <= 24; axialIndex++) {
    const end = THREE.MathUtils.lerp(-halfWidth, halfWidth, axialIndex / 24);
    for (let index = 0; index < 360; index++) {
      const angle = index * Math.PI * 2 / 360;
      const point = center.clone()
        .addScaledVector(axis, end)
        .addScaledVector(radialX, radius * Math.cos(angle))
        .addScaledVector(radialY, radius * Math.sin(angle));
      samples.push(projectWorldPoint(cameraToUse, point));
    }
  }
  const front = samples.filter((point) => point.inFront);
  const visible = front.filter((point) => point.inClipRange);
  const projected = visible.length ? visible : front;
  if (!projected.length) return { state: 'behind-camera', points: samples.length };
  const extent = {
    x: [Math.min(...projected.map((point) => point.x)), Math.max(...projected.map((point) => point.x))],
    y: [Math.min(...projected.map((point) => point.y)), Math.max(...projected.map((point) => point.y))],
    hub: projectWorldPoint(cameraToUse, center),
    samples: projected.length,
    clippedNear: front.length < samples.length,
    clippedFar: visible.length < front.length,
    offscreen: projected.some((point) => point.x < 0 || point.x > 100 || point.y < 0 || point.y > 100),
  };
  return extent;
}

function formatRange(range) {
  return `[${range[0].toFixed(2)},${range[1].toFixed(2)}]`;
}

function inRange(value, range) {
  return value >= range[0] && value <= range[1];
}

function checkPointTarget(label, time, point, target, tolerance) {
  const dx = point.x - target[0], dy = point.y - target[1];
  const accepted = point.inClipRange && Math.abs(dx) <= tolerance && Math.abs(dy) <= tolerance;
  console.log(`${accepted ? 'PASS' : 'FAIL'} ${label} t=${time.toFixed(2)} measured=(${point.x.toFixed(2)}%,${point.y.toFixed(2)}%) target=(${target[0].toFixed(2)}%,${target[1].toFixed(2)}%) delta=(${dx.toFixed(2)},${dy.toFixed(2)}) tol=±${tolerance.toFixed(1)}% depth=${point.depth.toFixed(2)}m${point.inClipRange ? '' : ' clipped'}`);
  if (!accepted) fail(`${label} at ${time.toFixed(2)}s is outside ±${tolerance}% x/y tolerance`);
}

function projectedDirection(cameraToUse, origin, direction) {
  const cameraDirection = direction.clone().transformDirection(cameraToUse.matrixWorldInverse);
  if (Math.abs(cameraDirection.z) < 1e-10) return { x: Infinity, y: Infinity, direction: cameraDirection };
  const ndcX = cameraToUse.projectionMatrix.elements[0] * cameraDirection.x / -cameraDirection.z;
  const ndcY = cameraToUse.projectionMatrix.elements[5] * cameraDirection.y / -cameraDirection.z;
  return {
    x: (ndcX + 1) * 50,
    y: (1 - ndcY) * 50,
    direction: cameraDirection,
    origin,
    depth: Infinity,
    inClipRange: true,
  };
}

function checkVanishingPoint(label, time, point, target, tolerance) {
  const dx = point.x - target[0], dy = point.y - target[1];
  const accepted = Math.abs(dx) <= tolerance && Math.abs(dy) <= tolerance;
  console.log(`${accepted ? 'PASS' : 'FAIL'} ${label} t=${time.toFixed(2)} projectedVP=(${point.x.toFixed(2)}%,${point.y.toFixed(2)}%) target=(${target[0].toFixed(2)}%,${target[1].toFixed(2)}%) delta=(${dx.toFixed(2)},${dy.toFixed(2)}) tol=±${tolerance.toFixed(1)}%`);
  if (!accepted) fail(`${label} at ${time.toFixed(2)}s is outside ±${tolerance}% x/y tolerance`);
}

function projectedSegmentAngle(cameraToUse, first, second) {
  const a = projectedObject(cameraToUse, first);
  const b = projectedObject(cameraToUse, second);
  return {
    angle: THREE.MathUtils.radToDeg(Math.atan2(b.y - a.y, (b.x - a.x) * cameraToUse.aspect)),
    first: a,
    second: b,
  };
}

function compareAngle(label, time, measured, target, tolerance) {
  const error = Math.abs(measured - target);
  console.log(`${error <= tolerance ? 'PASS' : 'FAIL'} ${label} t=${time.toFixed(2)} measured=${measured.toFixed(2)}deg target=${target.toFixed(2)}deg error=${error.toFixed(2)}deg tol=±${tolerance.toFixed(1)}deg`);
  if (error > tolerance) fail(`${label} at ${time.toFixed(2)}s is outside ±${tolerance} degrees`);
}

function stageLandmark(world, name, time, target, tolerance, role) {
  const marker = getLandmark(world, name);
  if (!marker) {
    fail(`missing ${role} marker '${name}'`);
    return null;
  }
  const point = projectedObject(camera, marker);
  checkPointTarget(role, time, point, target, tolerance);
  return point;
}

console.log('Stage 3 actual geometry framing checks');
console.log('Wheel-cylinder projection uses each named pivot userData.clearance radius/halfWidth across 24 axial slices and 360 angular samples. Wheel/turntable ranges are source-film outlines without numeric tolerances, so deviations are reported as WARN and do not fail the checker. Occlusion is unmeasured.');

const built = buildHeadlessHaulScene();
const { scene, restoreDocument } = built;
try {
  const world = scene.world;
  const stage3World = world.getObjectByName('stage3World');
  const excavator = world.getObjectByName('stage2MegaExcavator');
  if (!stage3World) fail("missing group 'stage3World'");
  if (!excavator) fail("missing group 'stage2MegaExcavator'");
  const wheels = resolveWheelObjects(excavator, true);
  const wheelByRole = new Map(wheels.map((wheel) => [wheel.role, wheel]));

  scene.seek(14, CHECK_ASPECT, CHECK_HEIGHT);
  world.updateMatrixWorld(true);
  camera.copy(scene.camera, false);
  for (const name of ['stage2RevealMastLeft', 'stage2RevealMastRight']) {
    const top = getLandmark(world, `${name}Top`), foot = getLandmark(world, `${name}Foot`);
    if (!top || !foot) {
      fail(`incomplete reveal mast ${name}`);
      continue;
    }
    const a = projectedObject(scene.camera, top), b = projectedObject(scene.camera, foot);
    const spine = top.getWorldPosition(new THREE.Vector3()).sub(foot.getWorldPosition(new THREE.Vector3()));
    const inFrame = [a, b].every(point => point.inClipRange && inRange(point.x, [28, 69]) && inRange(point.y, [3, 96]));
    if (!inFrame || !inRange(a.y, [5, 48]) || Math.hypot(spine.x, spine.z) > 1e-6 || spine.y <= 0) {
      fail(`14.00s ${name} is clipped, outside the upper-middle framing, or not plumb`);
    } else {
      console.log(`PASS 14.00s ${name} top=(${a.x.toFixed(2)}%,${a.y.toFixed(2)}%) foot=(${b.x.toFixed(2)}%,${b.y.toFixed(2)}%)`);
    }
  }
  stageLandmark(world, 'stage2RevealWheelHub', 14, [37.9, 33.3], 9, 'approach excavator wheel hub');

  let highestTopRay = -Infinity;
  for (let frame = 873; frame <= 885; frame++) {
    scene.seek(frame / 60, CHECK_ASPECT, CHECK_HEIGHT);
    for (const x of [-1, 1]) {
      const ray = new THREE.Vector3(x, 1, 0).unproject(scene.camera).sub(scene.camera.position).normalize();
      highestTopRay = Math.max(highestTopRay, ray.y);
    }
  }
  const topRayAngle = THREE.MathUtils.radToDeg(Math.asin(highestTopRay));
  console.log(`High view 14.55-14.75 top-edge maximum elevation=${topRayAngle.toFixed(3)}deg`);
  if (!(topRayAngle < 0)) fail('high view horizon crosses the top edge between 14.55s and 14.75s');

  for (const { time, role, x, y } of wheelTargetRows) {
    scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
    world.updateMatrixWorld(true);
    camera.copy(scene.camera, false);
    const wheel = wheelByRole.get(role);
    if (!wheel?.object || !wheel.clearance) {
      fail(`wheel ${role} lacks named pivot or real clearance envelope at ${time.toFixed(2)}s`);
      continue;
    }
    const bounds = projectWheelCylinder(camera, wheel);
    if (!bounds.x) {
      console.log(`WHEEL t=${time.toFixed(2)} ${role} raw=behind-camera targetX=${x ? formatRange(x) : 'not-specified'}${y ? ` targetY=${formatRange(y)}` : ''}`);
      warn(`wheel ${role} at ${time.toFixed(2)}s is behind the camera. The source-film outline is not treated as a failed numeric tolerance.`);
      continue;
    }
    const xMatch = x && bounds.x[0] >= x[0] && bounds.x[1] <= x[1];
    const yMatch = !y || (bounds.y[0] >= y[0] && bounds.y[1] <= y[1]);
    const status = !x ? 'NO_OUTLINE_TARGET' : xMatch && yMatch ? 'WITHIN_OUTLINE' : 'OUTLINE_DEVIATION';
    const detail = `${status} t=${time.toFixed(2)} wheel=${role} rawX=${formatRange(bounds.x)} rawY=${formatRange(bounds.y)} hub=(${bounds.hub.x.toFixed(2)}%,${bounds.hub.y.toFixed(2)}%) targetX=${x ? formatRange(x) : 'not-specified'}${y ? ` targetY=${formatRange(y)}` : ''} radius=${wheel.clearance.radius.toFixed(4)}m halfWidth=${wheel.clearance.halfWidth.toFixed(4)}m sampled=${bounds.samples} nearClipped=${bounds.clippedNear} farClipped=${bounds.clippedFar} screenClipped=${bounds.offscreen} occlusion=not-tested`;
    console.log(detail);
    if (x && (!xMatch || !yMatch)) warn(`wheel ${role} at ${time.toFixed(2)}s cylinder edge range exceeds the source-film outline. No wheel tolerance was specified.`);
  }

  for (const time of [15.50, 15.63]) {
    scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
    world.updateMatrixWorld(true);
    camera.copy(scene.camera, false);
    const turntable = getLandmark(world, 'stage2TurntableCenter');
    if (!turntable) {
      fail("missing turntable marker 'stage2TurntableCenter'");
      continue;
    }
    const projected = projectedObject(camera, turntable);
    const targetX = [53, 84], targetY = [41, 96];
    const centerInsideOutline = inRange(projected.x, targetX) && inRange(projected.y, targetY);
    console.log(`${centerInsideOutline ? 'OUTLINE_CENTER_INSIDE' : 'OUTLINE_CENTER_OUTSIDE'} t=${time.toFixed(2)} turntableCenter=(${projected.x.toFixed(2)}%,${projected.y.toFixed(2)}%) targetTurntableExtentX=${formatRange(targetX)} targetTurntableExtentY=${formatRange(targetY)} depth=${projected.depth.toFixed(2)}m occlusion=not-tested`);
    if (!centerInsideOutline) warn(`turntable center is outside the source-film turntable extent at ${time.toFixed(2)}s. Extent is not a center target.`);
  }

  for (const time of [20.00, 20.16, 20.36, 20.68]) {
    scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
    world.updateMatrixWorld(true);
    camera.copy(scene.camera, false);
    const targets = {
      'stage3BeaconL': time === 20 ? [44.2, 37.6] : time === 20.16 ? [48.2, 44.8] : time === 20.36 ? [50.4, 49.3] : [52.0, 51.0],
      'stage3BeaconR': time === 20 ? [61.5, 41.4] : time === 20.16 ? [57.5, 47.3] : time === 20.36 ? [55.7, 50.9] : [55.3, 52.1],
    };
    for (const [name, target] of Object.entries(targets)) stageLandmark(world, name, time, target, 4, name);
  }

  const crestRows = [
    { time: 20.16, leftName: 'stage3CrestFrontLeft', rightName: 'stage3CrestFrontRight', left: [5, 12.3], right: [45, 50.5] },
    { time: 21.08, leftName: 'stage3CrestRearLeft', rightName: 'stage3CrestRearRight', left: [2, 7.2], right: [42, 38.4] },
  ];
  for (const row of crestRows) {
    scene.seek(row.time, CHECK_ASPECT, CHECK_HEIGHT);
    world.updateMatrixWorld(true);
    camera.copy(scene.camera, false);
    stageLandmark(world, row.leftName, row.time, row.left, 6, 'bastion crest left endpoint');
    stageLandmark(world, row.rightName, row.time, row.right, 6, 'bastion crest right endpoint');
  }

  scene.seek(21.94, CHECK_ASPECT, CHECK_HEIGHT);
  world.updateMatrixWorld(true);
  camera.copy(scene.camera, false);
  const pipeNear = getLandmark(world, 'stage3PipeAxisNear');
  const pipeFar = getLandmark(world, 'stage3PipeAxisFar');
  if (!pipeNear || !pipeFar) {
    fail('missing physical pipe axis marker(s) stage3PipeAxisNear/stage3PipeAxisFar');
  } else {
    const nearWorld = pipeNear.getWorldPosition(new THREE.Vector3());
    const farWorld = pipeFar.getWorldPosition(new THREE.Vector3());
    const projected = projectedDirection(camera, nearWorld, farWorld.sub(nearWorld));
    const target = [67.6, 59.1];
    checkVanishingPoint('pipe-gallery direction vanishing point', 21.94, projected, target, 6);
  }

  for (const [time, targetAngle] of [[20.52, 45.5], [21.08, 58], [21.50, 72.5], [22.16, 88]]) {
    scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
    world.updateMatrixWorld(true);
    camera.copy(scene.camera, false);
    const high = getLandmark(world, 'stage3ValleyBranchHigh');
    const low = getLandmark(world, 'stage3ValleyBranchLow');
    if (!high || !low) {
      fail("missing valley viaduct branch markers 'stage3ValleyBranchHigh'/'stage3ValleyBranchLow'");
      continue;
    }
    const segment = projectedSegmentAngle(camera, high, low);
    compareAngle('viaduct branch screen angle', time, segment.angle, targetAngle, 8);
    console.log(`  branch endpoints high=(${segment.first.x.toFixed(2)}%,${segment.first.y.toFixed(2)}%) low=(${segment.second.x.toFixed(2)}%,${segment.second.y.toFixed(2)}%)`);
    if (time === 20.52) {
      checkPointTarget('viaduct T-junction', time, segment.first, [94.5, 26.0], 6);
    }
  }

  scene.seek(20.16, CHECK_ASPECT, CHECK_HEIGHT);
  world.updateMatrixWorld(true);
  camera.copy(scene.camera, false);
  const horizonSlope = cameraHorizonSlopeDeg(camera);
  const horizonPass = horizonSlope >= 3 && horizonSlope <= 5;
  console.log(`${horizonPass ? 'PASS' : 'FAIL'} horizon screen slope t=20.16 measured=${horizonSlope.toFixed(3)}deg target=[3.000,5.000]deg`);
  if (!horizonPass) fail('horizon screen slope at 20.16s is outside +3 to +5 degrees');
} catch (error) {
  fail(`headless framing check threw ${error.stack ?? error}`);
} finally {
  restoreDocument();
}

console.log(`Stage 3 framing result ${failures.length ? 'FAIL' : 'PASS'} failures=${failures.length} warnings=${warnings.length}`);
process.exitCode = failures.length ? 1 : 0;
