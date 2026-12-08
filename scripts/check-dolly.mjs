import * as THREE from 'three';
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import * as liveTrack from '../src/haul-path.js';

const fps = 60;
const angles = ['pitch', 'yaw', 'roll', 'fov'];
const limits = {
  pitch: { speed: 26, acceleration: 105 },
  yaw: { speed: 24, acceleration: 110 },
  roll: { speed: 51, acceleration: 290 },
  fov: { speed: 7.2, acceleration: 20 },
};
const wrap = value => value - 360 * Math.round(value / 360);
const peak = (rows, value) => rows.reduce((best, row) => {
  const magnitude = Math.abs(value(row));
  return magnitude > best.magnitude ? { magnitude, time: row.time } : best;
}, { magnitude: 0, time: rows[0].time });
const fmt = n => n.toFixed(4);

function poseSampler(track) {
  const camera = new THREE.PerspectiveCamera();
  const euler = new THREE.Euler(0, 0, 0, 'YXZ');
  return t => {
    track.seekHaulCamera(camera, t, 1024 / 400);
    euler.setFromQuaternion(camera.quaternion);
    return [...camera.position, ...euler.toArray().slice(0, 3).map(THREE.MathUtils.radToDeg), camera.fov];
  };
}

function checkSeam(sample, t) {
  // Independently extrapolate one-sided cubic jets to the splice using subframes.
  const h = .001;
  const jets = direction => {
    const [a, b, c, d] = [1, 2, 3, 4].map(i => sample(t + direction * i * h));
    return a.map((value, i) => {
      const delta = q => i >= 3 && i <= 5 ? wrap(q[i] - value) : q[i] - value;
      const [u, v, w] = [b, c, d].map(delta);
      return [value - 6 * u + 4 * v - w,
        direction * (57 * u - 42 * v + 11 * w) / (6 * h),
        (-8 * u + 7 * v - 2 * w) / h ** 2];
    });
  };
  const left = jets(-1), right = jets(1);
  const jumps = left.map((jet, i) => jet.map((x, d) => {
    const difference = x - right[i][d];
    return Math.abs(i >= 3 && i <= 5 && d === 0 ? wrap(difference) : difference);
  }));
  return {
    t,
    position: [0, 1, 2].map(d => Math.hypot(...jumps.slice(0, 3).map(jet => jet[d]))),
    optics: [0, 1, 2].map(d => Math.max(...jumps.slice(3).map(jet => jet[d]))),
  };
}

export function checkDollyMotion(csvPath, track = liveTrack) {
  const sample = poseSampler(track);
  const first = 13 * fps, last = Math.round(20.50 * fps);
  const { start, end } = track.quarryRetreat ?? { start: 14, end: 19 };
  const values = [];
  for (let frame = first - 1; frame <= last + 1; frame++) {
    const row = sample(frame / fps);
    const previous = values.at(-1);
    if (previous) for (let i = 3; i <= 5; i++) row[i] = previous[i] + wrap(row[i] - previous[i]);
    values.push(row);
  }
  const rows = values.slice(1, -1).map((pose, i) => {
    const before = values[i], after = values[i + 2];
    const velocity = after.map((value, axis) => (value - before[axis]) * fps / 2);
    const acceleration = after.map((value, axis) => (value - 2 * pose[axis] + before[axis]) * fps ** 2);
    const stepBefore = new THREE.Vector3(...pose.slice(0, 3)).sub(new THREE.Vector3(...before.slice(0, 3)));
    const stepAfter = new THREE.Vector3(...after.slice(0, 3)).sub(new THREE.Vector3(...pose.slice(0, 3)));
    const siteVelocity = new THREE.Vector3(...velocity.slice(0, 3))
      .applyAxisAngle(new THREE.Vector3(0, 1, 0), -track.stage3Frame.yaw);
    return { frame: first + i, time: (first + i) / fps, pose, velocity, acceleration, siteVelocity,
      headingStep: THREE.MathUtils.radToDeg(stepBefore.angleTo(stepAfter)),
      velocityStep: stepBefore.distanceTo(stepAfter) * fps };
  });
  const core = rows.filter(row => row.time >= start && row.time <= end);
  const minRetreat = Math.min(...rows.map(row => -row.siteVelocity.z));
  const minRise = Math.min(...rows.map(row => row.velocity[1]));
  const minAxialShare = Math.min(...core.map(row => -row.siteVelocity.z / row.siteVelocity.length()));
  const lateralSigns = rows.map(row => row.siteVelocity.x)
    .filter(value => Math.abs(value) > .03).map(Math.sign);
  const reversals = lateralSigns.slice(1).filter((sign, i) => sign !== lateralSigns[i]).length;
  const coreSigns = new Set(core.map(row => row.siteVelocity.x).filter(value => Math.abs(value) > .03).map(Math.sign));
  const velocityStep = peak(rows, row => row.velocityStep), coreStep = peak(core, row => row.velocityStep);
  const headingStep = peak(rows, row => row.headingStep);
  const minBank = Math.min(...core.filter(row => row.time <= 18.10).map(row => row.pose[5]));
  const pitchHighView = Math.max(...core.filter(row => row.time >= 14.55).map(row => row.pose[3]));
  const maxLevelError = peak(core.filter(row => row.time >= 18.60), row => row.pose[5]).magnitude;
  const bankReturn = rows.filter(row => row.time > 18.10 && row.time < 18.60);
  const failures = [];
  if (!rows.every(row => [...row.pose, ...row.velocity, ...row.acceleration].every(Number.isFinite))) {
    failures.push('camera pose or derivative is non-finite');
  }
  if (!(minRetreat > 0 && minAxialShare >= .95)) failures.push('camera leaves the main retreat axis');
  if (!(minRise > 0)) failures.push('vertical velocity stops rising or reverses');
  if (coreSigns.size > 1 || reversals > 1) failures.push('lateral signs indicate an S-bend');
  if (velocityStep.magnitude > 4 || coreStep.magnitude > 2.5 || headingStep.magnitude > .9) {
    failures.push('adjacent position velocity vectors change sharply');
  }
  if (pitchHighView > -20 || minBank < 6) failures.push('the high view or counterclockwise bank is lost');
  if (maxLevelError > .02 || bankReturn.some(row => row.velocity[5] > .02)) {
    failures.push('roll fails to level monotonically by 18.60s');
  }

  console.log('Dolly kinematics 13.00–20.50s poses=' + rows.length + ' fps=' + fps);
  console.log('  minimum retreat=' + fmt(minRetreat) + 'm/s  minimum lift=' + fmt(minRise) + 'm/s  axial share on main rail='
    + fmt(minAxialShare) + '  lateral sign changes=' + reversals + ' (survey approach included), '
    + (coreSigns.size > 1 ? 'reversal on main rail' : 'one sign on main rail'));
  console.log('  maximum velocity step=' + fmt(velocityStep.magnitude) + 'm/s/frame at ' + fmt(velocityStep.time)
    + 's  maximum direction step=' + fmt(headingStep.magnitude) + 'deg/frame at ' + fmt(headingStep.time) + 's');
  for (const [index, angle] of angles.entries()) {
    const speed = peak(rows, row => row.velocity[index + 3]);
    const acceleration = peak(rows, row => row.acceleration[index + 3]);
    const limit = limits[angle];
    console.log('  ' + angle + ' max rate=' + fmt(speed.magnitude) + 'deg/s at ' + fmt(speed.time)
      + 's, max acceleration=' + fmt(acceleration.magnitude) + 'deg/s² at ' + fmt(acceleration.time)
      + 's  limits=' + limit.speed + 'deg/s and ' + limit.acceleration + 'deg/s²');
    if (speed.magnitude > limit.speed || acceleration.magnitude > limit.acceleration) {
      failures.push(angle + ' rate or acceleration exceeds the seam envelope');
    }
  }
  const globalRail = Boolean(track.haulCameraWindow);
  const splices = globalRail ? [13, start, end, 20.50]
    : [track.quarryEntryStart ?? 13.28, start, end, track.quarryPitchRelease,
      track.quarryCollarJoin ?? 19.65, track.quarryPitchJoin].filter(Number.isFinite);
  for (const t of splices) {
    const { position, optics } = checkSeam(sample, t);
    const pass = position[0] < 1e-4 && position[1] < .05 && position[2] < 2
      && optics[0] < 1e-4 && optics[1] < .04 && optics[2] < 1;
    console.log('  ' + (pass ? 'PASS' : 'FAIL') + (globalRail ? ' checkpoint ' : ' splice ') + t.toFixed(3) + 's  C0/C1/C2 jumps '
      + 'position=' + position.map(fmt).join(',') + ' m,m/s,m/s²  optics=' + optics.map(fmt).join(',') + ' deg,deg/s,deg/s²');
    if (!pass) failures.push('kinematic derivative mismatch at splice ' + t.toFixed(2) + 's');
  }

  if (csvPath) {
    const names = ['world_x_m', 'world_y_m', 'world_z_m', ...angles.map(angle => angle + '_deg')];
    const header = ['frame60', 'time_s', ...names, ...names.map(name => name + '_per_s'),
      ...names.map(name => name + '_per_s2'), 'site_lateral_mps', 'site_retreat_mps',
      'direction_step_deg', 'velocity_step_mps'];
    const data = rows.map(row => [
      row.frame, row.time, ...row.pose, ...row.velocity, ...row.acceleration,
      row.siteVelocity.x, -row.siteVelocity.z, row.headingStep, row.velocityStep,
    ].map(value => value.toFixed(8)).join(','));
    writeFileSync(csvPath, [header.join(','), ...data, ''].join('\n'));
  }
  return { failures };
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  const { values } = parseArgs({ options: { csv: { type: 'string' }, baseline: { type: 'string' } } });
  const track = values.baseline ? await import(pathToFileURL(resolve(values.baseline, 'src/haul-path.js')).href) : liveTrack;
  const { failures } = checkDollyMotion(values.csv, track);
  for (const failure of failures) console.error('FAIL ' + failure);
  console.log('Dolly kinematics result ' + (failures.length ? 'FAIL' : 'PASS'));
  process.exitCode = failures.length ? 1 : 0;
}
