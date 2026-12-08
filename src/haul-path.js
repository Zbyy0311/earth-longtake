import * as THREE from 'three';
import { channelTrack, lerp, v } from './core.js';
import { STAGE1_FLAT_Y, leadLane, stage1Frame, transportPoint } from './haul-traffic.js';

export { haulViewPoint, loaderPoint } from './haul-layout-projection.js';

export const haulCameraWindow = { start: 0, end: 26.25 };

// Survey datum used by the existing geometry and its clearance checks.
export const stage3Frame = {
  origin: v(-917.3926025214438, 49.62024924458907, -385.72235359207286),
  yaw: .974705920412234,
  scale: 1.8,
};

const ramp = THREE.MathUtils.smootherstep;
const radians = THREE.MathUtils.degToRad;
const orientation = new THREE.Euler(0, 0, 0, 'YXZ');
const startX = 13.656727124938183;
const startY = 46.22;
const startZ = 2.5737531648649004;

// Integral of the quintic ramp from its onset. Its derivative is the ramp
// itself, so it joins constant speeds with continuous acceleration and jerk.
function integratedRamp(value, onset, end) {
  const duration = end - onset;
  const u = THREE.MathUtils.clamp((value - onset) / duration, 0, 1);
  return duration * u ** 4 * (2.5 + u * (u - 3)) + Math.max(0, value - end);
}

// Each ramp changes the westward pace of the same rail. The machine pass
// relaxes the outgoing pace over several seconds without reversing it.
const paceChanges = [
  [3.15, 6.45, 29.47],
  [7.65, 12.10, 136.61],
  [11.60, 15.55, -110.46],
  [15.45, 19.60, 115.66],
  [18.65, 22.20, 114.95],
  [22.00, 24.40, 5.66],
];

function westwardProgress(t) {
  let distance = 4.75 * t;
  for (const [onset, end, change] of paceChanges) {
    distance += change * integratedRamp(t, onset, end);
  }
  return distance;
}

function altitude(t) {
  return startY
    + 42 * ramp(t, 3.15, 7.75)
    + 23 * ramp(t, 5.45, 14.70)
    + 2.25 * integratedRamp(t, 8.00, 10.00)
    + 34 * ramp(t, 18.00, 21.00)
    + 45 * integratedRamp(t, 18.25, 21.65)
    + 26 * integratedRamp(t, 22.20, 24.10);
}

function railDepth(west) {
  // Follow the convoy into a single broad turn. The long pit retreat holds
  // its direction through the bridge while the final bend gently opens.
  return startZ - 80.47 * Math.expm1(-west / 25)
    - .425 * integratedRamp(west, 90, 275)
    - .39965 * integratedRamp(west, 610, 1000)
    + .13060 * integratedRamp(west, 1330, 1850);
}

// Opening 0.00-6.50s head-on-to-broadside orbiting camera track in Hero truck local frame:
// [t, relAlong(ahead+), relSide(camera-), camHeightAboveFlatY, pitchDeg, yawDeg, fovDeg]
// Starts nearly head-on ahead-right (theta ~16 deg @0.00s -> ~26 deg @0.88s -> ~48 deg @1.76s -> ~69 deg @2.61s -> ~85 deg @3.60s),
// transitions cleanly through the 2.86-3.25s foreground wipe into the approved 3.60-6.50s framing,
// and merges via quintic smootherstep ramp(t, 4.85, 6.50) into the locked base rail so
// t >= 6.50s is bit-exact identical to v2-full-cam-r4 with C2 continuity at 6.50s.
const openingLeadTrack = channelTrack([
  [0.00, 11.2,  -3.1,  0.58,   3.6,  -27.0, 26.5],
  [0.88, 10.2,  -4.60, 0.54,   4.4,  -45.5, 33.6],
  [1.76,  6.8,  -7.6,  0.72,   5.2,  -66.8, 31.2],
  [2.61,  4.0, -10.4,  1.45,   0.4,  -85.5, 32.5],
  [3.60,  1.2, -13.8,  5.50, -16.8, -110.5, 33.0],
  [4.73,  3.0, -24.0, 17.50, -34.2, -104.5, 34.0],
  [5.60,  2.5, -36.5, 27.50, -30.5, -105.2, 34.5],
  [6.50,  1.6, -59.5, 39.20, -27.8, -105.8, 34.7],
]);
const openingHeroPos = v(0, 0, 0);

export function seekHaulCamera(camera, t, aspect) {
  const west = westwardProgress(t);
  let camX = startX - west;
  let camY = altitude(t);
  let camZ = railDepth(west);

  // The high oblique view is established while the convoy recedes and is
  // carried through the dust and machinery before the bridge levels out.
  let pitch = -27.8 * ramp(t, 1.80, 6.35)
    + 4.7 * ramp(t, 7.00, 9.15) - 4.7 * ramp(t, 9.85, 14.00)
    - 2.7 * ramp(t, 16.20, 18.95) + 19.7 * ramp(t, 18.90, 21.65)
    + 6.7 * ramp(t, 22.95, 26.30);
  let yaw = -37.17816585732686 - 79.4 * ramp(t, .36, 3.39)
    + 10.8 * ramp(t, 3.97, 6.55) - 17.3 * ramp(t, 7.10, 13.80)
    - 3.75 * ramp(t, 10.30, 16.25) + 3.2 * ramp(t, 16.70, 19.45)
    - 1.8 * ramp(t, 19.60, 21.40) + .5 * ramp(t, 23.65, 26.25);
  const roll = (2.8 * ramp(t, 8.80, 10.35) + 8.0 * ramp(t, 10.70, 14.00))
    * (1 - ramp(t, 18.02, 18.60))
    + 6.4 * ramp(t, 19.10, 21.15) * (1 - ramp(t, 22.25, 24.35));
  let fov = 12.2 + 22.48 * ramp(t, .45, 3.65)
    + 4.72 * ramp(t, 11.00, 19.00) + 3.10 * ramp(t, 18.50, 23.20);

  if (t < 6.50) {
    const [along, side, height, oPitch, oYaw, oFov] = openingLeadTrack(t);
    transportPoint(leadLane, t, openingHeroPos);
    const oX = openingHeroPos.x + along * stage1Frame.forward.x + side * stage1Frame.right.x;
    const oY = STAGE1_FLAT_Y + height;
    const oZ = openingHeroPos.z + along * stage1Frame.forward.z + side * stage1Frame.right.z;
    const blend = ramp(t, 4.85, 6.50);
    camX = lerp(oX, camX, blend);
    camY = lerp(oY, camY, blend);
    camZ = lerp(oZ, camZ, blend);
    pitch = lerp(oPitch, pitch, blend);
    yaw = lerp(oYaw, yaw, blend);
    fov = lerp(oFov, fov, blend);
  }

  camera.position.set(camX, camY, camZ);
  camera.quaternion.setFromEuler(orientation.set(radians(pitch), radians(yaw), radians(roll), 'YXZ'));

  camera.fov = fov;
  camera.aspect = aspect;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
}
