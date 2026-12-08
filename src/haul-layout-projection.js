import * as THREE from 'three';
import { channelTrack, shotHeight, shotWidth, v } from './core.js';
import { surveyFov, surveyPoses, transferMarks } from './haul-survey.js';

// These survey poses construct the existing world-space whiteboxes.
const aspectReference = shotWidth / shotHeight;
const measured = new THREE.PerspectiveCamera(surveyFov, aspectReference, .072, 4100);
const positions = channelTrack(surveyPoses.map(row => row.slice(0, 4)));
const align = (q, reference) => q.dot(reference) < 0 ? q.set(-q.x, -q.y, -q.z, -q.w) : q;
const rotations = [];
const identityRotation = new THREE.Quaternion();
for (const row of surveyPoses) {
  const q = new THREE.Quaternion(...row.slice(4)).normalize();
  rotations.push(align(q, rotations.at(-1) ?? identityRotation));
}
const first = surveyPoses[0][0], last = surveyPoses.at(-1)[0];
const tailPosition = surveyPoses.at(-1);
const previousPose = surveyPoses.at(-2);
const earlierPose = surveyPoses.at(-3);
const tailPositionInterval = last - previousPose[0];
const tailSpeed = v(...tailPosition.slice(1, 4)).sub(v(...previousPose.slice(1, 4))).divideScalar(tailPositionInterval);
const previousSpeed = v(...previousPose.slice(1, 4)).sub(v(...earlierPose.slice(1, 4)))
  .divideScalar(previousPose[0] - earlierPose[0]);
const tailAccel = tailSpeed.clone().set(...['x', 'y', 'z'].map(axis => {
  const before = previousSpeed[axis], after = tailSpeed[axis];
  const tangent = before * after > 0 ? 2 * before * after / (before + after) : 0;
  return 2 * (tangent - after) / tailPositionInterval;
}));
const tailRotation = rotations.at(-1).toArray();
const tailInterval = last - surveyPoses.at(-2)[0];
const tailRotationSpeed = rotations.at(-2).toArray().map((value, i) => (tailRotation[i] - value) / tailInterval);
const archivedCarry = t => -.42 * Math.expm1(-(t - last) / .42);

function surveyPosition(t, result) {
  result.fromArray(positions(t));
  if (t > last) {
    const elapsed = t - last;
    const levelTime = .36;
    const blend = .5 * elapsed ** 2 * Math.exp(-elapsed / .14);
    result.x += tailSpeed.x * elapsed + tailAccel.x * blend;
    result.y += tailSpeed.y * (-levelTime * Math.expm1(-elapsed / levelTime))
      + (tailAccel.y + tailSpeed.y / levelTime) * blend;
    result.z += tailSpeed.z * elapsed + tailAccel.z * blend;
  }
  return result;
}

function setProjection(camera, aspect, fov = surveyFov) {
  camera.fov = fov;
  camera.aspect = aspect;
  camera.updateProjectionMatrix();
}

// The original survey projection maps photographed landmarks into fixed world
// coordinates. Keep those construction coordinates as the moving camera is smoothed.
function seekSurveyReference(camera, t, aspect) {
  surveyPosition(t, camera.position);
  const time = THREE.MathUtils.clamp(t, first, last);
  const interval = Math.min(rotations.length - 2, Math.floor((time - first) * 12 + .000001));
  const weight = THREE.MathUtils.clamp((time - surveyPoses[interval][0]) * 12, 0, 1);
  camera.quaternion.copy(rotations[interval]).slerp(rotations[interval + 1], weight);
  if (t > last) camera.quaternion.copy(rotations.at(-2)).slerp(rotations.at(-1), 1 + archivedCarry(t) * 12);
  setProjection(camera, aspect);
  camera.updateMatrixWorld(true);
}

const focalLength = shotHeight * .5 / Math.tan(surveyFov * Math.PI / 360);
const loaderLamp = v(...transferMarks.plantHead);
const local = v(0, 0, 0);

function viewPoint(x, y, depth) {
  return v((x - shotWidth * .5) * depth / focalLength, (shotHeight * .5 - y) * depth / focalLength, -depth)
    .applyQuaternion(measured.quaternion).add(measured.position);
}

export function loaderPoint(t, x, y, depthScale = 1) {
  seekSurveyReference(measured, t, aspectReference);
  const depth = -local.copy(loaderLamp).applyMatrix4(measured.matrixWorldInverse).z;
  return viewPoint(x, y, depth * depthScale / .947);
}

export function haulViewPoint(t, x, y, depth) {
  seekSurveyReference(measured, t, aspectReference);
  return viewPoint(x, y, depth);
}
