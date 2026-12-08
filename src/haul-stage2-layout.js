import { addLandmark, fbm, lerp, smooth, v } from './core.js';

export const loaderPlacement = v(3, 24.7, -3.6);
export const quarryCrossingPlacement = v(176.58, -3.70, 89.98);
export const quarryOreLane = { x: -91, z: 137, vx: -18.5, vz: -14, t: 9, size: .46, grade: .033 };
export const quarrySpanFootings = [.04, .63];
export const redTransferSpan = { start: v(-107.1, 73.98, 65.8), end: v(-98, 73, 92) };
export const eastTransferSpan = { start: v(-141.74, 71.29, 62.47), end: v(-68, 61, 94) };

const transferSeats = [redTransferSpan, eastTransferSpan].flatMap(({ start, end }) =>
  quarrySpanFootings.map(u => start.clone().lerp(end, u)));

export function transferSeatBlend(x, z) {
  return Math.max(...transferSeats.map(seat => 1 - smooth(1.55, 3.8, Math.hypot(x - seat.x, z - seat.z))));
}

export function addStage2Point(parent, name, position, terrainCheck) {
  const point = addLandmark(parent, name, position);
  if (terrainCheck) point.userData.terrainCheck = terrainCheck;
  return point;
}

export function gradeStage2Walls(x, z, height, openingPad) {
  const left = smooth(2, 43, x) * (1 - smooth(47, 142, z));
  const far = smooth(47, 137, x) * smooth(52, 173, z);
  if (left === 0 && far === 0) return height;
  const across = x - .22 * z + 5 * Math.sin(z * .045);
  const cutFace = smooth(32, 78, x) * (6 + 9 * fbm(x * .065, z * .039));
  const bench = 47 + 14 * smooth(15, 31, across) + 23 * smooth(34, 49, across)
    + 23 * smooth(65, 83, across) + 30 * smooth(96, 126, across)
    + 36 * smooth(142, 190, across) + 32 * smooth(230, 363, across) + cutFace;
  const blend = Math.max(left, .88 * far) * (1 - openingPad);
  return lerp(height, Math.max(height, bench), blend);
}

export function gradeQuarryOreLane(x, z, height) {
  const along = (x - quarryOreLane.x) * oreLaneX + (z - quarryOreLane.z) * oreLaneZ;
  return lerp(height, 47.75 + quarryOreLane.grade * along, quarryOreLaneBlend(x, z));
}

const oreSpeed = Math.hypot(quarryOreLane.vx, quarryOreLane.vz);
const oreLaneX = quarryOreLane.vx / oreSpeed, oreLaneZ = quarryOreLane.vz / oreSpeed;

export function quarryOreLaneBlend(x, z) {
  const dx = x - quarryOreLane.x, dz = z - quarryOreLane.z;
  const along = Math.abs(dx * oreLaneX + dz * oreLaneZ);
  const across = Math.abs(dx * oreLaneZ - dz * oreLaneX);
  return (1 - smooth(4.3, 9.5, across)) * (1 - smooth(41, 55, along));
}
