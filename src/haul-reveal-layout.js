import { lerp, smooth, v } from './core.js';
import { quarryReveal } from './haul-survey.js';

const scale = .42;
const surveyHub = v(...quarryReveal.wheelTop).add(v(0, 4.34, 0));
const origin = v(-555, 23, -93).addScaledVector(surveyHub, -scale);
// Set the cutting end independently of the crawler and return boom. The
// connecting span follows this fixed hub while the drive stays on its pad.
const worldHub = v(-523, 20, -83);
const wheelHub = worldHub.clone().sub(origin).divideScalar(scale);
const pivot = v(quarryReveal.cuttingPivot[0], 67.11021061751875, quarryReveal.cuttingPivot[2]);
const surveyedTail = v(quarryReveal.returnBoom[0], 268.170809917024, quarryReveal.returnBoom[2]);
const returnStart = pivot.clone().add(v(.6, -3.6, .7));
const returnTip = pivot.clone().lerp(surveyedTail, .91);

export const revealExcavator = { scale, origin, wheelHub, pivot, returnStart, returnTip };
export const revealMasts = [v(-590, 48, -48), v(-609, 51, -40)];

const start = returnStart.clone().multiplyScalar(scale).add(origin);
const end = returnTip.clone().multiplyScalar(scale).add(origin);
const span = end.clone().sub(start);
const spanLengthSq = span.x * span.x + span.z * span.z;
const base = pivot.clone().multiplyScalar(scale).add(origin);
const cuttingSpan = worldHub.clone().sub(base);
const cuttingSpanLengthSq = cuttingSpan.x * cuttingSpan.x + cuttingSpan.z * cuttingSpan.z;

export function gradeRevealTerrain(x, z, existing) {
  if (x < -681 || x > -457 || z < -153 || z > 65) return existing;

  // One grade supports the crawler and mast footings, with a separate cut
  // beneath the bucket-wheel envelope. Existing quarry banks form the sides.
  const landing = smooth(-672, -638, x) * (1 - smooth(-565, -546, x))
    * smooth(-116, -76, z) * (1 - smooth(-23, 13, z));
  const wheelAlong = ((x - base.x) * cuttingSpan.x + (z - base.z) * cuttingSpan.z) / cuttingSpanLengthSq;
  const wheelT = Math.max(0, Math.min(1, wheelAlong));
  const wheelAcross = Math.hypot(x - base.x - wheelT * cuttingSpan.x, z - base.z - wheelT * cuttingSpan.z);
  const wheelCut = 1 - smooth(22, 57, Math.hypot(x - worldHub.x, z - worldHub.z));
  const armCut = (1 - smooth(9, 31, wheelAcross)) * smooth(.20, .50, wheelT);
  const mastSeats = Math.max(...revealMasts.map(p => 1 - smooth(7.3, 12, Math.hypot(x - p.x, z - p.z))));
  const terrace = lerp(existing, Math.min(existing, -5.2), landing);
  const cuttingBench = lerp(terrace, Math.min(terrace, -5.2), Math.max(wheelCut, armCut) * (1 - mastSeats));

  const along = ((x - start.x) * span.x + (z - start.z) * span.z) / spanLengthSq;
  const t = Math.max(0, Math.min(1, along));
  const distance = Math.hypot(x - start.x - t * span.x, z - start.z - t * span.z);
  const boomCut = 1 - smooth(5.6, 12, distance);
  const trench = lerp(start.y, end.y, t) - 3.1;
  return lerp(cuttingBench, Math.min(cuttingBench, trench), boomCut);
}
