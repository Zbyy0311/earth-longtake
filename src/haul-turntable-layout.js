import { lerp, smooth } from './core.js';

export const turntableSurvey = { x: -830, z: -140, heading: .974705920412234 + Math.PI };
export const turntableToe = {
  radius: Math.hypot(23.3, 62.45),
  bearing: Math.atan2(-62.45, -23.3),
  halfArc: .144,
  deckY: 65.55,
};

export const turntableApronProfile = [
  [30.6, 86.15], [44, 84.8], [54, 78.3],
  [turntableToe.radius - 4.8, turntableToe.deckY], [turntableToe.radius, turntableToe.deckY],
];

function apronElevation(radius) {
  for (let i = 1; i < turntableApronProfile.length; i++) {
    const [a, y0] = turntableApronProfile[i - 1];
    const [b, y1] = turntableApronProfile[i];
    if (radius <= b) return lerp(y0, y1, Math.max(0, (radius - a) / (b - a)));
  }
  return turntableToe.deckY;
}

export function gradeTurntableToe(x, z, existing) {
  if (x < -874 || x > -832 || z < -216 || z > -159) return existing;
  const dx = x - turntableSurvey.x, dz = z - turntableSurvey.z;
  const radius = Math.hypot(dx, dz);
  const bearing = Math.atan2(dz, dx);
  const toe = turntableToe;
  const amount = smooth(26.5, 30, radius)
    * smooth(toe.radius + 5, toe.radius + 1.6, radius)
    * smooth(toe.halfArc + .075, toe.halfArc + .031, Math.abs(bearing - toe.bearing));
  return lerp(existing, Math.min(existing, apronElevation(radius) - 1.85), amount);
}
