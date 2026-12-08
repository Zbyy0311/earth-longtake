import * as THREE from 'three';
import { atmosSprites, smooth, v } from './core.js';
import { stage3Frame } from './haul-path.js';
import { buildDollyYard } from './dolly-yard.js';
import { buildStage3Collar } from './stage3-collar.js';

const { origin, scale, yaw } = stage3Frame;
const localPoint = v(0, 0, 0);

export function buildStage3World(parent, mega, haulHeight) {
  const world = new THREE.Group();
  world.name = 'stage3World';
  world.position.copy(origin);
  world.rotation.y = yaw;
  world.scale.setScalar(scale);
  parent.add(world);
  world.updateWorldMatrix(true, false);
  const toWorld = world.matrixWorld.clone();
  const toLocal = toWorld.clone().invert();
  buildDollyYard(world, (x, z) => {
    localPoint.set(x, 0, z).applyMatrix4(toWorld);
    return (haulHeight(localPoint.x, localPoint.z) - origin.y) / scale;
  });
  const seekCollar = buildStage3Collar(world);

  const wheelCenters = ['L', 'M', 'R'].map(id => ({
    head: mega.getObjectByName(`stage2Wheel${id}`),
    point: v(0, 0, 0),
  }));
  const wheelDust = atmosSprites(world, 609472, 48, (rand, i) => [
    (rand() - .5) * 18, rand() * 9.5, (rand() - .5) * 15, 10 + rand() * 16, 5 + rand() * 11,
  ], .61);
  for (const particle of wheelDust) particle.sprite.material.color.setHex(0xf1f2f5);

  const canyonMist = atmosSprites(world, 54924, 52, (rand, i) => {
    if (i < 28) return [-170 + rand() * 340, -64 + rand() * 34, -155 - rand() * 115, 72 + rand() * 58, 28 + rand() * 26];
    return [-190 + rand() * 380, -34 + rand() * 38, -235 - rand() * 125, 82 + rand() * 64, 34 + rand() * 32];
  }, .26);
  const collarMist = atmosSprites(world, 77312, 22, (rand) =>
    [-120 + rand() * 240, 48 + rand() * 44, -375 - rand() * 290, 46 + rand() * 46, 12 + rand() * 15], .16);
  world.traverse(object => {
    if (object.isMesh || object.isSprite) object.frustumCulled = false;
  });

  return (t, camera) => {
    seekCollar(t, camera);
    const dust = smooth(15.28, 16.08, t) * (1 - smooth(17.20, 18.72, t));
    for (const { head, point } of wheelCenters) {
      head.getWorldPosition(point).applyMatrix4(toLocal);
      point.y -= head.userData.clearance.radius / scale - 1.6;
    }
    for (const [i, p] of wheelDust.entries()) {
      const side = i < 16 ? 0 : i < 37 ? 1 : 2;
      const center = wheelCenters[side].point;
      p.sprite.position.set(
        center.x + p.x + 3.8 * Math.sin(p.seed + t * 1.15) + (side === 1 ? 4.5 : 0),
        center.y + p.y + 1.4 * Math.sin(p.seed + t * .95),
        center.z + p.z
      );
      p.sprite.material.opacity = p.opacity * dust * (side === 2 ? .66 : 1);
    }
    const canyon = smooth(15.15, 17.35, t) * (.40 + .60 * smooth(18.4, 19.4, t))
      * (1 - .55 * smooth(21.6, 22.6, t));
    for (const p of canyonMist) {
      p.sprite.position.x = p.x + 16.0 * Math.sin(p.seed + t * .38);
      p.sprite.material.opacity = p.opacity * canyon;
    }
    const collar = smooth(19.6, 20.3, t) * (1 - .65 * smooth(22.4, 23.2, t));
    for (const p of collarMist) {
      p.sprite.position.x = p.x + 18.0 * Math.sin(p.seed + t * .62);
      p.sprite.material.opacity = p.opacity * collar;
    }
  };
}
