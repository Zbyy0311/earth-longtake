import * as THREE from 'three';
import { atmosSprites, dome, lights, smooth, softPatchTexture, v } from './core.js';
import { buildHaulTruck } from './haul-truck.js';
import { loaderPoint, seekHaulCamera, stage3Frame } from './haul-path.js';
import { quarryReveal, quarryTraffic } from './haul-survey.js';
import { quarryOreLane } from './haul-stage2-layout.js';
import { STAGE1_FLAT_Y, leadLane, stage1Frame, transportOrientation, transportPoint } from './haul-traffic.js';
import { buildHaulYard, yardHeight } from './haul-yard.js';
import { buildStage3World } from './dolly-scene.js';
import { driftingSnow } from './mine-weather.js';

const handoffSnow = t => .18 * smooth(7.15, 7.38, t) * (1 - smooth(7.43, 7.65, t));
const loaderSnow = t => smooth(10.35, 10.49, t) * (1 - smooth(10.59, 10.80, t));

function convoy(world, stage1MastsGroup) {
  const vehicles = [];
  function vehicle(x, z, vx, vz, {
    size = 1, lane = null, cruise = -Infinity, heading = Math.atan2(vx, vz),
    cabPaint, options = {}, visibleRange = null, yOffset = 0, timeOffset = 0, name = null, brakeAt = Infinity,
    roadGrade = 0
  } = {}) {
    const model = buildHaulTruck(world, lane === leadLane || size > .55 ? 7.2 : 2.2, cabPaint, options);
    model.root.name = name ?? `HaulTraffic-${vehicles.length + 1}`;
    model.root.scale.setScalar(size);
    model.root.traverse(object => {
      if (object.isInstancedMesh) object.frustumCulled = false;
    });
    const speed = Math.hypot(vx, vz);
    const entry = { ...model, x, z, vx, vz, size, lane, cruise, heading, speed, visibleRange, yOffset, timeOffset, brakeAt,
      roadGrade };
    vehicles.push(entry);
    return entry;
  }
  const initial = transportPoint(leadLane, 0, v(0, 0, 0));
  const fwd = v(leadLane.dx, 0, leadLane.dz);
  const { root: lead } = vehicle(initial.x, initial.z, fwd.x * leadLane.speed, fwd.z * leadLane.speed, {
    size: leadLane.size, lane: leadLane, name: 'Hero'
  });
  const lat = v(leadLane.dz, 0, -leadLane.dx); // +lat = far/background side, -lat = camera side
  const placeRel = (along, side) => initial.clone().addScaledVector(fwd, along).addScaledVector(lat, side);
  const placeAt = (tRef, along, side) => transportPoint(leadLane, tRef, v(0, 0, 0)).addScaledVector(fwd, along).addScaledVector(lat, side);

  // 1. Dark muted preceding heavy convoy truck (exits right 0.00-0.60s; hidden at 1.5s while far off-screen x>129% so aerial FOV never re-captures it at 5.4-6.5s!)
  const precStart = placeRel(5.4, 4.8);
  const precSpeed = leadLane.speed + 5.2;
  vehicle(precStart.x, precStart.z, fwd.x * precSpeed, fwd.z * precSpeed, {
    size: leadLane.size * 1.08, heading: leadLane.heading, cabPaint: 0x1b2026,
    options: { rearLadder: true, bgPlain: true }, visibleRange: [0.0, 1.5]
  });

  // 2. Truly PARKED (speed=0!) blue haul truck in OPEN LEFT DEPOT BAY (33m behind hero tail at t=0 -> x=6-20% on horizon @0.90s, exits left @1.25s, 100% OFF-SCREEN @6.48s!)
  const depotTruck = placeRel(-45.5, 9.0);
  vehicle(depotTruck.x, depotTruck.z, 0, 0, {
    size: leadLane.size * 1.05, heading: leadLane.heading, cabPaint: 0x3b6285,
    options: { bgPlain: true }
  });

  // 3. Primary Foreground Wipe Truck #1 (ZERO visibleRange: enters x=100% @2.75s, full wipe 2.94-3.17s, exits x<0% @3.32s, d>=3.43m!)
  const wipeT = 3.04;
  const wipeCenter = placeAt(wipeT, 1.0, -5.8);
  const wipeSpeed = 27.5;
  const oppHeading = leadLane.heading + Math.PI;
  vehicle(
    wipeCenter.x + fwd.x * wipeSpeed * wipeT,
    wipeCenter.z + fwd.z * wipeSpeed * wipeT,
    -fwd.x * wipeSpeed, -fwd.z * wipeSpeed, {
      size: leadLane.size * 1.24, heading: oppHeading, options: { wipeRail: true }, yOffset: 0.0
    }
  );

  // 4. Secondary Foreground Lower Wipe Vehicle #2 (ZERO visibleRange: yOffset=+0.40 on FLAT_Y -> roof y=56%, red taillight bar y=83-86% @3.25s!)
  const lowT = 3.35;
  const lowCenter = placeAt(lowT, 0.2, -6.2);
  const lowSpeed = 20.0;
  vehicle(
    lowCenter.x + fwd.x * lowSpeed * lowT,
    lowCenter.z + fwd.z * lowSpeed * lowT,
    -fwd.x * lowSpeed, -fwd.z * lowSpeed, {
      size: leadLane.size * 0.96, heading: oppHeading, options: { lowFlatbed: true }, yOffset: 0.40
    }
  );

  // 5. Continuous oncoming BG Convoy (all 3 roll cleanly right-to-left & exit left before 5.3s; no 5.23-5.93s upper-left residual trucks!)
  const bgTracks = [];
  for (const [passT, side, alongOff, speed] of [
    [3.42, 15.5, 8.0, 29.0],
    [3.74, 21.5, 8.0, 28.0],
    [4.00, 16.5, 8.0, 31.0],
  ]) {
    const meet = placeAt(passT, alongOff, side);
    const entry = vehicle(
      meet.x + fwd.x * speed * passT, meet.z + fwd.z * speed * passT,
      -fwd.x * speed, -fwd.z * speed, {
        size: leadLane.size, heading: oppHeading, cabPaint: 0x5c5346, options: { bgPlain: true }
      }
    );
    bgTracks.push(entry);
  }

  // 6. High-Altitude Quarry Fleet locked to EXACT gridded TOP 6.48s coordinates (ZERO visibleRange, 0 deg horizontal!)
  // 6a. Full-size parallel lower-left haul truck (L1): side=-20.36m, along=-20.20m @6.48s, with a clear snow margin under the wheels.
  const l1Pos = placeAt(6.48, -20.20, -20.36);
  const l1Spd = 5.65;
  vehicle(l1Pos.x - fwd.x * l1Spd * 6.48, l1Pos.z - fwd.z * l1Spd * 6.48, fwd.x * l1Spd, fwd.z * l1Spd, {
    size: leadLane.size, heading: leadLane.heading, cabPaint: 0x45505c, options: { bgPlain: true }, name: 'L1'
  });
  // 6b. Same-direction far-side lane, clear of Hero through the revised pullback.
  const rtPos = placeAt(6.48, 50.0, 11.5);
  const rtSpd = 6.5;
  vehicle(rtPos.x - fwd.x * rtSpd * 6.48, rtPos.z - fwd.z * rtSpd * 6.48, fwd.x * rtSpd, fwd.z * rtSpd, {
    size: leadLane.size, heading: leadLane.heading, cabPaint: 0x4f565d,
    options: { bgPlain: true }, name: 'RightTruck1'
  });
  vehicle(-81.5, 179.6, -2.2, 2.1, { size: .81 });
  vehicle(-45, 219.4, -4.3, -1.1, { size: .76 });
  // The last survey route crossed the opening apron already served by the aerial fleet.
  for (const [index, route] of quarryTraffic.slice(0, -1).entries()) {
    if (index === 3) {
      const { x, z, vx, vz, t, size, grade } = quarryOreLane;
      vehicle(x - vx * t, z - vz * t, vx, vz, {
        size, cruise: t - .9, brakeAt: t + 1, roadGrade: grade, yOffset: .025,
        name: 'stage2OreTruck', cabPaint: 0x777067, options: { bgPlain: true }
      });
      continue;
    }
    const [x, z, vx, vz, t, size, appearance] = route;
    vehicle(x - vx * t, z - vz * t, vx, vz, {
      size, cruise: t - .55, ...appearance
    });
  }
  for (const [x, z, vx, vz, t, size] of [
    [-285.5, 1.4, 2.8, 4.3, 11, .24], [-268.4, 10.7, -2.4, 3.2, 11, .19],
    [-280.2, 24.0, -1.8, 3.9, 11, .26], [-338.2, 42.8, 2.3, 3.7, 11.17, .22]
  ]) vehicle(x - vx * t, z - vz * t, vx, vz, { size });

  const template = softPatchTexture();
  for (const { root } of vehicles) {
    const shade = new THREE.Mesh(new THREE.PlaneGeometry(14.0, 27.6),
      new THREE.MeshBasicMaterial({ map: template, color: 0x20324a, transparent: true, depthWrite: false, opacity: .52 }));
    shade.position.set(-1.6, .12, -.35);
    shade.rotation.x = -Math.PI / 2;
    root.add(shade);
  }
  // Tight elliptical cyan-white headlamp flares (shrunk from 4.6x2.5 circular disc that caused floating white halo!)
  const flareMaterial = new THREE.SpriteMaterial({
    map: template, color: 0xe2f4ff,
    opacity: .85, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
  });
  for (const side of [-1, 1]) {
    const flare = new THREE.Sprite(flareMaterial);
    flare.position.set(side * 2.12, 3.04, 11.62);
    flare.scale.set(2.0, 0.88, 1);
    lead.add(flare);
  }
  // Unclipped vertical warm-white/amber cab pillar beacon glow sprite cleanly OUTSIDE cab face (x=-3.52, y=4.65, z=6.80 — ZERO Pacman wall clip!)
  const amberMat = new THREE.SpriteMaterial({
    map: template, color: 0xffb858, opacity: .92, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
  });
  const amberGlow = new THREE.Sprite(amberMat);
  amberGlow.position.set(-3.52, 4.65, 6.80);
  amberGlow.scale.set(0.46, 1.28, 1);
  lead.add(amberGlow);

  // Subtle pinpoint cyan outer wheel-hub glow sprites (shrunk -55% from v4 — no square neon blobs!)
  const cyanMat = new THREE.SpriteMaterial({
    map: template, color: 0x3ce4ff, opacity: .44, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
  });
  const cyanGlowRear = new THREE.Sprite(cyanMat);
  cyanGlowRear.position.set(-3.50, 1.44, -4.05);
  cyanGlowRear.scale.set(0.38, 0.38, 1);
  const cyanGlowMid = new THREE.Sprite(cyanMat);
  cyanGlowMid.position.set(-3.50, 1.44, 1.05);
  cyanGlowMid.scale.set(0.36, 0.36, 1);
  const cyanGlowFront = new THREE.Sprite(cyanMat);
  cyanGlowFront.position.set(-3.50, 1.44, 3.65);
  cyanGlowFront.scale.set(0.34, 0.34, 1);
  lead.add(cyanGlowRear, cyanGlowMid, cyanGlowFront);

  // Bright cyan-white headlight snow pool ahead of nose (1.25-4.50s)
  const snowPool = new THREE.Mesh(new THREE.PlaneGeometry(17.5, 28.0),
    new THREE.MeshBasicMaterial({
      map: template, color: 0xd6efff, transparent: true, depthWrite: false,
      opacity: .62, blending: THREE.AdditiveBlending
    }));
  snowPool.position.set(-0.6, .18, 22.8);
  snowPool.rotation.x = -Math.PI / 2;
  lead.add(snowPool);

  const spot = new THREE.SpotLight(0xe0f2ff, 440 * leadLane.size ** 2, 58 * leadLane.size, .58, .66, 1.45);
  spot.position.set(0, 3.05, 11.55);
  spot.target.position.set(0, .2, 36);
  lead.add(spot, spot.target);

  // Pinpoint optical beacon halos on our bold inclined `/` Stage 1 v16 foreground crane booms!
  let greenBeaconSprite = null;
  for (const [name, pos] of [
    ['green', [-55.99, STAGE1_FLAT_Y + 11.5, 98.85]],
    ['red',   [-53.52, STAGE1_FLAT_Y + 13.5, 106.56]],
    ['red2',  [-45.84, STAGE1_FLAT_Y + 14.5, 121.44]],
  ]) {
    const mat = new THREE.SpriteMaterial({
      map: template, color: name === 'green' ? 0x4cf08c : 0xff3c28,
      opacity: .72, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
    });
    const sp = new THREE.Sprite(mat);
    sp.position.set(pos[0], pos[1], pos[2]);
    sp.scale.set(0.85, 0.85, 1);
    stage1MastsGroup.add(sp);
    if (name === 'green') greenBeaconSprite = sp;
  }

  return {
    lead, bgTracks, greenBeaconSprite,
    update(t, ground) {
      for (const car of vehicles) {
        if (car.visibleRange) {
          car.root.visible = t >= car.visibleRange[0] && t <= car.visibleRange[1];
        }
        const tt = t + car.timeOffset;
        const ramp = .92;
        const elapsed = Math.max(0, tt - car.cruise + ramp);
        let traveled = tt >= car.cruise ? tt : car.cruise - ramp * .5 + elapsed ** 2 / (2 * ramp);
        if (tt > car.brakeAt) {
          const braking = Math.min(tt - car.brakeAt, ramp);
          traveled = car.brakeAt + braking - braking ** 2 / (2 * ramp);
        }
        let x = car.x + car.vx * traveled, z = car.z + car.vz * traveled;
        const bounce = .016 * Math.sin(t * 17.3 + car.x * .13) + .008 * Math.sin(t * 23.9 + car.z * .37);
        const gy = ground(x, z);
        car.root.position.set(x, gy + bounce + car.yOffset, z);
        if (car.lane) transportOrientation(car.lane, tt, car.root.quaternion);
        else car.root.rotation.set(-Math.atan(car.roadGrade), car.heading, .005 * Math.sin(t * 5.4 + car.z * .25), 'YXZ');
        car.turn(car.speed * traveled / car.size);
      }
      lead.updateMatrixWorld(true);
      flareMaterial.opacity = .95 * smooth(.75, 1.25, t) * (1 - .32 * smooth(2.8, 4.6, t));
      amberMat.opacity = .88 * smooth(.45, .80, t) * (1 - smooth(2.55, 2.85, t));
      // Subtle cool icy headlight sheen on lower hubs ONLY during close depot emergence (1.0-2.55s, gone before 2.65s!)
      cyanMat.opacity = .18 * smooth(.95, 1.25, t) * (1 - smooth(2.30, 2.60, t));
      snowPool.material.opacity = .68 * smooth(.60, 1.15, t) * (1 - .52 * smooth(2.8, 4.8, t));
      spot.intensity = 440 * leadLane.size ** 2 * (.28 + .72 * smooth(.65, 1.15, t)) * (1 - .55 * smooth(2.8, 5.2, t));
    }
  };
}

function yardDust(world, traffic, camera) {
  // Compact low trailing wheel-spray snow plumes (ONLY 1.65-5.15s: ZERO 1.1s wheel slice, ZERO 5.2-6.0s wheel burial!)
  const wheelSpray = atmosSprites(world, 3172, 48, (rand, i) => {
    const isTrail = i >= 18;
    const side = isTrail ? (rand() * 2 - 1) * 2.4 : -(2.6 + rand() * 1.1);
    return [
      side,
      isTrail ? .32 + rand() * 1.05 : .25 + rand() * .68,
      isTrail ? 1 : 0,
      isTrail ? 3.8 + rand() * 5.4 : 2.4 + rand() * 2.4,
      isTrail ? 1.5 + rand() * 2.1 : 1.2 + rand() * 1.2
    ];
  }, .36);
  // Snow spray plumes trailing oncoming BG trucks A/B/C (3.5-5.3s)
  const bgWakes = atmosSprites(world, 4419, 28, (rand) => [
    (rand() - .5) * 4.0, .6 + rand() * 2.4, 0, 6.0 + rand() * 8.5, 2.6 + rand() * 3.8
  ], .38);
  const drifting = atmosSprites(world, 709, 38, (rand, i) =>
    [-150 + rand() * 179, 1.05 + rand() * 4.9, 31 + rand() * 253, 17 + rand() * 45, 3.2 + rand() * 10.4 + (i % 4)], .26);
  const wake = atmosSprites(world, 5203, 18, (rand) =>
    [-159 + rand() * 35, 3 + rand() * 16, 179 + rand() * 29, 17 + rand() * 28, 11 + rand() * 20], .36);
  const banks = atmosSprites(world, 6185, 27, (rand, i) =>
    [-86 + rand() * 84, 2.1 + rand() * 10, 85 + rand() * 118, 12 + rand() * 29, 4.5 + rand() * 12 + (i % 5) * 1.2], .31);
  const veil = atmosSprites(world, 8981, 20, (rand, i) => {
    const depth = 17 + rand() * 34, width = depth * (.72 + rand() * .44);
    return [(i % 7) * .37 - 1.12, Math.floor(i / 7) * .61 - .68, depth, width, width * (.32 + rand() * .19)];
  }, .49);
  for (const p of veil) {
    p.sprite.visible = true;
    p.sprite.material.opacity = 0;
  }
  const coldCloud = atmosSprites(world, 726, 35, (rand, i) => {
    const u = (i % 7) / 6, px = -24 + u * 511 + (rand() - .5) * 45, py = 4 + rand() * 202;
    const depth = .32 + rand() * .48;
    const p = loaderPoint(10.52, px, py, depth);
    const spread = p.distanceTo(loaderPoint(10.52, px + 42 + rand() * 96, py, depth));
    return [p.x, p.y, p.z, spread, spread * (.66 + rand() * .55)];
  }, .54);
  const nearDust = atmosSprites(world, 5116, 25, (rand) => {
    const x = -26 + rand() * 538, y = -6 + rand() * 192, depth = .105 + rand() * .128;
    const p = loaderPoint(10.53, x, y, depth);
    const spread = p.distanceTo(loaderPoint(10.53, x + 75 + rand() * 71, y, depth));
    return [p.x, p.y, p.z, spread, spread * (.73 + rand() * .39)];
  }, .59);
  const [oreX, , oreZ] = quarryReveal.anchorFoot;
  const raisedDust = atmosSprites(world, 1941, 17, (rand, i) => {
    const x = oreX - (i % 4) * 13 + rand() * 17, z = oreZ - 35 + rand() * 63;
    return [x, yardHeight(x, z) + 3 + rand() * 9, z, 11 + rand() * 24, 7 + rand() * 14];
  }, .29);
  for (const p of [...wheelSpray, ...bgWakes]) {
    p.sprite.material.color.setHex(0xdbe3ec);
    p.sprite.scale.multiplyScalar(leadLane.size);
  }
  for (const p of veil) p.sprite.material.color.setHex(0xd4e2ec);
  for (const p of [...coldCloud, ...nearDust]) p.sprite.material.color.setHex(0xd7e2ed);
  const trailing = v(0, 0, 0);
  return (t, ground, blowingSnow, curtain) => {
    const sprayEnv = smooth(1.65, 2.30, t) * (1 - smooth(4.55, 5.15, t));
    for (const [i, p] of wheelSpray.entries()) {
      p.sprite.visible = sprayEnv > .005;
      if (!p.sprite.visible) continue;
      const isTrail = p.z > .5;
      const age = (t * (isTrail ? .64 : 1.05) + i / wheelSpray.length) % 1;
      const lag = isTrail ? .18 + age * 1.10 : .04 + age * .58;
      transportPoint(leadLane, t - lag, trailing);
      const spread = p.x * leadLane.size * (1 + age * (isTrail ? .90 : .26));
      p.sprite.position.set(
        trailing.x + spread * leadLane.dz,
        trailing.y + (p.y + age * (isTrail ? .78 : .28)) * leadLane.size,
        trailing.z - spread * leadLane.dx
      );
      const gate = Math.sin(Math.PI * age);
      p.sprite.material.opacity = p.opacity * gate * (isTrail ? gate : 1) * sprayEnv;
    }
    const bgActive = smooth(3.10, 3.45, t) * (1 - smooth(4.95, 5.35, t));
    for (const [i, p] of bgWakes.entries()) {
      const car = traffic.bgTracks[i % traffic.bgTracks.length];
      p.sprite.visible = bgActive > .01;
      if (!p.sprite.visible) continue;
      const age = (t * .85 + i / bgWakes.length) % 1;
      const back = 5.5 + age * 18.0;
      const px = car.root.position.x + leadLane.dx * back * leadLane.size + p.x * leadLane.size * leadLane.dz;
      const pz = car.root.position.z + leadLane.dz * back * leadLane.size - p.x * leadLane.size * leadLane.dx;
      p.sprite.position.set(px, ground(px, pz) + (p.y + age * 2.2) * leadLane.size, pz);
      const gate = Math.sin(Math.PI * age);
      p.sprite.material.opacity = p.opacity * gate * gate * bgActive;
    }
    for (const p of drifting) {
      const x = p.x + Math.sin(t * .36 + p.seed) * 7.5, z = p.z + t * 1.39;
      p.sprite.position.set(x, ground(x, z) + p.y + Math.sin(t * .59 + p.seed) * .71, z);
      p.sprite.material.opacity = p.opacity * (.40 + .26 * smooth(4.5, 7.5, t));
    }
    const bank = smooth(9.27, 10.48, t);
    for (const p of wake) {
      p.sprite.position.set(p.x + (t - 9.2) * 3.6, p.y + Math.sin(p.seed + t) * .9, p.z - (t - 9.7) * 4.73);
      p.sprite.material.opacity = p.opacity * (.13 + .94 * bank);
    }
    const ridgeMist = .70 * smooth(6.7, 7.61, t) * (1 - .26 * smooth(9.04, 10.73, t));
    for (const p of banks) {
      const x = p.x + Math.sin(p.seed + t * .34) * 7.1, z = p.z + (t - 7.3) * 5.3;
      p.sprite.position.set(x, ground(x, z) + p.y + Math.cos(p.seed + t * .91) * 1.8, z);
      p.sprite.material.opacity = p.opacity * ridgeMist;
    }
    const scale = Math.tan(THREE.MathUtils.degToRad(camera.fov * .5));
    for (const p of veil) {
      const drift = (t - 7.43) * (1.45 + .21 * Math.sin(p.seed));
      const bob = .075 * Math.sin(p.seed + t * 2.7);
      p.sprite.position.set((p.x + drift) * p.z * scale * camera.aspect, (p.y + bob) * p.z * scale, -p.z)
        .applyMatrix4(camera.matrixWorld);
      p.sprite.material.opacity = blowingSnow * p.opacity;
    }
    const dustCurtain = smooth(10.21, 10.52, t) * (1 - smooth(10.53, 10.98, t));
    for (const p of coldCloud) {
      p.sprite.position.set(p.x + (t - 10.45) * 1.9, p.y + Math.sin(p.seed + t * 1.6) * .76, p.z - (t - 10.45) * 3.2);
      p.sprite.material.opacity = p.opacity * Math.max(.78 * dustCurtain, curtain);
    }
    const dustPass = smooth(10.36, 10.53, t) * (1 - smooth(10.58, 10.85, t));
    for (const p of nearDust) {
      p.sprite.position.set(p.x - (t - 10.5) * 3.6, p.y + (t - 10.5) * 1.7, p.z + (t - 10.5) * 5.3);
      p.sprite.material.opacity = p.opacity * Math.max(.80 * dustPass, curtain);
    }
    const settling = smooth(10.36, 10.69, t) * (1 - .59 * smooth(10.82, 11.67, t));
    for (const p of raisedDust) {
      p.sprite.position.set(p.x - (t - 10.5) * 3.4, p.y + (t - 10.5) * 1.4, p.z + (t - 10.5) * 4.22);
      p.sprite.material.opacity = p.opacity * settling;
    }
  };
}

export function haulScene() {
  const world = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 2.56, .072, 4100);
  world.fog = new THREE.FogExp2(0x9ab0c6, .0030);
  const sky = dome(world);
  // High-overcast winter key casting soft cool steel-blue shadows down-right
  const sunDirection = v(.58, .66, -.48).normalize(), target = v(0, 0, 0);
  const lightFocus = v(0, 0, 0), lookDirection = v(0, 0, 0);
  const sun = lights(world, 0xc8daec, 0x5c7591, 0xf6f6f2, 2.15, sunDirection, 1.32);
  const fill = new THREE.DirectionalLight(0xaec6df, .78);
  fill.position.set(-.82, .48, .28);
  world.add(fill);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -.00018;
  sun.shadow.normalBias = .045;
  sun.shadow.camera.near = 5;
  sun.shadow.camera.far = 390;
  world.add(sun.target);
  const { stage1MastsGroup, mega, seekMega } = buildHaulYard(world);
  const traffic = convoy(world, stage1MastsGroup), dust = yardDust(world, traffic, camera), snow = driftingSnow(world);
  const seekStage3 = buildStage3World(world, mega, yardHeight);
  const quarryFogColor = new THREE.Color().setRGB(.28, .365, .46);
  const stormFogColor = new THREE.Color().setRGB(.47, .56, .66);
  const collarFog = new THREE.Color();
  const hemi = world.children.find(object => object.isHemisphereLight);
  const haulLight = [hemi.color.clone(), hemi.groundColor.clone(), sun.color.clone()];
  const collarLight = [0xbdd0e6, 0x526274, 0xf0f4f7].map(hex => new THREE.Color(hex));
  const stage3SunDirection = v(44, 68, -42).normalize().applyAxisAngle(v(0, 1, 0), stage3Frame.yaw);
  const collarKeyOffset = stage3SunDirection.multiplyScalar(130 * stage3Frame.scale);
  const collarShadowOffset = v(0, -24, 65).applyAxisAngle(v(0, 1, 0), stage3Frame.yaw).multiplyScalar(stage3Frame.scale);
  const collarFocus = v(0, 0, 0);
  const heroPos = v(0, 0, 0), lampWorld = v(0, 0, 0);
  return {
    world, camera,
    heroDistance(t) {
      transportPoint(leadLane, t, heroPos);
      return camera.position.distanceTo(heroPos);
    },
    headlightUV() {
      lampWorld.set(-1.95, 3.02, 11.48).applyMatrix4(traffic.lead.matrixWorld).project(camera);
      return [0.5 * (lampWorld.x + 1), 0.5 * (lampWorld.y + 1)];
    },
    seek(t, aspect, height) {
      const collar = smooth(15.15, 17.55, t);
      const shadow = smooth(15.50, 16.65, t);
      camera.near = .072 + (.091 * stage3Frame.scale - .072) * collar;
      camera.far = 4100 + (4200 * stage3Frame.scale - 4100) * collar;
      seekHaulCamera(camera, t, aspect);
      seekMega(t);
      const ground = yardHeight;
      const blowingSnow = handoffSnow(t), curtain = loaderSnow(t);
      traffic.update(t, ground);
      world.updateMatrixWorld(true);
      dust(t, ground, blowingSnow, curtain);
      const openingMist = 1 - smooth(1.6, 2.45, t);
      const blizzardSurge = smooth(1.55, 2.22, t) * (1 - smooth(2.26, 2.52, t));
      const reveal = smooth(2.45, 3.6, t);
      sun.intensity = 1.65 + 1.05 * reveal;
      fill.intensity = .76 + .48 * reveal;
      if (collar > 0) {
        sun.intensity += collar * (2.15 - sun.intensity);
        fill.intensity *= 1 - collar;
      }
      const cutterShade = smooth(15.15, 15.50, t) * (1 - smooth(16.22, 17.12, t));
      hemi.intensity = 1.32 - .02 * collar - .28 * cutterShade;
      sun.intensity *= 1 - .22 * cutterShade;
      sun.shadow.intensity = 1 - smooth(22.10, 22.45, t);
      hemi.color.copy(haulLight[0]).lerp(collarLight[0], collar);
      hemi.groundColor.copy(haulLight[1]).lerp(collarLight[1], collar);
      sun.color.copy(haulLight[2]).lerp(collarLight[2], collar);
      const wide = smooth(4.6, 8.2, t);
      transportPoint(leadLane, t, target);
      lightFocus.copy(camera.position).addScaledVector(camera.getWorldDirection(lookDirection), 87);
      lightFocus.y = ground(lightFocus.x, lightFocus.z) + 5;
      target.lerp(lightFocus, wide);
      sun.target.position.copy(target);
      sun.position.copy(target).addScaledVector(sunDirection, 172);
      if (shadow > 0) {
        collarFocus.copy(camera.position).add(collarShadowOffset);
        sun.target.position.lerp(collarFocus, shadow);
        sun.position.lerp(collarFocus.add(collarKeyOffset), shadow);
      }
      sun.target.updateMatrixWorld(true);
      sun.updateMatrixWorld(true);
      const haulExtent = 38 + 112 * wide;
      const extent = haulExtent + (95 * stage3Frame.scale - haulExtent) * shadow;
      Object.assign(sun.shadow.camera, { left: -extent, right: extent, top: extent, bottom: -extent,
        near: 5 + (stage3Frame.scale - 5) * shadow, far: 390 + (260 * stage3Frame.scale - 390) * shadow });
      sun.shadow.camera.updateProjectionMatrix();
      sun.shadow.camera.updateMatrixWorld(true);
      const loaderFog = smooth(9.82, 10.52, t) * (1 - smooth(10.56, 11.02, t));
      // Crisp winter visibility during 3.5-6.5s high-altitude aerial lift (prevents white-out fog from washing out the vast flat quarry floor!)
      const clearStage1 = smooth(2.55, 3.25, t) * (1 - smooth(6.55, 7.5, t));
      world.fog.density = .0023 + .0016 * openingMist + .0024 * blizzardSurge - .00145 * clearStage1
        + .0014 * smooth(6.8, 8.5, t) + .0027 * loaderFog
        - .00186 * smooth(10.53, 11.12, t) - .00106 * smooth(12.24, 14.26, t);
      world.fog.color.setRGB(
        .38 + .04 * openingMist + .06 * blizzardSurge - .10 * smooth(6.0, 8.5, t),
        .49 + .05 * openingMist + .08 * blizzardSurge - .11 * smooth(6.0, 8.5, t),
        .64 + .07 * openingMist + .11 * blizzardSurge - .12 * smooth(6.0, 8.5, t)
      );
      const quarryClear = smooth(7.41, 7.82, t) * (1 - smooth(15.50, 15.75, t));
      const quarryDensity = .00153 - .00076 * smooth(10.85, 13.70, t) + .00056 * loaderFog;
      world.fog.density += quarryClear * (quarryDensity - world.fog.density) + .00135 * blowingSnow + .0038 * curtain;
      world.fog.color.lerp(quarryFogColor, quarryClear).lerp(stormFogColor, .28 * blowingSnow + .55 * curtain);
      sky.sky.position.copy(camera.position);
      sky.sky.rotation.y = stage3Frame.yaw * collar;
      sky.uniforms.clock.value = t;
      snow.clock.value = t;
      snow.resolution.value = height;
      snow.abundance.value = .95 + .55 * openingMist + .85 * blizzardSurge + .22 * smooth(4.0, 8.8, t)
        + .82 * blowingSnow + 1.04 * curtain;
      if (collar > 0) {
        const canyonHaze = smooth(18.55, 19.35, t) * (1 - smooth(20.60, 21.45, t));
        const stormPeak = smooth(22.25, 22.85, t) * (1 - smooth(23.15, 23.65, t));
        const paleStorm = smooth(23.70, 24.50, t);
        const mood235 = smooth(23.00, 23.55, t) * (1 - paleStorm);
        const density = (.00165 + .00078 * canyonHaze + .00085 * stormPeak - .00020 * mood235
          + .00048 * paleStorm) / stage3Frame.scale;
        collarFog.setRGB(
          .335 - .055 * mood235 + .025 * canyonHaze + .135 * paleStorm,
          .400 - .048 * mood235 + .030 * canyonHaze + .138 * paleStorm,
          .482 - .038 * mood235 + .032 * canyonHaze + .132 * paleStorm
        );
        world.fog.density += collar * (density - world.fog.density);
        world.fog.color.lerp(collarFog, collar);
        const abundance = .78 + .38 * smooth(19.6, 22.8, t) + .42 * stormPeak;
        snow.abundance.value += collar * (abundance - snow.abundance.value);
      }
      seekStage3(t, camera);
      world.updateMatrixWorld(true);
    }
  };
}
