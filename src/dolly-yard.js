import * as THREE from 'three';
import { Pieces, TAU, addLandmark, emissive, fbm, mesh, random, smooth, steel, v } from './core.js';
import { facetedSurface, ridgeHeight, rockFace } from './ascent-environment.js';
import { STAGE3_ANCHORS } from './dolly-route.js';

const dark = 0x35424f, ice = 0xc5d0d8;
const { deckFrontZ, deckBackZ, octHeadZ, deckY, canyonFloorY, viaductEndZ } = STAGE3_ANCHORS;
const stagingX = -27, octHeadX = -29;
const rampNearZ = -82, rampFarZ = 29;
const rampX = z => -14 - .78 * (z + 14);

function liftedSteel(hex, metalness, roughness, bounceHex = 0x16202a, bounce = .20) {
  const mat = steel(hex, metalness, roughness);
  mat.emissive = new THREE.Color(bounceHex);
  mat.emissiveIntensity = bounce;
  return mat;
}

function plank(batch, a, b, width, height, paint) {
  const axis = b.clone().sub(a), p = a.clone().lerp(b, .5);
  const heading = Math.atan2(axis.x, axis.z);
  const slope = -Math.atan2(axis.y, Math.hypot(axis.x, axis.z));
  batch.add(p.x, p.y, p.z, width, height, axis.length(), paint, slope, heading);
}

function quarryGrade(x, z) {
  const drift = fbm(x * .055 + 17, z * .048 + 5);
  const oreMound = 23.5 * Math.exp(-(((x + 24) / 44) ** 2 + ((z - 28) / 24) ** 2))
    * (.88 + .24 * fbm(x * .16, z * .16));
  const foreRidge = 13.0 * Math.exp(-(((z + 6) / 18) ** 2)) * (.72 + .35 * fbm(x * .08, z * .09))
    * smooth(-44, -18, z);
  const rampMask = smooth(rampNearZ - 14, rampNearZ, z) * (1 - smooth(rampFarZ, rampFarZ + 16, z))
    * (1 - smooth(6.1, 36, Math.abs(x - rampX(z))));
  const rampElev = 8.4 - .105 * (z - rampNearZ);
  const benchAxis = (z - 42) * .90 + Math.max(0, -x - 14) * .48;
  const tPhase = Math.max(0, benchAxis) / 18.0;
  const stepIdx = Math.floor(tPhase);
  const stepFrac = tPhase - stepIdx;
  const crispStep = stepIdx + .04 * stepFrac + .96 * smooth(.03, .15, stepFrac);
  const terraces = smooth(34, 54, z + Math.max(0, -x - 18) * .48) * crispStep * 13.0;
  const peakFold = 1 - Math.abs(2 * fbm(x * .012 + 3.1, z * .011 - 2.7) - 1);
  const farMountains = smooth(135, 295, z) * (68 + 185 * peakFold ** 1.9 + 55 * drift);
  // Broad towering alpine snow mountain wall flanking far-right (-X < -215) so the far-right ramp hugs a solid mountain face (NO floating A-frame chevron!)
  const rightAlpineFlank = smooth(-210, -358, x) * smooth(-405, -145, z) * (92 + 112 * peakFold + 39 * drift);
  const sideWalls = smooth(54, 165, Math.abs(x)) * smooth(-28, 92, z) * (20 + 34 * drift);
  const rawQuarry = -14.5 + Math.max(oreMound, foreRidge) + terraces + farMountains + sideWalls + ridgeHeight(x, z, .42);
  const withRamp = THREE.MathUtils.lerp(rawQuarry, rampElev, rampMask * .86);
  const deckBlend = smooth(deckFrontZ + 12, deckFrontZ - 6, z);
  const beneathDeck = Math.min(withRamp, deckY - 3.5);
  const quarrySurface = THREE.MathUtils.lerp(withRamp, beneathDeck, deckBlend);
  const baseTerrain = THREE.MathUtils.lerp(quarrySurface, canyonFloorY + 4.5 * drift, smooth(deckBackZ + 9, deckBackZ - 11, z));
  return Math.max(baseTerrain, rightAlpineFlank - 22);
}

function makeTruck(parent, width, length, shade, orangeCab = false) {
  const truck = new THREE.Group();
  truck.frustumCulled = false;
  const body = new Pieces('box', liftedSteel(0xffffff, .36, .66, 0x16202a, .20));
  const tires = new Pieces('cylinder', steel(0xffffff, .10, .94));
  const glow = new Pieces('box', emissive(0xffffff, 1.4));
  body.add(0, .52, 0, width, .52, length, dark);
  body.add(0, 1.24, length * .14, width * .94, 1.0, length * .62, shade);
  body.add(0, 1.80, length * .16, width * .88, .20, length * .54, ice);
  body.add(0, 1.15, -length * .32, width * .96, 1.10, length * .28, orangeCab ? 0xb55924 : shade);
  body.add(0, 1.74, -length * .34, width * 1.0, .18, length * .26, ice);
  for (const s of [-1, 1]) {
    for (const j of [-.36, -.10, .14, .36]) {
      tires.add(s * width * .48, .48, j * length, .80, .36, .80, 0x222c35, 0, 0, Math.PI * .5);
    }
    glow.add(s * width * .32, .80, -length * .48, .26, .16, .14, 0xffe4aa);
    glow.add(s * width * .36, .72, length * .50, .20, .14, .12, 0xff5a42);
  }
  for (const b of [body, tires, glow]) {
    const m = b.mesh(truck);
    if (m) m.frustumCulled = false;
  }
  parent.add(truck);
  return truck;
}

function buildQuarryApproach(parent, haulGrade) {
  function grade(x, z) {
    const existing = haulGrade(x, z) - .28;
    const shoulder = smooth(43, 18, z);
    return THREE.MathUtils.lerp(existing, quarryGrade(x, z), shoulder);
  }

  // The apron meets the excavator ridge at the surveyed quarry elevation.
  // Its front edge lies below that surface so the two grounds cannot z-fight.
  const approach = rockFace(parent, [0, -214, 780, 515, 214, 178], grade, 1.04);
  approach.name = 'stage3QuarryApron';

  const rampPositions = [], rampIndices = [];
  const rampSteps = 40;
  for (let i = 0; i <= rampSteps; i++) {
    const z = THREE.MathUtils.lerp(rampNearZ, rampFarZ, i / rampSteps);
    for (const side of [-1, 1]) {
      const x = rampX(z) + side * (3.4 + .45 * Math.sin(i * .36));
      rampPositions.push(x, grade(x, z) + .34, z);
    }
    if (i > 0) {
      const j = 2 * i;
      rampIndices.push(j - 2, j, j - 1, j - 1, j, j + 1);
    }
  }
  const rampGeometry = new THREE.BufferGeometry();
  rampGeometry.setAttribute('position', new THREE.Float32BufferAttribute(rampPositions, 3));
  rampGeometry.setIndex(rampIndices);
  rampGeometry.computeVertexNormals();
  mesh(parent, rampGeometry, liftedSteel(0x687582, .05, .94)).name = 'stage3QuarryGravelRamp';

  const rightBench = rockFace(parent, [-137, 48, 94, 60, 92, 57], (x, z) => {
    const existing = haulGrade(x, z) - .24;
    const edges = smooth(-184, -163, x) * smooth(-91, -111, x) * smooth(19, 33, z) * smooth(78, 66, z);
    const tread = (z - 31 - .23 * (x + 79)) / 8.4;
    const terrace = Math.floor(tread) + smooth(.12, .28, tread - Math.floor(tread));
    const peak = 18 * smooth(-99, -156, x) * (.74 + .26 * fbm(x * .05, z * .04));
    const grade = 12 + Math.max(0, terrace) * 4.4 + peak + .38 * ridgeHeight(x, z);
    return THREE.MathUtils.lerp(existing, Math.max(existing, grade), edges);
  }, 1.05);
  rightBench.name = 'stage3WheelR Quarry Benches';

  const rocks = new Pieces('rock', steel(0xffffff, .04, .97));
  const rand = random(310419);
  for (let i = 0; i < 7200; i++) {
    const x = -114 + rand() * 228, z = -52 + rand() * 74;
    if (rand() > .73) continue;
    const size = .05 + .38 * rand() ** 3.3;
    rocks.add(x, grade(x, z) + size * .22, z, size * (1.1 + rand()), size * (.55 + rand() * .40), size,
      [0x36424e, 0x52606c, 0x768490, 0xa8b3bc, 0x2a343e][i % 5], rand() * 2, rand() * TAU, rand());
  }
  const rubble = rocks.mesh(parent);
  rubble.castShadow = false;

  const truss = new Pieces('box', liftedSteel(0xffffff, .48, .70));
  const A = v(92, grade(92, 14) + 2.0, 14);
  const B = v(28, grade(28, -38) + 4.2, -38);
  for (const side of [-1, 1]) {
    const lateral = v(1.4 * side, 0, -1.6 * side);
    const a = A.clone().add(lateral), b = B.clone().add(lateral);
    truss.span(a, b, .54, .54, 0x454f5a);
    truss.span(a.clone().add(v(0, -2.1, 0)), b.clone().add(v(0, -2.1, 0)), .37, .39, 0x495662);
    for (let i = 0; i < 12; i++) {
      const top = a.clone().lerp(b, i / 12), end = a.clone().lerp(b, (i + 1) / 12).add(v(0, -2.1, 0));
      truss.span(top, end, .14, .17, 0x627482);
      if (i % 3 === 1) {
        truss.span(top, v(top.x, grade(top.x, top.z) - .6, top.z), .59, .69, 0x455763);
      }
    }
  }
  truss.span(A, B, 2.7, .44, 0x343f48);
  truss.mesh(parent).name = 'stage3Quarry Pit Conveyor';

  const crusher = new THREE.Group();
  crusher.name = 'stage3Tracked Crusher';
  const tracks = new Pieces('box', liftedSteel(0xffffff, .52, .73));
  const chassis = new Pieces('box', liftedSteel(0xffffff, .36, .66));
  for (const side of [-1, 1]) {
    tracks.add(side * 1.13, .49, 0, .67, .93, 4.7, 0x32393e);
    for (let i = 0; i < 13; i++) tracks.add(side * 1.13, .97, -2.2 + i * .36, .75, .10, .19, 0x545e67);
  }
  chassis.add(0, 1.11, 0, 2.8, .6, 4.3, 0x794a38);
  chassis.add(0, 1.8, .72, 2.5, 1.32, 2.16, 0x91573b);
  chassis.add(0, 2.45, .74, 2.44, .2, 2.12, 0xb8bdc3);
  chassis.add(0, 1.63, -1.46, 1.82, 1.22, 1.25, 0xb46b3d);
  chassis.add(0, 1.90, -2.10, 1.42, .45, .07, 0x364c5b);
  chassis.add(0, 2.02, -.71, 1.4, .28, 2.9, 0x755846, -.18);
  tracks.mesh(crusher);
  chassis.mesh(crusher);
  crusher.position.set(40, grade(40, -6), -6);
  crusher.rotation.y = -.92;
  parent.add(crusher);
}
function buildPhase2StagingDeck(parent, slabs, rails, _pipes, lamps) {
  // Continuous weathered SNOW-DRIFTED concrete staging apron (NO striped runway/highway!)
  const deckGeo = new THREE.PlaneGeometry(310, deckFrontZ - deckBackZ, 56, 24);
  deckGeo.rotateX(-Math.PI / 2);
  deckGeo.translate(0, deckY + .06, (deckFrontZ + deckBackZ) * .5);
  const pos = deckGeo.attributes.position;
  const cols = new Float32Array(pos.count * 3);
  const cSnow = new THREE.Color(0xc8d5de), cDeck = new THREE.Color(0x52616f), tmp = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    const px = pos.getX(i), pz = pos.getZ(i);
    const snowMask = smooth(.24, .74, fbm(px * .042 + 3.1, pz * .052 - 2.2) + .12 * fbm(px * .13, pz * .13));
    const laneTrack = Math.exp(-((px / 11) ** 2)) * .38;
    pos.setY(i, deckY + .06 + snowMask * .42 * (1 - laneTrack));
    tmp.copy(cDeck).lerp(cSnow, THREE.MathUtils.clamp(.44 + .48 * snowMask - laneTrack * .35, 0, 1));
    tmp.toArray(cols, i * 3);
  }
  deckGeo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  deckGeo.computeVertexNormals();
  const deckMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .90, metalness: .08 });
  const deckMesh = mesh(parent, deckGeo, deckMat);
  deckMesh.frustumCulled = false;
  deckMesh.name = 'stage3StagingPavement';

  slabs.add(0, deckY - 4.0, (deckFrontZ + deckBackZ) * .5, 310, 8.0, deckFrontZ - deckBackZ, 0x3b4956);
  const lipH = 3.2;
  slabs.add(0, deckY + lipH * .45, deckFrontZ + .4, 310, lipH, 1.8, 0x3e4c59);
  slabs.add(0, deckY + lipH + .14, deckFrontZ + .4, 310, .38, 2.0, 0xc2cfd7);

  // Subtle recessed cool-white guide marker dots along snow-packed central approach (NO dark runway stripe!)
  for (const side of [-1, 1]) {
    for (let k = 0; k < 10; k++) {
      const z = deckFrontZ - 4.0 - k * 3.8;
      lamps.add(side * 8.2, deckY + .38, z, .32, .16, .42, 0xa8e4f5);
    }
  }

  // SCREEN RIGHT (-X = -16..-130): Low weathered snow-drifted bunker vents & irregular equipment clusters (NO sterile grid!)
  const rnd = random(512901);
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 12; col++) {
      const bx = -16 - col * 9.0 + (rnd() - .5) * 2.2;
      const bz = deckFrontZ - 10 - row * 8.2 + (rnd() - .5) * 2.4;
      const bw = 2.4 + rnd() * 1.4, bd = 2.6 + rnd() * 1.6, bh = 1.0 + rnd() * .9;
      slabs.add(bx, deckY + bh * .5, bz, bw, bh, bd, 0x3d4b58);
      slabs.add(bx, deckY + bh + .12, bz, bw + .2, .22, bd + .2, 0xcbd6de);
    }
  }

  // Upright transfer gantry on the outboard edge of the staging deck.
  const posts = new Pieces('box', liftedSteel(0xffffff, .48, .70));
  const caps = new Pieces('box', liftedSteel(0xffffff, .42, .70));
  for (let i = 0; i < 4; i++) {
    const tx = -25 - i * 20;
    const tz = deckFrontZ - 7;
    const th = 14;
    for (const [cx, cz] of [[-2.8, -2.8], [2.8, -2.8], [2.8, 2.8], [-2.8, 2.8]]) {
      posts.add(tx + cx, deckY + th * .5, tz + cz, .62, th, .62, 0x3b4956);
    }
    for (let k = 0; k < 5; k++) {
      const y0 = deckY + k * (th / 5), y1 = deckY + (k + 1) * (th / 5);
      rails.span(v(tx - 2.5, y0, tz - 2.5), v(tx + 2.5, y1, tz - 2.5), .28, .28, 0x5c6d7b);
      rails.span(v(tx + 2.5, y0, tz - 2.5), v(tx - 2.5, y1, tz - 2.5), .28, .28, 0x526372);
      rails.span(v(tx - 2.5, y1, tz - 2.5), v(tx + 2.5, y1, tz - 2.5), .34, .34, 0x6a7c8a);
    }
    slabs.add(tx, deckY + 2.6, tz, 6.8, 5.2, 6.8, 0x313e4b);
    slabs.add(tx, deckY + 5.4, tz, 7.2, .38, 7.2, 0xc2cfd7);
    lamps.add(tx - 1.3, deckY + 2.4, tz - 3.5, 1.3, .62, .22, 0xe88a42);
    lamps.add(tx + 1.3, deckY + 2.4, tz - 3.5, 1.3, .62, .22, 0xe88a42);
    if (i < 3) caps.add(tx - 10, deckY + th, tz, 20.8, 1.25, 2.2, 0x546574);
  }

  posts.mesh(parent).name = 'stage3GantryUprights';
  caps.mesh(parent).name = 'stage3GantryLevelCrossbeams';

  for (let i = 0; i < 6; i++) {
    const tr = makeTruck(parent, 1.9, 4.8, i % 2 ? 0x56636e : 0x6f6754);
    tr.position.set((i % 2 ? 1 : -1) * (12 + (i % 3) * 8), deckY + .25, deckFrontZ - 7 - i * 6.1);
  }
}

function buildCanyonYard(parent, slabs, rails, pipes, lamps) {
  // === TOWERING SHEER VERTICAL DARK RETAINING CLIFF / DAM WALL (z = -145) ===
  const wallH = deckY - canyonFloorY + 6.0;
  const wallCenterY = (deckY + 1.0 + canyonFloorY - 5.0) * .5;
  slabs.add(0, wallCenterY, deckBackZ - 3.5, 780, wallH, 12.0, 0x1a2430);
  slabs.add(0, deckY + 1.0, deckBackZ - 8.5, 780, 2.0, 3.0, 0x283542);
  for (let x = -350; x <= 350; x += 18) {
    if (Math.abs(x) < 24) continue;
    slabs.add(x, wallCenterY, deckBackZ - 10.2, 4.2, wallH - 1.5, 4.6, 0x23303d);
    rails.add(x, deckY - 18, deckBackZ - 12.6, 17.8, 1.0, .85, 0x33414f);
    rails.add(x, deckY - 40, deckBackZ - 12.6, 17.8, 1.0, .85, 0x2a3744);
    if (Math.abs(x) % 36 === 0) {
      for (let sy = 0; sy < 5; sy++) {
        lamps.add(x, deckY - 7 - sy * 11.0, deckBackZ - 12.9, .42, 2.0, .24, 0x92bed6);
      }
    }
  }

  // === CONTINUOUS DARK MOODY TOWERING VERTICAL CANYON WALLS & MULTI-STORY FACADES (NO top-down zebra-striped roofs!) ===
  slabs.add(0, canyonFloorY - 2.5, (deckBackZ + viaductEndZ) * .5, 740, 5.0, 270, 0x18222d);
  for (const side of [-1, 1]) {
    // Inner sheer towering dark brutalist canyon wall rising RIGHT UP to viaduct height (th=84..102m!) so camera views vertical multi-story facades, NOT top-down roofs!
    for (let tier = 0; tier < 3; tier++) {
      const tx = side * (53 + tier * 46) - 11;
      const tw = 38 + tier * 8;
      const th = 84 + tier * 10;
      const topY = canyonFloorY + th;
      const zCenter = (deckBackZ + viaductEndZ) * .5;
      const zSpan = deckBackZ - viaductEndZ - 8;
      slabs.add(tx, canyonFloorY + th * .5 - 1.5, zCenter, tw, th, zSpan,
        tier === 0 ? 0x16202b : tier === 1 ? 0x1c2734 : 0x222f3d);
      // Weathered snow-dusted concrete flat roof (ZERO repeating zebra-striped roof rails, natural snow contrast!)
      slabs.add(tx, topY - .8, zCenter, tw + .4, .9, zSpan, tier === 0 ? 0x7e909e : tier === 1 ? 0x94a5b3 : 0xa8b8c5);
      // Vertical structural pilasters & 8-STORY VERTICALLY STACKED COOL-WHITE WINDOW BAYS on the sheer inward-facing canyon facade!
      for (let bz = deckBackZ - 18; bz >= viaductEndZ + 12; bz -= 16) {
        const innerX = tx - side * (tw * .5 + .6);
        rails.add(innerX, canyonFloorY + th * .5, bz, 2.0, th, 2.6, 0x263340);
        for (let wy = 0; wy < 8; wy++) {
          const ly = topY - 4.5 - wy * 8.2;
          lamps.add(innerX - side * .25, ly, bz - 5.5, .32, .85, 2.2, wy % 2 === 0 ? 0xaadcf2 : 0x7cb8d8);
          lamps.add(innerX - side * .25, ly, bz - 10.0, .32, .85, 2.2, 0x8ecbe8);
        }
      }
    }
    for (const pz of [-185, -235, -285, -330]) {
      pipes.span(v(side * 22, canyonFloorY + 72, pz), v(side * 165, canyonFloorY + 84, pz), 1.8, 1.8, 0x32414f);
    }
    slabs.add(side * 260, (deckY + canyonFloorY) * .5, (deckBackZ + viaductEndZ) * .5, 90, deckY - canyonFloorY, 275, 0x18222e);
  }
}

function buildCanyonBridge(parent, slabs, rails, pipes, lamps) {
  // === SOLID BEVELED SNOW-RIMMED OCTAGONAL BASTION WITH RECESSED RIBBED BAY ===
  slabs.add(0, deckY - 4.0, (deckBackZ + octHeadZ) * .5, 24.0, 8.2, deckBackZ - octHeadZ + 6, 0x2c3946);
  slabs.add(0, deckY + .15, (deckBackZ + octHeadZ) * .5, 22.8, .35, deckBackZ - octHeadZ + 6, 0x8d9ca8);

  const octPlan = [
    [-11.5, 15.5], [11.5, 15.5], [19.5, 5.5], [19.5, -5.5],
    [11.5, -15.5], [-11.5, -15.5], [-19.5, -5.5], [-19.5, 5.5],
  ];
  const octShape = new THREE.Shape();
  octPlan.forEach(([px, pz], idx) => (idx === 0 ? octShape.moveTo(px, -pz) : octShape.lineTo(px, -pz)));
  octShape.closePath();
  const octGeo = new THREE.ExtrudeGeometry(octShape, {
    depth: 14.0, bevelEnabled: true, bevelSize: 1.5, bevelThickness: 1.5, bevelSegments: 2, curveSegments: 1
  });
  octGeo.rotateX(-Math.PI / 2);
  const octBody = mesh(parent, octGeo, liftedSteel(0x2c3946, .44, .70, 0x121c26, .24), 0, deckY - 15.2, octHeadZ);
  octBody.frustumCulled = false;
  octBody.name = 'stage3OctagonalHead';
  slabs.add(0, (deckY - 13 + canyonFloorY) * .5, octHeadZ, 26, deckY - canyonFloorY, 24, 0x202b37);

  const octTop = octPlan.map(([px, pz]) => v(px * .94, deckY + .60, octHeadZ + pz * .94));
  addLandmark(parent, 'stage3FarBridgeCoping', octTop[0].clone().lerp(octTop[1], .5).add(v(0, 2.39, 0)));
  const octTris = [];
  for (let i = 1; i < octTop.length - 1; i++) octTris.push(0, i, i + 1);
  const octDeckMat = liftedSteel(0x6d8090, .24, .78, 0x243444, .34);
  octDeckMat.side = THREE.DoubleSide;
  const octDeck = facetedSurface(parent, octTop, [octTris], octDeckMat);
  octDeck.frustumCulled = false;
  octDeck.name = 'stage3OctagonalLevelDeck';
  // Crisp bright beveled snow-rimmed octagonal concrete parapet coping + distinct recessed central grating (fully ABOVE octBody!)
  for (let i = 0; i < octTop.length; i++) {
    const a = octTop[i], b = octTop[(i + 1) % octTop.length];
    plank(slabs, a.clone().add(v(0, .95, 0)), b.clone().add(v(0, .95, 0)), 3.6, 2.0, 0x455666);
    plank(slabs, a.clone().add(v(0, 2.10, 0)), b.clone().add(v(0, 2.10, 0)), 3.4, .58, 0xe4eef5);
    const mid = a.clone().lerp(b, .5);
    lamps.add(mid.x, mid.y + 2.48, mid.z, .82, .44, .82, i % 2 ? 0xffa65e : 0xbce6fa);
  }
  for (let i = -5; i <= 5; i++) {
    rails.add(i * 2.4, deckY + 1.05, octHeadZ, .65, .42, 22 - Math.abs(i) * 1.4, i % 2 ? 0x384856 : 0xd6e2eb);
  }

  // === DETAILED RAZOR-STRAIGHT ELEVATED CANYON VIADUCT ===
  const vStart = octHeadZ - 14, vEnd = viaductEndZ;
  const vLen = vStart - vEnd;
  const vWidth = 22.0;
  const surfaces = new Pieces('box', liftedSteel(0xffffff, .34, .72));
  const piers = new Pieces('box', liftedSteel(0xffffff, .34, .72));
  const segments = 48;
  const segLen = vLen / segments;
  for (let i = 0; i < segments; i++) {
    const z = vStart - (i + .5) * segLen;
    slabs.add(0, deckY - 3.6, z, vWidth, 7.0, segLen + .08, 0x26323e);
    surfaces.add(0, deckY + .12, z, vWidth - 1.2, .34, segLen + .04, i % 3 ? 0x6d7d8a : 0x80909c);
    rails.add(0, deckY + .65, z, 1.5, .82, segLen + .04, 0x313f4c);
    for (const px of [-2.4, -1.2, 1.2, 2.4]) {
      pipes.span(v(px, deckY + .55, z + segLen * .5), v(px, deckY + .55, z - segLen * .5), .40, .40, 0x526372);
    }
    rails.add(0, deckY + .38, z, vWidth - 3.0, .24, .70, 0x3b4a58);
    if (i % 4 === 1) slabs.add(0, deckY + 1.15, z, 4.2, 1.35, 2.4, 0x32404d);
    for (const side of [-1, 1]) {
      rails.add(side * 5.8, deckY + .48, z, .52, .42, segLen + .04, 0x4b5c6a);
      rails.add(side * (vWidth * .48), deckY + 1.35, z, 1.55, 2.2, segLen + .06, 0x465664);
      slabs.add(side * (vWidth * .48), deckY + 2.55, z, 1.70, .34, segLen + .06, 0x9aaab6);
      if (i % 2 === 0) {
        lamps.add(side * 4.8, deckY + .72, z, .34, .22, .48, 0xe8482c);
      }
    }
    if (i % 4 === 2) {
      const pierH = deckY - 5.5 - canyonFloorY + 8;
      const pierY = (deckY - 5.5 + canyonFloorY - 8) * .5;
      piers.add(0, pierY, z, 15.0, pierH, 5.2, 0x1f2a35);
      for (const side of [-1, 1]) {
        rails.span(v(side * 6.5, deckY - 18, z), v(side * 10.8, deckY - 4.8, z), 1.4, 1.8, 0x344351);
      }
    }
  }

  surfaces.mesh(parent).name = 'stage3ViaductLevelSlabs';
  piers.mesh(parent).name = 'stage3ViaductVerticalPiers';
}

function buildAssembly(parent, build) {
  const batches = [
    new Pieces('box', liftedSteel(0xffffff, .34, .72, 0x111a23, .18)),
    new Pieces('box', liftedSteel(0xffffff, .46, .64, 0x16212c, .22)),
    new Pieces('cylinder', liftedSteel(0xffffff, .54, .56, 0x182430, .22)),
    new Pieces('box', emissive(0xffffff, 2.0)),
  ];
  build(parent, ...batches);
  for (const batch of batches) batch.mesh(parent);
}

export function buildDollyYard(parent, haulGrade) {
  buildQuarryApproach(parent, haulGrade);

  const staging = new THREE.Group();
  staging.name = 'stage3LevelStagingDeck';
  staging.position.x = stagingX;
  parent.add(staging);
  buildAssembly(staging, buildPhase2StagingDeck);

  const bridge = new THREE.Group();
  bridge.name = 'stage3LevelCanyonBridge';
  // The plan is diagonal, meeting the original collar axis at its far end.
  // Yaw is the only rotation of the complete deck and pier assembly.
  bridge.rotation.y = Math.atan2(octHeadX, octHeadZ - viaductEndZ);
  bridge.position.set(-viaductEndZ * Math.sin(bridge.rotation.y), 0,
    viaductEndZ * (1 - Math.cos(bridge.rotation.y)));
  parent.add(bridge);
  buildAssembly(bridge, buildCanyonBridge);
  buildAssembly(parent, buildCanyonYard);
}
