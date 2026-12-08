import * as THREE from 'three';
import { Pieces, addLandmark as addMarker, emissive, lerp, steel, v } from './core.js';
import { STAGE3_ANCHORS } from './dolly-route.js';

const BASE_Y = STAGE3_ANCHORS.canyonFloorY;
const deckProfile = [
  [-325, 15], [-345, 45.5], [-395, 61], [-460, 73], [-510, 83],
  [-543, 88], [-600, 93.5], [-660, 98], [-720, 108], [-795, 124], [-901, 145],
];
function deckY(z) {
  for (let i = 1; i < deckProfile.length; i++) {
    const [z0, y0] = deckProfile[i - 1], [z1, y1] = deckProfile[i];
    if (z >= z1) return lerp(y0, y1, THREE.MathUtils.clamp((z - z0) / (z1 - z0), 0, 1));
  }
  return deckProfile.at(-1)[1];
}

function addGroup(parent, name) {
  const group = new THREE.Group();
  group.name = name;
  group.frustumCulled = false;
  parent.add(group);
  return group;
}

function addBatch(batch, parent, name) {
  const object = batch.mesh(parent);
  if (object) {
    object.name = name;
    object.frustumCulled = false;
  }
  return object;
}

function plank(batch, a, b, width, height, color) {
  const axis = b.clone().sub(a);
  const center = a.clone().lerp(b, .5);
  const heading = Math.atan2(axis.x, axis.z);
  const grade = -Math.atan2(axis.y, Math.hypot(axis.x, axis.z));
  batch.add(center.x, center.y, center.z, width, height, axis.length(), color, grade, heading);
}

function foundationShell(parent, name, sections, material) {
  const position = [];
  const triangle = (a, b, c) => position.push(...a, ...b, ...c);
  for (let i = 1; i < sections.length; i++) {
    const previous = sections[i - 1], current = sections[i];
    for (let side = 0; side < previous.length; side++) {
      const next = (side + 1) % previous.length;
      triangle(previous[side], previous[next], current[side]);
      triangle(previous[next], current[next], current[side]);
    }
  }
  for (const end of [sections[0], sections.at(-1)]) {
    const face = end.map(p => new THREE.Vector2(p.x, p.y));
    for (const [a, b, c] of THREE.ShapeUtils.triangulateShape(face, [])) {
      if (end === sections[0]) triangle(end[c], end[b], end[a]);
      else triangle(end[a], end[b], end[c]);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  geometry.computeVertexNormals();
  const shell = new THREE.Mesh(geometry, material);
  shell.name = name;
  shell.castShadow = shell.receiveShadow = true;
  parent.add(shell);
  return shell;
}

function makeArmorProfile() {
  // Valley-facing inner edge, outer crest and the structural connection beneath.
  const rows = [
    [-309, 30, 29, 72, 41],
    [-337, -1.69, 47.05, 52.32, 63.99],
    [-382, 12, 62, 69, 79],
    [-449, 19, 65, 59, 83],
    [-510, 24, 73, 69, 94],
    [-550, 29, 83, 87, 110],
    [-635, 36, 109, 110, 137],
    [-722, 37, 146, 132, 171],
    [-814, 54, 155, 146, 181],
    [-908, 76, 157, 170, 189],
    [-947, 122, 154, 187, 178],
  ].map(([z, innerX, innerY, outerX, outerY]) => ({ z, innerX, innerY, outerX, outerY }));

  function sectionAt(z) {
    if (z >= rows[0].z) return rows[0];
    if (z <= rows.at(-1).z) return rows.at(-1);
    for (let i = 0; i < rows.length - 1; i++) {
      const near = rows[i], far = rows[i + 1];
      if (z <= near.z && z >= far.z) {
        const u = (near.z - z) / (near.z - far.z);
        return {
          z,
          innerX: lerp(near.innerX, far.innerX, u),
          innerY: lerp(near.innerY, far.innerY, u),
          outerX: lerp(near.outerX, far.outerX, u),
          outerY: lerp(near.outerY, far.outerY, u),
        };
      }
    }
    return rows.at(-1);
  }

  return { rows, sectionAt };
}

function buildLeftMegaBastion(parent, profile) {
  const group = addGroup(parent, 'stage3LeftMegaBastion');
  const dark = steel(0x3e4e5a, .36, .77);
  dark.side = THREE.DoubleSide;
  dark.emissive.setHex(0x27343e);
  dark.emissiveIntensity = .25;
  const armor = steel(0xffffff, .42, .72);
  const snow = new THREE.MeshStandardMaterial({ color: 0xd1dce4, roughness: .94, metalness: .03 });
  const faces = new Pieces('box', armor);
  const snowCaps = new Pieces('box', snow);
  const warmLights = new Pieces('box', emissive(0xffffff, 2.1));
  const redLights = new Pieces('box', emissive(0xffffff, 2.3));
  const merlons = new Pieces('box', armor);
  const bayMouth = -514, bayEnd = -558;
  const bayFloor = z => deckY(z) + 1.1;
  const bayRoof = z => bayFloor(z) + 9.6;
  // Keep the vault and its cornices on the shoulder side of the flight corridor.
  const baySetback = 24;
  const bayBack = 36 + baySetback;
  const crownSteps = [[0, 0], [.16, 0], [.22, .23], [.38, .23], [.44, .52], [.64, .52], [.71, .79], [.92, .79], [1, 1]];
  const shoulderAt = (section, [across, rise]) => v(lerp(section.innerX, section.outerX, across),
    lerp(section.innerY, section.outerY, rise), section.z);
  const shellSection = section => {
    const { z, innerX, innerY, outerX } = section;
    return [v(innerX - 19, BASE_Y, z), v(innerX - 19, innerY - 43, z),
      v(innerX - 12, innerY - 43, z), v(innerX - 9, innerY - 25, z),
      v(innerX - 3, innerY - 25, z), ...crownSteps.map(step => shoulderAt(section, step)),
      v(outerX + 27, BASE_Y, z)];
  };
  const first = profile.sectionAt(bayMouth), last = profile.sectionAt(bayEnd);
  foundationShell(group, 'stage3BastionForeArmor', [...profile.rows.filter(row => row.z > bayMouth), first].map(shellSection), dark);
  foundationShell(group, 'stage3BastionUpperArmor', [last, ...profile.rows.filter(row => row.z < bayEnd)].map(shellSection), dark);

  const baySections = [first, profile.sectionAt(-536), profile.sectionAt(-550), last];
  foundationShell(group, 'stage3VaultInsetMasonry', baySections.map(section => {
    const { z, outerX, outerY } = section;
    return [v(-18 + baySetback, BASE_Y, z), v(-8 + baySetback, bayFloor(z), z), v(bayBack, bayFloor(z), z),
      v(bayBack, bayRoof(z), z), v(-4 + baySetback, bayRoof(z), z), v(-4 + baySetback, bayRoof(z) + 3.2, z),
      v(bayBack + 4, Math.max(bayRoof(z) + 3.2, outerY - 11), z), v(outerX, outerY, z),
      v(outerX + 27, BASE_Y, z)];
  }), dark);

  for (let z = -330; z > -925; z -= 15) {
    const zEnd = z - 14.2;
    if (zEnd < bayMouth && z > bayEnd) continue;
    const start = profile.sectionAt(z), end = profile.sectionAt(zEnd);
    for (const [index, crest, offset, width] of [[0, [0, 0], 0, 4.3], [1, [.38, .23], 0, 3.3],
      [2, [.64, .52], 0, 3.6], [3, [.92, .79], 0, 3.1], [4, [0, 0], -25, 4.4], [5, [0, 0], -43, 4.2]]) {
      const acrossOffset = offset === -25 ? -4 : offset === -43 ? -13 : 0;
      const a = shoulderAt(start, crest).add(v(acrossOffset, offset - .48, 0));
      const b = shoulderAt(end, crest).add(v(acrossOffset, offset - .48, 0));
      plank(faces, a, b, width, 1.9, index % 2 ? 0x465764 : 0x364752);
      if (index > 0 && z < -390) {
        plank(snowCaps, a.clone().add(v(.25, 1.0, 0)), b.clone().add(v(.25, 1.0, 0)),
          width * .66, .32, index > 3 ? 0x9aaab7 : 0xd2dbe2);
      }
    }
  }
  addBatch(faces, group, 'stage3BastionTierPlates');
  const crest = new Pieces('box', steel(0xffffff, .55, .54));
  for (const [label, section] of [['Front', profile.rows[1]], ['Rear', profile.rows[4]]]) {
    const outside = v(section.outerX, section.outerY, section.z);
    const inside = v(section.innerX, section.innerY, section.z);
    crest.span(inside, outside, 1.4, 1.1, 0x566774);
    addMarker(group, `stage3Crest${label}Left`, outside);
    addMarker(group, `stage3Crest${label}Right`, inside);
  }
  addBatch(crest, group, 'stage3BastionCrestRails');

  for (let z = -466, index = 0; z >= -560; z -= 20, index++) {
    if (index % 3 === 1) continue;
    const section = profile.sectionAt(z);
    const { x, y: top } = shoulderAt(section, [.78, .79]);
    merlons.add(x, top + 2.9, z, 10, 7.0, 10, index % 2 ? 0x35444e : 0x445662);
    snowCaps.add(x, top + 6.44, z, 9.8, .25, 9.8, 0xc0ccd4);
  }
  addBatch(merlons, group, 'stage3BastionCrenellations');
  addBatch(snowCaps, group, 'stage3BastionSnowLedges');

  const corridorStart = v(39, 50.1, -344), corridorEnd = v(-1, 47.0, -348);
  const fascia = new Pieces('box', armor);
  fascia.span(corridorStart.clone().add(v(0, -.4, 1)), corridorEnd.clone().add(v(0, -.4, 1)),
    2.4, 2.2, 0x303e4a);
  addBatch(fascia, group, 'stage3BastionCorridorFascia');
  for (let i = 0; i <= 18; i++) {
    const point = corridorStart.clone().lerp(corridorEnd, i / 18);
    warmLights.add(point.x, point.y, point.z, 1.8, .42, .7, i % 3 ? 0xe1eff7 : 0xffcf8c);
  }
  addBatch(warmLights, group, 'stage3BastionLowerCorridorLights');

  for (let z = -535, index = 0; z >= -835; z -= 11, index++) {
    const section = profile.sectionAt(z);
    const inBay = z < bayMouth && z > bayEnd;
    const x = inBay ? -7.8 + baySetback : section.innerX - 7.0;
    const y = inBay ? bayFloor(z) - .8 : section.innerY - 23.2;
    redLights.add(x, y, z, .65, .44, 4.6, index % 3 ? 0xd93527 : 0xff6044);
  }
  addBatch(redLights, group, 'stage3BastionRedWarningBars');

  const bayGroup = addGroup(group, 'stage3BastionVaultedBay');
  const ribMat = steel(0xffffff, .43, .73);
  const radialSegments = 18;
  const arch = new THREE.Shape();
  for (const [rx, ry, reverse] of [[14.1, 12.6, false], [12.4, 10.9, true]]) {
    for (let step = 0; step <= radialSegments; step++) {
      const angle = Math.PI * (reverse ? radialSegments - step : step) / radialSegments;
      const x = rx * Math.cos(angle), y = 1.8 + ry * Math.sin(angle);
      if (step === 0) {
        if (reverse) arch.lineTo(x, -.45);
        else arch.moveTo(x, -.45);
      }
      arch.lineTo(x, y);
      if (step === radialSegments) arch.lineTo(x, -.45);
    }
  }
  arch.closePath();
  const geometry = new THREE.ExtrudeGeometry(arch, { depth: 1.45, bevelEnabled: false });
  const arches = new Pieces(geometry, ribMat);
  const ledges = new Pieces('box', armor);
  const baySnow = new Pieces('box', snow);
  for (let index = 0; index < 8; index++) {
    const z = bayEnd + 2.5 + 5.25 * index;
    const x = baySetback + 9.5 + 1.5 * index;
    arches.add(x, bayFloor(z), z, 1, .67, 1, index % 2 ? 0x586771 : 0x637480, .14);
  }
  for (const tier of [[-4.4, 1.4, 3.1, 1.2], [.25, 3.6, 6.9, 1.35]]) {
    const [x, lift, width, height] = tier;
    const a = v(x + baySetback, bayRoof(bayMouth) + lift, bayMouth);
    const b = v(x + baySetback, bayRoof(bayEnd) + lift, bayEnd);
    plank(ledges, a, b, width, height, 0x4e616d);
    plank(baySnow, a.clone().add(v(0, height * .5 + .15, 0)), b.clone().add(v(0, height * .5 + .15, 0)),
      width - .25, .27, 0xb7c7d2);
  }
  addBatch(arches, bayGroup, 'stage3VaultInsetArches');
  addBatch(ledges, bayGroup, 'stage3VaultSteppedCornice');
  addBatch(baySnow, bayGroup, 'stage3VaultLedgeSnow');
  return group;
}

function buildBeaconPosts(parent) {
  const group = addGroup(parent, 'stage3TwinBeaconPosts');
  const deckZ = -356;
  const baseY = deckY(deckZ);
  const positions = [
    { name: 'stage3BeaconLAssembly', marker: 'stage3BeaconL', x: -6.4, topY: 59.4 },
    { name: 'stage3BeaconRAssembly', marker: 'stage3BeaconR', x: -16.8, topY: 59.05 },
  ];
  for (const post of positions) {
    const assembly = addGroup(group, post.name);
    assembly.position.set(post.x, 0, deckZ);
    const frame = new Pieces('box', steel(0xffffff, .50, .63));
    const caps = new Pieces('box', emissive(0xffffff, 2.5));
    const { topY } = post;
    frame.add(0, baseY + 1.8, 0, 4.4, 3.8, 4.6, 0x24303c);
    frame.add(0, baseY + 3.9, 0, 3.2, 1.4, 3.4, 0x344250);
    for (const [dx, dz] of [[-.68, -.68], [.68, -.68], [.68, .68], [-.68, .68]]) {
      frame.span(v(dx, baseY + 4, dz), v(dx * .72, topY - 1.2, dz * .72), .28, .28, 0x485967);
    }
    for (let k = 0; k < 5; k++) {
      const y0 = lerp(baseY + 4.2, topY - 1.5, k / 5);
      const y1 = lerp(baseY + 4.2, topY - 1.5, (k + 1) / 5);
      frame.span(v(-.62, y0, -.62), v(.62, y1, -.62), .16, .16, 0x627382);
    }
    frame.add(0, topY, 0, 2.3, 2.2, 2.2, 0x222e3a);
    frame.add(0, topY + 1.2, 0, 2.5, .28, 2.4, 0x677886);
    frame.add(0, topY + 1.2, 0, .28, 2.4, .28, 0x6d7f8d);
    caps.add(0, topY, -1.16, 1.05, .95, .22, 0xe83b22);
    caps.add(0, topY, -1.24, .52, .48, .14, 0xff8a54);
    addBatch(frame, assembly, `${post.name}Frame`);
    addBatch(caps, assembly, `${post.name}Lights`);
    addMarker(assembly, post.marker, v(0, topY, -1.24));
  }
  return group;
}

function treadY(z) {
  const step = THREE.MathUtils.clamp(Math.floor((-461.2 - z) / 11.6), 0, 6);
  return 71.7 + step * 1.95;
}

function buildGlacisAndPipes(parent) {
  const group = addGroup(parent, 'stage3GlacisAndPipes');
  const steelMat = steel(0xffffff, .42, .72);
  const darkMat = steel(0xffffff, .48, .70);
  const snowMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: .92, metalness: .03 });
  const foundation = steel(0x43545f, .32, .84);
  foundation.side = THREE.DoubleSide;
  const apronSections = [
    [-289, -33, 22, 20.4], [-300, -33, 24, 25.0], [-326, -32, 27, 33.8],
    [-355, -35, 30, 45.7], [-398, -51, 39, 56],
    [-461.2, -44, 55, 69.8], [-505, -44, 55, 76.8], [-543, -44, 55, 81.8],
    [-600, -42, 54, 87], [-650, -40, 55, 88], [-716, -40, 54, 101],
    [-788, -33, 68, 114], [-844, -35, 91, 127], [-908, 7, 112, 137],
  ].map(([z, right, left, y]) => [
    v(right - 12, BASE_Y, z), v(right, y, z), v(left, y + 1.6, z), v(left + 16, BASE_Y, z),
  ]);
  foundationShell(group, 'stage3GlacisRetainingFoundation', apronSections, foundation);

  // Extend the fore apron toward the span with a lower, gently graded fascia.
  // The fixed return is visible before the last few frames of the flyover.
  const railA = v(21, 22.8, -289), railB = v(-24.2, 22.6, -293), railC = v(-33, 25.9, -302);
  addMarker(group, 'stage3ForeEaveBend', railB.clone().add(v(0, .18, 0)));
  const catwalkA = v(18.1, 58.09, -394), catwalkB = v(-49.83, 59.59, -398);
  const entryRail = new Pieces('box', darkMat);
  const entrySnow = new Pieces('box', snowMat);
  const entryGlow = new Pieces('box', emissive(0xffffff, 1.85));
  for (const [a, b] of [[railA, railB], [railB, railC], [catwalkA, catwalkB]]) {
    plank(entryRail, a.clone().add(v(0, -1.2, 0)), b.clone().add(v(0, -1.2, 0)), 4.2, 2.5, 0x384a57);
    plank(entrySnow, a, b, 3.8, .36, 0xd5dfe6);
    for (let i = 0; i < 10; i++) {
      const q = a.clone().lerp(b, (i + .5) / 10);
      const platform = a === catwalkA ? 54.9 : STAGE3_ANCHORS.deckY - .4;
      entryGlow.add(q.x, q.y - 1.15, q.z - 2.11, a === catwalkA ? 4.8 : 2.0, .31, .30, i % 3 ? 0xe26434 : 0xf09b56);
      entryRail.span(q.clone().add(v(0, -2, 0)), v(q.x, platform, q.z), .65, .59, 0x465765);
    }
  }
  addBatch(entryRail, group, 'stage3ForeParapetAndCatwalk');
  addBatch(entrySnow, group, 'stage3ForeParapetSnow');
  addBatch(entryGlow, group, 'stage3ForeCatwalkOrangeFascia');

  const slabs = new Pieces('box', steelMat);
  const snowCaps = new Pieces('box', snowMat);
  const coping = new Pieces('box', darkMat);
  for (let i = 0; i < 7; i++) {
    const z = -467 - i * 11.6;
    const y = treadY(z);
    slabs.add(5.5, y - 2.10, z, 98.6, 4.2, 11.66, i % 2 ? 0x3b4d59 : 0x4b5d68);
    snowCaps.add(5.5, y + .17, z + .40, 97.8, .34, 10.20, i % 2 ? 0xbccbd5 : 0xd3dee6);
    coping.add(5.5, y - .95, z - 5.82, 99, 1.05, .45, 0x344650);
  }
  const parapetA = v(-40.63, 84.98, -491), parapetB = v(-42.68, 83.12, -531);
  plank(coping, parapetA.clone().add(v(0, -1.32, 0)), parapetB.clone().add(v(0, -1.32, 0)), 3.6, 2.64, 0x3d4f5b);
  plank(snowCaps, parapetA, parapetB, 3.55, .44, 0xd0dae2);
  for (let i = 0; i <= 5; i++) {
    const top = parapetA.clone().lerp(parapetB, i / 5);
    coping.span(top.clone().add(v(0, -1.4, 0)), v(top.x, treadY(top.z) - .45, top.z), 2.5, 1.6, 0x3a4b57);
  }
  addBatch(slabs, group, 'stage3TransverseArmoredTreads');
  addBatch(snowCaps, group, 'stage3GlacisSnowTreadsAndCoping');
  addBatch(coping, group, 'stage3RightDropoffParapet');

  const deck = new Pieces('box', steelMat);
  const girder = new Pieces('box', darkMat);
  const serviceSnow = new Pieces('box', snowMat);
  const fascia = new Pieces('box', emissive(0xffffff, 1.65));
  const girderA = v(40.14, 80.4, -540), girderB = v(-88.52, 78.8, -555);
  plank(deck, girderA, girderB, 9.3, 1.8, 0x596b78);
  plank(serviceSnow, girderA.clone().add(v(0, 1.05, 0)), girderB.clone().add(v(0, 1.05, 0)), 8.9, .30, 0xcbd9e3);
  plank(girder, girderA.clone().add(v(0, -3.1, -1.9)), girderB.clone().add(v(0, -3.1, -1.9)), 4.25, 4.5, 0x364957);
  for (let i = 0; i < 9; i++) {
    const q = girderA.clone().lerp(girderB, (i + .4) / 9);
    const r = girderA.clone().lerp(girderB, (i + 1) / 9);
    const bottom = v(q.x, q.x < -44 ? BASE_Y : Math.min(deckY(q.z) - 7.2, q.y - 5), q.z);
    girder.span(q.clone().add(v(0, -1.6, 0)), bottom, 3.1, 3.7, 0x445661);
    girder.span(q.clone().add(v(0, -5.4, -4.5)), r.clone().add(v(0, -.9, -4.5)), 1.12, .90, 0x4f6270);
    fascia.add(q.x, q.y - 1.36, q.z - 4.55, 1.45, .47, .26, 0xd96a3c);
  }
  addBatch(deck, group, 'stage3MidSlopeServiceDeck');
  addBatch(serviceSnow, group, 'stage3MidSlopeServiceDeckSnow');
  addBatch(girder, group, 'stage3MidSlopeSteelGirders');
  addBatch(fascia, group, 'stage3CatwalkFascia');

  const axisDirection = v(-.41677, -.17496, 1);
  const farPoint = v(-86, 69.5, -506);
  const nearPoint = farPoint.clone().addScaledVector(axisDirection, -288);
  const lateral = v(1, 0, -axisDirection.x).normalize();
  const pipeBatch = new Pieces('cylinder', darkMat);
  const pipeSnow = new Pieces('box', snowMat);
  const ties = new Pieces('box', steelMat);
  const portals = new Pieces('box', darkMat);
  const ducts = new Pieces('box', steelMat);
  const at = (u, offset, lift) => nearPoint.clone().lerp(farPoint, u).addScaledVector(lateral, offset).add(v(0, lift, 0));
  for (const [i, offset] of [-28, -22, -15.7, -9.5, -3, 3.8, 10, 15.5, 21, 27].entries()) {
    const diameter = i < 5 ? 3.8 : 3.05;
    const near = at(0, offset, 0), far = at(1, offset, 0);
    const boxDuct = i === 2 || i === 4;
    if (boxDuct) plank(ducts, near, far, diameter, diameter * .86, 0x4d5c66);
    else pipeBatch.span(near, far, diameter, diameter, i < 5 ? 0x3b4e5b : 0x4d5f6c);
    const snowLift = diameter * (boxDuct ? .43 : .40);
    plank(pipeSnow, at(0, offset, snowLift), at(1, offset, snowLift), diameter * .74, .49, i % 3 === 1 ? 0xbac8d2 : 0xd1dbe2);
    for (let j = 1; j < 11; j++) {
      const u = j / 11;
      plank(ties, at(u - .009, offset, diameter * -.51), at(u + .009, offset, diameter * -.51), diameter + 1.1, 1.3, 0x344550);
    }
  }
  for (const offset of [-32.5, -9, 8, 31]) {
    plank(ties, at(0, offset, -3.9), at(1, offset, -3.9), 3.3, 2.25, 0x384b57);
  }
  for (let i = 0; i <= 10; i++) {
    const u = i / 10;
    plank(ties, at(u, -33.6, -3.1), at(u, 32.1, -3.1), 3.9, 2.5, 0x3d4e5a);
    for (const offset of [-30, -.5, 28.5]) {
      const top = at(u, offset, -3.5);
      const apronFoot = top.x > -39 && top.x < 55 ? deckY(top.z) - 7 : BASE_Y;
      const bottom = v(top.x, Math.min(apronFoot, top.y - 4.5), top.z);
      ties.add(top.x, top.y - 1.1, top.z, 6.4, 1.6, 4.5, 0x4a5d69);
      ties.span(top, bottom, 3.2, 4.2, 0x3f535f);
    }
  }
  for (let i = 0; i < 5; i++) {
    // The low portal frames straddle the left pipe lanes beyond the service deck.
    const u = .53 + .084 * i;
    let previous = at(u, 32.5, -3);
    for (let k = 0; k <= 16; k++) {
      const angle = k * Math.PI / 16;
      const point = at(u, 23.5 + 9 * Math.cos(angle), 1.4 + 4.9 * Math.sin(angle));
      portals.span(previous, point, 1.1, 1.2, 0x41535e);
      previous = point;
    }
    portals.span(previous, at(u, 14.5, -3), 1.1, 1.2, 0x41535e);
  }
  addBatch(pipeBatch, group, 'stage3LongitudinalSnowPipes');
  addBatch(ducts, group, 'stage3LongitudinalBoxDucts');
  addBatch(pipeSnow, group, 'stage3LongitudinalPipeSnowCaps');
  addBatch(ties, group, 'stage3PipeGalleryContinuousSupports');
  addBatch(portals, group, 'stage3PipeGalleryPortalBents');
  addMarker(group, 'stage3PipeAxisNear', nearPoint);
  addMarker(group, 'stage3PipeAxisFar', farPoint);

  const truss = new Pieces('box', darkMat);
  const trussSnow = new Pieces('box', snowMat);
  const trussRoot = v(74, 122.5, -792), trussTip = v(-13.26, 115.68, -810);
  plank(trussSnow, trussRoot.clone().add(v(0, 1.45, 0)), trussTip.clone().add(v(0, 1.45, 0)), 7.1, .54, 0xc8d5de);
  for (const side of [-3.1, 3.1]) {
    const root = trussRoot.clone().add(v(0, 0, side)), tip = trussTip.clone().add(v(0, 0, side));
    const lowRoot = root.clone().add(v(0, -18, 0)), lowTip = tip.clone().add(v(0, -2.0, 0));
    truss.span(root, tip, 2.6, 1.65, 0x344654);
    truss.span(lowRoot, lowTip, 2.7, 1.8, 0x324451);
    for (let i = 0; i < 8; i++) {
      const a = root.clone().lerp(tip, i / 8), b = root.clone().lerp(tip, (i + 1) / 8);
      const lowA = lowRoot.clone().lerp(lowTip, i / 8), lowB = lowRoot.clone().lerp(lowTip, (i + 1) / 8);
      truss.span(a, lowB, 1.15, 1.03, 0x566b79);
      truss.span(lowA, b, 1.15, 1.03, 0x435863);
    }
  }
  truss.add(trussRoot.x, trussRoot.y - 7.6, trussRoot.z, 15.2, 19.3, 12.8, 0x41535f);
  addBatch(truss, group, 'stage3BottomLeftCantileverTruss');
  addBatch(trussSnow, group, 'stage3CantileverTrussSnowCap');
}

function buildServiceUnits(parent) {
  const group = addGroup(parent, 'stage3ServiceUnits');
  const body = new Pieces('box', steel(0xffffff, .40, .72));
  const track = new Pieces('cylinder', steel(0xffffff, .16, .88));
  const pads = new Pieces('box', steel(0xffffff, .29, .86));
  const snow = new Pieces('box', new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: .93 }));
  const lamps = new Pieces('box', emissive(0xffffff, 2.4));
  const girders = new Pieces('box', steel(0xffffff, .51, .67));

  function terrace(x0, x1, y, z, depth) {
    const width = x1 - x0, center = (x0 + x1) * .5;
    pads.add(center, y - 1.75, z, width, 3.5, depth, 0x5a6e7b);
    snow.add(center, y + .13, z, width - .5, .26, depth - .5, 0xbdcbd4);
    for (const x of [x0 + 5.5, x1 - 5.5]) {
      for (const dz of [-depth * .32, depth * .32]) {
        pads.span(v(x, y - 2, z + dz), v(x, BASE_Y, z + dz), 4.8, 5.6, 0x465a67);
      }
    }
  }
  function carrier(x, y, z, width, length, cabColor) {
    body.add(x, y + 2.75, z, width, 3.15, length, 0x334550);
    body.add(x + width * .12, y + 5.55, z - length * .22, width * .66, 3.5, length * .37, cabColor);
    body.add(x + width * .12, y + 6.36, z - length * .42, width * .57, 1.33, .38, 0x3c5260);
    for (const side of [-1, 1]) {
      body.add(x + side * width * .45, y + 1.17, z, 2.1, 1.82, length * .90, 0x242e35);
      for (let i = 0; i < 6; i++) {
        track.add(x + side * width * .47, y + 1.30, z + (i / 5 - .5) * length * .77, 2.1, 2.6, 2.1, 0x212a31, 0, 0, Math.PI / 2);
      }
      lamps.add(x + side * width * .34, y + 3.1, z - length * .50, .95, .57, .3, 0xff4439);
    }
  }
  const machineX = -21, machineZ = -491, machineY = treadY(machineZ) + .13;
  body.add(machineX, machineY + 4.3, machineZ, 10.2, 8.6, 13.6, 0x374956);
  body.add(machineX, machineY + 9.4, machineZ + .7, 8.5, 1.9, 10.2, 0x4b5c66);
  lamps.add(machineX, machineY + 6.2, machineZ - 6.9, 7.0, .52, .42, 0xff3e30);
  lamps.add(machineX + 1.7, machineY + 9.1, machineZ - 4.5, 3.8, .36, .36, 0xff764e);

  terrace(-88, -41, 81.3, -505, 32);
  carrier(-69.4, 81.3, -505, 12, 20, 0xaa562b);
  body.add(-69, 86.2, -500, 10.7, 3.55, 10.5, 0x4c585d);

  terrace(-52, .6, 88.5, -598, 31);
  carrier(-19, 88.5, -599, 11.2, 19, 0x485a67);
  carrier(-37, 88.5, -597, 13.3, 22, 0x465560);
  girders.span(v(-18.3, 96, -601), v(-10.4, 108, -607.4), 1.35, 1.5, 0x627786);
  girders.span(v(-18.3, 96.2, -601), v(-29.3, 94.6, -607), 1.12, .95, 0x516777);

  const gantryZ = -665, gantryY = 89;
  terrace(-114, -37, gantryY, gantryZ, 34);
  for (const x of [-105, -69]) {
    body.add(x, gantryY + 9.5, gantryZ, 6.7, 14.4, 9, 0x354857);
    body.add(x, gantryY + 2.3, gantryZ, 9.8, 4.6, 22, 0x2b3944);
    body.add(x, gantryY + 6.5, gantryZ + 5.8, 10.9, 5.2, 8.7, 0x4b5a63);
    lamps.add(x, gantryY + 5.8, gantryZ - 11.2, 1.0, .7, .32, 0xff4232);
  }
  body.add(-87, gantryY + 18.3, gantryZ, 30.5, 5.8, 11.9, 0x53626c);
  body.add(-92, gantryY + 22, gantryZ + 1.7, 10.7, 2.75, 8.1, 0x647781);
  plank(girders, v(-105, gantryY + 14.5, gantryZ), v(-69, gantryY + 14.5, gantryZ), 4.4, 3.1, 0x526776);
  girders.span(v(-105, gantryY + 14.2, gantryZ - 2), v(-92, gantryY + 6, gantryZ - 2), 1.15, 1.0, 0x657884);
  addBatch(body, group, 'stage3ServiceVehicleMassing');
  addBatch(track, group, 'stage3ServiceVehicleTracks');
  addBatch(lamps, group, 'stage3ServiceUnitRedLamps');
  addBatch(girders, group, 'stage3ServiceUnitCranesAndGantry');
  addBatch(pads, group, 'stage3ServiceShoulderFootings');
  addBatch(snow, group, 'stage3ServiceShoulderSnow');
}

function buildRightValleyViaducts(parent) {
  const group = addGroup(parent, 'stage3RightValleyViaducts');
  const frame = new Pieces('box', steel(0xffffff, .58, .60));
  const track = new Pieces('box', steel(0xffffff, .42, .72));
  const snow = new Pieces('box', new THREE.MeshStandardMaterial({ color: 0xc1ced8, roughness: .92, metalness: .04 }));
  const piers = new Pieces('box', steel(0xffffff, .48, .72));

  function span(a, b, width, pierCount) {
    track.span(a, b, width, 2.5, 0x364651);
    snow.span(a.clone().add(v(0, 1.3, 0)), b.clone().add(v(0, 1.3, 0)), width - .4, .30, 0xb9c8d3);
    const offset = v(b.z - a.z, 0, a.x - b.x).normalize().multiplyScalar(width * .47);
    for (const side of [-1, 1]) {
      const o = offset.clone().multiplyScalar(side);
      frame.span(a.clone().add(o).add(v(0, 2.1, 0)), b.clone().add(o).add(v(0, 2.1, 0)), .63, 1.05, 0x293844);
      for (let i = 1; i <= pierCount * 4; i++) {
        const top = a.clone().lerp(b, i / (pierCount * 4)).add(o);
        const low = a.clone().lerp(b, (i - 1) / (pierCount * 4)).add(o).add(v(0, -3.7, 0));
        frame.span(top, low, .5, .5, 0x4d606d);
      }
    }
    for (let i = 0; i <= pierCount; i++) {
      const p = a.clone().lerp(b, i / pierCount);
      piers.span(p.clone().add(v(0, -.8, 0)), v(p.x, BASE_Y - 5, p.z), width * .58, 5.3, 0x374757);
      piers.add(p.x, p.y - 2.0, p.z, width + 1.0, 1.7, 5.5, 0x465665);
    }
  }
  span(v(0, 14, -362), v(-21.5, 15, -418), 16.0, 3);
  span(v(-21.5, 15, -418), v(-49, 44, -695), 13.2, 6);
  span(v(-49, 44, -695), v(-64, 70, -878), 12.6, 4);
  const branchHigh = v(-221.24, 96.62, -185.67);
  const branchLow = v(-184.61, 45.25, -332.71);
  span(v(-289, 99, -74), branchHigh, 8.5, 3);
  span(branchHigh, v(-268, 106, -315), 8.5, 3);
  span(branchHigh, branchLow, 9.2, 6);

  for (const [x, y, z, w, d] of [[-52, 59, -384, 34, 32], [-81, 53, -399, 37, 31], [-110, 47, -423, 25, 36]]) {
    track.add(x, y - 2.3, z, w, 4.6, d, 0x445360);
    snow.add(x, y + .17, z, w - .45, .34, d - .75, 0xc6d1da);
    for (const side of [-1, 1]) {
      frame.add(x + side * w * .47, y + 1.5, z, .55, 2.65, d, 0x566672);
      const top = v(x + side * w * .28, y - 3, z);
      piers.span(top, v(top.x, BASE_Y, top.z), w * .28, d * .62, 0x3c4d59);
    }
  }
  addBatch(track, group, 'stage3CentralValleyViaductDeck');
  addBatch(snow, group, 'stage3SnowCoveredOreYardsAndViaduct');
  addBatch(frame, group, 'stage3CentralViaductTrusses');
  addBatch(piers, group, 'stage3ValleyViaductPiers');
  addMarker(group, 'stage3ValleyBranchHigh', branchHigh);
  addMarker(group, 'stage3ValleyBranchLow', branchLow);
  return group;
}

export function buildStage3Armor(parent) {
  const world = addGroup(parent, 'stage3ArmorSystems');
  const profile = makeArmorProfile();
  buildLeftMegaBastion(world, profile);
  buildBeaconPosts(world);
  buildGlacisAndPipes(world);
  buildServiceUnits(world);
  buildRightValleyViaducts(world);
  world.traverse(object => {
    if (object.isMesh || object.isSprite) object.frustumCulled = false;
  });
}
