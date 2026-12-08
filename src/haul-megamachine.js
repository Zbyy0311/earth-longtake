import * as THREE from 'three';
import { Pieces, TAU, addLandmark, emissive, random, smooth, steel, v } from './core.js';
import { turntableApronProfile, turntableSurvey, turntableToe } from './haul-turntable-layout.js';

const centerX = -830;
const centerZ = -140;
const wheelRadius = 21.8;
const wheelWidth = 5.0;
const machineYaw = .974705920412234 + Math.PI;
const hullFloor = 43.0;
const wheelSpeed = .045;
const axleAngleRad = THREE.MathUtils.degToRad(-24);
const axleLocalDir = v(-Math.cos(axleAngleRad), 0, Math.sin(axleAngleRad)).normalize();
// Fixed extractor coordinates. Each axle is horizontal and each head keeps its
// own elevation on the stepped working face of the pit.
const cutterHeads = [
  { name: 'L', x: -80, z: -106, hubY: 54.2, radius: 26.8, width: 8.6 },
  { name: 'M', x: -33, z: -116, hubY: 54.5, radius: wheelRadius, width: wheelWidth },
  { name: 'R', x: 2, z: -117, hubY: 55.5, radius: 19.5, width: 5.1 },
];
const up = v(0, 1, 0);
const boxGeometry = new THREE.BoxGeometry(1, 1, 1);
const boltGeometry = new THREE.SphereGeometry(.20, 8, 6);

function liftedSteel(hex, metalness, roughness, bounceHex, bounceIntensity) {
  const mat = steel(hex, metalness, roughness);
  mat.emissive = new THREE.Color(bounceHex);
  mat.emissiveIntensity = bounceIntensity;
  return mat;
}

function addMesh(parent, name, geometry, material, position = v(0, 0, 0)) {
  const object = new THREE.Mesh(geometry, material);
  object.name = name;
  object.position.copy(position);
  object.castShadow = material.isMeshStandardMaterial;
  object.receiveShadow = material.isMeshStandardMaterial;
  object.frustumCulled = false;
  parent.add(object);
  return object;
}

function addBox(parent, name, material, position, size, rotationY = 0) {
  const object = addMesh(parent, name, boxGeometry, material, position);
  object.scale.set(size[0], size[1], size[2]);
  object.rotation.y = rotationY;
  return object;
}

function addCylinder(parent, name, material, radiusTop, radiusBottom, height, position, segments = 48) {
  return addMesh(parent, name,
    new THREE.CylinderGeometry(radiusTop, radiusBottom, height, segments, 1), material, position);
}

function addRing(parent, name, material, radius, tube, y, segments = 96) {
  const ring = addMesh(parent, name, new THREE.TorusGeometry(radius, tube, 10, segments), material,
    v(0, y, 0));
  ring.rotation.x = -Math.PI / 2;
  return ring;
}

function addWheelRing(parent, name, material, radius, tube, z, segments = 72) {
  return addMesh(parent, name, new THREE.TorusGeometry(radius, tube, 10, segments), material,
    v(0, 0, z));
}

function attachBatch(parent, name, batch) {
  const object = batch.mesh(parent);
  if (object) {
    object.name = name;
    object.frustumCulled = false;
  }
  return object;
}

function addRailPost(batch, x, y, z, height, paint = 0x99a7b2) {
  batch.add(x, y + height * .5, z, .26, height, .26, paint);
}

function addBeam(batch, a, b, width, depth, paint) {
  batch.span(a, b, width, depth, paint);
}

function createWheelToothGeometry() {
  // Dramatic forward-raked sharp excavator digging spike (2.95m long!)
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute([
    0, -.76, -.36, 0, .76, -.36, 2.95, .62, -.08,
    0, -.76, .36, 2.95, .62, .08, 0, .76, .36,
    0, -.76, -.36, 2.95, .62, -.08, 2.95, .62, .08,
    0, -.76, -.36, 2.95, .62, .08, 0, -.76, .36,
    0, .76, -.36, 0, .76, .36, 2.95, .62, .08,
    0, .76, -.36, 2.95, .62, .08, 2.95, .62, -.08,
  ], 3));
  geometry.computeVertexNormals();
  return geometry;
}

export function buildArmoredBucketWheel(parent, options = {}) {
  const {
    name = 'megaWheel',
    radius = wheelRadius,
    width = wheelWidth,
    bucketCount = 18,
    seed = 101,
    materials,
    toothGeometry = createWheelToothGeometry(),
  } = options;
  const wheel = new THREE.Group();
  wheel.name = name;
  wheel.frustumCulled = false;
  parent.add(wheel);

  const webRadius = radius * .82;
  const webThickness = width * .66;
  const webDrum = addCylinder(wheel, `${name} armored drum web`, materials.wheelWeb,
    webRadius, webRadius, webThickness, v(0, 0, 0), 56);
  webDrum.rotation.x = Math.PI / 2;

  const rimBand = addCylinder(wheel, `${name} armored rim shroud`, materials.dark,
    radius * .855, radius * .855, width * .84, v(0, 0, 0), 56);
  rimBand.rotation.x = Math.PI / 2;

  const hubRadius = radius * .26;
  const hubDrum = addCylinder(wheel, `${name} central drive hub`, materials.rim,
    hubRadius, hubRadius, width * 1.18, v(0, 0, 0), 36);
  hubDrum.rotation.x = Math.PI / 2;

  for (const side of [-1, 1]) {
    const faceZ = side * (webThickness * .5 + .22);
    const rimZ = side * (width * .41);
    addWheelRing(wheel, `${name} outer armored flange ${side < 0 ? 'near' : 'far'}`,
      materials.rim, radius * .85, .68, rimZ, 72);
    addWheelRing(wheel, `${name} mid stiffener ring ${side < 0 ? 'near' : 'far'}`,
      materials.rib, radius * .58, .44, faceZ, 64);
    addWheelRing(wheel, `${name} hub collar ring ${side < 0 ? 'near' : 'far'}`,
      materials.rib, hubRadius * 1.16, .48, side * (width * .52), 48);
  }

  const stiffeners = new Pieces('box', materials.rib);
  const plates = new Pieces('box', materials.wheelWeb);
  const bolts = new Pieces(boltGeometry, materials.bolt);
  for (let i = 0; i < 16; i++) {
    const angle = i * TAU / 16;
    const cos = Math.cos(angle), sin = Math.sin(angle);
    for (const side of [-1, 1]) {
      const faceZ = side * (webThickness * .5 + .28);
      const a = v(hubRadius * 1.04 * cos, hubRadius * 1.04 * sin, faceZ);
      const b = v((webRadius - .4) * cos, (webRadius - .4) * sin, faceZ);
      addBeam(stiffeners, a, b, i % 2 ? .95 : 1.32, .56, i % 4 ? 0x5c6e7e : 0x8798a6);
      const panelR = radius * .54;
      const panelAngle = angle + TAU / 32;
      plates.add(panelR * Math.cos(panelAngle), panelR * Math.sin(panelAngle),
        side * (webThickness * .5 + .10), radius * .24, radius * .17, .24,
        i % 3 ? 0x324252 : 0x425363, 0, 0, panelAngle);
      for (const br of [radius * .40, radius * .66, radius * .80]) {
        bolts.add(br * cos, br * sin, side * (webThickness * .5 + .50), 1.0, 1.0, 1.0, 0xb2bec7);
      }
    }
  }
  attachBatch(wheel, `${name} radial armored ribs`, stiffeners);
  attachBatch(wheel, `${name} bolted hull plates`, plates);
  attachBatch(wheel, `${name} armored face bolts`, bolts);

  // 18 large aggressively swept curved/sawtooth digging scoops with crisp open inter-bucket sky notches!
  for (let i = 0; i < bucketCount; i++) {
    const angle = i * TAU / bucketCount;
    const bucketBaseR = radius * .835;
    const bucket = new THREE.Group();
    bucket.name = `${name} bucket ${String(i + 1).padStart(2, '0')}`;
    bucket.position.set(bucketBaseR * Math.cos(angle), bucketBaseR * Math.sin(angle), 0);
    bucket.rotation.z = angle;
    bucket.frustumCulled = false;
    wheel.add(bucket);
    const bw = width * .88;
    const scoop = new THREE.Group();
    scoop.rotation.z = .30;
    scoop.frustumCulled = false;
    bucket.add(scoop);
    addBox(scoop, `${bucket.name} root gusset`, materials.dark, v(.75, -.25, 0), [1.75, 1.55, bw * .86]);
    addBox(scoop, `${bucket.name} curved scoop floor`, materials.bucket, v(2.25, .65, 0), [3.85, .68, bw]);
    addBox(scoop, `${bucket.name} sharp cutting lip`, materials.rim, v(3.95, 1.25, 0), [.75, 1.65, bw * .98]);
    for (const side of [-1, 1]) {
      addBox(scoop, `${bucket.name} tapered cheek ${side < 0 ? 'near' : 'far'}`,
        materials.bucket, v(2.05, .28, side * (bw * .45)), [3.45, 1.45, .42]);
    }
    for (const toothSide of [-1, 0, 1]) {
      const tooth = addMesh(scoop, `${bucket.name} saw tooth ${toothSide + 2}`,
        toothGeometry, materials.tooth, v(3.35, 1.25, toothSide * (bw * .32)));
      tooth.frustumCulled = false;
    }
  }

  // Dense crisp frosted-white snow flecks & ice-crust patches on both wheel faces and scoop edges!
  const rand = random(seed);
  const snow = new Pieces('box', materials.wheelSnow);
  for (let i = 0; i < 190; i++) {
    const side = i % 2 ? 1 : -1;
    const angle = rand() * TAU;
    const r = radius * (.18 + .78 * Math.sqrt(rand()));
    const isRim = r > webRadius * .92;
    const z = side * (isRim ? width * .46 : webThickness * .5 + .38 + rand() * .16);
    const sx = .45 + rand() * 1.65;
    const sy = .22 + rand() * .82;
    snow.add(r * Math.cos(angle), r * Math.sin(angle), z, sx, sy, .22,
      i % 3 === 0 ? 0xf5fafd : 0xdde8ee, 0, 0, angle + (rand() - .5) * .7);
  }
  for (let i = 0; i < bucketCount; i++) {
    const angle = i * TAU / bucketCount;
    const r = radius * .97;
    for (const side of [-1, 1]) {
      snow.add(r * Math.cos(angle + .04), r * Math.sin(angle + .04), side * width * .44,
        1.65, .52, .45, 0xedf4f8, 0, 0, angle + .30);
    }
  }
  attachBatch(wheel, `${name} snow flecks`, snow);
  return wheel;
}

function buildPedestal(group, materials) {
  // Smooth outward-flaring conical foundation caisson embedded deep into the 38m-wide rocky plateau (ZERO overhanging blocks!)
  addCylinder(group, 'megaPedestal deep foundation caisson', materials.dark,
    27.6, 44.0, 34.0, v(0, -16.2, 0), 72);
  addCylinder(group, 'megaPedestal snow-packed base berm', materials.snow,
    29.0, 38.5, 4.5, v(0, -1.5, 0), 72);
  addCylinder(group, 'megaPedestal lower slewing drum', materials.rim,
    27.2, 28.6, 4.6, v(0, 3.2, 0), 64);
  addCylinder(group, 'megaPedestal mid bearing tier', materials.hull,
    24.6, 26.2, 4.4, v(0, 7.2, 0), 64);
  addCylinder(group, 'megaPedestal upper machinery deck', materials.rim,
    22.2, 23.8, 3.4, v(0, 10.6, 0), 64);

  const galleries = [[1.5, 32.1], [5.65, 30.5], [9.55, 27.1]];
  for (const [level, radius] of galleries) {
    const inner = radius - 4.0;
    const deck = addMesh(group, `megaPedestal open gallery deck ${level}`,
      new THREE.RingGeometry(inner, radius, 80), materials.deck, v(0, level, 0));
    deck.rotation.x = -Math.PI / 2;
    // Heavy bright frost/snow blanket wrapping across each gallery ring!
    const snowRing = addMesh(group, `megaPedestal gallery snow crust ${level}`,
      new THREE.RingGeometry(inner + .15, radius - .15, 80), materials.snow, v(0, level + .14, 0));
    snowRing.rotation.x = -Math.PI / 2;
    addRing(group, `megaPedestal gallery outer guardrail ${level}`,
      materials.rail, radius, .26, level + 1.45, 96);
    addRing(group, `megaPedestal gallery mid rail ${level}`,
      materials.rail, radius, .15, level + .75, 96);
    addRing(group, `megaPedestal gallery inner guardrail ${level}`,
      materials.rail, inner, .18, level + 1.25, 80);
    const rails = new Pieces('box', materials.rail);
    const snowDrifts = new Pieces('box', materials.snow);
    for (let i = 0; i < 56; i++) {
      const angle = i * TAU / 56;
      addRailPost(rails, radius * Math.cos(angle), level, radius * Math.sin(angle), 1.45,
        i % 3 ? 0x99a8b2 : 0xcbd5dc);
      if (i % 2 === 0) {
        const sr = radius - 1.1;
        snowDrifts.add(sr * Math.cos(angle), level + .32, sr * Math.sin(angle),
          2.6, .42, 1.85, 0xebf2f6, 0, -angle);
      }
    }
    attachBatch(group, `megaPedestal gallery stanchions ${level}`, rails);
    attachBatch(group, `megaPedestal gallery snow drifts ${level}`, snowDrifts);
  }

  const ribs = new Pieces('box', materials.rib);
  const braces = new Pieces('box', materials.hull);
  for (let i = 0; i < 36; i++) {
    const angle = i * TAU / 36;
    const outer = v(28.0 * Math.cos(angle), 1.0, 28.0 * Math.sin(angle));
    const inner = v(19.0 * Math.cos(angle), 10.2, 19.0 * Math.sin(angle));
    addBeam(ribs, outer, inner, .86, 1.12, i % 3 ? 0x6f8190 : 0x99a7b0);
    const braceA = v(26.2 * Math.cos(angle), 1.4, 26.2 * Math.sin(angle));
    const braceB = v(22.4 * Math.cos(angle + .11), 9.4, 22.4 * Math.sin(angle + .11));
    addBeam(braces, braceA, braceB, .56, .74, 0x4b5c6b);
  }
  attachBatch(group, 'megaPedestal radial ribs', ribs);
  attachBatch(group, 'megaPedestal radial braces', braces);

  const lamps = new Pieces('box', materials.lamp);
  for (const [i, [level, radius]] of galleries.entries()) {
    const count = 48 - 8 * i;
    for (let i = 0; i < count; i++) {
      const angle = i * TAU / count;
      lamps.add((radius - .3) * Math.cos(angle), level + .8, (radius - .3) * Math.sin(angle),
        .78, .44, .36, i % 3 ? 0xffce72 : 0xffb34e);
    }
  }
  attachBatch(group, 'megaPedestal amber perimeter work lights', lamps);
}

function buildTurntableToe(pedestal, ground, materials) {
  const { x, z } = turntableSurvey;
  const { bearing, halfArc, radius, deckY } = turntableToe;
  const toe = new THREE.Group();
  toe.name = 'stage2TurntableLowerApron';
  pedestal.add(toe);
  const position = (angle, distance, y) => v(x + distance * Math.cos(angle), y, z + distance * Math.sin(angle));
  const local = world => pedestal.worldToLocal(world);
  const radial = [turntableApronProfile[0]];
  for (let i = 1; i < turntableApronProfile.length; i++) {
    const [inner, y0] = turntableApronProfile[i - 1], [outer, y1] = turntableApronProfile[i];
    const steps = Math.ceil((outer - inner) / 1.1);
    for (let j = 1; j <= steps; j++) {
      radial.push([THREE.MathUtils.lerp(inner, outer, j / steps), THREE.MathUtils.lerp(y0, y1, j / steps)]);
    }
  }
  const rows = [];
  const segments = 12;
  const lights = new Pieces('box', materials.lamp);
  for (let i = 0; i <= segments; i++) {
    const angle = bearing + halfArc * (2 * i / segments - 1);
    // A solid, benched approach joins the restored outer gallery to the lower lip.
    const surface = radial.map(([r, y]) => position(angle, r, y));
    const feet = surface.map(point => local(point.clone().setY(Math.min(point.y - 2.1,
      ground(point.x, point.z) - 1.25))));
    rows.push([...surface.map(local), ...feet.reverse()]);
    if (i % 3 === 0) {
      const lamp = local(position(angle, radius, deckY + 1.04));
      lights.add(lamp.x, lamp.y, lamp.z, .78, .42, .45, 0xffce72);
      if (i === segments / 2) addLandmark(toe, 'stage2TurntableRim', lamp);
    }
  }
  const sides = rows[0].length;
  const vertices = [], indices = [];
  for (const row of rows) for (const point of row) vertices.push(...point);
  for (let row = 0; row < segments; row++) for (let edge = 0; edge < sides; edge++) {
    const a = row * sides + edge, b = row * sides + (edge + 1) % sides;
    indices.push(a, b, a + sides, b, b + sides, a + sides);
  }
  const profile = radial.length;
  const end = segments * sides;
  for (let i = 1; i < profile; i++) {
    const a = i - 1, b = i, c = sides - 1 - i, d = sides - i;
    indices.push(a, c, b, a, d, c, end + a, end + b, end + c, end + a, end + c, end + d);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  addMesh(toe, 'stage2TurntableFoundationLedge', geometry, materials.hull);
  toe.userData.terrainSections = rows.map(row => row.map(point => point.toArray()));
  attachBatch(toe, 'stage2TurntableLowerApronLights', lights);
}

function buildSlewingTurret(group, materials) {
  // Wide, low-slung heavy slewing turret (radius 18.8 -> 15.8m, height 13.6m: ZERO skinny vertical pipe!)
  addCylinder(group, 'megaSuperstructure wide slewing turret', materials.bellyHull,
    15.8, 18.8, 13.6, v(0, 18.2, 0), 48);
  for (const [y, r] of [[12.8, 19.4], [17.0, 17.9], [21.8, 16.6]]) {
    addCylinder(group, `megaSuperstructure turret bearing ring ${y}`, materials.bellyFlange,
      r, r, 1.15, v(0, y, 0), 48);
  }
  const turretGussets = new Pieces('box', materials.bellyRib);
  const turretLights = new Pieces('box', materials.serviceLamp);
  for (let i = 0; i < 24; i++) {
    const angle = i * TAU / 24;
    const low = v(21.0 * Math.cos(angle), 11.4, 21.0 * Math.sin(angle));
    const high = v(15.6 * Math.cos(angle), 23.8, 15.6 * Math.sin(angle));
    addBeam(turretGussets, low, high, 1.18, 1.48, i % 3 ? 0x7b8e9e : 0x9aaab6);
    if (i % 2 === 0) {
      turretLights.add(18.1 * Math.cos(angle), 15.8, 18.1 * Math.sin(angle), 1.0, .44, .44, 0xffc668);
    }
  }
  attachBatch(group, 'megaSuperstructure turret gusset ribs', turretGussets);
  attachBatch(group, 'megaSuperstructure turret work lights', turretLights);

  addCylinder(group, 'megaSuperstructure upright turret extension', materials.bellyHull,
    13.8, 15.4, hullFloor - 22, v(0, (hullFloor + 24) * .5, 0), 48);
}

function armoredSlab(group, plan, elevation, thickness, edgeWidth, materials, name, stiffeners) {
  const verts = [];
  const triangle = (a, b, c) => verts.push(...a.toArray(), ...b.toArray(), ...c.toArray());
  const lower = plan.map(([x, z]) => v(x, elevation, z));
  const upper = lower.map(point => point.clone().add(v(0, thickness, 0)));
  for (let i = 1; i < plan.length - 1; i++) {
    triangle(lower[0], lower[i], lower[i + 1]);
    triangle(upper[0], upper[i + 1], upper[i]);
  }
  for (let i = 0; i < plan.length; i++) {
    const j = (i + 1) % plan.length;
    triangle(lower[i], upper[i], upper[j]);
    triangle(lower[i], upper[j], lower[j]);
    addBeam(stiffeners, lower[i], lower[j], edgeWidth, edgeWidth, 0x778b9a);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  geometry.computeVertexNormals();
  addMesh(group, name, geometry, materials.bellyHull);
}

function buildSuperstructure(group, materials) {
  // Level cutter deck with a separate lower fly-by lip hung from the outboard
  // frame. The diagonal edge is drawn in plan and has a constant elevation.
  const stiffeners = new Pieces('box', materials.bellyFlange);
  armoredSlab(group, [[-68,-122],[-5,-122],[21,-79],[27,-28],[23,19],[-13,21],[-55,-28],[-74,-67]],
    hullFloor, 7.6, 1.85, materials, 'megaSuperstructure continuous armored box hull', stiffeners);
  const lip = new THREE.Group();
  lip.name = 'stage2OverhangLip';
  group.add(lip);
  const lipCorner = [-58, -44];
  const lipFloor = 18.15, lipThickness = 1.9;
  const lipFrame = new Pieces('box', materials.bellyFlange);
  armoredSlab(lip, [lipCorner,[-4,-52],[28,-50],[31,-30],[2,-26],[-39,-35]],
    lipFloor, lipThickness, .85, materials, 'stage2OverhangLipShell', lipFrame);
  attachBatch(lip, 'stage2OverhangLipEdgeFrame', lipFrame);
  addLandmark(lip, 'stage2OverhangCorner', v(lipCorner[0], lipFloor, lipCorner[1]));
  const braces = new Pieces('box', materials.bellyRib);
  for (const x of [-11, 4, 19]) {
    addBeam(braces, v(x, lipFloor + lipThickness, -38), v(x, hullFloor + .6, -38), 2.2, 2.4, 0x7c8c98);
    addBeam(braces, v(x - 15, lipFloor + lipThickness, -38), v(x, 32, -38), 1.27, 1.53, 0x637787);
  }
  attachBatch(lip, 'megaSuperstructure outboard lip hangers', braces);

  // Prominent high-contrast frosted metallic parallel longitudinal keel girders + transverse belly ribs!
  const keel = new Pieces('box', materials.bellyRib);
  const bolt = new Pieces(boltGeometry, materials.bolt);
  for (let laneIdx = 0; laneIdx < 9; laneIdx++) {
    const lane = laneIdx / 8;
    const x0 = -54 + lane * 48, z0 = -114 - lane * 6;
    const x1 = -16 + lane * 38, z1 = 12 - lane * 8;
    const a = v(x0, hullFloor - .55, z0);
    const b = v(x1, hullFloor - .55, z1);
    addBeam(keel, a, b, laneIdx % 2 === 0 ? 1.25 : .82, laneIdx % 2 === 0 ? 1.65 : 1.15,
      laneIdx % 2 === 0 ? 0x99aab6 : 0x6f8392);
    for (let i = 1; i < 18; i++) {
      const p = a.clone().lerp(b, i / 18);
      bolt.add(p.x, p.y - .84, p.z, 1.05, 1.05, 1.05, 0xc4cfd6);
    }
  }
  for (let row = 0; row < 11; row++) {
    const z = -112 + row * 11.8;
    const xLeft = THREE.MathUtils.lerp(-54, -22, row / 10);
    const xRight = THREE.MathUtils.lerp(-10, 22, row / 10);
    const a = v(xLeft, hullFloor - .40, z);
    const b = v(xRight, hullFloor - .40, z);
    addBeam(stiffeners, a, b, .84, 1.22, row % 2 ? 0x8093a2 : 0xa5b4bf);
  }
  for (const x of [-67, -61, -55]) {
    const a = v(x + 6, hullFloor - .5, -101);
    const b = v(x, hullFloor - .5, -64);
    addBeam(keel, a, b, 1.10, 1.30, 0x8195a4);
  }
  const lamps = new Pieces('box', materials.serviceLamp);
  const pipes = new Pieces('cylinder', materials.bellyFlange);
  for (const [x, z] of [[-24, -108], [-32, -88], [-14, -68], [4, -44], [10, -18]]) {
    const y = hullFloor;
    stiffeners.add(x, y - .30, z, 2.7, .66, 1.1, 0x8a9aa6);
    lamps.add(x, y - .68, z, 2.0, .16, .58, 0xffce72);
  }
  for (const d of [-3.4, -1.2, 1.2, 3.4]) {
    const a = v(-34 + d, hullFloor - .68, -104);
    const b = v(2 + d, hullFloor - .68, -18);
    addBeam(pipes, a, b, .42, .42, 0x9fb0bc);
  }
  attachBatch(group, 'megaSuperstructure edge and transverse steel frame', stiffeners);
  attachBatch(group, 'megaSuperstructure underside longitudinal keels', keel);
  attachBatch(group, 'megaSuperstructure hull bolts', bolt);
  attachBatch(group, 'megaSuperstructure recessed service lamps', lamps);
  attachBatch(group, 'megaSuperstructure hydraulic feeds', pipes);
}

function buildOpenTruss(group, materials) {
  const frame = z => [v(-34, 31.5, z), v(10, 31.5, z), v(-34, 20.5, z), v(10, 20.5, z)];
  const near = frame(-94), far = frame(-68);
  const chords = new Pieces('box', materials.truss);
  const webs = new Pieces('box', materials.truss);
  const joints = new Pieces('box', materials.bellyHull);
  const handrails = new Pieces('box', materials.rail);
  const galleryPipes = new Pieces('cylinder', materials.pipe);
  for (const [frame, panels, chordSize, webSize] of [[near, 4, .56, .16], [far, 6, .84, .24]]) {
    addBeam(chords, frame[0], frame[1], chordSize, chordSize + .18, 0x99a8b2);
    addBeam(chords, frame[2], frame[3], chordSize + .06, chordSize + .18, 0x8293a0);
    addBeam(chords, frame[0], frame[2], chordSize, chordSize + .14, 0x8a9aa6);
    addBeam(chords, frame[1], frame[3], chordSize + .06, chordSize + .15, 0x768895);
    const railOffset = v(0, 1.18, 0);
    addBeam(handrails, frame[2].clone().add(railOffset), frame[3].clone().add(railOffset), .11, .11, 0xa8b5bd);
    for (let i = 0; i <= panels; i++) {
      const u = i / panels;
      const top = frame[0].clone().lerp(frame[1], u);
      const bottom = frame[2].clone().lerp(frame[3], u);
      addBeam(webs, top, bottom, webSize, webSize + .06, i % 3 ? 0x768794 : 0x586876);
      if (i < panels) {
        const nextTop = frame[0].clone().lerp(frame[1], (i + 1) / panels);
        const nextBottom = frame[2].clone().lerp(frame[3], (i + 1) / panels);
        addBeam(webs, i % 2 ? top : bottom, i % 2 ? nextBottom : nextTop,
          webSize + .05, webSize + .09, i % 3 ? 0x60717f : 0x8898a2);
      }
    }
  }
  for (let i = 0; i <= 3; i++) {
    const u = i / 3;
    addBeam(joints, near[0].clone().lerp(near[1], u),
      far[0].clone().lerp(far[1], u), .42, .52, 0x6a7a87);
    addBeam(joints, near[2].clone().lerp(near[3], u),
      far[2].clone().lerp(far[3], u), .42, .52, 0x52616f);
  }
  for (const side of [0, 1]) {
    addBeam(joints, near[side], far[side + 2], .34, .40, 0x586875);
  }
  const pipeOffset = v(0, -.12, .32);
  addBeam(galleryPipes, far[2].clone().add(pipeOffset), far[3].clone().add(pipeOffset), .20, .20, 0x8c9ca5);
  attachBatch(group, 'megaTrussBay heavy outer chords', chords);
  attachBatch(group, 'megaTrussBay open diagonal lattice', webs);
  attachBatch(group, 'megaTrussBay depth ties', joints);
  attachBatch(group, 'megaTrussBay gallery handrails', handrails);
  attachBatch(group, 'megaTrussBay under-gallery hydraulic pipes', galleryPipes);
  return { near, far };
}

function buildRightTie(root, group, frame, ground, materials) {
  const startLocal = v(13, 31.5, -64);
  const footWorld = root.localToWorld(v(19, 0, -66));
  footWorld.y = ground(footWorld.x, footWorld.z) - 2;
  const endLocal = root.worldToLocal(footWorld);
  const brace = new Pieces('box', materials.bellyHull);
  addBeam(brace, startLocal, endLocal, 2.2, 2.45, 0x3b4b59);
  const parallel = new Pieces('box', materials.bellyRib);
  const delta = endLocal.clone().sub(startLocal);
  const normal = v(0, 0, 1).cross(delta).normalize();
  const topOffset = startLocal.clone().addScaledVector(normal, 2.6);
  const bottomOffset = endLocal.clone().addScaledVector(normal, 2.6);
  addBeam(parallel, startLocal, topOffset, .74, .84, 0x7c8c97);
  addBeam(parallel, endLocal, bottomOffset, .74, .84, 0x6b7b86);
  addBeam(parallel, topOffset, bottomOffset, 1.12, 1.12, 0x60707c);
  addBeam(parallel, frame.far[3], startLocal, 1.18, 1.24, 0x697a87);
  // Secondary tie anchoring solidly into pedestal's right collar
  const pedTie = startLocal.clone().lerp(endLocal, .35);
  addBeam(parallel, pedTie, v(25, 4, -8), 1.15, 1.22, 0x5c6e7b);
  attachBatch(group, 'megaRightTieBrace main box chord', brace);
  attachBatch(group, 'megaRightTieBrace stiffeners', parallel);
}

function buildCutterCarriage(group, wheelCenters, ground, root, materials) {
  const hangers = new Pieces('box', materials.bellyHull);
  const ties = new Pieces('box', materials.bellyRib);
  const shaft = new Pieces('cylinder', materials.dark);
  const firstHub = wheelCenters[0];
  const lastHub = wheelCenters[wheelCenters.length - 1];

  // Each cutter drives independently. The span passes over the gap which the
  // foundation tie braces cross farther inboard, beyond the wheel bearings.
  const crownA = v(firstHub.x - 7, hullFloor, firstHub.z + 4);
  const crownB = v(lastHub.x + 13, hullFloor, lastHub.z + 4);
  addBeam(hangers, crownA, crownB, 2.8, 3.4, 0x506170);
  addBeam(ties, crownA.clone().add(v(0, 2.2, 0)), crownB.clone().add(v(0, 2.2, 0)), 1.35, 1.55, 0x7d8f9c);

  const hullAnchorA = v(-48, hullFloor + 2.2, -96);
  const hullAnchorB = v(-54, hullFloor + 2.2, -114);
  addBeam(hangers, hullAnchorA, crownA, 2.4, 2.8, 0x526372);
  addBeam(hangers, hullAnchorB, crownA.clone().lerp(crownB, .5), 2.2, 2.6, 0x576878);
  addBeam(ties, v(-42, hullFloor + 2.1, -103), crownA, 1.15, 1.25, 0x7a8b96);
  const secondCrown = crownB.clone().lerp(crownA, .22);
  addBeam(hangers, v(19, hullFloor + 3.2, -66), crownB, 2.05, 2.25, 0x657482);
  addBeam(ties, v(14, hullFloor + 2.2, -72), secondCrown, 1.48, 1.54, 0x718390);

  const mastX = firstHub.x - 11, mastZ = firstHub.z + 16;
  const mastFloor = root.localToWorld(v(mastX, 0, mastZ));
  mastFloor.y = ground(mastFloor.x, mastFloor.z);
  const y0 = root.worldToLocal(mastFloor).y - 2, y1 = hullFloor + 2;
  for (const side of [-1, 1]) {
    const x = mastX + side * 4;
    for (const dx of [-1.3, 1.3]) for (const dz of [-1.65, 1.65]) {
      addBeam(hangers, v(x + dx, y0, mastZ + dz), v(x + dx, y1, mastZ + dz), .68, .78, 0x526677);
    }
    const levels = 11;
    for (let i = 0; i < levels; i++) {
      const a = THREE.MathUtils.lerp(y0, y1, i / levels);
      const b = THREE.MathUtils.lerp(y0, y1, (i + 1) / levels);
      for (const dz of [-1.65, 1.65]) {
        addBeam(ties, v(x - 1.3, a, mastZ + dz), v(x + 1.3, a, mastZ + dz), .29, .34, 0x80919d);
        addBeam(ties, v(x - 1.3, i % 2 ? a : b, mastZ + dz),
          v(x + 1.3, i % 2 ? b : a, mastZ + dz), .31, .33, 0x7a8c99);
      }
    }
    addBeam(hangers, v(x, y1 - 3, mastZ), crownA.clone().add(v(side * 2, 0, 2)), .55, .55, 0x708391);
  }
  for (const y of [y0 + 12, y0 + 26, y1 - 2]) {
    addBeam(ties, v(mastX - 4, y, mastZ), v(mastX + 4, y, mastZ), .92, 1.06, 0x82949f);
  }
  addBox(group, 'cutter gantry red beacon', emissive(0xff3822, 4.2),
    v(mastX, y1 + .4, mastZ), [1.2, .8, 1.2]);

  addBeam(shaft, crownA.clone().add(v(0, 2.7, 5)), crownB.clone().add(v(0, 2.7, 5)),
    1.5, 1.5, 0x566571);
  return [
    attachBatch(group, 'megaTripleWheels overhead cable carrier', shaft),
    attachBatch(group, 'megaTripleWheels cutter boom and gantry chords', hangers),
    attachBatch(group, 'megaTripleWheels carriage and gantry cross ties', ties),
  ];
}

function buildCutterBearings(carriage, hub, spec, materials) {
  const hangers = new Pieces('box', materials.bellyHull);
  const crown = hub.clone().setY(hullFloor);
  for (const side of [-1, 1]) {
    const offset = side * (spec.width * .5 + 1.45);
    const bearing = hub.clone().addScaledVector(axleLocalDir, offset);
    const top = crown.clone().addScaledVector(axleLocalDir, offset);
    addBeam(hangers, bearing, top, 1.25, 1.55, 0x566877);
    const collar = addCylinder(carriage, `megaWheel ${spec.name} bearing collar ${side < 0 ? 'near' : 'far'}`,
      materials.bolt, 2.65, 2.65, 1.25, bearing, 24);
    collar.quaternion.setFromUnitVectors(up, axleLocalDir);
  }
  if (spec.name === 'L') {
    addBox(carriage, 'cutter L red hub beacon', emissive(0xff3a26, 3.6),
      hub.clone().add(v(0, 1.3, 0)).addScaledVector(axleLocalDir, -4.75), [.55, .45, .55]);
  }
  return attachBatch(carriage, `megaWheel ${spec.name} bearing hangers`, hangers);
}

function wheelEnvelope(wheel) {
  const point = v(0, 0, 0), transform = new THREE.Matrix4(), instance = new THREE.Matrix4();
  const inverse = wheel.matrixWorld.clone().invert();
  let radiusSquared = 0, halfWidth = 0;
  wheel.traverse(object => {
    if (!object.isMesh) return;
    const position = object.geometry.attributes.position;
    const count = object.isInstancedMesh ? object.count : 1;
    for (let i = 0; i < count; i++) {
      transform.multiplyMatrices(inverse, object.matrixWorld);
      if (object.isInstancedMesh) {
        object.getMatrixAt(i, instance);
        transform.multiply(instance);
      }
      for (let j = 0; j < position.count; j++) {
        point.fromBufferAttribute(position, j).applyMatrix4(transform);
        radiusSquared = Math.max(radiusSquared, point.x ** 2 + point.y ** 2);
        halfWidth = Math.max(halfWidth, Math.abs(point.z));
      }
    }
  });
  return { radius: Math.sqrt(radiusSquared), halfWidth };
}

export function buildMegaExcavator(parent, ground) {
  const baseElevation = ground(centerX, centerZ);
  const group = new THREE.Group();
  group.name = 'stage2MegaExcavator';
  group.position.set(centerX, baseElevation, centerZ);
  group.rotation.y = machineYaw;
  group.scale.z = -1;
  group.frustumCulled = false;
  parent.add(group);
  group.updateMatrixWorld(true);

  const materials = {
    dark: liftedSteel(0x3f4e5c, .60, .64, 0x18232e, .34),
    hull: liftedSteel(0x475766, .54, .64, 0x1c2834, .38),
    bellyHull: liftedSteel(0x465868, .50, .58, 0x243444, .54),
    bellyRib: liftedSteel(0x889ba9, .54, .50, 0x4b5f72, .68),
    bellyFlange: liftedSteel(0xb2c1cc, .56, .46, 0x5a6e80, .66),
    wheelWeb: liftedSteel(0x364656, .52, .64, 0x1e2c3a, .46),
    rim: liftedSteel(0x788894, .66, .52, 0x2c3a47, .40),
    rib: liftedSteel(0x6b7d8c, .62, .56, 0x2a3846, .42),
    truss: liftedSteel(0x8698a6, .50, .54, 0x334352, .48),
    rail: liftedSteel(0xa5b2ba, .48, .48, 0x455666, .45),
    bucket: liftedSteel(0x4d5c68, .66, .60, 0x202c38, .40),
    tooth: liftedSteel(0x9ca4a4, .72, .46, 0x3d4952, .42),
    deck: liftedSteel(0x677784, .56, .64, 0x2b3946, .38),
    pipe: liftedSteel(0x83939f, .62, .46, 0x364655, .44),
    snow: liftedSteel(0xf0f6fa, .10, .82, 0x627688, .46),
    wheelSnow: liftedSteel(0xf4f9fc, .08, .80, 0x8298ab, .72),
    bolt: liftedSteel(0xb4bfc6, .64, .42, 0x455462, .46),
    lamp: emissive(0xffce72, 4.4),
    serviceLamp: emissive(0xffc36b, 3.0),
  };

  const pedestal = new THREE.Group();
  pedestal.name = 'megaPedestal';
  const { x: turntableX, z: turntableZ, heading } = turntableSurvey;
  pedestal.position.set(turntableX, ground(turntableX, turntableZ), turntableZ);
  pedestal.rotation.y = heading;
  pedestal.scale.z = -1;
  pedestal.frustumCulled = false;
  parent.add(pedestal);
  buildPedestal(pedestal, materials);
  buildTurntableToe(pedestal, ground, materials);
  const turret = new THREE.Group();
  turret.name = 'megaSlewingTurret';
  pedestal.add(turret);
  buildSlewingTurret(turret, materials);
  const turntableCenter = new THREE.Object3D();
  turntableCenter.name = 'stage2TurntableCenter';
  turntableCenter.position.y = 6.2;
  pedestal.add(turntableCenter);

  const driveHousing = new THREE.Group();
  driveHousing.name = 'megaDriveHousing';
  driveHousing.position.set(-12.5, 6.2, -21.5);
  driveHousing.frustumCulled = false;
  pedestal.add(driveHousing);
  addBox(driveHousing, 'megaDriveHousing grounded sub-plinth', materials.dark,
    v(0, -10.5, 0), [14.2, 16.0, 12.6], -.18);
  addBox(driveHousing, 'megaDriveHousing armored transfer case', materials.bellyHull,
    v(0, 0, 0), [13.5, 11.4, 11.6], -.18);
  addBox(driveHousing, 'megaDriveHousing bolted roof plate', materials.bellyFlange,
    v(0, 5.85, 0), [14.1, .65, 11.6], -.18);
  // Thick bright snow cap + overhanging frost eaves + side snow streaks (clearly visible 14.50s-15.45s!)
  addBox(driveHousing, 'megaDriveHousing thick snow cap', materials.snow,
    v(-.2, 6.55, -.1), [13.8, .92, 11.2], -.18);
  addBox(driveHousing, 'megaDriveHousing snow crown drift', materials.wheelSnow,
    v(-.4, 7.12, -.2), [11.6, .48, 8.8], -.18);
  addBox(driveHousing, 'megaDriveHousing front snow ledge', materials.snow,
    v(0, 2.2, 5.85), [13.0, .42, .65], -.18);
  const gearboxDetails = new Pieces('box', materials.bellyRib);
  for (let i = -2; i <= 2; i++) {
    gearboxDetails.add(i * 2.35, .1, 5.75, .86, 7.6, .48, i % 2 ? 0x768897 : 0x9eacb6);
  }
  attachBatch(driveHousing, 'megaDriveHousing cooling ribs', gearboxDetails);

  const superstructure = new THREE.Group();
  superstructure.name = 'megaSuperstructure';
  superstructure.frustumCulled = false;
  group.add(superstructure);
  buildSuperstructure(superstructure, materials);

  const trussBay = new THREE.Group();
  trussBay.name = 'megaTrussBay';
  trussBay.frustumCulled = false;
  group.add(trussBay);
  const trussFrame = buildOpenTruss(trussBay, materials);
  const trussLink = new Pieces('box', materials.bellyHull);
  for (const j of [0, 1]) {
    const b = trussFrame.far[j];
    const a = v(-36 + j * 26, hullFloor + 1.5, -74);
    addBeam(trussLink, a, b, 1.15, 1.22, 0x7a8b98);
  }
  const links = attachBatch(group, 'megaTrussBay hull connectors', trussLink);

  const tieBrace = new THREE.Group();
  tieBrace.name = 'megaRightTieBrace';
  tieBrace.frustumCulled = false;
  group.add(tieBrace);
  buildRightTie(group, tieBrace, trussFrame, ground, materials);

  const wheelCarriage = new THREE.Group();
  wheelCarriage.name = 'megaTripleWheels';
  wheelCarriage.frustumCulled = false;
  group.add(wheelCarriage);

  const wheelCenters = cutterHeads.map(spec => v(spec.x, spec.hubY - baseElevation, spec.z));
  const supports = buildCutterCarriage(wheelCarriage, wheelCenters, ground, group, materials);
  const axleSleeves = new Pieces('cylinder', materials.dark);
  const centralHub = wheelCenters[1];
  const driveCrown = centralHub.clone().setY(hullFloor).addScaledVector(axleLocalDir, -4);
  // Staggered cutter heads have their own hub drives under the shared overhead boom.
  // Each sleeve terminates inside its bearing collars and leaves both wheel gaps open.
  for (const [i, center] of wheelCenters.entries()) {
    const halfSpan = cutterHeads[i].width * .5 + 2.08;
    axleSleeves.span(center.clone().addScaledVector(axleLocalDir, -halfSpan),
      center.clone().addScaledVector(axleLocalDir, halfSpan), 3.6, 3.6, 0x465664);
  }
  supports.push(attachBatch(wheelCarriage, 'megaTripleWheels independent hub drives', axleSleeves));
  const shoulders = new Pieces('box', materials.bellyHull);
  shoulders.span(v(-48, hullFloor + 2.2, -96), driveCrown, 2.4, 2.8, 0x526372);
  shoulders.span(v(-54, hullFloor + 2.2, -114),
    driveCrown.clone().addScaledVector(axleLocalDir, 25), 2.2, 2.6, 0x576878);
  supports.push(attachBatch(wheelCarriage, 'megaTripleWheels center drive backstays', shoulders));
  const crownTies = new Pieces('box', materials.bellyRib);
  crownTies.span(trussFrame.far[0], driveCrown, 1.15, 1.25, 0x7a8b96);
  const crownTie = attachBatch(wheelCarriage, 'megaTripleWheels center drive truss stay', crownTies);
  supports.push(crownTie);

  const toothGeometry = createWheelToothGeometry();
  const wheelAxisQuat = new THREE.Quaternion().setFromUnitVectors(v(0, 0, 1), axleLocalDir);
  const ochre = liftedSteel(0x925732, .60, .64, 0x61402c, .32);
  const scorchedTeeth = liftedSteel(0xa77a52, .70, .48, 0x6a5341, .39);
  const cuttingScoop = materials.bucket.clone();
  cuttingScoop.onBeforeCompile = materials.bucket.onBeforeCompile;
  const cuttingTeeth = materials.tooth.clone();
  cuttingTeeth.onBeforeCompile = materials.tooth.onBeforeCompile;
  const cutters = wheelCenters.map((center, idx) => {
    const spec = cutterHeads[idx];
    supports.push(buildCutterBearings(wheelCarriage, center, spec, materials));
    const pivot = new THREE.Group();
    pivot.name = `stage2Wheel${spec.name}`;
    pivot.position.copy(center);
    pivot.quaternion.copy(wheelAxisQuat);
    pivot.frustumCulled = false;
    wheelCarriage.add(pivot);
    const isMiddle = spec.name === 'M';
    const wheel = buildArmoredBucketWheel(pivot, {
      name: `megaWheel${spec.name}`,
      radius: spec.radius,
      width: spec.width,
      bucketCount: 18,
      seed: isMiddle ? 410 : 507 + idx * 97,
      materials: isMiddle ? { ...materials, bucket: cuttingScoop, tooth: cuttingTeeth } : materials,
      toothGeometry,
    });
    return { pivot, wheel };
  });

  group.updateMatrixWorld(true);
  for (const { pivot, wheel } of cutters) pivot.userData.clearance = wheelEnvelope(wheel);
  group.userData.anchor = { x: centerX, y: baseElevation, z: centerZ };
  group.userData.clearance = {
    hull: [...superstructure.children, turret],
    struts: [...tieBrace.children, ...trussBay.children, links, ...supports],
  };

  function seek(t) {
    for (const { wheel } of cutters) wheel.rotation.z = wheelSpeed * t;
    const weatheredSide = smooth(15.15, 15.54, t);
    cuttingScoop.color.copy(materials.bucket.color).lerp(ochre.color, weatheredSide);
    cuttingScoop.emissive.copy(materials.bucket.emissive).lerp(ochre.emissive, weatheredSide);
    cuttingTeeth.color.copy(materials.tooth.color).lerp(scorchedTeeth.color, weatheredSide);
    cuttingTeeth.emissive.copy(materials.tooth.emissive).lerp(scorchedTeeth.emissive, weatheredSide);
  }

  return { group, seek };
}
