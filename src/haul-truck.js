import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { Pieces, TAU, emissive, mesh, random, steel, v } from './core.js';

export const truckLength = [-12.62, 11.45];
export const truckWidth = 7.44;
export const truckHeight = 6.45;
export const truckLamp = v(-2.12, 3.02, 11.45);

const iron = 0x2a3036;
const edge = 0x9aa2a7;
const frostLip = 0xbac4ce;
const rubber = 0x262a31;

function loft(parent, sections, material, closed = false) {
  const positions = [];
  const count = sections[0].length;
  const face = (a, b, c) => { positions.push(...a, ...b, ...c); };
  for (let s = 1; s < sections.length; s++) {
    const a = sections[s - 1], b = sections[s];
    for (let j = 0; j < count - (closed ? 0 : 1); j++) {
      const k = (j + 1) % count;
      face(a[j], b[j], a[k]);
      face(a[k], b[j], b[k]);
    }
  }
  if (closed) {
    for (let j = 1; j < count - 1; j++) {
      const first = sections[0], last = sections.at(-1);
      face(first[0], first[j], first[j + 1]);
      face(last[0], last[j + 1], last[j]);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  mesh(parent, geometry, material);
}

function cargoBed(root, plates, bars, lights, options = {}) {
  const bedTone = options.wipeRail ? 0x765830 : (options.bgPlain ? 0x6b604e : 0x7e6a4c);
  const ribTone = options.wipeRail ? 0x8a683b : (options.bgPlain ? 0x786d5c : 0x937e5d);
  const lip = [
    [-12.55, -10.85, 3.24, 2.38, 6.08],
    [-11.35, -10.45, 3.52, 2.55, 6.24],
    [  0.95,   0.95, 3.52, 2.58, 6.28],
    [  2.05,   1.65, 3.36, 2.48, 6.38]
  ];
  const bedSections = lip.map(([z, foot, w, base, y]) => [
    [-w, y, z], [-w * .94, y - .28, z], [-base, 3.72, foot], [-base, 3.38, foot],
    [base, 3.38, foot], [base, 3.72, foot], [w * .94, y - .28, z], [w, y, z]
  ]);
  const tubMaterial = steel(bedTone, .36, .74);
  if (options.wipeRail) {
    tubMaterial.emissive.setHex(0x281c0d);
    tubMaterial.emissiveIntensity = 0.75;
  }
  tubMaterial.side = THREE.DoubleSide;
  loft(root, bedSections, tubMaterial);
  const endplates = steel(options.wipeRail ? 0x5c4424 : 0x564835, .40, .70);
  if (options.wipeRail) {
    endplates.emissive.setHex(0x22170a);
    endplates.emissiveIntensity = 0.65;
  }
  endplates.side = THREE.DoubleSide;
  for (const which of [0, lip.length - 1]) {
    const [z, foot, w, base, y] = lip[which];
    loft(root, [
      [[-w, y, z], [w, y, z], [base, 3.38, foot], [-base, 3.38, foot]],
      [[-w, y, z + .20], [w, y, z + .20], [base, 3.38, foot + .20], [-base, 3.38, foot + .20]]
    ], endplates, true);
    bars.span(v(-w, y, z), v(w, y, z), .24, .28, frostLip);
  }
  // Forward cantilevered protective canopy projecting cleanly over the articulation gap
  const canopy = [
    [1.85, 3.36, 6.34, 6.08],
    [3.15, 3.26, 6.46, 6.18],
    [4.45, 3.04, 6.22, 5.98]
  ].map(([z, w, top, bot]) => [[-w, top, z], [w, top, z], [w * .95, bot, z], [-w * .95, bot, z]]);
  loft(root, canopy, tubMaterial, true);
  for (const side of [-1, 1]) {
    bars.span(v(side * 3.36, 6.36, 1.85), v(side * 3.04, 6.24, 4.45), .24, .22, frostLip);
    for (let i = 1; i < lip.length; i++) {
      const [z0, f0, w0, b0, y0] = lip[i - 1], [z1, f1, w1, b1, y1] = lip[i];
      bars.span(v(side * w0, y0 + .06, z0), v(side * w1, y1 + .06, z1), .26, .28, frostLip);
      bars.span(v(side * b0, 3.36, f0), v(side * b1, 3.36, f1), .22, .24, 0x353738);
    }
    // 6 heavy vertical recessed exterior stiffening ribs
    for (let i = 0; i < 6; i++) {
      const z = -10.35 + i * 2.25;
      plates.add(side * 2.94, 4.78, z, .22, 1.85, 1.48, options.wipeRail ? 0x3b3123 : 0x3a3d3d, 0, 0, -side * .28);
      for (const u of [-1, 1]) {
        bars.span(v(side * 2.60, 3.55, z + u * .64), v(side * 3.48, 6.14, z + u * .78),
          .21, .24, i % 2 ? ribTone : 0x626058);
      }
      bars.add(side * 3.08, 4.86, z, .16, .14, 1.24, ribTone, 0, 0, -side * .29);
      bars.add(side * 2.96, 4.22, z, .19, .12, 1.28, 0x5d5e57, 0, 0, -side * .31);
      bars.add(side * 2.90, 2.84, z, .44, .30, 1.65, 0x414548);
      lights.add(side * 2.96, 2.94, z, .10, .09, .38, i % 3 === 0 ? 0xe0523a : 0xd89c5e);
    }
    if (options.wipeRail) {
      // Warm olive-ochre tall side hull + vivid red-orange lower reflective stripe (2.85-3.25s)
      plates.add(side * 3.42, 4.15, -2.5, .44, 4.6, 20.5, 0x74562e, 0, 0, -side * .08);
      for (let r = 0; r < 5; r++) {
        bars.add(side * 3.66, 4.35, -10.5 + r * 4.2, .22, 4.4, .58, 0x523c1f);
      }
      lights.add(side * 3.68, 2.02, -1.8, .28, .72, 21.5, 0xe83b1c);
      lights.add(side * 3.72, 1.72, -1.8, .22, .34, 21.5, 0xff5a28);
    }
    bars.span(v(side * 2.55, 2.92, -5.2), v(side * 3.02, 4.35, 1.65), .18, .22, 0x525149);
  }
  if (options.rearLadder) {
    // Dark muted brown-grey armored rear hull + ladder (preceding truck receding in mist — zero white blowout!)
    plates.add(0, 3.65, -12.62, 6.8, 3.85, .85, 0x1a1e24);
    plates.add(0, 1.95, -12.75, 6.6, .95, .75, 0x14181e);
    for (const dx of [-2.05, -1.05]) {
      bars.span(v(dx, 1.1, -12.95), v(dx, 6.15, -12.95), .14, .16, 0x3b444e);
    }
    for (let r = 0; r < 9; r++) {
      bars.span(v(-2.05, 1.55 + r * .55, -12.98), v(-1.05, 1.55 + r * .55, -12.98), .07, .08, 0x4b5560);
    }
  }
  const rock = new Pieces('rock', steel(0xffffff, .08, .92));
  const rand = random(28706);
  for (let i = 0; i < 180; i++) {
    const x = (rand() - .5) * 4.4, z = -10.3 + rand() * 11.4, size = .10 + rand() * .42;
    rock.add(x, 3.55 + size * .2, z, size * 1.2, size * .64, size, i % 5 ? 0x3b4043 : 0x72797c, rand(), rand() * TAU, rand());
  }
  rock.mesh(root);
}

function tractor(root, plates, bars, cylinders, lights, headlamps, cabPaint, options = {}) {
  const metal = steel(cabPaint ?? 0x4f5a69, .44, .58);
  metal.side = THREE.DoubleSide;
  // Armored military-industrial CN171 tractor cab cleanly separated from cargo bed (articulated waist at z=1.9..4.1)
  const shell = [
    [ 4.10, 2.22, 2.75, 3.70, 5.25],
    [ 5.10, 2.15, 3.06, 4.45, 5.72],
    [ 7.60, 2.15, 3.16, 4.65, 5.82],
    [ 9.35, 2.22, 3.06, 4.42, 5.45],
    [10.85, 2.52, 2.94, 3.85, 4.52],
    [11.35, 2.86, 2.84, 3.50, 4.02]
  ].map(([z, b, wide, shoulder, h]) => [
    [-b, 2.12, z], [-wide, 2.78, z], [-wide, shoulder, z], [-wide * .74, h, z],
    [wide * .74, h, z], [wide, shoulder, z], [wide, 2.78, z], [b, 2.12, z]
  ]);
  loft(root, shell, metal, true);
  // Articulated hitch / fifth-wheel chassis waist visible between bed and cab
  plates.add(0, 2.55, 3.05, 3.6, .85, 3.2, 0x2d333b);
  cylinders.add(0, 2.95, 2.95, 2.5, .48, 2.5, 0x4c4c48);
  cylinders.span(v(-.85, 2.65, 1.85), v(-.85, 4.45, 4.25), .28, .28, 0x5c646c);
  cylinders.span(v(.85, 2.65, 1.85), v(.85, 4.45, 4.25), .28, .28, 0x5c646c);

  // Dark armored visor glass (never glowing cyan!)
  const glass = new Pieces('box', steel(0x3a4854, .62, .22));
  for (const s of [-1, 1]) {
    glass.add(s * 1.06, 4.78, 9.96, 1.96, .74, .18, 0x1d2934, -.46, 0, -s * .02);
    glass.add(s * 2.98, 4.68, 7.65, .14, .64, 2.38, 0x25323e, 0, -s * .04, -s * .10);
    bars.span(v(s * .08, 4.44, 10.20), v(s * 2.02, 4.52, 10.04), .09, .14, 0x727b82);
    bars.span(v(s * .26, 4.62, 10.16), v(s * 1.12, 4.56, 10.16), .04, .05, iron);
    // Side fuel tanks / battery boxes / access steps in wide wheelbase gap (z=5.0..7.8)
    plates.add(s * 2.86, 2.55, 6.45, .86, 1.18, 2.75, 0x363e47);
    plates.add(s * 2.96, 3.45, 6.45, .52, .72, 2.45, 0x48515a);
    plates.add(s * 2.94, 3.72, 9.05, .48, .50, 1.75, 0x475059, 0, s * .10);
    // Heavy protruding front armored bumper & headlight housing
    plates.add(s * 2.36, 2.95, 11.24, 1.65, 1.12, .56, 0x3b434c, 0, s * .08);
    plates.add(s * 2.66, 2.18, 11.02, 1.02, .52, .88, 0x333940);
    bars.add(s * 2.26, 3.04, 11.44, 1.24, .56, .14, 0x1e262e);
    // Recessed twin horizontal stacked amber-white headlight bars + blazing cool ice-white projector core
    // Subtle bumper headlamps (no oversized bright white floating rectangles on cab side at 0.0-1.25s!)
    headlamps.add(s * 2.12, 3.12, 11.46, .78, .12, .10, 0xd8eefc);
    headlamps.add(s * 2.12, 2.90, 11.45, .72, .10, .10, 0xffdba0);
    // Unclipped tall crisp vertical warm-white/amber light bar high on upper cab rear pillar (ZERO side-wall Pacman clipping!)
    if (!options.bgPlain) {
      lights.add(s * 3.22, 4.65, 6.80, .14, .82, .18, 0xffaa3c);
      lights.add(s * 3.26, 4.65, 6.80, .10, .54, .12, 0xfff5de);
      bars.add(s * 3.12, 4.65, 6.80, .16, .92, .24, 0x262e36);
    }
    // Side mirror & exhaust stacks
    plates.add(s * 3.22, 4.72, 8.75, .58, .16, .34, 0x3a434e);
    plates.add(s * 3.56, 4.76, 8.75, .22, .48, .32, 0x242c35);
    plates.add(s * 2.48, 5.45, 5.45, .64, .52, 1.75, 0x48525e);
    cylinders.add(s * 2.52, 5.20, 4.55, .44, 1.20, .44, 0x6f777c);
    if (!options.bgPlain) {
      lights.add(s * 2.98, 3.18, 8.65, .10, .18, .18, 0xe88a42);
      lights.add(s * 2.34, 5.88, 7.65, .30, .10, .22, 0xdce8f4);
    }
    // Subtle tiny chassis side markers only (stripped glowing neon cyan wheel-hub dots that looked cartoonish across 1.8-4.5s!)
    if (!options.lowFlatbed && !options.wipeRail && !options.bgPlain) {
      for (const mz of [-10.35, -6.25, -2.05, 1.15]) {
        lights.add(s * 3.12, 2.94, mz, .09, .10, .30, 0xff3b22);
      }
    }
    for (let l = 0; l < 7; l++) {
      bars.add(s * 3.04, 3.72, 5.15 + l * .26, .14, .14, .08, 0x6b7276);
    }
  }
  glass.mesh(root);
  // Roof rack + frosted snow highlight along top bevel
  plates.add(0, 5.80, 7.35, 4.10, .26, 2.85, cabPaint ?? 0x5c6670);
  plates.add(0, 5.98, 7.20, 3.85, .14, 2.55, frostLip);
  plates.add(-.88, 6.08, 6.35, 1.32, .28, 2.20, 0x3c444d);
  plates.add(.92, 6.04, 7.55, 1.44, .24, 1.85, 0x4d5761);
  bars.add(0, 6.12, 8.45, 4.45, .16, .28, 0x768088);
  // Front armored bumper & radiator grille
  plates.add(0, 2.35, 11.34, 4.95, .72, .45, 0x2c333b);
  for (let i = 0; i < 10; i++) {
    bars.add(0, 2.75 + i * .09, 11.40 - i * .014, 2.48, .042, .08, 0x585f66);
  }
}

function wheelGeometry() {
  const profile = [
    [0, -.68], [.94, -.67], [1.18, -.64], [1.36, -.52], [1.43, -.40],
    [1.44, .40], [1.36, .54], [1.18, .64], [.96, .68], [0, .68]
  ];
  const tire = new THREE.LatheGeometry(profile.map(([r, x]) => new THREE.Vector2(r, x)), 32);
  tire.rotateZ(Math.PI / 2);
  const parts = [tire.toNonIndexed()];
  for (let i = 0; i < 32; i++) {
    const a = i * TAU / 32;
    for (const side of [-1, 1]) {
      const tread = new THREE.BoxGeometry(.52, .13, .16);
      tread.rotateY(side * .26);
      tread.rotateX(-a);
      tread.translate(side * .29, Math.cos(a) * 1.43, -Math.sin(a) * 1.43);
      parts.push(tread.toNonIndexed());
      tread.dispose();
    }
  }
  const geometry = mergeGeometries(parts);
  for (const part of [tire, ...parts]) part.dispose();
  return geometry;
}

const wheelGeo = wheelGeometry();
const rimGeo = new THREE.CylinderGeometry(.72, .72, 1.44, 22, 1, false).rotateZ(Math.PI / 2);
const treadMaterial = steel(rubber, .08, .88);
const paintRubber = treadMaterial.onBeforeCompile;
treadMaterial.onBeforeCompile = (shader) => {
  paintRubber(shader);
  // Subtle frost dusting on tire shoulders — NO circular polka-dot snow spots
  shader.fragmentShader = shader.fragmentShader.replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
    float fineFrost = noise3(materialPoint*26.0)*.5 + noise3(materialPoint*54.0)*.5;
    float edgeDust = smoothstep(.55,.95,fineFrost) * (1.0 - smoothstep(.0,1.4,abs(materialPoint.y)));
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.34,.39,.45), edgeDust*.26);`);
};
treadMaterial.customProgramCacheKey = () => 'haul rubber subtle frost v3';
const rimMaterial = steel(0x525a62, .48, .65);
// Authentic 6-axle CN171 grouping: 3 trailer + 2 tractor tandem + 1 front steer
const axles = [-10.35, -7.25, -4.05, 1.05, 3.65, 9.25];
const wheelTransform = new THREE.Object3D();

function wheels(root, bars, cylinders) {
  const count = axles.length * 2;
  const tires = new THREE.InstancedMesh(wheelGeo, treadMaterial, count);
  const rims = new THREE.InstancedMesh(rimGeo, rimMaterial, count);
  tires.name = 'haulTruckTires';
  for (const part of [tires, rims]) {
    part.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    part.frustumCulled = false;
    part.castShadow = part.receiveShadow = true;
    root.add(part);
  }
  for (const axle of axles) {
    cylinders.span(v(-2.72, 1.44, axle), v(2.72, 1.44, axle), .32, .32, 0x454a50);
    for (const side of [-1, 1]) {
      bars.add(side * 2.55, 2.86, axle, 1.32, .14, 1.98, 0x3b4148);
      bars.span(v(side * 2.45, 2.78, axle - .42), v(side * 1.92, 1.32, axle), .16, .18, 0x5c636a);
    }
  }
  return (travel) => {
    const spin = travel / 1.44;
    let index = 0;
    for (const z of axles) for (const side of [-1, 1]) {
      wheelTransform.position.set(side * 2.74, 1.44, z);
      wheelTransform.rotation.set(spin, 0, 0);
      wheelTransform.updateMatrix();
      for (const part of [tires, rims]) part.setMatrixAt(index, wheelTransform.matrix);
      index++;
    }
    tires.instanceMatrix.needsUpdate = rims.instanceMatrix.needsUpdate = true;
  };
}

export function buildHaulTruck(parent, headlampIntensity = 5.4, cabPaint, options = {}) {
  const root = new THREE.Group();
  parent.add(root);
  const plates = new Pieces('box', steel(0xffffff, .46, .66));
  const bars = new Pieces('box', steel(0xffffff, .48, .58));
  const cylinders = new Pieces('cylinder', steel(0xffffff, .55, .54));
  const lights = new Pieces('box', emissive(0xffffff, options.wipeRail ? 3.8 : 2.3));
  const headlamps = new Pieces('box', emissive(0xffffff, headlampIntensity));
  if (options.wipeRail) {
    // Dedicated rich warm brown-ochre/umber HORIZONTAL-STREAKED wipe hull (2.82-3.25s):
    // Roasted brown-ochre speed streaks (countering cool blue scene grade!), distinct upper-right warm tan glint at 3.125s, smoky dark rust-crimson DOWN-RIGHT stripe!
    const ochreHull = steel(0x4a2f12, .32, .74);
    ochreHull.emissive.setHex(0x211306);
    ochreHull.emissiveIntensity = 0.62;
    const origCompile = ochreHull.onBeforeCompile;
    ochreHull.onBeforeCompile = (shader) => {
      origCompile(shader);
      shader.fragmentShader = shader.fragmentShader.replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        float vz = max(0.25, vViewPosition.z);
        float scrX = clamp(.5 + (-vViewPosition.x / (vz * .822)) * .5, 0.0, 1.0);
        float scrY = .5 - (-vViewPosition.y / (vz * .321)) * .5;
        // High-contrast rich warm brown-ochre / burnt-umber horizontal speed streaks (zero greenish-slate tint!)
        float s1 = noise3(vec3(materialPoint.x*.7, scrY*16.0 + materialPoint.y*2.4, materialPoint.z*.10));
        float s2 = noise3(vec3(materialPoint.x*1.3, scrY*44.0 + materialPoint.y*5.8, materialPoint.z*.06));
        float s3 = sin(scrY*24.0 + s1*3.4)*.5 + .5;
        // Trailing half (z < -3.0) slides cleanly across upper-right x=68-100%, y=0-55% at 3.125s as a warm tan metallic glint!
        float panelGlint = smoothstep(-2.8, -8.2, materialPoint.z) * (1.0 - smoothstep(.46, .62, scrY)) * smoothstep(.56, .86, scrX);
        vec3 umberDark = vec3(.055,.030,.014);
        vec3 ochreMid  = vec3(.29,.165,.058);
        vec3 tanWarm   = vec3(.56,.34,.13);
        float streakMix = clamp(s1*.46 + s2*.32 + s3*.22, 0.0, 1.0);
        vec3 bodyCol = mix(mix(umberDark, ochreMid, smoothstep(.16,.64,streakMix)), tanWarm, smoothstep(.62,.96,streakMix));
        bodyCol = mix(bodyCol, vec3(.68,.48,.24), panelGlint * .72);
        // Smoky muted dark rust-crimson stripe sloping DOWN-RIGHT (0%,60%) -> (100%,90%), advancing dynamically as trailing half passes
        float zShift = .05 * smoothstep(-2.0, -9.0, materialPoint.z);
        float stripeY = mix(.60, .90, scrX) + zShift;
        float dy = abs(scrY - stripeY);
        float stripeMask = 1.0 - smoothstep(.014, .030, dy);
        float underMask = smoothstep(stripeY + .018, stripeY + .034, scrY);
        vec3 smokyRust = vec3(.28,.068,.028) * (.75 + .38*s2);
        vec3 darkChassis = vec3(.020,.022,.026);
        diffuseColor.rgb = mix(bodyCol, darkChassis, underMask);
        diffuseColor.rgb = mix(diffuseColor.rgb, smokyRust, stripeMask);
        totalEmissiveRadiance = mix(totalEmissiveRadiance * (.50 + .75*streakMix) + vec3(.24,.15,.06)*panelGlint, vec3(.065,.014,.005), stripeMask);
        totalEmissiveRadiance *= (1.0 - underMask * .96);`);
    };
    ochreHull.customProgramCacheKey = () => 'wipe1 warm brown ochre glint v8';
    const hullP = new Pieces('box', ochreHull);
    hullP.add(0, 4.00, -1.20, 6.8, 8.8, 24.4, 0xffffff);
    hullP.add(0, 4.95, 11.4, 6.7, 6.2, 3.8, 0xffffff, -.46);
    hullP.add(0, 5.85, -12.8, 6.6, 4.4, 3.2, 0xffffff, .42);
    const turn = () => {};
    hullP.mesh(root);
    return { root, turn };
  }
  if (options.lowFlatbed) {
    // Low sleek dark oncoming foreground vehicle (3.10-3.58s): strictly lower-half height (y=49-100%, NEVER hides hero cab!)
    const darkHull = steel(0x1d232d, .44, .58);
    const origDark = darkHull.onBeforeCompile;
    darkHull.onBeforeCompile = (shader) => {
      origDark(shader);
      shader.fragmentShader = shader.fragmentShader.replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        float hs = noise3(vec3(materialPoint.x*.8, materialPoint.y*9.5, materialPoint.z*.12));
        diffuseColor.rgb *= (.78 + .44*hs);`);
    };
    darkHull.customProgramCacheKey = () => 'wipe2 low dark cab v9';
    const bodyP = new Pieces('box', darkHull);
    bodyP.add(0, 1.45, 0.0, 6.0, 2.3, 13.8, 0xffffff);
    bodyP.add(0, 2.68, 1.8, 5.4, 0.72, 6.0, 0xffffff);
    bodyP.add(0, 2.42, -3.4, 5.6, 0.56, 6.0, 0xffffff);
    bodyP.add(0, 3.06, 1.8, 5.2, .12, 5.8, 0x5c6d7e);
    bodyP.add(0, 2.72, -3.4, 5.4, .10, 5.8, 0x4c5b6a);
    const barMat = emissive(0xff4216, 4.8);
    const barP = new Pieces('box', barMat);
    for (const side of [-1, 1]) {
      // Verified with ACTUAL updated yardHeight & yOffset=0.00: crisp horizontal glowing red-orange taillight bar at x=71-91%, y=81-85% @ 3.25s!
      barP.add(side * 3.08, 1.85, 3.00, .20, .20, 2.85, 0xffffff, -.02);
    }
    const turn = () => {};
    for (const section of [bodyP, barP]) section.mesh(root);
    return { root, turn };
  }
  if (!options.rearLadder && !options.bgPlain) {
    for (const side of [-1, 1]) {
      lights.add(side * 2.46, 2.75, -12.35, .92, .18, .14, 0xde3b24);
      lights.add(side * 2.92, 3.08, -11.55, .10, .14, .54, 0xd8523c);
    }
  }
  plates.add(0, 2.36, -5.55, 5.36, .92, 13.9, 0x30353b);
  plates.add(0, 2.24, 6.65, 5.32, .72, 9.75, 0x383e44);
  plates.add(0, 2.98, -5.55, 5.02, .48, 14.0, 0x52524c);
  for (const side of [-1, 1]) {
    bars.add(side * 2.46, 2.52, 1.15, .42, .36, 16.4, 0x4b5050);
    bars.add(side * 2.86, 3.04, -4.35, .32, .18, 13.6, 0x676b69);
  }
  cargoBed(root, plates, bars, lights, options);
  tractor(root, plates, bars, cylinders, lights, headlamps, cabPaint, options);
  const turn = wheels(root, bars, cylinders);
  for (const section of [plates, bars, cylinders, lights, headlamps]) section.mesh(root);
  return { root, turn };
}
