/**
 * Phase 2 Cross-Engine Bridge Exporter (Three.js -> Blender)
 *
 * Strictly obeys GEMINI.md Phase 2 contract:
 *  - Unique sampling path: src/film.js createFilmScenes() + seek(t, aspect, height)
 *  - Raster: 1024x400, square pixels (1:1), 60 fps, t = i / 60, [0, 3255)
 *  - Blender frame = i + 1 (1..3255)
 *  - Single Y-Up -> Z-Up conversion: (x, y, z) -> (x, -z, y), C = Rx(+90 deg)
 *  - Camera: sensor_fit = 'HORIZONTAL', sensor_width = 36mm, lens / shift_x / shift_y
 *  - Projection override decomposition (frameOffset / fitFrame) into camera isotropic
 *    lens+shift + Compositor 2D scale (r_x >= 1, r_y >= 1, zero black-border clipping)
 *  - Quaternion sign continuity & LINEAR per-frame sampling
 *  - Dual-scene overlap frames record both A & B cameras, projections, and composite weights
 */

import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readdir, readFile, stat, writeFile } from 'node:fs/promises';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import * as THREE from 'three';

// Minimal DOM canvas stub so Three.js procedural CanvasTexture works in headless Node.js
function installCanvasStub() {
  if (globalThis.document?.createElement) return;
  const makeContext = () => {
    const base = {
      createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
      createRadialGradient: () => ({ addColorStop() {} }),
      createLinearGradient: () => ({ addColorStop() {} }),
      measureText: (txt) => ({ width: String(txt).length * 8 }),
      getImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
      putImageData() {},
      drawImage() {},
      fillRect() {},
      strokeRect() {},
      clearRect() {},
      beginPath() {},
      closePath() {},
      moveTo() {},
      lineTo() {},
      arc() {},
      fill() {},
      stroke() {},
      save() {},
      restore() {},
      translate() {},
      rotate() {},
      scale() {},
      transform() {},
      setTransform() {},
      fillText() {},
      strokeText() {},
    };
    return new Proxy(base, {
      get: (target, prop) => (prop in target ? target[prop] : () => {}),
      set: (target, prop, val) => {
        target[prop] = val;
        return true;
      },
    });
  };
  globalThis.document = {
    createElement(tag) {
      if (tag === 'canvas') {
        return { width: 1, height: 1, getContext: () => makeContext() };
      }
      return {};
    },
  };
}

installCanvasStub();

const { createFilmScenes, duration, filmJoins } = await import('../src/film.js');
const { polar, shotHeight, shotWidth, smooth, TAU } = await import('../src/core.js');
const { bakeMeshesToTriangles, writeGLB } = await import('./glb_writer.mjs');

const __dirname = dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = resolve(__dirname, '..');

// Constants matching GEMINI.md Phase 2 contract
const RASTER_W = 1024;
const RASTER_H = 400;
const RASTER_ASPECT = RASTER_W / RASTER_H; // 2.56
const FPS = 60;
const TOTAL_FRAMES = Math.round(duration * FPS); // 3255 => [0, 3255)
const SENSOR_WIDTH_MM = 36.0;
const SCENE_NAMES = ['haul', 'engine', 'orbit', 'station'];
const TRANSITION_MODES = [1, 2, 3];

// Basis rotation C = Rx(+90 deg): (x, y, z) -> (x, -z, y)
const C_MAT4 = new THREE.Matrix4().set(
  1, 0,  0, 0,
  0, 0, -1, 0,
  0, 1,  0, 0,
  0, 0,  0, 1
);
const C_INV4 = new THREE.Matrix4().set(
  1,  0, 0, 0,
  0,  0, 1, 0,
  0, -1, 0, 0,
  0,  0, 0, 1
);
const MIRROR_Z4 = new THREE.Matrix4().makeScale(1, 1, -1);

// q_C = (cos 45, sin 45, 0, 0) in (w, x, y, z)
const QC_WXYZ = [Math.SQRT1_2, Math.SQRT1_2, 0, 0];

function quatMulWXYZ(a, b) {
  const [aw, ax, ay, az] = a;
  const [bw, bx, by, bz] = b;
  return [
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ];
}

function quatNormalizeWXYZ(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

function quatContinuousWXYZ(curr, prev) {
  const q = quatNormalizeWXYZ(curr);
  if (!prev) return q;
  const dot = q[0] * prev[0] + q[1] * prev[1] + q[2] * prev[2] + q[3] * prev[3];
  return dot < 0 ? [-q[0], -q[1], -q[2], -q[3]] : q;
}

function posThreeToBlender(v) {
  return [v.x, -v.z, v.y];
}

function roundNum(x, digits = 8) {
  const p = 10 ** digits;
  const v = Math.round(x * p) / p;
  return Object.is(v, -0) ? 0 : v;
}

function roundArr(arr, digits = 8) {
  return arr.map((x) => roundNum(x, digits));
}

function mat4RowMajor(m) {
  const e = m.elements;
  return [
    e[0], e[4], e[8], e[12],
    e[1], e[5], e[9], e[13],
    e[2], e[6], e[10], e[14],
    e[3], e[7], e[11], e[15],
  ];
}

/**
 * Convert Three.js camera state to Blender Z-Up camera parameters + projection differential.
 */
function sampleCamera(camera, prevQuat) {
  camera.updateMatrixWorld(true);
  const posB = posThreeToBlender(camera.position);
  const qThreeWxyz = [camera.quaternion.w, camera.quaternion.x, camera.quaternion.y, camera.quaternion.z];
  const qBlenderRaw = quatMulWXYZ(QC_WXYZ, qThreeWxyz);
  const qBlender = quatContinuousWXYZ(qBlenderRaw, prevQuat);

  // Base projection matrix (pure perspective before frameOffset / fitFrame)
  const baseCam = new THREE.PerspectiveCamera(camera.fov, camera.aspect, camera.near, camera.far);
  baseCam.updateProjectionMatrix();

  const P = camera.projectionMatrix.elements;
  const P0 = baseCam.projectionMatrix.elements;
  const m0 = P[0];
  const m5 = P[5];
  const m8 = P[8];
  const m9 = P[9];
  const m0Base = P0[0];
  const m5Base = P0[5];

  const xScale = m0 / m0Base;
  const yScale = m5 / m5Base;
  const xShiftNdc = -m8; // x_ndc = m0*(xc/-zc) + xShiftNdc
  const yShiftNdc = -m9; // y_ndc = m5*(yc/-zc) + yShiftNdc

  const hasOverride =
    Math.abs(xScale - 1) > 1e-7 ||
    Math.abs(yScale - 1) > 1e-7 ||
    Math.abs(xShiftNdc) > 1e-7 ||
    Math.abs(yShiftNdc) > 1e-7;

  // Base centered focal length
  const baseFpx = RASTER_H / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5));
  const baseLens = (SENSOR_WIDTH_MM * baseFpx) / RASTER_W;

  // Exact isotropic + compositor decomposition:
  // Choose s_cam = min(xScale, yScale) so compositor 2D scale r_x >= 1, r_y >= 1 (zero edge clipping!)
  const sCam = Math.min(xScale, yScale);
  const rX = xScale / sCam;
  const rY = yScale / sCam;
  const fPxCam = baseFpx * sCam;
  const lens = (SENSOR_WIDTH_MM * fPxCam) / RASTER_W;

  // Principal point in camera (before compositor centered scale (rX, rY)):
  // Blender x_ndc = (2*L/Sw)*(xc/-zc) - 2*shift_x  => after *rX: -2*rX*shift_x = xShiftNdc = -m8
  // Blender y_ndc = (2*L/Sw)*(W/H)*(yc/-zc) - 2*(W/H)*shift_y => after *rY: -2*(W/H)*rY*shift_y = yShiftNdc = -m9
  const shiftX = m8 / (2 * rX);
  const shiftY = (m9 / (2 * rY)) * (RASTER_H / RASTER_W);

  // Also record principal point in top-left pixels (1024x400) for verification against GEMINI.md formula
  const cxPx = RASTER_W * 0.5 * (1 + xShiftNdc);
  const cyPx = RASTER_H * 0.5 * (1 - yShiftNdc);

  // Camera-only (no compositor) approximation using geometric mean focal scale (for Pilot 2 comparison)
  const sGeo = Math.sqrt(xScale * yScale);
  const cameraOnlyLens = (SENSOR_WIDTH_MM * baseFpx * sGeo) / RASTER_W;
  const cameraOnlyShiftX = (RASTER_W * 0.5 - cxPx) / RASTER_W;
  const cameraOnlyShiftY = (cyPx - RASTER_H * 0.5) / RASTER_W;

  return {
    quatBlender: qBlender,
    data: {
      location: roundArr(posB, 7),
      quaternion_wxyz: roundArr(qBlender, 8),
      sensor_fit: 'HORIZONTAL',
      sensor_width: SENSOR_WIDTH_MM,
      lens: roundNum(lens, 7),
      shift_x: roundNum(shiftX, 8),
      shift_y: roundNum(shiftY, 8),
      clip_start: roundNum(camera.near, 6),
      clip_end: roundNum(camera.far, 4),
      base_fov_deg: roundNum(camera.fov, 7),
      base_lens: roundNum(baseLens, 7),
      aspect: roundNum(camera.aspect, 7),
      projection_override: {
        active: hasOverride,
        x_scale: roundNum(xScale, 8),
        y_scale: roundNum(yScale, 8),
        x_shift_ndc: roundNum(xShiftNdc, 8),
        y_shift_ndc: roundNum(yShiftNdc, 8),
        x_pixels_460: roundNum(xShiftNdc * shotWidth * 0.5, 6),
        y_pixels_180: roundNum(-yShiftNdc * shotHeight * 0.5, 6),
        principal_point_px: [roundNum(cxPx, 5), roundNum(cyPx, 5)],
        compositor_scale_x: roundNum(rX, 8),
        compositor_scale_y: roundNum(rY, 8),
        compositor_translate_px: [0, 0],
        camera_only_lens: roundNum(cameraOnlyLens, 7),
        camera_only_shift_x: roundNum(cameraOnlyShiftX, 8),
        camera_only_shift_y: roundNum(cameraOnlyShiftY, 8),
      },
      three_position: roundArr([camera.position.x, camera.position.y, camera.position.z], 7),
      three_quaternion_xyzw: roundArr(
        [camera.quaternion.x, camera.quaternion.y, camera.quaternion.z, camera.quaternion.w],
        8
      ),
      three_projection_row_major: roundArr(mat4RowMajor(camera.projectionMatrix), 8),
    },
  };
}

/**
 * Decompose a Three.js world matrix into Blender Z-Up transform (location, quaternion_wxyz, scale).
 * If mirrorBakedInMesh is true, right-multiplies by diag(1,1,-1) before converting so det > 0.
 */
function sampleSubjectTransform(worldMatrixThree, prevQuat, mirrorBakedInMesh = false) {
  const mRaw = worldMatrixThree.clone();
  const rawDet = mRaw.determinant();
  const mEff = mirrorBakedInMesh ? mRaw.clone().multiply(MIRROR_Z4) : mRaw;

  // M_B = C * M_T * C^-1
  const mBlender = C_MAT4.clone().multiply(mEff).multiply(C_INV4);
  const pos = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const scale = new THREE.Vector3();
  mBlender.decompose(pos, quat, scale);

  const qWxyz = quatContinuousWXYZ([quat.w, quat.x, quat.y, quat.z], prevQuat);
  return {
    quatBlender: qWxyz,
    data: {
      location: roundArr([pos.x, pos.y, pos.z], 7),
      quaternion_wxyz: roundArr(qWxyz, 8),
      scale: roundArr([scale.x, scale.y, scale.z], 7),
      det_three: roundNum(rawDet, 6),
      matrix_world_blender_row_major: roundArr(mat4RowMajor(mBlender), 7),
    },
  };
}

/**
 * Project a Three.js world point using camera into 1024x400 top-left pixel coordinates.
 */
function projectThreePoint(pointWorldThree, camera) {
  const camSpace = pointWorldThree.clone().applyMatrix4(camera.matrixWorldInverse);
  const ndc = pointWorldThree.clone().project(camera);
  const px = (ndc.x * 0.5 + 0.5) * RASTER_W;
  const py = (0.5 - ndc.y * 0.5) * RASTER_H;
  return {
    world_three: roundArr([pointWorldThree.x, pointWorldThree.y, pointWorldThree.z], 6),
    world_blender: roundArr(posThreeToBlender(pointWorldThree), 6),
    depth_cam: roundNum(-camSpace.z, 5),
    ndc: [roundNum(ndc.x, 7), roundNum(ndc.y, 7)],
    px_1024x400: [roundNum(px, 5), roundNum(py, 5)],
    in_frame: -camSpace.z > camera.near && px >= 0 && px <= RASTER_W && py >= 0 && py <= RASTER_H,
  };
}

/**
 * Compute exact Three.js film.js composite weights for frame time t.
 */
function computeCompositeState(t) {
  let index = 0;
  while (index < filmJoins.length && t >= filmJoins[index][1]) index++;
  const join = filmJoins[index];
  const transitioning = Boolean(join && t > join[0]);
  const blend = transitioning ? smooth(join[0], join[1], t) : 0;
  const mode = TRANSITION_MODES[index] ?? 3;

  const state = {
    scene_a_index: index,
    scene_a: SCENE_NAMES[index],
    scene_b_index: transitioning ? index + 1 : null,
    scene_b: transitioning ? SCENE_NAMES[index + 1] : null,
    transitioning,
    transition_mode: transitioning ? mode : 0,
    blend: roundNum(blend, 8),
    weight_a: roundNum(1 - blend, 8),
    weight_b: roundNum(blend, 8),
  };

  if (transitioning && mode === 1) {
    // Exact match to src/film.js lines 55-71
    const cover = smooth(24.85, 25.20, t);
    const reveal = smooth(25.29, 26.25, t);
    const mistOpacity = cover * (1 - reveal * (0.35 + 0.65 * reveal));
    const dissolveB = smooth(25.18, 25.44, t);
    const transmittedGlow = smooth(25.04, 25.39, t);
    state.mode1_cloud_handoff = {
      cover: roundNum(cover, 8),
      reveal: roundNum(reveal, 8),
      dissolve_b: roundNum(dissolveB, 8),
      weight_a_pre_mist: roundNum(1 - dissolveB, 8),
      weight_b_pre_mist: roundNum(dissolveB, 8),
      mist_opacity: roundNum(mistOpacity, 8),
      transmitted_glow: roundNum(transmittedGlow, 8),
      mist_rgb_low: [0.255, 0.270, 0.293],
      mist_rgb_high: [0.420, 0.436, 0.460],
      mist_rgb_mean: [0.338, 0.353, 0.377],
      glow_uv: [0.33, 0.76],
    };
  } else if (transitioning && mode === 2) {
    state.mode2_blue_flash = {
      curtain: roundNum(Math.sin(blend * Math.PI), 8),
    };
  } else if (transitioning && mode === 3) {
    state.mode3_diagonal_wipe = {
      boundary_base: roundNum(-0.15 + 1.30 * Math.pow(blend, 0.82), 8),
    };
  }

  return state;
}

function computeLocalBBox(object) {
  object.updateMatrixWorld(true);
  const inv = object.matrixWorld.clone().invert();
  const box = new THREE.Box3();
  const pt = new THREE.Vector3();
  const mat = new THREE.Matrix4();
  const instMat = new THREE.Matrix4();

  object.traverse((child) => {
    if (!child.isMesh || !child.geometry?.attributes?.position) return;
    const mats = Array.isArray(child.material) ? child.material : [child.material];
    if (mats.every((m) => m?.transparent)) return;
    const pos = child.geometry.attributes.position;
    const count = child.isInstancedMesh ? child.count : 1;
    for (let i = 0; i < count; i++) {
      mat.multiplyMatrices(inv, child.matrixWorld);
      if (child.isInstancedMesh) {
        child.getMatrixAt(i, instMat);
        mat.multiply(instMat);
      }
      for (let j = 0; j < pos.count; j++) {
        pt.fromBufferAttribute(pos, j).applyMatrix4(mat);
        box.expandByPoint(pt);
      }
    }
  });

  if (box.isEmpty()) return { min: [0, 0, 0], max: [0, 0, 0], size: [0, 0, 0] };
  const minB = [box.min.x, -box.max.z, box.min.y];
  const maxB = [box.max.x, -box.min.z, box.max.y];
  return {
    min_blender: roundArr(minB, 4),
    max_blender: roundArr(maxB, 4),
    size_blender: roundArr([maxB[0] - minB[0], maxB[1] - minB[1], maxB[2] - minB[2]], 4),
  };
}

function collectDynamicSubjects(scenes) {
  const [haul, engine, orbit, station] = scenes;
  const subjects = [];

  // 1. Haul vehicles (Hero, L1, RightTruck1, stage2OreTruck, HaulTraffic-*)
  for (const child of haul.world.children) {
    if (
      child.name === 'Hero' ||
      child.name === 'L1' ||
      child.name === 'RightTruck1' ||
      child.name === 'stage2OreTruck' ||
      child.name.startsWith('HaulTraffic-')
    ) {
      subjects.push({
        id: `haul__${child.name}`,
        scene: 'haul',
        object: child,
        kind: 'vehicle',
        mirroredSource: false,
        glbNode: `DYN__haul__${child.name}`,
      });
    }
  }

  // 2. Haul rotating armored bucket wheels (megaWheelL, megaWheelM, megaWheelR)
  // NOTE: These live inside stage2MegaExcavator which has scale.z = -1 (det < 0)!
  for (const wheelName of ['megaWheelL', 'megaWheelM', 'megaWheelR']) {
    const obj = haul.world.getObjectByName(wheelName);
    if (!obj) throw new Error(`Missing expected rotating wheel: ${wheelName}`);
    obj.updateMatrixWorld(true);
    const det = obj.matrixWorld.determinant();
    subjects.push({
      id: `haul__${wheelName}`,
      scene: 'haul',
      object: obj,
      kind: 'rotating_cutter_wheel',
      mirroredSource: det < 0,
      glbNode: `DYN__haul__${wheelName}`,
    });
  }

  // 3. Station rotating main assembly
  const stationRoot = station.world.children.find((c) => c.isGroup);
  if (stationRoot) {
    stationRoot.name = stationRoot.name || 'navigatorStation';
    subjects.push({
      id: 'station__navigatorStation',
      scene: 'station',
      object: stationRoot,
      kind: 'rotating_station',
      mirroredSource: false,
      glbNode: 'DYN__station__navigatorStation',
    });
  }

  return subjects;
}

function collectSceneMeshes(world, excludeRootsSet) {
  const meshes = [];
  function walk(node) {
    if (excludeRootsSet.has(node)) return;
    if (node.isMesh) meshes.push(node);
    for (const child of node.children) walk(child);
  }
  walk(world);
  return meshes;
}

function collectSubtreeMeshes(root) {
  const meshes = [];
  root.traverse((node) => {
    if (node.isMesh) meshes.push(node);
  });
  return meshes;
}

async function sha256File(filePath) {
  const buf = await readFile(filePath);
  return createHash('sha256').update(buf).digest('hex');
}

async function collectSrcHashes() {
  const srcDir = join(PROJECT_ROOT, 'src');
  const names = (await readdir(srcDir)).sort();
  const out = {};
  for (const name of names) {
    const full = join(srcDir, name);
    const st = await stat(full);
    if (st.isFile()) out[`src/${name}`] = await sha256File(full);
  }
  return out;
}

function buildVerificationLandmarks(scenes) {
  const [haul] = scenes;
  const landmarks = { haul: [], engine: [] };

  // Haul static & dynamic verification landmarks (covering Pilot 1 & Pilot 2!)
  const haulNamed = [
    'stage2OverhangCorner',
    'stage2TurntableRim',
    'stage2TurntableCenter',
    'stage2ForegroundBoomLowerTip',
    'stage2WheelL',
    'stage2WheelM',
    'stage2WheelR',
    'megaDriveHousing',
    'stage3EngineMonolith2450',
    'stage3EngineShoulderLeftA',
    'stage3LevelCanyonBridge',
    'stage3OctagonalHead',
    'stage3LeftMegaBastion',
  ];
  for (const name of haulNamed) {
    const obj = haul.world.getObjectByName(name);
    if (obj) {
      landmarks.haul.push({ id: name, object: obj, localOffset: new THREE.Vector3(0, 0, 0) });
    }
  }
  // Add outer rim points on rotating bucket wheels L/M/R (verifies rotation + mirrored matrix!)
  for (const [wName, r] of [['megaWheelL', 26.8], ['megaWheelM', 21.8], ['megaWheelR', 19.5]]) {
    const wObj = haul.world.getObjectByName(wName);
    if (wObj) {
      landmarks.haul.push({ id: `${wName}_rim_posX`, object: wObj, localOffset: new THREE.Vector3(r, 0, 0) });
      landmarks.haul.push({ id: `${wName}_rim_posY`, object: wObj, localOffset: new THREE.Vector3(0, r, 0) });
      landmarks.haul.push({ id: `${wName}_rim_negY`, object: wObj, localOffset: new THREE.Vector3(0, -r, 0) });
    }
  }
  // Add fixed world points on stage3 monolith upper/lower edges for Pilot 2 haul side
  const stage3World = haul.world.getObjectByName('stage3World');
  if (stage3World) {
    landmarks.haul.push({ id: 'stage3Monolith_top', object: stage3World, localOffset: new THREE.Vector3(62, 340, -1076) });
    landmarks.haul.push({ id: 'stage3Monolith_mid', object: stage3World, localOffset: new THREE.Vector3(62, 180, -1076) });
    landmarks.haul.push({ id: 'stage3Monolith_buttress', object: stage3World, localOffset: new THREE.Vector3(12, 140, -1082) });
  }

  // Engine landmarks (exact 96-point rim sample + 8 cardinal rim points + central throat)
  for (let k = 0; k < 16; k++) {
    const a = (k * TAU) / 16;
    landmarks.engine.push({
      id: `engine_rim_${String(k).padStart(2, '0')}`,
      worldPoint: polar(a, 94.8, 25.4),
    });
  }
  landmarks.engine.push({ id: 'engine_core_top', worldPoint: new THREE.Vector3(0, 16.0, 0) });
  landmarks.engine.push({ id: 'engine_outer_base_N', worldPoint: new THREE.Vector3(0, 0, -110) });
  landmarks.engine.push({ id: 'engine_outer_base_S', worldPoint: new THREE.Vector3(0, 0, 110) });
  landmarks.engine.push({ id: 'engine_outer_base_E', worldPoint: new THREE.Vector3(110, 0, 0) });
  landmarks.engine.push({ id: 'engine_outer_base_W', worldPoint: new THREE.Vector3(-110, 0, 0) });

  return landmarks;
}

async function main() {
  const { values } = parseArgs({
    options: {
      version: { type: 'string', default: 'v2-full-cam-r7' },
      out: { type: 'string' },
      'skip-glb': { type: 'boolean', default: false },
    },
  });

  const version = values.version;
  const outDir = resolve(values.out ?? join(PROJECT_ROOT, 'output', 'bridge', version));
  await mkdir(outDir, { recursive: true });

  console.log(`[bridge] Exporting ${version} -> ${outDir}`);
  console.log(`[bridge] Raster: ${RASTER_W}x${RASTER_H} (aspect ${RASTER_ASPECT}), ${FPS} fps, frames [0, ${TOTAL_FRAMES}) -> Blender [1, ${TOTAL_FRAMES}]`);

  const t0 = performance.now();
  const scenes = createFilmScenes();
  const sceneMap = Object.fromEntries(SCENE_NAMES.map((name, idx) => [name, scenes[idx]]));

  // Seek all scenes to a nominal initial time so all world matrices are initialized
  scenes[0].seek(15.5, RASTER_ASPECT, RASTER_H);
  scenes[1].seek(25.5, RASTER_ASPECT, RASTER_H);
  scenes[2].seek(35.0, RASTER_ASPECT, RASTER_H);
  scenes[3].seek(48.0, RASTER_ASPECT, RASTER_H);

  const dynamicSubjects = collectDynamicSubjects(scenes);
  const dynamicRootsSet = new Set(dynamicSubjects.map((s) => s.object));
  const landmarksDef = buildVerificationLandmarks(scenes);

  // 1. Export GLB assets (static_layout.glb + per-scene GLBs for fast selective Pilot loading)
  const glbStats = {};
  if (!values['skip-glb']) {
    console.log('[bridge] Baking static & dynamic whitebox GLBs (Y-Up glTF 2.0)...');

    const allEntries = [];
    for (const sceneName of SCENE_NAMES) {
      const world = sceneMap[sceneName].world;
      world.updateMatrixWorld(true);

      const sceneEntries = [];
      // Static geometry per top-level child group so Blender outliner stays clean & navigable
      const ungroupedStatic = [];
      for (const child of world.children) {
        if (dynamicRootsSet.has(child)) continue;
        if (child.isLight || child.isSprite || child.isPoints) continue;
        if (child.renderOrder <= -50) continue; // sky dome

        const subMeshes = collectSceneMeshes(child, dynamicRootsSet);
        if (!subMeshes.length) continue;

        if (child.name) {
          const baked = bakeMeshesToTriangles(subMeshes, null, false);
          if (baked.vertexCount > 0) {
            sceneEntries.push({ name: `STATIC__${sceneName}__${child.name}`, ...baked });
          }
        } else {
          ungroupedStatic.push(...subMeshes);
        }
      }
      if (ungroupedStatic.length) {
        const baked = bakeMeshesToTriangles(ungroupedStatic, null, false);
        if (baked.vertexCount > 0) {
          sceneEntries.push({ name: `STATIC__${sceneName}__world_geometry`, ...baked });
        }
      }

      // Dynamic geometry in local frame (with mirror baked into mesh when source has det < 0)
      for (const subj of dynamicSubjects.filter((s) => s.scene === sceneName)) {
        subj.object.updateMatrixWorld(true);
        const inv = subj.object.matrixWorld.clone().invert();
        const subMeshes = collectSubtreeMeshes(subj.object);
        const baked = bakeMeshesToTriangles(subMeshes, inv, subj.mirroredSource);
        if (baked.vertexCount > 0) {
          sceneEntries.push({ name: subj.glbNode, ...baked });
        }
      }

      const sceneGlbPath = join(outDir, `scene_${sceneName}.glb`);
      glbStats[`scene_${sceneName}.glb`] = await writeGLB(sceneGlbPath, sceneEntries);
      allEntries.push(...sceneEntries);
      console.log(
        `  - scene_${sceneName}.glb: ${glbStats[`scene_${sceneName}.glb`].nodes} nodes, ` +
          `${glbStats[`scene_${sceneName}.glb`].triangles.toLocaleString()} tris, ` +
          `${(glbStats[`scene_${sceneName}.glb`].bytes / 1048576).toFixed(2)} MB`
      );
    }

    const combinedPath = join(outDir, 'static_layout.glb');
    glbStats['static_layout.glb'] = await writeGLB(combinedPath, allEntries);
    console.log(
      `  - static_layout.glb: ${glbStats['static_layout.glb'].nodes} nodes, ` +
        `${glbStats['static_layout.glb'].triangles.toLocaleString()} tris, ` +
        `${(glbStats['static_layout.glb'].bytes / 1048576).toFixed(2)} MB`
    );
  }

  // 2. Define active frame windows per scene (including exact overlap boundary frames)
  // Joins: [[24.85, 26.25], [29.40, 30.32], [43.10, 43.58]]
  // Frames: [0,1575) haul, [1491,1820) engine, [1764,2615) orbit, [2586,3255) station
  const sceneFrameWindows = {
    haul: [0, Math.ceil(filmJoins[0][1] * FPS)], // all i where i/60 < 26.25 => [0, 1575)
    engine: [Math.floor(filmJoins[0][0] * FPS), Math.ceil(filmJoins[1][1] * FPS)], // [1491, 1820)
    orbit: [Math.floor(filmJoins[1][0] * FPS), Math.ceil(filmJoins[2][1] * FPS)], // [1764, 2615)
    station: [Math.floor(filmJoins[2][0] * FPS), TOTAL_FRAMES], // [2586, 3255)
  };

  // 3. Sample every frame i in [0, 3255) via unique seek(t, aspect, height) path
  console.log(`[bridge] Sampling ${TOTAL_FRAMES} frames via src/film.js seek(t, ${RASTER_ASPECT}, ${RASTER_H})...`);
  const prevCamQuats = Object.fromEntries(SCENE_NAMES.map((n) => [n, null]));
  const prevSubjQuats = Object.fromEntries(dynamicSubjects.map((s) => [s.id, null]));

  const subjectsMeta = dynamicSubjects.map((s) => ({
    id: s.id,
    scene: s.scene,
    name: s.object.name,
    kind: s.kind,
    glb_node: s.glbNode,
    units: 'meters',
    local_axes: 'blender_z_up_converted_from_three_y_up',
    pivot: [0, 0, 0],
    mirrored_source: s.mirroredSource,
    mirror_baked_in_mesh: s.mirroredSource,
    local_bbox: computeLocalBBox(s.object),
  }));

  const frames = new Array(TOTAL_FRAMES);
  // Sparse detailed landmark projections on key pilot & anchor frames (every frame in Pilot 1 & 2 + every 30th frame globally)
  const landmarkFrames = {};

  const isPilot1 = (i) => i >= 870 && i < 1050;
  const isPilot2 = (i) => i >= 1491 && i < 1575;
  const isFitFrameStress = (i) => i === 1575 || i === 1590 || i === 1620; // 26.25s, 26.50s, 27.00s

  const tmpPt = new THREE.Vector3();

  for (let i = 0; i < TOTAL_FRAMES; i++) {
    const t = i / FPS;
    const blenderFrame = i + 1;
    const composite = computeCompositeState(t);

    const activeScenes = [];
    for (const name of SCENE_NAMES) {
      const [sStart, sEnd] = sceneFrameWindows[name];
      if (i >= sStart && i < sEnd) activeScenes.push(name);
    }

    const camerasOut = {};
    const subjectsOut = {};

    for (const sceneName of activeScenes) {
      const sc = sceneMap[sceneName];
      sc.seek(t, RASTER_ASPECT, RASTER_H);
      sc.world.updateMatrixWorld(true);

      const camSample = sampleCamera(sc.camera, prevCamQuats[sceneName]);
      prevCamQuats[sceneName] = camSample.quatBlender;
      camerasOut[sceneName] = camSample.data;

      for (const subj of dynamicSubjects) {
        if (subj.scene !== sceneName) continue;
        // Effective visibility walking ancestors
        let vis = true;
        for (let cur = subj.object; cur; cur = cur.parent) {
          if (!cur.visible) {
            vis = false;
            break;
          }
        }
        const tr = sampleSubjectTransform(subj.object.matrixWorld, prevSubjQuats[subj.id], subj.mirroredSource);
        prevSubjQuats[subj.id] = tr.quatBlender;
        subjectsOut[subj.id] = {
          visible: vis,
          ...tr.data,
        };
        if (subj.kind === 'rotating_cutter_wheel') {
          subjectsOut[subj.id].joint_angle_rad = roundNum(subj.object.rotation.z, 7);
        }
      }
    }

    // Record exact Three.js 3D->2D landmark projections for verification frames
    if (isPilot1(i) || isPilot2(i) || isFitFrameStress(i) || i % 60 === 0) {
      const lmEntry = { i, frame: blenderFrame, t: roundNum(t, 6), scenes: {} };
      for (const sceneName of activeScenes) {
        const defs = landmarksDef[sceneName];
        if (!defs?.length) continue;
        const sc = sceneMap[sceneName];
        const pts = {};
        for (const lm of defs) {
          if (lm.worldPoint) {
            tmpPt.copy(lm.worldPoint);
          } else {
            tmpPt.copy(lm.localOffset).applyMatrix4(lm.object.matrixWorld);
          }
          pts[lm.id] = projectThreePoint(tmpPt, sc.camera);
        }
        lmEntry.scenes[sceneName] = pts;
      }
      landmarkFrames[String(blenderFrame)] = lmEntry;
    }

    frames[i] = {
      i,
      frame: blenderFrame,
      t: roundNum(t, 8),
      composite,
      cameras: camerasOut,
      subjects: subjectsOut,
    };
  }

  const timeline = {
    schema_version: 'earth-longtake-bridge/1.0',
    source_version: version,
    contract: {
      raster_width: RASTER_W,
      raster_height: RASTER_H,
      pixel_aspect: [1, 1],
      aspect: RASTER_ASPECT,
      fps: FPS,
      duration_sec: duration,
      frame_range_exclusive: [0, TOTAL_FRAMES],
      blender_frame_range_inclusive: [1, TOTAL_FRAMES],
      time_formula: 't = i / 60; blender_frame = i + 1',
      axis_conversion: '(x, y, z)_three -> (x, -z, y)_blender; C = Rx(+90 deg)',
      camera_rotation_formula: 'q_blender = q_C * q_three (w,x,y,z)',
      subject_matrix_formula: 'M_blender = C * M_three * C^-1 (mirror diag(1,1,-1) factored into mesh if det < 0)',
      sensor_fit: 'HORIZONTAL',
      sensor_width_mm: SENSOR_WIDTH_MM,
      keyframe_interpolation: 'LINEAR',
      quaternion_sign_continuity: true,
    },
    scenes: Object.fromEntries(
      SCENE_NAMES.map((name, idx) => [
        name,
        {
          index: idx,
          frame_range_exclusive: sceneFrameWindows[name],
          blender_frame_range_inclusive: [sceneFrameWindows[name][0] + 1, sceneFrameWindows[name][1]],
          glb: `scene_${name}.glb`,
        },
      ])
    ),
    overlaps: [
      {
        id: 'haul_to_engine',
        scene_a: 'haul',
        scene_b: 'engine',
        mode: 1,
        time_window_sec: filmJoins[0],
        frame_range_exclusive: [Math.round(filmJoins[0][0] * FPS), Math.round(filmJoins[0][1] * FPS)],
        blender_frame_range_inclusive: [Math.round(filmJoins[0][0] * FPS) + 1, Math.round(filmJoins[0][1] * FPS)],
      },
      {
        id: 'engine_to_orbit',
        scene_a: 'engine',
        scene_b: 'orbit',
        mode: 2,
        time_window_sec: filmJoins[1],
        frame_range_exclusive: [Math.round(filmJoins[1][0] * FPS), Math.round(filmJoins[1][1] * FPS)],
        blender_frame_range_inclusive: [Math.round(filmJoins[1][0] * FPS) + 1, Math.round(filmJoins[1][1] * FPS)],
      },
      {
        id: 'orbit_to_station',
        scene_a: 'orbit',
        scene_b: 'station',
        mode: 3,
        time_window_sec: filmJoins[2],
        frame_range_exclusive: [Math.round(filmJoins[2][0] * FPS), Math.round(filmJoins[2][1] * FPS)],
        blender_frame_range_inclusive: [Math.round(filmJoins[2][0] * FPS) + 1, Math.round(filmJoins[2][1] * FPS)],
      },
    ],
    subjects_meta: subjectsMeta,
    frames,
  };

  const timelinePath = join(outDir, 'layout_timeline.json');
  await writeFile(timelinePath, JSON.stringify(timeline));
  const timelineHash = await sha256File(timelinePath);

  const landmarksPath = join(outDir, 'verification_landmarks.json');
  await writeFile(landmarksPath, JSON.stringify({ source_version: version, raster: [RASTER_W, RASTER_H], frames: landmarkFrames }, null, 2));
  const landmarksHash = await sha256File(landmarksPath);

  // Build manifest.json with full provenance & hashes
  const srcZipPath = join(PROJECT_ROOT, 'output', version, `earth-longtake-${version}-source.zip`);
  const srcHashes = await collectSrcHashes();
  const glbHashes = {};
  for (const name of Object.keys(glbStats)) {
    glbHashes[name] = {
      ...glbStats[name],
      sha256: await sha256File(join(outDir, name)),
    };
  }

  const manifest = {
    schema_version: 'earth-longtake-bridge-manifest/1.0',
    source_version: version,
    exported_at: new Date().toISOString(),
    unique_sampling_path: 'src/film.js::createFilmScenes() -> scene.seek(t, 1024/400, 400)',
    raster: {
      width: RASTER_W,
      height: RASTER_H,
      pixel_aspect: [1, 1],
      fps: FPS,
      frame_range_exclusive: [0, TOTAL_FRAMES],
      blender_frame_range_inclusive: [1, TOTAL_FRAMES],
    },
    pilots: {
      pilot1_bucket_wheel: {
        scene: 'haul',
        time_sec: [14.50, 17.50],
        frame_range_exclusive: [870, 1050],
        blender_frame_range_inclusive: [871, 1050],
      },
      pilot2_haul_engine_handoff: {
        scenes: ['haul', 'engine'],
        time_sec: [24.85, 26.25],
        frame_range_exclusive: [1491, 1575],
        blender_frame_range_inclusive: [1492, 1575],
      },
    },
    source_archive: existsSync(srcZipPath)
      ? {
          path: relative(PROJECT_ROOT, srcZipPath).replaceAll('\\', '/'),
          sha256: await sha256File(srcZipPath),
        }
      : null,
    src_sha256: srcHashes,
    artifacts: {
      'layout_timeline.json': {
        bytes: (await stat(timelinePath)).size,
        sha256: timelineHash,
      },
      'verification_landmarks.json': {
        bytes: (await stat(landmarksPath)).size,
        sha256: landmarksHash,
      },
      ...glbHashes,
    },
    milestone_c_todo: 'blender/MILESTONE_C_TODO.md',
  };

  const manifestPath = join(outDir, 'manifest.json');
  await writeFile(manifestPath, JSON.stringify(manifest, null, 2));

  const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
  console.log(`[bridge] Done in ${elapsed}s!`);
  console.log(`  - layout_timeline.json: ${(manifest.artifacts['layout_timeline.json'].bytes / 1048576).toFixed(2)} MB (sha256=${timelineHash.slice(0, 12)})`);
  console.log(`  - manifest.json: ${manifestPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
