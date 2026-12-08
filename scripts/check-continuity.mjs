import * as THREE from 'three';
import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { haulScene } from '../src/haul-scene.js';
import { seekHaulCamera, stage3Frame } from '../src/haul-path.js';
import { yardHeight } from '../src/haul-yard.js';
import { shotHeight, shotWidth } from '../src/core.js';
import { checkDollyMotion } from './check-dolly.mjs';
import { terrainHeightSampler } from './terrain-surface.mjs';

const scriptPath = fileURLToPath(import.meta.url);
const workspaceRoot = resolve(dirname(scriptPath), '..');
export const CHECK_ASPECT = shotWidth / shotHeight;
export const CHECK_HEIGHT = shotHeight;
const FRAME_RATE = 60;
const PATH_END = 24.85;
const DEFAULT_CLEARANCE_WINDOW = { start: 13, end: 20.50, source: 'legacy default' };
const DEFAULT_PHYSICAL_STAGE3_WINDOW = { start: 19.5, end: 22.5, source: 'default prototype coverage' };
const CAMERA_CLEARANCE_METERS = 6;
const STAGE2_CLEARANCE_ROOTS = ['stage2ForegroundBoom', 'Quarry crossing', 'Transfer conveyor',
  'buildQuarryRig', 'stage2BucketWheelExcavator', 'stage2ExcavatorMasts'];
const COLLIDER_CLASSES = [
  { id: 'roofs', pattern: /roof|vault|cornice|canopy|soffit|ledge|snowcap|overhang/i },
  { id: 'arches', pattern: /arch/i },
  { id: 'posts-and-piers', pattern: /post|pier|upright|bent|mast|column|pillar|assemblyframe/i },
  { id: 'passage-structures', pattern: /passage|portal|gallery|gantry|crossbeam|catwalk|conveyor|bridge|viaduct|deck|parapet|truss/i },
];

function parseClearanceWindow(value) {
  if (value === null || value === undefined) return null;
  const match = String(value).match(/^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*[:,/]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$/);
  if (!match) throw new Error(`Invalid --clearance-window '${value}'. Use START:END seconds.`);
  const start = Number(match[1]), end = Number(match[2]);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start > end || end > PATH_END) {
    throw new Error(`Invalid --clearance-window '${value}'. Valid seconds are 0..${PATH_END}.`);
  }
  if (Math.ceil(start * FRAME_RATE - 1e-9) > Math.floor(end * FRAME_RATE + 1e-9)) {
    throw new Error(`Invalid --clearance-window '${value}'. It must include at least one 60 Hz sample.`);
  }
  return { start, end, source: 'command line' };
}

function parseContinuityArgs(argv) {
  const options = { clearanceWindow: null, help: false };
  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index];
    if (arg === '--help' || arg === '-h') { options.help = true; continue; }
    if (arg.startsWith('--clearance-window=')) {
      if (options.clearanceWindow) throw new Error('Pass --clearance-window only once.');
      options.clearanceWindow = parseClearanceWindow(arg.slice('--clearance-window='.length));
      continue;
    }
    if (arg === '--clearance-window') {
      if (options.clearanceWindow) throw new Error('Pass --clearance-window only once.');
      if (!argv[index + 1] || argv[index + 1].startsWith('--')) throw new Error('--clearance-window needs START:END seconds.');
      options.clearanceWindow = parseClearanceWindow(argv[++index]);
      continue;
    }
    throw new Error(`Unknown argument: ${arg}`);
  }
  return options;
}

function continuityUsage() {
  return [
    'Usage: node scripts/check-continuity.mjs [options]',
    '  --clearance-window=<start>:<end>  Scan camera clearance in the inclusive time window (seconds; 0..24.85)',
    `  Default legacy clearance checks: ${DEFAULT_CLEARANCE_WINDOW.start}:${DEFAULT_CLEARANCE_WINDOW.end}`,
    `  Default all-solid Stage 3 coverage: ${DEFAULT_PHYSICAL_STAGE3_WINDOW.start}:${DEFAULT_PHYSICAL_STAGE3_WINDOW.end}`,
  ].join('\n');
}

function makeCanvasContext() {
  const context = {
    createImageData(width, height) {
      return { data: new Uint8ClampedArray(width * height * 4), width, height };
    },
    createRadialGradient() {
      return { addColorStop() {} };
    },
    createLinearGradient() {
      return { addColorStop() {} };
    },
    measureText(text) {
      return { width: String(text).length * 8 };
    },
    getImageData(width, height) {
      return { data: new Uint8ClampedArray(width * height * 4), width, height };
    },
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
  return new Proxy(context, {
    get(target, property) {
      if (property in target) return target[property];
      return () => {};
    },
    set(target, property, value) {
      target[property] = value;
      return true;
    },
  });
}

export function installHeadlessCanvas() {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'document');
  globalThis.document = {
    createElement(name) {
      if (name !== 'canvas') throw new Error(`Headless canvas does not support document.createElement('${name}')`);
      const context = makeCanvasContext();
      return {
        width: 0,
        height: 0,
        style: {},
        getContext(type) {
          if (type !== '2d') throw new Error(`Headless canvas does not support '${type}' context`);
          return context;
        },
        addEventListener() {},
        removeEventListener() {},
      };
    },
  };
  return () => {
    if (original) Object.defineProperty(globalThis, 'document', original);
    else delete globalThis.document;
  };
}

export function buildHeadlessHaulScene() {
  const restoreDocument = installHeadlessCanvas();
  try {
    const scene = haulScene();
    scene.world.updateMatrixWorld(true);
    return { scene, restoreDocument };
  } catch (error) {
    restoreDocument();
    throw error;
  }
}

export function cameraHorizonSlopeDeg(camera) {
  camera.updateMatrixWorld(true);
  const worldUp = new THREE.Vector3(0, 1, 0);
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion).setY(0).normalize();
  const horizon = new THREE.Vector3().crossVectors(forward, worldUp).normalize();
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
  const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
  return THREE.MathUtils.radToDeg(-Math.atan2(horizon.dot(up), horizon.dot(right)));
}

export function cameraRollDeg(camera) {
  return -cameraHorizonSlopeDeg(camera);
}

export function projectWorldPoint(camera, point) {
  camera.updateMatrixWorld(true);
  const worldPoint = point.isObject3D
    ? point.getWorldPosition(new THREE.Vector3())
    : point.clone();
  const cameraPoint = worldPoint.clone().applyMatrix4(camera.matrixWorldInverse);
  const ndc = worldPoint.clone().project(camera);
  return {
    x: (ndc.x + 1) * 50,
    y: (1 - ndc.y) * 50,
    depth: -cameraPoint.z,
    ndcX: ndc.x,
    ndcY: ndc.y,
    inFront: -cameraPoint.z >= camera.near,
    inClipRange: -cameraPoint.z >= camera.near && -cameraPoint.z <= camera.far,
  };
}

function finiteCameraPose(camera) {
  return [
    camera.position.x, camera.position.y, camera.position.z,
    camera.quaternion.x, camera.quaternion.y, camera.quaternion.z, camera.quaternion.w,
    camera.fov, camera.aspect, camera.near, camera.far,
  ].every(Number.isFinite);
}

function median(values) {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[middle - 1] + sorted[middle]) * 0.5
    : sorted[middle];
}

function matchClosingDelimiter(source, start) {
  const open = source[start];
  const pairs = { '[': ']', '(': ')', '{': '}' };
  const stack = [pairs[open]];
  let quote = null;
  let lineComment = false;
  let blockComment = false;
  for (let i = start + 1; i < source.length; i++) {
    const character = source[i], next = source[i + 1];
    if (lineComment) {
      if (character === '\n') lineComment = false;
      continue;
    }
    if (blockComment) {
      if (character === '*' && next === '/') {
        blockComment = false;
        i++;
      }
      continue;
    }
    if (quote) {
      if (character === '\\') i++;
      else if (character === quote) quote = null;
      continue;
    }
    if (character === '/' && next === '/') {
      lineComment = true;
      i++;
      continue;
    }
    if (character === '/' && next === '*') {
      blockComment = true;
      i++;
      continue;
    }
    if (character === '"' || character === "'" || character === '`') {
      quote = character;
      continue;
    }
    if (pairs[character]) stack.push(pairs[character]);
    else if (character === stack.at(-1)) {
      stack.pop();
      if (stack.length === 0) return i;
    }
  }
  throw new Error(`Unclosed '${open}' in film.js`);
}

function splitTopLevel(source) {
  const parts = [];
  let start = 0;
  let quote = null;
  let lineComment = false;
  let blockComment = false;
  const stack = [];
  const closing = { '[': ']', '(': ')', '{': '}' };
  for (let i = 0; i < source.length; i++) {
    const character = source[i], next = source[i + 1];
    if (lineComment) {
      if (character === '\n') lineComment = false;
      continue;
    }
    if (blockComment) {
      if (character === '*' && next === '/') {
        blockComment = false;
        i++;
      }
      continue;
    }
    if (quote) {
      if (character === '\\') i++;
      else if (character === quote) quote = null;
      continue;
    }
    if (character === '/' && next === '/') {
      lineComment = true;
      i++;
    } else if (character === '/' && next === '*') {
      blockComment = true;
      i++;
    } else if (character === '"' || character === "'" || character === '`') {
      quote = character;
    } else if (closing[character]) {
      stack.push(closing[character]);
    } else if (character === stack.at(-1)) {
      stack.pop();
    } else if (character === ',' && stack.length === 0) {
      parts.push(source.slice(start, i).trim());
      start = i + 1;
    }
  }
  if (source.slice(start).trim()) parts.push(source.slice(start).trim());
  return parts;
}

async function resolveFilmConstants(source) {
  const constants = new Map();
  for (const match of source.matchAll(/\bconst\s+([A-Za-z_$][\w$]*)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)/gi)) {
    constants.set(match[1], Number(match[2]));
  }
  const imports = [...source.matchAll(/import\s*\{([^}]+)\}\s*from\s*['"]([^'"]+)['"]/g)];
  for (const [, importList, specifier] of imports) {
    if (!specifier.startsWith('.')) continue;
    const importedPath = resolve(dirname(fileURLToPath(import.meta.url)), '..', 'src', specifier.replace(/^\.\//, ''));
    let importedSource;
    try {
      importedSource = await readFile(importedPath, 'utf8');
    } catch {
      continue;
    }
    for (const rawImport of importList.split(',')) {
      const importParts = rawImport.trim().split(/\s+as\s+/);
      const importedName = importParts[0].trim();
      const localName = (importParts[1] ?? importedName).trim();
      const declaration = importedSource.match(new RegExp(`\\bexport\\s+const\\s+${importedName}\\s*=\\s*([+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:e[+-]?\\d+)?)`, 'i'));
      if (declaration) constants.set(localName, Number(declaration[1]));
    }
  }
  return constants;
}

async function inspectFilmTopology() {
  const source = await readFile(resolve(workspaceRoot, 'src/film.js'), 'utf8');
  const scenesStart = source.search(/\bconst\s+scenes\s*=\s*\[/);
  const joinsStart = source.search(/\bconst\s+joins\s*=\s*\[/);
  const modesStart = source.search(/\bconst\s+transitionModes\s*=\s*\[/);
  if (scenesStart < 0 || joinsStart < 0 || modesStart < 0) {
    return { error: 'film.js scenes, joins, or transitionModes declaration was not found' };
  }
  const arrayAt = (expressionStart) => {
    const bracket = source.indexOf('[', expressionStart);
    const end = matchClosingDelimiter(source, bracket);
    return source.slice(bracket + 1, end);
  };
  const sceneEntries = splitTopLevel(arrayAt(scenesStart));
  const joinEntries = splitTopLevel(arrayAt(joinsStart));
  const modeEntries = splitTopLevel(arrayAt(modesStart));
  const constants = await resolveFilmConstants(source);
  const resolveValue = (expression) => {
    const value = expression.trim();
    if (/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(value)) return Number(value);
    if (constants.has(value)) return constants.get(value);
    return undefined;
  };
  const joins = joinEntries.map((entry) => {
    const pair = entry.trim().replace(/^\[/, '').replace(/\]$/, '');
    const values = splitTopLevel(pair).map(resolveValue);
    return values.length === 2 && values.every(Number.isFinite) ? values : null;
  });
  return { sceneCount: sceneEntries.length, joins, transitionCount: modeEntries.length };
}

function boxCorners(box) {
  const corners = [];
  for (const x of [box.min.x, box.max.x]) {
    for (const y of [box.min.y, box.max.y]) {
      for (const z of [box.min.z, box.max.z]) corners.push(new THREE.Vector3(x, y, z));
    }
  }
  return corners;
}

export function resolveWheelObjects(excavator, requireRoleNames = false) {
  const roles = [
    ['L', 'stage2WheelL'],
    ['M', 'stage2WheelM'],
    ['R', 'stage2WheelR'],
  ];
  return roles.map(([role, requiredName]) => {
    const object = excavator?.getObjectByName(requiredName);
    const clearance = object?.userData?.clearance;
    const hasClearance = Number.isFinite(clearance?.radius) && clearance.radius > 0 &&
      Number.isFinite(clearance?.halfWidth) && clearance.halfWidth > 0;
    return {
      role,
      requiredName,
      object,
      clearance: hasClearance ? clearance : null,
      missingRequiredName: requireRoleNames && !object,
    };
  });
}

export function distanceToWheelDisc(point, wheel, clearance) {
  const center = wheel.getWorldPosition(new THREE.Vector3());
  const axis = new THREE.Vector3(0, 0, 1).transformDirection(wheel.matrixWorld).normalize();
  const relative = point.clone().sub(center);
  const axial = Math.abs(relative.dot(axis));
  const radial = relative.addScaledVector(axis, -relative.dot(axis)).length();
  const radialGap = Math.max(0, radial - clearance.radius);
  const axialGap = Math.max(0, axial - clearance.halfWidth);
  return Math.hypot(radialGap, axialGap);
}

function collectObbSpecifications(objects) {
  const specifications = [];
  for (const entry of objects) {
    entry.traverse((object) => {
      if (!object.isMesh || !object.geometry) return;
      if (!object.geometry.boundingBox) object.geometry.computeBoundingBox();
      const bounds = object.geometry.boundingBox;
      if (!bounds) return;
      const instanceCount = object.isInstancedMesh ? object.count : 1;
      const labels = object.userData.instanceLabels ?? object.userData.instanceNames;
      for (let instanceIndex = 0; instanceIndex < instanceCount; instanceIndex++) {
        const instanceLabel = object.isInstancedMesh
          ? labels?.[instanceIndex] ?? `${object.name}, instance ${instanceIndex}`
          : object.name;
        specifications.push({ object, instanceIndex, bounds, instanceLabel });
      }
    });
  }
  return specifications;
}

function currentWorldMatrix(specification, matrix, instanceMatrix) {
  matrix.copy(specification.object.matrixWorld);
  if (specification.object.isInstancedMesh) {
    specification.object.getMatrixAt(specification.instanceIndex, instanceMatrix);
    matrix.multiply(instanceMatrix);
  }
  return matrix;
}

function currentObb(specification, matrix, instanceMatrix) {
  const { bounds, instanceLabel } = specification;
  currentWorldMatrix(specification, matrix, instanceMatrix);
  const localCenter = bounds.getCenter(new THREE.Vector3());
  const center = localCenter.applyMatrix4(matrix);
  const size = bounds.getSize(new THREE.Vector3());
  const position = new THREE.Vector3(), scale = new THREE.Vector3();
  const quaternion = new THREE.Quaternion();
  matrix.decompose(position, quaternion, scale);
  return {
    center,
    quaternion,
    half: new THREE.Vector3(
      Math.abs(size.x * scale.x) * .5,
      Math.abs(size.y * scale.y) * .5,
      Math.abs(size.z * scale.z) * .5,
    ),
    label: instanceLabel,
  };
}

function collectTriangleSpecifications(objects) {
  const specifications = [];
  for (const entry of objects) {
    entry.traverse((object) => {
      if (!object.isMesh || !object.geometry) return;
      const geometry = object.geometry;
      const position = geometry.getAttribute('position');
      if (!position) return;
      const index = geometry.getIndex();
      const elementCount = index?.count ?? position.count;
      const start = geometry.drawRange.start;
      const end = Math.min(elementCount, start + geometry.drawRange.count);
      const first = Math.ceil(start / 3) * 3;
      const instanceCount = object.isInstancedMesh ? object.count : 1;
      for (let instanceIndex = 0; instanceIndex < instanceCount; instanceIndex++) {
        for (let offset = first; offset + 2 < end; offset += 3) {
          const aIndex = index ? index.getX(offset) : offset;
          const bIndex = index ? index.getX(offset + 1) : offset + 1;
          const cIndex = index ? index.getX(offset + 2) : offset + 2;
          specifications.push({
            object,
            instanceIndex,
            a: new THREE.Vector3().fromBufferAttribute(position, aIndex),
            b: new THREE.Vector3().fromBufferAttribute(position, bIndex),
            c: new THREE.Vector3().fromBufferAttribute(position, cIndex),
            triangle: new THREE.Triangle(),
            center: new THREE.Vector3(),
            radius: 0,
            label: object.isInstancedMesh
              ? `${object.name}, instance ${instanceIndex}`
              : object.name,
          });
        }
      }
    });
  }
  return specifications;
}

function updateTriangles(specifications, matrix, instanceMatrix) {
  for (const specification of specifications) {
    currentWorldMatrix(specification, matrix, instanceMatrix);
    const { triangle, center } = specification;
    triangle.a.copy(specification.a).applyMatrix4(matrix);
    triangle.b.copy(specification.b).applyMatrix4(matrix);
    triangle.c.copy(specification.c).applyMatrix4(matrix);
    center.copy(triangle.a).add(triangle.b).add(triangle.c).multiplyScalar(1 / 3);
    specification.radius = Math.max(
      center.distanceTo(triangle.a), center.distanceTo(triangle.b), center.distanceTo(triangle.c),
    );
  }
}

function distanceToTriangles(point, triangles) {
  let closest = Infinity;
  let closestLabel = 'none';
  const nearest = new THREE.Vector3();
  for (const entry of triangles) {
    if (Math.max(0, point.distanceTo(entry.center) - entry.radius) >= closest) continue;
    entry.triangle.closestPointToPoint(point, nearest);
    const distance = point.distanceTo(nearest);
    if (distance < closest) {
      closest = distance;
      closestLabel = entry.label;
    }
  }
  return { distance: closest, label: closestLabel };
}

function distancePointToSegment(point, start, end) {
  const dx = end.x - start.x, dy = end.y - start.y, dz = end.z - start.z;
  const lengthSquared = dx * dx + dy * dy + dz * dz;
  if (lengthSquared <= 1e-18) return point.distanceTo(start);
  const t = THREE.MathUtils.clamp(((point.x - start.x) * dx + (point.y - start.y) * dy + (point.z - start.z) * dz) / lengthSquared, 0, 1);
  const x = start.x + t * dx, y = start.y + t * dy, z = start.z + t * dz;
  return Math.hypot(point.x - x, point.y - y, point.z - z);
}

function distanceSquaredBetweenSegments(p0, p1, q0, q1) {
  const ux = p1.x - p0.x, uy = p1.y - p0.y, uz = p1.z - p0.z;
  const vx = q1.x - q0.x, vy = q1.y - q0.y, vz = q1.z - q0.z;
  const wx = p0.x - q0.x, wy = p0.y - q0.y, wz = p0.z - q0.z;
  const a = ux * ux + uy * uy + uz * uz;
  const b = ux * vx + uy * vy + uz * vz;
  const c = vx * vx + vy * vy + vz * vz;
  const d = ux * wx + uy * wy + uz * wz;
  const e = vx * wx + vy * wy + vz * wz;
  const epsilon = 1e-14;
  let s = 0, t = 0;
  if (a <= epsilon && c <= epsilon) return wx * wx + wy * wy + wz * wz;
  if (a <= epsilon) {
    t = THREE.MathUtils.clamp(e / c, 0, 1);
  } else if (c <= epsilon) {
    s = THREE.MathUtils.clamp(-d / a, 0, 1);
  } else {
    const denominator = a * c - b * b;
    if (denominator > epsilon) {
      s = THREE.MathUtils.clamp((b * e - c * d) / denominator, 0, 1);
    }
    t = (b * s + e) / c;
    if (t < 0) {
      t = 0;
      s = THREE.MathUtils.clamp(-d / a, 0, 1);
    } else if (t > 1) {
      t = 1;
      s = THREE.MathUtils.clamp((b - d) / a, 0, 1);
    }
  }
  const dx = wx + s * ux - t * vx;
  const dy = wy + s * uy - t * vy;
  const dz = wz + s * uz - t * vz;
  return dx * dx + dy * dy + dz * dz;
}

function distanceSegmentToTriangle(start, end, triangle, scratch) {
  const direction = scratch.direction.subVectors(end, start);
  const length = direction.length();
  if (length <= 1e-9) {
    triangle.closestPointToPoint(start, scratch.nearest);
    return start.distanceTo(scratch.nearest);
  }
  scratch.ray.origin.copy(start);
  scratch.ray.direction.copy(direction).multiplyScalar(1 / length);
  const intersection = scratch.ray.intersectTriangle(triangle.a, triangle.b, triangle.c, false, scratch.intersection);
  if (intersection && intersection.distanceTo(start) <= length + 1e-7) return 0;

  triangle.closestPointToPoint(start, scratch.nearest);
  let minimumSquared = start.distanceToSquared(scratch.nearest);
  triangle.closestPointToPoint(end, scratch.nearest);
  minimumSquared = Math.min(minimumSquared, end.distanceToSquared(scratch.nearest));
  minimumSquared = Math.min(minimumSquared,
    distanceSquaredBetweenSegments(start, end, triangle.a, triangle.b),
    distanceSquaredBetweenSegments(start, end, triangle.b, triangle.c),
    distanceSquaredBetweenSegments(start, end, triangle.c, triangle.a));
  return Math.sqrt(minimumSquared);
}

function meshClassIds(path) {
  const classes = COLLIDER_CLASSES.filter(({ pattern }) => pattern.test(path)).map(({ id }) => id);
  return classes.length ? classes : ['other-solid'];
}

function meshEdgeKey(position, index, quantum) {
  const x = Math.round(position.getX(index) / quantum), y = Math.round(position.getY(index) / quantum), z = Math.round(position.getZ(index) / quantum);
  return `${x},${y},${z}`;
}

function geometryHasClosedSurface(position, indices) {
  if (indices.length < 12 || indices.length % 3 !== 0) return false;
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < position.count; i++) {
    minX = Math.min(minX, position.getX(i)); maxX = Math.max(maxX, position.getX(i));
    minY = Math.min(minY, position.getY(i)); maxY = Math.max(maxY, position.getY(i));
    minZ = Math.min(minZ, position.getZ(i)); maxZ = Math.max(maxZ, position.getZ(i));
  }
  const quantum = Math.max(1e-7, Math.max(maxX - minX, maxY - minY, maxZ - minZ) * 1e-7);
  const edges = new Map();
  const addEdge = (a, b) => {
    const aKey = meshEdgeKey(position, a, quantum), bKey = meshEdgeKey(position, b, quantum);
    const key = aKey < bKey ? `${aKey}|${bKey}` : `${bKey}|${aKey}`;
    edges.set(key, (edges.get(key) ?? 0) + 1);
  };
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    addEdge(a, b); addEdge(b, c); addEdge(c, a);
  }
  return edges.size > 0 && [...edges.values()].every(count => count === 2);
}

function effectiveVisible(object, root) {
  for (let current = object; current; current = current.parent) {
    if (!current.visible) return false;
    if (current === root) return true;
  }
  return false;
}

function collectPhysicalStage3Specifications(root, coverage) {
  const specs = [];
  root.traverse((object) => {
    if (object.isSprite || object.isPoints || object.isLine) {
      coverage.excludedFxObjects++;
      const name = object.name || object.parent?.name || '(unnamed FX)';
      coverage.excludedFxNames.set(name, (coverage.excludedFxNames.get(name) ?? 0) + 1);
      return;
    }
    if (!object.isMesh) return;
    coverage.meshObjects++;
    const materials = Array.isArray(object.material) ? object.material : [object.material];
    const nonPhysicalReason = materials.some(material => material?.transparent === true ||
      (Number.isFinite(material?.opacity) && material.opacity < .98) || material?.alphaTest > 0 ||
      material?.alphaHash === true || material?.alphaToCoverage === true);
    if (nonPhysicalReason) {
      coverage.excludedTransparentMeshes++;
      const name = object.name || '(unnamed mesh)';
      coverage.excludedTransparentNames.add(name);
      return;
    }
    coverage.opaqueMeshObjects++;
    const geometry = object.geometry;
    const position = geometry?.getAttribute?.('position');
    if (!position) {
      coverage.missingPositionGeometry++;
      coverage.missingGeometryNames.add(object.name || '(unnamed mesh)');
      return;
    }
    const index = geometry.getIndex();
    const elementCount = index?.count ?? position.count;
    const start = Math.ceil(geometry.drawRange.start / 3) * 3;
    const end = Math.min(elementCount, geometry.drawRange.start + geometry.drawRange.count);
    const indices = [];
    for (let offset = start; offset + 2 < end; offset += 3) {
      indices.push(index ? index.getX(offset) : offset,
        index ? index.getX(offset + 1) : offset + 1,
        index ? index.getX(offset + 2) : offset + 2);
    }
    if (!indices.length) {
      coverage.emptyTriangleGeometry++;
      coverage.missingGeometryNames.add(object.name || '(unnamed mesh)');
      return;
    }
    if (!geometry.boundingSphere) geometry.computeBoundingSphere();
    if (!geometry.boundingBox) geometry.computeBoundingBox();
    const ancestors = [];
    for (let current = object; current && current !== root; current = current.parent) {
      if (current.name) ancestors.unshift(current.name);
    }
    const path = ancestors.join('/');
    const label = object.name || `(unnamed under ${path || root.name || 'stage3World'})`;
    const meshPath = path ? `${path}/${label}` : label;
    const classes = meshClassIds(meshPath);
    const triangleIndices = Uint32Array.from(indices);
    const closed = geometryHasClosedSurface(position, triangleIndices);
    if (closed) coverage.closedGeometryObjects++;
    const count = object.isInstancedMesh ? object.count : 1;
    coverage.expectedInstances += count;
    for (const classId of classes) coverage.instancesByClass.set(classId,
      (coverage.instancesByClass.get(classId) ?? 0) + count);
    coverage.triangleInstances ??= 0;
    coverage.triangleInstances += (triangleIndices.length / 3) * count;
    specs.push({ object, geometry, position, triangleIndices, sphere: geometry.boundingSphere,
      bounds: geometry.boundingBox, label, meshPath, classes, count, closed,
      matrix: new THREE.Matrix4(), inverseMatrix: new THREE.Matrix4(), instanceMatrix: new THREE.Matrix4(),
      center: new THREE.Vector3(), scale: new THREE.Vector3(), positionScratch: new THREE.Vector3(),
      quaternionScratch: new THREE.Quaternion(), localPoint: new THREE.Vector3(),
      localRay: new THREE.Ray(), hitPoint: new THREE.Vector3(), hitDistances: [],
      triangle: new THREE.Triangle(), vertexA: new THREE.Vector3(), vertexB: new THREE.Vector3(), vertexC: new THREE.Vector3(),
      visibleInstanceFlags: new Uint8Array(count), instanceRows: new Map(),
    });
  });
  return specs;
}

function pointInsideClosedMesh(specification, matrix, worldPoint) {
  if (!specification.closed) return false;
  specification.inverseMatrix.copy(matrix).invert();
  specification.localPoint.copy(worldPoint).applyMatrix4(specification.inverseMatrix);
  if (!specification.bounds.containsPoint(specification.localPoint)) return false;
  specification.localRay.origin.copy(specification.localPoint);
  specification.localRay.direction.set(1, .371390676, .529117).normalize();
  specification.hitDistances.length = 0;
  for (let i = 0; i < specification.triangleIndices.length; i += 3) {
    specification.vertexA.fromBufferAttribute(specification.position, specification.triangleIndices[i]);
    specification.vertexB.fromBufferAttribute(specification.position, specification.triangleIndices[i + 1]);
    specification.vertexC.fromBufferAttribute(specification.position, specification.triangleIndices[i + 2]);
    if (specification.localRay.intersectTriangle(specification.vertexA, specification.vertexB,
      specification.vertexC, false, specification.hitPoint)) {
      const distance = specification.hitPoint.distanceTo(specification.localPoint);
      if (distance > 1e-7) specification.hitDistances.push(distance);
    }
  }
  specification.hitDistances.sort((a, b) => a - b);
  let uniqueHits = 0, previousDistance = -Infinity;
  for (const distance of specification.hitDistances) {
    if (distance - previousDistance > 1e-5) { uniqueHits++; previousDistance = distance; }
  }
  return uniqueHits % 2 === 1;
}

function cameraNearPlaneRadius(camera) {
  const halfHeight = camera.near * Math.tan(THREE.MathUtils.degToRad(camera.fov) * .5);
  const halfWidth = halfHeight * camera.aspect;
  return Math.hypot(camera.near, halfHeight, halfWidth);
}

function addViolationInterval(row, startTime, endTime, nearPlaneBound, centerDistance, time) {
  const previous = row.breachIntervals.at(-1);
  if (previous && startTime <= previous.endTime + 1 / FRAME_RATE + 1e-8) {
    previous.endTime = Math.max(previous.endTime, endTime);
    if (nearPlaneBound < previous.minimumNearPlaneBound) {
      Object.assign(previous, { minimumNearPlaneBound: nearPlaneBound, centerDistance, minimumAtTime: time });
    }
  } else row.breachIntervals.push({ startTime, endTime, minimumNearPlaneBound: nearPlaneBound,
    centerDistance, minimumAtTime: time });
}

function scanPhysicalClearance(scene, colliderRoot, window, failures, section = 'Stage 3') {
  const coverage = {
    meshObjects: 0, opaqueMeshObjects: 0, expectedInstances: 0, visibleInstancesMeasured: 0,
    excludedFxObjects: 0, excludedFxNames: new Map(), excludedTransparentMeshes: 0, excludedTransparentNames: new Set(),
    missingPositionGeometry: 0, emptyTriangleGeometry: 0, missingGeometryNames: new Set(),
    closedGeometryObjects: 0, visibilityFlips: 0, invisibleInstanceSamples: 0, visibilityHistory: new Map(),
    instancesByClass: new Map(), triangleInstances: 0,
  };
  const report = { status: 'PASS', window, thresholdMeters: CAMERA_CLEARANCE_METERS,
    samplingHz: FRAME_RATE, method: 'Exact segment-to-triangle distance for each 60 Hz camera-center sweep segment, with a conservative camera near-plane envelope subtracted. Camera-center containment is ray-parity tested for watertight opaque colliders.',
    coverage, classMinima: {}, meshMinima: [], violations: [], minimum: null };
  if (!colliderRoot) {
    recordFailure(failures, `physical ${section} clearance cannot be measured because its collider root is missing`);
    report.status = 'FAIL';
    return report;
  }
  const firstFrame = Math.ceil(window.start * FRAME_RATE - 1e-9);
  const lastFrame = Math.floor(window.end * FRAME_RATE + 1e-9);
  if (lastFrame < firstFrame) {
    recordFailure(failures, `physical ${section} clearance window ${window.start}:${window.end} contains no 60 Hz samples`);
    report.status = 'FAIL';
    return report;
  }
  report.firstFrame = firstFrame;
  report.lastFrame = lastFrame;
  report.sampledFrames = lastFrame - firstFrame + 1;
  const specifications = collectPhysicalStage3Specifications(colliderRoot, coverage);
  report.coverage.geometrySpecifications = specifications.length;
  const matrix = new THREE.Matrix4(), instanceMatrix = new THREE.Matrix4();
  const currentPoint = new THREE.Vector3(), previousPoint = new THREE.Vector3();
  const nearest = new THREE.Vector3();
  const segmentScratch = { direction: new THREE.Vector3(), ray: new THREE.Ray(new THREE.Vector3(), new THREE.Vector3()),
    intersection: new THREE.Vector3(), nearest: new THREE.Vector3() };
  let previousTime = null, previousNearRadius = 0;
  let maximumNearPlaneRadius = 0;

  for (let frame = firstFrame; frame <= lastFrame; frame++) {
    const time = frame / FRAME_RATE;
    scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
    scene.world.updateMatrixWorld(true);
    currentPoint.copy(scene.camera.position);
    const currentNearRadius = cameraNearPlaneRadius(scene.camera);
    maximumNearPlaneRadius = Math.max(maximumNearPlaneRadius, currentNearRadius);
    const intervalStart = previousTime === null ? time : previousTime;
    const intervalEnd = time;
    const startPoint = previousTime === null ? currentPoint : previousPoint;
    const sweptNearRadius = Math.max(previousNearRadius, currentNearRadius);
    const decisionClearance = CAMERA_CLEARANCE_METERS + sweptNearRadius;

    for (const specification of specifications) {
      const visible = effectiveVisible(specification.object, colliderRoot);
      const priorVisible = coverage.visibilityHistory.get(specification.object.uuid);
      if (priorVisible !== undefined && priorVisible !== visible) coverage.visibilityFlips++;
      coverage.visibilityHistory.set(specification.object.uuid, visible);
      if (!visible) {
        coverage.invisibleInstanceSamples += specification.count;
        continue;
      }

      for (let instanceIndex = 0; instanceIndex < specification.count; instanceIndex++) {
        matrix.copy(specification.object.matrixWorld);
        if (specification.object.isInstancedMesh) {
          specification.object.getMatrixAt(instanceIndex, instanceMatrix);
          matrix.multiply(instanceMatrix);
        }
        if (!specification.visibleInstanceFlags[instanceIndex]) {
          specification.visibleInstanceFlags[instanceIndex] = 1;
          coverage.visibleInstancesMeasured++;
        }
        specification.center.copy(specification.sphere.center).applyMatrix4(matrix);
        matrix.decompose(specification.positionScratch, specification.quaternionScratch, specification.scale);
        const radius = specification.sphere.radius * Math.max(Math.abs(specification.scale.x),
          Math.abs(specification.scale.y), Math.abs(specification.scale.z));
        const lowerBound = Math.max(0, distancePointToSegment(specification.center, startPoint, currentPoint) - radius);
        let row = specification.instanceRows.get(instanceIndex);
        if (row && lowerBound >= row.minimumCenterDistance && lowerBound >= decisionClearance) continue;

        let segmentDistance = Infinity;
        for (let i = 0; i < specification.triangleIndices.length; i += 3) {
          specification.vertexA.fromBufferAttribute(specification.position, specification.triangleIndices[i]).applyMatrix4(matrix);
          specification.vertexB.fromBufferAttribute(specification.position, specification.triangleIndices[i + 1]).applyMatrix4(matrix);
          specification.vertexC.fromBufferAttribute(specification.position, specification.triangleIndices[i + 2]).applyMatrix4(matrix);
          specification.triangle.set(specification.vertexA, specification.vertexB, specification.vertexC);
          segmentDistance = Math.min(segmentDistance, distanceSegmentToTriangle(startPoint, currentPoint,
            specification.triangle, segmentScratch));
          if (segmentDistance === 0) break;
        }
        const startInside = pointInsideClosedMesh(specification, matrix, startPoint);
        const endInside = pointInsideClosedMesh(specification, matrix, currentPoint);
        const contained = startInside || endInside;
        if (contained) segmentDistance = 0;
        const nearPlaneBound = Math.max(0, segmentDistance - sweptNearRadius);
        row ??= { instanceIndex, meshPath: specification.meshPath, label: specification.label,
          classes: specification.classes, minimumCenterDistance: Infinity, minimumNearPlaneBound: Infinity,
          minimumAtTime: null, minimumSweep: null, minimumNearPlaneCenterDistance: null,
          minimumNearPlaneTime: null, centerContained: false, breachIntervals: [] };
        if (segmentDistance < row.minimumCenterDistance) {
          row.minimumCenterDistance = segmentDistance;
          row.minimumAtTime = (intervalStart + intervalEnd) * .5;
          row.minimumSweep = { startTime: intervalStart, endTime: intervalEnd };
        }
        if (nearPlaneBound < row.minimumNearPlaneBound) {
          row.minimumNearPlaneBound = nearPlaneBound;
          row.minimumNearPlaneCenterDistance = segmentDistance;
          row.minimumNearPlaneTime = (intervalStart + intervalEnd) * .5;
        }
        if (contained) row.centerContained = true;
        if (nearPlaneBound < CAMERA_CLEARANCE_METERS) addViolationInterval(row, intervalStart, intervalEnd,
          nearPlaneBound, segmentDistance, (intervalStart + intervalEnd) * .5);
        specification.instanceRows.set(instanceIndex, row);
      }
    }
    previousPoint.copy(currentPoint);
    previousTime = time;
    previousNearRadius = currentNearRadius;
  }

  coverage.unmeasuredVisibleInstances = Math.max(0, coverage.expectedInstances - coverage.visibleInstancesMeasured);
  coverage.invisibleMeshPaths = specifications.filter(specification => !coverage.visibilityHistory.get(specification.object.uuid))
    .map(specification => specification.meshPath);
  report.maximumNearPlaneRadiusMeters = maximumNearPlaneRadius;
  const perMesh = new Map();
  const perClass = new Map([...COLLIDER_CLASSES.map(({ id }) => id), 'other-solid'].map(id => [id, { instances: coverage.instancesByClass.get(id) ?? 0,
    minimumNearPlaneBound: Infinity, minimumCenterDistance: Infinity, mesh: null, instance: null, time: null }]));
  const violationRows = [];
  for (const specification of specifications) {
    let meshResult = perMesh.get(specification.meshPath);
    if (!meshResult) {
      meshResult = { mesh: specification.meshPath, label: specification.label, classes: specification.classes,
        minimumNearPlaneBound: Infinity, minimumCenterDistance: Infinity, instance: null, time: null, violationIntervals: [] };
      perMesh.set(specification.meshPath, meshResult);
    }
    for (const row of specification.instanceRows.values()) {
      if (row.minimumNearPlaneBound < meshResult.minimumNearPlaneBound) {
        Object.assign(meshResult, { minimumNearPlaneBound: row.minimumNearPlaneBound,
          minimumCenterDistance: row.minimumNearPlaneCenterDistance, instance: specification.object.isInstancedMesh ? row.instanceIndex : null,
          time: row.minimumNearPlaneTime });
      }
      for (const classId of row.classes) {
        const summary = perClass.get(classId);
        if (row.minimumNearPlaneBound < summary.minimumNearPlaneBound) {
          Object.assign(summary, { minimumNearPlaneBound: row.minimumNearPlaneBound,
            minimumCenterDistance: row.minimumNearPlaneCenterDistance, mesh: row.label,
            instance: specification.object.isInstancedMesh ? row.instanceIndex : null, time: row.minimumNearPlaneTime });
        }
      }
      for (const interval of row.breachIntervals) {
        const item = { mesh: row.label, meshPath: row.meshPath, classes: row.classes,
          instance: specification.object.isInstancedMesh ? row.instanceIndex : null,
          minimumCenterDistance: interval.centerDistance, minimumNearPlaneBound: interval.minimumNearPlaneBound,
          minimumAtTime: interval.minimumAtTime, startTime: interval.startTime, endTime: interval.endTime,
          centerContained: row.centerContained };
        violationRows.push(item);
        meshResult.violationIntervals.push({ startTime: interval.startTime, endTime: interval.endTime,
          instance: item.instance, nearPlaneBound: item.minimumNearPlaneBound });
      }
    }
  }

  report.classMinima = Object.fromEntries([...perClass].map(([id, summary]) => [id, {
    ...summary,
    minimumNearPlaneBound: Number.isFinite(summary.minimumNearPlaneBound) ? summary.minimumNearPlaneBound : null,
    minimumCenterDistance: Number.isFinite(summary.minimumCenterDistance) ? summary.minimumCenterDistance : null,
    status: summary.instances > 0 && Number.isFinite(summary.minimumNearPlaneBound) ? 'measured' : 'undefined',
  }]));
  report.meshMinima = [...perMesh.values()].map(item => ({ ...item,
    minimumNearPlaneBound: Number.isFinite(item.minimumNearPlaneBound) ? item.minimumNearPlaneBound : null,
    minimumCenterDistance: Number.isFinite(item.minimumCenterDistance) ? item.minimumCenterDistance : null,
    status: Number.isFinite(item.minimumNearPlaneBound) ? 'measured' : 'undefined',
  })).sort((a, b) => (a.minimumNearPlaneBound ?? Infinity) - (b.minimumNearPlaneBound ?? Infinity));
  report.violations = violationRows.sort((a, b) => a.minimumNearPlaneBound - b.minimumNearPlaneBound);
  report.minimum = report.meshMinima[0] ?? null;

  const coverageFailures = [];
  if (!specifications.length) coverageFailures.push('no opaque mesh colliders were collected');
  if (coverage.missingPositionGeometry) coverageFailures.push(`${coverage.missingPositionGeometry} opaque mesh(es) have no position geometry`);
  if (coverage.emptyTriangleGeometry) coverageFailures.push(`${coverage.emptyTriangleGeometry} opaque mesh(es) have no drawable triangles`);
  if (coverage.unmeasuredVisibleInstances) coverageFailures.push(`${coverage.unmeasuredVisibleInstances} visible physical collider instance(s) were not measured`);
  for (const { id } of section === 'Stage 3' ? COLLIDER_CLASSES : []) {
    const summary = perClass.get(id);
    if (!summary?.instances) coverageFailures.push(`Stage 3 physical clearance class '${id}' has no collected colliders`);
    else if (!Number.isFinite(summary.minimumNearPlaneBound)) coverageFailures.push(`Stage 3 physical clearance class '${id}' has undefined clearance`);
  }
  if (coverageFailures.length) {
    report.status = 'FAIL';
    for (const reason of coverageFailures) recordFailure(failures, `physical ${section} clearance coverage: ${reason}`);
  }
  if (coverage.visibilityFlips) recordFailure(failures,
    `${coverage.visibilityFlips} physical ${section} mesh visibility state flip(s) occurred during clearance scope ${window.start.toFixed(2)}–${window.end.toFixed(2)}s`);
  if (report.violations.length) {
    report.status = 'FAIL';
    for (const item of report.violations) {
      const range = `${item.startTime.toFixed(5)}–${item.endTime.toFixed(5)}s`;
      recordFailure(failures, `${section} physical clearance ${item.minimumNearPlaneBound.toFixed(6)}m (near-plane bound; center ${item.minimumCenterDistance.toFixed(6)}m) is below ${CAMERA_CLEARANCE_METERS}m at ${item.minimumAtTime.toFixed(5)}s during ${range} near ${item.mesh}${item.instance === null ? '' : `, instance ${item.instance}`}`);
    }
  }
  return report;
}

function distanceToObbs(point, specifications, matrix, instanceMatrix) {
  let closest = Infinity;
  let closestLabel = 'none';
  for (const specification of specifications) {
    const obb = currentObb(specification, matrix, instanceMatrix);
    const local = point.clone().sub(obb.center).applyQuaternion(obb.quaternion.clone().invert());
    const dx = Math.max(0, Math.abs(local.x) - obb.half.x);
    const dy = Math.max(0, Math.abs(local.y) - obb.half.y);
    const dz = Math.max(0, Math.abs(local.z) - obb.half.z);
    const distance = Math.hypot(dx, dy, dz);
    if (distance < closest) {
      closest = distance;
      closestLabel = obb.label;
    }
  }
  return { distance: closest, label: closestLabel };
}

function resolveClearanceObjects(excavator, entries) {
  if (!Array.isArray(entries)) return [];
  return entries.map((entry) => typeof entry === 'string'
    ? excavator.getObjectByName(entry)
    : entry).filter((object) => object?.isObject3D);
}

function countAlphaHash(object) {
  const materials = Array.isArray(object.material) ? object.material : [object.material];
  return materials.some((material) => material?.alphaHash === true);
}

function trackedSubtrees(world) {
  return ['stage3World', 'stage2MegaExcavator', 'megaPedestal']
    .map((name) => world.getObjectByName(name))
    .filter(Boolean);
}

function farthestStage3Corner(camera, bounds) {
  camera.updateMatrixWorld(true);
  if (bounds.isEmpty()) return 0;
  return Math.max(...boxCorners(bounds).map((corner) => corner.distanceTo(camera.position)));
}

function samplePath() {
  const camera = new THREE.PerspectiveCamera(42, CHECK_ASPECT, .072, 4100);
  const samples = [];
  const frameCount = Math.round(PATH_END * FRAME_RATE);
  let nanPoses = 0;
  for (let frame = 0; frame <= frameCount; frame++) {
    const time = frame / FRAME_RATE;
    seekHaulCamera(camera, time, CHECK_ASPECT);
    camera.updateMatrixWorld(true);
    if (!finiteCameraPose(camera)) nanPoses++;
    samples.push({
      time,
      position: camera.position.clone(),
      quaternion: camera.quaternion.clone().normalize(),
      fov: camera.fov,
    });
  }

  const secondDifferences = new Array(samples.length).fill(null);
  let maxPositionStep = 0;
  let maxVelocityChange = 0;
  let maxQuaternionAngle = 0;
  for (let index = 1; index < samples.length; index++) {
    const step = samples[index].position.distanceTo(samples[index - 1].position);
    if (samples[index].time >= 14.4) maxPositionStep = Math.max(maxPositionStep, step);
    const dot = Math.abs(samples[index].quaternion.dot(samples[index - 1].quaternion));
    const angle = 2 * Math.acos(THREE.MathUtils.clamp(dot, -1, 1));
    if (samples[index].time >= 14.4) maxQuaternionAngle = Math.max(maxQuaternionAngle, angle);
    if (index >= 2) {
      const second = samples[index].position.clone()
        .sub(samples[index - 1].position.clone().multiplyScalar(2))
        .add(samples[index - 2].position).length();
      secondDifferences[index] = second;
      if (samples[index].time >= 14.4) maxVelocityChange = Math.max(maxVelocityChange, second);
    }
  }

  const spikes = [];
  const firstRelevant = Math.ceil(15.15 * FRAME_RATE);
  for (let index = Math.max(2, firstRelevant); index < samples.length; index++) {
    if (samples[index].time > PATH_END || secondDifferences[index] === null) continue;
    const nearby = [];
    for (let neighbor = Math.max(2, index - 10); neighbor <= Math.min(samples.length - 1, index + 10); neighbor++) {
      if (neighbor !== index && secondDifferences[neighbor] !== null) nearby.push(secondDifferences[neighbor]);
    }
    const localMedian = median(nearby);
    if (secondDifferences[index] > localMedian * 3) {
      spikes.push({ time: samples[index].time, value: secondDifferences[index], median: localMedian });
    }
  }
  return { samples, nanPoses, maxPositionStep, maxVelocityChange, maxQuaternionAngle, spikes };
}

function recordFailure(failures, message) {
  failures.push(message);
  console.log(`FAIL ${message}`);
}

function checkQuarryGravity(world, failures) {
  const axes = [
    ['stage2MegaExcavator', 1], ['megaTripleWheels', 1], ['stage2ExcavatorMasts', 1], ['megaPedestal', 1],
    ['megaPedestal gallery snow crust 1.5', 2],
    ['megaPedestal gallery snow crust 5.65', 2],
    ['megaPedestal gallery snow crust 9.55', 2],
    ['stage2WheelL', 2, true], ['stage2WheelM', 2, true], ['stage2WheelR', 2, true],
    ['stage3LevelStagingDeck', 1], ['stage3GantryUprights', 1],
    ['stage3GantryLevelCrossbeams', 1], ['stage3LevelCanyonBridge', 1],
    ['stage3ViaductLevelSlabs', 1], ['stage3ViaductVerticalPiers', 1],
  ];
  const direction = new THREE.Vector3();
  const instance = new THREE.Matrix4();
  let maxTilt = 0;
  for (const [name, column, horizontal] of axes) {
    const object = world.getObjectByName(name);
    if (!object) {
      recordFailure(failures, `missing quarry gravity anchor ${name}`);
      continue;
    }
    const count = object.isInstancedMesh ? object.count : 1;
    for (let index = 0; index < count; index++) {
      const matrix = object.isInstancedMesh
        ? instance.fromArray(object.instanceMatrix.array, 16 * index).premultiply(object.matrixWorld)
        : object.matrixWorld;
      direction.setFromMatrixColumn(matrix, column).normalize();
      const tilt = horizontal ? Math.abs(direction.y) : Math.hypot(direction.x, direction.z);
      maxTilt = Math.max(maxTilt, tilt);
      if (tilt > 1e-6) recordFailure(failures, `${name} instance ${index} is tilted away from its world axis`);
    }
  }
  console.log(`Quarry gravity alignment anchors=${axes.length} maxError=${THREE.MathUtils.radToDeg(Math.asin(maxTilt)).toFixed(6)}deg`);
}

function checkRevealTerrainContact(world, failures) {
  const targets = [
    ['stage2RevealReturnBoom', 'clearance', .65],
    ['stage2RevealWheelBoom', 'clearance', .65],
    ['stage2RevealDeckBraces', 'clearance', .5],
    ['stage2ExcavatorMasts-plates', 'footing', .30],
    ['stage2Crawler-plates', 'footing', .30],
  ];
  const bounds = new THREE.Box3();
  const parts = targets.flatMap(([name, mode, limit]) => {
    const root = world.getObjectByName(name);
    if (!root) {
      recordFailure(failures, `missing terrain contact geometry '${name}'`);
      return [];
    }
    const boxes = collectObbSpecifications([root]);
    if (!boxes.length) recordFailure(failures, `no box geometry in terrain contact group '${name}'`);
    bounds.union(new THREE.Box3().setFromObject(root));
    return [{ name, mode, limit, boxes, root, matrixAtBuild: root.matrixWorld.clone() }];
  });
  if (bounds.isEmpty()) return parts;
  const heightAt = terrainHeightSampler(world, bounds.expandByScalar(1));
  const instance = new THREE.Matrix4(), matrix = new THREE.Matrix4(), point = new THREE.Vector3();
  for (const { name, mode, limit, boxes } of parts) {
    let minGap = Infinity, maxGap = -Infinity, worstPoint = null, missing = 0, sampleCount = 0;
    for (const { object, instanceIndex, bounds: box } of boxes) {
      if (object.isInstancedMesh) {
        object.getMatrixAt(instanceIndex, instance);
        matrix.multiplyMatrices(object.matrixWorld, instance);
      } else matrix.copy(object.matrixWorld);
      const min = box.min.toArray(), max = box.max.toArray();
      const stride = [0, 1, 2].map(axis => Math.max(1, Math.ceil((max[axis] - min[axis])
        * Math.hypot(...matrix.elements.slice(4 * axis, 4 * axis + 3)) / .45)));
      const faces = mode === 'footing' ? [[1, 0]] : [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]];
      for (const [axis, side] of faces) {
        const u = (axis + 1) % 3, v = (axis + 2) % 3;
        const local = min.slice();
        local[axis] = side ? max[axis] : min[axis];
        for (let i = 0; i <= stride[u]; i++) for (let j = 0; j <= stride[v]; j++) {
          local[u] = THREE.MathUtils.lerp(min[u], max[u], i / stride[u]);
          local[v] = THREE.MathUtils.lerp(min[v], max[v], j / stride[v]);
          point.fromArray(local).applyMatrix4(matrix);
          const ground = heightAt(point.x, point.z);
          sampleCount++;
          if (!Number.isFinite(ground)) { missing++; continue; }
          const gap = point.y - ground;
          if (gap < minGap) { minGap = gap; worstPoint = point.clone(); }
          maxGap = Math.max(maxGap, gap);
        }
      }
    }
    const passes = missing === 0 && Number.isFinite(minGap)
      && (mode === 'clearance' ? minGap >= limit : minGap >= -limit && maxGap <= limit);
    console.log(`Terrain ${mode} ${name} samples=${sampleCount} min=${minGap.toFixed(3)}m max=${maxGap.toFixed(3)}m`
      + ` at=(${worstPoint?.toArray().map(value => value.toFixed(2)).join(',') ?? 'unavailable'})`
      + ` limit=${limit.toFixed(2)}m missing=${missing} ${passes ? 'PASS' : 'FAIL'}`);
    if (!passes) recordFailure(failures, `terrain ${mode} fails for ${name}`);
  }
  return parts;
}

function checkTurntableApron(world, failures) {
  const apron = world.getObjectByName('stage2TurntableLowerApron');
  const rows = apron?.userData.terrainSections;
  if (!rows?.length || rows.length < 2) {
    recordFailure(failures, 'the independent turntable apron is missing its terrain sections');
    return;
  }
  const bounds = new THREE.Box3().setFromObject(apron).expandByScalar(1);
  const heightAt = terrainHeightSampler(world, bounds);
  const sections = rows.map(row => row.map(p => apron.localToWorld(new THREE.Vector3(...p))));
  const sides = sections[0].length, half = sides / 2;
  let minTop = Infinity, maxFoot = -Infinity, count = 0, missing = 0;
  let topAt, footAt;
  const a = new THREE.Vector3(), b = new THREE.Vector3();
  for (let i = 1; i < sections.length; i++) for (let j = 1; j < half; j++) {
    const left = sections[i - 1], right = sections[i];
    const radialSteps = Math.ceil(left[j - 1].distanceTo(left[j]) / .45);
    const arcSteps = Math.ceil(left[j].distanceTo(right[j]) / .45);
    for (let u = 0; u <= arcSteps; u++) for (let v = 0; v <= radialSteps; v++) {
      const gap = (k, l) => {
        a.copy(left[k]).lerp(right[k], u / arcSteps);
        b.copy(left[l]).lerp(right[l], u / arcSteps);
        a.lerp(b, v / radialSteps);
        const ground = heightAt(a.x, a.z);
        if (!Number.isFinite(ground)) { missing++; return NaN; }
        return a.y - ground;
      };
      const top = gap(j - 1, j);
      if (top < minTop) { minTop = top; topAt = a.toArray(); }
      const foot = gap(sides - j, sides - 1 - j);
      if (foot > maxFoot) { maxFoot = foot; footAt = a.toArray(); }
      count++;
    }
  }
  const passes = missing === 0 && minTop >= .30 && maxFoot <= .16;
  const coords = point => point?.map(x => x.toFixed(2)).join(',') ?? 'unavailable';
  console.log(`Terrain contact stage2TurntableLowerApron pairs=${count} minTop=${minTop.toFixed(3)}m`
    + ` at=(${coords(topAt)}) maxFoundationGap=${maxFoot.toFixed(3)}m at=(${coords(footAt)})`
    + ` missing=${missing} ${passes ? 'PASS' : 'FAIL'}`);
  if (!passes) recordFailure(failures, 'the turntable apron top or foundation fails the terrain contact check');
}

export async function runContinuityChecks({ clearanceWindow = null } = {}) {
  const failures = [];
  const legacyClearanceWindow = clearanceWindow ?? { ...DEFAULT_CLEARANCE_WINDOW };
  const physicalClearanceWindow = clearanceWindow ?? { ...DEFAULT_PHYSICAL_STAGE3_WINDOW };
  const legacyDisplayWindow = `${legacyClearanceWindow.start.toFixed(2)}–${legacyClearanceWindow.end.toFixed(2)}`;
  const physicalDisplayWindow = `${physicalClearanceWindow.start.toFixed(2)}–${physicalClearanceWindow.end.toFixed(2)}`;
  console.log('Continuity acceptance checks');
  console.log(`Legacy clearance scope=${legacyDisplayWindow}s; all-solid Stage 3 coverage=${physicalDisplayWindow}s; threshold=${CAMERA_CLEARANCE_METERS}m`);

  const topology = await inspectFilmTopology();
  if (topology.error) {
    recordFailure(failures, topology.error);
  } else {
    const overlapping = topology.joins
      .map((join, index) => join ? { index, start: join[0], end: join[1] } : { index, invalid: true })
      .filter((join) => join.invalid || (join.end >= 14.0 && join.start <= 24.80));
    console.log(`Film topology scenes=${topology.sceneCount} joins=${topology.joins.length} transitionModes=${topology.transitionCount} windowsInside[14.00,24.80]=${overlapping.map((join) => join.invalid ? `join${join.index}:unresolved` : `join${join.index}:${join.start.toFixed(3)}-${join.end.toFixed(3)}`).join(',') || 'none'}`);
    if (topology.sceneCount !== 4) recordFailure(failures, `film.js has ${topology.sceneCount} scenes, expected 4`);
    if (topology.joins.some((join) => join === null)) recordFailure(failures, 'one or more film.js join endpoints could not be resolved to numbers');
    if (overlapping.length) recordFailure(failures, `${overlapping.length} join window(s) intersect [14.00,24.80]`);
    if (topology.transitionCount !== topology.joins.length) recordFailure(failures, 'transitionModes count does not match join count');
  }

  const path = samplePath();
  console.log(`Camera path samples=${path.samples.length} fps=${FRAME_RATE} maxStep14.40+=${path.maxPositionStep.toFixed(6)}m maxSecondDifference14.40+=${path.maxVelocityChange.toFixed(6)}m/frame^2 maxQuaternionStep14.40+=${THREE.MathUtils.radToDeg(path.maxQuaternionAngle).toFixed(6)}deg NaNPoses=${path.nanPoses} spikes15.15+=${path.spikes.length}`);
  for (const spike of path.spikes.slice(0, 12)) {
    console.log(`  acceleration-spike t=${spike.time.toFixed(5)}s value=${spike.value.toFixed(8)} localMedian=${spike.median.toFixed(8)}m/frame^2`);
  }
  if (path.nanPoses) recordFailure(failures, `${path.nanPoses} camera pose sample(s) contain NaN or infinity`);
  if (path.spikes.length) recordFailure(failures, `${path.spikes.length} second-difference spike(s) exceed 3x the local +/-10-frame median`);
  for (const failure of checkDollyMotion().failures) recordFailure(failures, failure);

  const rollTimes = [19.50, 19.88, 20.16, 20.68, 21.08, 21.50, 22.16, 22.66, 23.55, 24.55];
  const rollCamera = new THREE.PerspectiveCamera(42, CHECK_ASPECT, .072, 4100);
  const rollRows = [];
  for (const time of rollTimes) {
    seekHaulCamera(rollCamera, time, CHECK_ASPECT);
    rollRows.push(`${time.toFixed(2)}s=${cameraRollDeg(rollCamera).toFixed(3)}deg`);
  }
  console.log(`Camera roll (negative = horizon \\): ${rollRows.join(' ')}`);

  let built;
  try {
    built = buildHeadlessHaulScene();
  } catch (error) {
    recordFailure(failures, `headless haul scene construction failed: ${error.stack ?? error}`);
  }

  if (built) {
    const { scene, restoreDocument } = built;
    try {
      const stage3World = scene.world.getObjectByName('stage3World');
      const excavator = scene.world.getObjectByName('stage2MegaExcavator');
      const pedestal = scene.world.getObjectByName('megaPedestal');
      if (!stage3World) recordFailure(failures, 'haul world is missing group stage3World');
      if (!excavator) recordFailure(failures, 'haul world is missing group stage2MegaExcavator');
      if (!pedestal || pedestal.parent !== excavator?.parent) {
        recordFailure(failures, 'the turntable does not have an independent quarry transform');
      }
      checkQuarryGravity(scene.world, failures);
      const terrainContact = checkRevealTerrainContact(scene.world, failures);
      checkTurntableApron(scene.world, failures);

      const wheels = resolveWheelObjects(excavator, true);
      for (const wheel of wheels) {
        if (!wheel.object) recordFailure(failures, `missing stage2 wheel ${wheel.requiredName}`);
        else if (!wheel.clearance) recordFailure(failures, `${wheel.requiredName}.userData.clearance must contain radius and halfWidth`);
      }

      const clearanceContract = excavator?.userData?.clearance;
      const strutObjects = resolveClearanceObjects(excavator, clearanceContract?.struts);
      const hullObjects = resolveClearanceObjects(excavator, clearanceContract?.hull);
      if (!strutObjects.length || !hullObjects.length) {
        recordFailure(failures, 'stage2MegaExcavator.userData.clearance must list the strut and hull collider meshes');
      }
      const strutSpecifications = collectObbSpecifications(strutObjects);
      const hullSpecifications = collectTriangleSpecifications(hullObjects);
      const bridgeParts = ['stage3StagingPavement', 'stage3GantryUprights', 'stage3GantryLevelCrossbeams',
        'stage3OctagonalHead', 'stage3ViaductLevelSlabs', 'stage3ViaductVerticalPiers',
        'stage3ForeParapetAndCatwalk', 'stage3ForeParapetSnow', 'stage3TwinBeaconPosts'];
      const bridgeSpecifications = collectObbSpecifications(resolveClearanceObjects(scene.world, bridgeParts));
      const retainingShell = collectTriangleSpecifications(resolveClearanceObjects(scene.world,
        ['stage3GlacisRetainingFoundation']));
      const turntableApron = collectTriangleSpecifications(resolveClearanceObjects(scene.world,
        ['stage2TurntableFoundationLedge']));
      if (!strutSpecifications.length) recordFailure(failures, 'could not build strut OBB specifications from clearance.struts');
      if (!hullSpecifications.length) recordFailure(failures, 'could not build hull triangles from clearance.hull');
      if (!bridgeSpecifications.length) recordFailure(failures, 'could not build deck and gantry clearance boxes');
      if (!retainingShell.length) recordFailure(failures, 'could not build the foreground retaining shell clearance mesh');
      if (!turntableApron.length) recordFailure(failures, 'could not build the turntable apron clearance mesh');
      console.log(`Clearance contract strutOBBs=${strutSpecifications.length} hullTriangles=${hullSpecifications.length} bridgeOBBs=${bridgeSpecifications.length}`);

      const minima = new Map(['wheels', 'struts', 'hull', 'bridge and gantry', 'retaining shell', 'turntable apron'].map((name) => [name, {
        distance: Infinity,
        time: null,
        label: 'none',
      }]));
      const matrix = new THREE.Matrix4();
      const instanceMatrix = new THREE.Matrix4();
      const wheelOrigins = wheels.filter(wheel => wheel.object).map(wheel => ({
        role: wheel.role, object: wheel.object, start: null, maxTravel: 0,
      }));
      const wheelPosition = new THREE.Vector3();
      const snowSlope = { gap: Infinity, time: null };
      const firstFrame = Math.ceil(legacyClearanceWindow.start * FRAME_RATE - 1e-9);
      const lastFrame = Math.floor(legacyClearanceWindow.end * FRAME_RATE + 1e-9);
      const movingContact = new Set();
      for (let frame = firstFrame; frame <= lastFrame; frame++) {
        const time = frame / FRAME_RATE;
        scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
        scene.world.updateMatrixWorld(true);
        for (const { name, root, matrixAtBuild } of terrainContact) {
          if (!root.matrixWorld.equals(matrixAtBuild)) movingContact.add(name);
        }
        const point = scene.camera.position;
        if (time >= 13.0 && time <= 15.60) {
          const gap = point.y - yardHeight(point.x, point.z);
          if (gap < snowSlope.gap) Object.assign(snowSlope, { gap, time });
        }
        updateTriangles(hullSpecifications, matrix, instanceMatrix);
        for (const wheel of wheels) {
          if (!wheel.object || !wheel.clearance) continue;
          const distance = distanceToWheelDisc(point, wheel.object, wheel.clearance);
          const minimum = minima.get('wheels');
          if (distance < minimum.distance) Object.assign(minimum, { distance, time, label: wheel.requiredName });
        }
        const strutDistance = distanceToObbs(point, strutSpecifications, matrix, instanceMatrix);
        const strutMinimum = minima.get('struts');
        if (strutDistance.distance < strutMinimum.distance) {
          Object.assign(strutMinimum, { distance: strutDistance.distance, time, label: strutDistance.label });
        }
        const hullDistance = distanceToTriangles(point, hullSpecifications);
        const hullMinimum = minima.get('hull');
        if (hullDistance.distance < hullMinimum.distance) {
          Object.assign(hullMinimum, { distance: hullDistance.distance, time, label: hullDistance.label });
        }
        const bridgeDistance = distanceToObbs(point, bridgeSpecifications, matrix, instanceMatrix);
        const bridgeMinimum = minima.get('bridge and gantry');
        if (bridgeDistance.distance < bridgeMinimum.distance) {
          Object.assign(bridgeMinimum, { distance: bridgeDistance.distance, time, label: bridgeDistance.label });
        }
        updateTriangles(retainingShell, matrix, instanceMatrix);
        const shellDistance = distanceToTriangles(point, retainingShell);
        const shellMinimum = minima.get('retaining shell');
        if (shellDistance.distance < shellMinimum.distance) {
          Object.assign(shellMinimum, { distance: shellDistance.distance, time, label: shellDistance.label });
        }
        updateTriangles(turntableApron, matrix, instanceMatrix);
        const apronDistance = distanceToTriangles(point, turntableApron);
        const apronMinimum = minima.get('turntable apron');
        if (apronDistance.distance < apronMinimum.distance) {
          Object.assign(apronMinimum, { distance: apronDistance.distance, time, label: apronDistance.label });
        }

        for (const anchor of wheelOrigins) {
          anchor.object.getWorldPosition(wheelPosition);
          anchor.start ??= wheelPosition.clone();
          anchor.maxTravel = Math.max(anchor.maxTravel, wheelPosition.distanceTo(anchor.start));
        }
      }
      for (const name of movingContact) recordFailure(failures, `terrain contact member '${name}' moved during the passage`);
      if (legacyClearanceWindow.start <= 15.60 && legacyClearanceWindow.end >= 13.0) {
        console.log(`Minimum vertical clearance to the snow slope within ${legacyDisplayWindow}s=${Number.isFinite(snowSlope.gap) ? `${snowSlope.gap.toFixed(3)}m t=${snowSlope.time?.toFixed(5)}s` : 'unavailable'}`);
      } else {
        console.log(`Vertical snow-slope clearance not applicable to ${legacyDisplayWindow}s (legacy check covers 13.00–15.60s).`);
      }
      if (legacyClearanceWindow.start <= 15.60 && legacyClearanceWindow.end >= 13.0 && (!Number.isFinite(snowSlope.gap) || snowSlope.gap < 6)) {
        recordFailure(failures, 'camera vertical clearance to the fore-slope is below 6m or could not be measured');
      }
      for (const [category, minimum] of minima) {
        const measured = Number.isFinite(minimum.distance);
        console.log(`Minimum camera clearance ${legacyDisplayWindow}s ${category}=${measured ? `${minimum.distance.toFixed(8)}m t=${minimum.time.toFixed(5)}s collider=${minimum.label}` : 'unavailable'}`);
        if (!measured) recordFailure(failures, `${category} clearance could not be measured`);
        else if (minimum.distance < 6) recordFailure(failures, `${category} clearance ${minimum.distance.toFixed(8)}m is below 6m at ${minimum.time.toFixed(5)}s near ${minimum.label}`);
      }
      if (clearanceWindow && clearanceWindow.start <= 14 && clearanceWindow.end >= 6.5) {
        const window = { start: Math.max(6.5, clearanceWindow.start), end: Math.min(14, clearanceWindow.end) };
        for (const name of STAGE2_CLEARANCE_ROOTS) {
          const root = scene.world.getObjectByName(name);
          if (!root) {
            recordFailure(failures, `physical Stage 2 clearance is missing ${name}`);
            continue;
          }
          const report = scanPhysicalClearance(scene, root, window, failures, 'Stage 2');
          const minimum = report.minimum?.minimumNearPlaneBound;
          console.log(`Physical Stage 2 sweep ${name} samples=${report.sampledFrames} instances=${report.coverage.visibleInstancesMeasured}/${report.coverage.expectedInstances}`
            + ` min=${minimum?.toFixed(6) ?? 'unavailable'}m result=${report.status}`);
        }
      }
      const physicalClearance = scanPhysicalClearance(scene, stage3World, physicalClearanceWindow, failures);
      const physicalCoverage = physicalClearance.coverage;
      console.log(`Physical Stage 3 sweep window=${physicalDisplayWindow}s frames=${physicalClearance.firstFrame}–${physicalClearance.lastFrame} samples=${physicalClearance.sampledFrames} fps=${FRAME_RATE} meshes=${physicalCoverage.opaqueMeshObjects}/${physicalCoverage.meshObjects} instances=${physicalCoverage.visibleInstancesMeasured}/${physicalCoverage.expectedInstances} triangles=${physicalCoverage.triangleInstances} fxExcluded=${physicalCoverage.excludedFxObjects} transparentExcluded=${physicalCoverage.excludedTransparentMeshes} missingGeom=${physicalCoverage.missingPositionGeometry + physicalCoverage.emptyTriangleGeometry} closedContainmentMeshes=${physicalCoverage.closedGeometryObjects} visibilityFlips=${physicalCoverage.visibilityFlips} nearPlaneRadiusMax=${physicalClearance.maximumNearPlaneRadiusMeters?.toFixed(5) ?? 'n/a'}m result=${physicalClearance.status}`);
      for (const [classId, minimum] of Object.entries(physicalClearance.classMinima)) {
        console.log(`  Stage 3 clearance class=${classId} instances=${minimum.instances} min=${minimum.minimumNearPlaneBound === null ? 'undefined' : `${minimum.minimumNearPlaneBound.toFixed(6)}m`} center=${minimum.minimumCenterDistance === null ? 'undefined' : `${minimum.minimumCenterDistance.toFixed(6)}m`} t=${minimum.time?.toFixed(5) ?? 'n/a'}s mesh=${minimum.mesh ?? 'none'}${minimum.instance === null ? '' : ` instance=${minimum.instance}`}`);
      }
      for (const minimum of physicalClearance.meshMinima) {
        console.log(`  Stage 3 mesh clearance=${minimum.minimumNearPlaneBound === null ? 'undefined' : `${minimum.minimumNearPlaneBound.toFixed(6)}m`} center=${minimum.minimumCenterDistance === null ? 'undefined' : `${minimum.minimumCenterDistance.toFixed(6)}m`} t=${minimum.time?.toFixed(5) ?? 'n/a'}s mesh=${minimum.mesh}${minimum.instance === null ? '' : ` instance=${minimum.instance}`} classes=${minimum.classes.join('|')}`);
      }
      if (physicalCoverage.excludedFxNames.size) console.log(`  Stage 3 non-physical FX exclusions=${JSON.stringify(Object.fromEntries(physicalCoverage.excludedFxNames))}`);
      if (physicalCoverage.excludedTransparentNames.size) console.log(`  Stage 3 transparent/alpha exclusions=${[...physicalCoverage.excludedTransparentNames].join(', ')}`);
      if (physicalCoverage.missingGeometryNames.size) console.log(`  Stage 3 missing/empty geometry=${[...physicalCoverage.missingGeometryNames].join(', ')}`);
      for (const item of physicalClearance.violations) {
        console.log(`  Stage 3 physical clearance blocker mesh=${item.mesh}${item.instance === null ? '' : ` instance=${item.instance}`} class=${item.classes.join('|')} nearPlaneBound=${item.minimumNearPlaneBound.toFixed(6)}m center=${item.minimumCenterDistance.toFixed(6)}m t=${item.minimumAtTime.toFixed(5)}s interval=${item.startTime.toFixed(5)}–${item.endTime.toFixed(5)}s contained=${item.centerContained}`);
      }
      for (const { role, maxTravel } of wheelOrigins) {
        console.log(`Fixed cutter hub ${role} maxTravel${legacyDisplayWindow}=${maxTravel.toFixed(6)}m`);
        if (maxTravel > 1e-6) recordFailure(failures, `cutter hub ${role} slid ${maxTravel.toFixed(6)}m during the passage`);
      }

      scene.seek(14.0, CHECK_ASPECT, CHECK_HEIGHT);
      scene.world.updateMatrixWorld(true);
      const stage3Bounds = stage3World ? new THREE.Box3().setFromObject(stage3World, true) : null;
      const renderObjects = new Set();
      const lastVisible = new Map();
      const frustumViolations = new Set();
      const alphaHashViolations = new Set();
      let visibleFlips = 0;
      let missingTrackedFrames = 0;
      let farthestStage3 = 0;
      let farPlaneDeficit = 0;
      const firstFlagFrame = Math.ceil(14.0 * FRAME_RATE), lastFlagFrame = Math.round(PATH_END * FRAME_RATE);
      for (let frame = firstFlagFrame; frame <= lastFlagFrame; frame++) {
        const time = frame / FRAME_RATE;
        scene.seek(time, CHECK_ASPECT, CHECK_HEIGHT);
        scene.world.updateMatrixWorld(true);
        const currentRoots = trackedSubtrees(scene.world);
        if (currentRoots.length !== 3) missingTrackedFrames++;
        for (const root of currentRoots) {
          root.traverse((object) => {
            const tracked = object.isMesh || object.isSprite;
            if (tracked) {
              renderObjects.add(object);
              if (object.frustumCulled) frustumViolations.add(object);
              if (countAlphaHash(object)) alphaHashViolations.add(object);
            }
            if (lastVisible.has(object.uuid) && lastVisible.get(object.uuid) !== object.visible) visibleFlips++;
            lastVisible.set(object.uuid, object.visible);
          });
        }
        if (stage3World && stage3Bounds) {
          const distance = farthestStage3Corner(scene.camera, stage3Bounds);
          farthestStage3 = Math.max(farthestStage3, distance);
          farPlaneDeficit = Math.max(farPlaneDeficit, distance - scene.camera.far);
        }
      }
      console.log(`Stage3+excavator render audit objects=${renderObjects.size} frustumCulled=${frustumViolations.size} alphaHash=${alphaHashViolations.size} visibleFlips=${visibleFlips} trackedRootFrameMisses=${missingTrackedFrames}`);
      if (frustumViolations.size) recordFailure(failures, `${frustumViolations.size} Stage3/excavator mesh or sprite objects have frustumCulled=true`);
      if (alphaHashViolations.size) recordFailure(failures, `${alphaHashViolations.size} Stage3/excavator mesh or sprite objects use alphaHash`);
      if (visibleFlips) recordFailure(failures, `${visibleFlips} visible state flip(s) occurred under Stage3/excavator roots from 14.00-24.85`);
      if (missingTrackedFrames) recordFailure(failures, `${missingTrackedFrames} audited frame(s) are missing a required tracked root`);
      if (stage3World) {
        console.log(`Stage3 max camera far=${scene.camera.far.toFixed(2)}m farthestWorldBoundsCorner=${farthestStage3.toFixed(2)}m maxFarDeficit=${farPlaneDeficit.toFixed(4)}m`);
        if (farPlaneDeficit > 0) recordFailure(failures, 'camera far plane does not cover the Stage 3 world bounds');
      }

      if (stage3World) {
        const localCamera = new THREE.Vector3();
        let retreatViolations = 0;
        let previousZ = null;
        for (const sample of path.samples) {
          if (sample.time < 15.15) continue;
          localCamera.copy(sample.position);
          stage3World.worldToLocal(localCamera);
          if (previousZ !== null && localCamera.z > previousZ + 1e-4) retreatViolations++;
          previousZ = localCamera.z;
        }
        console.log(`Stage3 local camera retreat z reversals=${retreatViolations}`);
        if (retreatViolations) recordFailure(failures, `${retreatViolations} camera sample(s) reverse the Stage3 local -Z retreat`);
      }
    } finally {
      restoreDocument();
    }
  }

  console.log(`Continuity result ${failures.length ? 'FAIL' : 'PASS'} failures=${failures.length}`);
  return { failures };
}

const isMain = process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url;
if (isMain) {
  try {
    const options = parseContinuityArgs(process.argv.slice(2));
    if (options.help) console.log(continuityUsage());
    else {
      const result = await runContinuityChecks({ clearanceWindow: options.clearanceWindow });
      process.exitCode = result.failures.length ? 1 : 0;
    }
  } catch (error) {
    console.error(error.stack ?? error);
    console.error(continuityUsage());
    process.exitCode = 2;
  }
}
