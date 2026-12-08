/**
 * Compact, standards-compliant indexed glTF 2.0 binary (.glb) writer for Three.js whitebox export.
 * Writes coordinates in native Three.js / glTF 2.0 right-handed Y-Up space so Blender's
 * glTF importer performs the Y-Up -> Z-Up conversion exactly once.
 */

import { writeFile } from 'node:fs/promises';
import * as THREE from 'three';

const _pos = new THREE.Vector3();
const _norm = new THREE.Vector3();
const _mat = new THREE.Matrix4();
const _instMat = new THREE.Matrix4();
const _normMat = new THREE.Matrix3();
const _col = new THREE.Color();
const _baseCol = new THREE.Color();

function isOpaqueSolidMesh(obj) {
  if (!obj.isMesh || !obj.geometry?.isBufferGeometry) return false;
  if (obj.renderOrder <= -50) return false; // sky domes
  // Skip huge sub-decimeter micro-pebble scatter (e.g. >10k roadbed gravel pebbles)
  if (obj.isInstancedMesh && obj.count > 10000) return false;
  const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
  if (!mats.length) return false;
  for (const m of mats) {
    if (!m) return false;
    if (m.transparent || m.alphaHash) return false;
    if (m.side === THREE.BackSide && m.depthWrite === false) return false;
  }
  const posAttr = obj.geometry.getAttribute('position');
  return Boolean(posAttr && posAttr.count >= 3);
}

/**
 * Collect and bake Three.js Mesh/InstancedMesh objects into indexed vertex + triangle arrays.
 * Preserves per-vertex/per-instance colors as uint8 normalized COLOR_0 (VEC4 RGBA)
 * and flips triangle winding whenever det(M) < 0 so all exported normals are strictly outward.
 */
export function bakeMeshesToTriangles(meshes, frameInverse = null, mirrorZ = false) {
  const posChunks = [];
  const normChunks = [];
  const colChunks = [];
  const idxChunks = [];
  let totalVerts = 0;
  let totalIndices = 0;

  const mirrorMat = mirrorZ ? new THREE.Matrix4().makeScale(1, 1, -1) : null;

  for (const mesh of meshes) {
    if (!isOpaqueSolidMesh(mesh)) continue;
    const geom = mesh.geometry;
    const posAttr = geom.getAttribute('position');
    let normAttr = geom.getAttribute('normal');
    if (!normAttr) {
      geom.computeVertexNormals();
      normAttr = geom.getAttribute('normal');
    }
    const vertColAttr = geom.getAttribute('color');
    const indexAttr = geom.getIndex();
    const vCount = posAttr.count;
    const triCount = indexAttr ? Math.floor(indexAttr.count / 3) : Math.floor(vCount / 3);
    if (triCount <= 0) continue;

    const mat0 = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    if (mat0 && mat0.color && mat0.color.isColor) {
      _baseCol.copy(mat0.color);
    } else {
      _baseCol.setRGB(0.62, 0.66, 0.70);
    }

    const instCount = mesh.isInstancedMesh ? mesh.count : 1;
    const hasInstColor = Boolean(mesh.isInstancedMesh && mesh.instanceColor);

    const posArr = new Float32Array(instCount * vCount * 3);
    const normArr = new Float32Array(instCount * vCount * 3);
    const colArr = new Uint8Array(instCount * vCount * 4);
    const idxArr = new Uint32Array(instCount * triCount * 3);

    let vCursor = 0;
    let iCursor = 0;
    const baseVertexOffset = totalVerts;

    for (let inst = 0; inst < instCount; inst++) {
      _mat.copy(mesh.matrixWorld);
      if (mesh.isInstancedMesh) {
        mesh.getMatrixAt(inst, _instMat);
        _mat.multiply(_instMat);
      }
      if (frameInverse) _mat.premultiply(frameInverse);
      if (mirrorMat) _mat.premultiply(mirrorMat);

      const det = _mat.determinant();
      if (Math.abs(det) < 1e-12) continue;
      const flipWinding = det < 0;
      _normMat.getNormalMatrix(_mat);

      let instR = _baseCol.r;
      let instG = _baseCol.g;
      let instB = _baseCol.b;
      if (hasInstColor) {
        mesh.getColorAt(inst, _col);
        instR *= _col.r;
        instG *= _col.g;
        instB *= _col.b;
      }
      instR = Math.min(1, Math.max(0, instR));
      instG = Math.min(1, Math.max(0, instG));
      instB = Math.min(1, Math.max(0, instB));

      const instBaseVert = baseVertexOffset + vCursor;

      for (let vi = 0; vi < vCount; vi++) {
        _pos.fromBufferAttribute(posAttr, vi).applyMatrix4(_mat);
        const p3 = vCursor * 3;
        posArr[p3] = _pos.x;
        posArr[p3 + 1] = _pos.y;
        posArr[p3 + 2] = _pos.z;

        if (normAttr) {
          _norm.fromBufferAttribute(normAttr, vi).applyMatrix3(_normMat).normalize();
          if (!Number.isFinite(_norm.x)) _norm.set(0, 1, 0);
          normArr[p3] = _norm.x;
          normArr[p3 + 1] = _norm.y;
          normArr[p3 + 2] = _norm.z;
        } else {
          normArr[p3] = 0;
          normArr[p3 + 1] = 1;
          normArr[p3 + 2] = 0;
        }

        const c4 = vCursor * 4;
        if (vertColAttr) {
          colArr[c4] = Math.round(Math.min(1, Math.max(0, vertColAttr.getX(vi) * instR)) * 255);
          colArr[c4 + 1] = Math.round(Math.min(1, Math.max(0, vertColAttr.getY(vi) * instG)) * 255);
          colArr[c4 + 2] = Math.round(Math.min(1, Math.max(0, vertColAttr.getZ(vi) * instB)) * 255);
          colArr[c4 + 3] = 255;
        } else {
          colArr[c4] = Math.round(instR * 255);
          colArr[c4 + 1] = Math.round(instG * 255);
          colArr[c4 + 2] = Math.round(instB * 255);
          colArr[c4 + 3] = 255;
        }
        vCursor++;
      }

      for (let t = 0; t < triCount; t++) {
        const i0 = indexAttr ? indexAttr.getX(t * 3) : t * 3;
        const i1Raw = indexAttr ? indexAttr.getX(t * 3 + 1) : t * 3 + 1;
        const i2Raw = indexAttr ? indexAttr.getX(t * 3 + 2) : t * 3 + 2;
        idxArr[iCursor++] = instBaseVert + i0;
        idxArr[iCursor++] = instBaseVert + (flipWinding ? i2Raw : i1Raw);
        idxArr[iCursor++] = instBaseVert + (flipWinding ? i1Raw : i2Raw);
      }
    }

    if (vCursor > 0 && iCursor > 0) {
      posChunks.push(vCursor === instCount * vCount ? posArr : posArr.subarray(0, vCursor * 3));
      normChunks.push(vCursor === instCount * vCount ? normArr : normArr.subarray(0, vCursor * 3));
      colChunks.push(vCursor === instCount * vCount ? colArr : colArr.subarray(0, vCursor * 4));
      idxChunks.push(iCursor === instCount * triCount * 3 ? idxArr : idxArr.subarray(0, iCursor));
      totalVerts += vCursor;
      totalIndices += iCursor;
    }
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const colors = new Uint8Array(totalVerts * 4);
  const indices = new Uint32Array(totalIndices);

  let vOff = 0;
  for (let i = 0; i < posChunks.length; i++) {
    positions.set(posChunks[i], vOff * 3);
    normals.set(normChunks[i], vOff * 3);
    colors.set(colChunks[i], vOff * 4);
    vOff += posChunks[i].length / 3;
  }
  let iOff = 0;
  for (const chunk of idxChunks) {
    indices.set(chunk, iOff);
    iOff += chunk.length;
  }

  return {
    positions,
    normals,
    colors,
    indices,
    vertexCount: totalVerts,
    triangleCount: totalIndices / 3,
  };
}

function pad4(n) {
  return (n + 3) & ~3;
}

export async function writeGLB(outPath, entries) {
  const valid = entries.filter((e) => e.vertexCount > 0 && e.triangleCount > 0);
  const chunks = [];
  let byteOffset = 0;

  const bufferViews = [];
  const accessors = [];
  const meshes = [];
  const nodes = [];
  const rootChildren = [];

  function appendBuffer(typedArray, target) {
    const raw = Buffer.from(typedArray.buffer, typedArray.byteOffset, typedArray.byteLength);
    const alignedOffset = pad4(byteOffset);
    if (alignedOffset > byteOffset) {
      chunks.push(Buffer.alloc(alignedOffset - byteOffset, 0));
      byteOffset = alignedOffset;
    }
    const bvIndex = bufferViews.length;
    bufferViews.push({
      buffer: 0,
      byteOffset,
      byteLength: raw.byteLength,
      target,
    });
    chunks.push(raw);
    byteOffset += raw.byteLength;
    return bvIndex;
  }

  for (const entry of valid) {
    const { name, positions, normals, colors, indices, vertexCount } = entry;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < positions.length; i += 3) {
      const x = positions[i], y = positions[i + 1], z = positions[i + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }

    const posBV = appendBuffer(positions, 34962);
    const posAcc = accessors.length;
    accessors.push({
      bufferView: posBV,
      componentType: 5126, // FLOAT
      count: vertexCount,
      type: 'VEC3',
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
    });

    const normBV = appendBuffer(normals, 34962);
    const normAcc = accessors.length;
    accessors.push({
      bufferView: normBV,
      componentType: 5126,
      count: vertexCount,
      type: 'VEC3',
    });

    const colBV = appendBuffer(colors, 34962);
    const colAcc = accessors.length;
    accessors.push({
      bufferView: colBV,
      componentType: 5121, // UNSIGNED_BYTE
      normalized: true,
      count: vertexCount,
      type: 'VEC4',
    });

    const idxBV = appendBuffer(indices, 34963);
    const idxAcc = accessors.length;
    accessors.push({
      bufferView: idxBV,
      componentType: 5125, // UNSIGNED_INT
      count: indices.length,
      type: 'SCALAR',
    });

    const meshIndex = meshes.length;
    meshes.push({
      name,
      primitives: [
        {
          attributes: { POSITION: posAcc, NORMAL: normAcc, COLOR_0: colAcc },
          indices: idxAcc,
          material: 0,
          mode: 4,
        },
      ],
    });

    const nodeIndex = nodes.length;
    nodes.push({ name, mesh: meshIndex });
    rootChildren.push(nodeIndex);
  }

  const binAligned = pad4(byteOffset);
  if (binAligned > byteOffset) {
    chunks.push(Buffer.alloc(binAligned - byteOffset, 0));
    byteOffset = binAligned;
  }
  const binBuffer = Buffer.concat(chunks);

  const gltf = {
    asset: { version: '2.0', generator: 'earth-longtake-bridge/1.0' },
    scene: 0,
    scenes: [{ name: 'BridgeLayout', nodes: rootChildren }],
    nodes,
    meshes,
    materials: [
      {
        name: 'WhiteboxMat',
        doubleSided: true,
        pbrMetallicRoughness: {
          baseColorFactor: [1.0, 1.0, 1.0, 1.0],
          metallicFactor: 0.1,
          roughnessFactor: 0.78,
        },
      },
    ],
    accessors,
    bufferViews,
    buffers: [{ byteLength: binBuffer.byteLength }],
  };

  let jsonBuf = Buffer.from(JSON.stringify(gltf), 'utf8');
  const jsonPad = pad4(jsonBuf.byteLength) - jsonBuf.byteLength;
  if (jsonPad > 0) {
    jsonBuf = Buffer.concat([jsonBuf, Buffer.alloc(jsonPad, 0x20)]);
  }

  const totalLength = 12 + 8 + jsonBuf.byteLength + 8 + binBuffer.byteLength;
  const header = Buffer.alloc(12);
  header.writeUInt32LE(0x46546c67, 0);
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(totalLength, 8);

  const jsonChunkHeader = Buffer.alloc(8);
  jsonChunkHeader.writeUInt32LE(jsonBuf.byteLength, 0);
  jsonChunkHeader.writeUInt32LE(0x4e4f534a, 4);

  const binChunkHeader = Buffer.alloc(8);
  binChunkHeader.writeUInt32LE(binBuffer.byteLength, 0);
  binChunkHeader.writeUInt32LE(0x004e4942, 4);

  const glb = Buffer.concat([header, jsonChunkHeader, jsonBuf, binChunkHeader, binBuffer]);
  await writeFile(outPath, glb);
  return {
    bytes: glb.byteLength,
    nodes: valid.length,
    triangles: valid.reduce((sum, e) => sum + e.triangleCount, 0),
  };
}
