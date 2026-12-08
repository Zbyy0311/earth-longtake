import * as THREE from 'three';

const surfaces = new Set(['terrain', 'Gravel ridge', 'stage3QuarryApron',
  'stage3WheelR Quarry Benches', 'stage3QuarryGravelRamp']);

// A vertical ray through the rendered triangle mesh, indexed in the XZ plane.
// Keeping the highest intersection includes both the terrain and local snow ridges.
export function terrainHeightSampler(world, bounds, cellSize = 4) {
  const cells = new Map();
  const xCell = x => Math.floor((x - bounds.min.x) / cellSize);
  const zCell = z => Math.floor((z - bounds.min.z) / cellSize);
  const key = (x, z) => x + ',' + z;
  const point = new THREE.Vector3();
  world.updateMatrixWorld(true);
  world.traverseVisible(mesh => {
    if (!mesh.isMesh || !surfaces.has(mesh.name)) return;
    const geometry = mesh.geometry;
    geometry.computeBoundingBox();
    const box = geometry.boundingBox.clone().applyMatrix4(mesh.matrixWorld);
    if (box.max.x < bounds.min.x || box.min.x > bounds.max.x
      || box.max.z < bounds.min.z || box.min.z > bounds.max.z) return;
    const index = geometry.getIndex();
    const vertices = geometry.getAttribute('position');
    const worldPoints = new Float64Array(vertices.count * 3);
    for (let i = 0; i < vertices.count; i++) {
      point.fromBufferAttribute(vertices, i).applyMatrix4(mesh.matrixWorld).toArray(worldPoints, 3 * i);
    }
    const count = index?.count ?? vertices.count;
    for (let i = 0; i + 2 < count; i += 3) {
      const a = 3 * (index ? index.getX(i) : i);
      const b = 3 * (index ? index.getX(i + 1) : i + 1);
      const c = 3 * (index ? index.getX(i + 2) : i + 2);
      const ax = worldPoints[a], ay = worldPoints[a + 1], az = worldPoints[a + 2];
      const bx = worldPoints[b], by = worldPoints[b + 1], bz = worldPoints[b + 2];
      const cx = worldPoints[c], cy = worldPoints[c + 1], cz = worldPoints[c + 2];
      const minX = Math.min(ax, bx, cx), maxX = Math.max(ax, bx, cx);
      const minZ = Math.min(az, bz, cz), maxZ = Math.max(az, bz, cz);
      if (maxX < bounds.min.x || minX > bounds.max.x || maxZ < bounds.min.z || minZ > bounds.max.z) continue;
      const dx1 = bx - ax, dz1 = bz - az, dx2 = cx - ax, dz2 = cz - az;
      const area = dx1 * dz2 - dx2 * dz1;
      if (Math.abs(area) < 1e-9) continue;
      const face = [ax, ay, az, dz2 / area, -dx2 / area, -dz1 / area, dx1 / area, by - ay, cy - ay];
      for (let x = xCell(Math.max(minX, bounds.min.x)); x <= xCell(Math.min(maxX, bounds.max.x)); x++) {
        for (let z = zCell(Math.max(minZ, bounds.min.z)); z <= zCell(Math.min(maxZ, bounds.max.z)); z++) {
          const id = key(x, z);
          if (!cells.has(id)) cells.set(id, []);
          cells.get(id).push(face);
        }
      }
    }
  });
  return (x, z) => {
    let height = -Infinity;
    for (const [ax, ay, az, bu, bv, cu, cv, dy1, dy2] of cells.get(key(xCell(x), zCell(z))) ?? []) {
      const dx = x - ax, dz = z - az;
      const b = bu * dx + bv * dz, c = cu * dx + cv * dz;
      if (b >= -1e-7 && c >= -1e-7 && b + c <= 1 + 1e-7) {
        height = Math.max(height, ay + b * dy1 + c * dy2);
      }
    }
    return height;
  };
}
