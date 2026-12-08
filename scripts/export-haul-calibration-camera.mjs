import { writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

const { values } = parseArgs({ options: {
  project: { type: 'string', default: '.' },
  out: { type: 'string' },
  'first-frame': { type: 'string', default: '120' },
  'last-frame': { type: 'string', default: '375' },
} });
const first = Number(values['first-frame']), last = Number(values['last-frame']);
if (!values.out || ![first, last].every(Number.isInteger) || first < 0 || last < first || last > 630) {
  throw new Error('Use --out=FILE [--project=ROOT] [--first-frame=120 --last-frame=375]. Frames are native 24fps.');
}

const { buildHeadlessHaulScene } = await import(pathToFileURL(resolve(values.project, 'scripts/check-continuity.mjs')).href);
const { scene, restoreDocument } = buildHeadlessHaulScene();
try {
  const camera = scene.camera;
  const samples = {};
  for (let frame = first; frame <= last; frame++) {
    scene.seek(frame / 24, 1024 / 400, 400);
    samples[frame] = {
      t: frame / 24, p: camera.position.toArray(), q: camera.quaternion.toArray(), fov: camera.fov,
      view: camera.matrixWorldInverse.toArray(), projection: camera.projectionMatrix.toArray(), near: camera.near,
    };
  }
  await writeFile(resolve(values.out), JSON.stringify(samples) + '\n');
} finally {
  restoreDocument();
}
