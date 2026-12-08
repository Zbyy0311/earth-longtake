/**
 * Browser harness for rendering exact Three.js reference frames (both full film and clean whitebox)
 * at 1024x400 via src/film.js without modifying any file in src/.
 */
import * as THREE from 'three';
import { createFilm, createFilmScenes } from '../src/film.js';

const canvas = document.querySelector('#picture');

function isExcludedFromWhitebox(obj) {
  if (obj.isSprite || obj.isPoints) return true;
  if (obj.renderOrder <= -50) return true; // sky dome
  if (obj.isInstancedMesh && obj.count > 10000) return true; // micro-pebble scatter
  if (obj.isMesh) {
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    if (mats.every((m) => !m || m.transparent || m.alphaHash || (m.side === THREE.BackSide && m.depthWrite === false))) {
      return true;
    }
  }
  return false;
}

function createWhiteboxRenderer() {
  const wbCanvas = document.createElement('canvas');
  wbCanvas.width = 1024;
  wbCanvas.height = 400;
  const renderer = new THREE.WebGLRenderer({
    canvas: wbCanvas,
    alpha: true,
    antialias: true,
    preserveDrawingBuffer: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;

  const scenes = createFilmScenes();
  const sceneMap = { haul: scenes[0], engine: scenes[1], orbit: scenes[2], station: scenes[3] };
  const makeSolidMaskMat = (rgb, key) => {
    const m = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, fog: false });
    m.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <color_fragment>',
        `diffuseColor = vec4(${rgb[0].toFixed(1)}, ${rgb[1].toFixed(1)}, ${rgb[2].toFixed(1)}, 1.0);`
      );
    };
    m.customProgramCacheKey = () => key;
    return m;
  };
  const flatWhite = makeSolidMaskMat([1, 1, 1], 'bridge_mask_white_v1');
  const flatBlack = makeSolidMaskMat([0, 0, 0], 'bridge_mask_black_v1');
  const wbShade = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide, fog: false });
  const SUBJECT_ROOTS = new Set([
    'stage2MegaExcavator', 'megaPedestal', 'stage2ForegroundBoom', 'Quarry crossing',
  ]);

  // Prepare clean whitebox visibility once per scene
  for (const sc of scenes) {
    sc.world.traverse((obj) => {
      if (isExcludedFromWhitebox(obj)) {
        obj.userData.__wbHidden = true;
      }
    });
  }

  function applyVisibility(world) {
    world.traverse((obj) => {
      if (obj.userData.__wbHidden) obj.visible = false;
    });
  }

  function renderClean(sceneName, t, w, h, mode = 'normal') {
    const sc = sceneMap[sceneName];
    if (!sc) throw new Error(`Unknown scene ${sceneName}`);
    if (wbCanvas.width !== w || wbCanvas.height !== h) {
      renderer.setSize(w, h, false);
    }
    sc.seek(t, w / h, h);
    applyVisibility(sc.world);
    if (mode === 'subject_mask') {
      const saved = [];
      sc.world.traverse((obj) => {
        if (!obj.isMesh || obj.userData.__wbHidden) return;
        let isSubj = false;
        for (let cur = obj; cur; cur = cur.parent) {
          if (SUBJECT_ROOTS.has(cur.name)) { isSubj = true; break; }
        }
        saved.push([obj, obj.material]);
        obj.material = isSubj ? flatWhite : flatBlack;
      });
      renderer.setClearColor(0x000000, 1);
      renderer.render(sc.world, sc.camera);
      for (const [obj, mat] of saved) obj.material = mat;
      return wbCanvas;
    }
    sc.world.overrideMaterial = mode === 'silhouette' ? flatWhite : wbShade;
    if (mode === 'silhouette') {
      renderer.setClearColor(0x000000, 0);
    } else {
      renderer.setClearColor(0x06090d, 1);
    }
    renderer.render(sc.world, sc.camera);
    sc.world.overrideMaterial = null;
    return wbCanvas;
  }

  return { renderClean };
}

try {
  const film = createFilm(canvas);
  const wb = createWhiteboxRenderer();
  window.bridgePilot = {
    gpu: film.gpu,
    drawFilm(t, w, h, fps) {
      film.draw(t, w, h, fps);
      return canvas;
    },
    drawWhitebox(sceneName, t, w, h, mode) {
      return wb.renderClean(sceneName, t, w, h, mode);
    },
  };
} catch (err) {
  window.bridgePilotError = String(err);
  throw err;
}
