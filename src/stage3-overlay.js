import * as THREE from 'three';

const STRUCTURAL_ROOTS = [
  'Hero',
  'L1',
  'RightTruck1',
  'stage1MastsGroup',
  'stage1TowerCrane',
  'buildQuarryRig',
  'quarryMasts',
  'beltFar',
  'stage2OreTruck',
  'HaulTraffic-16',
  'Transfer conveyor',
  'stage2LoaderOutboardHousing',
  'Quarry crossing',
  'stage2ForegroundBoom',
  'stage2TwinIndustrialTowers',
  'stage2BucketWheelExcavator',
  'stage2ExcavatorMasts',
  'stage2MegaExcavator',
  'megaPedestal',
  'stage3LevelStagingDeck',
  'stage3LevelCanyonBridge',
  'stage3GantryUprights',
  'stage3GantryLevelCrossbeams',
  'stage3OctagonalHead',
  'stage3ViaductLevelSlabs',
  'stage3ViaductVerticalPiers',
  'stage3TwinBeaconPosts',
  'stage3ForeParapetAndCatwalk',
  'stage3RightDropoffParapet',
  'stage3GlacisAndPipes',
  'stage3LeftMegaBastion',
  'stage3MidSlopeServiceDeck',
  'stage3CentralValleyViaductDeck',
  'stage3CentralViaductTrusses',
];

const SKIP_DETAIL = /(?:bolt|rivet|fastener|snow|lamp|light|glow|marker|lens|particle|dust|smoke|decal|tread stud|warning bar|bucket|scoop|tooth|gusset|cheek|armored face|stiffener|cooling rib)/i;
const MAJOR_WHEEL_PART = /^megaWheel[LMR] (?:armored drum web|armored rim shroud|central drive hub)$/i;
const REVEAL_WHEEL_PART = /^stage2BucketWheel-(?:bars|tubes)$/;
const EDGE_ANGLE = 24;
const MAX_VERTEX_COUNT = 24000;
const MAX_INSTANCE_COUNT = 1800;

function createCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function ancestorsVisible(object, stop) {
  for (let node = object; node && node !== stop; node = node.parent) {
    if (!node.visible) return false;
  }
  return true;
}

function selectRoots(world) {
  const wanted = new Set(STRUCTURAL_ROOTS);
  const roots = [];
  world.traverse((object) => {
    if (wanted.has(object.name)) roots.push(object);
  });
  return roots;
}

function isTransparentMesh(object) {
  const materials = Array.isArray(object.material) ? object.material : [object.material];
  return object.isMesh && materials.every(material => material?.transparent || material?.alphaHash);
}

function collectLineSources(world) {
  const roots = selectRoots(world);
  const sources = new Set();
  for (const root of roots) {
    root.traverse((object) => {
      if (!object.isMesh || !object.geometry?.isBufferGeometry || isTransparentMesh(object)) return;
      const majorWheelPart = MAJOR_WHEEL_PART.test(object.name) || REVEAL_WHEEL_PART.test(object.name);
      if (SKIP_DETAIL.test(object.name) && !majorWheelPart) return;
      if (/^megaWheel[LMR]\b/i.test(object.name) && !MAJOR_WHEEL_PART.test(object.name)) return;
      const vertexCount = object.geometry.getAttribute('position')?.count ?? 0;
      if (!vertexCount || vertexCount > MAX_VERTEX_COUNT) return;
      if (object.isInstancedMesh && object.count > MAX_INSTANCE_COUNT) return;
      sources.add(object);
    });
  }
  return { roots, sources: [...sources] };
}

export function createStage3Overlay(scene) {
  const world = scene.world;
  const camera = scene.camera;
  const edgeGeometryBySource = new Map();
  let renderer = null;
  let edgeScene = null;
  let lineMaterial = null;
  let depthMaterial = null;
  let sourceCanvas = null;
  let resizedCanvas = null;
  let resizedContext = null;
  let proxies = [];
  const effects = [];
  let width = 0;
  let height = 0;
  const stats = { roots: 0, sourceMeshes: 0, lineSegments: 0 };

  function initialize() {
    if (renderer) return;
    const selection = collectLineSources(world);
    world.traverse(object => {
      if (object.isSprite || object.isPoints || isTransparentMesh(object)) effects.push(object);
    });
    stats.roots = selection.roots.length;
    stats.sourceMeshes = selection.sources.length;
    renderer = new THREE.WebGLRenderer({
      canvas: createCanvas(4, 4),
      alpha: true,
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(1);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.setClearColor(0x000000, 0);
    renderer.autoClear = true;
    lineMaterial = new THREE.LineBasicMaterial({
      color: 0x35ff69,
      transparent: true,
      opacity: 0.92,
      depthTest: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
      fog: false,
      toneMapped: false,
    });
    depthMaterial = new THREE.MeshDepthMaterial({ depthPacking: THREE.BasicDepthPacking });
    depthMaterial.colorWrite = false;
    depthMaterial.depthWrite = true;
    edgeScene = new THREE.Scene();
    proxies = [];

    for (const source of selection.sources) {
      let edges = edgeGeometryBySource.get(source.geometry.uuid);
      if (!edges) {
        edges = new THREE.EdgesGeometry(source.geometry, EDGE_ANGLE);
        edgeGeometryBySource.set(source.geometry.uuid, edges);
      }
      if (!edges.attributes.position?.count) continue;
      const count = source.isInstancedMesh ? source.count : 1;
      for (let instance = 0; instance < count; instance++) {
        const lines = new THREE.LineSegments(edges, lineMaterial);
        lines.name = source.name || source.type;
        lines.frustumCulled = false;
        lines.matrixAutoUpdate = false;
        lines.matrixWorldAutoUpdate = false;
        edgeScene.add(lines);
        proxies.push({ source, instance: source.isInstancedMesh ? instance : -1, lines });
      }
    }
    stats.lineSegments = proxies.length;

    sourceCanvas = renderer.domElement;
  }

  function resize(nextWidth, nextHeight) {
    if (nextWidth === width && nextHeight === height) return;
    width = nextWidth;
    height = nextHeight;
    renderer.setSize(width, height, false);
  }

  function updateProxies() {
    world.updateMatrixWorld(true);
    const instanceMatrix = new THREE.Matrix4();
    for (const { source, instance, lines } of proxies) {
      const visible = ancestorsVisible(source, world);
      lines.visible = visible;
      if (!visible) continue;
      if (instance < 0) {
        lines.matrixWorld.copy(source.matrixWorld);
      } else {
        source.getMatrixAt(instance, instanceMatrix);
        lines.matrixWorld.multiplyMatrices(source.matrixWorld, instanceMatrix);
      }
    }
  }

  function draw(t, {
    width: sourceWidth = 1024,
    height: sourceHeight = 400,
    outputWidth = 920,
    outputHeight = 360,
  } = {}) {
    initialize();
    scene.seek(t, sourceWidth / sourceHeight, sourceHeight);
    camera.updateMatrixWorld(true);
    updateProxies();
    resize(sourceWidth, sourceHeight);

    const priorOverride = world.overrideMaterial;
    renderer.setRenderTarget(null);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, true, true);
    renderer.autoClear = false;
    const hidden = effects.filter(object => object.visible);
    for (const object of hidden) object.visible = false;
    try {
      // Solid geometry, including unoutlined terrain, remains a depth occluder.
      world.overrideMaterial = depthMaterial;
      renderer.render(world, camera);
    } finally {
      world.overrideMaterial = priorOverride;
      for (const object of hidden) object.visible = true;
    }
    renderer.render(edgeScene, camera);
    renderer.autoClear = true;

    if (outputWidth === sourceWidth && outputHeight === sourceHeight) return sourceCanvas;
    if (!resizedCanvas || resizedCanvas.width !== outputWidth || resizedCanvas.height !== outputHeight) {
      resizedCanvas = createCanvas(outputWidth, outputHeight);
      resizedContext = resizedCanvas.getContext('2d', { alpha: true });
    }
    resizedContext.clearRect(0, 0, outputWidth, outputHeight);
    resizedContext.drawImage(sourceCanvas, 0, 0, outputWidth, outputHeight);
    return resizedCanvas;
  }

  function dispose() {
    renderer?.dispose();
    lineMaterial?.dispose();
    depthMaterial?.dispose();
    for (const geometry of edgeGeometryBySource.values()) geometry.dispose();
    edgeGeometryBySource.clear();
  }

  return { draw, dispose, stats };
}
