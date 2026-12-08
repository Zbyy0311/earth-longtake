import * as THREE from 'three';

export const TAU = Math.PI * 2;
export const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const smooth = (a, b, x) => {
  const t = clamp((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
export const v = (x, y, z) => new THREE.Vector3(x, y, z);
export const color = (hex) => new THREE.Color(hex);
export const polar = (angle, radius, y = 0) => v(Math.cos(angle) * radius, y, Math.sin(angle) * radius);

export function addLandmark(parent, name, position) {
  const landmark = new THREE.Object3D();
  landmark.name = name;
  landmark.position.copy(position);
  parent.add(landmark);
  return landmark;
}

export function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2(x, y) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

export function noise(x, y) {
  const i = Math.floor(x), j = Math.floor(y);
  const u = smooth(0, 1, x - i), w = smooth(0, 1, y - j);
  return lerp(lerp(hash2(i, j), hash2(i + 1, j), u),
    lerp(hash2(i, j + 1), hash2(i + 1, j + 1), u), w);
}

export function fbm(x, y) {
  return noise(x, y) * .52 + noise(x * 2.04 + 14, y * 2.04 - 37) * .27
    + noise(x * 4.15 - 29, y * 4.15 + 12) * .14 + noise(x * 8.3, y * 8.3) * .07;
}

const unitBox = new THREE.BoxGeometry();
const unitCylinder = new THREE.CylinderGeometry(.5, .5, 1, 16, 1);
const unitRock = new THREE.IcosahedronGeometry(1, 0);
const up = v(0, 1, 0);
const transforms = new THREE.Object3D();
const pieceColor = new THREE.Color();

export const primitives = { box: unitBox, cylinder: unitCylinder, rock: unitRock };

export function steel(hex = 0xffffff, metalness = .45, roughness = .64) {
  const material = new THREE.MeshStandardMaterial({ color: hex, metalness, roughness });
  material.onBeforeCompile = (program) => {
    program.vertexShader = program.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 materialPoint;')
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        vec4 industrial = vec4(position,1.0);
        #ifdef USE_INSTANCING
          industrial = instanceMatrix*industrial;
        #endif
        materialPoint = industrial.xyz;`);
    program.fragmentShader = program.fragmentShader
      .replace('#include <common>', `#include <common>\nvarying vec3 materialPoint;\n${glslNoise}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        float stain = noise3(materialPoint*1.7) * .56 + noise3(materialPoint*.43+3.3)*.44;
        float oxidation = smoothstep(.57,.84,stain);
        float paintChips = smoothstep(.68,.95,noise3(materialPoint*11.3)*.65+stain*.35);
        float brush = noise3(materialPoint*vec3(29.0,4.0,27.0)+9.0);
        vec3 discoloration = vec3(.063,.041,.025)*oxidation + .060*paintChips;
        diffuseColor.rgb = diffuseColor.rgb*(.75+.34*stain+.13*brush) + discoloration;`);
  };
  return material;
}

export function emissive(hex, intensity = 1) {
  return new THREE.MeshBasicMaterial({ color: color(hex).multiplyScalar(intensity) });
}

export class Pieces {
  constructor(geometry, material) {
    this.geometry = typeof geometry === 'string' ? primitives[geometry] : geometry;
    this.material = material;
    this.matrices = [];
    this.colors = [];
  }
  add(x, y, z, sx, sy, sz, hex = 0xffffff, rx = 0, ry = 0, rz = 0) {
    transforms.position.set(x, y, z);
    transforms.scale.set(sx, sy, sz);
    transforms.rotation.set(rx, ry, rz, 'YXZ');
    transforms.updateMatrix();
    this.matrices.push(transforms.matrix.clone());
    this.colors.push(hex);
  }
  span(a, b, width, depth, hex = 0xffffff) {
    transforms.position.copy(a).lerp(b, .5);
    const direction = b.clone().sub(a);
    transforms.scale.set(width, direction.length(), depth);
    transforms.quaternion.setFromUnitVectors(up, direction.normalize());
    transforms.updateMatrix();
    this.matrices.push(transforms.matrix.clone());
    this.colors.push(hex);
  }
  mesh(parent) {
    if (!this.matrices.length) return null;
    const mesh = new THREE.InstancedMesh(this.geometry, this.material, this.matrices.length);
    mesh.frustumCulled = false;
    for (let i = 0; i < this.matrices.length; i++) {
      mesh.setMatrixAt(i, this.matrices[i]);
      mesh.setColorAt(i, pieceColor.set(this.colors[i]));
    }
    mesh.castShadow = this.material.isMeshStandardMaterial;
    mesh.receiveShadow = this.material.isMeshStandardMaterial;
    mesh.computeBoundingSphere();
    parent.add(mesh);
    return mesh;
  }
}

export function mesh(parent, geo, material, x = 0, y = 0, z = 0) {
  const object = new THREE.Mesh(geo, material);
  object.castShadow = material.isMeshStandardMaterial;
  object.receiveShadow = material.isMeshStandardMaterial;
  object.position.set(x, y, z);
  parent.add(object);
  return object;
}

export function lights(scene, sky, ground, sun, power, position, ambient = 1.2) {
  scene.add(new THREE.HemisphereLight(sky, ground, ambient));
  const direct = new THREE.DirectionalLight(sun, power);
  direct.position.copy(position);
  scene.add(direct);
  return direct;
}

export function canvasTexture(width, height, draw) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  draw(canvas.getContext('2d'), width, height);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

export function decal(parent, width, height, texture, x, y, z, ry = 0) {
  const plate = mesh(parent, new THREE.PlaneGeometry(width, height), new THREE.MeshBasicMaterial({
    map: texture, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2
  }), x, y, z);
  plate.rotation.y = ry;
  return plate;
}

export function softPatchTexture() {
  return canvasTexture(96, 96, (ctx, w, h) => {
    const g = ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
    g.addColorStop(0, 'rgba(255,255,255,0.96)');
    g.addColorStop(.38, 'rgba(255,255,255,0.65)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  });
}

export function cloudTexture(seed, alpha = 1) {
  const size = 192;
  return canvasTexture(size, size, (ctx) => {
    const image = ctx.createImageData(size, size);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const px = (x + .5) / size * 2 - 1, py = (y + .5) / size * 2 - 1;
        const radius = Math.hypot(px, py);
        const puff = fbm(px * 3.25 + seed, py * 3.25 + seed * 2);
        const billow = fbm(px * 3.25 + seed - .13, py * 3.25 + seed * 2 + .29) - puff;
        const density = 1.04 - radius + (puff - .46) * .83;
        const shade = clamp(.64 - py * .52 + billow * 1.65 + (puff - .4) * .22);
        const p = (y * size + x) * 4;
        image.data[p] = lerp(42, 225, shade);
        image.data[p + 1] = lerp(51, 233, shade);
        image.data[p + 2] = lerp(66, 241, shade);
        image.data[p + 3] = 255 * alpha * smooth(.01, .37, density) * (1 - smooth(.82, 1, radius));
      }
    }
    ctx.putImageData(image, 0, 0);
  });
}

export function atmosSprites(scene, seed, count, create, opacity) {
  const rand = random(seed);
  const textures = Array.from({ length: 4 }, (_, i) => cloudTexture(i * 17 + seed));
  return Array.from({ length: count }, (_, i) => {
    const [x, y, z, width, height] = create(rand, i, count);
    const material = new THREE.SpriteMaterial({
      map: textures[i % 4], transparent: true, depthWrite: false, opacity: opacity * (.76 + rand() * .24)
    });
    const sprite = new THREE.Sprite(material);
    sprite.position.set(x, y, z);
    sprite.scale.set(width, height, 1);
    scene.add(sprite);
    return { sprite, x, y, z, seed: rand() * TAU, opacity: material.opacity };
  });
}

export const glslNoise = `
float hash3(vec3 p) {
  p = fract(p * .3183099 + .171);
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float noise3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i+vec3(1,0,0)), f.x),
    mix(hash3(i+vec3(0,1,0)), hash3(i+vec3(1,1,0)), f.x), f.y),
    mix(mix(hash3(i+vec3(0,0,1)), hash3(i+vec3(1,0,1)), f.x),
    mix(hash3(i+vec3(0,1,1)), hash3(i+vec3(1,1,1)), f.x), f.y), f.z);
}
float fb(vec3 p) {
  return noise3(p)*.54 + noise3(p*2.03+11.17)*.27
    + noise3(p*4.13-9.81)*.13 + noise3(p*8.17+25.23)*.06;
}
`;

export function dome(scene, space = false) {
  const uniforms = {
    clock: { value: 0 }, sun: { value: v(-.65, .31, -.5).normalize() },
    strength: { value: space ? 0 : 1 },
    earthDirection: { value: v(0,0,-1) }, earthDisc: { value: new THREE.Vector2() }
  };
  const material = new THREE.ShaderMaterial({
    uniforms, side: THREE.BackSide, depthWrite: false,
    vertexShader: `varying vec3 ray; void main() {
      ray = position;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }`,
    fragmentShader: `
      varying vec3 ray;
      uniform float clock, strength;
      uniform vec3 sun, earthDirection;
      uniform vec2 earthDisc;
      ${glslNoise}
      void main() {
        vec3 d = normalize(ray);
        float sunDot = max(0.0, dot(sun, d));
        ${space ? `
          float band = exp(-pow(dot(d, normalize(vec3(.41,.75,.45)))*4.2, 2.0));
          float dust = fb(d*vec3(24.0, 31.0, 16.0)+13.0);
          float dimDust = pow(max(0.0, dust-.24), 2.3);
          float veil = smoothstep(36.8,40.2,clock);
          vec3 c = vec3(.0016,.0027,.0057) + vec3(.014,.013,.015)*veil
            + mix(vec3(.065,.083,.111),vec3(.128,.139,.158),veil)*band*dimDust;
          float st = hash3(floor(d*542.0));
          float detail = hash3(floor(d*1263.0+vec3(67,41,11)));
          float fine = pow(st, 53.0)*.058 + pow(detail, 151.0)*.125;
          c += fine * vec3(.77,.89,1.05) * (.42 + band*.55);
          float hot = exp(-max(0.0, 1.0-sunDot)*23000.0);
          float nearHalo = exp(-max(0.0, 1.0-sunDot)*1130.0);
          float glow = exp(-max(0.0, 1.0-sunDot)*74.0);
          c += strength * (hot*vec3(14.5,13.4,12.6) + nearHalo*vec3(1.02,.79,.61)
            + glow*vec3(.083,.067,.051));
          if (earthDisc.y>.001) {
            float r = sqrt(max(0.0,2.0-2.0*dot(d,earthDirection)))/earthDisc.x;
            float outline = exp(-pow((r-.99)*20.0,2.0))*.16;
            float mask = (1.0-smoothstep(.92,1.01,r))*earthDisc.y;
            c = mix(c,vec3(.009,.014,.025),mask*.97)
              + vec3(.46,.64,.90)*outline*earthDisc.y;
          }
        ` : `
          float alt = smoothstep(-.15,.75,d.y);
          vec3 c = mix(vec3(.34,.405,.49), vec3(.075,.134,.226),alt);
          vec3 q = vec3(d.x/(.32+max(d.y,0.0)), d.z/(.32+max(d.y,0.0)), .51);
          float wisps = fb(q*3.65 + vec3(clock*.009,0.0,0.0));
          float deck = smoothstep(.27,.70,wisps) * smoothstep(-.22,.32,d.y);
          c = mix(c, mix(vec3(.23,.28,.35),vec3(.52,.585,.64),wisps), deck*.69);
          c += vec3(.3,.26,.21)*pow(sunDot,9.0)*.42;
        `}
        gl_FragColor = vec4(c,1.0);
      }`
  });
  const sky = mesh(scene, new THREE.SphereGeometry(3400, 30, 20), material);
  sky.renderOrder = -100;
  sky.frustumCulled = false;
  return { sky, uniforms };
}

export function screenSun(sky, camera, x, y, strength) {
  sky.uniforms.sun.value.set(x,y,.5).applyMatrix4(camera.projectionMatrixInverse)
    .normalize().applyQuaternion(camera.quaternion);
  sky.uniforms.strength.value = strength;
}

function slope(keys, row, dim) {
  const before = keys[Math.max(0, row - 1)], current = keys[row];
  const after = keys[Math.min(keys.length - 1, row + 1)];
  const left = current[0] === before[0] ? 0 : (current[dim] - before[dim]) / (current[0] - before[0]);
  const right = after[0] === current[0] ? 0 : (after[dim] - current[dim]) / (after[0] - current[0]);
  if (before === current) return right;
  if (after === current) return left;
  if (left * right <= 0) return 0;
  return 2 * left * right / (left + right);
}

export function channelTrack(keys) {
  const tangents = keys.map((row, i) => row.map((_, dim) => dim ? slope(keys, i, dim) : 0));
  const values = new Float64Array(keys[0].length - 1);
  return (t) => {
    let i = 0;
    while (i < keys.length - 2 && t > keys[i + 1][0]) i++;
    const a = keys[i], b = keys[i + 1];
    const duration = b[0] - a[0], u = clamp((t - a[0]) / duration);
    const u2 = u * u, u3 = u2 * u;
    for (let d = 1; d < a.length; d++) {
      values[d - 1] = (2 * u3 - 3 * u2 + 1) * a[d] + (-2 * u3 + 3 * u2) * b[d]
        + (u3 - 2 * u2 + u) * duration * tangents[i][d] + (u3 - u2) * duration * tangents[i + 1][d];
    }
    return values;
  };
}

export function cameraTrack(keys) {
  const sample = channelTrack(keys);
  const aim = v(0, 0, 0);
  return (camera, t, aspect) => {
    const values = sample(t);
    camera.position.set(values[0], values[1], values[2]);
    aim.set(values[3], values[4], values[5]);
    camera.up.set(0, 1, 0);
    camera.lookAt(aim);
    camera.rotateZ(THREE.MathUtils.degToRad(values[7]));
    camera.fov = values[6];
    camera.aspect = aspect;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
  };
}

// The reference measurements use a 460 × 180 copy of the upper film panel.
export const shotWidth = 460;
export const shotHeight = 180;
const scratchPoint = v(0,0,0);
const clipAdjustment = new THREE.Matrix4();

export function screenPosition(camera, point, result = new THREE.Vector2()) {
  scratchPoint.copy(point).project(camera);
  return result.set((scratchPoint.x*.5+.5)*shotWidth,(.5-scratchPoint.y*.5)*shotHeight);
}

export function frameOffset(camera, xPixels, yPixels, xScale = 1, yScale = 1) {
  clipAdjustment.set(xScale,0,0,2*xPixels/shotWidth, 0,yScale,0,-2*yPixels/shotHeight,
    0,0,1,0, 0,0,0,1);
  camera.projectionMatrix.premultiply(clipAdjustment);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

export function fitFrame(camera, points, [x,y,width,height], weight = 1) {
  let minX=Infinity, minY=Infinity, maxX=-Infinity, maxY=-Infinity;
  for (const point of points) {
    scratchPoint.copy(point).applyMatrix4(camera.matrixWorldInverse);
    if (scratchPoint.z >= -camera.near) return;
    scratchPoint.applyMatrix4(camera.projectionMatrix);
    minX=Math.min(minX,scratchPoint.x); maxX=Math.max(maxX,scratchPoint.x);
    minY=Math.min(minY,scratchPoint.y); maxY=Math.max(maxY,scratchPoint.y);
  }
  const sx=lerp(1,clamp(2*width/(shotWidth*(maxX-minX)),.24,3.5),weight);
  const sy=lerp(1,clamp(2*height/(shotHeight*(maxY-minY)),.24,3.5),weight);
  const currentX=(minX+maxX)*.25*shotWidth, currentY=-(minY+maxY)*.25*shotHeight;
  frameOffset(camera,lerp(currentX,x-shotWidth/2,weight)-currentX*sx,
    lerp(currentY,y-shotHeight/2,weight)-currentY*sy,sx,sy);
}

const firstPixel = new THREE.Vector2(), secondPixel = new THREE.Vector2();

export function fitLandmarks(camera, first, second, [x0,y0,x1,y1], weight) {
  if (scratchPoint.copy(first).applyMatrix4(camera.matrixWorldInverse).z >= -camera.near ||
      scratchPoint.copy(second).applyMatrix4(camera.matrixWorldInverse).z >= -camera.near) return;
  screenPosition(camera,first,firstPixel);
  screenPosition(camera,second,secondPixel);
  const dx=secondPixel.x-firstPixel.x, dy=secondPixel.y-firstPixel.y;
  const length=Math.hypot(dx,dy);
  if(length<2) return;
  const desiredLength=Math.hypot(x1-x0,y1-y0);
  const angle=Math.atan2(y1-y0,x1-x0)-Math.atan2(dy,dx);
  const roll=clamp(Math.atan2(Math.sin(angle),Math.cos(angle)),-.54,.54)*weight;
  const scale=lerp(1,clamp(desiredLength/length,.54,2.15),weight);
  const a=scale*Math.cos(roll), b=scale*Math.sin(roll);
  const cx=(firstPixel.x+secondPixel.x-shotWidth)*.5, cy=(firstPixel.y+secondPixel.y-shotHeight)*.5;
  const tx=lerp(cx,(x0+x1-shotWidth)*.5,weight)-a*cx+b*cy;
  const ty=lerp(cy,(y0+y1-shotHeight)*.5,weight)-b*cx-a*cy;
  clipAdjustment.set(a,b*shotHeight/shotWidth,0,2*tx/shotWidth,
    -b*shotWidth/shotHeight,a,0,-2*ty/shotHeight, 0,0,1,0, 0,0,0,1);
  camera.projectionMatrix.premultiply(clipAdjustment);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

export function plasma(hex, power, taper = .62, softness = 0) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { heat: { value: color(hex) }, power: { value: power }, clock: { value: 0 },
      taper: { value: taper }, reach: { value: 1 }, softness: { value: softness } },
    vertexShader: `
      uniform float taper, reach; varying vec2 tex; varying vec3 n, at;
      void main() {
        tex = uv;
        vec3 p = position;
        p.xz *= mix(1.0, taper, uv.y);
        p.y = (p.y+.5)*reach-.5;
        vec4 q = vec4(p,1.0);
        vec3 normalLocal = normal;
        #ifdef USE_INSTANCING
          q = instanceMatrix*q;
          normalLocal = mat3(instanceMatrix)*normal;
        #endif
        at = (modelMatrix*q).xyz;
        n = normalize(mat3(modelMatrix)*normalLocal);
        gl_Position = projectionMatrix * viewMatrix * vec4(at,1.0);
      }`,
    fragmentShader: `
      uniform vec3 heat; uniform float power, clock, softness; varying vec2 tex; varying vec3 n, at;
      void main() {
        float face = max(.035, abs(dot(normalize(n), normalize(cameraPosition-at))));
        float fringe = sin(tex.x*94.25+tex.y*17.0-clock*17.0)*.15
          + cos(tex.x*37.699-tex.y*68.0+clock*21.7)*.135
          + sin(tex.y*124.0-clock*51.0)*.095;
        float endFade = 1.0-smoothstep(.25,1.0,tex.y);
        float density = pow(face,1.0+softness*2.5)*endFade
          * (.71+fringe*(1.0-softness*.55)) * smoothstep(0.0,.028,tex.y);
        gl_FragColor = vec4(heat * power, density);
      }`
  });
}

export function shaft(parent, material, at, direction, diameter, height) {
  const body = mesh(parent, new THREE.CylinderGeometry(.5, .5, 1, 24, 8, true), material);
  body.position.copy(at).addScaledVector(direction, height * .5);
  body.quaternion.setFromUnitVectors(up, direction);
  body.scale.set(diameter, height, diameter);
  return body;
}
