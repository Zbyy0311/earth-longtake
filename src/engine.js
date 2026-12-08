import * as THREE from 'three';
import {
  Pieces, TAU, cameraTrack, dome, emissive, fitFrame, glslNoise, lights, mesh, plasma,
  polar, random, shaft, smooth, softPatchTexture, steel, v
} from './core.js';
import { engineFraming } from './alignment.js';

function annulus(scene, inner, outer, y, material) {
  const object = mesh(scene, new THREE.RingGeometry(inner, outer, 144), material, 0, y, 0);
  object.rotation.x = -Math.PI / 2;
  return object;
}

function engineStructure(scene) {
  const rand = random(118470);
  const armor = new Pieces('box', steel(0xffffff, .54, .58));
  const detail = new Pieces('box', steel(0xffffff, .62, .48));
  const cylinders = new Pieces('cylinder', steel(0xffffff, .58, .52));
  const lightsOn = new Pieces('box', emissive(0xffffff, 2.6));
  const channels = new Pieces('box', emissive(0xffffff, 3.4));
  const ash = [0x465157,0x495359,0x646d6e,0x39464d,0x4a555c,0x778185,0x555755];
  const bronze = [0x796452,0x9e7755,0x59524b,0x806552,0x6d584c,0x988071];
  const pick = (a) => a[Math.floor(rand() * a.length)];
  function sector(batch, angle, r, y, wide, high, thick, hex) {
    const p = polar(angle,r,y);
    batch.add(p.x,p.y,p.z,thick,high,wide,hex,0,-angle,0);
  }
  function ring(radius, y, thickness, height, count, warm = false) {
    for (let i = 0; i < count; i++) {
      const a = i * TAU / count;
      sector(armor,a,radius,y,TAU*radius/count*1.002,height,thickness,pick(warm ? bronze : ash));
      if (i % 2 === 0) sector(detail,a,radius-thickness/2-.08,y+height*.27,TAU*radius/count*.89,.49,1.02,0x8d8981);
    }
  }
  const base = steel(0x303b43, .42, .83);
  annulus(scene, 0, 115, -3.1, base);
  annulus(scene, 22, 91, -.62, steel(0x4d5051, .54, .66));
  ring(108,-.4,15,9,96);
  ring(103,5.9,11,6,96);
  ring(100,12.8,10.4,8.2,108);
  ring(96.9,19.4,8.5,5.4,108);
  ring(92.3,24.3,6.75,4.8,108,true);
  ring(89.5,21.7,2.3,6.5,132,true);
  ring(83,9.9,4.7,4.1,108,true);
  ring(69.5,.6,8,1.25,90);
  ring(54,.45,4,.95,88);
  ring(38,1.1,3.9,1.8,84);
  ring(27.8,2.29,5.3,4.3,72,true);
  ring(23.3,5.29,4.5,3.18,72);
  ring(16.5,6.9,6.5,5.93,60,true);
  ring(12.4,11.1,4.5,3.35,60,true);
  ring(10,14.4,3.4,3.1,60,true);
  ring(8.6,16.5,2.7,1.35,64,true);
  annulus(scene, 0, 7.3, 15.9, emissive(0xe7886c, 1.76));
  annulus(scene, 0, 5.9, 15.98, emissive(0xf3b183, 2.2));

  for (let i = 0; i < 40; i++) {
    const a = i * TAU / 40;
    const foot = polar(a, 86, -1.3), head = polar(a, 95, 26.6), flank = polar(a+.035,99,12);
    armor.span(foot, head, 3.66, 3.12, pick(bronze));
    armor.span(flank, head, 1.65, 2.3, pick(ash));
    detail.span(polar(a,84.2,2),polar(a,91.9,25.4),.68,.72,0xafa189);
    channels.span(polar(a,84.66,6),polar(a,91.86,26.61),.19,.31,0xff9d60);
    const upper = polar(a,94.1,27.8);
    cylinders.add(upper.x,upper.y,upper.z,1.9,2+rand()*3,1.9,pick(ash));
    lightsOn.add(upper.x,upper.y+2.05,upper.z,.39,.25,.39,0xfc6047);
    for (let j = 0; j < 4; j++) {
      const stand = polar(a+.018*(j-1.5), 91.8, 25.2+rand()*.4);
      lightsOn.add(stand.x,stand.y,stand.z,.44,.35,.44, j % 3 ? 0xffd2a0 : 0x85c7d7);
    }
  }
  for (let i = 0; i < 12; i++) {
    const a = i * TAU / 12;
    for (const s of [-1,1]) {
      const wing = a + s * .036;
      const end = polar(wing,87,8.1);
      const near = polar(wing,12,5.5);
      armor.span(near,end,2.8,3.1,pick(ash));
      detail.span(polar(wing,18,6.9),polar(wing,84,9.1),1.12,1.24,0xb0a89a);
      for (let j=0;j<15;j++) {
        const r = 18.2 + 4.45 * j;
        const p = polar(wing, r, 7.1+(r-18)*.032);
        const angle = wing+s*.022;
        channels.span(polar(angle,r-.8,p.y+.11),polar(angle,r+1.08,p.y+.17),.32,.26,
          j%4 ? 0xffad73 : 0xffe0bc);
        if (j % 3 === 0) {
          detail.span(p, polar(wing+s*.08,r+2.2,1.4), .73,.76, pick(ash));
        }
      }
    }
    sector(armor,a+.12,73,4.2,7.6,7.8,12.8,pick(ash));
    sector(armor,a+.12,73,8.37,7.76,.55,12.8,0x777d7c);
    for (let j = 0; j < 5; j++) {
      sector(lightsOn,a+.12+.017*(j-2),79.5,6.1,.56,.71,.22,0xffbb87);
    }
  }
  for (let i = 0; i < 210; i++) {
    const a = i / 210 * TAU;
    sector(detail,a,89.9,16.6,.79,5.2,.9,pick(bronze));
    sector(lightsOn,a,88.85,16.0,.35,.23,.18,i % 6 ? 0xffbd8c : 0xffffff);
    sector(detail,a,107.65,11.1,1.47,5.7,.85,pick(ash));
    sector(lightsOn,a,107.9,12.48,.32,.25,.31,i % 9 ? 0x91b7d2 : 0xffb06c);
  }
  for (let i = 0; i < 48; i++) {
    const a = i * TAU / 48;
    detail.span(polar(a,23,2.3),polar(a,9,16),.56,.68,0xb69c81);
    channels.span(polar(a,16.47,7.7),polar(a,9.04,16.45),.25,.26,0xffa977);
  }
  for (let i = 0; i < 16; i++) {
    const a = i * TAU / 16;
    const edge = polar(a, 111, 8.4), end = polar(a, 149 + rand() * 17, 6.2);
    armor.span(edge, end, 8.4, 8.4, pick(ash));
    detail.span(polar(a,110,10.2), polar(a,151,9.1), 2.85, 2.2, pick(ash));
    for (let j = 0; j < 8; j++) {
      const p = polar(a, 113 + j * 4.45, 10.13);
      lightsOn.add(p.x,p.y,p.z,.41,.26,.41,j%3 ? 0xeacaa4 : 0xf65f43);
    }
  }
  for (const group of [armor, detail, cylinders, lightsOn, channels]) group.mesh(scene);
  return { channels: channels.material, lamps: lightsOn.material };
}

function coreSprite(world, at, size, hue, map) {
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
    map, color: hue, opacity: .7, transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending
  }));
  sprite.position.copy(at);
  sprite.scale.set(size, size*.6, 1);
  world.add(sprite);
  return sprite;
}

function sparks(scene) {
  const rand = random(33859);
  const data = new Float32Array(3500 * 3);
  for (let i = 0; i < data.length; i++) data[i] = rand();
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(data,3));
  const material = new THREE.ShaderMaterial({
    transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
    uniforms: { clock: { value: 0 }, amount: { value: 0 } },
    vertexShader: `uniform float clock, amount; varying float a;
      void main() {
        float theta = position.x * 6.2831853;
        float age = fract(position.y + clock * (.17+position.z*.35));
        float r = 12.0+position.z*72.0;
        r = mix(r, r*.66,age*.6);
        vec3 p = vec3(cos(theta)*r,6.0+age*(32.0+position.z*82.0),sin(theta)*r);
        vec4 mv = viewMatrix*vec4(p,1.0);
        gl_Position = projectionMatrix*mv;
        gl_PointSize = clamp((.7+position.z*2.6)*120.0 / -mv.z, .8, 4.9);
        a = amount * (1.0-age) * smoothstep(0.0,.105,age);
      }`,
    fragmentShader: `varying float a; void main() {
      float tail = pow(max(0.0,1.0-length((gl_PointCoord-.5)*vec2(3.1,1.8))),2.0);
      gl_FragColor=vec4(3.9,1.61,.63,a*tail);
    }`
  });
  const particles = new THREE.Points(geometry,material);
  particles.frustumCulled = false;
  scene.add(particles);
  return material.uniforms;
}

export function engineScene() {
  const world = new THREE.Scene();
  world.fog = new THREE.FogExp2(0x8195ad, .0012);
  const camera = new THREE.PerspectiveCamera(40, 2.56, .10, 5200);
  const sky = dome(world);
  const below = mesh(world,new THREE.PlaneGeometry(1480,1480),new THREE.ShaderMaterial({
    vertexShader: `varying vec3 at; void main(){
      vec4 p=modelMatrix*vec4(position,1.0); at=p.xyz;
      gl_Position=projectionMatrix*viewMatrix*p;
    }`,
    fragmentShader: `varying vec3 at;
      ${glslNoise}
      void main(){
        float haze=fb(at*.022+19.0);
        vec3 c=mix(vec3(.058,.093,.143),vec3(.215,.282,.348),smoothstep(.26,.72,haze));
        float distanceFade=smoothstep(282.0,724.0,length(at.xz));
        gl_FragColor=vec4(mix(c,vec3(.34,.405,.49),distanceFade),1.0);
      }`
  }),0,-15.1,0);
  below.rotation.x = -Math.PI/2;
  lights(world, 0xadbad8, 0x655e66, 0xf0e7e7, 2.2, v(-.7,.75,.12), 1.08);
  const warmLight = new THREE.PointLight(0xff9259, 9500, 210, 1.7);
  warmLight.position.set(0, 21, 0);
  world.add(warmLight);
  const heat = engineStructure(world);
  const rand = random(412930);
  const yellow = plasma(0xff9878, 1.1, .81), hot = plasma(0xffdac2, 3.2, .70);
  const ionHaze = plasma(0xfe97c9, .25, .85);
  for (let i = 0; i < 78; i++) {
    const angle = i * TAU / 78;
    const radius = 77 + rand() * 13;
    const p = polar(angle, radius, 12 + rand() * 8);
    const dir = v(p.x*.0014,.99,p.z*.0014).normalize();
    shaft(world, yellow, p, dir, .8 + rand()*2.1, 48 + rand()*78);
    if (i % 2 === 0) shaft(world, hot, p, dir, .27 + rand()*.62, 33 + rand()*66);
    if (i % 3 === 0) shaft(world, ionHaze, p, dir, 4.1 + rand()*5.6, 94 + rand()*84);
  }
  for (let i = 0; i < 24; i++) {
    const angle = i * TAU / 24;
    const p = polar(angle, 14 + rand()*5, 7.4);
    shaft(world, hot, p, v(-p.x*.003,1,-p.z*.003).normalize(), .26+rand()*.37, 27+rand()*38);
  }
  const outer = plasma(0x599dff, .47, .82), inner = plasma(0xc0e8ff, 4.2, .68), white = plasma(0xe7f6ff, 8.4, .88);
  const source = v(0,16,0);
  const blueColumn = [shaft(world, outer, source, v(0,1,0), 24, 520),
    shaft(world, inner, source, v(0,1,0), 8.9, 480),
    shaft(world, white, source, v(0,1,0), 3.1, 450)];
  const patch = softPatchTexture();
  const warmGlow = coreSprite(world, v(0,18,0), 108, 0xff9c6c, patch);
  const cobalt = coreSprite(world, v(0,29,0), 69, 0x8bcaff, patch);
  const particles = sparks(world);
  const rim = Array.from({length:96},(_,i) => polar(i*TAU/96,94.8,25.4));
  // Entry sweep 24.85-27.00s: camera glides leftward (-cameraRight) while aiming right-of-center
  // so the massive engine shoulder & crater sweep cleanly from LEFT/BOTTOM-LEFT rightward into center,
  // preserving 27.00-30.55s monotonic ascent along the blue plasma column.
  const track = cameraTrack([
    [23.5, -36, 72,190,  96,34,74, 44.5, -7.8],
    [25.2, -68, 95,168,  72,26,56, 43.2, -5.2],
    [26.1, -88,108,150,  28,13,22, 41.8, -3.4],
    [27.0,-103,123,136,   2, 9, 0, 42.0, -2.4],
    [28.1,-106,151,159,   1,14, 0, 42.5, -1.4],
    [29.05,-94,182,146,   1,24, 0, 43.0,  0.4],
    [29.65,-38,214, 68,   0,138,0, 44.2,  4.4],
    [30.55, -6,272, 24,   0,256,0, 42.0,  6.2]
  ]);
  return {
    world, camera,
    seek(t, aspect) {
      track(camera, t, aspect);
      const match = smooth(26.15,27.15,t)*(1-smooth(29.29,29.49,t));
      if (match > 0) fitFrame(camera,rim,engineFraming(t),match);
      sky.sky.position.copy(camera.position);
      sky.uniforms.clock.value = t;
      const ignite = smooth(25.7,27.0,t);
      const blue = smooth(29.29,29.70,t);
      const flick = .97 + .028*Math.sin(t*32) + .018*Math.sin(t*57);
      warmLight.intensity = (6900+16100*ignite)*flick;
      heat.channels.color.setRGB(3.4*ignite,3.4*ignite,3.4*ignite);
      yellow.uniforms.power.value = (1.19+1.38*ignite)*flick;
      hot.uniforms.power.value = (1.41+2.10*ignite)*flick;
      ionHaze.uniforms.power.value = (.35+.61*ignite)*flick;
      outer.uniforms.power.value = blue*(.67+.84*smooth(29.6,30.9,t));
      inner.uniforms.power.value = 5.88*blue*flick;
      white.uniforms.power.value = 11.0*blue*flick;
      for (const jet of [yellow,hot,ionHaze,outer,inner,white]) jet.uniforms.clock.value = t;
      for (const item of blueColumn) item.visible = blue > 0;
      warmGlow.material.opacity = .18+ignite*.35;
      cobalt.material.opacity = blue*.95;
      particles.clock.value = t;
      particles.amount.value = ignite*.75;
    }
  };
}
