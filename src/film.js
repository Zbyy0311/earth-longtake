import * as THREE from 'three';
import { canvasTexture, channelTrack, glslNoise, shotHeight, shotWidth, smooth } from './core.js';
import { headlightsFraming, sunFraming } from './alignment.js';
import { haulScene } from './haul-scene.js';
import { seekHaulCamera } from './haul-path.js';
import { dollyEnd } from './dolly-route.js';
import { engineScene } from './engine.js';
import { orbitScene } from './orbit.js';
import { stationScene } from './station.js';
import { engineCloudFragment } from './cloud-ray.js';

export const duration = 54.25;
export const frameRate = 24;
export const width = 1600;
export const height = 626;

const fullscreenVertex = `varying vec2 tex; void main() {
  tex = uv; gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

const mixFragment = `
  uniform sampler2D shotA, shotB, cloudLayer;
  uniform float blend, mode, clock, cloudShot;
  ${glslNoise}
  vec3 withCloud(vec3 base, vec2 uv) {
    vec4 clouds = texture2D(cloudLayer,uv);
    return base*(1.0-clouds.a)+clouds.rgb;
  }
  vec3 picture(vec2 uv) {
    vec3 a = texture2D(shotA, uv).rgb;
    if (cloudShot==1.0) a=withCloud(a,uv);
    if (mode>.5 && mode<1.5 && clock>23.65 && clock<24.38) {
      float approach = smoothstep(23.65,23.83,clock)*(1.0-smoothstep(23.92,24.38,clock));
      float bank = fb(vec3(uv*vec2(3.6,3.0)-vec2(.12,.11)*clock,.52));
      float front = 1.0-smoothstep(.25,.61,uv.x);
      vec3 haze = mix(vec3(.095,.142,.205),vec3(.162,.215,.285),bank);
      a = mix(a,haze,approach*front*(.84+.14*bank));
    }
    if (blend <= .0001) return a;
    vec3 b = texture2D(shotB, uv).rgb;
    if (cloudShot==2.0) b=withCloud(b,uv);
    if (blend >= .9999) return b;
    float curtain = sin(blend*3.14159265);
    if (mode < .5) {
      vec3 p = vec3(uv*vec2(7.1,4.6)+vec2(clock*.51,clock*.19),.48);
      float powder = fb(p)*.73 + noise3(p*2.7+3.5)*.27;
      float occluded=1.0-smoothstep(.03,.16,max(a.r,max(a.g,a.b)));
      float edge = smoothstep(.09,.91,blend+(powder-.5)*.10-(.34*occluded+.15*(uv.y-.58))*curtain);
      float cloud = curtain*(.12+powder*.22)*smoothstep(.23,.82,uv.y);
      vec3 mist = mix(vec3(.137,.183,.233),vec3(.26,.31,.37),smoothstep(.22,.72,powder));
      return mix(mix(a,b,edge),mist,cloud*.24);
    }
    if (mode < 1.5) {
      // Both scenes trade visibility behind the same continuous cloud bank.
      float cover = smoothstep(24.85,25.20,clock);
      float reveal = smoothstep(25.29,26.25,clock);
      float opacity = cover*(1.0-reveal*(.35+.65*reveal));
      float dissolve = smoothstep(25.18,25.44,clock);
      vec3 source = mix(a,b,dissolve);
      float luma = dot(source,vec3(.2126,.7152,.0722));
      vec3 matched = vec3(.34+.57*(luma-.34))+.32*(source-vec3(luma));
      source = mix(source,matched,opacity);

      vec3 p = vec3(uv*vec2(4.1,2.8)-vec2(.16,.09)*clock,.9);
      float billow = fb(p)+fb(p*2.6+18.0)*.18;
      vec3 mist = mix(vec3(.255,.270,.293),vec3(.420,.436,.460),smoothstep(.20,.90,billow));
      vec2 glowOffset = (uv-vec2(.33,.76))*vec2(2.35,1.62);
      float glow = exp(-dot(glowOffset,glowOffset)*3.5);
      float transmitted = smoothstep(25.04,25.39,clock);
      mist += vec3(.36,.345,.332)*glow*transmitted*(1.18-.38*billow);
      return mix(source,mist,opacity);
    }
    float offset = uv.x-.5;
    if (mode < 2.5) {
      float blue = exp(-abs(offset)*7.5);
      float center = exp(-abs(offset)*73.0);
      float veil = curtain * (.11+blue*.58);
      return mix(mix(a,b,blend),vec3(.20,.42,.78),veil)
        + vec3(2.4,5.5,7.1)*pow(curtain,2.2)*center;
    }
    float boundary = mix(-.15,1.15,pow(blend,.82))+.10*(uv.y-.53);
    float cover = 1.0-smoothstep(boundary-.075,boundary+.125,uv.x);
    return mix(a,b,cover);
  }
`;

function shader(fragmentShader, uniforms) {
  return new THREE.ShaderMaterial({
    vertexShader: fullscreenVertex, fragmentShader, uniforms,
    depthTest: false, depthWrite: false, toneMapped: false
  });
}

function target(w, h, depthBuffer) {
  const depth = depthBuffer ? new THREE.DepthTexture(w,h,THREE.UnsignedIntType) : null;
  return new THREE.WebGLRenderTarget(w, h, {
    type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
    depthBuffer, depthTexture: depth, stencilBuffer: false, samples: depthBuffer ? 2 : 0
  });
}

function titleCard() {
  return canvasTexture(3200, 1252, (ctx) => {
    ctx.scale(2,2);
    ctx.shadowColor = 'rgba(4,9,16,.97)';
    ctx.shadowBlur = 14;
    ctx.fillStyle = '#cf332c';
    ctx.fillRect(165,428,9,75);
    ctx.fillStyle = '#f0efeb';
    ctx.font = 'italic 600 48px KaiTi, STKaiti, "Microsoft YaHei", serif';
    const name = '领航员国际空间站';
    for (const [i, character] of [...name].entries()) ctx.fillText(character, 190+i*45,473);
    ctx.fillStyle = '#e0e1e2';
    ctx.font = '600 18px "Arial Narrow", Bahnschrift, sans-serif';
    ctx.fillText('THE NAVIGATION PLATFORM INTERNATIONAL SPACE STATION',190,500);
  });
}

const ascentFlare = channelTrack([
  [29.28,235,5,0],
  [29.40,233,48,.60],
  [29.55,236,110,1.21],
  [29.77,236,97,1.05],
  [30.00,229,67,.87],
  [30.50,231,54,.76],
  [31.00,231,48,.72],
  [31.50,226,38,.72],
  [32.00,222,29,.61],
  [32.50,219,17,.43],
  [33.00,218,10,.34],
  [33.55,225,6,.23],
  [34.15,235,4,.10],
  [34.65,235,3,0]
]);

export function createFilmScenes() {
  const scenes = [haulScene(),engineScene(),orbitScene(),stationScene()];
  return scenes;
}

const joins = [[dollyEnd,26.25],[29.40,30.32],[43.10,43.58]];
export { joins as filmJoins };

export function createFilm(canvas) {
  const renderer = new THREE.WebGLRenderer({
    canvas, powerPreference: 'high-performance', alpha: false, antialias: false, preserveDrawingBuffer: true
  });
  renderer.setPixelRatio(1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const first = target(4,4,true), second = target(4,4,true);
  const bloomA = target(4,4,false), bloomB = target(4,4,false);
  const cloudTarget = target(4,4,false);
  const quadScene = new THREE.Scene();
  const quadCamera = new THREE.Camera();
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2,2));
  quad.frustumCulled = false;
  quadScene.add(quad);

  const mix = {
    shotA: { value: first.texture }, shotB: { value: second.texture },
    blend: { value: 0 }, mode: { value: 0 }, clock: { value: 0 },
    cloudLayer: { value: cloudTarget.texture }, cloudShot: { value: 0 }
  };
  const cloudPass = shader(engineCloudFragment,{
    depthMap: { value: first.depthTexture },
    inverseProjection: { value: new THREE.Matrix4() }, cameraWorld: { value: new THREE.Matrix4() },
    eye: { value: new THREE.Vector3() }, clock: mix.clock
  });
  const bright = shader(`varying vec2 tex;
    ${mixFragment}
    void main() {
      vec3 c = picture(tex);
      float brightness = max(c.r,max(c.g,c.b));
      gl_FragColor = vec4(c * smoothstep(.76,1.95,brightness),1.0);
    }`,mix);
  const blur = shader(`varying vec2 tex; uniform sampler2D source; uniform vec2 shift;
    void main() {
      vec3 c = texture2D(source,tex).rgb * .227027;
      c += (texture2D(source,tex+shift*1.38462).rgb+texture2D(source,tex-shift*1.38462).rgb)*.316216;
      c += (texture2D(source,tex+shift*3.23077).rgb+texture2D(source,tex-shift*3.23077).rgb)*.070270;
      gl_FragColor = vec4(c,1.0);
    }`, { source: { value: bloomA.texture }, shift: { value: new THREE.Vector2() } });
  const final = shader(`
    varying vec2 tex;
    uniform sampler2D bloom, title, haulDepth;
    uniform mat4 earlierClip, laterClip;
    uniform vec2 motion, screen, flareOrigin;
    uniform vec4 headlight, blurDepth;
    uniform vec3 blueJet;
    uniform float radial, titleA, grade, flare, fogWash, grainRate, yardShutter;
    ${mixFragment}
    vec3 tonemap(vec3 x) {
      return clamp((x*(2.51*x+.023))/(x*(2.43*x+.59)+.14),0.0,1.0);
    }
    vec3 srgb(vec3 x) {
      return mix(x*12.92,1.055*pow(max(vec3(1.e-9),x),vec3(.4166667))-.055,step(vec3(.0031308),x));
    }
    vec2 cameraSmear(vec2 uv) {
      float depth = texture2D(haulDepth,uv).r;
      vec4 clip = vec4(uv*2.0-1.0,depth*2.0-1.0,1.0);
      vec4 early = earlierClip*clip;
      vec4 late = laterClip*clip;
      if(early.w<=.003 || late.w<=.003) return vec2(0.0);
      vec2 motion = .25*(late.xy/late.w-early.xy/early.w);
      float distance = length(motion*vec2(1.0,screen.y/screen.x));
      return motion*min(1.0,.056/max(distance,.0001));
    }
    vec3 exposedYard(vec2 uv, vec2 offset) {
      float jitter = .14+.72*hash3(vec3(floor(uv*screen),17.0));
      vec3 sampled = vec3(0.0);
      float total = 0.0;
      for(int i=0;i<14;i++) {
        float along = (float(i)+jitter)*(2.0/14.0)-1.0;
        float weight = 1.0-.36*abs(along);
        sampled += texture2D(shotA,uv+offset*along).rgb*weight;
        total += weight;
      }
      return sampled/total;
    }
    float haulLinearDepth(vec2 uv) {
      float depth = texture2D(haulDepth, uv).r;
      float ndcZ = depth * 2.0 - 1.0;
      const float zn = .072, zf = 4100.0;
      return (2.0 * zn * zf) / (zf + zn - ndcZ * (zf - zn));
    }
    vec3 directionalBlur(vec2 uv, vec2 offset, int taps) {
      float jitter = .12 + .76 * hash3(vec3(floor(uv * screen), 29.0));
      vec3 acc = vec3(0.0);
      float wsum = 0.0;
      for (int i = 0; i < 32; i++) {
        if (i >= taps) break;
        float along = (float(i) + jitter) * (2.0 / float(taps)) - 1.0;
        float w = 1.0 - .28 * abs(along);
        acc += picture(clamp(uv + offset * along, vec2(.001), vec2(.999))) * w;
        wsum += w;
      }
      return acc / wsum;
    }
    void main() {
      vec3 c = picture(tex);
      vec2 offset = motion + (tex-vec2(.51,.49))*radial;
      if(yardShutter>.001) {
        offset = offset*(1.0-yardShutter*.65)+cameraSmear(tex)*yardShutter;
        if(dot(offset,offset)>.00000018) c=exposedYard(tex,offset);
      } else if (blurDepth.x > .1) {
        // Dilated-depth 32-tap optical motion blur:
        // blurDepth.w carries exact fgCutRatio (0.68 for Wipe #1/#2, 0.44 for near masts, 0.28 for ultra-near yellow crane so mid-FG masts stay 100% CRISP at 6.48s!)
        float linZ = haulLinearDepth(tex);
        float fgCut = blurDepth.x * max(.20, blurDepth.w);
        float minZ = linZ;
        if (blurDepth.y > .001) {
          float dx = blurDepth.y * (blurDepth.w > .55 ? .28 : .42);
          minZ = min(minZ, haulLinearDepth(clamp(tex + vec2(dx * .50, 0.0), vec2(.001), vec2(.999))));
          minZ = min(minZ, haulLinearDepth(clamp(tex - vec2(dx * .50, 0.0), vec2(.001), vec2(.999))));
          minZ = min(minZ, haulLinearDepth(clamp(tex + vec2(dx, 0.0), vec2(.001), vec2(.999))));
          minZ = min(minZ, haulLinearDepth(clamp(tex - vec2(dx, 0.0), vec2(.001), vec2(.999))));
        }
        float fgMask = 1.0 - smoothstep(fgCut * .80, fgCut, minZ);
        float bgMask = smoothstep(blurDepth.x * 1.24, blurDepth.x * 1.48, linZ) * (1.0 - fgMask);
        vec2 fgOff = vec2(blurDepth.y, 0.0) * fgMask;
        vec2 bgOff = vec2(blurDepth.z, 0.0) * bgMask;
        vec2 totalOff = fgOff + bgOff + offset;
        if (dot(totalOff, totalOff) > .00000036) c = directionalBlur(tex, totalOff, blurDepth.y > .018 ? 32 : 24);
      } else if (dot(offset,offset) > .00000018) {
        c = directionalBlur(tex, offset, 16);
      }
      vec3 glow = texture2D(bloom,tex).rgb;
      vec3 streak = vec3(0.0);
      if (flare>.002) {
        streak = (texture2D(bloom,tex+vec2(.027,0.0)).rgb+texture2D(bloom,tex-vec2(.027,0.0)).rgb)*.074
          + (texture2D(bloom,tex+vec2(.073,0.0)).rgb+texture2D(bloom,tex-vec2(.073,0.0)).rgb)*.039;
      }
      vec2 d = (tex - flareOrigin)*vec2(1.0,2.55);
      float s = exp(-abs(d.y)*320.0) * exp(-abs(d.x)*9.0) * (1.0-smoothstep(0.0,.28,abs(d.x)));
      vec3 flareLight = vec3(.70,.43,.21) * s * flare * .485;
      c += glow*.177 + streak*flare*vec3(.68,.90,1.23) + flareLight;
      if (headlight.z>.001) {
        // Rich cool steel-blue (#5a789c) layered billowing FBM snow clouds (0.0-2.3s) + 3D-locked dual volumetric headlight cones (0.0-2.85s) + 2.875s left snow gust!
        vec2 delta=(tex-headlight.xy)*vec2(1.0,.52);
        float opening = 1.0-smoothstep(.55,1.65,clock);
        float surge = smoothstep(1.65,2.20,clock)*(1.0-smoothstep(2.26,2.52,clock));
        // Smooth mist taper across 2.25-2.82s (no abrupt shutoff at 2.50s!)
        float earlyMist = (1.0-smoothstep(1.90,2.82,clock));
        // High-contrast domain-warped billowing cool steel-blue blizzard clouds (no flat grey soup, no scanlines!)
        vec2 cloudUV = tex * vec2(3.4, 2.1) + vec2(clock * 1.55, -clock * .42);
        float warp = fb(vec3(cloudUV * .80, .31));
        float snowCloud = fb(vec3(cloudUV + vec2(warp * .75, warp * .45), .54)) * .62
          + fb(vec3(tex * vec2(7.8, 4.8) + vec2(clock * 2.9, -clock * .80), .17)) * .38;
        float billow = smoothstep(.22, .86, snowCloud);
        // Smooth mist taper across 2.25 -> 2.50 -> 2.82s (thin 2.25s surge ~40% so dump bed & wheels read cleanly with zero abrupt pop!)
        float mistAlpha = clamp((.09 + .24 * billow) * earlyMist + (.07 + .15 * billow) * surge, 0.0, .34);
        vec3 blueMistCol = mix(vec3(.24,.38,.56), vec3(.66,.78,.92), billow);
        c = mix(c, blueMistCol, mistAlpha);
        // Opening bright snowy headlamp mist veil (0.0-0.85s) parting dramatically as hero surges forward out of mist!
        float frontGlow = (1.0 - smoothstep(.42, 1.08, clock)) * exp(-dot((tex - vec2(.46,.56))*vec2(1.85,2.35), (tex - vec2(.46,.56))*vec2(1.85,2.35)));
        c = mix(c, vec3(.78,.84,.90), frontGlow * (.56 + .28 * billow));
        c += vec3(.14,.11,.08) * (1.0 - smoothstep(.02, .34, tex.y)) * opening * .55;
        // 2.85s turbulent diagonal cool-white snow-spray gust over left side as Wipe #1 sweeps in
        float diagEdge = mix(.34, .48, 1.0 - tex.y) + (billow - .5) * .12;
        float wipeGust = smoothstep(2.74,2.84,clock)*(1.0-smoothstep(2.90,2.98,clock))*(1.0-smoothstep(diagEdge - .14, diagEdge + .08, tex.x));
        c = mix(c, vec3(.76,.84,.92)*(.82+.30*billow), wipeGust*(.58+.34*billow));
        // 3D-locked twin volumetric headlight cones fanning forward-right (upper + lower beams punching cleanly through 1.25-2.75s!)
        float forward = smoothstep(-.03,.20,tex.x-headlight.x);
        float spread = max(.025, headlight.w * (.24 + .55 * max(0.0, tex.x - headlight.x)));
        float beamUpper = exp(-pow((delta.y - .015 + max(0.0,tex.x-headlight.x)*.06) / spread, 2.0));
        float beamLower = exp(-pow((delta.y + .065 + max(0.0,tex.x-headlight.x)*.16) / (spread * .95), 2.0));
        float dualCone = forward * (beamUpper * .92 + beamLower * .78)
          * exp(-max(0.0, tex.x - headlight.x) * mix(1.85, .95, opening + surge * .5)) * (.72 + .28 * snowCloud);
        float core = exp(-pow(delta.x / .042, 2.0) - pow(delta.y / .034, 2.0));
        float streak = exp(-abs(delta.y) * 52.0 - abs(delta.x) * 7.5);
        c += headlight.z * (
          vec3(.76,.88,1.02) * dualCone * (.88 + .35 * opening + .50 * surge)
          + vec3(1.22,1.18,1.10) * core * (.78 + .25 * opening + .35 * surge)
          + vec3(.78,.90,1.04) * streak * (.28 + .16 * opening)
        );
      }
      if (blueJet.z>.001) {
        float x = (tex.x-blueJet.x) + (tex.y-.5)*(.014+.019*sin(clock*4.1));
        float d = abs(x)/max(.003,blueJet.y);
        float core = exp(-d*d*10.5);
        float shower = exp(-d*d*1.7);
        float aqua = exp(-d*1.7)*.37;
        c += blueJet.z*(vec3(2.7,4.1,4.8)*core + vec3(.11,.41,1.18)*shower + vec3(.041,.16,.52)*aqua);
      }
      if (fogWash>.001) {
        float swirls = fb(vec3(tex*vec2(5.2,4.1)+vec2(-clock*.36,clock*.17),.91));
        c=mix(c,vec3(.245,.32,.42),fogWash*(.58+swirls*.53));
      }
      float luma = dot(c,vec3(.2126,.7152,.0722));
      c = mix(vec3(luma),c,.92);
      c *= grade * vec3(.984,1.006,1.041);
      vec2 edge = (tex-.5)*vec2(1.0,.84);
      c *= 1.0-.40*dot(edge,edge)-.46*pow(dot(edge,edge),2.0);
      float grit = hash3(vec3(floor(tex*screen),floor(clock*grainRate+.0001)));
      c = srgb(tonemap(max(vec3(0.0),c)));
      c += (grit-.5)*(.013+.010*smoothstep(.08,.68,luma));
      vec4 card = texture2D(title,tex);
      c = mix(c, srgb(card.rgb), card.a * titleA);
      gl_FragColor = vec4(c,1.0);
    }`, {
    ...mix, bloom: { value: bloomA.texture }, title: { value: titleCard() },
    motion: { value: new THREE.Vector2() }, screen: { value: new THREE.Vector2() },
    flareOrigin: { value: new THREE.Vector2() }, radial: { value: 0 },
    headlight: { value: new THREE.Vector4() }, blurDepth: { value: new THREE.Vector4() },
    blueJet: { value: new THREE.Vector3() },
    titleA: { value: 0 }, grade: { value: 1 }, flare: { value: 0 }, fogWash: { value: 0 },
    grainRate: { value: frameRate }, yardShutter: { value: 0 },
    haulDepth: { value: first.depthTexture }, earlierClip: { value: new THREE.Matrix4() },
    laterClip: { value: new THREE.Matrix4() }
  });

  const scenes = createFilmScenes();
  const shutterEye=new THREE.PerspectiveCamera();
  const dollyShutterEye=new THREE.PerspectiveCamera(35,2.56,.091,4200);
  const clipToWorld=new THREE.Matrix4();
  const transitionModes = [1,2,3];
  let outputWidth = 0, outputHeight = 0, bloomWidth = 0, bloomHeight = 0;
  function resize(w,h) {
    if (w === outputWidth && h === outputHeight) return;
    outputWidth = w;
    outputHeight = h;
    bloomWidth = Math.max(4,Math.round(w/4));
    bloomHeight = Math.max(4,Math.round(h/4));
    renderer.setSize(w,h,false);
    first.setSize(w,h);
    second.setSize(w,h);
    bloomA.setSize(bloomWidth,bloomHeight);
    bloomB.setSize(bloomWidth,bloomHeight);
    cloudTarget.setSize(Math.round(w*.5),Math.round(h*.5));
    final.uniforms.screen.value.set(w,h);
  }
  function pass(destination, material) {
    renderer.setRenderTarget(destination);
    quad.material = material;
    renderer.render(quadScene,quadCamera);
  }
  function shot(index, t, destination) {
    const { camera, world, seek } = scenes[index];
    seek(t,outputWidth/outputHeight,outputHeight);
    renderer.setRenderTarget(destination);
    renderer.render(world,camera);
  }

  function draw(t, w = width, h = height, fps = frameRate) {
    resize(w,h);
    let index = 0;
    while (index < joins.length && t >= joins[index][1]) index++;
    const join = joins[index], transitioning = join && t > join[0];
    mix.blend.value = transitioning ? smooth(join[0],join[1],t) : 0;
    mix.mode.value = transitionModes[index] ?? 3;
    mix.clock.value = t;
    final.uniforms.grainRate.value = fps;
    shot(index,t,first);
    const stage3Haul=index===0 && t>13.07;
    const dollyExposure=.48*smooth(13.07,14.32,t)*(1-smooth(18.95,19.52,t))
      + .44*smooth(19.28,19.92,t)*(1-smooth(20.18,20.60,t));
    const shutter=stage3Haul ? dollyExposure
      : index===0 ? smooth(7.30,7.63,t)*(1-smooth(10.51,10.88,t)) : 0;
    final.uniforms.yardShutter.value=shutter;
    if(shutter>.001) {
      const activeCamera=scenes[index].camera;
      const exposureCamera=stage3Haul ? dollyShutterEye : shutterEye;
      const halfExposure=stage3Haul ? Math.min(.0171,.91/fps) : Math.min(.0125,.74/fps);
      clipToWorld.multiplyMatrices(activeCamera.matrixWorld,activeCamera.projectionMatrixInverse);
      seekHaulCamera(exposureCamera,t-halfExposure,w/h);
      final.uniforms.earlierClip.value.multiplyMatrices(exposureCamera.projectionMatrix,exposureCamera.matrixWorldInverse)
        .multiply(clipToWorld);
      seekHaulCamera(exposureCamera,t+halfExposure,w/h);
      final.uniforms.laterClip.value.multiplyMatrices(exposureCamera.projectionMatrix,exposureCamera.matrixWorldInverse)
        .multiply(clipToWorld);
    }
    if (transitioning) shot(index+1,t,second);
    mix.cloudShot.value = index === 1 ? 1 : (index === 0 && transitioning ? 2 : 0);
    if (mix.cloudShot.value) {
      const camera = scenes[1].camera;
      cloudPass.uniforms.depthMap.value = mix.cloudShot.value === 1 ? first.depthTexture : second.depthTexture;
      cloudPass.uniforms.inverseProjection.value = camera.projectionMatrixInverse;
      cloudPass.uniforms.cameraWorld.value = camera.matrixWorld;
      cloudPass.uniforms.eye.value = camera.position;
      pass(cloudTarget,cloudPass);
    }
    pass(bloomA,bright);
    blur.uniforms.source.value = bloomA.texture;
    blur.uniforms.shift.value.set(1.73/bloomWidth,0);
    pass(bloomB,blur);
    blur.uniforms.source.value = bloomB.texture;
    blur.uniforms.shift.value.set(0,1.48/bloomHeight);
    pass(bloomA,blur);

    // Adaptive depth-masked 32-tap optical blur during Stage 1 (2.66-6.68s):
    // Strict depth isolation: Wipe #1/#2 (fgCut=0.68), soft near masts 5.15-6.05s (fgCut=0.44), ultra-near yellow crane 6.43-6.65s (fgCut=0.28 -> keeps d=39..52m `/` masts 100% CRISP at 6.48s!)
    if (index === 0 && t > 2.66 && t < 6.68) {
      const heroDist = scenes[0].heroDistance(t);
      const wipe1Blur = smooth(2.68, 2.74, t) * (1 - smooth(3.32, 3.38, t));
      const wipe2Blur = smooth(3.04, 3.10, t) * (1 - smooth(3.56, 3.64, t));
      const bgTrackBlur = smooth(3.00, 3.18, t) * (1 - smooth(4.95, 5.25, t));
      const mastBlur = smooth(5.15, 5.30, t) * (1 - smooth(5.90, 6.10, t));
      const craneBlur = smooth(6.43, 6.46, t) * (1 - smooth(6.58, 6.68, t));
      const fgX = .105 * wipe1Blur + .058 * wipe2Blur + .008 * mastBlur + .034 * craneBlur;
      const fgCutRatio = (wipe1Blur + wipe2Blur) > .01 ? .68 : (craneBlur > .01 ? .28 : .44);
      final.uniforms.blurDepth.value.set(heroDist, fgX, .026 * bgTrackBlur, fgCutRatio);
    } else {
      final.uniforms.blurDepth.value.set(0, 0, 0, 0);
    }
    const rush = .72*Math.exp(-((t-10.29)**2)*4.2) + .52*Math.exp(-((t-11.70)**2)*3)
      + .53*Math.exp(-((t-19.96)**2)*2.2);
    const orbitalRush = Math.exp(-((t-43.33)**2)*10.5);
    const stationTurn = Math.exp(-((t-47.91)**2)*5.3);
    const yardTurn=.60*Math.exp(-((t-8.52)**2)*20)+.46*Math.exp(-((t-8.73)**2)*31)
      +.44*Math.exp(-((t-9.64)**2)*31);
    const passingSupport=.0022*Math.exp(-((t-6.493)**2)*173);
    const ordinarySmear=1-smooth(13.07,14.32,t)*(1-smooth(19.46,20.42,t));
    final.uniforms.motion.value.set(
      ordinarySmear*(.014*yardTurn+passingSupport-.0078*orbitalRush-.0046*stationTurn),
      ordinarySmear*(.002*rush)
    );
    final.uniforms.radial.value = ordinarySmear*(.034*rush+.017*yardTurn+.031*orbitalRush+.031*stationTurn);
    final.uniforms.titleA.value = smooth(49.32,49.58,t);
    const quarryExposure = .15*smooth(6.82,7.60,t)*(1-smooth(9.15,9.72,t))
      -.14*smooth(10.95,11.27,t)*(1-smooth(11.82,12.08,t));
    final.uniforms.grade.value = .99+quarryExposure-.08*smooth(23.5,26.45,t)+.15*smooth(38.5,44,t);
    const [sunX,sunY,sunGain] = sunFraming(t);
    final.uniforms.flareOrigin.value.set(sunX/shotWidth,1-sunY/shotHeight);
    final.uniforms.flare.value = .14 + sunGain*.40;
    const [headX,headY,headPower,headWidth] = headlightsFraming(t);
    if (index === 0 && t < 3.05) {
      // Lock volumetric dual headlight cones directly onto hero truck's actual projected 3D bumper headlamps!
      const [lu, lv] = scenes[0].headlightUV();
      const power = Math.max(headPower, .78 * (1 - smooth(2.65, 2.92, t)));
      final.uniforms.headlight.value.set(
        THREE.MathUtils.clamp(lu, .42, .96),
        THREE.MathUtils.clamp(lv, .22, .72),
        power,
        Math.max(headWidth / shotWidth, .085)
      );
    } else {
      final.uniforms.headlight.value.set(headX/shotWidth,1-headY/shotHeight,headPower,headWidth/shotWidth);
    }
    const [jetX,jetWidth,jetPower] = ascentFlare(t);
    final.uniforms.blueJet.value.set(jetX/shotWidth,jetWidth/shotWidth,jetPower);
    const nearSteel = Math.exp(-((t-14.92)**2)*1.8);
    const loaderDust = .24*Math.exp(-((t-10.50)**2)*28)
      + .21*smooth(10.35,10.49,t)*(1-smooth(10.59,10.80,t));
    const clearYard=.030*smooth(5.08,5.95,t)*(1-smooth(8.95,9.70,t));
    const crispStage1=.095*smooth(2.55,3.30,t)*(1-smooth(6.15,7.10,t));
    const handoffMist = .025*smooth(7.23,7.39,t)*(1-smooth(7.44,7.60,t));
    const pitClarity = .061*smooth(7.58,8.02,t)*(1-smooth(15.50,15.75,t));
    final.uniforms.fogWash.value = Math.max(0,(.13+.065*smooth(5.4,9,t)-clearYard-crispStage1-.10*nearSteel+loaderDust
      + handoffMist-pitClarity)
      *(1-smooth(22.8,25.3,t)));
    renderer.setClearColor(0x000000,1);
    pass(null,final);
  }
  const gl = renderer.getContext();
  const extension = gl.getExtension('WEBGL_debug_renderer_info');
  const gpu = extension ? gl.getParameter(extension.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  return { draw, gl, gpu, scenes };
}
