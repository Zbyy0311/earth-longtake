import * as THREE from 'three';
import {
  atmosSprites, cameraTrack, clamp, color, dome, fbm,
  fitFrame, fitLandmarks, frameOffset, glslNoise, lerp, lights, mesh, noise, screenPosition, smooth,
  v
} from './core.js';
import { cutterFraming, excavatorFraming, gateFraming, loaderFraming } from './alignment.js';
import { buildQuarry, excavatorPivot, excavatorWheel, loaderCenter } from './quarry-works.js';
import { buildEngineBase, gateLights } from './engine-base.js';
import { driftingSnow } from './mine-weather.js';

function heightAt(x, z) {
  const wide = fbm(x * .012 + 8, z * .012 - 18);
  const rills = noise(x * .085 + 14, z * .027 - 3);
  const cut = -8.1*Math.exp(-((x+151)**2/4860+(z-224)**2/6250));
  const hill = smooth(110, 236, Math.abs(x + 26)) * (7 + 67 * wide ** 1.85);
  const peaks = smooth(172, 410, Math.abs(x + 30)) * (14 + 122 * (1 - Math.abs(2 * wide - 1)) ** 2);
  const ridgeFold=1-Math.abs(2*fbm(x*.029+36.0,z*.011+61.7)-1);
  const farRidge = smooth(488, 708, z) * (26 + 132 * wide ** 1.9+64*ridgeFold**5.2);
  const rough = (wide - .48) * 6 + (rills - .5) * .8;
  const quarry = lerp(cut,Math.round(cut*1.63)/1.63,smooth(130,167,z)*(1-smooth(266,303,z)));
  const shelf=1.1*smooth(154,242,-x)*smooth(197,248,z)*(1-smooth(328,408,z))*(.5+.5*Math.cos((z-x*.19)*.42));
  const debrisRidge=7.4*Math.exp(-((x+124+(z-240)*.30)**2/577+(z-245)**2/940))*(.82+wide*.45);
  return rough + quarry + hill + peaks + farRidge + shelf + debrisRidge - .12;
}

function terrain(scene) {
  const geo = new THREE.PlaneGeometry(1580, 1420, 306, 271);
  geo.rotateX(-Math.PI / 2);
  geo.translate(-35, 0, 233);
  const positions = geo.attributes.position;
  for (let i = 0; i < positions.count; i++) {
    positions.setY(i, heightAt(positions.getX(i), positions.getZ(i)));
  }
  geo.computeVertexNormals();
  const surface = new THREE.MeshStandardMaterial({ roughness: .86, metalness: .028 });
  surface.onBeforeCompile = (program) => {
    program.vertexShader = program.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 frostPoint, frostNormal;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nfrostPoint=position; frostNormal=normal;');
    program.fragmentShader = program.fragmentShader
      .replace('#include <common>', `#include <common>\nvarying vec3 frostPoint, frostNormal;\n${glslNoise}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 at = frostPoint;
        vec3 p = vec3(at.x,at.y*.84,at.z);
        vec3 norm = normalize(frostNormal);
        float m = fb(p*.11);
        float coarse = fb(p*.025+7.0);
        float grit = noise3(p*1.68);
        float granular = noise3(p*17.6+9.3)*.54+noise3(p*9.61+17.4)*.46;
        float fleck = fb(p*.635+11.0);
        float tilted = (1.0-norm.y) * .82;
        float veins = pow(1.0-abs(noise3(p*vec3(.45,1.18,.35)+6.0)*2.0-1.0),5.0);
        float rockMask = smoothstep(.44,.68,m*.79+tilted+coarse*.19+veins*.15+(granular-.5)*.18);
        vec3 snow = mix(vec3(.25,.31,.385),vec3(.75,.80,.85),.43+m*.63);
        vec3 rock = mix(vec3(.065,.085,.110),vec3(.28,.29,.30),fleck);
        vec3 base = mix(snow, rock, rockMask*.84);
        float eastRail=abs(fract((at.x+at.z*.079)/21.0+.5)-.5)*21.0;
        float westRail=abs(fract((at.x-at.z*.213)/31.0+.5)-.5)*31.0;
        float crease=min(eastRail,westRail);
        float running=1.0-smoothstep(.34,.88,abs(crease-2.7));
        float tireWear=running*smoothstep(25.0,72.0,at.z)*(1.0-smoothstep(276.0,352.0,at.z));
        base *= 1.0-.30*tireWear;
        float rutLocal = abs(at.x+.14*sin(at.z*.27))-2.42;
        float ruts = 1.0-smoothstep(.20,.84,abs(rutLocal));
        float trackGrain = .5+.5*sin(at.z*21.3+rutLocal*15.2)*sin(at.z*20.7-rutLocal*21.0);
        float slush = 1.0-smoothstep(.18,.88,abs(abs(at.x)-3.5));
        float road = (1.0-smoothstep(6.8,9.6,abs(at.x))) * smoothstep(-245.0,-169.0,at.z)
          * (1.0-smoothstep(143.0,171.0,at.z));
        vec3 ice = mix(vec3(.13,.185,.257),vec3(.58,.632,.69),m*.77+.055*grit);
        ice *= 1.0-(.31+.23*trackGrain)*ruts-.14*slush;
        ice += vec3(.12,.125,.132)*noise3(p*vec3(.41,1.0,.045));
        base = mix(base, ice, road*.92);
        diffuseColor.rgb = base*(.77+grit*.23+granular*.20);
      `);
  };
  const ground = mesh(scene, geo, surface);
  ground.castShadow = false;
  ground.frustumCulled = false;
}

export function miningScene() {
  const world = new THREE.Scene();
  const fog = color(0x95a7b6);
  world.fog = new THREE.FogExp2(fog, .0024);
  const camera = new THREE.PerspectiveCamera(40, 2.56, .065, 5000);
  const sky = dome(world);
  const lightDirection = v(-.5,.72,-.43).normalize();
  const keyLight = lights(world, 0xb8cbe1, 0x687c92, 0xebf0f3, 1.98, lightDirection, 1.69);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048,2048);
  keyLight.shadow.bias = -.00015;
  keyLight.shadow.normalBias = .085;
  keyLight.shadow.camera.near = .5;
  keyLight.shadow.camera.far = 425;
  world.add(keyLight.target);
  terrain(world);
  const quarry = buildQuarry(world,heightAt);
  buildEngineBase(world,heightAt);
  const groundHaze = atmosSprites(world,922,22,(rand,i) =>
    [-215+rand()*348, 2+rand()*9, 73+rand()*429, 39+rand()*73, 4+rand()*8+(i%4)*1.5], .31);
  const raisedDust = atmosSprites(world,416,25,(rand,i) => i<12
    ? [-130+rand()*25,2.0+rand()*19,190+rand()*32,20+rand()*15,12+rand()*14]
    : [-154+rand()*35,2.8+rand()*10,231+rand()*24,17+rand()*20,7+rand()*13],.40);
  const basinVapor=atmosSprites(world,8392,24,(rand)=>
    [-166+rand()*165,20+rand()*47,317+rand()*171,27+rand()*57,8+rand()*18],.31);
  const snow = driftingSnow(world);
  const track = cameraTrack([
    [9.41, -64,22.1,185,               -110,6.8,220,44,.1],
    [9.79, -72,19.7,187,               -116,9.3,228,43,-2.1],
    [9.97, -77,18.5,188,               -116,8.3,229,43,-2.5],
    [10.24,-90.0,17.8,197,             -121,9.7,233,42,-4.1],
    [10.51,-98,24.0,208,               -140,7.8,237,43,-5.7],
    [10.94,-102,31.5,222,              -153,7.0,252,44,-6.1],
    [11.21,-101,34.9,219,              -156,5.7,251,43,-6.8],
    [11.57,-95.0,36,203,               -156,10.6,239,44,-6.7],
    [11.81,-97,40.5,190,               -151,13.8,238,43,-6.6],
    [12.10,-99,42.2,180.5,             -144,11.6,241,43,-5.9],
    [12.59,-100,41.4,177.9,            -143,10.6,242,43,-5.0],
    [13.00,-103,40.0,178,              -142,9,243,43,-4.5],
    [13.48,-104.5,35.7,183,            -147,9.4,239,43,-3.5],
    [13.94,-107.5,29.2,196,            -143,9.9,242,43,-2.1],
    [14.25,-109,22.8,207.2,            -145,12.0,252,44,1.3],
    [14.65,-110,17.9,213,              -143,8.8,252,44,3.6],
    [14.98,-108,12.68,218,             -137,10.1,246,44,4.1],
    [15.31,-105.4,10.23,222,           -138,12.1,248,44,3.8],
    [15.62,-103.6,10.6,230,            -141,10.8,246,44,1.2],
    [16.00,-102,15.7,231.8,            -139.2,8.9,247,44,-2.3],
    [16.50,-100,24,234,                -133,9,254,45,-4],
    [19.02,-69.2,71.0,395.3,             -78,25.5,545,44,-3.6],
    [19.31,-70.0,62.9,380.4,             -73,24.8,528,44,-4.1],
    [19.59,-69.0,51.5,366.1,             -73,28.7,506,43,-1.3],
    [19.82,-67.2,41.7,351.8,             -70,34.5,477,42,1.6],
    [19.95,-67.1,36.3,346.7,             -67.8,35.7,472,42,2.2],
    [20.04,-66.65,36.9,337.5,            -67.6,33.5,470,42,4.3],
    [20.13,-66.2,37.7,329.0,             -67.4,31.0,476,42,5.0],
    [20.25,-65.8,39.2,319.9,             -68.4,27.8,480,42,5.9],
    [20.38,-64.5,40.9,307.8,             -68.2,27.1,487,42,6.8],
    [20.52,-61.9,43.6,294.6,             -66.8,24.7,489,42,7.2],
    [20.80,-55.0,50.2,275.1,             -72.3,30.3,493,42,7.6],
    [21.22,-46.8,62.3,250.7,             -77.2,32.5,490,42,7.8],
    [21.64,-41.0,72.7,240.6,             -79.9,36.5,487,43,7.0],
    [22.07,-43.7,87.0,251.4,             -79.8,38.1,474,42,6.1],
    [22.55,-49.2,101.8,276.8,            -77.4,42.0,469,44,5.6],
    [22.92,-54.0,114.6,303.2,            -71.0,54.9,481,44,4.7],
    [23.30,-54.7,131.4,333.0,            -61.4,62.2,500,45,3.6],
    [23.81,-51.1,155.0,379.0,            -55.0,75.0,540,44,2.6],
    [24.45,-41.3,197.0,447.0,            -48.4,111,621,44,1.7],
    [25.25,-33.6,239.0,524.6,            -38.7,147,720,44,.7],
    [26.40,-29.0,290,639.0,              -35.2,201,835,44,0]
  ]);
  const focus = v(0,0,0), forward = v(0,0,0);
  const machineScreen=new THREE.Vector2();
  const cutStart=15.76, cutEnd=18.26;
  return {
    world, camera,
    seek(t, aspect, pixelHeight) {
      track(camera, t, aspect);
      if(t > 9.5 && t < 11.19) {
        screenPosition(camera,loaderCenter,machineScreen);
        const [x,y]=loaderFraming(t);
        const match=.76*smooth(9.50,9.79,t)*(1-smooth(10.88,11.19,t));
        frameOffset(camera,clamp(x-machineScreen.x,-67,67)*match,clamp(y-machineScreen.y,-41,41)*match);
      }
      if(t > 11.57 && t < 14.64) {
        fitLandmarks(camera,excavatorWheel,excavatorPivot,excavatorFraming(t),
          smooth(11.57,11.87,t)*(1-smooth(14.22,14.64,t)));
      }
      if(t>cutStart && t<cutEnd) {
        fitFrame(camera,quarry.cutterBounds,cutterFraming(t),
          smooth(cutStart,16.03,t)*(1-smooth(18.09,cutEnd,t)));
      }
      if(t > 19.90 && t < 20.63) {
        fitLandmarks(camera,...gateLights,gateFraming(t),
          .87*smooth(19.90,19.96,t)*(1-smooth(20.45,20.63,t)));
      }
      sky.sky.position.copy(camera.position);
      sky.uniforms.clock.value = t;
      const basin=smooth(18.0,19.15,t);
      world.fog.density = .00355+.0023*Math.exp(-((t-10.45)**2)*13.5)
        -.00062*basin + .014*smooth(22.30,25.01,t);
      world.fog.color.setRGB(.325-.071*basin,.407-.089*basin,.489-.089*basin);
      keyLight.intensity = 2.21*(1-.37*smooth(21.9,24.8,t));
      camera.getWorldDirection(forward);
      focus.set(camera.position.x,7,camera.position.z).addScaledVector(forward,32);
      keyLight.target.position.copy(focus);
      keyLight.position.copy(focus).addScaledVector(lightDirection,187);
      const extent = 85+smooth(20.4,24.6,t)*85;
      Object.assign(keyLight.shadow.camera,{ left:-extent,right:extent,top:extent,bottom:-extent });
      keyLight.shadow.camera.updateProjectionMatrix();
      keyLight.castShadow = t < 24.12;
      quarry.seek(t);
      for (const p of groundHaze) p.sprite.position.x = p.x + Math.sin(p.seed + t * .20) * 13.1;
      for (const [i,p] of raisedDust.entries()) {
        p.sprite.position.set(p.x + Math.sin(p.seed+t*.41)*5.3,p.y+Math.sin(p.seed+t*.85)*1.6,p.z);
        const loaderDust=i<12, peak=loaderDust?10.53:16.61;
        const focus=Math.exp(-((t-peak)**2)*(loaderDust?4.5:.90));
        p.sprite.material.opacity=p.opacity*(.24+(loaderDust?.96:.68)*focus);
      }
      const fogBank=smooth(17.95,19.3,t)*(.45+.63*smooth(21.0,22.62,t));
      for(const p of basinVapor) {
        p.sprite.position.set(p.x+Math.sin(p.seed+t*.17)*11.2,p.y+Math.cos(p.seed+t*.40)*3.5,p.z+(t-20)*3.6);
        p.sprite.material.opacity=p.opacity*fogBank;
      }
      snow.clock.value = t;
      snow.resolution.value = pixelHeight;
      snow.abundance.value = 1.01 + smooth(19.6, 24.8, t) * .78;
    }
  };
}
