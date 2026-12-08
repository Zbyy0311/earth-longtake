import * as THREE from 'three';
import { TAU, channelTrack, dome, frameOffset, glslNoise, mesh, plasma, random,
  screenPosition, shotHeight, shotWidth, smooth, v } from './core.js';
import { earthFraming, horizonFraming, placeSun } from './alignment.js';

const radius = 110;
const daylight = v(-.25, .54, -.8175).normalize();

function surface(world) {
  const sphere = new THREE.SphereGeometry(radius, 164, 96);
  const material = new THREE.ShaderMaterial({
    uniforms: { sun: { value: daylight }, clock: { value: 0 } },
    vertexShader: `
      varying vec3 p;
      void main() {
        p = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      varying vec3 p; uniform vec3 sun; uniform float clock;
      ${glslNoise}
      float landBlob(vec3 n, vec3 d, float size) {
        return (dot(n, normalize(d)) - size) / (1.0-size);
      }
      void main() {
        vec3 n = normalize(p);
        vec3 q = normalize(n + vec3(fb(n*5.4+9.0)-.5,fb(n*5.4-7.0)-.5,fb(n*5.4+38.0)-.5)*.325);
        float continent = max(landBlob(q,vec3(-.52,.77,-.35),.69),landBlob(q,vec3(-.90,.37,.10),.73));
        continent = max(continent,landBlob(q,vec3(-.63,.58,-.47),.76));
        continent = max(continent,landBlob(q,vec3(-.69,-.13,-.5),.842));
        continent = max(continent,landBlob(q,vec3(.67,-.53,.13),.893));
        float gulf = landBlob(q,vec3(-.2,.60,-.67),.83);
        continent -= max(0.0,gulf)*.7;
        float topo = fb(q*22.1+4.0);
        float land = smoothstep(.075,.16,continent+(topo-.53)*.49);
        float climate = smoothstep(.42,.93,abs(dot(n,normalize(vec3(-.31,.63,.69)))));
        float grit = noise3(q*1260.0)*.30 + noise3(q*433.0)*.70;
        vec3 sea = mix(vec3(.006,.017,.028),vec3(.028,.070,.101),topo);
        sea += vec3(.017,.054,.061) * smoothstep(-.13,.095,continent) * (1.0-land);
        float upland = (.5-.5*cos(topo*9.8))*.34+grit*.18+climate*.35;
        vec3 stone = mix(vec3(.092,.115,.122),vec3(.54,.415,.286),upland);
        stone *= .85+noise3(q*104.0)*.32;
        stone = mix(stone, vec3(.54,.60,.64),climate*.44);
        vec3 base = mix(sea,stone,land);
        float iceCap = smoothstep(.90,.973,abs(dot(n, normalize(vec3(-.35,.61,.72)))) + (topo-.4)*.13);
        base = mix(base,vec3(.31,.37,.41),iceCap*.43);

        float belt = fb(n * 24.0 + 18.41);
        vec3 wind = vec3(fb(n*8.1+27.3)-.48,noise3(n*17.9-18.3)-.5, fb(n*9.3+4.3)-.52);
        vec3 cloudQ = (n + wind*.106 + vec3(clock*.00029,0.0,clock*.00016));
        vec3 fieldsAt = (cloudQ+sin(cloudQ.yzx*25.0)*.005)*vec3(83.0,75.0,85.0)+27.3;
        float fields = fb(fieldsAt);
        float ripple = fb(cloudQ*vec3(288.0,252.0,273.0)+9.2);
        float fringe = noise3(cloudQ*775.0+17.5);
        float front = smoothstep(-.24,.32,n.x+(belt-.49)*.54);
        float puffs = fields*.46 + belt*.28 + ripple*.20 + fringe*.06 + front*.15 - (1.0-front)*.029;
        float clouds = smoothstep(.441,.659,puffs) *.994;
        float side = fb(fieldsAt+vec3(-.44,.38,-.17))-fields;
        float cloudShade = clamp(.43+side*2.15+puffs*.52+(ripple-.5)*.39,.21,1.13);
        float worldCloudShadow = smoothstep(.52,.67,fb(fieldsAt+vec3(.32,-.27,.08)) + front*.08);
        base *= 1.0-worldCloudShadow*.43;
        base = mix(base, mix(vec3(.47,.55,.63),vec3(.75,.57,.38),front*.86)*cloudShade,clouds);

        float direct = dot(n,sun);
        float fullSun = smoothstep(-.17,.21,direct);
        float grazed = pow(max(0.0,direct),.56);
        vec3 warmth = mix(vec3(.76,.94,1.23),vec3(1.25,1.07,.89),front);
        float facing = max(0.0,dot(n,normalize(cameraPosition-p)));
        float rim = pow(1.0-facing,5.1);
        float departure = smoothstep(37.61,39.68,clock);
        vec3 day = base * (.34 + .92*grazed) * warmth + vec3(.046,.105,.208)*rim;
        day *= 1.0-departure*.70*(1.0-pow(max(0.0,direct),.39));
        day *= 1.0-departure*.51*(1.0-pow(1.0-facing,3.1));
        vec3 night = base * mix(vec3(.042,.057,.083),vec3(.009,.012,.020),departure);
        night += vec3(.011,.032,.074)*rim*pow(max(0.0,direct+.68),1.8);
        gl_FragColor = vec4(mix(night,day,fullSun),1.0);
      }`
  });
  mesh(world, sphere, material);
  const atmosphere = new THREE.ShaderMaterial({
    side: THREE.BackSide, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
    uniforms: { sun: { value: daylight }, clock: { value: 0 } },
    vertexShader: `varying vec3 p; void main() {
      p = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);
    }`,
    fragmentShader: `varying vec3 p; uniform vec3 sun; uniform float clock;
      void main() {
        vec3 dir = normalize(p - cameraPosition);
        float away = dot(normalize(cameraPosition),dir);
        float d = length(cross(cameraPosition,dir));
        float high = smoothstep(37.12,39.50,clock);
        float extent = mix(2.95,6.4,high);
        float layer = max(0.0, (d - 109.65) / extent);
        float am = (exp(-layer*4.8)+high*.19*exp(-layer*2.3))
          * (1.0-smoothstep(.39,1.0,layer)) * (1.0-smoothstep(-.125,.085,away));
        vec3 tangent = normalize(cameraPosition - dir * dot(cameraPosition,dir));
        float lit = smoothstep(-.38,.73,dot(tangent,sun));
        vec3 c = mix(vec3(.067,.168,.47),vec3(.25,.60,1.34),lit);
        gl_FragColor = vec4(c,am*(.35+lit*.69));
      }`
  });
  mesh(world,new THREE.SphereGeometry(116.6,144,88),atmosphere);
  return { material, atmosphere };
}

function engines(world) {
  const rand = random(417821);
  const locations = [[v(0,1,0), 116, .91]];
  for (let row=0;row<12;row++) {
    for (let column=0;column<17;column++) {
      const x = (column-8+(rand()-.5)*.8)*.054;
      const z = (row-5.5+(rand()-.5)*.8)*.061+.085;
      if ((Math.abs(x)<.042 && Math.abs(z)<.13) || rand()<.31) continue;
      locations.push([v(x,Math.sqrt(1-x*x-z*z),z),5+Math.pow(rand(),.85)*14.7,.034+rand()*.12]);
    }
  }
  for (let i = 0; i < 155; i++) {
    const angle = i * 2.3999632 + rand() * .29;
    const dist = Math.sqrt((i+.83)/155) * .985;
    const x = Math.cos(angle)*dist, z = Math.sin(angle)*dist;
    const y = Math.sqrt(Math.max(.005,1-x*x-z*z));
    if (Math.abs(x) < .125 && Math.abs(z) < .29) continue;
    locations.push([v(x,y,z),5+rand()*15.5, .065+Math.pow(rand(),1.8)*.20]);
  }
  for (let i = 0; i < 36; i++) {
    const a = i * TAU / 36 + rand() * .13;
    const y = -.35 + rand() * .43;
    const r = Math.sqrt(1-y*y);
    locations.push([v(Math.cos(a)*r, y, Math.sin(a)*r), 8+rand()*14.5, .11+rand()*.16]);
  }
  const narrow = plasma(0xe0f5ff, 4.9, .54, .70);
  const halo = plasma(0x62b9fc, .71, .72, .83);
  const core = plasma(0xe6f6ff, 11.6, .7);
  const beamGeo = new THREE.CylinderGeometry(.5,.5,1,10,7,true);
  const glow = new THREE.InstancedMesh(beamGeo, halo, locations.length);
  const beams = new THREE.InstancedMesh(beamGeo, narrow, locations.length);
  const main = new THREE.InstancedMesh(beamGeo, core, 1);
  const emitters = new THREE.BufferGeometry();
  const data = new Float32Array(locations.length*3);
  const dummy = new THREE.Object3D();
  for (const [i, [n, len, width]] of locations.entries()) {
    const axis = n.clone().lerp(v(0,1,0),.59).normalize();
    dummy.position.copy(n).multiplyScalar(radius-.06).addScaledVector(axis,len*.5);
    dummy.quaternion.setFromUnitVectors(v(0,1,0),axis);
    dummy.scale.set(width*7.3,len,width*7.3);
    dummy.updateMatrix();
    glow.setMatrixAt(i,dummy.matrix);
    dummy.scale.set(width,len,width);
    dummy.updateMatrix();
    beams.setMatrixAt(i,dummy.matrix);
    if (i === 0) {
      dummy.scale.set(width*.47,len,width*.47);
      dummy.updateMatrix();
      main.setMatrixAt(0,dummy.matrix);
    }
    n.clone().multiplyScalar(radius+.26).toArray(data, i*3);
  }
  world.add(glow,beams,main);
  emitters.setAttribute('position',new THREE.BufferAttribute(data,3));
  const material = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { strength: { value: 1 }, height: { value: 626 } },
    vertexShader: `uniform float height; varying float power; void main() {
      vec4 mv = modelViewMatrix*vec4(position,1.0);
      power = smoothstep(.015,.22,dot(normalize(position),normalize(cameraPosition-position)));
      gl_Position = projectionMatrix*mv;
      gl_PointSize = clamp(height * 1.95 / -mv.z, 2.0, 62.0);
    }`,
    fragmentShader: `uniform float strength; varying float power; void main() {
      float r = length((gl_PointCoord-.5)*vec2(1.62,2.0));
      float f = exp(-r*r*9.0)*(1.0-smoothstep(.57,.89,r)) + .58*exp(-r*r*39.0);
      gl_FragColor = vec4(.3,.95,2.1,f*power*strength);
    }`
  });
  const points = new THREE.Points(emitters, material);
  world.add(points);
  const shaftsInCloud = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { amount: { value: 0 }, height: { value: 626 } },
    vertexShader: `
      uniform float height;
      varying float facing, slant;
      void main(){
        vec4 mv=modelViewMatrix*vec4(position,1.0);
        slant=fract(sin(dot(position,vec3(16.31,11.71,23.17)))*23751.693);
        facing=smoothstep(.12,.51,dot(normalize(position),normalize(cameraPosition-position)));
        gl_PointSize=clamp(height*(5.0+8.30*slant)/max(1.0,-mv.z),4.0,height*.49);
        gl_Position=projectionMatrix*mv;
        gl_Position.y+=gl_PointSize*.72/height*gl_Position.w;
      }`,
    fragmentShader: `
      uniform float amount;
      varying float facing,slant;
      void main(){
        vec2 p=gl_PointCoord-vec2(.5,.87);
        float delta = p.x + p.y*(slant-.55)*.26;
        float rise = smoothstep(.10,.25,gl_PointCoord.y)*(1.0-smoothstep(.88,.98,gl_PointCoord.y));
        float column = exp(-pow(delta*40.0,2.0))*.68 + exp(-pow(delta*16.5,2.0))*.24;
        float landing = exp(-dot(p*vec2(13.0,19.0),p*vec2(13.0,19.0)))*.38;
        gl_FragColor=vec4(.29,.64,1.16,(column*rise+landing)*amount*facing);
      }`
  });
  const hazeShafts = new THREE.Points(emitters,shaftsInCloud);
  world.add(hazeShafts);
  return (t,height) => {
    const active = 1 - smooth(36.6,38.73,t);
    const pinpoint = 1 - smooth(38.48,39.94,t);
    const inCloud = smooth(33.72,34.38,t)*(1-smooth(36.70,37.94,t));
    const clear = 1-.86*inCloud;
    glow.visible = beams.visible = main.visible = active > .002;
    points.visible = pinpoint > .002;
    hazeShafts.visible = inCloud>.002;
    shaftsInCloud.uniforms.amount.value=inCloud*(.74-.27*smooth(35.7,37.9,t));
    shaftsInCloud.uniforms.height.value=height;
    halo.uniforms.power.value = active * (.61 + (1 - smooth(31,34,t))*.28)*clear;
    narrow.uniforms.power.value = (1.75 + .11*Math.sin(t*29)) * active*clear;
    core.uniforms.power.value = (8.1 + .19*Math.sin(t*19)) * active*clear
      * (1-.96*smooth(36.79,37.43,t));
    const reach = 1-.68*smooth(33.75,36.2,t)-.237*smooth(36.0,37.64,t);
    for (const part of [halo,narrow,core]) {
      part.uniforms.clock.value = t;
      part.uniforms.reach.value = reach;
    }
    material.uniforms.strength.value = pinpoint * (.94-.35*smooth(34.9,39,t));
    material.uniforms.height.value = height;
  };
}

function horizonY(camera, radius, centerRay, inverseRotation) {
  const matrix = camera.projectionMatrix.elements;
  const rayX = matrix[8]/matrix[0];
  const run = Math.hypot(1,rayX);
  centerRay.copy(camera.position).negate().normalize()
    .applyQuaternion(inverseRotation.copy(camera.quaternion).invert());
  const along = (rayX*centerRay.x-centerRay.z)/run;
  const wide = Math.hypot(along,centerRay.y);
  const tangent = Math.sqrt(1-(radius/camera.position.length())**2);
  const angle = Math.atan2(centerRay.y,along) + Math.acos(Math.min(1,tangent/wide));
  const ndc = matrix[5]*Math.tan(angle)*run-matrix[9];
  return (.5-.5*ndc)*shotHeight;
}

export function orbitScene() {
  const world = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 2.56, .035, 5100);
  const starfield = dome(world,true);
  const earth = surface(world);
  const animateEngines = engines(world);
  const ascent = channelTrack([
    [29.36,.08,3.0,.30,229],
    [30.05,.26,5.7,.75,230],
    [30.50,.38,7.9,1.05,231],
    [31.00,.56,9.5,1.30,231],
    [31.56,.70,11.1,1.60,226],
    [32.00,.81,13.0,1.83,222],
    [32.50,1.08,15.7,2.64,219],
    [33.00,1.42,18.2,3.61,218],
    [33.50,1.80,21.1,5.03,225],
    [34.00,2.57,24.3,7.40,232],
    [34.46,3.72,28.1,10.9,236],
    [35.00,4.69,30.1,13.1,232],
    [35.80,5.90,31.5,15.6,231],
    [36.55,7.13,32.7,18.2,229],
    [37.43,8.80,34.4,22.8,221]
  ]);
  const departure = channelTrack([
    [37.10,.08,.940,.330,-14],
    [37.57,.12,.902,.417,-11],
    [38.14,.15,.860,.489,-6],
    [39.10,.21,.646,.734,1.9],
    [40.10,.24,.268,.929,2],
    [41.40,.25,.154,.956,1.0],
    [43.60,.24,.125,.961,.4]
  ]);
  // Unified low-DOF spherical orbital track covering 32.00-40.60s:
  // [t, logAlt, thetaDeg, phiDeg, lookPitchDeg, yawAzDeg, rollDeg]
  // Guarantees strictly monotonic dr/dt > 0, constant 41 deg FOV (no shear zoom-in),
  // clean horizon exit before 34.0s, continuous arc+rotation across 34.2-37.2s,
  // smooth limb reveal at 37.8s, and seamless C2 handoff to ascent (<=32.0s) & departure (>=40.6s).
  const midOrbit = channelTrack([
    [31.50, Math.log(1.57),   5.62,  3.56, 100.5,  0.0,  -0.38],
    [32.00, Math.log(1.83),   6.68,  3.55,  97.2,  0.0,  -0.30],
    [32.50, Math.log(2.64),   8.02,  3.93,  86.9,  0.0,  -2.78],
    [33.10, Math.log(3.85),   9.80,  4.80,  74.0,  1.2,  -5.10],
    [33.80, Math.log(5.70),  13.20,  7.50,  36.0,  5.5,  -8.20],
    [34.30, Math.log(7.30),  16.40, 10.60,  16.0, 11.0, -11.40],
    [35.20, Math.log(10.60), 22.00, 15.80,   6.0, 19.5, -17.50],
    [36.30, Math.log(15.60), 29.00, 18.80,   4.0, 27.5, -24.20],
    [37.25, Math.log(21.80), 35.80, 18.60,   6.5, 29.0, -25.80],
    [37.85, Math.log(27.50), 41.20, 17.80,  19.5, 22.0, -19.50],
    [38.45, Math.log(37.50), 47.60, 16.80,  23.5, 14.5, -12.00],
    [39.05, Math.log(56.00), 55.20, 15.80,  22.5,  8.5,  -4.50],
    [39.65, Math.log(112.0), 64.50, 15.00,  17.5,  3.5,   1.20],
    [40.15, Math.log(265.0), 73.20, 14.65,  10.5,  0.2,   1.95],
    [40.50, Math.log(464.02),77.43, 14.56,   6.6, -1.9,   1.81],
    [41.00, Math.log(809.66),80.09, 14.64,   3.1, -3.1,   1.30]
  ]);
  const eye = v(0,0,0), up = v(0,1,0), heading = v(0,0,-1), aim = v(0,0,0);
  const farCamera = new THREE.PerspectiveCamera(41,2.56,.035,5100);
  const midCamera = new THREE.PerspectiveCamera(41,2.56,.035,5100);
  const eR = v(0,0,0), eNorth = v(0,0,0), eEast = v(0,0,0), midForward = v(0,0,0), midUp = v(0,0,0), midRight = v(0,0,0);
  const midBasis = new THREE.Matrix4();
  const focus = v(0,radius+7,0), projected = new THREE.Vector2(), origin = v(0,0,0);
  const centerRay = v(0,0,0), inverseRotation = new THREE.Quaternion();
  const quintic = (a, b, x) => {
    const u = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return u * u * u * (10 + u * (-15 + 6 * u));
  };
  return {
    world, camera,
    seek(t,aspect,height) {
      camera.fov = 41;
      camera.aspect = aspect;
      camera.updateProjectionMatrix();

      // Compute legacy ascent camera when active (t < 32.8)
      const wMidIn = quintic(32.00, 32.75, t);
      const wDepOut = quintic(40.10, 40.65, t);

      if (wMidIn < 1) {
        const [x,z,altitude,beamX] = ascent(t);
        const [horizon,roll] = horizonFraming(t);
        const distance = radius + altitude;
        camera.position.set(x,Math.sqrt(distance*distance-x*x-z*z),z);
        up.copy(camera.position).normalize();
        heading.set(0,0,-1).addScaledVector(up,up.z).normalize();
        const pitch = -Math.acos(radius/distance)
          - Math.atan((1-2*horizon/shotHeight)*Math.tan(camera.fov*Math.PI/360));
        camera.up.copy(up);
        aim.copy(camera.position).addScaledVector(heading,Math.cos(pitch)).addScaledVector(up,Math.sin(pitch));
        camera.lookAt(aim);
        camera.rotateZ(roll*Math.PI/180);
        camera.updateMatrixWorld();
        if (t < 35.40) {
          focus.y = camera.position.y+2.5-1.2*smooth(33.35,34.5,t);
          screenPosition(camera,focus,projected);
          frameOffset(camera,Math.max(-60,Math.min(60,beamX-projected.x))*(1-wMidIn),0);
        }
      }

      if (wMidIn > 0 && wDepOut < 1) {
        const [logAlt, thetaDeg, phiDeg, lookPitchDeg, yawAzDeg, rollDeg] = midOrbit(t);
        const dist = radius + Math.exp(logAlt);
        const th = THREE.MathUtils.degToRad(thetaDeg);
        const ph = THREE.MathUtils.degToRad(phiDeg);
        const sTh = Math.sin(th), cTh = Math.cos(th), sPh = Math.sin(ph), cPh = Math.cos(ph);
        eR.set(sTh * sPh, cTh, sTh * cPh);
        eNorth.set(-cTh * sPh, sTh, -cTh * cPh);
        eEast.set(cPh, 0, -sPh);
        midCamera.position.copy(eR).multiplyScalar(dist);

        // Build smooth look direction in local spherical frame {eEast, eNorth, eR}
        const az = THREE.MathUtils.degToRad(yawAzDeg);
        const lp = THREE.MathUtils.degToRad(lookPitchDeg);
        const tanDirX = Math.sin(az), tanDirN = Math.cos(az);
        // Tangential forward direction = cos(az)*eNorth + sin(az)*eEast
        heading.copy(eNorth).multiplyScalar(tanDirN).addScaledVector(eEast, tanDirX);
        // Look direction = -cos(lp)*eR + sin(lp)*heading (lp=0 looks at origin, lp=90 looks along heading)
        midForward.copy(eR).multiplyScalar(-Math.cos(lp)).addScaledVector(heading, Math.sin(lp)).normalize();
        // Up vector perpendicular to midForward: sin(lp)*eR + cos(lp)*heading
        midUp.copy(eR).multiplyScalar(Math.sin(lp)).addScaledVector(heading, Math.cos(lp)).normalize();
        midRight.crossVectors(midForward, midUp).normalize();
        midUp.crossVectors(midRight, midForward).normalize();
        midBasis.makeBasis(midRight, midUp, midForward.clone().negate());
        midCamera.quaternion.setFromRotationMatrix(midBasis);
        midCamera.rotateZ(THREE.MathUtils.degToRad(rollDeg));

        if (wMidIn < 1) {
          camera.position.lerp(midCamera.position, wMidIn);
          camera.quaternion.slerp(midCamera.quaternion, wMidIn);
        } else {
          camera.position.copy(midCamera.position);
          camera.quaternion.copy(midCamera.quaternion);
        }
      }

      if (wDepOut > 0) {
        const [cx,cy,apparentRadius] = earthFraming(t);
        const [ax,ay,az,bank] = departure(t);
        const focal = shotHeight*.5/Math.tan(camera.fov*Math.PI/360);
        const far = radius*Math.hypot(1,focal/apparentRadius);
        eye.set(ax,ay,az).normalize().multiplyScalar(far);
        farCamera.position.copy(eye);
        farCamera.up.set(0, 1, 0);
        farCamera.lookAt(origin);
        farCamera.rotateZ(bank*Math.PI/180);
        if (wDepOut < 1) {
          camera.position.lerp(eye, wDepOut);
          camera.quaternion.slerp(farCamera.quaternion, wDepOut);
        } else {
          camera.position.copy(eye);
          camera.quaternion.copy(farCamera.quaternion);
        }
        frameOffset(camera, (cx - shotWidth*.5) * wDepOut, (cy - shotHeight*.5) * wDepOut);
      }

      camera.updateMatrixWorld();
      starfield.sky.position.copy(camera.position);
      starfield.uniforms.clock.value = t;
      earth.material.uniforms.clock.value = t;
      earth.atmosphere.uniforms.clock.value = t;
      animateEngines(t,height);
      placeSun(starfield,camera,t);
    }
  };
}
