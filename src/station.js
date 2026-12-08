import * as THREE from 'three';
import { Pieces, TAU, cameraTrack, channelTrack, clamp, dome, emissive, fitFrame, frameOffset, lerp, lights, random, screenPosition,
  shotHeight, shotWidth, smooth, steel, v } from './core.js';
import { earthFraming, placeSun, stationFraming, stationHubFraming } from './alignment.js';

const radial = (angle, r, z = 0) => v(r*Math.cos(angle),r*Math.sin(angle),z);

function navigator(world) {
  const station = new THREE.Group();
  world.add(station);
  const rand = random(1277127);
  const plating = new Pieces('box', steel(0xffffff,.56,.57));
  const structure = new Pieces('box', steel(0xffffff,.52,.45));
  const piping = new Pieces('cylinder', steel(0xffffff,.67,.46));
  const panels = new Pieces('box', steel(0xffffff,.39,.69));
  const windows = new Pieces('box', emissive(0xffffff,2.73));
  const beacons = new Pieces('box', emissive(0xffffff,5.0));
  const alloys = [0x535b61,0x666c70,0x899197,0x505a62,0x3a4047,0x838c91,0x969b9c,0x777c7f];
  const basalt = [0x272d36,0x333d47,0x4b5055,0x26292f,0x3d414b,0x626b74];
  const panelHues = [0x272e3b,0x29313e,0x282d36,0x414957,0x343a49,0x313b47];
  const lamps = [0xdfedff,0xc4e2fa,0x7dbcec,0xc0e2ff,0xffd2a2,0xfbdec4];
  const pick = (a) => a[Math.floor(rand()*a.length)];
  function unit(batch, angle, r, z, tangential, radialWidth, deep, tone) {
    const p = radial(angle,r,z);
    batch.add(p.x,p.y,p.z,radialWidth,tangential,deep,tone,0,0,angle);
  }
  function chassis(radius, z, width, depth, count, sparse = false) {
    const span = TAU*radius/count;
    for (let i = 0; i < count; i++) {
      const a = i*TAU/count;
      unit(plating,a,radius,z,span*1.025,width,depth,pick(sparse ? basalt : alloys));
      for (const side of [-1,1]) {
        unit(structure,a,radius+side*(width*.52+.28),z+depth*.30,span*1.018,.27,.48,pick(alloys));
        unit(structure,a,radius+side*(width*.52+.28),z-depth*.34,span*1.020,.24,.43,pick(alloys));
        unit(panels,a,radius+side*(width*.5+.21),z,span*.78,.37,depth*.74,pick(basalt));
        if (rand() > .16) {
          for (let j=0;j<3;j++) {
            const shift = (j-1) * (TAU/count) * .23;
            unit(windows,a+shift,radius+side*(width*.5+.43),z+depth*(side > 0 ? .22 : -.18),
              span*.13,.085,.26,pick(lamps));
            unit(windows,a+shift,radius+width*.29,z+side*(depth*.5+.37),
              span*.12,.16,.055,pick(lamps));
          }
        }
      }
      const variant = i % 7;
      unit(panels,a,radius,z+depth*.51,span*(.71+rand()*.2),width*.62,.23,pick(panelHues));
      unit(plating,a,radius-.06,z-depth*.52,span*.82,width*(.43+rand()*.28),.68,pick(basalt));
      unit(structure,a,radius,z+depth*.56,span*.075,width*1.05,.33,pick(alloys));
      unit(structure,a,radius,z-depth*.57,span*.067,width*1.06,.28,pick(alloys));
      if (variant === 2 || variant === 4) {
        unit(plating,a,radius+width*.37,z+depth*.74,span*.74,width*.40,1.65+rand()*1.78,pick(alloys));
        unit(plating,a,radius-width*.33,z+depth*.65,span*.90,width*.29,1.54,pick(basalt));
        for (let g=0;g<4;g++) {
          unit(structure,a+(g-1.5)*.0029,radius+width*.4,z+depth*.98,.078,width*.37,.36,0xabb0b5);
        }
      }
      if (i % 13 === 1) {
        unit(beacons,a,radius+width*.57,z+.24,.36,.29,.23,0xc5e8ff);
        unit(beacons,a,radius-width*.52,z+depth*.52,.23,.22,.27,0xff693c);
      }
    }
  }

  chassis(52,0,6.3,8.55,132);
  chassis(48.4,7.48,2.22,1.68,126,true);
  chassis(54.5,-7.13,2.32,2.26,132);
  chassis(46.9,-5.8,1.33,1.24,114,true);
  chassis(32.6,1.12,4.23,6.1,98);
  chassis(34.4,5.13,1.37,1.43,98,true);
  chassis(30.5,-4.37,1.48,1.35,92,true);
  chassis(19.6,3.36,3.14,3.1,72);
  chassis(20.0,-5.65,1.19,1.65,68,true);
  chassis(13.24,7.96,1.23,2.26,53);
  chassis(57.4,-1.6,.78,1.20,132,true);
  chassis(43.42,4.8,.76,1.16,120,true);
  chassis(38.55,-3.3,1.08,1.35,108,true);

  for (let k=0;k<132;k++) {
    const a = (k+.37)*TAU/132, d = .0143;
    structure.span(radial(a,54.5,-7.13),radial(a+d,53.88,-4.08),.27,.24,pick(alloys));
    structure.span(radial(a-d,48.3,7.5),radial(a+d,49.1,3.71),.22,.22,pick(alloys));
    if (k % 3 === 0) {
      structure.span(radial(a,48,-5.8),radial(a+.054,53.25,-7.17),.18,.17,pick(alloys));
      structure.span(radial(a,48,7.76),radial(a+.041,55.68,3.68),.14,.14,0x909798);
      unit(panels,a,55.32,-2.1,1.08,.55,4.82,pick(panelHues));
    }
    if (k % 2 === 0) {
      const inset=radial(a+.024,35.3,1.9), rim=radial(a,51.8,4.7);
      structure.span(inset,rim,.20+rand()*.23,.23,pick(alloys));
      structure.span(radial(a-.025,43.4,4.95),radial(a,51.5,6.7),.19,.17,pick(alloys));
      const light=inset.clone().lerp(rim,.78);
      windows.add(light.x,light.y,light.z,.24,.20,.17,pick(lamps));
    }
  }

  for (let i=0;i<10;i++) {
    const a = (i+.245)*TAU/10;
    const start = radial(a,9.4,3.6), end = radial(a,50.2,1.6);
    plating.span(start,end,1.73,2.48,pick(alloys));
    for (const s of [-1,1]) {
      const axis = v(-Math.sin(a)*s,Math.cos(a)*s,0);
      for (const z of [-3.79,3.16]) {
        structure.span(radial(a,11,z).addScaledVector(axis,1.08),
          radial(a,51,z).addScaledVector(axis,2.02),.37,.39,0x90999d);
        piping.span(radial(a,12,z+.37).addScaledVector(axis,.93),
          radial(a,50,z+.37).addScaledVector(axis,1.48),.205,.205,0x566672);
      }
      for (let k=0;k<15;k++) {
        const r0 = 13+k*2.48, r1=r0+2.48;
        const low = radial(a,r0,-3.37).addScaledVector(axis,1.36);
        const upper = radial(a,r1,2.99).addScaledVector(axis,1.62);
        structure.span(low,upper,.22,.24,pick(alloys));
        structure.span(upper.clone().setZ(-3.38),upper,.18,.19,pick(alloys));
        if (k % 3 === 0) {
          const bridge = radial(a,r0,-2.8);
          structure.span(bridge.clone().addScaledVector(axis,-1.72),bridge.addScaledVector(axis,1.72),.32,.36,0x737e83);
          unit(windows,a-.009*s,r0,3.23,.37,.37,.07,pick(lamps));
        }
      }
    }
    unit(plating,a,34.2,2.84,5.18,6.22,5.2,pick(basalt));
    unit(plating,a,51.38,4.9,6.2,6.81,4.1,pick(alloys));
    unit(panels,a,51.31,7.23,4.4,4.8,1.24,pick(basalt));
    unit(windows,a,49.62,7.87,2.88,.28,.09,0xa4d7fb);
    unit(beacons,a,53.28,7.27,.35,.39,.35,0xffc190);
  }
  for (let i=0;i<20;i++) {
    const a = (i+.49)*TAU/20;
    const reach = 3.9+rand()*5.6;
    const direction = i % 4 === 0 ? -1 : 1;
    const zz = i % 2 ? 3.8 : -3.3;
    structure.span(radial(a,54,zz),radial(a,55.3+reach,zz+1.88*direction),.88,.65,pick(alloys));
    piping.span(radial(a,55.7,zz),radial(a-.016,57.6+reach,zz+3.97*direction),.19,.19,pick(alloys));
    unit(plating,a,57.0+reach,zz+1.88*direction,2.1,2.4,1.7,pick(basalt));
    unit(beacons,a-.016,57.65+reach,zz+4.11*direction,.21,.19,.21,i%3 ? 0x90c4f9 : 0xff754e);
    if (i % 2) {
      unit(panels,a,59.35,zz+2.45*direction,5.6,2.2,.35,pick(panelHues));
      for (let j=0;j<8;j++) unit(structure,a+(j-3.5)*.0095,59.35,zz+2.64*direction,.09,2.11,.075,0x657487);
    }
  }

  const sections=[plating,structure,piping,panels,windows,beacons];
  const outerHull=sections.map((section) => {
    const mesh=section.mesh(station);
    mesh.material=section.material.clone();
    mesh.material.onBeforeCompile=section.material.onBeforeCompile;
    section.colors.length=0;
    section.matrices.length=0;
    return { mesh, paint: mesh.material.color.clone() };
  });
  const spine=[[-45,14.4,7.7,0x5b6770],[-32,16,7.65,0x717a7d],[-20,13,9,0x414c57],
    [-9,15,10.7,0x69757d],[2,9.5,10.4,0x4b5660],[7.4,4.1,8.5,0x808b91],[10.4,3.1,6.4,0x4e5861],
    [12.15,1.5,4.9,0x808b90],[13.24,.83,3.4,0x46545d]];
  for(let i=0;i<11;i++) {
    const zz=-204+i*14.8;
    spine.push([zz,14.2,6.75+(i%4)*.36,pick(basalt)]);
    for(let j=0;j<8;j++) {
      const a=(j+.14)*TAU/8, front=radial(a,7.9,zz-5.5), rear=radial(a,7.9,zz+6.9);
      const metal=pick(alloys);
      structure.span(front,rear,.48,.48,metal);
      unit(plating,a,7.63,zz,4.6,1.72,7.1,pick(basalt));
      unit(structure,a,8.31,zz+4.5,3.7,.26,2.88,metal);
      for(let k=0;k<5;k++) {
        unit(windows,a+(k-2)*.075,8.51,zz+4.5,.19,.06,2.0,pick(lamps));
      }
    }
  }
  for (const [zz,l,r,h] of spine) {
    piping.add(0,0,zz,r*2,l,r*2,h,Math.PI/2);
    for (const s of [-1,1]) {
      piping.add(0,0,zz+s*l*.43,r*2+.96,.78,r*2+.96,0x9ba2a5,Math.PI/2);
      piping.add(0,0,zz+s*l*.27,r*2+.43,.64,r*2+.43,0x313d4b,Math.PI/2);
      for (let i=0;i<24;i++) {
        const a=TAU*i/24;
        unit(panels,a,r+.07,zz+s*l*.19,r*.12,.38,l*.26,pick(panelHues));
        if (i%2 === 0) unit(windows,a,r+.26,zz+s*l*.42,.40,.17,.35,pick(lamps));
      }
    }
  }
  for (let i=0;i<8;i++) {
    const a=i*TAU/8;
    piping.span(radial(a,5.13,-61.2),radial(a,9.7,9.4),.31,.30,pick(alloys));
    unit(plating,a,7.1,-29,5.6,4.15,11.2,pick(alloys));
    unit(panels,a,9.45,-29,3.71,.44,7.3,pick(basalt));
    unit(windows,a,9.69,-30.1,.6,.13,3.9,pick(lamps));
    unit(beacons,a,3.1,13.8,.27,.22,.18,0xffcdac);
  }
  piping.add(0,0,13.81,5.9,.32,5.9,0x1c2530,Math.PI/2);
  piping.add(0,0,14.01,3.1,.12,3.1,0x62666d,Math.PI/2);
  beacons.add(0,0,14.11,.82,.82,.09,0xffd6bb);
  for(const [zz,tipX,tipY,sweep] of [[-152,-26,16,9],[-120,-29,-13,12],[-76,-28,12,7],[-49,-31,18,8]]) {
    const near=v(-5.6,3.6,zz), far=v(tipX,tipY,zz+sweep);
    structure.span(near,far,.75,.81,0x6d747a);
    structure.span(near.clone().add(v(0,-1.4,1)),far.clone().add(v(0,-1.4,1)),.46,.45,0x747d84);
    for(let i=0;i<8;i++) {
      const a=near.clone().lerp(far,i/8), b=near.clone().lerp(far,(i+1)/8).add(v(0,-1.4,1));
      structure.span(a,b,.20,.22,pick(alloys));
    }
    windows.add(far.x,far.y,far.z,.34,.24,.39,0xc6dcee);
  }
  // Docking spars on the near side define the foreground of the fly-through.
  for (const a of [3.49,3.96,.68,2.51]) {
    const depth = a === 3.49 ? -86 : -51;
    for (const s of [-1,1]) {
      const shift=s*.034;
      const start = radial(a+shift,48.5,depth), end=radial(a+shift,32.9,-.8);
      structure.span(start,end,.77,.84,pick(alloys));
      piping.span(radial(a+shift+s*.006,49.2,depth+1.4),radial(a+shift+s*.009,33.4,-1.3),.29,.29,0x6b7780);
      for (let k=0;k<14;k++) {
        const p=start.clone().lerp(end,k/14), q=p.clone();
        q.setZ(p.z+4.18);
        q.addScaledVector(radial(a,1),-2.1);
        structure.span(p,q,.24,.25,pick(alloys));
        if (k%2 === 0) unit(windows,a+shift,Math.hypot(p.x,p.y)+.59,p.z,.44,.21,.31,pick(lamps));
      }
    }
    const t=radial(a,48.3,depth-1.6);
    piping.add(t.x,t.y,t.z,3.5,5.6,3.5,0x546676,Math.PI/2);
    unit(beacons,a,49.1,depth-4.1,.36,.41,.38,0xbfdbff);
  }
  const sparStart = v(-8.2,2.9,-28.8), sparEnd = v(-46.7,21.2,-8.0);
  plating.span(sparStart,sparEnd,1.46,2.45,0x6d777f);
  for (const side of [-1,1]) {
    const edge = v(0,side*.86,.48);
    structure.span(sparStart.clone().add(edge),sparEnd.clone().add(edge),.24,.26,0x9ba3a8);
    piping.span(sparStart.clone().addScaledVector(edge,1.24),sparEnd.clone().addScaledVector(edge,1.24),.14,.17,0x667584);
  }
  for (let i=0;i<16;i++) {
    const sleeve=sparStart.clone().lerp(sparEnd,(i+.22)/16);
    const end=sparStart.clone().lerp(sparEnd,(i+.55)/16);
    structure.span(sleeve,end,1.55,2.52,pick(basalt));
  }
  for (const section of sections) section.mesh(station);
  return { station, outerHull };
}

export function stationScene() {
  const world = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42,2.56,.06,5100);
  const sky = dome(world,true);
  const direct = lights(world,0x9eaaba,0x605d61,0xffebd5,2.70,v(-.82,.46,-.63),.96);
  const fill = new THREE.DirectionalLight(0xb6c8e0,1.13);
  fill.position.set(.63,.79,.75);
  world.add(fill);
  const { station: ring } = navigator(world);
  const footprint = Array.from({length:96},(_,i) => radial(i*TAU/96,57.1));
  const bounds = footprint.map((p) => p.clone());
  // Single-direction axial retreat along +Z (42.98-54.25s):
  // Station stays fixed at world origin with -Z spine and z=0 concentric rings (XY plane).
  // Camera looks roughly toward -Z throughout (yaw -1..-14 deg, ZERO 180-deg flip, qStepMax << 1.5 deg/f):
  //   43.10-43.30s: behind -Z spine nose (z <= -211), seeing only central Earth & Sun (seamless orbit join),
  //   43.50-47.20s: hugs +X side of the -Z spine retreating along +Z (strong 1-point perspective from left foreground to Sun),
  //   47.40-48.20s: smoothly passes through z=0 open spoke cutout quadrant (GAP A, r~25.5m, ~279 deg) with zero clipping,
  //   48.50-54.25s: smooth +Z/-X pullback framing concentric rings 3/4 on the right, Sun clear on the left, spine receding behind rings into -Z.
  // [t, x, y, z, pitchDeg, yawDeg, rollDeg, fov]
  const stationTrack = channelTrack([
    [42.98,   20.8,   9.8, -214.0,  -0.2,  -0.8,  1.6, 39.0],
    [43.50,   19.8,   8.2, -184.0,  -0.2,  -1.1,  1.0, 39.5],
    [44.50,   17.6,   4.8, -134.0,   0.2,  -1.6, -0.2, 40.5],
    [45.50,   14.8,   0.0,  -86.0,   1.4,  -2.4, -1.6, 41.5],
    [46.40,   10.8,  -9.0,  -44.0,   3.6,  -3.6, -3.2, 42.5],
    [47.35,    4.0, -25.1,   -0.8,   7.2,  -6.0, -4.8, 43.0],
    [47.80,  -12.0, -27.5,   26.0,   8.0,  -8.4, -5.0, 42.8],
    [48.35,  -38.0, -26.5,   62.0,   6.8, -11.0, -4.6, 42.0],
    [49.35,  -88.0, -23.5,  122.0,   4.4, -14.6, -4.0, 40.5],
    [51.00, -146.0, -21.5,  184.0,   3.0, -17.0, -3.4, 39.2],
    [52.60, -190.0, -20.5,  222.0,   2.5, -18.2, -3.1, 38.5],
    [54.25, -225.0, -19.5,  246.0,   2.3, -19.0, -3.0, 38.0]
  ]);
  const camEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  return {
    world,camera,
    seek(t,aspect) {
      const vals = stationTrack(t);
      camera.position.set(vals[0], vals[1], vals[2]);
      camEuler.set(
        THREE.MathUtils.degToRad(vals[3]),
        THREE.MathUtils.degToRad(vals[4]),
        THREE.MathUtils.degToRad(vals[5]),
        'YXZ'
      );
      camera.quaternion.setFromEuler(camEuler);
      camera.fov = vals[6];
      camera.aspect = aspect;
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld();
      const flybyLight = .95*Math.exp(-((t-43.34)**2)*11);
      direct.intensity = 1.84+flybyLight+smooth(47.82,51.7,t)*1.43;
      ring.rotation.z = .074-.038*(t-45);
      ring.rotation.x = .036;
      ring.rotation.y = -.032;
      ring.updateMatrixWorld(true);
      const match = smooth(48.35,49.15,t);
      if (match > 0) {
        for (let i=0;i<bounds.length;i++) bounds[i].copy(footprint[i]).applyMatrix4(ring.matrixWorld);
        fitFrame(camera,bounds,stationFraming(t),match);
      }
      sky.sky.position.copy(camera.position);
      sky.uniforms.clock.value = t;
      placeSun(sky,camera,t);
      const [earthX,earthY,earthRadius] = earthFraming(t);
      sky.uniforms.earthDirection.value.set(2*earthX/shotWidth-1,1-2*earthY/shotHeight,.5)
        .applyMatrix4(camera.projectionMatrixInverse).normalize().applyQuaternion(camera.quaternion);
      const angle = 2*earthRadius/shotHeight*Math.tan(camera.fov*Math.PI/360);
      sky.uniforms.earthDisc.value.set(angle,1-smooth(43.52,43.94,t));
    }
  };
}
