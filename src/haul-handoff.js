import * as THREE from 'three';
import { Pieces, TAU, emissive, steel, v } from './core.js';
import { buildMegaExcavator } from './haul-megamachine.js';
import { crossingDeck, crossingDrive, handoffBeam } from './haul-rig-data.js';
import { addStage2Point, quarryCrossingPlacement } from './haul-stage2-layout.js';

function member(batch,a,b,width,height,paint) {
  const span=b.clone().sub(a), p=a.clone().lerp(b,.5);
  const yaw=Math.atan2(span.x,span.z);
  const pitch=-Math.atan2(span.y,Math.hypot(span.x,span.z));
  batch.add(p.x,p.y,p.z,width,height,span.length(),paint,pitch,yaw);
}

function crossGirders(group,plates,bars,ground) {
  const lower=v(0,-3.85,0);
  const [start,finish]=handoffBeam.map(point=>v(...point).add(lower));
  const a=start.clone().lerp(finish,-.63), b=start.clone().lerp(finish,1.42);
  const side=v(b.z-a.z,0,a.x-b.x).normalize();
  for(const [down,width,height,paint] of [[.88,1.42,1.48,0x333a43],
    [.115,2.83,.23,0x96a4aa],[1.68,2.31,.31,0x4e5b64]]) {
    const shift=v(0,-down,0);
    member(plates,a.clone().add(shift),b.clone().add(shift),width,height,paint);
  }
  for(const s of [-1,1]) {
    for(let i=0;i<13;i++) {
      const p=a.clone().lerp(b,(i+.40)/13).addScaledVector(side,s*.74);
      bars.add(p.x,p.y-.93,p.z,.18,1.27,.33,i%3?0x606c73:0x879194);
    }
  }
  const [left,right]=crossingDeck.map(point=>v(...point).add(lower));
  const l=left.clone().lerp(right,-.14), r=left.clone().lerp(right,1.23);
  const lateral=v(r.z-l.z,0,l.x-r.x).normalize();
  const subTruss=v(0,-7.35,0);
  for(const s of [-1,1]) {
    const p=l.clone().addScaledVector(lateral,s*3.9), q=r.clone().addScaledVector(lateral,s*3.9);
    const depth=v(0,-6.65,0);
    member(plates,p,q,.99,.83,0x70818b);
    member(plates,p.clone().add(depth),q.clone().add(depth),1.24,.94,0x384653);
    member(plates,p.clone().add(subTruss),q.clone().add(subTruss),1.37,.63,0x4f5c65);
    for(let i=0;i<15;i++) {
      const at=p.clone().lerp(q,i/15), next=p.clone().lerp(q,(i+1)/15);
      bars.span(at,at.clone().add(depth),.48,.53,0x586671);
      bars.span(i%2?at:at.clone().add(depth),i%2?next.clone().add(depth):next,.62,.69,0x475360);
      const gusset=at.clone().addScaledVector(depth,.82);
      member(plates,gusset,at.clone().add(subTruss),.67,.51,0x64717a);
      if(s>0) bars.span(at.clone().addScaledVector(depth,.82),at.clone().addScaledVector(depth,.82)
        .addScaledVector(lateral,-7.8),.59,.61,0x475660);
      if(i%3===1) {
        const down=at.clone().addScaledVector(depth,1.0);
        const foot=down.clone().addScaledVector(lateral,s*1.8);
        foot.y=ground(foot.x,foot.z)+.35;
        if(foot.y<down.y) {
          bars.span(down,foot,1.04,1.15,0x4b5860);
          const diagonal=foot.clone().addScaledVector(lateral,s*2.39);
          diagonal.y=ground(diagonal.x,diagonal.z)+.30;
          bars.span(down.clone().lerp(foot,.47),diagonal,.48,.56,0x515e65);
          const brace=down.clone().lerp(foot,.30);
          bars.span(brace,brace.clone().addScaledVector(lateral,-s*3.9).add(v(0,1.2,0)),.46,.51,0x495964);
          plates.add(foot.x,foot.y,foot.z,2.27,.82,2.82,0x5e676d);
          addStage2Point(group, `stage2CrossingFoot${s}_${i}`, foot.clone().add(v(0,-.41,0)),
            { role: 'foot', tolerance: .65 });
        }
      }
    }
  }
  member(plates,l.clone().add(v(0,-4.85,0)),r.clone().add(v(0,-4.85,0)),5.51,.88,0x444d55);
  return left.clone().lerp(right,.46);
}

function drive(plates,bars,tubes,lamps,deck,ground) {
  const center=v(...crossingDrive).add(v(0,-5.82,0)), yaw=.85, size=1.58;
  const front=v(Math.sin(yaw),0,Math.cos(yaw)), across=v(front.z,0,-front.x);
  const at=(x,y,z)=>center.clone().addScaledVector(across,x*size).addScaledVector(front,z*size).add(v(0,y*size,0));
  const part=(batch,x,y,z,w,h,d,paint)=>{
    const p=at(x,y,z);
    batch.add(p.x,p.y,p.z,w*size,h*size,d*size,paint,0,yaw);
  };
  part(plates,0,-10.80,0,21.4,3.68,15.86,0x333d48);
  part(plates,0,-8.10,.53,19.8,1.68,16.7,0x525d65);
  part(plates,1.6,-2.18,0,10.4,12.2,11.79,0x515856);
  part(plates,2.0,4.01,-1.4,8.2,2.1,13.1,0x69716b);
  for(const s of [-1,1]) {
    const axle=(z)=>at(s*5.33+.60,2.70,z);
    const a=axle(-5.6), b=axle(4.4);
    tubes.span(a,b,8.31*size,8.31*size,0x4b5659);
    for(let k=0;k<13;k++) {
      const z=-5.6+k*.82, edge=k===0||k===12;
      const diameter=(edge?9.43:8.67)*size;
      tubes.span(axle(z-.105),axle(z+.105),diameter,diameter,
        edge?0x8b8b7b:k%4?0x646762:0x8f897b);
    }
    const hub=axle(4.75);
    tubes.span(hub,hub.clone().addScaledVector(front,1.8),4.75,4.75,0x90958c);
    for(let k=0;k<14;k++) {
      const a=k*TAU/14;
      part(bars,s*5.33+.60+3.96*Math.cos(a),2.70+3.96*Math.sin(a),4.62,.54,.65,1.39,0x758186);
    }
    const foot=at(s*6.78,0,1.5), toe=at(s*9.0,0,5.6);
    foot.y=ground(foot.x,foot.z)+.45;
    toe.y=ground(toe.x,toe.z)+.45;
    bars.span(at(s*8.05,-9.3,-5.82),foot,1.31,1.57,0x394a56);
    bars.span(at(s*8.65,-9.3,5.84),toe,1.02,1.23,0x435560);
    bars.span(at(s*8.05,-9.3,-5.82),toe,.76,.91,0x52616a);
    part(lamps,s*7.19,-7.26,7.38,1.03,.32,.19,s>0?0xe5c480:0xfa7758);
    const end=deck.clone().add(v(s*.91,-5.65,s*2.37));
    bars.span(at(s*6.42,-10.38,-6.63),end,.85,1.14,0x4c5b65);
    tubes.span(at(s*8.30,4.85,-4.6),end,.24,.31,0x838d8f);
  }
  for(const [x,y,z] of [[-6.7,-4.15,7.56],[-5.33,-2.70,7.59],[-4.0,-5.75,7.55],[-1.84,-1.50,7.54]]) {
    part(plates,x,y,z-.18,1.24,.71,.47,0x6b6757);
    part(lamps,x,y,z+.10,.88,.41,.19,0xffce74);
  }
  bars.span(at(-8.2,-8.5,1.9),at(-9.11,12.93,2.1),.39,.54,0x505e65);
  part(plates,-9.11,12.86,2.31,.67,.34,1.61,0x626a69);
  for(let level=0;level<7;level++) part(bars,1.9,-4.1+level*1.18,6.31,6.25,.21,.39,0x72807c);
}

function addTruss(plates, bars, { topA, topB, bottomA, bottomB }) {
  const panels = 12;
  member(plates, topA, topB, 1.02, 1.20, 0x252d35);
  member(plates, bottomA, bottomB, 1.02, 1.20, 0x252d35);
  for (let i = 0; i <= panels; i++) {
    const u = i / panels;
    const upper = topA.clone().lerp(topB, u);
    const lower = bottomA.clone().lerp(bottomB, u);
    bars.span(upper, lower, .68, .76, 0x58636b);
    if (i < panels) {
      const nextUpper = topA.clone().lerp(topB, (i + 1) / panels);
      const nextLower = bottomA.clone().lerp(bottomB, (i + 1) / panels);
      bars.span(i % 2 ? upper : lower, i % 2 ? nextLower : nextUpper,
        .62, .70, i % 3 ? 0x46525a : 0x657078);
    }
  }
  return { topA, topB, bottomA, bottomB };
}

function attachBatches(group, batches) {
  for (const [name, batch] of batches) {
    const object = batch.mesh(group);
    if (object) object.name = name;
  }
}

function buildForegroundBoom(group, ground) {
  const plates = new Pieces('box', steel(0xffffff, .52, .72));
  const bars = new Pieces('box', steel(0xffffff, .54, .67));
  const lamps = new Pieces('box', emissive(0xffc86d, 4.2));
  // Fixed points in the quarry frame. The cantilever is carried from the
  // right-hand footing so the open passage remains clear beneath its tip.
  const near = addTruss(plates, bars, {
    topA: v(-413.167, 105.620, -14.148), topB: v(-441.167, 77.620, 26.252),
    bottomA: v(-414.767, 100.620, -14.948), bottomB: v(-443.367, 72.220, 25.452),
  });
  const offset = v(5.6, -.64, 3.6);
  const far = addTruss(plates, bars, Object.fromEntries(Object.entries(near).map(([key, point]) =>
    [key, point.clone().add(offset)])));
  addStage2Point(group, 'stage2ForegroundBoomLowerTip', near.bottomA);
  for (let i = 0; i <= 12; i++) {
    const u = i / 12;
    const nearTop = near.topA.clone().lerp(near.topB, u);
    const nearBottom = near.bottomA.clone().lerp(near.bottomB, u);
    const farTop = far.topA.clone().lerp(far.topB, u);
    const farBottom = far.bottomA.clone().lerp(far.bottomB, u);
    bars.span(nearTop, farTop, .22, .26, 0x6b7477);
    bars.span(nearBottom, farBottom, .17, .20, 0x58646b);
    if (i % 3 === 1) member(plates, nearBottom, farBottom, .39, .16, 0x414a51);
    if (i < 12) {
      const nextNearBottom = near.bottomA.clone().lerp(near.bottomB, (i + 1) / 12);
      const nextFarBottom = far.bottomA.clone().lerp(far.bottomB, (i + 1) / 12);
      bars.span(nearTop, nextFarBottom, .20, .24, 0x46545d);
      bars.span(farTop, nextNearBottom, .20, .24, 0x56626a);
    }
  }

  for (let i = 0; i < 6; i++) {
    const u = .20 + i * .146;
    const mount = near.bottomA.clone().lerp(near.bottomB, u);
    const lamp = mount.clone().add(v(0, -.12, 0));
    bars.span(mount, lamp, .13, .16, 0x7a7770);
    plates.add(lamp.x, lamp.y, lamp.z, .23, .13, .17, 0x706858);
    lamp.add(v(-.12, 0, -.07));
    lamps.add(lamp.x, lamp.y, lamp.z, .15, .08, .09, i % 2 ? 0xffd78a : 0xf4a85f);
  }
  attachBatches(group, [['stage2ForegroundBoom chords', plates],
    ['stage2ForegroundBoom open lattice', bars], ['stage2ForegroundBoom six lamps', lamps]]);
  for (const name of ['stage2ForegroundBoom chords', 'stage2ForegroundBoom open lattice']) {
    group.getObjectByName(name).userData.terrainCheck = { role: 'clearance', minGap: .65 };
  }
  const supports = new Pieces('box', steel(0xffffff, .59, .60));
  const bases = [];
  for (const [index, end] of [near.bottomB, far.bottomB].entries()) {
    const foot = v(end.x, ground(end.x, end.z), end.z);
    const middle = end.clone().lerp(foot, .45);
    const toe = v(foot.x + 5.1, ground(foot.x + 5.1, foot.z + 2.0), foot.z + 2.0);
    supports.span(end, foot, .85, .91, 0x4b555f);
    supports.span(middle, toe, .56, .63, 0x525e66);
    supports.add(foot.x, foot.y + .39, foot.z, 2.45, .8, 2.45, 0x617077);
    addStage2Point(group, `stage2ForegroundBoomFoot${index + 1}`, foot, { role: 'foot', tolerance: .65 });
    addStage2Point(group, `stage2ForegroundBoomBraceFoot${index + 1}`, toe, { role: 'foot', tolerance: .65 });
    bases.push(middle);
  }
  supports.span(...bases, .58, .65, 0x52616a);
  supports.mesh(group).name = 'stage2ForegroundBoom supports';
}

function crossingGroup(scene,build,name) {
  const group = new THREE.Group();
  group.name=name;
  const plates=new Pieces('box',steel(0xffffff,.45,.69));
  const bars=new Pieces('box',steel(0xffffff,.50,.62));
  const tubes=new Pieces('cylinder',steel(0xffffff,.58,.61));
  const lamps=new Pieces('box',emissive(0xffffff,2.25));
  build(group,plates,bars,tubes,lamps);
  for(const batch of [plates,bars,tubes,lamps]) batch.mesh(group);
  scene.add(group);
  return group;
}

export function buildQuarryCrossing(scene, ground) {
  const { x, y, z } = quarryCrossingPlacement;
  const localGround = (localX,localZ) => ground(localX+x,localZ+z)-y;
  const crossing = crossingGroup(scene,
    (group, plates, bars, tubes, lamps) => {
      const deck = crossGirders(group, plates, bars, localGround);
      drive(plates, bars, tubes, lamps, deck, localGround);
      addStage2Point(group, 'stage2QuarryCrossingDeck', deck);
    },
    'Quarry crossing');
  crossing.position.copy(quarryCrossingPlacement);

  const boom = new THREE.Group();
  boom.name = 'stage2ForegroundBoom';
  scene.add(boom);
  buildForegroundBoom(boom, ground);

  for (const structure of [crossing, boom]) {
    structure.traverse(object => {
      if (object.isMesh) object.frustumCulled = false;
    });
  }
  const { group: mega, seek: seekMega } = buildMegaExcavator(scene, ground);
  return { mega, seekMega };
}
