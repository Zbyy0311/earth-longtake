import * as THREE from 'three';
import { lerp, softPatchTexture, v } from './core.js';
import { addStage2Point, eastTransferSpan, quarrySpanFootings, redTransferSpan } from './haul-stage2-layout.js';

// Joints and branch directions registered in the original 7.33–9.50 s views.
const westJoint = [-66.061, 56.729, 87.562];
const westApproach = [-60.261, 58.504, 72.432];
const westFeeder = [.86367, .302384, .403283];
const westBlock = [-89.177, 54.224, 89.577];
const amberSupport = [-63.053, 53.120, 94.602];
const eastIncoming = [.926176, -.097976, .364141];
const eastOutgoing = [-.799096, -.594542, -.089252];
const eastLights = [-119.606, 54.883, 103.785];
const hopperRim = [-70.867, 50.547, 101.658];
const exhaustTip = [-70.313, 51.623, 101.476];
const driveFrame = [-75.036, 51.626, 103.088];

const galvanized=0x727b80, shaded=0x4d555b, frost=0x969e9f;

// Surveyed members around the upper transfer bench. Each entry is a joint
// in an assembly with a visible course along its upper or diagonal edge.
const benchJoints = [
  [-61.4, 66.5, 116.8], [-46.2, 73.9, 124.8], [-39.0, 75.7, 128.3],
  [-28.7, 79.1, 133.2], [-22.4, 77.5, 140.6], [-18.2, 73.8, 147.9],
  [-32.6, 66.1, 156.4], [-31.6, 66.0, 164.4], [-17.1, 70.8, 167.6],
  [-9.1, 78.5, 150.8], [7.1, 80.2, 139.2],
  [-9.4, 80.5, 93.6], [9.1, 85.0, 103.2],
];

function lattice(bars,ground,head,width) {
  const rows=Math.max(2,Math.ceil(ground.distanceTo(head)/1.1));
  const edges=[v(-1,0,-1),v(1,0,-1),v(1,0,1),v(-1,0,1)];
  for (const edge of edges) {
    bars.span(ground.clone().addScaledVector(edge,width*.5),
      head.clone().addScaledVector(edge,width*.31),.074,.081,shaded);
  }
  for (let i=0;i<rows;i++) {
    const u=i/rows,w=(i+1)/rows;
    const bottom=ground.clone().lerp(head,u),top=ground.clone().lerp(head,w);
    for (let side=0;side<4;side++) {
      const a=edges[side],b=edges[(side+1)%4];
      const lower=bottom.clone().addScaledVector(a,width*lerp(.5,.31,u));
      const neighbor=bottom.clone().addScaledVector(b,width*lerp(.5,.31,u));
      const upper=top.clone().addScaledVector(b,width*lerp(.5,.31,w));
      bars.span(lower,neighbor,.048,.051,galvanized);
      bars.span(lower,upper,.058,.054,shaded);
    }
  }
}

function conveyor(bars,plates,start,end,width,depth) {
  const axis=end.clone().sub(start), side=v(axis.z,0,-axis.x).normalize();
  const sections=Math.max(3,Math.ceil(axis.length()/1.58));
  const yaw=Math.atan2(axis.x,axis.z);
  for (const handedness of [-1,1]) {
    const offset=side.clone().multiplyScalar(handedness*width*.5);
    const a=start.clone().add(offset),b=end.clone().add(offset);
    const low=v(0,-depth,0);
    bars.span(a,b,.13,.15,frost);
    bars.span(a.clone().add(low),b.clone().add(low),.103,.130,shaded);
    for (let i=0;i<sections;i++) {
      const p=a.clone().lerp(b,i/sections),q=a.clone().lerp(b,(i+1)/sections);
      bars.span(p,q.add(low),.081,.096,galvanized);
    }
  }
  for (let i=0;i<sections;i++) {
    const q=start.clone().lerp(end,(i+.5)/sections);
    const a=q.clone().addScaledVector(side,-width*.46),b=q.clone().addScaledVector(side,width*.46);
    bars.span(a,b,.14,.10,shaded);
    plates.add(q.x,q.y+.046,q.z,width*.84,.091,.29,galvanized,0,yaw);
  }
}

function upperBench(plates,bars,tubes,footing) {
  const joints=benchJoints.map(point=>v(...point));
  for (const i of [0,2,3,5,7,8,9,10,11,12]) {
    const head=joints[i],ground=footing(head.x+.45,head.z-.3);
    if (head.y-ground.y<1.5) continue;
    lattice(bars,ground,head,i===0?.74:1.02);
    plates.add(head.x,head.y-.16,head.z,1.28,.24,1.34,galvanized,0,.19);
    const anchor=footing(head.x-9.3,head.z+5.35);
    tubes.span(anchor,head,.087,.091,galvanized);
  }
  for (const [a,b,width,depth] of [
    [0,1,.81,.62],[1,2,.72,.54],[2,3,.77,.52],[3,4,.68,.41],
    [4,5,1.16,.64],[6,7,1.01,.59],[7,8,.78,.45],[9,10,.74,.43],[11,12,1.0,.60]
  ]) conveyor(bars,plates,joints[a],joints[b],width,depth);
  for (const [a,b] of [[0,6],[1,6],[2,5],[2,7],[3,8],[3,11],[4,8],[4,9],[5,10],[6,9],[9,11]]) {
    const p=joints[a],q=joints[b];
    const middle=p.clone().lerp(q,.5).add(v(0,-.25-p.distanceTo(q)*.027,0));
    tubes.span(p,middle,.074,.081,0x778087);
    tubes.span(middle,q,.074,.081,0x778087);
  }
  for (const [i,x,z] of [[1,-59.6,120.2],[2,-49.8,131.0],[3,-38.2,135.3],
    [4,-33.1,142.7],[6,-46.2,150.3],[8,-30.7,168.9],[9,-21.4,157.3]]) {
    const p=footing(x,z);
    bars.span(p,joints[i],.17,.206,shaded);
    plates.add(p.x,p.y+.13,p.z,.89,.35,1.17,0x8b9393);
  }
}

function centralHopper(plates,bars,tubes,footing) {
  const rim=v(...hopperRim), stack=v(...exhaustTip), drive=v(...driveFrame);
  const base=footing(-81.88,100.28);
  const apron=base.clone().add(v(0,.42,0));
  const feed=rim.clone().add(v(0,-1.17,0));
  conveyor(bars,plates,feed,apron,2.29,.69);
  const length=apron.distanceTo(feed), yaw=Math.atan2(apron.x-feed.x,apron.z-feed.z);
  const across=v(Math.cos(yaw),0,-Math.sin(yaw));
  for (const f of [.08,.46,.83]) {
    const joint=feed.clone().lerp(apron,f);
    for (const hand of [-1,1]) {
      const top=joint.clone().addScaledVector(across,hand*1.07);
      const foot=footing(top.x-.41,top.z+hand*.36);
      bars.span(foot,top,.146,.156,shaded);
      bars.span(foot,top.clone().addScaledVector(across,-hand*.94),.091,.10,galvanized);
    }
  }
  for(let i=0;i<5;i++) {
    const point=feed.clone().lerp(apron,(i+.72)/6);
    plates.add(point.x,point.y-.36,point.z,1.83,.20,length/7,0x4f5759,0,yaw);
  }
  for (const [offset,width,depth,thick,color] of [
    [-.08,1.92,2.24,.23,0x747a76],[-.39,2.31,2.70,.46,0x596360],
    [-.75,2.01,2.42,.32,0x4e585b],[-1.04,1.58,1.98,.29,0x414c51]
  ]) {
    plates.add(rim.x,rim.y+offset,rim.z,width,thick,depth,color,0,yaw);
  }
  for (const hand of [-1,1]) {
    const p=rim.clone().addScaledVector(across,hand*.87);
    bars.span(p,p.clone().add(v(-.18,-.91,.035)),.16,.12,0x7c8584);
  }
  tubes.span(rim.clone().add(v(.48,-.22,-.17)),stack,.32,.31,0x555b59);
  tubes.add(stack.x,stack.y-.065,stack.z,.43,.14,.41,0x4b514f);
  plates.add(stack.x+.10,rim.y+.06,stack.z,.68,.25,.58,0x777b70,0,yaw);

  const beamEnds=[drive.clone().add(v(-.19,-.13,-.78)),drive.clone().add(v(.17,-.13,.76))];
  for (const p of beamEnds) lattice(bars,footing(p.x+.24,p.z),p,.50);
  bars.span(beamEnds[0],beamEnds[1],.25,.21,shaded);
  plates.add(drive.x,drive.y-.17,drive.z,.83,.47,1.24,0x535c5e,0,-.36);
  for (const d of [-.35,.32]) {
    tubes.add(drive.x,drive.y-.22,drive.z+d,.66,.37,.63,0x636b68,0,0,Math.PI*.5);
    tubes.span(v(drive.x+.22,drive.y-.16,drive.z+d),v(drive.x+.24,drive.y+.68,drive.z+d),
      .077,.078,galvanized);
  }
}

export function buildQuarryRig({parent,plates,bars,tubes,lamps,height}) {
  const footing=(x,z)=>v(x,height(x,z)-.065,z);
  const checkFoot = (name, point) => addStage2Point(parent, name, point, { role: 'foot', tolerance: .65 });
  const supportedSpan = (name, a, b, width, depth) => {
    conveyor(bars,plates,a,b,width,depth);
    for (const [index, u] of quarrySpanFootings.entries()) {
      const top = a.clone().lerp(b,u).add(v(0,-depth,0));
      const foot = footing(top.x,top.z);
      lattice(bars,foot,top,.94);
      checkFoot(`${name}Foot${index+1}`,foot);
    }
    for (let i=0;i<=20;i++) {
      const check = a.clone().lerp(b,i/20).add(v(0,-depth-.08,0));
      addStage2Point(parent,`${name}Soffit${i}`,check,{ role: 'clearance', minGap: .65 });
    }
  };
  const joint=v(...westJoint),amber=v(...amberSupport),red=redTransferSpan.end.clone();
  const feeder=joint.clone().addScaledVector(v(...westFeeder),25.8);
  const west=v(...westApproach);
  upperBench(plates,bars,tubes,footing);
  centralHopper(plates,bars,tubes,footing);

  // A suspension bend, with its two strands separated at the clevis.
  for (const shift of [v(0,-.06,-.095),v(0,.06,.095)]) {
    const pin=joint.clone().add(shift);
    tubes.span(west.clone().add(shift),pin,.095,.104,shaded);
    tubes.span(pin,feeder.clone().add(shift),.073,.081,galvanized);
  }
  plates.add(joint.x,joint.y-.041,joint.z,.56,.40,.84,0x4a4640,0,-.2);
  lattice(bars,footing(joint.x+1.06,joint.z+.96),joint,.78);
  const feederShifted = feeder.clone().add(v(-1.05, 0, 2.15));
  lattice(bars,footing(-44.78,101.46),feederShifted,.44);
  const redFoot = footing(red.x,red.z);
  lattice(bars,redFoot,red,.76);
  checkFoot('stage2YardRedSupportFoot', redFoot);
  bars.span(amber,red,.114,.102,shaded);
  tubes.span(amber.clone().add(v(.14,0,-.18)),red.clone().add(v(.19,.04,-.21)),.055,.063,frost);
  plates.add(red.x,red.y,red.z,.44,.23,.35,0x7d6360,0,.24);
  lamps.add(red.x-.18,red.y+.012,red.z,.093,.099,.187,0xdf5f54);
  addStage2Point(parent, 'stage2YardRedSupport', red.clone().add(v(-.18,.012,0)));
  supportedSpan('stage2RedTransfer', redTransferSpan.start, red, 2.45, 1.7);
  // Subtle upper-right green beacon atop tower at 6.00-6.25s (y=18-20%)
  lamps.add(feederShifted.x-.16,feederShifted.y-5.6,feederShifted.z,.16,.16,.16,0x4cf08c);

  // Ground stays run to both sides of the apron and share the same anchors.
  // Relocated [feeder,-47.6,82.2] stay -> [-46.2,107.8] so it no longer passes d=4.6m across the 4.75-5.00s hero cab!
  for (const [head,x,z] of [
    [joint,-63.1,73.7],[joint,-57.8,87.4],[feeder,-46.2,107.8],
    [feeder,-38.0,112.5],[red,-59.9,95.0],[red,-51.3,105.6],
    [amber,-65.8,80.7]
  ]) {
    const ground=footing(x,z),tip=ground.clone().add(v(0,.37,0));
    plates.add(x,ground.y+.14,z,.61,.27,.57,0x7d8483);
    tubes.span(tip,head,.067,.069,0x727b82);
    tubes.span(tip.clone().lerp(head,.13),tip.clone().lerp(head,.32),.12,.117,0x927c63);
  }

  const block=v(...westBlock);
  const pin=block.clone().add(v(.17,.59,.04));
  const tether=pin.clone().add(v(.43,3.77,-.46));
  tubes.span(pin,tether,.087,.081,0x626762);
  tubes.span(tether,joint,.063,.056,0x555c60);
  tubes.span(block.clone().add(v(-.31,.035,0)),block.clone().add(v(.31,.035,0)),
    .65,.60,0x7e6c45);
  plates.add(block.x,block.y+.29,block.z,.64,.20,.55,0x9a895d,0,.21);
  plates.add(block.x,block.y-.24,block.z,.58,.20,.59,0x575447,0,.21);
  for (const s of [-1,1]) {
    const ear=block.clone().add(v(s*.25,.2,0));
    bars.span(ear,pin,.084,.073,0x827452);
    plates.add(block.x+s*.325,block.y+.029,block.z,.09,.29,.53,0x686451,0,.17);
  }

  const apex=eastTransferSpan.end.clone(),light=v(...eastLights);
  addStage2Point(parent, 'stage2YardEastApex', apex);
  supportedSpan('stage2EastTransfer', eastTransferSpan.start, apex, 2.06, 1.22);
  const far=apex.clone().addScaledVector(v(...eastIncoming),43.2);
  const ramp=apex.clone().addScaledVector(v(...eastOutgoing),20.0);
  conveyor(bars,plates,apex,far,.77,.51);
  conveyor(bars,plates,apex,ramp,.83,.47);
  for (const [from,to,paint] of [[13.0,15.3,0xad9258],[15.34,17.85,0xc3a651],[17.89,19.7,0x9e8554]]) {
    const a=apex.clone().lerp(ramp,from/20).add(v(0,.094,0));
    const b=apex.clone().lerp(ramp,to/20).add(v(0,.094,0));
    bars.span(a,b,.66,.069,paint);
  }
  plates.add(apex.x,apex.y-.055,apex.z,1.07,.43,.91,0x62686b,0,.55);
  const apexFoot = footing(apex.x+.47,apex.z-.68);
  lattice(bars,apexFoot,apex.clone().add(v(0,-.31,0)),.85);
  checkFoot('stage2YardEastApexFoot', apexFoot);
  for (const p of [far,ramp]) {
    const foot=footing(p.x,p.z);
    if (p.y>foot.y+.31) bars.span(foot,p,.26,.28,shaded);
  }
  const shoulder=light.clone().add(v(0,.67,-.45));
  const rail=apex.clone().lerp(far,.395);
  bars.span(rail,shoulder,.151,.172,galvanized);
  const head=light.clone().add(v(0,.303,0));
  const base=light.clone().add(v(.22,-1.43,-.16));
  for (const s of [-1,1]) {
    const shift=v(-.06*s,0,s*.32);
    bars.span(head.clone().add(shift),base.clone().add(shift),.111,.102,shaded);
    bars.span(head.clone().add(shift),shoulder,.084,.089,galvanized);
    const eye=light.clone().add(shift);
    plates.add(eye.x,eye.y,eye.z,.41,.28,.25,0x8c805f,0,.45);
    lamps.add(eye.x-.26,eye.y+.05,eye.z+.04,.184,.162,.22,0xffcf87);
  }
  lamps.add(light.x-.39,light.y+.129,light.z-.01,.158,.103,.63,0xffda9a);
  const halo=new THREE.Sprite(new THREE.SpriteMaterial({
    map:softPatchTexture(),color:0xffce8b,transparent:true,depthWrite:false,
    blending:THREE.AdditiveBlending,opacity:.64
  }));
  halo.position.copy(light).add(v(-.54,.14,-.09));
  halo.scale.set(1.34,.62,1);
  parent.add(halo);
  for (let i=0;i<6;i++) {
    const stair=base.clone().lerp(head,i/6);
    plates.add(stair.x,stair.y,stair.z,.43,.076,.67,i%2?shaded:galvanized,0,.16);
  }
}
