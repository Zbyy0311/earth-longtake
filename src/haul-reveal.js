import * as THREE from 'three';
import { addStage2Point } from './haul-stage2-layout.js';
import { Pieces, TAU, addLandmark, emissive, random, steel, v } from './core.js';
import { quarryReveal } from './haul-survey.js';
import { revealExcavator, revealMasts } from './haul-reveal-layout.js';

function weatheredSteel(metalness,roughness) {
  const material=steel(0xffffff,metalness,roughness);
  const coat=material.onBeforeCompile;
  material.onBeforeCompile=shader=>{
    coat(shader);
    shader.fragmentShader=shader.fragmentShader
      .replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
        vec3 p=materialPoint;
        float scale=fb(p*vec3(.49,1.16,.58)+13.8);
        float pitting=noise3(p*13.7+74.0);
        float streak=fb(p*vec3(2.15,.121,2.09)+28.5);
        float frost=smoothstep(.65,.87,scale*.55+streak*.37+pitting*.08);
        float oxide=smoothstep(.53,.77,streak)*(.31+.29*scale);
        vec3 faded=mix(diffuseColor.rgb,vec3(.176,.153,.123),oxide);
        diffuseColor.rgb=mix(faded*(.53+.56*scale+.17*pitting),vec3(.47,.515,.535),frost*.55);`);
  };
  material.customProgramCacheKey=()=> 'quarry equipment wear';
  return material;
}

function equipmentParts() {
  return {
    bars:new Pieces('box',weatheredSteel(.48,.67)),
    plates:new Pieces('box',weatheredSteel(.39,.76)),
    tubes:new Pieces('cylinder',weatheredSteel(.58,.62)),
    lamps:new Pieces('box',emissive(0xffffff,2.7))
  };
}

function finishEquipment(parent,parts) {
  for(const [name,part] of Object.entries(parts)) {
    const object=part.mesh(parent);
    if(object)object.name=`${parent.name}-${name}`;
  }
}

function conveyor(bars,plates,a,b,width,height,paint) {
  const lateral=v(b.z-a.z,0,a.x-b.x).normalize();
  const rise=v(0,height,0);
  const distance=a.distanceTo(b), laps=Math.max(2,Math.ceil(distance/Math.max(3.6,height*.64)));
  const member=.095+height*.057, flange=.13+height*.086;
  for(const side of [-1,1]) {
    const offset=lateral.clone().multiplyScalar(side*width*.5);
    const end1=a.clone().add(offset), end2=b.clone().add(offset);
    bars.span(end1,end2,height*.117,flange,paint);
    bars.span(end1.clone().add(rise),end2.clone().add(rise),height*.123,flange,0x69737a);
    for(let i=0;i<laps;i++) {
      const node=end1.clone().lerp(end2,i/laps), ahead=end1.clone().lerp(end2,(i+1)/laps);
      const flip=i%2===0;
      bars.span(node,node.clone().add(rise),member,member*1.12,paint);
      bars.span(node.clone().addScaledVector(rise,.21),node.clone().addScaledVector(rise,.21).addScaledVector(offset,-2),
        member,member*.91,0x546169);
      bars.span(node.clone().addScaledVector(rise,flip?0:1),
        ahead.clone().addScaledVector(rise,flip?1:0),member*1.09,member*1.18,0x586165);
    }
  }
  const yaw=Math.atan2(b.x-a.x,b.z-a.z);
  for(let i=0;i<laps;i++) {
    const p=a.clone().lerp(b,(i+.5)/laps);
    plates.add(p.x,p.y+height*.16,p.z,width*.84,height*.21,distance/laps+.018,0x3d494e,0,yaw);
  }
}

function transferStation(plates,bars,tubes,lamps,peak,level,size,breadth) {
  const forward=v(.91,0,.414), sideways=v(-forward.z,0,forward.x);
  const angle=Math.atan2(forward.x,forward.z);
  const h=peak.y-level;
  const at=(x,y,z)=>peak.clone().addScaledVector(sideways,x*size).addScaledVector(forward,z*size).setY(y);
  const part=(batch,x,y,z,w,height,deep,tint)=>{
    const p=at(x,y,z);
    batch.add(p.x,p.y,p.z,w*size,height,deep*size,tint,0,angle);
  };
  const body=0x475157, thick=0x586068, rail=0x68747a;
  for(const s of [-1,1]) {
    part(plates,s*5.52,level+1.39,0,3.10,2.86,12.3,0x35434d);
    part(plates,s*5.51,level+2.81,0,3.21,.31,12.5,0x58626a);
    for(let i=0;i<14;i++) {
      part(bars,s*7.13,level+1.24,-5.77+i*.88,.151,2.25,.19,0x616b70);
    }
    bars.span(at(s*5.95,level+2.5,-4.5),at(s*3.25,level+h*.57,-2.45),.86,.94,thick);
    bars.span(at(s*4.96,level+2.48,5.02),at(s*3.16,level+h*.67,2.9),.54,.62,0x566371);
  }
  part(plates,0,level+h*.23,0,12.5,h*.37,9.15,body);
  part(plates,-1.78,level+h*.54,.21,8.78,h*.30,7.48,0x50595d);
  part(plates,.90,level+h*.68,-1.72,7.85,h*.24,5.91,0x475257);
  part(plates,-.61,level+h*.84,.12,7.25,h*.18,4.74,0x465258);
  part(plates,-.93,level+h*.952,.74,7.96,h*.075,4.83,0x6b777a);
  part(plates,breadth,level+h*.69,.67,4.94,h*.21,6.48,0x4f5e64);
  part(plates,breadth+.45,level+h*.80,.34,4.94,.53,6.94,0x69757a);
  for(const y of [level+h*.36,level+h*.54,level+h*.725]) {
    part(plates,-.68,y,-4.38,12.21,.37,2.25,0x657279);
    for(let i=0;i<10;i++) {
      const x=-6.34+i*1.25;
      bars.span(at(x,y+.16,-5.35),at(x,y+1.21,-5.32),.061,.068,rail);
      if(i%3===1) part(lamps,x,y-.13,-5.40,.40,.105,.08,i%2?0xe2c375:0xe17456);
    }
    bars.span(at(-6.4,y+1.16,-5.33),at(5.57,y+1.16,-5.33),.089,.091,rail);
  }
  for (const s of [-1,1]) {
    const p=at(s*2.44,level+h*.71,-2.19);
    const q=at(s*2.27,level+h*.99,-.53);
    tubes.span(p,q,.85,.95,0x545e60);
    tubes.span(q,at(1.33+s*2.28,q.y+.52,-.48),.35,.38,0x707b7e);
  }
  for(let i=0;i<8;i++) {
    const x=-3.92+i*1.13,y=level+h*.58;
    part(bars,x,y,-3.64,.22,h*.18,.11,0x667378);
  }
  const mast=at(-.40,peak.y+.24,.05);
  bars.span(mast,mast.clone().add(v(-.65,2.24,1.3)),.15,.19,0x606e7c);
}

function tower(bars,plates,tubes,point,ground,{top=point.y+37.1,memberScale=1,footprint=1}={}) {
  const bottom=ground(point.x,point.z);
  const foot=v(point.x,bottom,point.z), high=v(point.x,top,point.z);
  if(footprint===1) high.add(v(-1.67,0,.89));
  const corners=[[-1,-1],[-1,1],[1,1],[1,-1]];
  const span=(base,x,z,scale)=>base.clone().add(v(x*7.38*scale*footprint,0,z*4.76*scale*footprint));
  for(const [x,z] of corners) {
    const a=span(foot,x,z,1),b=span(high,x,z,.66);
    bars.span(a,b,.46*memberScale,.58*memberScale,0x56636a);
    plates.add(a.x,bottom+.48,a.z,2.4,.97,2.3,0x707a7d);
  }
  const rows=Math.ceil((top-bottom)/5.7);
  for(let j=0;j<rows;j++) {
    const u=j/rows,w=(j+1)/rows;
    const a=foot.clone().lerp(high,u),b=foot.clone().lerp(high,w);
    for(let j=0;j<corners.length;j++) {
      const [x,z]=corners[j], [xx,zz]=corners[(j+1)%corners.length];
      const low=span(a,x,z,1-.34*u),side=span(a,xx,zz,1-.34*u),diag=span(b,xx,zz,1-.34*w);
      bars.span(low,side,.39*memberScale,.36*memberScale,0x607078);
      bars.span(low,diag,.189*memberScale,.233*memberScale,0x59656c);
      bars.span(side,span(b,x,z,1-.34*w),.145*memberScale,.184*memberScale,0x515e64);
    }
  }
  tubes.span(high,high.clone().add(v(-6.3,-4.5,-11.7)),.25*memberScale,.22*memberScale,0x667078);
  return high;
}

function addGroundedCrawlerPad(pads,x,z,ground) {
  const width=6.88,height=4.23,length=25.7,yaw=.28;
  const localContacts=[[0,-height/2,0],[-width/2,-height/2,-length/2],
    [width/2,-height/2,-length/2],[-width/2,-height/2,length/2],[width/2,-height/2,length/2]];
  const normal=new THREE.Vector3(0,1,0),rotation=new THREE.Quaternion();
  const center=new THREE.Vector3(),up=new THREE.Vector3(0,1,0);
  function updatePose() {
    const forward=new THREE.Vector3(Math.sin(yaw),0,Math.cos(yaw));
    forward.addScaledVector(normal,-forward.dot(normal)).normalize();
    const right=new THREE.Vector3().crossVectors(normal,forward).normalize();
    rotation.setFromRotationMatrix(new THREE.Matrix4().makeBasis(right,normal,forward));
    center.set(x+normal.x*height/2,ground(x,z)+normal.y*height/2,z+normal.z*height/2);
  }
  let samples=[];
  for(let iteration=0;iteration<8;iteration++) {
    updatePose();
    samples=localContacts.map(contact=>{
      const point=new THREE.Vector3(...contact).applyQuaternion(rotation).add(center);
      return {x:point.x,z:point.z,y:ground(point.x,point.z)};
    });
    const meanX=samples.reduce((sum,p)=>sum+p.x,0)/samples.length;
    const meanZ=samples.reduce((sum,p)=>sum+p.z,0)/samples.length;
    const meanY=samples.reduce((sum,p)=>sum+p.y,0)/samples.length;
    let xx=0,xz=0,zz=0,xy=0,zy=0;
    for(const p of samples) {
      const dx=p.x-meanX,dz=p.z-meanZ,dy=p.y-meanY;
      xx+=dx*dx; xz+=dx*dz; zz+=dz*dz; xy+=dx*dy; zy+=dz*dy;
    }
    const determinant=xx*zz-xz*xz;
    const slopeX=(xy*zz-zy*xz)/determinant;
    const slopeZ=(zy*xx-xy*xz)/determinant;
    normal.set(-slopeX,1,-slopeZ).normalize();
  }
  updatePose();
  samples=localContacts.map(contact=>{
    const point=new THREE.Vector3(...contact).applyQuaternion(rotation).add(center);
    return point.y-ground(point.x,point.z);
  });
  const lowest=Math.min(...samples),highest=Math.max(...samples);
  center.y-=(lowest+highest)*.5;
  const angles=new THREE.Euler().setFromQuaternion(rotation,'YXZ');
  pads.add(center.x,center.y,center.z,width,height,length,0x3b4650,angles.x,angles.y,angles.z);
}

export function buildQuarryReveal(parent,ground) {
  const points=Object.fromEntries(Object.entries(quarryReveal).map(([name,p])=>[name,v(...p)]));
  const general=equipmentParts();
  const {bars,plates,tubes,lamps}=general;
  const twinTowerGroup=new THREE.Group();
  twinTowerGroup.name='stage2TwinIndustrialTowers';
  parent.add(twinTowerGroup);
  const twinTowerParts=equipmentParts();
  const mastGroup=new THREE.Group();
  mastGroup.name='stage2ExcavatorMasts';
  parent.add(mastGroup);
  const mastParts=equipmentParts();
  const excavatorGroup=new THREE.Group();
  excavatorGroup.name='stage2BucketWheelExcavator';
  parent.add(excavatorGroup);
  const superstructureGroup=new THREE.Group();
  superstructureGroup.name='stage2ExcavatorSuperstructure';
  excavatorGroup.add(superstructureGroup);
  const superstructure=equipmentParts();
  const crawlerGroup=new THREE.Group();
  crawlerGroup.name='stage2Crawler';
  excavatorGroup.add(crawlerGroup);
  const crawler=equipmentParts();
  const wheelGroup=new THREE.Group();
  wheelGroup.name='stage2BucketWheel';
  excavatorGroup.add(wheelGroup);
  const wheelParts=equipmentParts();
  const spoilGroup=new THREE.Group();
  spoilGroup.name='stage2ExcavatorSpoil';
  parent.add(spoilGroup);

  for(const [mark,size,w] of [[points.rearCore,1.39,4.5],[points.rearMotor,1.16,2.8]]) {
    transferStation(plates,bars,tubes,lamps,mark,ground(mark.x,mark.z),size,w);
  }
  tower(bars,plates,tubes,points.lattice,ground);
  for(const mark of [points.rearCore,points.rearMotor]) {
    tower(twinTowerParts.bars,twinTowerParts.plates,twinTowerParts.tubes,mark,ground,{top:ground(mark.x,mark.z)+44});
  }
  // Keep the tower spines over their footings on the excavator's lower shelf.
  for(const [index,p] of revealMasts.entries()) {
    const top=tower(mastParts.bars,mastParts.plates,mastParts.tubes,p,ground,{top:p.y,memberScale:1.35,footprint:.57});
    const name=index===0?'stage2RevealMastLeft':'stage2RevealMastRight';
    addLandmark(mastGroup,`${name}Top`,top);
    addStage2Point(mastGroup,`${name}Foot`,v(p.x,ground(p.x,p.z),p.z), { role: 'foot', tolerance: .35 });
  }
  const [leftMast,rightMast]=revealMasts;
  for(const z of [-2.5,2.5]) {
    const sag=leftMast.clone().lerp(rightMast,.5).add(v(0,-15.6,z));
    for(const mast of revealMasts) mastParts.tubes.span(mast.clone().add(v(0,-8,z)),sag,.30,.33,0x6c767c);
  }
  for(const [a,b,wide] of [
    [v(-425,51,-115),v(-358,47,-54),3.09],
    [v(-377,68,-108),v(-255,66,-22),4.52]
  ]) {
    conveyor(bars,plates,a,b,wide,3.24,0x536269);
    for(const u of [.09,.31,.54,.78,.94]) {
      const p=a.clone().lerp(b,u);
      const foot=v(p.x,ground(p.x,p.z)+.37,p.z);
      for(const s of [-1,1]) {
        const q=foot.clone().add(v(-4.3*s,0,1.7*s));
        bars.span(q,p.clone().add(v(-1.25*s,0,.62*s)),.58,.66,0x606c76);
        if(u===.31 || u===.78) bars.span(q,p.clone().lerp(foot,.31).add(v(2.4*s,0,-.86*s)),.34,.39,0x66737c);
      }
    }
  }
  const tail=points.anchorFoot;
  const tailFloor=ground(tail.x,tail.z);
  for (let i=0;i<4;i++) {
    const x=tail.x-i*2.92,z=tail.z-i*2.11,y=ground(x,z);
    plates.add(x,y+.35,z,3.13,.78,2.41,0x4a555d,0,.32);
  }
  bars.span(v(tail.x-7.15,tailFloor+.43,tail.z-4.72),v(tail.x+4.11,tailFloor+.69,tail.z+3.4),.23,.29,0x627078);
  const machineBars=superstructure.bars, machinePlates=superstructure.plates;
  const machineTubes=superstructure.tubes, machineLamps=superstructure.lamps;
  const {scale:machineScale, origin:machinePosition, wheelHub:wheel, pivot, returnStart, returnTip:returnBoom}=revealExcavator;
  excavatorGroup.scale.setScalar(machineScale);
  excavatorGroup.position.copy(machinePosition);
  const machineGround=(x,z)=>(ground(machinePosition.x+x*machineScale,machinePosition.z+z*machineScale)
    -machinePosition.y)/machineScale;
  for(const [point,clearance] of [[points.foregroundBelt,8],
    [points.foregroundFeed,6],[points.frontArmor,15],
    [points.frontCanopy,23],[points.frontEnd,15]]) {
    point.y=Math.max(point.y,machineGround(point.x,point.z)+clearance);
  }
  addLandmark(excavatorGroup,'stage2RevealWheelHub',wheel);
  const front=points.foregroundBelt, rear=points.foregroundFeed;
  const throat=front.clone().lerp(rear,.78);
  for (const [dx,dy,dz] of [[0,0,0],[2.32,-3.41,1.92],[-2.44,2.25,-1.52]]) {
    const offset=v(dx,dy,dz);
    conveyor(machineBars,machinePlates,throat.clone().add(offset),front.clone().add(offset),4.6,3.7,0x525c62);
  }
  conveyor(machineBars,machinePlates,front.clone().add(v(0,-.37,0)),pivot.clone().add(v(0,-2.1,2.1)),3.1,2.15,0x46535e);
  const shoulder=pivot.clone().add(v(-3.8,-4.0,-3.2));
  const apron=wheel.clone().lerp(pivot,.14).add(v(0,-3.7,0));
  for(const [name,a,b,width,height,paint] of [
    ['stage2RevealWheelBoom',shoulder,apron,22.5,15.4,0x414d58],
    ['stage2RevealReturnBoom',returnStart,returnBoom,20.5,15.6,0x4d5961],
  ]) {
    const boom=new THREE.Group();
    boom.name=name;
    superstructureGroup.add(boom);
    const parts={bars:new Pieces('box',machineBars.material),plates:new Pieces('box',machinePlates.material)};
    conveyor(parts.bars,parts.plates,a,b,width,height,paint);
    finishEquipment(boom,parts);
  }
  const cableTop=pivot.clone().add(v(7.43,54.10,7.82));
  machineBars.span(pivot.clone().add(v(4,3,3)),cableTop,1.72,1.93,0x55636d);
  for(const point of [apron,returnBoom]) {
    for(const side of [-1,1]) {
      machineTubes.span(cableTop.clone().add(v(0,-3.6,side*3.8)),point.clone().add(v(0,4.4,side*4.2)),.56,.66,0x586672);
    }
  }
  const pivotFloor=machineGround(pivot.x,pivot.z), stand=pivot.y-pivotFloor;
  const feed=v(-448.9,machineGround(-448.9,-28.5)+1.9,-28.5);
  const collector=v(pivot.x-9.7,pivotFloor+5.65,pivot.z-5.9);
  const feedSide=v(collector.z-feed.z,0,feed.x-collector.x).normalize();
  conveyor(machineBars,machinePlates,feed,collector,7.8,3.1,0x445059);
  for(const u of [.03,.25,.48,.71,.92]) {
    const crossbar=feed.clone().lerp(collector,u);
    for(const side of [-1,1]) {
      const mount=crossbar.clone().addScaledVector(feedSide,side*3.35);
      const pad=mount.clone().setY(machineGround(mount.x,mount.z)+.22);
      machinePlates.add(pad.x,pad.y,pad.z,1.95,.46,2.60,0x515c60);
      machineBars.span(pad,mount,.70,.81,0x4d5962);
      machineLamps.add(mount.x,mount.y+1.05,mount.z,.29,.19,.32,0xe8ba67);
    }
  }
  for (const x of [-8.7,8.7]) {
    const z=pivot.z+x*.17;
    const trackFloor=machineGround(pivot.x+x,z);
    const trackTop=trackFloor+2.17;
    addGroundedCrawlerPad(crawler.plates,pivot.x+x,z,machineGround);
    crawler.bars.span(v(pivot.x+x,trackTop+2.1,z-6.34),v(pivot.x+x*.59,pivot.y+.38,z+1.61),1.13,1.48,0x59666d);
    crawler.bars.add(pivot.x+x*1.30,trackTop,z,.78,3.28,23.9,0x515d65,0,.28);
    for(let i=0;i<14;i++) crawler.bars.add(pivot.x+x*1.30,trackFloor+2.12,z+(i-6.5)*1.53,.43,3.06,.282,0x61696b);
    for(let i=0;i<9;i++) {
      const rollerZ=z+(i-4)*2.63;
      crawler.tubes.span(v(pivot.x+x-1.37,trackFloor+1.10,rollerZ),
        v(pivot.x+x+1.37,trackFloor+1.10,rollerZ),1.10,1.15,i%2?0x56636b:0x697478);
    }
  }
  machinePlates.add(pivot.x,pivotFloor+4+stand*.28,pivot.z,19.2,stand*.56,20.6,0x43505a,0,.28,-.05);
  const deckY=pivot.y-.77;
  const deckBottom=deckY-.855;
  const braces=new Pieces('box',machineBars.material);
  machinePlates.add(pivot.x+.14,deckY,pivot.z,18.4,1.71,13.4,0x566571,0,.28);
  for(const sx of [-1,1])for(const sz of [-1,1]) {
    const lower=v(pivot.x+sx*8.2,pivotFloor+5.2,pivot.z+sz*8.1);
    const upper=v(pivot.x+sx*6.5,deckBottom+.18,pivot.z+sz*5.4);
    braces.span(lower,upper,1.62,1.85,0x4a5860);
    braces.span(lower.clone().add(v(-sx*1.5,0,0)),upper.clone().add(v(sx*1.3,0,0)),.73,.84,0x66737a);
  }
  for(const zSign of [-1,1]) {
    braces.span(v(pivot.x-7.1,pivotFloor+6.4,pivot.z+zSign*6.4),
      v(pivot.x+7.1,deckBottom,pivot.z-zSign*4.4),.79,.91,0x58666e);
  }
  braces.mesh(superstructureGroup).name='stage2RevealDeckBraces';
  machineTubes.span(v(pivot.x-10.8,pivotFloor+6.25,pivot.z-.63),v(pivot.x+7.55,pivotFloor+6.25,pivot.z+1.40),12.0,12.0,0x46535c);
  for(let i=0;i<13;i++) {
    const a=i*TAU/13, k=i%4;
    machineLamps.add(pivot.x+Math.cos(a)*12.6,pivotFloor+stand*(.33+k*.09),pivot.z+Math.sin(a)*13.25,
      .71,.19,.25,k?0xe5c46c:0xdd794d);
  }
  machineLamps.add(front.x-.048,front.y+.23,front.z+.17,.23,.17,.28,0xf35c43);

  const guard=points.frontArmor, canopy=points.frontCanopy, end=points.frontEnd;
  const shell=guard.clone().lerp(end,.56);
  const length=guard.distanceTo(end)+3.46;
  machinePlates.add(shell.x,shell.y-.75,shell.z,2.24,11.8,length,0x424b55,0,.074,-.14);
  machinePlates.add(canopy.x+.63,canopy.y+1.23,canopy.z+2.93,4.18,6.1,11.9,0x46515a,0,.065,-.26);
  machinePlates.add(shell.x-.73,shell.y-5.61,shell.z,3.17,1.29,length*.98,0x65717c,0,.06,-.14);
  for(let i=0;i<11;i++) {
    const z=shell.z+(i-5)*1.12;
    machineBars.span(v(shell.x-1.29,shell.y-4.58,z),v(shell.x-.22,shell.y+4.55,z-.28),.149,.23,0x70797d);
    if(i%3===0) machineLamps.add(shell.x-1.29,shell.y-2.39,z,.101,.139,.428,0xe6c37a);
  }
  conveyor(machineBars,machinePlates,pivot.clone().add(v(0,-2.0,0)),guard.clone().add(v(0,-2.65,-1.12)),2.6,1.8,0x495359);
  for(let i=0;i<4;i++) {
    const y=guard.y-3.6+i*2.04;
    machineBars.span(v(guard.x-1.0,y,guard.z-2.11),v(end.x-1.11,y+.94,end.z+1.71),.26,.29,i%2?0x64717a:0x57626d);
  }

  const axis=v(.69,.032,.72).normalize();
  const across=v(-axis.z,0,axis.x);
  const radius=43.2, steps=28;
  function rim(i,depth=0) {
    const angle=i/steps*TAU;
    return wheel.clone().addScaledVector(axis,depth)
      .addScaledVector(across,radius*Math.cos(angle)).add(v(0,radius*Math.sin(angle),0));
  }
  for(let i=0;i<steps;i++) {
    const a=rim(i,-5.24),b=rim(i+1,-5.24),c=rim(i,5.12),d=rim(i+1,5.12);
    wheelParts.bars.span(a,b,7.2,9.0,0x39464f);
    wheelParts.bars.span(c,d,6.7,8.3,0x4c575e);
    wheelParts.bars.span(a,c,5.9,8.4,0x526169);
    wheelParts.bars.span(a.clone().lerp(b,.48),d,5.15,5.7,0x596875);
    const scoop=rim(i+.42);
    const tangent=wheel.clone().lerp(scoop,1.15).add(v(.39,0,0));
    wheelParts.bars.span(scoop,tangent,9.2,13.4,0x39454d);
    const lip=tangent.clone().lerp(b,.15);
    wheelParts.bars.span(lip.clone().addScaledVector(axis,-6.8),lip.clone().addScaledVector(axis,6.5),5.15,4.7,0x6d7477);
    for(const z of [-3.2,0,3.2]) {
      const tooth=lip.clone().addScaledVector(axis,z);
      wheelParts.bars.span(tooth,tooth.clone().lerp(wheel,-.085),2.5,3.1,i%3?0x616965:0x817e70);
    }
    if(i%2===0) wheelParts.tubes.span(wheel,a,4.8,5.6,0x56636d);
    const brace=rim(i,0);
    wheelParts.bars.span(wheel.clone().addScaledVector(axis,-4.8),brace,1.05,1.35,0x647078);
    wheelParts.bars.span(wheel.clone().addScaledVector(axis,4.8),brace,1.05,1.35,0x647078);
  }
  wheelParts.tubes.span(wheel.clone().addScaledVector(axis,-5.7),wheel.clone().addScaledVector(axis,5.2),
    radius*1.42,radius*1.42,0x3a4651);
  wheelParts.tubes.span(wheel.clone().addScaledVector(axis,-6.3),wheel.clone().addScaledVector(axis,6.5),12.4,12.4,0x596773);
  wheelParts.tubes.span(wheel.clone().addScaledVector(axis,-7.2),wheel.clone().addScaledVector(axis,-5.9),radius*.84,radius*.84,0x596773);
  wheelParts.tubes.span(wheel.clone().addScaledVector(axis,5.9),wheel.clone().addScaledVector(axis,7.2),radius*.84,radius*.84,0x596773);

  const pebbles=new Pieces('rock',steel(0xffffff,.081,.96)), rand=random(26848);
  for(let i=0;i<2600;i++) {
    const x=-315+rand()*71,z=-29+rand()*123;
    const u=rand(), height=.06+u**3.2*.56;
    pebbles.add(x,ground(x,z)+height*.14,z,height*1.75,height*.68,height,
      i%6?0x515c64:0x8c9699,rand(),rand()*TAU,rand());
  }
  finishEquipment(parent,general);
  finishEquipment(twinTowerGroup,twinTowerParts);
  finishEquipment(mastGroup,mastParts);
  finishEquipment(superstructureGroup,superstructure);
  finishEquipment(crawlerGroup,crawler);
  finishEquipment(wheelGroup,wheelParts);
  pebbles.mesh(spoilGroup);
  superstructureGroup.userData.pivot=pivot.toArray();
  wheelGroup.userData.center=wheel.toArray();
  wheelGroup.userData.radius=radius;
  mastGroup.userData.count=revealMasts.length;
}
