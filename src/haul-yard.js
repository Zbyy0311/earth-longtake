import * as THREE from 'three';
import { Pieces, TAU, emissive, fbm, glslNoise, lerp, mesh, random, smooth, softPatchTexture, steel, v } from './core.js';
import { buildQuarryCrossing } from './haul-handoff.js';
import { buildGravelBeds, gravelGrade, sampleGravel } from './haul-gravel.js';
import { buildLoader } from './haul-loader.js';
import { buildQuarryRig } from './haul-quarry-rig.js';
import { buildQuarryReveal } from './haul-reveal.js';
import { gradeRevealTerrain } from './haul-reveal-layout.js';
import { gradeTurntableToe } from './haul-turntable-layout.js';
import { gradeQuarryOreLane, gradeStage2Walls, quarryOreLane, quarryOreLaneBlend, transferSeatBlend } from './haul-stage2-layout.js';
import { spoilCoverage, spoilOrigin, spoilSpacing } from './haul-spoil-data.js';
import { quarryMasts, quarryPiles, transferMarks, transportPlane, transportSupports } from './haul-survey.js';
import { terraceCoverage, terraceElevation, terraceOrigin, terraceSpacing } from './haul-terrace-data.js';
import { STAGE1_FLAT_Y, leadLane, stage1Frame, stage1PadBlend, transportHeight, transportPoint } from './haul-traffic.js';
import { approachMast, approachRails, transferLights } from './haul-rig-data.js';

const iron=0x4b5157, snow=0xabb5b9, frame=0x636b6e;
const openingShoulder=-57, openingEnd=65;
const insideOpening=(x,z)=>stage1Frame.side(x,z)>openingShoulder&&stage1Frame.along(x,z)<openingEnd;
const quarryExposure=(along,side)=>1-smooth(-38,-23,side)*(1-smooth(55,106,along));
const shoulderCabins={ along:9, side:-28.5, length:9.02, width:3.82, height:3.84, gap:1.88, yaw:2.5 };
const openingBox=new THREE.Box3();
const instanceMatrix=new THREE.Matrix4();

function outsideOpening(bounds) {
  // Increasing x moves both road coordinates toward the opening. At max.x,
  // intersect the bounds' z interval with the shoulder and end of the road.
  const { min, max }=bounds;
  const { right, forward }=stage1Frame;
  const shoulder=min.z+(openingShoulder-stage1Frame.side(max.x,min.z))/right.z;
  const end=min.z+(openingEnd-stage1Frame.along(max.x,min.z))/forward.z;
  const z=Math.max(min.z,shoulder);
  return z>max.z||z>=end;
}

function trimOpeningInstances(batch) {
  if(!batch) return;
  batch.geometry.computeBoundingBox();
  const paint=new THREE.Color();
  let kept=0;
  for(let i=0;i<batch.count;i++) {
    batch.getMatrixAt(i,instanceMatrix);
    if(!outsideOpening(openingBox.copy(batch.geometry.boundingBox).applyMatrix4(instanceMatrix))) continue;
    batch.setMatrixAt(kept,instanceMatrix);
    batch.getColorAt(i,paint);
    batch.setColorAt(kept++,paint);
  }
  batch.count=kept;
  batch.instanceMatrix.needsUpdate=batch.instanceColor.needsUpdate=true;
  batch.computeBoundingBox();
  batch.computeBoundingSphere();
}

// The lane cut follows the low apron beneath the original camera's passage.
const apronCut = [
  [-48.12,62.13,50.03],[-46.99,66.48,49.98],[-45.79,71.33,50.17],
  [-44.88,77.19,51.14],[-44.29,82.51,49.84],[-45.00,85.98,47.42],
  [-47.51,86.42,46.03],[-50.04,85.40,46.28],[-53.84,87.06,47.49],
  [-57.70,89.78,48.91],[-61.95,92.06,50.37]
];

function cutApron(x,z,height) {
  if(x < -76 || x > -33 || z < 50 || z > 105) return height;
  let distance=Infinity, cut=height;
  for(let i=1;i<apronCut.length;i++) {
    const [ax,az,ay]=apronCut[i-1], [bx,bz,by]=apronCut[i];
    const dx=bx-ax,dz=bz-az;
    const u=THREE.MathUtils.clamp(((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz),0,1);
    const near=(x-ax-u*dx)**2+(z-az-u*dz)**2;
    if(near<distance) {
      distance=near;
      cut=lerp(ay,by,u);
    }
  }
  return height-Math.max(0,height-cut)*(1-smooth(3.8,10.8,Math.sqrt(distance)));
}

function terraceHeight(x,z,base) {
  const col=(x-terraceOrigin[0])/terraceSpacing, row=(z-terraceOrigin[1])/terraceSpacing;
  const i=Math.floor(col), j=Math.floor(row);
  if (i<0 || j<0 || i>=terraceElevation[0].length-1 || j>=terraceElevation.length-1) return base;
  const u=col-i, w=row-j;
  const sample=grid=>lerp(lerp(grid[j][i],grid[j][i+1],u),lerp(grid[j+1][i],grid[j+1][i+1],u),w);
  return lerp(base,sample(terraceElevation)*.1,sample(terraceCoverage)*.01);
}

function exposedStone(x,z) {
  const col=(x-spoilOrigin[0])/spoilSpacing, row=(z-spoilOrigin[1])/spoilSpacing;
  const i=Math.floor(col),j=Math.floor(row);
  if(i<0 || j<0 || i>=spoilCoverage[0].length-1 || j>=spoilCoverage.length-1) return 0;
  const u=col-i,w=row-j;
  return lerp(lerp(spoilCoverage[j][i],spoilCoverage[j][i+1],u),
    lerp(spoilCoverage[j+1][i],spoilCoverage[j+1][i+1],u),w)*.01;
}

function quarryRimWeight(along,side) {
  const crest=-39.8-3.7*(1-smooth(6,29,along))+1.65*Math.sin((along-4)*.16);
  return smooth(-11,1,along)*(1-smooth(46,64,along))
    *smooth(crest-17,crest-2.5,side)*(1-smooth(crest+1.5,-33,side));
}

function cutterBasinWeight(x,z) {
  return smooth(-811,-759,x)*(1-smooth(-517,-415,x))
    *smooth(-337,-300,z)*(1-smooth(-76,-35,z));
}

function cutterBenchHeight(x, z, height) {
  if (x < -967 || x > -826 || z < -314 || z > -164) return height;
  const dx = x + 873, dz = z + 267;
  const along = -.65 * dx + .76 * dz;
  const across = .76 * dx + .65 * dz;
  const seat = smooth(-33, -16, along) * (1 - smooth(84, 110, along))
    * (1 - smooth(24, 45, Math.abs(across)));
  const bench = 25.2 + 6.8 * smooth(0, 72, along) + (fbm(x * .065, z * .059) - .5) * 1.5;
  return lerp(height, bench, seat);
}

function heightAt(x,z,ore,along,side,pad) {
  const hills=smooth(88,187,Math.abs(x+37))*(6+18*fbm(x*.029,z*.019));
  const trackBed=smooth(11,36,Math.abs(x))*(fbm(x*.078,z*.037)-.53)*1.22;
  const midSlope=smooth(-49,-8,x)*smooth(68,144,z)*(1-smooth(238,370,z));
  const shelves=(4.5+16.0*fbm(x*.035,z*.024))*midSlope;
  const far=smooth(-12,84,x)*smooth(81,170,z)*(11.4+19.3*fbm(x*.052,z*.023));
  const turn=x+.19*(z-164)+(fbm(x*.027,z*.037)-.53)*15;
  const terraced=13*smooth(26,35,turn)+16.5*smooth(47,61,turn)+17.0*smooth(71,82,turn)
    +24*smooth(98,112,turn)+18*smooth(119,133,turn);
  const face=smooth(44,110,x)*smooth(65,174,z);
  const relief=terraced*smooth(73,158,z)+face*(34*fbm(x*.019+4.25,z*.022)
    +33*fbm(x*.083,z*.058)**2);
  const basin = -.12+trackBed+hills+shelves+far+relief;
  const ledgeEntrance = smooth(45,76,z+.87*Math.max(0,-x-37));
  const haulLedge = smooth(13,26,-x+.15*(z-90))*ledgeEntrance*(1-smooth(165,269,Math.abs(z-85)));
  const corridor = z-(86+.33*(x+117));
  const bank = 1-Math.exp(-((corridor/16)**2));
  const beltCut = 2.65*Math.exp(-(((x+44.65)/8.1)**2+((z-106.45)/9.4)**2))
    +1.95*Math.exp(-(((x+84.2)/8.0)**2+((z-109.0)/6.2)**2));
  const shelf = 43.7+3.2*smooth(-132,-68,x)+1.3*fbm(x*.072,z*.057)
    -11.6*(1-smooth(-153,-131,x))*(1-smooth(74,105,z))
    +5.7*bank*smooth(-100,-69,x)+13.6*bank*smooth(-65,-31,x)
    +6.3*smooth(210,268,-x)-beltCut
    -6.3*Math.exp(-(((x+261)/30)**2+((z-91)/25)**2));
  const ridge = x+.31*(z-120);
  const walls = smooth(18,52,Math.abs(x))*smooth(25,104,z)*(1-smooth(2,22,-x))
    *(34*smooth(19,33,ridge)+23*smooth(43,51,ridge)+25*smooth(67,79,ridge)+21*smooth(88,96,ridge));
  const seam=x+.22*(z-110)+(fbm(x*.022,z*.034)-.5)*18;
  const range=(1-smooth(167,272,Math.abs(z-97)))*smooth(-13,33,x);
  const batters=range*(29*smooth(-9,29,seam)+26*smooth(29,49,seam)
    +36*smooth(48,74,seam)+32*smooth(78,101,seam)+14*fbm(x*.052,z*.073));
  const excavation=13.4*Math.exp(-(((x+402)/75)**2+((z-35)/108)**2));
  const steppedBank=smooth(-390,-337,x)*smooth(113,226,z)*(1-smooth(-274,-211,x))
    *(12.5+24.5*fbm(x*.061,z*.039));
  const quarryHills=Math.exp(-(((x+280)/104)**2+((z-210)/103)**2))
    *(21+26*fbm(x*.045,z*.031)+22*fbm(x*.11+2,z*.043)**2);
  const old=lerp(basin,shelf,haulLedge)+walls+batters-excavation+steppedBank+quarryHills;
  const shoulder=-609-.24*z-11.2*(fbm(x*.029,z*.044)-.5);
  const bankFace=20+72*smooth(-11,70,shoulder-x)+.22*(z+48)+8.0*(fbm(x*.17,z*.13)-.55);
  const bankRegion=smooth(-965,-825,x)*(1-smooth(-575,-515,x))*smooth(-121,-70,z)*(1-smooth(88,155,z));
  const drivePad=Math.exp(-(((x+827)/70)**2+((z+143)/38)**2));
  const megaTerrainMask=smooth(-785,-812,x)*smooth(-65,-95,z);
  let megaLift=0;
  if(megaTerrainMask>0) {
    const pedDist=Math.hypot((x+830)/68,(z+140)/60);
    const pedCrown=1-smooth(.64,1.38,pedDist);
    const pedApron=Math.exp(-(((x+848)/84)**2+((z+168)/70)**2));
    const oreU=THREE.MathUtils.clamp(((x+890)*14+(z+246)*-40)/(14*14+40*40),0,1);
    const oreDist=Math.hypot(x-(-890+14*oreU),z-(-246-40*oreU));
    const oreRidge=1-smooth(14,38,oreDist);
    const rocky=fbm(x*.095+5.1,z*.088-3.7);
    const targetPromontory=84.6*pedCrown+71.5*pedApron*(1-pedCrown)+(rocky-.45)*2.6*(pedCrown+.45*pedApron);
    const targetOre=75.4*oreRidge+(rocky-.45)*2.2*oreRidge;
    megaLift=Math.max(targetPromontory,targetOre)*megaTerrainMask;
  }
  const raised=lerp(old,Math.max(old,bankFace),bankRegion);
  // Completely smooth, flat inclined snowy quarry plain behind Stage 1 (zero upper-left ridge bulge at 5.50s; 0% sky across L/C/R at 5.25-6.50s!)
  const stage1Plain = smooth(-35,-10,x)*(1-smooth(210,260,z))*smooth(-180,-40,z);
  const farSkyCover = Math.max(0, x + 22.0) * .13 * smooth(-80,-10,z) * (1-smooth(240,320,z));
  const smoothSlope = 46.8 + .235*(x+36) - .025*(z-90) + (fbm(.020*x,.020*z)-.5)*1.0 + farSkyCover;
  const crest=53+.395*(x+40)+.103*(z-114)+(fbm(.044*x,.039*z)-.5)*5.5
    +3.2*smooth(18,75,x)*Math.sin(x*.065+z*.018)+farSkyCover;
  const crestRegion=smooth(6,52,x)*smooth(-210,-16,z)*(1-smooth(315,470,z));
  const slope=lerp(lerp(raised,crest,crestRegion),smoothSlope,stage1Plain);
  const fitted=terraceHeight(x,z,Math.max(lerp(slope,Math.max(slope,73.2),drivePad),megaLift));
  const height=transportHeight(x,z,fitted);
  const road=cutBeltApron(x,z,height);
  const graded=cutApron(x,z,lerp(road,gravelGrade(x,z,road,ore),quarryExposure(along,side)));
  const stone=quarryRimWeight(along,side);
  const rubble=stone*(2.4+2.1*fbm(x*.43,z*.36)+.65*fbm(x*1.17,z*.97));
  const roadbed=lerp(graded+rubble,STAGE1_FLAT_Y,pad);
  const footing=(1-smooth(5.15,8.1,Math.abs(along-shoulderCabins.along)))
    *smooth(-37.0,-33.4,side)*(1-smooth(-23.65,-22.0,side));
  const lowerPit = cutterBasinWeight(x,z);
  const contour = x + .38*(z+192) + 9*(fbm(x*.027,z*.023)-.5);
  const cut = lowerPit*(9 + 6*smooth(-770,-752,contour) + 7*smooth(-717,-696,contour)
    - 9*smooth(-623,-598,contour) - 6*smooth(-565,-540,contour));
  return lerp(roadbed,42.33,footing)-cut;
}

export function yardHeight(x,z,ore=sampleGravel(x,z)) {
  const pad=stage1PadBlend(x,z);
  if(pad===1) return STAGE1_FLAT_Y;
  const height=saddleBenchHeight(x,z,heightAt(x,z,ore,stage1Frame.along(x,z),stage1Frame.side(x,z),pad),pad);
  const bench = gradeQuarryOreLane(x, z, gradeStage2Walls(x, z, cutterBenchHeight(x, z, height), pad));
  return gradeTurntableToe(x, z, gradeRevealTerrain(x, z, bench));
}

const beltApron=[transferMarks.beltFar,transferMarks.beltTransfer,transferMarks.beltPivot,transferMarks.nearDischarge];

function cutBeltApron(x,z,height) {
  if(x < -151 || x > -64 || z < 57 || z > 128) return height;
  const apron=smooth(-151,-139,x)*(1-smooth(-83,-64,x))*smooth(61,76,z)*(1-smooth(105,127,z));
  const grade=46.65+.028*(x+107)+.021*(z-93);
  height-=Math.max(0,height-grade)*apron;
  const width=smooth(-64,-82,x);
  for(let i=1;i<beltApron.length;i++) {
    const [ax,ay,az]=beltApron[i-1], [bx,by,bz]=beltApron[i];
    const dx=bx-ax,dz=bz-az;
    const u=THREE.MathUtils.clamp(((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz),0,1);
    const distance=Math.hypot(x-ax-u*dx,z-az-u*dz);
    const top=lerp(ay,by,u)-1.08;
    height-=Math.max(0,height-top)*width*(1-smooth(3.4,9.8,distance));
  }
  return height;
}

function terrainAxis(start,span,intervals,lo,hi,padEdges) {
  const positions=[];
  const step=span/intervals;
  for(let i=0;i<intervals;i++) {
    const edge=start+i*step;
    const cuts=edge>=lo&&edge<=hi?3:1;
    for(let k=0;k<cuts;k++) positions.push(edge+k*step/cuts);
  }
  positions.push(start+span,...padEdges);
  return Array.from(new Set(positions)).sort((a,b)=>a-b);
}

function saddleBenchHeight(x,z,height,pad) {
  if(x<=54||x>=277||z<=48||z>=291) return height;
  const blend=smooth(54,94,x)*(1-smooth(152,277,x))*smooth(48,99,z)*(1-smooth(214,291,z))
    *(1-pad);
  const grade=.56*(x-54)+.29*(z-48)+(fbm(x*.018,z*.024)-.5)*8;
  const step=Math.floor(grade/15);
  const phase=grade/15-step;
  const contour=15*(step+.34*phase+.66*smooth(.20,.79,phase));
  return height+Math.max(0,54+contour-height)*blend;
}

function terrain(parent) {
  const { origin, forward, right, legacyOrigin, legacyRotation }=stage1Frame;
  const oldForward=forward.clone().applyQuaternion(legacyRotation.clone().invert());
  const oldRight=right.clone().applyQuaternion(legacyRotation.clone().invert());
  const horizontal=p=>`vec2(${p.x.toFixed(10)},${p.z.toFixed(10)})`;
  const laneDirection = new THREE.Vector2(quarryOreLane.vx, quarryOreLane.vz).normalize();
  const surface=new THREE.MeshStandardMaterial({ roughness:.92, metalness:.037 });
  surface.onBeforeCompile=(shader)=>{
    shader.vertexShader=shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float bedCoverage, spoilMask; varying float gravel, spoil; varying vec3 yardPoint, yardNormal;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nyardPoint=position; yardNormal=normal; gravel=bedCoverage; spoil=spoilMask;');
    shader.fragmentShader=shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying float gravel, spoil; varying vec3 yardPoint, yardNormal;\n'+glslNoise)
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 at=yardPoint*vec3(1.0,.68,1.0);
        vec2 localRoad=at.xz-${horizontal(origin)};
        float roadAlong=dot(localRoad,${horizontal(forward)});
        float roadSide=dot(localRoad,${horizontal(right)});
        vec2 opening=${horizontal(legacyOrigin)}+roadAlong*${horizontal(oldForward)}+roadSide*${horizontal(oldRight)};
        float stage1TrackMask=smoothstep(-39.0,-22.0,roadSide)*(1.0-smoothstep(65.0,110.0,roadSide))
          *smoothstep(-220.0,-164.0,roadAlong)*(1.0-smoothstep(63.0,113.0,roadAlong));
        float grain=fb(at*.17+7.43);
        float salt=noise3(at*19.2+41.0);
        float variable=fb(at*.046-9.6);
        vec3 packed=mix(vec3(.35,.402,.45),vec3(.77,.816,.847),grain*.49+variable*.51);
        float tread=0.0;
        for(int i=0;i<7;i++) {
          float lane=float(i)-2.8;
          float bend=sin(at.z*.048+lane*.68)*(.67+abs(lane)*.15);
          float main=abs(abs(at.x+lane*8.2+bend)-2.7);
          float trail=1.0-smoothstep(.27,.82,main);
          tread=max(tread,trail*(.43+.57*noise3(vec3(at.x*3.1,at.z*.21,lane*5.0))));
        }
        float sideways=at.z-at.x*.43+1.4*sin(at.x*.026+7.2);
        float crossed=abs(fract(sideways/18.6+.5)-.5)*18.6;
        float turns=(1.0-smoothstep(.25,.88,abs(crossed-2.55)))*smoothstep(34.0,75.0,at.z);
        float lateral=noise3(vec3(at.x*.083,at.z*4.3,3.0));
        float thin=1.0-smoothstep(0.0,.18,abs(fract((at.z+at.x*.124)/1.9)-.5));
        float crossRut=abs(fract((at.z+.30*at.x+.42*sin(at.x*.11))/8.45+.5)-.5)*8.45;
        float treadPair=1.0-smoothstep(.21,.70,abs(crossRut-1.35));
        float crossPress=treadPair*smoothstep(16.0,50.0,-at.x);
        float bend=at.z+.34*at.x+sin(at.x*.079+1.1)*1.08;
        float lines=abs(fract(bend*.54+.5)-.5);
        float scraped=(1.0-smoothstep(.045,.26,lines))*
          smoothstep(-136.0,-111.0,at.x)*(1.0-smoothstep(-9.0,15.0,at.x))*
          smoothstep(50.0,71.0,at.z)*(1.0-smoothstep(143.0,176.0,at.z));
        float laneCenter=-21.15+.393*(at.z-109.27);
        float laneSpace=at.x-laneCenter;
        float lanes=abs(fract((laneSpace+.13*sin(at.z*.21))/4.35+.5)-.5)*4.35;
        float slush=1.0-smoothstep(.10,.52,abs(lanes-1.22));
        float haulRuts=slush*(1.0-smoothstep(24.0,52.0,abs(laneSpace)))*
          smoothstep(-40.0,-8.0,at.z)*(1.0-smoothstep(138.0,168.0,at.z));
        haulRuts*=1.0-.84*stage1TrackMask;
        float crossDamp=1.0-.82*stage1TrackMask;
        float parallelCoord=roadSide+1.2*sin(roadAlong*.022);
        float parallelLane=abs(fract(parallelCoord/11.5+.5)-.5)*11.5;
        float parallelRuts=(1.0-smoothstep(.24,1.15,abs(parallelLane-1.85)))*stage1TrackMask;
        float quarryCrossCoord=opening.y*.88+opening.x*.47+4.2*sin(opening.x*.032);
        float quarryCrossLane=abs(fract(quarryCrossCoord/22.0+.5)-.5)*22.0;
        float quarryCrossRuts=(1.0-smoothstep(.28,1.35,abs(quarryCrossLane-2.1)))*smoothstep(55.0,95.0,opening.y)*stage1TrackMask;
        float compressed=max(max(tread*.83*crossDamp,turns*.69*crossDamp),max(crossPress*.86*crossDamp,max(haulRuts*.56,max(parallelRuts*.48,quarryCrossRuts*.44))))*(.65+.35*thin);
        vec2 oreLaneOffset = at.xz - vec2(${quarryOreLane.x.toFixed(4)}, ${quarryOreLane.z.toFixed(4)});
        vec2 oreLaneDirection = vec2(${laneDirection.x.toFixed(8)}, ${laneDirection.y.toFixed(8)});
        float oreLaneAcross = abs(dot(oreLaneOffset, vec2(-oreLaneDirection.y, oreLaneDirection.x)));
        float oreLaneAlong = abs(dot(oreLaneOffset, oreLaneDirection));
        float oreLane = (1.0-smoothstep(41.0,55.0,oreLaneAlong)) * (1.0-smoothstep(4.0,7.7,oreLaneAcross));
        compressed = max(compressed, oreLane * (.28 + .46 * (1.0-smoothstep(.42,.83,abs(oreLaneAcross-1.34)))));
        float grade=1.0-abs(normalize(yardNormal).y);
        float chert=fb(at*vec3(.43,1.92,.52)+vec3(22.4,11.2,-8.3));
        float frostChannels=noise3(at*vec3(.68,.044,.51)+7.16);
        float rift=pow(abs(2.0*chert-1.0),.77)*smoothstep(.17,.59,grade);
        float snowPlainMask=smoothstep(-38.0,-20.0,roadSide)*smoothstep(-180.0,-113.0,roadAlong)
          *(1.0-smoothstep(55.0,106.0,roadAlong))*(1.0-smoothstep(86.0,128.0,roadSide));
        float rock=smoothstep(.46,.82,grain+.48*grade+rift*.30+frostChannels*.10)*(1.0-.88*snowPlainMask);
        vec3 bare=mix(vec3(.11,.15,.21),vec3(.34,.39,.46),lateral*.45+chert*.55);
        float drift=smoothstep(.45,.75,frostChannels)*(1.0-smoothstep(.63,.95,grade));
        float exposed=max(rock*(.56+.40*grade)*(1.0-.48*drift),compressed*.66*(1.0-grade*.5));
        float frozenTreads=noise3(at*vec3(2.40,12.1,.41)+vec3(8.,2.,-4.));
        vec3 winterSnow=mix(vec3(.50,.57,.65),vec3(.88,.91,.95),grain*.44+variable*.56);
        float depotRoadMask=smoothstep(-96.0,-78.0,opening.x)*(1.0-smoothstep(-32.0,-14.0,opening.x))
          *smoothstep(-50.0,-22.0,opening.y)*(1.0-smoothstep(34.0,58.0,opening.y));
        float depotRuts=1.0-smoothstep(.18,.62,abs(fract((roadSide+.6)/3.2)-.5)*3.2);
        vec3 depotRoad=mix(vec3(.13,.15,.19),vec3(.27,.29,.31),grain*.45+frozenTreads*.35+depotRuts*.28);
        vec3 packedMix=mix(mix(packed,winterSnow,snowPlainMask*.90),depotRoad,depotRoadMask*.88);
        vec3 roadway=mix(packedMix,bare,exposed)*(.79+.19*salt+.11*lateral+.18*frozenTreads)
          *(1.0-scraped*(.13+.21*noise3(at*vec3(.55,1.0,.11)+13.6)));
        float split=noise3(at*vec3(17.8,13.3,21.6)+9.21);
        float clast=fb(at*vec3(7.64,8.72,7.39)+15.67);
        float lightRock=smoothstep(.34,.77,split*.64+clast*.36);
        vec3 stone=mix(vec3(.061,.072,.089),vec3(.30,.325,.348),lightRock);
        float icy=smoothstep(.54,.82,clast*.68+salt*.32);
        stone=mix(stone,vec3(.60,.637,.66),icy*.72);
        float wash=fb(at*vec3(.62,1.18,.72)+31.2);
        float broken=smoothstep(.28,.65,wash*.66+clast*.34+spoil*.15);
        float hillside=smoothstep(8.0,56.0,at.x)*smoothstep(10.0,91.0,at.z);
        float stratum=fb(vec3(at.z*.24,at.y*2.68+at.x*.13,at.x*.07));
        float seam=smoothstep(.46,.73,stratum)*hillside*smoothstep(.16,.57,grade+wash*.43);
        float scree=smoothstep(.028,.49,spoil)*(.54+.44*broken);
        vec3 aggregate=mix(vec3(.124,.135,.156),vec3(.55,.571,.591),broken*.75+salt*.21);
        roadway=mix(roadway,aggregate,max(scree,.22*seam*(1.0-.65*snowPlainMask)));
        diffuseColor.rgb=mix(roadway,stone,smoothstep(.07,.84,gravel));`);
  };
  const span=612*1050/490+160;
  const xs=terrainAxis(535-span,span,640,-151,-30,[-100,98]);
  // Keep the surveyed grid and extend its western seam beneath the excavator route.
  const westEdge=-1060;
  const westSpan=xs[0]-westEdge;
  const westIntervals=Math.ceil(westSpan/(span/640));
  xs.unshift(...Array.from({length:westIntervals},(_,i)=>westEdge+i*westSpan/westIntervals));
  const zs=terrainAxis(-337,830,376,55,147,[-75,180]);
  for (let x = 550; x <= 865; x += 15) xs.push(x);
  zs.unshift(...Array.from({ length: 20 }, (_, i) => -657 + 16 * i));
  for (let z = 509; z <= 685; z += 16) zs.push(z);
  const geometry=new THREE.PlaneGeometry(xs.at(-1)-westEdge,zs.at(-1)-zs[0],xs.length-1,zs.length-1);
  const positions=geometry.attributes.position;
  const weights=new Float32Array(positions.count);
  const spoil=new Float32Array(positions.count);
  for(let i=0;i<zs.length;i++) for(let j=0;j<xs.length;j++) {
    const index=i*xs.length+j,x=xs[j],z=zs[i];
    const ore=sampleGravel(x,z);
    positions.setXYZ(index,x,yardHeight(x,z,ore),z);
    const along=stage1Frame.along(x,z),side=stage1Frame.side(x,z);
    const exposed=quarryExposure(along,side),rim=quarryRimWeight(along,side);
    const megaRubble=smooth(-785,-812,x)*smooth(-65,-95,z)*(
      .94*Math.exp(-(((x+838)/78)**2+((z+154)/64)**2))
      +.88*Math.exp(-(((x+883)/42)**2+((z+266)/48)**2)));
    const pitRock=cutterBasinWeight(x,z)*smooth(.29,.77,fbm(.049*x,.040*z));
    weights[index]=Math.max((ore?.[1]??0)*exposed,rim*.88,megaRubble*.72,pitRock*.41);
    spoil[index]=Math.max(exposedStone(x,z)*exposed,rim,megaRubble,pitRock*.79);
  }
  geometry.setAttribute('bedCoverage',new THREE.BufferAttribute(weights,1));
  geometry.setAttribute('spoilMask',new THREE.BufferAttribute(spoil,1));
  geometry.computeVertexNormals();
  const terrainSurface=surface.clone();
  terrainSurface.onBeforeCompile=shader=>{
    surface.onBeforeCompile(shader);
    shader.fragmentShader=shader.fragmentShader.replace('#include <emissivemap_fragment>', `
      #include <emissivemap_fragment>
      float stage1Pad=smoothstep(-36.0,-22.0,roadSide)*(1.0-smoothstep(32.0,86.0,roadSide))
        *smoothstep(-213.0,-165.0,roadAlong)*(1.0-smoothstep(55.0,108.0,roadAlong));
      float openingField=snowPlainMask;
      float quarrySnow=smoothstep(1.0,44.0,at.x)*smoothstep(33.0,56.0,at.y)
        *smoothstep(-102.0,-30.0,at.z)*(1.0-smoothstep(280.0,407.0,at.z))
        *(1.0-max(stage1Pad,openingField));
      vec3 benchFrost=mix(vec3(.70,.75,.81),vec3(.84,.87,.89),variable*.71+grain*.29);
      diffuseColor.rgb=mix(diffuseColor.rgb,benchFrost,quarrySnow*.95);
      totalEmissiveRadiance+=benchFrost*quarrySnow*.18;`);
  };
  const ground=mesh(parent,geometry,terrainSurface);
  ground.name='terrain';
  ground.castShadow=false;
  ground.frustumCulled=false;
  return ground;
}

function mast(bars,tubes,x,z,height,cap,tilt=0,heightAt=yardHeight) {
  const floor=heightAt(x,z), h=Math.max(3.4,height-floor), leg=.26+h*.008;
  const start=v(x,floor,z), top=v(x+tilt,floor+h,z);
  for(const [sx,sz] of [[-1,-1],[-1,1],[1,-1],[1,1]]) {
    const foot=v(sx*leg,0,sz*leg);
    bars.span(start.clone().add(foot),top.clone().addScaledVector(foot,.66),.098,.11,frame);
  }
  const rows=Math.floor(h/1.14);
  for(let i=0;i<rows;i++) {
    const a=start.clone().lerp(top,i/rows), b=start.clone().lerp(top,(i+1)/rows);
    const w=leg*lerp(1,.67,i/rows), flip=i%2===0?1:-1;
    for(const s of [-1,1]) {
      bars.span(a.clone().add(v(-w,0,s*w)),a.clone().add(v(w,0,s*w)),.061,.062,iron);
      bars.span(a.clone().add(v(flip*w,0,s*w)),b.clone().add(v(-flip*w,0,s*w)),.049,.052,frame);
      bars.span(a.clone().add(v(s*w,0,-flip*w)),b.clone().add(v(s*w,0,flip*w)),.046,.052,frame);
    }
  }
  bars.add(top.x,top.y-.18,top.z,1.12,.55,1.34,cap);
  bars.add(top.x,top.y+.11,top.z,1.18,.14,1.39,snow);
  for(const s of [-1,1]) tubes.span(top.clone().add(v(0,-.37,s*.27)),
    v(x-10.3,floor+.24,z+s*(12.4+h*.55)),.031,.037,0x737d86);
  return top;
}

function belt(bars,plates,lamps,start,end,width,web,clad=false) {
  const axis=end.clone().sub(start), across=v(axis.z,0,-axis.x).normalize();
  const length=axis.length(), n=Math.max(2,Math.ceil(length/2.85));
  for(const s of [-1,1]) {
    const side=across.clone().multiplyScalar(s*width*.5), high=v(0,web,0);
    const a=start.clone().add(side), b=end.clone().add(side);
    bars.span(a,b,web*.25+.06,.18,iron);
    bars.span(a.clone().add(high),b.clone().add(high),.15,.21,frame);
    for(let i=0;i<n;i++) {
      const u=a.clone().lerp(b,i/n), q=a.clone().lerp(b,(i+1)/n), rise=i%2===0?0:web;
      bars.span(u,u.clone().add(high),.105,.134,frame);
      bars.span(u.clone().add(v(0,rise,0)),q.clone().add(v(0,web-rise,0)),.121,.10,iron);
      if(s===1) {
        bars.span(u,u.clone().addScaledVector(side,-2),.125,.143,iron);
        if (clad) {
          const p=u.clone().lerp(q,.5).addScaledVector(side,-1), angle=Math.atan2(axis.x,axis.z);
          plates.add(p.x,p.y+.065,p.z,width,web*.56,length/n+.017,0x4d5353,0,angle);
          plates.add(p.x,p.y+web*.35,p.z,width*.77,.085,length/n+.018,0x777e7a,0,angle);
        }
      }
      if (lamps && i%7===1) lamps.add(u.x,u.y+web*.81,u.z,.18,.17,.32,i%4?0xe35e4a:0x69efb8);
    }
  }
}

function buildLowerBenchWorks(parent, wheelTemplate) {
  const works = new THREE.Group();
  works.name = 'stage3LowerBenchWorks';
  parent.add(works);
  const rail = new Pieces('box', steel(0xffffff,.32,.72));
  const deck = new Pieces('box', steel(0xffffff,.22,.82));
  const hub = v(-621, yardHeight(-621,-141) + 18.0, -141);
  const wheel = wheelTemplate.clone();
  const scale = .26;
  wheel.name = 'stage3LowerBenchWheel';
  wheel.scale.setScalar(scale);
  wheel.position.copy(hub).addScaledVector(v(...wheelTemplate.userData.center),-scale);
  works.add(wheel);

  const base = v(-681,yardHeight(-681,-127),-127);
  const drive = base.clone().add(v(0,6.2,0));
  deck.add(base.x,base.y + 1.0,base.z,13,3.0,9.5,0x4d5960);
  belt(rail,deck,null,drive,hub,4.9,2.8,true);
  for (const offset of [-3.2,3.2]) {
    const foot = base.clone().add(v(0,0,offset));
    foot.y = yardHeight(foot.x,foot.z) - .4;
    const head = drive.clone().add(v(0,0,offset*.6));
    rail.span(foot,head,.66,.72,0x566875);
    rail.span(foot,head.clone().add(v(4.4,0,-offset)),.43,.47,0x677582);
  }
  for (const [x,z] of [[-758,-174],[-724,-184],[-690,-205]]) {
    for (const offset of [-1.7,1.7]) {
      const groundPoint = i => v(x + i*5.6,0,z + i*.8 + offset);
      for (let i = 0; i < 5; i++) {
        const a = groundPoint(i), b = groundPoint(i + 1);
        a.y = yardHeight(a.x,a.z) + .18;
        b.y = yardHeight(b.x,b.z) + .18;
        rail.span(a,b,.22,.17,0x576776);
      }
    }
  }
  rail.mesh(works).name = 'stage3LowerBenchConveyorAndRails';
  deck.mesh(works).name = 'stage3LowerBenchPlatforms';
}

function ridges(parent,heightAt=yardHeight,surveyOutlines=null,trim=!!surveyOutlines) {
  const rand=random(672545);
  const rock=new Pieces('rock',steel(0xffffff,.075,.94));
  const paint=new THREE.Color(), deep=new THREE.Color(0x313941), frost=new THREE.Color(0xabb5bb);
  const ground=new THREE.MeshStandardMaterial({ roughness:.96, vertexColors:true, side:THREE.DoubleSide });
  ground.onBeforeCompile=(shader)=>{
    shader.vertexShader=shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 orePoint;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\norePoint=position;');
    shader.fragmentShader=shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying vec3 orePoint;\n'+glslNoise)
      .replace('#include <color_fragment>', `#include <color_fragment>
        float fleck=noise3(orePoint*27.7);
        float scale=noise3(orePoint*8.72+7.2);
        float bed=fb(orePoint*2.05+61.4);
        float grains=pow(fleck*.45+scale*.42+bed*.13,1.32);
        float facet=noise3(vec3(orePoint.x*23.4,orePoint.y*48.6,orePoint.z*26.2)+17.3);
        float ice=smoothstep(.65,.92,grains*.7+facet*.30)*.46;
        diffuseColor.rgb=mix(diffuseColor.rgb*(.33+grains*1.06),vec3(.54,.59,.64),ice);`);
  };
  const outlines=surveyOutlines??[
    [-99,143,-123,206,7.7,3.64],[-27,163,-46,249,10.2,5.04],
    [-16,233,-30,291,13.2,7.2],
    [-62,213,-97,280,11.4,6.90],[-30,207,13,258,13.5,6.52],
    [-123.8,104.3,-111.9,119.2,4.5,1.04],[-85.7,107.6,-95.9,101.4,4.25,1.01],
    [-310,-13,-291,41,5.1,3.3],[-291,28,-279,62,4.4,2.54],[-267,65,-255,116,6.8,4.5],
    [-442,71,-353,194,14.6,3.61],[-413,136,-329,236,12.6,4.58],
    [-638,-87,-696,-10,20.8,2.9],[-673,-21,-729,34,17.1,3.61],[-754,-130,-817,-104,14.2,2.05],
    ...quarryPiles.filter(([sx,sz])=>!insideOpening(sx,sz))
  ];
  for(const [sx,sz,ex,ez,width,height] of outlines) {
    const dx=ex-sx,dz=ez-sz,len=Math.hypot(dx,dz), nx=dz/len,nz=-dx/len;
    function point(u,w) {
      const drift=1.20*Math.sin(u*7.3)+1.47*Math.sin(u*18);
      const x=sx+dx*u+nx*(w+drift), z=sz+dz*u+nz*(w+drift);
      const h=height*Math.max(0,1-Math.pow(Math.abs(w)/width,1.47))*smooth(0,.12,u)
        *(1-smooth(.88,1,u))*(.70+.25*fbm(x*.34,z*.26)+.18*Math.sin(u*9));
      const covered=!surveyOutlines?smooth(-36,-24,stage1Frame.side(x,z))
        *(1-smooth(72,114,stage1Frame.along(x,z))):0;
      const protectedGround = Math.max(transferSeatBlend(x,z), quarryOreLaneBlend(x,z));
      const top=heightAt(x,z)+h*(1-covered)*(1-protectedGround)-.04-.31*covered;
      return [x,trim?cutBeltApron(x,z,top):top,z,covered];
    }
    const array=[], color=[], index=[], rows=40, spans=18;
    for(let i=0;i<=rows;i++) for(let j=0;j<=spans;j++) {
      const across=2*j/spans-1;
      const [x,y,z,covered]=point(i/rows,across*width*1.07);
      array.push(x,y,z);
      paint.copy(deep).lerp(frost,lerp(.12+Math.abs(across)*.50+rand()*.17,.97,covered));
      color.push(paint.r,paint.g,paint.b);
      if(i<rows && j<spans) {
        const a=i*(spans+1)+j, b=a+spans+1;
        index.push(a,a+1,b,b,a+1,b+1);
      }
    }
    if(trim) {
      let kept=0;
      for(let i=0;i<index.length;i+=3) {
        openingBox.makeEmpty();
        for(let j=0;j<3;j++) {
          const k=index[i+j]*3;
          openingBox.expandByPoint(v(array[k],array[k+1],array[k+2]));
        }
        if(outsideOpening(openingBox)) for(let j=0;j<3;j++) index[kept++]=index[i+j];
      }
      index.length=kept;
    }
    const g=new THREE.BufferGeometry();
    g.setAttribute('position',new THREE.Float32BufferAttribute(array,3));
    g.setAttribute('color',new THREE.Float32BufferAttribute(color,3));
    g.setIndex(index);
    g.computeVertexNormals();
    const ridge=mesh(parent,g,ground);
    ridge.name='Gravel ridge';
    ridge.frustumCulled=false;
    const count=Math.ceil(len*width*7.87);
    for(let i=0;i<count;i++) {
      const [x,y,z]=point(rand(),(rand()*2-1)*width), s=.022+Math.pow(rand(),2.35)*.252;
      rock.add(x,y+s*.12,z,s*(.93+rand()*.69),s*(.45+rand()*.44),s,
        i%5===0?0xa7b1b8:i%3?0x37414b:0x616d78,rand(),rand()*TAU,rand());
    }
  }
  const rubble=rock.mesh(parent);
  if(trim) trimOpeningInstances(rubble);
}

function loadingBays(plates,bars,tubes,lamps,mastBars,mastLamps) {
  // Stage 1 v13 flat-floor (y=45.0m) macro architecture:
  // 1) Opening left-side industrial depot bay (side = -5.5..-13.5m -> open left third x=0-32% in sharp front-3/4 view, ZERO hero clipping!)
  // 2) High-altitude foreground tall steel lattice crane masts + diagonal guy-wires + green/red beacons (5.00-6.50s)
  const start=transportPoint(leadLane,0,v(0,0,0));
  const { forward: fwdP, right: rightP }=stage1Frame;
  const upP=v(0,1,0);
  const at=(side,h,along)=>start.clone().addScaledVector(fwdP,along).addScaledVector(rightP,side).addScaledVector(upP,h);

  // Opening depot vertical steel gantry ladders: 2 ray-solved sparse ladders on FAR side (side=+4.8m, 3m clear of hero -> Lad1 @x=25% at 0.90s, Lad2 @x=13% at 1.75s, ZERO clipping!)
  for (const [side,z,h,w] of [
    [4.8, -11.5, 14.0, 1.15], [4.8, 18.5, 14.0, 1.15]
  ]) {
    const foot=at(side,-1.5,z);
    for (const s of [-1,1]) {
      const a=foot.clone().addScaledVector(fwdP,s*w*.5);
      const b=a.clone().addScaledVector(upP,h+1.5);
      bars.span(a,b,.12,.14,0x2a3540);
    }
    const rungs=Math.floor(h/0.85);
    for (let r=1;r<=rungs;r++) {
      bars.span(at(side,r*.85,z-w*.5),at(side,r*.85,z+w*.5),.055,.065,0x485664);
    }
    // High far-side bay roof tie-beam strictly over side=+4.8..+12.8m (NEVER crossing over hero lane!)
    bars.span(at(side,9.5,z),at(side+8.0,9.5,z),.18,.22,0x2e3945);
  }

  // High-altitude Stage 1 v16 BOLD full-scale industrial `/` inclined crane booms (ray-solved to EXACT TOP 6.48s trajectories, d=39..52m -> 100% crisp at 6.48s!)
  function trussBoom(footPos, topPos, w0 = .52, w1 = .34, chord = .078, rung = .044, colorChord = 0x5c6770, colorRung = 0x8d99a2, terracottaBand = false) {
    const dir = topPos.clone().sub(footPos);
    const len = dir.length();
    const axis = dir.clone().normalize();
    const refUp = Math.abs(axis.y) > .94 ? v(1, 0, 0) : v(0, 1, 0);
    const s1 = refUp.clone().cross(axis).normalize();
    const s2 = axis.clone().cross(s1).normalize();
    const offs = [[-1,-1],[1,-1],[1,1],[-1,1]];
    const cornerAt = (u, cx, cz) => {
      const rw = w0 + (w1 - w0) * u;
      return footPos.clone().lerp(topPos, u).addScaledVector(s1, cx * rw).addScaledVector(s2, cz * rw);
    };
    for (const [cx, cz] of offs) {
      mastBars.span(cornerAt(0, cx, cz), cornerAt(1, cx, cz), chord, chord * 1.05, colorChord);
    }
    const steps = Math.max(4, Math.floor(len / 1.15));
    for (let i = 0; i < steps; i++) {
      const u0 = i / steps, u1 = (i + 1) / steps;
      const rc = (terracottaBand && i % 2 === 0) ? 0xb86642 : colorRung;
      for (let f = 0; f < 4; f++) {
        const [ax, az] = offs[f], [bx, bz] = offs[(f + 1) % 4];
        mastBars.span(cornerAt(u0, ax, az), cornerAt(u0, bx, bz), rung, rung * 1.05, rc);
        mastBars.span(cornerAt(u0, ax, az), cornerAt(u1, bx, bz), rung * .88, rung * .92, terracottaBand ? 0xc27852 : colorChord);
      }
    }
    if (terracottaBand) {
      // Bold lower-left terracotta-orange striped warning boom chord matching TOP 5.50-6.48s!
      mastBars.span(footPos.clone().lerp(topPos, .04), footPos.clone().lerp(topPos, .94), .42, .22, 0xb2603d);
      mastBars.span(footPos.clone().lerp(topPos, .08).addScaledVector(s1, .28), footPos.clone().lerp(topPos, .90).addScaledVector(s1, .28), .14, .12, 0xd4d9dc);
    }
  }
  // Mast 1 (Far-left A-frame + terracotta warning boom): (-2%,96%) -> apex(12%,62%) -> (24%,-4%) + A-leg (19%,102%)
  const m1Foot = v(-61.490, STAGE1_FLAT_Y - .5, 85.703);
  const m1Apex = v(-55.713, STAGE1_FLAT_Y + 11.5, 98.651);
  const m1Top  = v(-49.331, STAGE1_FLAT_Y + 26.5, 106.622);
  const m1Leg  = v(-56.418, STAGE1_FLAT_Y - .5, 101.380);
  trussBoom(m1Foot, m1Apex, .42, .32, .058, .036, 0x865d48, 0xc47e5a, true);
  trussBoom(m1Apex, m1Top,  .34, .24, .052, .032, 0x76838e, 0xb0bcc6, false);
  trussBoom(m1Leg,  m1Apex, .30, .24, .048, .028, 0x7e8b96, 0xa8b4be, false);
  mastLamps.add(m1Apex.x - .22, m1Apex.y, m1Apex.z, .26, .26, .26, 0x4cf08c);

  // Mast 2 (Mid-left inclined `/` lattice boom cutting across L1): (14%,102%) -> (37%,-4%)
  const m2Foot = v(-57.911, STAGE1_FLAT_Y - .5, 98.219);
  const m2Top  = v(-48.169, STAGE1_FLAT_Y + 27.0, 114.201);
  trussBoom(m2Foot, m2Top, .36, .24, .052, .030, 0x74818c, 0xaebac4, false);
  mastLamps.add(-53.52, STAGE1_FLAT_Y + 13.5, 106.56, .26, .26, .26, 0xff3b2c);

  // Mast 3 (Center inclined `/` lattice boom right past Hero + vertical steel ladder column beside it): (45%,102%)->(63%,-4%) & (52%,102%)->(56%,-4%)
  const m3Foot = v(-48.70, STAGE1_FLAT_Y - .5, 117.51);
  const m3Top  = v(-42.695, STAGE1_FLAT_Y + 27.0, 125.795);
  trussBoom(m3Foot, m3Top, .38, .25, .056, .032, 0x6c7984, 0xa8b4be, false);
  mastLamps.add(-45.84, STAGE1_FLAT_Y + 14.5, 121.44, .26, .26, .26, 0xff4532);
  const m3LadFoot = v(-46.51, STAGE1_FLAT_Y - .5, 121.74);
  const m3LadTop  = v(-42.128, STAGE1_FLAT_Y + 26.5, 121.877);
  trussBoom(m3LadFoot, m3LadTop, .34, .28, .046, .032, 0x64717c, 0x9aa6b0, false);

}

export function buildStage1TowerCrane(parent,heightAt) {
  const x=-61.56, z=82.90, floor=heightAt(x,z);
  const crane=new THREE.Group();
  crane.name='stage1TowerCrane';
  crane.frustumCulled=false;
  crane.visible=true;
  crane.position.set(x,floor,z);
  parent.add(crane);

  const foundation=new THREE.Group();
  foundation.name='stage1TowerCraneFoundation';
  const mast=new THREE.Group();
  mast.name='stage1TowerCraneMast';
  const head=new THREE.Group();
  head.name='stage1TowerCraneYellowHead';
  const boom=new THREE.Group();
  boom.name='stage1TowerCraneUpperStayBoom';
  head.position.y=.52;
  boom.position.y=.52;
  crane.add(foundation,mast,head,boom);

  const footOffsets=[[-1,-1],[-1,1],[1,1],[1,-1]].map(([sx,sz])=>({
    x:sx*1.65,z:sz*1.65,ground:heightAt(x+sx*1.65,z+sz*1.65)-floor
  }));
  const foundationSteel=new Pieces('box',steel(0xffffff,.43,.72));
  const foundationConcrete=new Pieces('box',steel(0xffffff,.08,.92));
  const foundationAnchors=new Pieces('box',steel(0xffffff,.50,.60));
  for(const foot of footOffsets) {
    foundationConcrete.add(foot.x,foot.ground-1.28,foot.z,2.86,3.10,2.86,0x646a6d);
    foundationSteel.add(foot.x,foot.ground+.30,foot.z,2.48,.40,2.48,0x4c555b);
    foundationSteel.add(foot.x,foot.ground+.57,foot.z,1.70,.18,1.70,0x879198);
    foundationAnchors.span(v(foot.x,foot.ground+.67,foot.z),v(foot.x,2.15,foot.z),.28,.28,0x525c61);
  }
  const baseCorners=[[-1.65,-1.65],[1.65,-1.65],[1.65,1.65],[-1.65,1.65]];
  for(let i=0;i<baseCorners.length;i++) {
    const a=baseCorners[i],b=baseCorners[(i+1)%baseCorners.length];
    foundationSteel.span(v(a[0],2.15,a[1]),v(b[0],2.15,b[1]),.28,.28,0x4e575d);
    foundationSteel.span(v(a[0],2.45,a[1]),v(b[0],2.45,b[1]),.12,.14,0x99a2a6);
  }
  foundationSteel.mesh(foundation).name='stage1TowerCraneFoundationSteelwork';
  foundationConcrete.mesh(foundation).name='stage1TowerCraneEmbeddedFootings';

  const mastChords=new Pieces('box',steel(0xffffff,.50,.61));
  const mastBracing=new Pieces('box',steel(0xffffff,.49,.62));
  const mastGirts=new Pieces('box',steel(0xffffff,.46,.64));
  const mastTop=24.8, mastBottom=2.45, bayHeight=2.05;
  const corners=[[-.35,-.35],[.35,-.35],[.35,.35],[-.35,.35]];
  for(let i=0;i<corners.length;i++) {
    const [cx,cz]=corners[i],foot=footOffsets[i];
    mastChords.span(v(cx,mastBottom,cz),v(cx,mastTop,cz),.105,.12,0x535d63);
    foundationAnchors.span(v(foot.x,foot.ground+.67,foot.z),v(cx,mastBottom,cz),.21,.23,0x58636a);
  }
  foundationAnchors.mesh(foundation).name='stage1TowerCraneFoundationAnchors';
  const levels=[mastBottom];
  for(let y=mastBottom+bayHeight;y<mastTop;y+=bayHeight) levels.push(y);
  levels.push(mastTop);
  for(let level=0;level<levels.length;level++) {
    const y=levels[level];
    for(let i=0;i<corners.length;i++) {
      const a=corners[i],b=corners[(i+1)%corners.length];
      mastGirts.span(v(a[0],y,a[1]),v(b[0],y,b[1]),.13,.15,0x758087);
      if(level===0||level===levels.length-1||level%2===0) {
        mastGirts.span(v(a[0]*.78,y,a[1]*.78),v(b[0]*.78,y,b[1]*.78),.075,.08,0xb2bbc0);
      }
      if(level<levels.length-1) {
        const nextY=levels[level+1],flip=(level+i)%2===0;
        mastBracing.span(v(a[0],y,a[1]),v(flip?b[0]:a[0],nextY,flip?b[1]:a[1]),.085,.09,0x8b959a);
        if(!flip) mastBracing.span(v(a[0],nextY,a[1]),v(b[0],y,b[1]),.085,.09,0x68747a);
      }
    }
  }
  const connectorPosts=new Pieces('box',steel(0xffffff,.48,.62));
  const connectorPlates=new Pieces('box',steel(0xffffff,.43,.70));
  for(const [cx,cz] of corners) {
    connectorPosts.span(v(cx,mastTop,cz),v(cx,mastTop+.52,cz),.15,.16,0x667178);
    connectorPlates.add(cx,mastTop+.27,cz,.27,.10,.27,0x9aa3a5);
  }
  connectorPosts.mesh(mast).name='stage1TowerCraneHeadConnectorPosts';
  connectorPlates.mesh(mast).name='stage1TowerCraneHeadConnectorPlates';
  mastChords.mesh(mast).name='stage1TowerCraneFourChords';
  mastBracing.mesh(mast).name='stage1TowerCraneLatticeBracing';
  mastGirts.mesh(mast).name='stage1TowerCraneMastGirts';

  const headFrame=new Pieces('box',steel(0xffffff,.48,.63));
  const yellowHousing=new Pieces('box',steel(0xffffff,.34,.70));
  const headDetails=new Pieces('box',steel(0xffffff,.48,.62));
  const headSupports=new Pieces('box',steel(0xffffff,.47,.64));
  const serviceLights=new Pieces('box',emissive(0xffce72,4.2));
  for(const [a,b] of [[corners[0],corners[1]],[corners[1],corners[2]],
    [corners[2],corners[3]],[corners[3],corners[0]]]) {
    headFrame.span(v(a[0],24.8,a[1]),v(b[0],24.8,b[1]),.24,.26,0x535d63);
  }
  headFrame.add(0,25.08,0,.76,.24,.78,0x596267);
  yellowHousing.add(0,26.45,0,.90,.84,.96,0xc99c22);
  yellowHousing.add(0,26.93,0,.76,.12,.84,0x3d4447);
  yellowHousing.add(0,26.40,.40,.68,.50,.16,0xb78b1d);
  yellowHousing.add(0,26.40,-.40,.68,.50,.16,0xa9821b);
  headDetails.add(0,25.95,.49,.84,.08,.10,0x343b3f);
  headDetails.add(0,25.95,-.49,.84,.08,.10,0x343b3f);
  headDetails.add(-.40,26.42,0,.08,.54,.76,0x454d50);
  headDetails.add(.40,26.42,0,.08,.54,.76,0x454d50);
  headDetails.add(-.20,26.48,.488,.20,.22,.02,0x252f34);
  headDetails.add(.20,26.48,.488,.20,.22,.02,0x252f34);
  for(const sx of [-.30,.30]) for(const sz of [-.32,.32]) {
    headSupports.add(sx,25.61,sz,.16,.86,.16,0x566167);
    headSupports.add(sx,26.03,sz,.25,.10,.25,0xa0a8a9);
  }
  serviceLights.add(-.27,26.16,.49,.08,.07,.025,0xffce72);
  serviceLights.add(.27,26.16,.49,.08,.07,.025,0xffce72);
  headFrame.mesh(head).name='stage1TowerCraneHeadDeck';
  yellowHousing.mesh(head).name='stage1TowerCraneYellowMachinery';
  headDetails.mesh(head).name='stage1TowerCraneHeadDetails';
  headSupports.mesh(head).name='stage1TowerCraneHeadSupportPack';
  serviceLights.mesh(head).name='stage1TowerCraneHeadWorkLights';

  const boomChords=new Pieces('box',steel(0xffffff,.51,.60));
  const boomBracing=new Pieces('box',steel(0xffffff,.49,.62));
  const boomFrames=new Pieces('box',steel(0xffffff,.47,.64));
  const boomStays=new Pieces('cylinder',steel(0xffffff,.54,.55));
  const boomStart=v(-.45,26.4,-.15), boomEnd=v(5.3,36.3,1.55);
  const axis=boomEnd.clone().sub(boomStart).normalize();
  const ref=Math.abs(axis.y)>.94?v(1,0,0):v(0,1,0);
  const sideA=ref.clone().cross(axis).normalize(),sideB=axis.clone().cross(sideA).normalize();
  const boomCorners=[[-1,-1],[1,-1],[1,1],[-1,1]];
  const along=(u,cx,cz)=>boomStart.clone().lerp(boomEnd,u)
    .addScaledVector(sideA,cx*(.60-.24*u)).addScaledVector(sideB,cz*(.60-.24*u));
  for(const [sx,sz] of boomCorners) boomChords.span(along(0,sx,sz),along(1,sx,sz),.16,.18,0x555f64);
  const boomSteps=12;
  for(let i=0;i<=boomSteps;i++) {
    const u=i/boomSteps;
    for(let face=0;face<4;face++) {
      const a=boomCorners[face],b=boomCorners[(face+1)%4];
      boomFrames.span(along(u,a[0],a[1]),along(u,b[0],b[1]),.095,.10,0x7d878b);
      if(i<boomSteps) {
        const next=(i+1)/boomSteps;
        boomBracing.span(along(u,a[0],a[1]),along(next,b[0],b[1]),.062,.066,0x9ba4a6);
      }
    }
  }
  for(const side of [-.35,.35]) {
    boomStays.span(v(-.08,26.32,side),along(1,0,side),.045,.045,0x4b555b);
    boomStays.span(v(-.08,26.32,side),along(.56,0,side),.045,.045,0x78848a);
  }
  boomChords.mesh(boom).name='stage1TowerCraneBoomChords';
  boomBracing.mesh(boom).name='stage1TowerCraneBoomBracing';
  boomFrames.mesh(boom).name='stage1TowerCraneBoomFrames';
  boomStays.mesh(boom).name='stage1TowerCraneStayCables';
  return crane;
}

function buildShoulderCabins(parent) {
  const pair=new THREE.Group();
  pair.name='stage1QuarryCabins';
  pair.frustumCulled=false;
  const { along, side, length, width, height, gap, yaw }=shoulderCabins;
  pair.position.copy(stage1Frame.point(along,side));
  pair.position.y=yardHeight(pair.position.x,pair.position.z);
  pair.quaternion.copy(stage1Frame.quaternion);
  pair.rotateY(THREE.MathUtils.degToRad(yaw));
  parent.add(pair);

  const panels=new Pieces('box',steel(0xffffff,.16,.70));
  for(const z of [-(width+gap)/2,(width+gap)/2]) {
    const p=v(0,0,z).applyQuaternion(pair.quaternion).add(pair.position);
    const base=yardHeight(p.x,p.z)-pair.position.y;
    panels.add(0,base+.12,z,length-.35,.42,width-.26,0x434d58);
    panels.add(0,base+height*.49+.12,z,length,height*.85,width,0xd6dfe6);
    panels.add(0,base+height-.24,z,length-.32,.21,width-.26,0x708090);
    for(const sign of [-1,1]) {
      panels.add(0,base+height-.125,z+sign*(width*.5-.14),length,.25,.28,0xe6ecf0);
      panels.add(sign*(length*.5-.15),base+height-.125,z,.30,.25,width-.48,0xe1e9ee);
      panels.add(sign*(length*.5-.05),base+1.87,z,.14,2.99,2.38,0xc4cfd8);
      for(const x of [-4.39,-3.15,-1.58,0,1.58,3.15,4.39]) {
        panels.add(x,base+1.87,z+sign*(width*.5-.045),.13,3.30,.11,0xe0e8ed);
      }
    }
    panels.add(-1.35,base+height-.15,z,1.61,.09,2.51,0x5b6670);
    for(let i=0;i<6;i++) panels.add(-1.95+i*.23,base+height-.085,z,.07,.07,2.14,0x8895a0);
  }
  panels.mesh(pair);
}

function buildShoulderRim(parent) {
  const rim=new THREE.Group();
  rim.name='stage1QuarryRim';
  rim.frustumCulled=false;
  parent.add(rim);
  const profiles=[
    [-4,-44,17,-42,5.5,1.15],
    [13,-45,48,-41,5.9,1.36]
  ];
  const worldProfiles=profiles.map(([start,inner,end,outer,width,rise])=>{
    const a=stage1Frame.point(start,inner),b=stage1Frame.point(end,outer);
    return [a.x,a.z,b.x,b.z,width,rise];
  });
  ridges(rim,yardHeight,worldProfiles,false);
}

function transportWork(plates,bars,tubes,lamps,greenGroup) {
  // Legacy low-altitude (H=8m) approachRails/toolCage removed from Stage 1 v13 high-altitude (H=20-38m) quarry floor;
  // replaced cleanly by full-height 34-40m grounded lattice masts in loadingBays()!
  void plates; void bars; void tubes; void lamps; void greenGroup;
}

function processing(plates,bars,tubes,lamps,heightAt=yardHeight) {
  // Relocated/kept only Stage 2+ processing plants (x < -68 or z > 155) so 6.00-6.50s right quarry plain stays open like TOP!
  for(const [x,z,h,s] of [[-72.2,167.4,4.75,.81],[-110.8,181.7,6.6,1.4]]) {
    const y=heightAt(x,z);
    plates.add(x,y+.62,z,7.7*s,1.32,9.74*s,0x49504d);
    plates.add(x,y+h*.43,z,5.4*s,h*.73,7.4*s,0x5a5b4e,0,.14,.02);
    for(const side of [-1,1]) {
      const xx=x+side*s*1.72;
      tubes.add(xx,y+h*.89,z-s*1.3,2.3*s,h*.61,2.3*s,0x63675e);
      tubes.add(xx,y+h*1.20,z-s*1.3,2.51*s,.47,2.51*s,0x6d766d);
      tubes.span(v(xx,y+h*.95,z),v(x+side*s*2.33,y+h*.72,z+s*3.6),.33,.30,0x798385);
    }
    for(let k=0;k<8;k++) bars.add(x+(k-3.5)*s*.65,y+h*.60,z+3.73*s,.16,.31,1.26,0x7b7565);
    lamps.add(x+1.7*s,y+h*.70,z+3.83*s,.41,.25,.106,0xf78757);
  }
  const end=v(-61.9,13.9,112.5), hinge=v(-82.7,17.5,137.2), foot=v(-119.4,9.5,150.4);
  belt(bars,plates,lamps,end,hinge,4.73,1.92,true);
  belt(bars,plates,lamps,hinge,foot,5.6,2.30);
  tubes.add(hinge.x,hinge.y+1.75,hinge.z,2.19,4.90,2.19,0x566060,0,0,Math.PI/2);
  lamps.add(hinge.x-1.62,hinge.y+.56,hinge.z-.88,.42,.29,.35,0xff4737);
  const x=-132.3,z=201.7,y=heightAt(x,z);
  for(const side of [-1,1]) {
    const zz=z+side*4.72;
    plates.add(x,y+2.26,zz,29.8,3.45,3.62,0x343c44,0,-.056);
    for(let k=0;k<28;k++) bars.add(x-14.1+k*1.04,y+1.9,zz+side*1.67,.29,2.61,.18,0x5d6666,0,-.056);
    tubes.span(v(x-9,y+5,zz),v(x+5.4,21.2,zz-1.67),.48,.58,0x545e64);
    for(const q of [zz-2.25,zz+2.24]) {
      bars.span(v(x+5.6,y+4.2,q),v(x+5.6,24.3,q),.44,.49,0x465259);
      bars.span(v(x-6.15,y+4.25,q),v(x+5.6,24.3,q),.36,.43,0x5e6665);
    }
  }
  plates.add(x-2.3,y+7.36,z,24.1,6.4,9.74,0x454f59,0,-.069,.027);
  plates.add(x-8.6,y+11.82,z+1.1,14.3,3.81,10.2,0x52585b,0,-.073,.04);
  plates.add(x-14.4,y+13.04,z+2.1,6.61,7.2,8.48,0x626d76,0,-.12,.12);
  plates.add(x+6.83,y+14.7,z,8.84,5.7,8.74,0x48545d);
  for(let i=0;i<12;i++) {
    const xx=x+(i-5.2)*2.31, yy=y+10.11+(i%3)*.77;
    bars.add(xx,yy,z-4.99,.61,2.51,.23,0x69747b,0,-.06,.12);
    lamps.add(xx-.12,yy-.15,z-5.23,.36,.16,.06,i%4?0xe3d37a:0xff9250);
  }
  for(let k=0;k<5;k++) {
    const xx=x-16.4-k*3.92, yy=13.7+k*.79;
    plates.add(xx,yy,z-.4,4.15,4.1,9.1,0x687581,0,-.05,.22);
    bars.add(xx,yy+2.15,z-.69,3.98,.33,8.5,0x9aa6ad,0,-.05,.22);
  }
  belt(bars,plates,lamps,v(-121.5,11.7,193),v(-91.14,18.95,151),3.5,1.91);
}

function stockpileTransfer(plates,bars,tubes,lamps,heightAt=yardHeight) {
  const mark = Object.fromEntries(Object.entries(transferMarks).map(([name,point])=>[name,v(...point)]));
  const down = (point,distance)=>point.clone().add(v(0,-distance,0));
  // Keep Stage 2+ stockpile belts only past x < -85 (removed legacy low-altitude beltFar crossing Stage 1 6.0-6.5s foreground!)
  const runs = [
    [mark.beltTransfer,mark.beltPivot,.62,.265,false,1.0],
    [mark.beltPivot,mark.nearDischarge,.90,.33,true,.94]
  ];
  for (const [a,b,width,web,cladding,lip] of runs) {
    belt(bars,plates,null,down(a,web*lip),down(b,web*lip),width,web,cladding);
    const normal = v(b.z-a.z,0,a.x-b.x).normalize();
    for (const s of [-1,1]) {
      const edge = normal.clone().multiplyScalar(s*width*.48);
      tubes.span(a.clone().add(edge),b.clone().add(edge),.126,.144,0xb5bec3);
    }
  }
  for (const p of [mark.beltTransfer,mark.beltPivot,mark.nearDischarge]) {
    mast(bars,tubes,p.x,p.z,p.y-.43,0x5c5f59);
  }
  const pivot=mark.beltPivot;
  plates.add(pivot.x,pivot.y-.305,pivot.z,1.28,.63,.88,0x575a59,0,-.11);
  lamps.add(pivot.x-.27,pivot.y-.22,pivot.z+.26,.48,.107,.23,0x9e7056);
  const stop=v(...transferLights.stop), green=v(...transferLights.green), amber=v(...transferLights.amber);
  const signal=green.clone().lerp(amber,.5);
  const bracket=mark.beltPivot.clone().lerp(mark.nearDischarge,.20);
  bars.span(down(bracket,.46),signal,.16,.18,0x576266);
  bars.span(down(mark.beltTransfer,.32),stop,.18,.20,0x52606a);
  plates.add(signal.x,signal.y-.11,signal.z,.76,.44,1.16,0x51554e,0,-.62);
  plates.add(stop.x,stop.y-.06,stop.z,.28,.34,.63,0x55564f,0,-.28);
  lamps.add(green.x,green.y,green.z,.19,.113,.24,0x52edab);
  lamps.add(amber.x-.10,amber.y,amber.z,.20,.143,.25,0xf1a05e);
  lamps.add(stop.x,stop.y,stop.z,.123,.112,.29,0xf45548);
  for(const pair of transferLights.reflectors) {
    const [a,b]=pair.map(point=>v(...point));
    const p=a.clone().lerp(b,.5), yaw=Math.atan2(a.z-b.z,b.x-a.x);
    const bottom=v(p.x,heightAt(p.x,p.z)+.11,p.z);
    plates.add(p.x,p.y-.21,p.z,1.04,.57,.44,0x676354,0,yaw);
    plates.add(p.x,p.y+.08,p.z,1.11,.105,.50,0x76766c,0,yaw);
    bars.span(bottom,down(p,.34),.13,.16,0x596166);
    for(const q of [a,b]) {
      plates.add(q.x,q.y,q.z,.21,.20,.18,0x6c6758,0,yaw);
      lamps.add(q.x-.08,q.y,q.z,.088,.084,.14,0xe96455,0,yaw);
    }
  }

  const a=mark.inclineTop,b=mark.inclinePlate,c=mark.inclineFoot;
  const railWidth=v(-.23,.13,.61);
  for (const side of [-1,1]) {
    const offset=railWidth.clone().multiplyScalar(side);
    tubes.span(a.clone().add(offset),b.clone().add(offset),.216,.245,0xa5afb6);
    tubes.span(b.clone().add(offset),c.clone().add(offset),.24,.27,0xb8c2c7);
  }
  const panelForward=c.clone().sub(a).normalize();
  for(const [clip,length,color] of [[b,3.15,0xc4af58],[b.clone().addScaledVector(panelForward,-4.2),2.28,0x987a53],
      [b.clone().addScaledVector(panelForward,1.54),.79,0xcad1c9]]) {
    bars.span(clip.clone().addScaledVector(panelForward,-length/2),clip.clone().addScaledVector(panelForward,length/2),
      1.51,.27,color);
  }
  for (const point of [a,b]) {
    const foot=down(point,point.y-heightAt(point.x,point.z));
    bars.span(foot,point,.25,.31,0x6c7376);
    bars.span(foot.clone().add(v(.67,0,-1.83)),point,.16,.19,0x778186);
  }
}

function buildShoulderRamp(parent) {
  const group=new THREE.Group();
  group.name='stage1QuarryRamp';
  group.frustumCulled=false;
  parent.add(group);
  const bars=new Pieces('box',steel(0xffffff,.44,.65));
  const plates=new Pieces('box',steel(0xffffff,.36,.69));
  const lamps=new Pieces('box',emissive(0xffffff,3.0));
  const crest=v(-54.4,52.80,103.0), landing=v(-73.1,50.0,116.3);
  const foot=v(...transferMarks.inclineFoot);
  const depth=1.16, width=1.52;
  const bottom=p=>p.clone().add(v(0,-depth,0));
  belt(bars,plates,null,bottom(crest),bottom(landing),width,depth,true);
  belt(bars,plates,null,bottom(landing),bottom(foot),width,.86,false);

  const direction=landing.clone().sub(crest).normalize();
  const cross=v(direction.z,0,-direction.x).normalize();
  for(const u of [.02,.40,.80,1]) {
    const p=crest.clone().lerp(landing,u);
    for(const s of [-1,1]) {
      const rail=p.clone().addScaledVector(cross,s*width*.48);
      const foot=rail.clone().addScaledVector(cross,s*.57);
      foot.y=yardHeight(foot.x,foot.z)-.12;
      if(foot.y<rail.y-.40) bars.span(foot,rail,.20,.22,0x515b65);
    }
  }
  bars.add(crest.x,crest.y+.23,crest.z,.77,.52,.70,0x535a61);
  lamps.add(crest.x,crest.y+.54,crest.z,.45,.21,.48,0xfc4737);
  for(const batch of [bars,plates,lamps]) batch.mesh(group);
  const beacon=new THREE.Sprite(new THREE.SpriteMaterial({map:softPatchTexture(),color:0xff432f,
    opacity:.55,depthWrite:false,transparent:true,blending:THREE.AdditiveBlending}));
  beacon.name='Shoulder ramp beacon';
  beacon.position.copy(crest).add(v(0,.54,0));
  beacon.scale.set(.98,.68,1);
  beacon.frustumCulled=false;
  group.add(beacon);
}

function buildFarBelt(parent) {
  const group=new THREE.Group();
  group.name='beltFar';
  parent.add(group);
  const bars=new Pieces('box',steel(0xffffff,.49,.60));
  const plates=new Pieces('box',steel(0xffffff,.40,.69));
  const tubes=new Pieces('cylinder',steel(0xffffff,.50,.56));
  const start=v(...transferMarks.beltFar),end=v(...transferMarks.beltTransfer);
  start.lerp(end,(-68.6-start.x)/(end.x-start.x));
  const width=.62,web=.265;
  belt(bars,plates,null,start.clone().add(v(0,-web,0)),end.clone().add(v(0,-web,0)),width,web,true);
  for(const u of [.12,.50,.88]) {
    const point=start.clone().lerp(end,u);
    const foot=v(point.x,yardHeight(point.x,point.z)+.18,point.z);
    bars.span(foot,point.clone().add(v(0,-.23,0)),.18,.20,0x59636a);
    for(const side of [-1,1]) {
      const brace=foot.clone().add(v(side*.48,0,side*.19));
      bars.span(brace,point.clone().add(v(side*.26,-.23,0)),.09,.10,0x737d80);
    }
  }
  tubes.span(start.clone().add(v(0,.04,-width*.5)),end.clone().add(v(0,.04,-width*.5)),.09,.10,0x899397);
  tubes.span(start.clone().add(v(0,.04,width*.5)),end.clone().add(v(0,.04,width*.5)),.09,.10,0x899397);
  for(const part of [bars,plates,tubes]) part.mesh(group);
  return group;
}

function buildQuarryMasts(parent) {
  const group=new THREE.Group();
  group.name='quarryMasts';
  parent.add(group);
  const bars=new Pieces('box',steel(0xffffff,.49,.60));
  const tubes=new Pieces('cylinder',steel(0xffffff,.50,.56));
  const ends=quarryMasts.map(([x,y,z,color])=>insideOpening(x+.6,z-.6)
    ? null : mast(bars,tubes,x,z,y,color));
  // Keep the two poles beside the near conveyor disconnected across the pullout.
  for(const [i,j] of [[1,3],[3,7],[4,5],[4,8],[5,6],[5,9],[6,7],[6,10],
    [7,13],[8,11],[9,10],[9,12],[12,13],[12,14],[13,17],[14,15],[14,16]]) {
    const a=ends[i-1],b=ends[j-1];
    if(!a||!b) continue;
    const span=a.distanceTo(b);
    const low=a.clone().lerp(b,.5).add(v(0,-Math.min(4.2,span*.033),0));
    for(const offset of [0,.30]) {
      const shift=v(0,offset,offset*.67);
      const cable=new THREE.QuadraticBezierCurve3(a.clone().add(shift),low.clone().add(shift),b.clone().add(shift)).getPoints(11);
      for(let k=1;k<cable.length;k++) tubes.span(cable[k-1],cable[k],.049,.053,0x74818a);
    }
  }
  trimOpeningInstances(bars.mesh(group));
  trimOpeningInstances(tubes.mesh(group));
  return group;
}

function buildOpenPitBackdrop(parent) {
  const group=new THREE.Group();
  group.name='buildOpenPitBackdrop';
  parent.add(group);

  const forward=v(.88,0,.475).normalize();
  const tangent=v(-forward.z,0,forward.x);
  const sideSegments=168,benchCount=14,benchSamples=12;
  const slopeRows=benchCount*benchSamples;
  const positions=[],indexes=[];
  for(let i=0;i<=sideSegments;i++) {
    const side=lerp(-775,1810,i/sideSegments);
    const arc=13*Math.sin((side+190)/690)+.0000035*(side-410)**2;
    const saddle=Math.exp(-(((side-105)/193)**2));
    // The west wall bends away from the opening haul road into the distant bench.
    const westSetback=90*(1-smooth(-530,-350,side));
    const toe=forward.clone().multiplyScalar(180+arc-15*saddle+westSetback).addScaledVector(tangent,side);
    const floor=Math.min(43,yardHeight(toe.x,toe.z)-3);
    const crest=691+24*fbm(side*.006,17.4)+18*saddle;
    for(let row=0;row<=slopeRows;row++) {
      const up=row/slopeRows;
      const phase=(row%benchSamples)/benchSamples;
      const bench=(Math.floor(row/benchSamples)+.42*phase+.58*smooth(.23,.76,phase))/benchCount;
      const undulation=(fbm(side*.011,up*9.2)-.5)*21*smooth(0,.12,up);
      const height=lerp(floor,crest,bench)+undulation;
      const run=up*(468+42*saddle)+smooth(0,.25,up)*4*Math.sin(side*.018+up*6.7);
      positions.push(toe.x+forward.x*run,height,toe.z+forward.z*run);
      if(i<sideSegments&&row<slopeRows) {
        const a=i*(slopeRows+1)+row,b=a+slopeRows+1;
        indexes.push(a,b,a+1,b,b+1,a+1);
      }
    }
  }
  const geometry=new THREE.BufferGeometry();
  geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  geometry.setIndex(indexes);
  geometry.computeVertexNormals();

  const material=new THREE.MeshStandardMaterial({roughness:.97,metalness:.005});
  material.onBeforeCompile=shader=>{
    shader.vertexShader=shader.vertexShader
      .replace('#include <common>','#include <common>\nvarying vec3 pitPoint; varying float pitSlope;')
      .replace('#include <begin_vertex>','#include <begin_vertex>\npitPoint=position; pitSlope=1.0-normal.y;');
    shader.fragmentShader=shader.fragmentShader
      .replace('#include <common>','#include <common>\nvarying vec3 pitPoint; varying float pitSlope;\n'+glslNoise)
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 p=pitPoint;
        float drift=fb(vec3(p.x*.018, p.y*.006, p.z*.018));
        float grains=noise3(p*.73+17.4);
        vec3 frost=mix(vec3(.72,.77,.82),vec3(.83,.85,.86),drift*.72+grains*.28);
        float seam=(p.y + 5.2*drift + 1.5*sin(p.z*.033+p.x*.019))/8.2;
        float band=1.0-smoothstep(.034,.105,abs(fract(seam)-.5));
        float steep=smoothstep(.48,.69,pitSlope);
        vec3 slate=mix(vec3(.34,.37,.40),vec3(.40,.42,.44),drift);
        diffuseColor.rgb=mix(frost,slate,band*steep*.81);`)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        totalEmissiveRadiance += diffuseColor.rgb*.20;`);
  };
  const surface=mesh(group,geometry,material);
  surface.name='openPitSnowTerraces';
  surface.castShadow=false;
  surface.frustumCulled=false;

  return buildPitRim(group);
}

function buildPitRim(parent) {
  // The crest follows the existing quarry bank and enters from below the retreating camera.
  const crest=new THREE.CatmullRomCurve3([
    [-629.8,-147.9],[-624.7,-112.9],[-640.5,-97.8],[-651.2,-93.0],[-661.9,-85.6],
    [-670.5,-80.5],[-676.2,-72.2],[-695.0,-45.7],[-701.9,-8.6],[-723.8,13.9],
    [-766.3,55.5],[-813.0,97.0]
  ].map(([x,z])=>v(x,0,z)));
  const apronDirection=v(-.88,0,-.47).normalize();

  const rimPositions=[],rimColors=[],rimIndexes=[];
  const rimColumns=128,rimRows=28;
  const rimColor=new THREE.Color();
  const rockBase=new THREE.Color(0x46515b),rockLight=new THREE.Color(0x89969e);
  const snowBase=new THREE.Color(0xbac7ce),snowLight=new THREE.Color(0xe7ebed);
  const frost=new THREE.Color();
  for(let i=0;i<=rimColumns;i++) {
    const across=i/rimColumns;
    const crown=crest.getPointAt(across);
    const endBlend=smooth(0,.08,across)*(1-smooth(.90,1,across));
    for(let j=0;j<=rimRows;j++) {
      const down=j/rimRows;
      const offset=lerp(-4,lerp(18,38,across),down);
      const point=crown.clone().addScaledVector(apronDirection,offset);
      const fracture=fbm(point.x*.11,point.z*.14);
      const taper=endBlend*smooth(0,.13,down)*(1-smooth(.67,1,down));
      point.y=yardHeight(point.x,point.z)+taper*(3.45-.65*down+.7*fracture)-.60;
      rimPositions.push(point.x,point.y,point.z);

      const snowCap=1-smooth(.12,.33,down);
      const drifts=smooth(.34,.70,fracture+.13*Math.sin(across*46-down*19));
      const snowBank=Math.max(snowCap,smooth(.62,1,down),1-endBlend,drifts*.87);
      const fleck=fbm(point.x*1.47,point.z*1.79);
      frost.copy(snowBase).lerp(snowLight,fleck);
      rimColor.copy(rockBase).lerp(rockLight,fleck).lerp(frost,snowBank);
      rimColors.push(rimColor.r,rimColor.g,rimColor.b);
    }
  }
  const stride=rimRows+1;
  for(let i=0;i<rimColumns;i++) for(let j=0;j<rimRows;j++) {
    const a=i*stride+j,b=a+stride,c=a+1,d=b+1;
    rimIndexes.push(a,b,c,b,d,c);
  }
  const rimGeometry=new THREE.BufferGeometry();
  rimGeometry.setAttribute('position',new THREE.Float32BufferAttribute(rimPositions,3));
  rimGeometry.setAttribute('color',new THREE.Float32BufferAttribute(rimColors,3));
  rimGeometry.setIndex(rimIndexes);
  rimGeometry.computeVertexNormals();
  const rimMaterial=new THREE.MeshStandardMaterial({
    roughness:.99,metalness:.005,vertexColors:true,side:THREE.DoubleSide,opacity:1,transparent:false
  });
  rimMaterial.onBeforeCompile=shader=>{
    shader.vertexShader=shader.vertexShader
      .replace('#include <common>','#include <common>\nvarying vec3 rimPoint;')
      .replace('#include <begin_vertex>','#include <begin_vertex>\nrimPoint=position;');
    shader.fragmentShader=shader.fragmentShader
      .replace('#include <common>','#include <common>\nvarying vec3 rimPoint;\n'+glslNoise)
      .replace('#include <color_fragment>', `#include <color_fragment>
        float gravelGrain=fb(rimPoint*1.55)+.20*noise3(rimPoint*10.5);
        diffuseColor.rgb*=.82+.35*gravelGrain;`);
  };
  const pitRim=mesh(parent,rimGeometry,rimMaterial);
  pitRim.name='pitRim';
  pitRim.castShadow=false;
  pitRim.receiveShadow=true;
  pitRim.frustumCulled=false;
  return pitRim;
}

export function buildHaulYard(parent) {
  const plates=new Pieces('box',steel(0xffffff,.40,.69));
  const bars=new Pieces('box',steel(0xffffff,.49,.60));
  const tubes=new Pieces('cylinder',steel(0xffffff,.50,.56));
  const lamps=new Pieces('box',emissive(0xffffff,3.3));
  const greenGroup=new THREE.Group();
  parent.add(greenGroup);

  terrain(parent);
  const stage1TowerCrane=buildStage1TowerCrane(parent,yardHeight);
  const stage1MastsGroup=new THREE.Group();
  stage1MastsGroup.name='stage1MastsGroup';
  stage1MastsGroup.position.copy(stage1Frame.fromLegacy(v(0,0,0)));
  stage1MastsGroup.quaternion.copy(stage1Frame.legacyRotation);
  parent.add(stage1MastsGroup);
  const mastBars=new Pieces('box',steel(0xffffff,.49,.60));
  const mastLamps=new Pieces('box',emissive(0xffffff,3.3));

  loadingBays(plates,bars,tubes,lamps,mastBars,mastLamps);
  for(const part of [mastBars,mastLamps]) part.mesh(stage1MastsGroup);
  transportWork(plates,bars,tubes,lamps,greenGroup);
  ridges(parent,yardHeight);

  const anchors=[];
  // Seat the opening masts and supports on the shared quarry grade.
  for(const [x,z,h,cap,lean] of [
    [-52.7,175.1,19,0x81734e,0],[-82.1,163.9,19.5,0x81734e,.56],
    [-74.1,196.1,17.7,0x5e7662,-.56],[-89.7,209.7,24.1,0x78564a,-1.03],[-97,254,24.4,0x81734e,.48],
    [-38,217.2,25.6,0x78564a,1.11],[-37,252.3,28.3,0x81734e,-.3],[-14.6,228.4,26.3,0x78564a,.75]
  ]) anchors.push(mast(bars,tubes,x,z,h,cap,lean,yardHeight));
  for(const [i,j] of [[0,3],[1,5],[2,4],[3,5],[5,6],[6,7]]) {
    const a=anchors[i], b=anchors[j];
    tubes.span(a,b,.056,.057,0x6e7980);
    tubes.span(a.clone().add(v(-.22,.132,.24)),b.clone().add(v(-.22,.132,.24)),.046,.047,0x8b9596);
  }
  const benchPylons=[];
  for(const [x,z,h,lean] of [[-32,166,25,.24],[-6,187,29,-.56],[-22,214,21,1.27],
    [26,222,34,-1.18],[42,238,32,-.94],[-41,238,27,1.27],[18,266,34,.92],[51,275,27,-.28]]) {
    benchPylons.push(mast(bars,tubes,x,z,yardHeight(x,z)+h,0x81734e,lean,yardHeight));
  }
  for(const [i,j] of [[0,2],[0,5],[1,2],[1,3],[2,5],[2,6],[3,4],[3,6],[4,7],[5,7],[6,7]]) {
    const a=benchPylons[i],b=benchPylons[j];
    const mid=a.clone().lerp(b,.5).add(v(0,-2.1,0));
    for(const p of [a,b]) tubes.span(p,mid,.042,.046,0x7b8589);
  }
  belt(bars,plates,lamps,anchors[0],v(-13.9,7.86,232.5),2.03,1.10,true);
  const transfer=new THREE.Group();
  transfer.name='stockpileTransfer';
  transfer.frustumCulled=false;
  parent.add(transfer);
  const transferPlates=new Pieces('box',plates.material);
  const transferBars=new Pieces('box',bars.material);
  const transferTubes=new Pieces('cylinder',tubes.material);
  const transferLamps=new Pieces('box',lamps.material);
  stockpileTransfer(transferPlates,transferBars,transferTubes,transferLamps,yardHeight);
  for(const part of [transferPlates,transferBars,transferTubes,transferLamps]) part.mesh(transfer);
  processing(plates,bars,tubes,lamps,yardHeight);
  for(const part of [plates,bars,tubes,lamps]) part.mesh(parent);

  const stage2RigGroup=new THREE.Group();
  stage2RigGroup.name='stage2RigGroup';
  parent.add(stage2RigGroup);

  const gravelGroup=new THREE.Group();
  gravelGroup.name='buildGravelBeds';
  gravelGroup.frustumCulled=false;
  stage2RigGroup.add(gravelGroup);
  buildShoulderCabins(stage2RigGroup);
  buildShoulderRim(stage2RigGroup);
  buildShoulderRamp(stage2RigGroup);
  buildGravelBeds(gravelGroup,yardHeight);
  gravelGroup.traverse(object=>{
    if(object.isInstancedMesh) trimOpeningInstances(object);
  });
  ridges(gravelGroup,yardHeight,[
    [-65,45,-108,108,23,4.05],
    [-100,44,-126,99,17,1.25]
  ]);

  const quarryRigGroup=new THREE.Group();
  quarryRigGroup.name='buildQuarryRig';
  stage2RigGroup.add(quarryRigGroup);
  const rigPlates=new Pieces('box',steel(0xffffff,.40,.69));
  const rigBars=new Pieces('box',steel(0xffffff,.49,.60));
  const rigTubes=new Pieces('cylinder',steel(0xffffff,.50,.56));
  const rigLamps=new Pieces('box',emissive(0xffffff,3.3));
  buildQuarryRig({
    parent:quarryRigGroup,plates:rigPlates,bars:rigBars,tubes:rigTubes,lamps:rigLamps,height:yardHeight
  });
  for(const part of [rigPlates,rigBars,rigTubes,rigLamps]) trimOpeningInstances(part.mesh(quarryRigGroup));
  for(const halo of [...quarryRigGroup.children]) {
    if(halo.isSprite&&insideOpening(halo.position.x,halo.position.z)) halo.removeFromParent();
  }

  buildFarBelt(stage2RigGroup);
  buildQuarryMasts(stage2RigGroup);
  buildOpenPitBackdrop(stage2RigGroup);

  const loaderGroup=new THREE.Group();
  loaderGroup.name='buildLoader';
  stage2RigGroup.add(loaderGroup);
  buildLoader(loaderGroup,yardHeight);

  const revealGroup=new THREE.Group();
  revealGroup.name='buildQuarryReveal';
  stage2RigGroup.add(revealGroup);
  buildQuarryReveal(revealGroup,yardHeight);
  const cuttingWheel = revealGroup.getObjectByName('stage2BucketWheel');
  buildLowerBenchWorks(stage2RigGroup, cuttingWheel);
  cuttingWheel.userData.terrainCheck = { role: 'clearance', minGap: .35 };
  for(const group of [loaderGroup,revealGroup]) group.traverse(object=>{
    if(object.isMesh) object.frustumCulled=false;
  });

  const quarryCrossing=buildQuarryCrossing(parent,yardHeight);
  return { greenGroup, stage1MastsGroup, stage1TowerCrane, ...quarryCrossing };
}
