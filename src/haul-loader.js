import * as THREE from 'three';
import { Pieces, emissive, mesh, softPatchTexture, steel, v } from './core.js';
import { haulViewPoint, loaderPoint } from './haul-path.js';
import { loaderCables, loaderHousingFit, loaderReturnGuard } from './haul-rig-data.js';
import { surveyFov, transferMarks } from './haul-survey.js';
import { addStage2Point, loaderPlacement } from './haul-stage2-layout.js';

const mainView = 10;
const origin = new THREE.Vector3(...transferMarks.plantHead);
const modelScale = 2.77;
const toLocal = point => point.sub(origin).divideScalar(modelScale);
const rig = (x,y,d=1) => toLocal(loaderPoint(mainView,x,y,d*(x<207?1:.936)));
const machineEye=toLocal(v(...loaderHousingFit.eye));
const machineCenter=toLocal(v(...loaderHousingFit.center));
const machineShift=v(...loaderHousingFit.shift).add(v(6,-4,8)).divideScalar(modelScale);
const vertical=v(0,1,0);
const machineRig=(x,y,d)=>rig(x,y,d).sub(machineCenter).applyAxisAngle(vertical,loaderHousingFit.yaw)
  .add(machineCenter).lerp(machineEye,1-loaderHousingFit.scale).add(machineShift);

function panel(parent, material, at, contour, front, back) {
  const face = contour.map(([x,y]) => new THREE.Vector2(x,-y));
  const triangles = THREE.ShapeUtils.triangulateShape(face,[]);
  const near = contour.map(([x,y]) => at(x,y,front));
  const far = contour.map(([x,y]) => at(x,y,back));
  const coords=[];
  const triangle=(a,b,c)=>{ coords.push(a.x,a.y,a.z,b.x,b.y,b.z,c.x,c.y,c.z); };
  for(const [a,b,c] of triangles) {
    triangle(near[a],near[b],near[c]);
    triangle(far[c],far[b],far[a]);
  }
  for(let i=0;i<near.length;i++) {
    const j=(i+1)%near.length;
    triangle(near[i],far[i],far[j]);
    triangle(near[i],far[j],near[j]);
  }
  const geo=new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.Float32BufferAttribute(coords,3));
  geo.computeVertexNormals();
  mesh(parent,geo,material);
}

function line(batch, at, vertices, width, deep, color) {
  for(let i=1;i<vertices.length;i++) {
    batch.span(at(...vertices[i-1]),at(...vertices[i]),width,deep,color);
  }
}

function lamp(parent,points, patch, steelwork, glow, at,x,y,depth,colour,size) {
  const p=at(x,y,depth);
  const q=at(x+size,y,depth);
  const width=p.distanceTo(q);
  const back=at(x,y,depth+.021);
  steelwork.add(back.x,back.y,back.z,width*1.22,width*.76,width*.84,0x566069,0,.58,-.29);
  points.add(p.x,p.y,p.z,width,width*.41,width*.25,colour,0,.63,.11);
  const material=new THREE.SpriteMaterial({ map:patch,color:colour,transparent:true,depthWrite:false,
    opacity:glow,blending:THREE.AdditiveBlending });
  const sprite=new THREE.Sprite(material);
  sprite.position.copy(at(x,y,depth-.009));
  sprite.scale.set(width*6.4,width*4.7,1);
  parent.add(sprite);
}

function conveyor(parent, bars, tubes) {
  const panelSteel=steel(0x47505a,.49,.69);
  panelSteel.side=THREE.DoubleSide;
  panel(parent,panelSteel,rig,[[-125,56],[156,57],[160,67],[-130,72]],.984,1.052);
  panel(parent,panelSteel,rig,[[-139,112],[175,105],[185,115],[-133,124]],.97,1.067);
  for(const depth of [.962,1.032,1.104]) {
    line(bars,rig,[[-145,47,depth],[-31,53,depth],[154,59,depth]],.31,.32,0x52606a);
    line(bars,rig,[[-132,79,depth],[24,75,depth],[149,72,depth]],.24,.31,0x52606d);
    line(bars,rig,[[-124,113,depth],[6,108,depth],[180,104,depth]],.44,.33,0x3d4750);
    line(bars,rig,[[-130,121,depth],[19,132,depth],[185,116,depth]],.28,.41,0x57626a);
    for(let i=0;i<15;i++) {
      const x=-138+i*19.3, y=48+i*11.4/15;
      bars.span(rig(x,y,depth),rig(x+9.65,y+26.1,depth),.14,.15,0x525c63);
      bars.span(rig(x+9.65,y+26.1,depth),rig(x+19.3,y+.76,depth),.16,.17,0x515959);
      if(i%2===0) {
        bars.span(rig(x,111-i*.40,depth),rig(x+19.3,122+i*.04,depth),.12,.14,0x53616c);
        bars.span(rig(x+19.3,111-(i+1)*.4,depth),rig(x,122+i*.04,depth),.138,.142,0x4c5761);
      }
    }
  }
  const brace=(x,y,d)=>rig(x,y,d-THREE.MathUtils.smoothstep(x,148,179)*.117);
  for(const depth of [.951,.994]) {
    line(bars,brace,[[157,60,depth],[177,87,depth],[195,111,depth]],.36,.43,0x424c55);
    line(bars,rig,[[157,60,depth],[142,72,depth],[126,94,depth]],.29,.36,0x464e56);
    line(bars,brace,[[144,72,depth],[163,96,depth],[178,124,depth]],.22,.26,0x57646b);
    line(bars,brace,[[179,86,depth],[168,104,depth],[173,131,depth]],.17,.21,0x65727b);
  }
  for(const depth of [.94,.995,1.049]) {
    const axle=rig(153.9,59.3,depth);
    const end=rig(153.9,59.3,depth+.023);
    tubes.span(axle,end,.62,.62,0x434c53);
    tubes.span(rig(153.9,59.3,depth+.017),rig(153.9,59.3,depth+.025),.73,.73,0x6a7376);
  }
}

function transferMachine(parent,bars,tubes,groundHeight) {
  const rig=machineRig;
  const housing=steel(0x3f4a54,.43,.71);
  const fairing=steel(0x59646a,.49,.66);
  const frame=steel(0x37414b,.46,.72);
  for(const mat of [housing,fairing,frame])mat.side=THREE.DoubleSide;
  panel(parent,frame,rig,[[199,150],[214,123],[215,92],[226,88],[245,101],[254,92],[286,105],[315,147],
    [303,181],[221,182]],.97,1.133);
  panel(parent,housing,rig,[[222,124],[224,73],[248,67],[251,57],[261,57],[263,49],[280,63],[296,63],
    [306,90],[328,101],[346,146],[329,173]],.983,1.111);
  panel(parent,fairing,rig,[[255,68],[267,63],[285,70],[302,82],[319,98],[323,113],[306,108],[286,98],[263,88]],.933,.98);
  panel(parent,frame,rig,[[290,113],[316,102],[352,110],[367,135],[366,165],[345,185],[323,178]],.965,1.065);
  const deck1=rig(229,128,1.055), deck2=rig(283,124,1.027);
  bars.span(deck1,deck2,.48,.60,0x55616a);
  bars.span(rig(213,149,.982),rig(289,153,.989),.54,.34,0x5d6871);
  for(const row of [0,1,2,3,4]) {
    const y=95+row*7.25;
    line(bars,rig,[[225,y,.974],[249,y+1,.984],[288,y+8,.974]],.19,.25,row%2?0x57626a:0x747d83);
  }
  for(let i=0;i<10;i++){
    const x=247+i*6.9,y=72+i*4.27;
    bars.span(rig(x,y,.929),rig(x+2.884,y+1.51,.928),.24,.29,0x79847f);
    if(i%2===1) tubes.span(rig(x,y+11,.991),rig(x+4,y+42,1.013),.18,.18,0x59636a);
  }
  for(const depth of [.967,1.017]) {
    const curve=[];
    for(let j=0;j<=20;j++){
      const theta=Math.PI*j/20;
      curve.push([234+12.5*Math.cos(theta),45-8.1*Math.sin(theta),depth+.06]);
    }
    line(tubes,rig,curve,.21,.22,0x536068);
    line(tubes,rig,[[221.5,45,depth+.06],[225,45,depth+.06],[246.5,45,depth+.06],[250,102,depth]],.16,.18,0x5c6770);
    line(bars,rig,[[225,44,depth],[225,68,depth],[227,98,depth]],.235,.258,0x414e59);
  }
  for(const [x,y,w,h] of [[210,136,13,27],[222,131,10,25],[242,141,17,36],[270,147,24,32],[311,153,23,25]]) {
    const a=rig(x,y,.959);
    const b=rig(x+w,y+h,.977);
    const m=rig(x+w*.3,y+h*.50,.974);
    bars.span(a,b,.52,.57,0x41494f);
    tubes.span(m,rig(x+w*.3,y+h*.73,.979),.33,.34,0x64716e);
  }
  for(const [x,y,d] of [[226,61,.956],[260,56,.946],[298,74,.944],[333,96,.948]]) {
    const lower=rig(x,y,d), upper=rig(x+5,y+45,d+.018);
    bars.span(lower,upper,.73,.88,0x46545e);
    bars.span(upper,rig(x+20,y+53,d+.028),.39,.48,0x697780);
  }
  const bases=[];
  for (const [x,y,d] of [[215,139,1.03],[249,142,1.05],[278,150,1.068],[322,150,1.085],[330,150,1.163]]) {
    const top=rig(x,y,d);
    const foot=top.clone().add(new THREE.Vector3(.81,0,2.31));
    foot.y=groundHeight(foot.x,foot.z);
    addStage2Point(parent, `stage2LoaderMachineFoot${bases.length + 1}`, foot, { role: 'foot', tolerance: .65 });
    const platform=foot.clone().lerp(top,.25);
    bases.push(platform);
    bars.span(foot,top,1.14,1.58,0x414d56);
    bars.span(foot.clone().add(new THREE.Vector3(1.83,0,.69)),top.clone().add(new THREE.Vector3(1.62,0,.42)),.42,.51,0x5d6b73);
    bars.span(platform,top.clone().add(new THREE.Vector3(.84,0,1.62)),.29,.38,0x687780);
    bars.add(foot.x,foot.y+.33,foot.z,2.47,.62,2.44,0x58666d);
  }
  for(let i=1;i<bases.length;i++){
    const a=bases[i-1],b=bases[i];
    bars.span(a,b,1.51,2.02,0x3b4751);
    bars.span(a.clone().add(new THREE.Vector3(0,1.4,0)),b.clone().add(new THREE.Vector3(0,1.4,0)),.55,.62,0x66777f);
  }
  const undercarriage=bases[2].clone();
  undercarriage.y=groundHeight(undercarriage.x,undercarriage.z)+1.66;
  for(const side of [-1,1]) {
    const x=undercarriage.x+side*1.94;
    const z=undercarriage.z+side*.45;
    bars.add(x,undercarriage.y,z,2.02,2.29,7.05,0x3f4951,0,-.36,.012);
    bars.add(x,undercarriage.y+1.22,z,2.16,.38,6.92,0x646e70,0,-.36,.012);
    for(let j=0;j<8;j++){
      const qz=z+(j-3.5)*.73, qx=x+side*.95-.23*(qz-z);
      tubes.span(new THREE.Vector3(qx,undercarriage.y-.22,qz),
        new THREE.Vector3(qx+side*.29,undercarriage.y-.22,qz),.70,.70,0x4f5c61);
      bars.add(qx,undercarriage.y+1.01,qz,.20,.14,.69,0x6a7475);
    }
  }
}

function suspension(parent,bars,tubes,ground) {
  for(const [strand,controls] of loaderCables.entries()) {
    const points=controls.map(point=>toLocal(v(...point)));
    const diameter=strand ? .038 : .052;
    for(let i=1;i<points.length;i++) {
      tubes.span(points[i-1],points[i],diameter,diameter*.96,i%9?0x3d454e:0x4f5964);
    }
    const bottom=points[0], top=points.at(-1);
    const extension=bottom.clone().add(v(-.81,-.08,-1.07));
    const foot=extension.clone().add(v(-.36,0,-.71));
    foot.y=ground(foot.x,foot.z);
    addStage2Point(parent, `stage2LoaderCableFoot${strand + 1}`, foot, { role: 'foot', tolerance: .65 });
    const pin=top.clone().add(v(.03,.64,.27));
    tubes.span(bottom,extension,diameter,diameter,0x444f59);
    tubes.span(extension,foot,diameter,diameter,0x444f59);
    tubes.span(top,pin,diameter,diameter,0x4a565e);
    bars.add(foot.x,foot.y+.09,foot.z,.33,.20,.38,0x4b5962);
    bars.add(pin.x,pin.y,pin.z,.23,.32,.19,0x52616a);
  }
}

function outboardHousing(parent,ground,patch) {
  const housing=new THREE.Group();
  housing.name='stage2LoaderOutboardHousing';
  parent.add(housing);
  const bars=new Pieces('box',steel(0xffffff,.53,.57));
  const tubes=new Pieces('cylinder',steel(0xffffff,.48,.59));
  const workLights=new Pieces('box',emissive(0xffc05a,4.2));
  const at=(x,y,d)=>toLocal(loaderPoint(234/24,x,y,d));
  const skin=steel(0x525e68,.44,.61);
  const wear=steel(0x798488,.39,.57);
  skin.side=wear.side=THREE.DoubleSide;
  panel(housing,skin,at,[[353,-46],[665,-51],[672,199],[548,204],[475,175],
    [429,140],[392,102],[368,65]],.59,.758);
  panel(housing,wear,at,[[369,25],[415,36],[490,51],[541,64],[656,77],[661,89],
    [560,82],[507,70],[418,57],[376,43]],.575,.596);
  panel(housing,skin,at,[[398,85],[440,102],[510,125],[665,150],[660,191],
    [526,169],[470,137],[429,117]],.577,.602);
  for(let k=0;k<11;k++) {
    const y=11+15.4*k, x=367+Math.max(0,y-32)*.67;
    line(bars,at,[[x,y,.568],[x+47,y+12,.568],[662,y+29,.568]],.17,.25,k%3?0x6a747e:0x879095);
  }
  for(let i=0;i<12;i++) {
    const x=376+i*24.1, lean=Math.max(0,i-2)*2.1;
    const foot=at(x+lean,195,.557), crown=at(x,-39,.557);
    bars.span(foot,crown,.39,.50,i%3?0x46535d:0x758087);
    const depthBrace=at(x+lean,195,.746).lerp(at(x,-39,.746),.50);
    const faceBrace=at(x+lean,195,.557).lerp(at(x,-39,.557),.50);
    bars.span(faceBrace,depthBrace,.26,.31,0x77838a);
    for(const y of [18,76,137]) {
      const node=at(x+lean*(1-(y+39)/234),y,.561);
      bars.add(node.x,node.y,node.z,.51,.30,.30,i%2?0x66747c:0x869196,0,.02,.02);
    }
  }
  for(const y of [-21,45,111,177]) {
    const a=at(379,y,.557),b=at(655,y+26,.557);
    bars.span(a,b,.30,.40,0x4d5961);
    bars.span(at(379,y,.748),at(655,y+26,.748),.22,.24,0x66747a);
  }
  for(const x of [427,479,533,598]) {
    const a=at(x,113,.741), b=at(x+21,163,.746);
    const foot=b.clone().add(v(.15,0,-.76));
    foot.y=ground(foot.x,foot.z)+.09;
    addStage2Point(housing, `stage2LoaderOutboardFoot${x}`, foot.clone().add(v(0,-.09,0)), { role: 'foot', tolerance: .65 });
    bars.span(a,foot,.55,.78,0x52636e);
    bars.span(a,b.clone().add(v(-1.79,-.55,-.87)),.29,.36,0x68747a);
    tubes.span(at(x,36,.556),at(x+24,143,.556),.15,.17,0x87949a);
  }
  for(const [x,y,size] of [[392,18,3.0],[454,40,2.6],[516,76,3.2],[580,105,2.8],[631,142,3.1]]) {
    lamp(housing,workLights,patch,bars,.86,at,x,y,.548,0xffb747,size);
  }
  for(const part of [bars,tubes,workLights])part.mesh(housing);
}

function returnHousing(parent,bars,tubes) {
  const {frame,depth,shearX,shearY,contour}=loaderReturnGuard;
  const focalLength=90/Math.tan(surveyFov*Math.PI/360);
  const surface=(x,y)=>toLocal(haulViewPoint(frame/24,x,y,
    depth/(1+((x-230)*shearX+(y-90)*shearY)/focalLength)));
  const a=surface(...contour[0]),b=surface(...contour[1]),c=surface(...contour[2]);
  const thickness=b.clone().sub(a).cross(c.clone().sub(b)).normalize();
  const at=(x,y,d)=>surface(x,y).addScaledVector(thickness,d);
  const iron=steel(0x85919b,.34,.55);
  const ice=steel(0xd8e1e8,.12,.43);
  const weld=steel(0x56646c,.44,.64);
  for(const mat of [iron,ice,weld])mat.side=THREE.DoubleSide;
  ice.emissive.setHex(0x49515a);
  ice.emissiveIntensity=.28;
  panel(parent,iron,at,contour,0,.67);
  panel(parent,ice,at,[[267,28],[288,40],[348,51],[466,63],[767,65],[781,98],
    [456,97],[353,80],[299,66],[275,51]],-.073,.051);
  panel(parent,ice,at,[[293,81],[342,97],[424,113],[770,129],[775,160],
    [478,157],[407,139],[358,124],[319,102]],-.071,.053);
  panel(parent,weld,at,[[361,120],[405,141],[487,162],[775,174],[771,190],
    [493,179],[423,160],[385,143]],-.028,.052);
  line(bars,at,[[273,47,-.05],[324,63,-.05],[424,79,-.05],[558,86,-.05]],.128,.21,0x9ca8b0);
  line(tubes,at,[[316,100,-.06],[364,126,-.06],[464,151,-.06],[562,164,-.06]],.137,.144,0xbac8cd);
  for(let i=0;i<17;i++) {
    const x=285+i*27,y=35+1.7*i;
    line(bars,at,[[x,-45,-.024],[x+4,y-14,-.04],[x+8,y,-.052]],.094,.139,i%3?0x829098:0xaab4b9);
    const p=at(x+9,y+8,-.07);
    bars.add(p.x,p.y,p.z,.075,.085,.086,0xc5cdd0);
  }
  for (const [u,w] of [[358,404],[424,479],[486,537]]) {
    const p=at(u,83,.60),q=at(w,169,.71);
    bars.span(p,q,.29,.36,0x51606c);
    bars.span(p,at(w,100,1.27),.20,.24,0x43515d);
  }
}

export function buildLoader(parent,groundHeight) {
  const root=new THREE.Group();
  root.name='Transfer conveyor';
  root.position.copy(origin).add(loaderPlacement);
  root.scale.setScalar(modelScale);
  parent.add(root);
  const { x, y, z } = root.position;
  const ground = (localX,localZ) => (groundHeight(x+localX*modelScale,z+localZ*modelScale)-y)/modelScale;
  const bars=new Pieces('box',steel(0xffffff,.49,.58));
  const tubes=new Pieces('cylinder',steel(0xffffff,.47,.61));
  const lights=new Pieces('box',emissive(0xffffff,4.1));
  const patch=softPatchTexture();
  conveyor(root,bars,tubes);
  transferMachine(root,bars,tubes,ground);
  suspension(root,bars,tubes,ground);
  outboardHousing(root,ground,patch);
  returnHousing(root,bars,tubes);
  lamp(root,lights,patch,bars,.93,rig,146,74,.947,0xff482e,4.5);
  addStage2Point(root, 'stage2LoaderRedBeltLamp', rig(146,74,.947));
  addStage2Point(root, 'stage2LoaderHook', machineRig(234,37,1.03));
  for(const [x,y,d,size] of [[270,75,.936,2.8],[281,85,.93,3.3],[313,96,.922,3.7],
    [347,105,.926,3.65],[425,101,.91,4.12],[274,126,.954,2.9],[242,113,.955,2.45],
    [236,81,.92,2.8],[293,66,.91,3.1],[329,126,.946,2.75],[374,134,.938,2.9]]) {
    lamp(root,lights,patch,bars,.72,machineRig,x,y,d,0xffb64d,size);
  }
  for(const [x,y,d] of [[24,112,1.016],[59,121,1],[118,126,1.012],[227,145,1.016],[259,141,.998]]) {
    lamp(root,lights,patch,bars,.36,x<208?rig:machineRig,x,y,d,0xea654b,1.72);
  }
  for(const part of [bars,tubes,lights]) part.mesh(root);
}
