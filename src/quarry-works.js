import * as THREE from 'three';
import { Pieces, TAU, emissive, fbm, mesh, random, smooth, steel, v } from './core.js';

export const excavatorPivot = v(-160.7,-.4,218.6);
export const excavatorWheel = v(-126.7,25.6,262.7);
export const cutterCenter = v(-140.2,13.7,243.8);
export const loaderCenter = v(-120,8.6,202);

const iron = 0x424b54, blueSteel = 0x59636a, warm = 0x807358, edge = 0x87918f;

function spanDeck(plates, beams, nodes, start, end, width, depth, hull) {
  const axis = end.clone().sub(start);
  const side = v(axis.z,0,-axis.x).normalize().multiplyScalar(width*.5);
  const vertical = v(0,depth,0);
  const sections = Math.max(2,Math.round(axis.length()/3.85));
  for (const sign of [-1,1]) {
    const a=start.clone().addScaledVector(side,sign), b=end.clone().addScaledVector(side,sign);
    beams.span(a,b,.28,.36,hull);
    beams.span(a.clone().add(vertical),b.clone().add(vertical),.24,.26,blueSteel);
    for(let i=0;i<sections;i++) {
      const q=a.clone().lerp(b,i/sections), next=a.clone().lerp(b,(i+1)/sections);
      beams.span(q,q.clone().add(vertical),.20,.22,edge);
      beams.span(i%2?q:q.clone().add(vertical),i%2?next.clone().add(vertical):next,.179,.189,hull);
      if(sign===1) {
        const cross=q.clone().addScaledVector(side,-2);
        beams.span(q,cross,.26,.30,iron);
        const pos=q.clone().lerp(cross,.5);
        if (plates) plates.add(pos.x,pos.y-.26,pos.z,width*.98,.40,axis.length()/sections+.04,
          i%5?0x454e55:0x556168,0,Math.atan2(axis.x,axis.z));
      }
      if(i%6===2 && nodes) nodes.add(q.x,q.y+depth+.10,q.z,.32,.17,.29,0xe34e32);
    }
  }
}

function yardTower(structure, wires, lamps, x, z, base, height, lean = 0) {
  const width=.62+height*.018;
  for(const [sx,sz] of [[-1,-1],[-1,1],[1,-1],[1,1]]) {
    structure.span(v(x+sx*width,base,z+sz*width),v(x+lean+sx*width*.48,base+height,z+sz*width*.55),.128,.137,0x697277);
  }
  for(let i=0;i<15;i++) {
    const low=base+i*height/15, high=low+height/15;
    const lx=x+lean*(i/15), hx=x+lean*(i+1)/15;
    for(const s of [-1,1]) {
      structure.span(v(lx-width,low,z+s*width),v(hx+width,high,z+s*width),.061,.064,0x59636a);
      structure.span(v(lx+s*width,low,z+width),v(hx+s*width,high,z-width),.061,.064,0x5d6669);
    }
  }
  const top=v(x+lean,base+height,z);
  structure.add(top.x,top.y-.40,z,2.43,1.14,2.53,0x8e805d);
  structure.add(top.x,top.y+.6,z,3.39,.24,.55,0x737b7c);
  lamps.add(top.x,top.y+.71,z,.31,.22,.23,0xff5a47);
  wires.span(top,top.clone().add(v(-39,-.9,22)),.029,.029,0x8d9597);
  wires.span(top,top.clone().add(v(51,2.1,16)),.028,.028,0x737f87);
  wires.span(top,top.clone().add(v(-17,-height,54)),.024,.024,0x687980);
  return top;
}

function gravelBanks(scene, heightAt, rocks, seed) {
  const rand=random(seed);
  const bankRanges=[
    [-52,178.4,71,10.8,5.65],[-59,189.6,73,8.1,6.39],[-108,220,28,12,4.75],
    [-124,244,29,13.5,3.14],[-115,262,32.2,12.4,3.09],
    [-159,236,29,19,5.7],[-142,260,46,14,5.1],[-96,250,21,15,4.8],
    [-187,217,47,22,4.7],[-137,278,32,22,3.6]
  ];
  const bankMat=new THREE.MeshStandardMaterial({ color: 0xffffff, vertexColors:true, roughness:.94 });
  const pale=new THREE.Color(0x8f999d), stone=new THREE.Color(0x424c56), paint=new THREE.Color();
  for (const [x,z,rx,rz,h] of bankRanges) {
    const rubble = (px,pz) => {
      const dist=Math.hypot((px-x)/rx,(pz-z)/rz);
      const wave=fbm(px*.27,pz*.23);
      return heightAt(px,pz)+Math.max(0,1-Math.pow(dist,.82))*(h+wave*1.2);
    };
    const geom=new THREE.PlaneGeometry(rx*2.19,rz*2.19,48,18);
    geom.rotateX(-Math.PI/2);
    geom.translate(x,0,z);
    const vertices=geom.attributes.position;
    const colors=new Float32Array(vertices.count*3);
    for(let i=0;i<vertices.count;i++) {
      const px=vertices.getX(i), pz=vertices.getZ(i);
      const dist=Math.hypot((px-x)/rx,(pz-z)/rz);
      vertices.setY(i,rubble(px,pz)-.08);
      paint.copy(stone).lerp(pale,smooth(.39,1.02,dist)*.63+rand()*.17);
      paint.toArray(colors,i*3);
    }
    geom.setAttribute('color',new THREE.BufferAttribute(colors,3));
    geom.computeVertexNormals();
    mesh(scene,geom,bankMat);
    const stones=Math.ceil(540+rx*rz*3.8);
    for(let i=0;i<stones;i++) {
      const angle=rand()*TAU, dist=Math.sqrt(rand()), px=x+Math.cos(angle)*dist*rx, pz=z+Math.sin(angle)*dist*rz;
      const size=.047+Math.pow(rand(),2.7)*(.48+dist*.14);
      const y=rubble(px,pz);
      rocks.add(px,y+size*.39,pz,size*(1.03+rand()),size*(.65+rand()*.33),size,
        i%5===0?0x849099:i%4===1?0x4e575e:0x343d44,rand()*2,angle,rand());
    }
  }
}

export function bucketWheel(parent, at, radius, width, shade=0x4f5455, solid=false) {
  const wheel = new THREE.Group();
  wheel.position.copy(at);
  parent.add(wheel);
  const disk = new Pieces('cylinder',steel(0xffffff,.51,.56));
  const lattice = new Pieces('box',steel(0xffffff,.53,.56));
  const teeth=new THREE.BoxGeometry(1,1,1);
  const points=teeth.attributes.position;
  for(let i=0;i<points.count;i++) {
    const rim=points.getY(i)>.0;
    points.setX(i,points.getX(i)*(rim?.67:1));
    points.setZ(i,points.getZ(i)*(rim?.59:1)+(rim?.14:0));
  }
  teeth.computeVertexNormals();
  const buckets=new Pieces(teeth,steel(0xffffff,.50,.64));
  disk.add(0,0,0,radius*(solid?1.58:.81),width*(solid?.8:1.14),radius*(solid?1.58:.81),iron,0,0,Math.PI/2);
  disk.add(0,0,0,radius*.49,width*1.43,radius*.49,0x777268,0,0,Math.PI/2);
  for (let i=0;i<42;i++) {
    const a=i*TAU/42;
    const y=Math.cos(a), z=Math.sin(a);
    for(const side of [-1,1]) {
      lattice.add(side*width*.41,y*radius*.93,z*radius*.93,.31,radius*.16,radius*.14,shade,a);
      lattice.add(side*width*.46,y*radius*.90,z*radius*.90,.16,radius*.061,radius*.17,0x85857a,a);
      if(i%3===0) {
        lattice.span(v(side*width*.61,y*radius*.27,z*radius*.27),v(side*width*.45,y*radius*.90,z*radius*.90),
          radius*.11,.47,i%2?blueSteel:warm);
        if(solid) {
          lattice.add(side*width*.493,y*radius*.71,z*radius*.71,.11,radius*.44,radius*.095,0x68716d,a);
          lattice.add(side*width*.53,y*radius*.37,z*radius*.37,.27,radius*.083,radius*.061,0x7b837d,a);
        }
      }
    }
    if(i%2===0) {
      buckets.add(0,y*radius*.99,z*radius*.99,width*.96,radius*.21,radius*.22,i%4?shade:warm,a);
      lattice.add(0,y*radius*1.095,z*radius*1.095,width*.87,radius*.07,radius*.11,iron,a+.19);
      for (let j=-1;j<=1;j++) lattice.add(j*width*.29,y*radius*1.14,z*radius*1.14,.19,.38,.39,edge,a+.32);
    }
  }
  disk.mesh(wheel);
  lattice.mesh(wheel);
  buckets.mesh(wheel);
  return wheel;
}

export function buildQuarry(scene,heightAt) {
  const gray=steel(0xffffff,.40,.63);
  const plates=new Pieces('box',gray), beams=new Pieces('box',steel(0xffffff,.53,.59));
  const tension=new Pieces('cylinder',steel(0xffffff,.38,.69));
  const cylinders=new Pieces('cylinder',steel(0xffffff,.61,.52));
  const lamps=new Pieces('box',emissive(0xffffff,3.0));
  const rubble=new Pieces('rock',steel(0xffffff,.065,.93));
  const rand=random(77852);
  gravelBanks(scene,heightAt,rubble,877005);
  const towers=[];
  for(const [x,z,h,l] of [[-45,149,28,-1],[-4,150,31,0],[-78,166,29,-1.2],[24,183,37,1.4],
    [-53,181,40,1.9],[-92,188,29,-1.1],[40,208,29,-.7],[-118,212,37,.9],[-166,258,47,-2.9],
    [-14,241,39,-2.4],[74,251,37,.9],[-195,258,41,0],[-147,281,41,-4]]) {
    towers.push(yardTower(beams,tension,lamps,x,z,heightAt(x,z),h,l));
  }
  for(let i=0;i<towers.length-2;i++) {
    tension.span(towers[i],towers[i+2],.031,.031,0x777f83);
    tension.span(towers[i].clone().add(v(1.43,0,0)),towers[i+2].clone().add(v(1.43,0,0)),.021,.021,0x788286);
  }
  for (const [a,b,w,h] of [
    [v(-62,3.7,142),v(-29,10.9,180),2.1,1.1],
    [v(-99,4.8,155),v(-51,7.8,180),2.3,1.1],
    [v(-50,6.5,270),v(-114,5.1,222),4.2,2.5],
    [v(14,6.4,267),v(-88,2.2,224),3.2,2.1],
    [v(-210,10.4,285),v(-109,13.8,259),3.2,2.0],
    [v(-159,0.0,218),v(-65,4.8,270),3.6,2.8]
  ]) spanDeck(plates,beams,lamps,a,b,w,h,iron);
  const conveyorStart=v(-43,5.3,170.4), conveyorHead=v(-55.2,14.8,194.1);
  spanDeck(plates,beams,lamps,conveyorStart,conveyorHead,2.15,1.32,0x434c52);
  beams.span(conveyorHead,v(-69.8,5.4,210.9),.47,.52,0x789087);
  beams.span(conveyorHead,v(-47.6,heightAt(-47.6,196),196),.31,.34,0x626c70);
  lamps.add(conveyorHead.x+.41,conveyorHead.y+.4,conveyorHead.z,.64,.45,.45,0xff493b);
  lamps.add(conveyorHead.x+1.27,conveyorHead.y-.58,conveyorHead.z-.86,.41,.32,.30,0x63efa7);

  for(let i=0;i<78;i++) {
    const corridor=i%3;
    const x=-249+rand()*355,z=141+rand()*75+49*corridor;
    if(Math.abs(x+113)<32 && Math.abs(z-227)<36) continue;
    const y=heightAt(x,z), w=1.7+rand()*4.9, l=3.1+rand()*6.2;
    plates.add(x,y+.56,z,w,1.25,l,i%4===0?0x7d7155:0x58646d);
    plates.add(x,y+1.26,z,w+.19,.25,l+.12,0x899297);
    for(let j=0;j<4;j++) beams.add(x-w*.41+j*w*.27,y+.82,z+l*.51,.14,.74,.11,0x737b77);
    if(i%3===0) lamps.add(x+w*.51,y+1.2,z,.058,.14,.42,0xf1ac75);
  }
  for(let i=0;i<2780;i++) {
    const x=-245+rand()*378,z=113+rand()*204, size=.105+Math.pow(rand(),3.2)*1.18;
    rubble.add(x,heightAt(x,z)+size*.17,z,size*1.2,size*.54,size,i%9?0x5d6670:0x9daab0,rand(),rand()*TAU,rand());
  }

  const x=loaderCenter.x, z=loaderCenter.z;
  const floor=heightAt(x,z);
  for (const s of [-1,1]) {
    plates.add(x+s*6.3,floor+1.70,z,4.0,3.1,19.6,0x373f46);
    for(let i=0;i<24;i++) beams.add(x+s*8.21,floor+1.63,z-9.1+i*.79,.21,2.78,.19,0x5d656a);
    plates.add(x+s*4.3,floor+4.45,z,4.3,4.7,17,0x525951);
    plates.add(x+s*4.3,floor+8.78,z+2.6,4.1,3.4,11.7,warm);
    for(let i=0;i<7;i++) lamps.add(x+s*6.48,floor+7.22,z-7.2+i*2.1,.15,.23,.63,i%3?0xf1d57c:0xff9172);
    tension.span(v(x+s*3.2,floor+5.5,z-5.4),v(x+s*3.2,floor+19.6,z+1.9),.48,.53,blueSteel);
  }
  plates.add(x,floor+11.8,z+4,9.4,3.4,9.9,0x5d5e53);
  plates.add(x,floor+16.8,z+.6,5.7,6,5.0,0x414950);
  for(let i=0;i<5;i++) beams.add(x+2.86,floor+17.03,z-1.59+i*.82,.13,1.08,.54,0x273744);
  spanDeck(plates,beams,lamps,v(x+2,floor+9,z+6),v(-71.7,18.28,254.7),4.8,3.4,0x525758);
  const flankX=-103, flankZ=191;
  plates.add(flankX,11.5,flankZ,7.4,23.8,18.7,0x404a50,0,-.10,.045);
  plates.add(flankX,23.2,flankZ+.35,8.08,2.35,19.6,0x5c686f,0,-.10,.045);
  plates.add(flankX+4.25,17.6,flankZ,1.61,2.15,17.9,0x596269,0,-.07,.019);
  for(let i=0;i<11;i++){
    const q=flankZ-8.13+i*1.61;
    beams.add(flankX+3.82,13.3,q,.38,9.26,.34,0x586168,0,-.09);
    lamps.add(flankX+4.05,6.95,q,.12,.21,.35,i%3?0xead88d:0xed8a70);
  }

  const pivot=excavatorPivot;
  const floorY=heightAt(pivot.x,pivot.z);
  cylinders.add(pivot.x,floorY+4.95,pivot.z,16.7,2.4,16.7,0x747065);
  cylinders.add(pivot.x,floorY+7.1,pivot.z,13.8,1.82,13.8,0x525954);
  for(const sign of [-1,1]) {
    const xx=pivot.x+sign*8.75;
    plates.add(xx,floorY+1.45,pivot.z,5.2,3.67,22.8,0x313b43);
    plates.add(xx,floorY+3.22,pivot.z,5.51,.53,23.2,0x747069);
    for(let j=0;j<25;j++) beams.add(xx+sign*2.63,floorY+1.64,pivot.z-11+j*.89,.21,2.47,.21,0x545c60);
  }
  plates.add(pivot.x,pivot.y+3.2,pivot.z,11.0,6.1,11.3,warm);
  const summit=v(-170.35,42.04,240.62);
  const other=v(-225.6,35.92,204.52);
  spanDeck(plates,beams,lamps,pivot,excavatorWheel,5.9,4.61,0x39434b);
  spanDeck(plates,beams,lamps,pivot,other,5.65,4.3,0x414950);
  for(const s of [-1,1]) {
    const leg=v(pivot.x+s*5.1,pivot.y+5.12,pivot.z);
    const peak=summit.clone().add(v(s*1.60,0,0));
    spanDeck(null,beams,lamps,leg,peak,2.5,1.56,blueSteel);
    tension.span(peak,excavatorWheel.clone().add(v(s*2.24,2.64,.4)),.073,.077,0x6b7376);
    tension.span(peak,other.clone().add(v(s*2.17,.96,0)),.083,.082,0x7d8686);
    tension.span(peak,summit.clone().add(v(0,4.02,-.33)),.11,.11,edge);
  }
  for(const shift of [-1,1]) {
    const foot=pivot.clone().add(v(shift*6.2,3.3,-3.4));
    cylinders.span(foot,pivot.clone().lerp(excavatorWheel,.43).add(v(shift*2.2,.18,-1.97)),.93,.91,0x697175);
    tension.span(summit.clone().add(v(shift*2.35,1.4,-.6)),pivot.clone().add(v(shift*7.1,4.3,-2.3)),.24,.23,0x7b847b);
  }
  for(let n=0;n<12;n++){
    const q=pivot.clone().lerp(excavatorWheel,(n+.33)/12);
    plates.add(q.x,q.y+1.16,q.z,3.77,.34,1.58,0x546165,.08,.38,.09);
  }
  const mainWheel=bucketWheel(scene,excavatorWheel,6.08,3.04,0x495154,true);
  const motor=v(-140.8,8.6,228.2);
  for(const s of [-1,1]) {
    plates.add(motor.x+s*2.95,motor.y-.18,motor.z,3.14,10.72,7.18,0x505953,0,.25,.03);
    cylinders.add(motor.x+s*2.90,motor.y+2.30,motor.z-1.62,2.31,5.80,2.37,0x6b7165,0,0,s*.23);
    cylinders.add(motor.x+s*2.72,motor.y+5.44,motor.z-1.69,2.75,.39,2.72,0x7d8176);
    beams.span(v(motor.x+s*2.93,motor.y+4.09,motor.z+1.34),
      v(motor.x+s*4.93,motor.y-3.9,motor.z+3.30),.72,.69,0x465661);
    lamps.add(motor.x+s*3.46,motor.y+1.98,motor.z-3.73,.16,.13,.44,0xf3d696);
    for(let k=0;k<8;k++){
      beams.add(motor.x+s*3.03,motor.y-2.67+k*.65,motor.z-3.74,1.98,.18,.113,0x6b787e,0,.25,.03);
    }
  }
  spanDeck(plates,beams,lamps,v(-134.2,12.1,228.9),v(-157.46,7.2,236.8),2.36,1.44,0x4b555e);

  const winches=new THREE.Group();
  winches.position.set(12.4,-4.7,-2.3);
  scene.add(winches);
  const winchPlates=new Pieces('box',gray), winchBraces=new Pieces('box',steel(0xffffff,.52,.54));
  const drums=new Pieces('cylinder',steel(0xffffff,.61,.52));
  const start=v(-109.8,22.9,208.4), end=v(-151.4,11.2,205.5);
  spanDeck(winchPlates,winchBraces,null,start,end,6.1,4.52,0x424b53);
  winchPlates.add(-109.9,22.9,208.4,8.4,1.4,10.5,0x676457);
  for(const w of [-2.21,2.21]) {
    const posZ=208.40+w;
    drums.add(-109.9,25.63,posZ,4.74,3.3,4.74,0x6b6152,Math.PI/2);
    for(let i=0;i<9;i++) drums.add(-109.9,25.63,posZ-1.55+i*.39,5.11,.11,5.11,0x8b8068,Math.PI/2);
    for(const sign of [-1,1]) drums.add(-109.9,25.63,posZ+sign*1.74,5.42,.31,5.42,0x59636a,Math.PI/2);
    for (let j=0;j<20;j++){
      const a=TAU*j/20;
      winchBraces.add(-109.9+2.76*Math.cos(a),25.63+2.76*Math.sin(a),posZ,.39,.29,.73,0x8b8168,0,0,a);
    }
  }
  winchBraces.span(v(-108.4,23.7,208.3),v(-111.5,32.52,207.2),.15,.19,0x4f5e66);
  winchBraces.add(-111.5,32.60,207.2,.86,.12,.54,0x765e53);
  for(const part of [winchPlates,winchBraces,drums]) part.mesh(winches);

  const slidingGantry=new THREE.Group();
  scene.add(slidingGantry);
  const gantryPlates=new Pieces('box',gray), gantryBeams=new Pieces('box',steel(0xffffff,.50,.62));
  const gantryLights=new Pieces('box',emissive(0xffffff,2.4));
  const gantryStart=v(-112.3,19.95,229.3), gantryEnd=v(-134.0,18.75,216.2);
  spanDeck(gantryPlates,gantryBeams,gantryLights,gantryStart,gantryEnd,6.5,2.18,0x293441);
  gantryBeams.span(v(-128.7,19.2,218.7),v(-125.1,2.6,216.8),1.83,2.08,0x2e3844);
  gantryBeams.span(v(-120.9,19.7,222.1),v(-118.2,4.8,219.6),1.08,1.30,0x303944);
  gantryPlates.add(-106.35,12.35,226.9,2.61,6.9,4.55,0x263441,0,.27,-.16);
  for(let k=0;k<8;k++) {
    gantryBeams.add(-104.96,12.75,225.0+k*.53,.17,5.1,.12,0x414e59,0,.21,-.16);
  }
  for(const part of [gantryPlates,gantryBeams,gantryLights]) part.mesh(slidingGantry);
  for(const offset of [-1.6,1.6]){
    const a=v(-125+offset,4.62,216.8), b=v(-112.7+offset,4.1,190.4);
    beams.span(a,b,.25,.27,0x49555e);
  }
  const swivel=v(-131.3,8.4,224.5);
  for(const [y,rad,h,tone] of [[-1.2,14.6,2.4,0x414b54],[.56,14.2,.80,0x7c7761],
    [1.28,13.7,.63,0x5d6260],[2.11,13.0,.82,0x8a8774],[3.37,11.78,1.58,0x4b575b]]) {
    cylinders.add(swivel.x,swivel.y+y,swivel.z,rad,h,rad*.97,tone,.10,-.03,-.12);
  }
  for(let k=0;k<38;k++){
    const a=k*TAU/38, x=swivel.x+6.88*Math.cos(a), z=swivel.z+6.88*Math.sin(a);
    beams.add(x,swivel.y+.45,z,.24,1.58,.59,k%4?0x747466:0x5a6264,0,-a,.09);
    if(k%4===0) {
      lamps.add(x,swivel.y+1.13,z,.225,.11,.19,0xf4d98a);
      beams.span(v(x,swivel.y-.63,z),v(swivel.x+5.19*Math.cos(a),swivel.y+3.39,swivel.z+5.19*Math.sin(a)),.22,.25,0x8b8c80);
    }
  }
  plates.add(swivel.x-2.01,swivel.y+3.38,swivel.z-1.16,8.99,2.62,5.08,0x5d5d51,.02,.24,-.11);
  const foregroundRail=new THREE.Group(), railPieces=new Pieces('box',gray);
  foregroundRail.position.set(-105.6,30.4,178.1);
  foregroundRail.rotation.set(.19,.38,.23);
  scene.add(foregroundRail);
  const railA=v(6.4,0,4.1), railB=v(-9.7,-.4,-4.7);
  railPieces.span(railA,railB,.53,1.02,0x515c66);
  railPieces.span(railA.clone().add(v(0,-1.1,0)),railB.clone().add(v(0,-1.1,0)),.45,.57,0x343d47);
  railPieces.span(v(0,.1,0),v(-.7,-7.5,.7),.63,.39,0x424d58);
  railPieces.mesh(foregroundRail);

  const cutter = new THREE.Group();
  cutter.position.copy(cutterCenter);
  cutter.rotation.y=-1.09;
  scene.add(cutter);
  const cutterPlates=new Pieces('box',gray), cutterLamps=new Pieces('box',emissive(0xffffff,2.4));
  const blades=[];
  for(let side=-1;side<=1;side++) {
    const shift=side*6.68;
    blades.push(bucketWheel(cutter,v(shift,0,side===0?-.68:.41),side===0?7.32:8.64,side===0?4.62:3.58,
      side===0?0x64635a:0x4a535f,true));
    cutterPlates.add(shift,9.8,-.38,5.6,5.8,15.7,0x4d555e);
    if (side===0) {
      cutterPlates.add(shift,3.85,3.5,4.9,5.8,3.05,0x535147,-.19);
      cutterPlates.add(shift,-.45,5.15,4.25,4.94,2.55,0x49505a,.12);
      cutterPlates.add(shift,-3.23,6.18,4.75,.51,2.71,0x666d6d);
      for(const sx of [-1,1]) {
        cutterPlates.span(v(sx*2.13,6.20,4.41),v(sx*1.64,-3.43,6.01),.33,.29,0x68767b);
        cutterPlates.add(sx*2.28,2.09,4.26,.31,.53,1.43,0x8a7b5a,.09);
      }
    }
    for(let j=0;j<6;j++) cutterLamps.add(shift+2.75,7.4,-5.63+j*2.29,.20,.18,.29,j%3?0xefdb9a:0xe87355);
  }
  cutterPlates.mesh(cutter);
  cutterLamps.mesh(cutter);
  cutter.updateMatrixWorld(true);
  const cutterBounds=[];
  for(const sx of [-1,1]) for(const sy of [-1,1]) for(const sz of [-1,1]) {
    cutterBounds.push(cutter.localToWorld(v(sx*9.6,sy*8.37,sz*7.05)));
  }
  for(const part of [plates,beams,tension,cylinders,lamps,rubble]) part.mesh(scene);
  return {
    cutterBounds,
    seek(t) {
      mainWheel.rotation.x=-t*.276;
      blades.forEach((wheel,i) => { wheel.rotation.x=-(.39+i*.069)*t+i*.62; });
    }
  };
}
