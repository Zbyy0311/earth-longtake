import * as THREE from 'three';
import { Pieces, TAU, emissive, lerp, mesh, random, smooth, steel, v } from './core.js';

const portalX = -89.4;
export const gateLights = [v(-64.16,36.06,356.12),v(-69.14,35.84,356.19)];

const deckX = (z) => -66.67-22.73*smooth(358,559,z);
function deckY(z) {
  const approach=8+25.1*smooth(271,357,z)-13.5*smooth(357,423,z);
  return approach+46.5*smooth(423,575,z);
}

const dark=0x384550, oxide=0x495862, track=0x78858e, frost=0xabb8c0;

function crossSection(x,t) {
  const offset=x-portalX, span=Math.abs(offset);
  const y=10.7+t*(56.9-0.053*span+3.4*Math.cos(offset*.041));
  const z=514+offset*offset*.00051+t*(49.7+7.6*Math.cos(offset*.024));
  return v(x,y,z);
}

function farWall(scene, plating, bars, lamps) {
  const rand=random(9228), vertices=[], shades=[];
  const panelColors=[0x353f46,0x39434c,0x424d56,0x46525b,0x46515a,0x3c454f];
  const pigment=new THREE.Color();
  function face(a,b,c,d) {
    const color=panelColors[Math.floor(rand()*panelColors.length)];
    for(const p of [a,c,b,a,d,c]) {
      vertices.push(p.x,p.y,p.z);
      pigment.setHex(color).multiplyScalar(.90+rand()*.19);
      shades.push(pigment.r,pigment.g,pigment.b);
    }
  }
  for(let row=0;row<11;row++) {
    const low=row/11, high=(row+1)/11;
    for(let col=0;col<63;col++) {
      const x=-319+col*7.72, right=x+7.805, middle=x+3.85, dist=Math.abs(middle-portalX);
      const crown=.69+.23*Math.sqrt(Math.max(0,1-(dist/14)**2));
      if(dist<14.5 && low>.31 && low<crown) continue;
      const a=crossSection(x,low), b=crossSection(right,low), c=crossSection(right,high), d=crossSection(x,high);
      face(a,b,c,d);
      if((col+row)%3===1) bars.span(d.clone().add(v(0,0,-.37)),c.clone().add(v(0,0,-.37)),.29,.73,0x586571);
      if(row%3===0 && col%3===1) {
        const q=a.clone().lerp(c,.45);
        bars.add(q.x,q.y,q.z-.4,.71,.26,.36,0x758393);
        if(row%2===0) lamps.add(q.x,q.y+.08,q.z-.59,.41,.13,.06,0xb7d1dc);
      }
    }
  }
  const geo=new THREE.BufferGeometry(), surface=steel(0xffffff,.33,.76);
  geo.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
  geo.setAttribute('color',new THREE.Float32BufferAttribute(shades,3));
  geo.computeVertexNormals();
  surface.vertexColors=true;
  surface.side=THREE.DoubleSide;
  mesh(scene,geo,surface);

  const arch=(a)=>v(portalX+14.5*Math.cos(a),44.5+14.68*Math.sin(a),550.4+13*Math.sin(a));
  for(let i=0;i<26;i++) {
    const a=arch(i*Math.PI/26), b=arch((i+1)*Math.PI/26);
    plating.span(a,b,1.92,3.16,0x65727b);
    bars.span(a.clone().add(v(0,.13,-1.66)),b.clone().add(v(0,.13,-1.66)),.64,.49,0xa2aeb4);
    if(i%3===0) bars.add(a.x,a.y,a.z-1.37,.48,.79,1.03,0x525e68);
  }
  for(const side of [-1,1]){
    const xx=portalX+side*14.5;
    const low=v(xx,27.7,534.9), high=v(xx,44.5,550.4);
    plating.span(low,high,2.13,2.49,0x65707a);
    bars.span(low.clone().add(v(0,0,-1.43)),high.clone().add(v(0,0,-1.43)),.64,.56,0x8696a0);
  }
  plating.add(portalX,46.9,562.1,28.5,35.0,3.4,0x202a34,0,0,.027);
  for(let j=0;j<8;j++) {
    bars.add(portalX,30.4+j*3.23,560.18,26.1,.40,.62,0x475460);
  }
  for(let x=-299;x<170;x+=11.2) {
    const a=crossSection(x,1), b=crossSection(x+11.24,1);
    plating.span(a.clone().add(v(0,.58,.43)),b.clone().add(v(0,.58,.43)),2.35,2.72,0x596771);
    bars.span(a.clone().add(v(0,1.78,1.1)),b.clone().add(v(0,1.78,1.1)),.43,1.97,0xa4b0b9);
    if(Math.abs(x-portalX)>19) {
      const q=a.clone().lerp(b,.5);
      plating.add(q.x,q.y+2.6,q.z+4.18,6.1,4.32,7.41,0x4a5762);
      if(x%19<0) lamps.add(q.x,q.y+1.17,q.z-1.2,.33,.12,.21,0xd17154);
    }
  }
}

function serviceDeck(plating,bars,tubes,lamps) {
  const colors=[0x4e5860,0x546068,0x45515d,0x69767e,0x495761,0x4d565d];
  const rng=random(847);
  for(let z=268;z<567;z+=3.55) {
    const x=deckX(z), y=deckY(z), pitch=Math.atan2(deckY(z+1)-deckY(z-1),2);
    const yaw=Math.atan2(deckX(z+1)-deckX(z-1),2), near=1-smooth(379,495,z);
    const width=lerp(23.8,12.8,near);
    plating.add(x,y-.25,z,width,.91,3.60,colors[Math.floor(rng()*colors.length)],-pitch,yaw);
    for(const s of [-1,1]) {
      const edge=x+s*width*.48;
      plating.add(edge,y+.61,z,.84,1.78,3.62,dark,-pitch,yaw);
      bars.add(edge,y+1.39,z,1.13,.31,3.61,0xa6b3b9,-pitch,yaw);
      bars.add(edge-s*.93,y+.41,z,.31,.27,3.56,track,-pitch,yaw);
      bars.add(x+s*2.16,y+.50,z,.27,.13,3.61,0x92a1a7,-pitch,yaw);
      bars.add(x+s*3.26,y+.43,z,.26,.21,3.62,0x9ba8ad,-pitch,yaw);
      if(Math.floor(z/3.55)%3!==0) {
        bars.add(edge-s*1.51,y+.285,z,.60,.166,1.45,0xb1bcc0,-pitch,yaw);
        bars.add(edge,y+.65,z,.87,.38,.37,0x6d7982);
      }
      if(z%10.65<3.55) {
        plating.add(x+s*width*.33,y-.55,z,1.42,2.89,.93,0x596770);
        lamps.add(edge-s*.07,y+1.02,z,.95,.09,.18,z%31.9<10.65?0xff734e:0xa1bfd6);
      }
    }
    if(z%7.1<3.55) for(let q=0;q<8;q++) {
      bars.add(x+(q-3.5)*width*.10,y+.32,z+.12,width*.077,.16,.19,colors[q%colors.length],-pitch,yaw);
    }
  }
  for (const p of gateLights) {
    const y=deckY(p.z)+.56;
    plating.add(p.x,(p.y+y)*.5,p.z+.43,.41,p.y-y,1.21,0x2f3842);
    plating.add(p.x,p.y+.04,p.z+.36,1.46,1.53,1.21,0x343b43);
    plating.add(p.x,p.y+.64,p.z-.04,1.64,.26,1.54,0x43464a);
    bars.add(p.x,p.y+.04,p.z-.268,1.21,1.20,.15,0x80504c);
    lamps.add(p.x,p.y,p.z-.35,.47,.56,.11,0xff3a25);
    lamps.add(p.x+.31,p.y+.348,p.z-.35,.26,.14,.10,0xff6641);
    lamps.add(p.x-.291,p.y+.348,p.z-.35,.21,.14,.10,0xec5538);
    tubes.span(v(p.x,p.y-1.18,p.z+.34),v(p.x+1.27,y-1.08,p.z+5.1),.18,.19,0x63707b);
  }
}

function coolingBasin(armor,bars,tubes,lamps,heightAt) {
  const rand=random(6302);
  for(const [x,z,sx,sz,y,yaw] of [[-108,399,29,50,19.3,.10],[-111,466,28,40,22.4,.19],
    [-168,414,48,75,15.7,-.26],[-135,487,44,61,22.5,-.29],[-208,459,37,61,17.3,-.12],
    [-24,437,49,70,21.3,.32],[-11,482,58,73,26.0,.34],[32,433,26,67,30.1,.19],
    [-17,379,45,75,24.7,.11],[-127,351,37,60,18.76,-.30],[-153,360,47,60,15.67,-.16]]) {
    armor.add(x,y-2.4,z,sx,4.9,sz,0x56636f,.045,yaw);
    const count=Math.floor(sx/4.3);
    for(let i=0;i<count;i++){
      const along=(i-(count-1)*.5)*4.2, q=x+Math.cos(yaw)*along, p=z-Math.sin(yaw)*along;
      const len=sz*(.70+rand()*.22);
      armor.add(q,y+.75,p,3.40,1.72,len,0x4f5d68,-.031,yaw);
      bars.add(q,y+1.71,p,3.50,.41,len*.97,i%3===2?0x96a4af:frost,-.031,yaw);
      tubes.add(q,y-2.38,p+len*.51,2.51,7.05,2.51,0x677783,Math.PI/2,yaw);
      for(let n=0;n<6;n++){
        const dz=(n-2.5)*len/6;
        bars.add(q+Math.sin(yaw)*dz,y+1.91,p+Math.cos(yaw)*dz,3.36,.17,.31,0x5d6c77,0,yaw);
        if((i+n)%4===0) lamps.add(q+Math.sin(yaw)*dz,y+1.10,p+Math.cos(yaw)*dz,.19,.15,.19,0xdb8058);
      }
    }
  }
  for(const [s,offset,start,span] of [[1,42,355,181],[-1,126,356,157],[-1,191,405,137],[1,87,387,138]]) {
    const count=21;
    for(let j=0;j<count;j++){
      const t=j/count, q=(j+1)/count;
      const point=(u)=>v(portalX+s*(offset+20*(1-u)),11+44*u,start+span*u);
      const a=point(t),b=point(q);
      tubes.span(a,b,1.44,1.49,0x647481);
      bars.span(a.clone().add(v(1.37,-.25,0)),b.clone().add(v(1.37,-.25,0)),.65,.71,0x9eafb9);
      bars.span(a.clone().add(v(-1.51,-.14,0)),b.clone().add(v(-1.51,-.14,0)),.64,.75,0x8a9ca7);
      if(j%4===0){
        const ground=heightAt(a.x,a.z);
        bars.add(a.x,(a.y+ground)*.5,a.z,.52,Math.abs(a.y-ground),1.2,0x535f68);
      }
    }
  }
}

function apron(armor,bars,tubes,lamps) {
  const colors=[0x34414d,0x3c4854,0x465460,0x46525d,0x4c5863];
  for(const [x,z,y,wide,deep,yaw] of [[-15,339,43,43,72,.026],[-25,388,37,35,59,-.24],
    [-8,286,49,32,58,.05],[-34,318,37.5,31,49,.11],[-139,285,18.51,48,35,-.32],
    [-102,310,29.6,17,32,.25],[-47,287,33,18,42,.30],[-52,366,32.2,20,39,-.18]]) {
    for(let tier=0;tier<4;tier++){
      const top=y+(tier-2)*2.2, w=wide*(1-tier*.09);
      armor.add(x+tier*1.45,top,z+tier*1.19,w,2.47,deep-tier*1.08,colors[tier],-.039,yaw,.065);
      const offset=.48*w;
      bars.add(x-offset+tier*1.44,top+1.23,z-tier*.54,.8,.32,deep-tier*1.21,colors[4],-.039,yaw,.065);
      for(let j=0;j<Math.floor(deep/4.95);j++){
        const qz=z-deep*.45+j*4.63, qx=x-offset+tier*1.46+Math.sin(yaw)*(qz-z);
        if(j%3===0 || tier===2) lamps.add(qx-.39,top+.32,qz,.14,.14,.43,j%4?0xadbecd:0xe97459);
        if(j%4===1) bars.add(qx,top+1.21,qz,.92,.27,1.56,frost);
      }
    }
  }
  const cross=[
    [v(15,44.8,324),v(-109,27.8,370),4.2],
    [v(12,42.2,297),v(-122,31.6,328),5.44],
    [v(-29,50.3,399),v(-140,37.7,446),4.63],
    [v(-7,46.6,274),v(-100,36.2,288),2.81],
    [v(-42,49.0,327),v(-103,41.6,392),3.14]
  ];
  for(const [a,b,w] of cross) {
    const side=b.clone().sub(a).cross(v(0,1,0)).normalize().multiplyScalar(w*.47);
    for(const s of [-1,1]) {
      const start=a.clone().addScaledVector(side,s), end=b.clone().addScaledVector(side,s);
      bars.span(start,end,.93,1.06,0x4f5d6a);
      tubes.span(start.clone().add(v(0,.63,0)),end.clone().add(v(0,.63,0)),.35,.38,0x81929e);
      const pieces=Math.floor(start.distanceTo(end)/4.18);
      for(let j=0;j<pieces;j++) {
        const p=start.clone().lerp(end,j/pieces), q=start.clone().lerp(end,(j+1)/pieces).add(v(0,-2.17,0));
        bars.span(p,q,.43,.49,0x52616e);
        if(s===1) bars.span(p,p.clone().addScaledVector(side,-2),.39,.47,0x768691);
        if(j%5===2) {
          bars.span(p,p.clone().setY(1.66),.57,.82,0x4a555f);
          bars.add(p.x,1.66,p.z,1.41,1.37,1.64,0x697783);
        }
        if(j%4===0) lamps.add(p.x,p.y+.061,p.z,.27,.17,.34,0xe88960);
      }
    }
  }
}

function fuelTowers(scene,armor,tubes,lamps,heightAt) {
  const drums=new Pieces(new THREE.CylinderGeometry(.5,.5,1,11),steel(0xffffff,.46,.58));
  const rng=random(8192);
  for(const [x,z,w,h,seed] of [[28,434,32,102,2],[54,469,39,128,4],[62,562,45,150,6],[78,495,34,124,8]]) {
    const ground=heightAt(x,z);
    for(let i=0;i<13;i++) {
      const y=ground+(i+.5)*h/13, rad=w*(1-.42*i/13);
      drums.add(x,y,z,rad,h/13+.23,rad*.90,i%4===1?0x526272:0x3f4d59,0,seed*.16);
      drums.add(x,y+h/26,z,rad*(1.021+rng()*.031),.74,rad*.93,0x637382,0,seed*.16);
      for(let slot=0;slot<10;slot++){
        const a=slot*TAU/10, qx=x+Math.cos(a)*rad*.47,qz=z+Math.sin(a)*rad*.43;
        armor.add(qx,y,qz,.49,h/15,.52,0x4e606d,0,-a);
        if((slot+i)%5===2) lamps.add(qx,y+.71,qz,.30,.21,.31,0xeb8768);
      }
    }
    tubes.span(v(x+w*.32,ground+3,z+w*.34),v(x+w*.23,h*.76+ground,z+w*.25),1.37,1.38,0x526271);
  }
  drums.mesh(scene);
}

export function buildEngineBase(scene,heightAt) {
  const armor=new Pieces('box',steel(0xffffff,.42,.63));
  const bars=new Pieces('box',steel(0xffffff,.53,.54));
  const tubes=new Pieces('cylinder',steel(0xffffff,.55,.53));
  const lamps=new Pieces('box',emissive(0xffffff,3.1));
  farWall(scene,armor,bars,lamps);
  coolingBasin(armor,bars,tubes,lamps,heightAt);
  serviceDeck(armor,bars,tubes,lamps);
  apron(armor,bars,tubes,lamps);
  fuelTowers(scene,armor,tubes,lamps,heightAt);
  for(const group of [armor,bars,tubes,lamps]) group.mesh(scene);
}
