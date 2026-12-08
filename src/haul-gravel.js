import { Pieces, TAU, lerp, noise, random, smooth, steel } from './core.js';
import { gravelBeds } from './haul-gravel-data.js';

const beds=gravelBeds.map(bed=>({...bed,rows:bed.heights.length/bed.width}));

export function sampleGravel(x,z) {
  let height=0, amount=0, weight=0;
  for(const bed of beds) {
    const u=(x-bed.x)/bed.step, v=(z-bed.z)/bed.step;
    if(u<0 || v<0 || u>=bed.width-1 || v>=bed.rows-1) continue;
    const column=Math.floor(u), row=Math.floor(v);
    const a=row*bed.width+column, b=a+bed.width;
    const across=u-column, along=v-row;
    const sample=values=>lerp(lerp(values[a],values[a+1],across),lerp(values[b],values[b+1],across),along);
    const coverage=sample(bed.coverage)*.01;
    const support=coverage*coverage;
    height+=sample(bed.heights)*support;
    weight+=support;
    amount=Math.max(amount,coverage);
  }
  return weight>0?[height/weight,amount]:null;
}

export function gravelGrade(x,z,base,bed) {
  if(!bed) return base;
  const [surface,coverage]=bed;
  const roughness=(noise(x*6.78+7.62,z*8.03)-.48)*.105;
  return lerp(base,surface+roughness-.047,smooth(.055,.88,coverage));
}

export function buildGravelBeds(parent,heightAt) {
  const rubble=new Pieces('rock',steel(0xffffff,.084,.92));
  const mix=[0x353c43,0x454b51,0x5b6670,0x76818a,0xa6adb1,0x535d64,0x424b53];
  const rand=random(418627);
  for(const bed of beds) {
    for(let i=0;i<bed.rows-1;i++) for(let j=0;j<bed.width-1;j++) {
      const weight=bed.coverage[i*bed.width+j]*.01;
      if(weight<.25) continue;
      const count=Math.round(22*weight*weight);
      for(let k=0;k<count;k++) {
        const x=bed.x+(j+rand())*bed.step, z=bed.z+(i+rand())*bed.step;
        const size=.024+rand()**3.35*.16;
        const y=heightAt(x,z)+size*.16;
        rubble.add(x,y,z,size*(1.12+rand()*.43),size*(.45+rand()*.38),size*(.68+rand()*.68),
          mix[Math.floor(rand()*mix.length)],rand()*.24,rand()*TAU,rand()*.54);
      }
    }
  }
  const surface=rubble.mesh(parent);
  surface.name='Surveyed gravel';
  surface.castShadow=false;
}
