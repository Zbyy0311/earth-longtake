import * as THREE from 'three';
import { fbm, glslNoise, mesh } from './core.js';

export function rockFace(world, area, grade, colorBias=1) {
  const [x,z,width,depth,cols,rows]=area;
  const land=new THREE.PlaneGeometry(width,depth,cols,rows).rotateX(-Math.PI/2).translate(x,0,z);
  const points=land.attributes.position;
  for(let i=0;i<points.count;i++) points.setY(i,grade(points.getX(i),points.getZ(i)));
  land.computeVertexNormals();
  const frost=new THREE.MeshStandardMaterial({ color:0xffffff,metalness:.046,roughness:.91 });
  frost.onBeforeCompile=program=>{
    program.uniforms.stoneBrightness={value:colorBias};
    program.vertexShader=program.vertexShader
      .replace('#include <common>','#include <common>\nvarying vec3 soil, slope;')
      .replace('#include <begin_vertex>','#include <begin_vertex>\nsoil=position; slope=normal;');
    program.fragmentShader=program.fragmentShader
      .replace('#include <common>',`#include <common>\nvarying vec3 soil,slope; uniform float stoneBrightness;\n${glslNoise}`)
      .replace('#include <color_fragment>',`#include <color_fragment>
        vec3 p=soil*vec3(.96,.83,1.01);
        float ledge=clamp(normalize(slope).y,0.0,1.0);
        float broad=fb(p*.027+21.0);
        float detail=fb(p*.17+vec3(5.7,4.0,2.1));
        float grit=noise3(p*1.82);
        float chips=noise3(p*6.9);
        float rockMask = broad*.64+detail*.42+(1.0-ledge)*.64+(grit-.5)*.15;
        float terraceSnow=1.0-smoothstep(.23,.65,abs(fract((soil.z-.31*soil.x)/14.85)-.5)*2.0);
        float bank=1.0-smoothstep(-25.0,-8.0,soil.x);
        float ridge=fb(p*vec3(.155,.083,.137)+19.0);
        float drift=bank*smoothstep(.24,.62,ridge)*(.77+.23*terraceSnow);
        float stone=smoothstep(.43,.67,rockMask)*(1.0-drift*.91);
        vec3 snow=mix(vec3(.325,.398,.475),vec3(.83,.88,.925),detail*.77+grit*.19+drift*.37);
        vec3 scree=mix(vec3(.048,.064,.082),vec3(.24,.29,.355),detail*.66+grit*.30);
        diffuseColor.rgb=mix(snow,scree,stone)*(.78+chips*.28)*stoneBrightness;
      `);
  };
  const object=mesh(world,land,frost);
  object.castShadow=false;
  return object;
}

export function facetedSurface(world, positions, sections, color) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions.flatMap(p=>p.toArray()),3));
  geometry.setIndex(sections.flat());
  geometry.computeVertexNormals();
  return mesh(world,geometry,color);
}

export function ridgeHeight(x,z,stretch=1) {
  const rock=fbm(x*.027+12.3,z*.034-11.1);
  const cleft=1-Math.abs(2*fbm(x*.054+29.0,z*.041)-1);
  return stretch*(10.6*(rock-.48)+7.2*cleft**4.2);
}

