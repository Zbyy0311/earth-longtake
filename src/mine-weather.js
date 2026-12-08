import * as THREE from 'three';
import { random } from './core.js';

export function driftingSnow(scene) {
  const rand = random(81273), points = new Float32Array(3200 * 3);
  for (let i = 0; i < points.length; i++) points[i] = rand() * 126;
  const buffer = new THREE.BufferGeometry();
  buffer.setAttribute('position', new THREE.BufferAttribute(points, 3));
  const material = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: { clock: { value: 0 }, resolution: { value: 626 }, abundance: { value: 1 } },
    vertexShader: `
      uniform float clock,resolution,abundance; varying float opacity;
      void main() {
        vec3 at = mod(position + vec3(clock*13.5,-clock*2.7,clock*2.4) - cameraPosition + 63.0, 126.0)
          + cameraPosition - 63.0;
        vec4 mv = viewMatrix * vec4(at,1.0);
        gl_Position = projectionMatrix * mv;
        float dist = max(1.0,-mv.z);
        gl_PointSize = clamp(resolution * (.052 + mod(position.z,.077)) / dist, .5, 8.0);
        opacity = abundance * smoothstep(1.4,5.0,dist) * (1.0-smoothstep(28.0,54.0,dist)) * (.22+mod(position.x,.45));
      }`,
    fragmentShader: `
      varying float opacity;
      void main() {
        vec2 p = gl_PointCoord-.5;
        p=vec2(p.x*.72+p.y*.69,-p.x*.69+p.y*.72);
        float a = (1.0-smoothstep(.05,.52,length(p*vec2(2.8,.78)))) * opacity;
        gl_FragColor = vec4(.79,.88,.98,a);
      }`
  });
  const snow = new THREE.Points(buffer, material);
  snow.frustumCulled = false;
  scene.add(snow);
  return material.uniforms;
}

