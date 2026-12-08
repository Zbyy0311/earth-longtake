import { glslNoise } from './core.js';

export const engineCloudFragment = `
  varying vec2 tex;
  uniform sampler2D depthMap;
  uniform mat4 inverseProjection, cameraWorld;
  uniform vec3 eye;
  uniform float clock;
  ${glslNoise}

  float cloud(vec3 p) {
    float r = length(p.xz);
    float bank = smoothstep(83.0,111.0,r)*(1.0-smoothstep(472.0,690.0,r));
    float well = exp(-pow((r-106.0)*.080,2.0));
    p.xz -= vec2(2.7,1.47)*(clock-26.0);
    float big = noise3(p*vec3(.023,.035,.025)+20.3);
    float medium = noise3(p*vec3(.064,.075,.068)-11.8);
    float fine = noise3(p*.17+32.61);
    float detail = noise3(p*.38+38.1);
    float foreground = smoothstep(.12,.97,dot(normalize(p.xz+vec2(.001)),normalize(vec2(-.64,.76))))*well;
    float level = 15.0 +(big-.49)*55.0 + well*12.0 + foreground*16.0;
    float ceiling = 1.0-smoothstep(.10,1.0,abs(p.y-level)/32.5);
    float filling = big*.485 + medium*.275 + fine*.15 + detail*.086 + ceiling*.22 + well*.055
      + foreground*.071;
    float heightFade = smoothstep(-14.0,-.5,p.y)*(1.0-smoothstep(39.0,58.0,p.y));
    return smoothstep(.48,.72,filling)*heightFade*(bank + .23*well)*ceiling;
  }

  void main() {
    vec4 farPoint = inverseProjection * vec4(tex*2.0-1.0,1.0,1.0);
    vec3 direction = normalize(mat3(cameraWorld)*(farPoint.xyz/farPoint.w));
    float depth = texture2D(depthMap,tex).r;
    vec4 solid = inverseProjection*vec4(tex*2.0-1.0,depth*2.0-1.0,1.0);
    float farClip = min(760.0,length(solid.xyz/solid.w));
    float dy = abs(direction.y)<.001 ? -0.001 : direction.y;
    float low = (-14.0-eye.y)/dy, high = (59.0-eye.y)/dy;
    float start = max(0.0,min(low,high)), finish = min(farClip,max(low,high));
    float stepLength = (finish-start)/33.0;
    if (stepLength <= 0.0) { gl_FragColor=vec4(0.0); return; }
    float offset = hash3(vec3(floor(gl_FragCoord.xy),.13))*.77+.10;
    vec4 accum = vec4(0.0);
    vec3 sun = normalize(vec3(-.62,.73,.26));
    for (int i=0;i<33;i++) {
      vec3 p=eye+direction*(start+(float(i)+offset)*stepLength);
      float density = cloud(p);
      if (density>.009) {
        float occlusion = .58*cloud(p+sun*6.5)+.31*cloud(p+sun*13.3)+.11*cloud(p+sun*23.7);
        float highlight = exp(-occlusion*4.9)*(.55+smoothstep(-1.0,53.0,p.y)*.39);
        vec3 lit = mix(vec3(.016,.031,.066),vec3(.42,.49,.63),pow(highlight,1.15));
        float fire = exp(-pow((length(p.xz)-88.0)*.037,2.0)-max(0.0,p.y-11.0)*.042);
        lit += vec3(.34,.127,.049)*fire*.73;
        float alpha = (1.0-exp(-density*stepLength*.27))*(1.0-accum.a);
        accum.rgb += lit*alpha;
        accum.a += alpha;
        if (accum.a > .986) break;
      }
    }
    gl_FragColor=accum;
  }
`;
