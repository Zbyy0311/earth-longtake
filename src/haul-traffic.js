import * as THREE from 'three';
import { channelTrack, lerp, smooth, v } from './core.js';
import { haulTruckRoutes, transportPlane } from './haul-survey.js';
import { groundCoverage, groundElevation, groundOrigin, groundSpacing } from './haul-ground-data.js';

const surveyTime = 6.25;
export const STAGE1_JOIN_START = 6.48;
export const STAGE1_FLAT_Y = 45.0;
const [elevation, eastGrade, northGrade] = transportPlane;
const basis = new THREE.Matrix4();
const forward = v(0,0,0), up = v(0,0,0), right = v(0,0,0);
const baseHeight = (x,z) => elevation+(x+47)*eastGrade+(z-97)*northGrade;

export const transportLanes = haulTruckRoutes.map(([x,z,heading,speed,size,grade])=>({
  x, z, heading, speed, size,
  dx: Math.sin(heading), dz: Math.cos(heading),
  grade: channelTrack(grade)
}));

const surveyedLead = transportLanes[0];
const openingDistance = (STAGE1_JOIN_START - surveyTime) * surveyedLead.speed;
const legacyOrigin = v(surveyedLead.x + openingDistance * surveyedLead.dx, STAGE1_FLAT_Y,
  surveyedLead.z + openingDistance * surveyedLead.dz);
const origin = v(-10, STAGE1_FLAT_Y, 96);
const heading = THREE.MathUtils.degToRad(-18.4);
const forwardAxis = v(Math.sin(heading), 0, Math.cos(heading));
const rightAxis = v(forwardAxis.z, 0, -forwardAxis.x);
const vertical = v(0, 1, 0);
const legacyRotation = new THREE.Quaternion().setFromAxisAngle(vertical, heading - surveyedLead.heading);

export const stage1Frame = {
  origin, forward: forwardAxis, right: rightAxis, legacyOrigin, legacyRotation,
  quaternion: new THREE.Quaternion().setFromAxisAngle(vertical, heading),
  along(x, z) {
    return (x - origin.x) * forwardAxis.x + (z - origin.z) * forwardAxis.z;
  },
  side(x, z) {
    return (x - origin.x) * rightAxis.x + (z - origin.z) * rightAxis.z;
  },
  point(along, side, height = 0) {
    const point = origin.clone().addScaledVector(forwardAxis, along).addScaledVector(rightAxis, side);
    point.y += height;
    return point;
  },
  fromLegacy(point) {
    return point.clone().sub(legacyOrigin).applyQuaternion(legacyRotation).add(origin);
  }
};

export const leadLane = {
  ...surveyedLead, heading,
  x: origin.x - openingDistance * forwardAxis.x,
  z: origin.z - openingDistance * forwardAxis.z,
  dx: forwardAxis.x, dz: forwardAxis.z
};

export function transportPoint(lane,t,out) {
  const distance = (t-surveyTime)*lane.speed;
  const x = lane.x+distance*lane.dx, z = lane.z+distance*lane.dz;
  // Dead-flat y=45.0m quarry floor across Stage 1 (0.00-6.80s): zero +6.3 deg fake wall tilt, zero -1.25m grade ditch!
  const flatBlend = lane === leadLane ? 1 - smooth(6.75, 7.45, t) : 0;
  const y = lerp(baseHeight(x,z)+lane.grade(t)[0], STAGE1_FLAT_Y, flatBlend);
  return out.set(x,y,z);
}

export function transportOrientation(lane,t,out) {
  // Dead-flat world-up orientation across Stage 1 (0.00-6.80s), tapering cleanly after Stage 1
  const slopeBlend = lane === leadLane ? smooth(6.75, 7.45, t) : 1;
  const delta = lane.grade(t+.025)[0]-lane.grade(t-.025)[0];
  const rise = slopeBlend * (eastGrade*lane.dx+northGrade*lane.dz+delta/(lane.speed*.05));
  forward.set(lane.dx,rise,lane.dz).normalize();
  up.set(-eastGrade*slopeBlend,1,-northGrade*slopeBlend);
  right.crossVectors(up,forward).normalize();
  up.crossVectors(forward,right);
  return out.setFromRotationMatrix(basis.makeBasis(right,up,forward));
}

function surveyedGround(x,z,older,exposed) {
  const column=(x-groundOrigin[0])/groundSpacing;
  const row=(z-groundOrigin[1])/groundSpacing;
  const ix=Math.floor(column), iz=Math.floor(row);
  if(ix<0 || iz<0 || ix>=groundElevation[0].length-1 || iz>=groundElevation.length-1) return older;
  const u=column-ix, w=row-iz;
  const sample=grid=>lerp(
    lerp(grid[iz][ix],grid[iz][ix+1],u),
    lerp(grid[iz+1][ix],grid[iz+1][ix+1],u),w);
  return lerp(older,sample(groundElevation),sample(groundCoverage)*.01*exposed);
}

export function stage1PadBlend(x,z) {
  const along = stage1Frame.along(x, z), side = stage1Frame.side(x, z);
  return smooth(-36,-22,side)*(1-smooth(32,86,side))
    *smooth(-213,-165,along)*(1-smooth(55,108,along));
}

export function transportHeight(x,z,fallback) {
  const yard=smooth(-79,-62,x)*(1-smooth(2,42,x))*
    smooth(52,78,z)*(1-smooth(158,199,z));
  let offset=0, coverage=yard, sum=0, crown=0;
  for (const lane of transportLanes) {
    const a=x-lane.x, b=z-lane.z;
    const t=surveyTime+(a*lane.dx+b*lane.dz)/lane.speed;
    const distance=Math.abs(a*lane.dz-b*lane.dx);
    const along=(lane===transportLanes[1] ? smooth(6.8,7.4,t) : smooth(-1.9,-.75,t))*(1-smooth(8.0,9.7,t));
    const width=lane===surveyedLead?24:10;
    const blend=(1-smooth(lane.size*4.75,width,distance))*along;
    const local=(1-smooth(lane.size*4.0,6.5,distance))*along;
    coverage=Math.max(coverage,blend);
    crown=Math.max(crown,(1-smooth(lane.size*1.9,1.2+lane.size*5.7,distance))*along);
    offset+=lane.grade(t)[0]*local;
    sum+=local;
  }
  const grade=lerp(fallback,baseHeight(x,z)+offset/Math.max(1,sum),coverage);
  const apron=smooth(-78,-61,x)*(1-smooth(-2,26,x))*
    smooth(68,86,z)*(1-smooth(151,176,z));
  return surveyedGround(x,z,grade,1-Math.max(crown,.94*apron));
}
