"""A three-dimensional softly regularized visual hull constrains cloud *boundary only*. Voxel indices stay wholly independent of camera in final render. Shadows and RGB are solved separately. Every camera is clipped by actual known surface depths."""
from pathlib import Path
import numpy as np,json
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.special import expit
p=Path(__file__).parent
B=np.load(p/'V27_r18_cumulus_density.npz');raw=B['density'];st=float(B['spacing']);ori=B['origin'];A=np.load(p/'cold_ice_stable.npz');st2=float(A['spacing']);stable=A['density'];o2=A['origin'];shape=raw.shape
C={int(k):v for k,v in json.loads((p/'remote_view_cams.json').read_text()).items()};Z={int(k):np.array(v,dtype='float32').reshape(17,28) for k,v in json.loads((p/'remote_opaque_depths.json').read_text()).items()};S=json.loads((p/'measured_ridge_contours.json').read_text());dx=S['x'];sy={int(n):v for n,v in S['top'].items()}
def ramp(a,b,v):
 s=np.clip((v-a)/(b-a),0,1);return s*s*(3-2*s)
out=np.zeros_like(raw);outline=np.zeros_like(raw);confidence=np.zeros_like(raw);available=np.zeros_like(raw);blank=np.zeros_like(raw)
def proj(n,G):
 M=np.array(C[n]['VP'],np.float32);eye=np.array(C[n]['cam'],np.float32);P=G@M[:,:3].T+M[:,3];w=P[:,3].copy();w[np.abs(w)<.0001]=.0001;u=.5+.5*P[:,0]/w;v=.5-.5*P[:,1]/w;dep=np.linalg.norm(G-eye,axis=1);cap=map_coordinates(Z[n],np.stack([(v-.025)*16/.95,(u-.015)*27/.97]),order=1,mode='nearest',prefilter=False)
 vis=(w>1)&(u>-.018)&(u<1.018)&(v>-.024)&(v<1.045);wgt=vis*ramp(-18,18,cap-dep)*ramp(31,81,dep);return u,v,dep,wgt
rng=np.random.default_rng(45763)
for ix in range(0,shape[0],5):
 dims=(min(5,shape[0]-ix),shape[1],shape[2]);coords=np.moveaxis(np.indices(dims,dtype='float32'),0,-1);coords[...,0]+=ix;g0=(coords*st+ori).astype('float32');G=g0.reshape(-1,3);x,y,z=G.T;N=len(G);Q=np.zeros(N);count=np.zeros(N);above=np.zeros(N);maxbad=np.zeros(N);neigh=np.zeros(N)
 for n in [618,620,622,624,626,628,630]:
  u,v,dep,ok=proj(n,G);delta=v-np.interp(u,dx,sy[n]);wf=(1.7 if n in [620,628] else .76 if n in [618,630] else .66);ok*=wf
  count+=ok;Q+=ok*expit((delta+.018)/.041);above+=ok*ramp(-.085,-.019,-delta);maxbad=np.maximum(maxbad,ok*ramp(.048,.14,-delta));neigh+=ok*np.exp(-(delta/.09)**2)
 # Reject evidence directly above source ridge, retain a transitional envelope in ambiguous 3D locations.
 prob=np.divide(Q,count,out=np.zeros_like(Q),where=count>.001);bad=np.divide(above,count,out=np.zeros_like(Q),where=count>.001)
 weight=ramp(.50,.86,prob)*(.97-.46*ramp(.75,1.58,maxbad));unk=(1.-ramp(.15,.80,count))*.092;hull=np.maximum(unk,weight)
 # Sparse original technical volume is a metric prior; only use where 3D hull permits. Broad turbulent base absorbs earth visible through the edge.
 prior=map_coordinates(stable,np.moveaxis((G-o2)/st2,-1,0),order=1,mode='constant',cval=0,prefilter=False)
 glob=(np.sin(x*.042+np.sin(y*.027+z*.034))* .33+np.cos(y*.051-z*.033)*.34+np.cos(z*.063+x*.012-y*.021)*.33)
 hh=ramp(.5,.84,prob+.082*glob)*ramp(1.4,3.6,count)
 # World-space atmospheric mixing exists above the lip, not around moving camera. Native billows + small atmospheric substrate.
 distance_shape=np.exp(-.5*((x+1275)/355)**2-.5*((y-700)/176)**2-.5*((z-347)/185)**2)
 K=.119*.032*hh*distance_shape*ramp(-.08,.88,prob)*(1+.48*glob)
 # Limit cross-basin bleed rigorously: native cloud never touches the camera or the much earlier terrain behind the extraction bents.
 safe=ramp(152,246,z)*ramp(238,346,y)*ramp(256,319,z+.29*(y-645));guard=np.zeros(N)
 for n in [347,450,504,528,552,576]:
  u,v,d,ok=proj(n,G);guard=np.maximum(guard,ok)
 safe*=1.-.98*ramp(.02,.98,guard);sdf=(raw[ix:ix+dims[0]].reshape(-1)*1.09+prior*.65)*hull+K;out[ix:ix+dims[0]]=(safe*sdf).reshape(dims);outline[ix:ix+dims[0]]=hh.reshape(dims);confidence[ix:ix+dims[0]]=prob.reshape(dims);available[ix:ix+dims[0]]=count.reshape(dims)
# Spatial regularization removes ray discretization but not 20–100m physically resolved lobes.
out=out*.52+.48*gaussian_filter(out,(1.15,1.15,.95));out[out<.000035]=0;np.savez_compressed(p/'V27_r20_cumulus_density.npz',density=out,origin=ori,spacing=st)
print('sculpted native cells',int((out>0).sum()),'mass R18/R20',raw.sum(),out.sum(),'peak',out.max());

