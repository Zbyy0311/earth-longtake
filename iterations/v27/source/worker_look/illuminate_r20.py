"""Native ice irradiation, independent of camera. Separate daylight scattering behind denser opaque dust; physical distance integrals at 12m, sampled into both grids."""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
p=Path(__file__).parent;B=np.load(p/'V27_r20_grounded_density.npz');A=np.load(p/'terminal_vapor_stable.npz')
def ss(a,b,v):
 t=np.clip((v-a)/(b-a),0,1);return t*t*(3-2*t)
def sam(arr,origin,step,q):
 return map_coordinates(arr,np.moveaxis((q-origin)/step,-1,0),order=1,mode='constant',cval=0,prefilter=False)
st=float(B['spacing']);ori=B['origin'].astype('float32');st2=float(A['spacing']);ori2=A['origin'].astype('float32')
cold=B['density'];X,Y,Z=[x*st+o for x,o in zip(np.ogrid[tuple(slice(d) for d in cold.shape)],ori)]
# Below earlier basin's snow-surface crest there is no independent pre-engine cloud; don't double-count ground air.
cold*=ss(167,215,Z)*ss(218,282,Y)
rho=A['density'].astype('float32')
def illuminate(pos):
 x,y,z=pos.T
 # Beam climbs through the terminal and leans downwind away from the depot; physical radius expands with height.
 sl=ss(285,830,z);cx=-1297.-66*sl;cy=696.-177*sl;tz=np.clip(z+130.,378,1190);src=np.c_[cx,cy,tz];vec=src-pos;dst=np.linalg.norm(vec,axis=1);dirs=vec/np.maximum(dst,1.)[:,None]
 def shadow(dirs,length,k):
  tau=np.zeros(len(pos),np.float32);ds=length/k
  for it in range(k):
   q=pos+((it+.5)*ds)[:,None]*dirs
   tau+=ds*(3.0*sam(cold,ori,st,q)+.34*sam(rho,ori2,st2,q))
  return np.exp(-np.clip(tau,0,16))
 # Sun and shaft are independent, no camera and no source pixel radiance.
 sunt=np.array([.284,.640,.714],np.float32);sunt/=np.linalg.norm(sunt)
 tr=shadow(dirs,np.minimum(dst,770),24);sky=shadow(sunt[None],np.full(len(pos),470,'float32'),20)
 core=np.exp(-.5*((x-cx)/(68+82*sl))**2-.5*((y-cy)/(96+89*sl))**2)*ss(233,438,z+.27*(y-cy))
 ac=sam(cold,ori,st,pos);ar=sam(rho,ori2,st2,pos);dense=1-np.exp(-ac*155)
 return core,tr,sky,dense
G=np.moveaxis(np.indices(rho.shape,dtype='float32'),0,-1)*st2+ori2;P=G[rho>.000035];irr=np.zeros((*rho.shape,3),'float32');co,tr,sky,de=illuminate(P)
# Suppress in-front warm/silver self light where cold grains absorb; do not suppress extinction.
skyil=(.085+.46*sky)*(1.-.83*de);warm=co*(.035+.965*tr)*(1.-.88*de)
I=skyil[:,None]*np.array([.48,.64,1.0])+warm[:,None]*np.array([2.75,2.29,2.32]);irr[rho>.000035]=I
np.savez_compressed(p/'V27_r20_daylit_rear.npz',density=rho,irradiance=irr,spacing=st2,origin=ori2)
# Give sparse foreground only a tiny blue multiple-bounce floor and real warm steep rim if unobstructed.
idx=np.stack(np.nonzero(cold>.000025),axis=1);rad=np.zeros((*cold.shape,3),'float32')
for i in range(0,len(idx),40000):
 ii=idx[i:i+40000];pos=ii*st+ori;co,tr,sky,de=illuminate(pos.astype('float32'));floor=.07+.40*sky;rim=.66*co*tr**1.8;col=floor[:,None]*np.array([.22,.39,.68])+rim[:,None]*np.array([1.12,.88,.87]);rad[tuple(ii.T)]=col
np.savez_compressed(p/'V27_r20_cold_lit.npz',density=cold,irradiance=rad,spacing=st,origin=ori);print('cells',len(idx),'rear',len(P),'cold max',cold.max(),'3D incoming rear',np.percentile(I,[10,50,90],axis=0))
