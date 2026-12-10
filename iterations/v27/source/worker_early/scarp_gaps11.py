from data import *
from scipy.interpolate import RegularGridInterpolator as GI
a=np.load(W/'slope_dense10.npy');q=np.load(W/'toetracks9.npy');a=a[(a[:,3]>=2)&(a[:,6]<3.5)];src=np.vstack([q[:,:3],a[:,:3]]);d=np.load(W/'ground_eval11_264.npz');cam=d['cam'][:3,3];uv0,dist=uv(264,src);xy=uv0[:,::-1];rr=GI((d['y'],d['x']),np.linalg.norm(d['xyz']-cam,axis=2),bounds_error=False,fill_value=np.nan)(xy);delta=rr-np.linalg.norm(src-cam,axis=1);mask=(delta>20)&(uv0[:,0]>560)&(uv0[:,0]<917)&(uv0[:,1]>90)&(uv0[:,1]<280);v0=np.c_[src[mask],uv0[mask],delta[mask]];print('long',np.sum(mask[:len(q)]),'dense',sum(mask[len(q):]));print(np.round(v0[::max(1,round(len(v0)/18))],1));np.save(W/'ridge_gaps11.npy',v0)

