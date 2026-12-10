import numpy as np,json,os
from scipy.spatial.transform import Rotation as R
from pathlib import Path
p=Path(r'E:\workspace\blender\earth-longtake\output\blender')
t=Path(os.environ['TEMP'])/'MM_V27'
Z=np.load(p/'camera-solve-haul'/'sparse_points_metric.npz')
q=np.array(json.loads((p/'visual-replica-v3-0_to_54s'/'v3_macro_layout.json').read_text())['r_grav_q_wxyz'])
G=R.from_quat(q[[1,2,3,0]]).as_matrix();X=Z['xyz']@G.T
chosen=(Z['src_min']<579)&(Z['src_max']>=453)&(Z['track_len']>=5)&(Z['error_px']<1.15)
for lo in (568,590,610,630,649,666,684,704,722,745,767):
 for x0,x1 in ((-1400,-1351),(-1351,-1333),(-1333,-1317),(-1317,-1297),(-1297,-1250)):
  px=X[chosen&(X[:,1]>=lo)&(X[:,1]<lo+22)&(X[:,0]>=x0)&(X[:,0]<x1)&(X[:,2]<300)&(X[:,2]>168)]
  if len(px)>=6: print(lo,x0,len(px),np.around(np.quantile(px[:,2],[.10,.25,.5,.75,.9]),2))

