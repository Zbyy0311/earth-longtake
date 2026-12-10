import numpy as np,json
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import os
r=Path(r'E:\workspace\blender\earth-longtake\output\blender')
v=r/'visual-replica-v3-0_to_54s';a=r/'camera-solve-haul';t=Path(os.environ['TEMP'])/'MM_V27'
F=json.loads((a/'solved_camera_haul_0_to_25p25s_final.json').read_text())['frames']
q=np.array(json.loads((v/'v3_macro_layout.json').read_text())['r_grav_q_wxyz'])
GG=R.from_quat(q[[1,2,3,0]]).as_matrix()
P=np.load(a/'sparse_points_metric.npz')
O=json.loads((t.parent/'MM_V26'/'audit_take8.json').read_text())
C=np.asarray([p['location'] for p in F])
D=np.asarray(O['samples']).reshape(-1,17)[:,[3,7,11]]
Q=[R.from_quat(np.array(v['quaternion_wxyz'])[[1,2,3,0]]) for v in F]
Dw=np.array(O['samples'])[:,:16].reshape(-1,4,4)[:,:3,:3]
def sim(X,Y):
 xm=X.mean(0);ym=Y.mean(0);U,s,Vt=np.linalg.svd((Y-ym).T@(X-xm));z=np.eye(3);z[-1,-1]=np.linalg.det(U@Vt)
 m=U@z@Vt;k=np.sum(s*np.diag(z))/np.sum((X-xm)**2);d=ym-k*(xm@m.T)
 return m,k,d
zones=[(4.5,9),(9,12),(12.1,15.85),(16,18.6),(18.65,22.7),(22.7,24.15),(18.65,24.15)]
w={};n=P['corridor_plane_normal'];Pt=P['corridor_plane_point']@GG.T
print('film plane rotated to true-gravity basis',np.around(GG@n,4),'origin',Pt)
for l,h in zones:
 j=np.arange(round(l*60),round(h*60)+1,5)
 n1=[i for u,i in enumerate(j) if u%3!=1];n2=[i for u,i in enumerate(j) if u%3==1]
 M,k,d=sim(C[n1],D[n1])
 error=np.linalg.norm(k*C[n2]@M.T+d-D[n2],axis=1)
 qdiff=R.from_matrix(Dw[n2])*R.from_matrix(np.array([M@Q[i].as_matrix() for i in n2])).inv()
 ed=np.degrees(qdiff.magnitude())
 w[f'{l}-{h}']=dict(positions_heldout=len(n2),position_rms_m=float(np.linalg.norm(error)/len(error)**.5),position_median_m=float(np.median(error)),rotation_med_deg=float(np.median(ed)),rotation_max_deg=float(np.max(ed)),scale=float(k),rotation=M.tolist(),translation=d.tolist())
 print(list(w.items())[-1][0],{k:round(v,2) if type(v)==float else v for k,v in list(w.items())[-1][1].items() if k not in ('rotation','translation')})
for i in (1056,1092,1110,1140,1170,1200,1230,1260,1290,1320,1350,1380,1410,1440,1500,1515):
 print(round(i/60,2),'raw Z-calib',np.around(C[i]@GG.T,1),'current',np.around(D[i],1))
(t/'registration_diagnostics.json').write_text(json.dumps(w,indent=2))

