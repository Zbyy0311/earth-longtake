import numpy as np,os,json
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
from pathlib import Path
T=Path(os.environ['TEMP'])/'MM_V27'
r=Path(r'E:\workspace\blender\earth-longtake\output\blender')
a=r/'camera-solve-haul';v=r/'visual-replica-v3-0_to_54s'
J=json.loads((a/'solved_camera_haul_0_to_25p25s_final.json').read_text())['frames']
Q=np.array(json.loads((v/'v3_macro_layout.json').read_text())['r_grav_q_wxyz']);G=R.from_quat(Q[[1,2,3,0]]).as_matrix()
p=np.load(a/'sparse_points_metric.npz')
normal=G@p['corridor_plane_normal'];pp=G@p['corridor_plane_point']
C=np.array([j['location'] for j in J])@G.T
from scipy.spatial.transform import Slerp
rot=Slerp(np.arange(len(J)),R.from_matrix([G@R.from_quat(np.array(j['quaternion_wxyz'])[[1,2,3,0]]).as_matrix() for j in J]))
def ray(j, u,v):
 i=j*2.5;c=np.array([np.interp(i,np.arange(len(C)),C[:,k]) for k in range(3)])
 M=rot(i).as_matrix();xyz=M@np.array([(u-460)/549.437,(180-v)/549.437,-1])
 return c,xyz/np.linalg.norm(xyz),M
def project(j,xyz):
 c,R0,M=ray(j,460,180);x,y,z=M.T@(xyz-c)
 return np.array([460+549.437*x/(-z),180-549.437*y/(-z)])
def DLT(ls):
 ans=np.zeros((3,3));b=np.zeros(3)
 for j,x,y in ls:
  c,d,_=ray(j,x,y);p=np.eye(3)-np.outer(d,d);ans+=p;b+=p@c
 return np.linalg.solve(ans,b)
def bundle(ls):
 fit=[r for i,r in enumerate(ls) if i%3!=1]; hold=[r for i,r in enumerate(ls) if i%3==1]
 def loss(q,src):return np.concatenate([project(j,q)-np.array((x,y)) for j,x,y in src])
 q=least_squares(loss,DLT(fit),args=(fit,),loss='soft_l1',f_scale=2,max_nfev=100).x
 z=least_squares(loss,q,args=(ls,),loss='soft_l1',f_scale=2,max_nfev=100).x
 return {'xyz':z.tolist(),'holdout_px':np.linalg.norm(loss(q,hold).reshape(-1,2),axis=1).tolist(),'all_resid_px':np.linalg.norm(loss(z,ls).reshape(-1,2),axis=1).tolist(),'observations':ls}
controls={
 'red_west':[(480,405,138),(482,435,155),(484,450,165),(486,458,173),(492,473,183)],
 'red_east':[(480,566,153),(482,535,167),(484,525,173),(486,518,179),(492,510,187),(504,511,186)],
 'portal_crest_left':[(456,501,52),(468,496,42),(480,490,58),(492,489,70)],
 'portal_crest_right':[(456,608,58),(468,554,45),(480,537,60),(492,535,73)]}
A={}
for k,ls in controls.items():
 A[k]=bundle(ls)
 print(k,np.around(A[k]['xyz'],3),'holdout',np.around(A[k]['holdout_px'],2),'all',np.around(A[k]['all_resid_px'],2))
# Lane sides are matched along edge segments projected onto surveyed deck plane, not arbitrary three-point yaw.
sides=[
 [(456,434,238),(456,466,150),(456,498,86),(468,392,203),(468,452,116),(468,486,71),(480,440,149),(480,473,103)],
 [(456,595,240),(456,579,148),(456,571,87),(468,511,191),(468,529,112),(468,550,70),(480,508,144),(480,529,108)]]
pts={}; depth={}
for name,ss in zip(('west','east'),sides):
 xx=[]
 for j,u,v in ss:
  c,d,_=ray(j,u,v);s=np.dot(normal,pp-c)/np.dot(normal,d)
  if s<=0:continue
  xx.append(c+d*s)
 pts[name]=np.asarray(xx)
 print('edge',name,np.around(pts[name],2))
L=pts['west'];P=pts['east']
X=np.vstack((L-L.mean(0),P-P.mean(0))); _,_,V=np.linalg.svd(X);U=V[0]
if U[1]<0:U=-U
V0=np.cross(normal,U); V0/=np.linalg.norm(V0)
c=(L.mean(0)+P.mean(0))/2
dev=abs((L-L.mean(0))@V0).tolist()+abs((P-P.mean(0))@V0).tolist()
out=dict(normal=normal.tolist(),origin=c.tolist(),longitudinal=U.tolist(),axis_width_m=float(abs((P.mean(0)-L.mean(0))@V0)),edge_residual_m=dev,tracks=A,raw_corner_pts={k:v.tolist() for k,v in pts.items()})
print('DECK AXIS',c,U,out['axis_width_m'],'resid',np.around(dev,2))
(T/'anchors_18to23.json').write_text(json.dumps(out,indent=2))

import cv2,importlib.util
R0=importlib.util.spec_from_file_location("f",Path(r'E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1')/'04_composite_v3p2_compare.py');F=importlib.util.module_from_spec(R0);R0.loader.exec_module(F)
j=264;r=np.array(p['xyz'])@G.T; idx=(p['src_min']<=j)&(p['src_max']>=j)&(p['error_px']<1.15)&(p['track_len']>=5);r=r[idx]
cp,d0,m=ray(j,460,180);V=(r-cp)@m;z=-V[:,2];u=460+549.437*V[:,0]/np.maximum(.001,z);v=180-549.437*V[:,1]/np.maximum(.001,z)
ZONES=[
 ('left elevated lattice rail',(165,105,420,170)),('left low staging',(29,173,344,261)),('left approach twin track',(75,240,290,343)),('central front spill lip',(290,239,513,309)),('right snow apron',(520,252,840,355)),('right near outlying mine props',(705,305,917,358)),('machine near rotunda',(555,85,702,224)),('far right pit terraces',(751,63,915,205))]
im,_=F.load_plate_at_t(j/24);o=[];source=[]
for n,(x0,y0,x1,y1) in ZONES:
 ma=(u>=x0)&(u<=x1)&(v>=y0)&(v<=y1)&(z>0)&(z<550)
 sx=r[ma];xx=z[ma]
 if len(sx):
  a=[len(sx),*[np.around(np.quantile(sx,[.15,.5,.85],axis=0),2).tolist()],np.around(np.quantile(xx,[.15,.5,.85]),2).tolist()];o.append(dict(zone=n,box=[x0,y0,x1,y1],measure=a));source.extend(sx.tolist())
  for x,y in np.column_stack((u[ma],v[ma])).astype('int'):cv2.circle(im,(x,y),2,(83,220,245),-1)
 cv2.rectangle(im,(x0,y0),(x1,y1),(133,206,240),1);cv2.putText(im,n,(x0+3,y0+12),0,.32,(245,211,100),1)
(T/'terrain_11_depth_classes.json').write_text(json.dumps(o,indent=2));cv2.imwrite(str(T/'terrain_11_depth_classes.jpg'),im);np.save(T/'frame264_zone_Cloud.npy',np.array(source))
for a in o:print(a['zone'],a['measure'])

