from data import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
ch=json.loads((T/'anchors_08_chute.json').read_text());tip=np.array(ch['chute_tip']['xyz']);ax=np.array(ch['chute_axis'])
obs=[(207,245,121),(209,318,124),(211,349,126),(213,365,130),(215,376,133),(217,383,134),(221,393,137),(226,399,139)]
q=bundle(obs);kink=np.array(q['xyz']);print('kink',kink,'length',np.linalg.norm(tip-kink),'hold',q['holdout_px']);print('offset',(kink-tip)@ax,np.linalg.norm(np.cross((kink-tip),ax)))
# Aircraft camera / station centerline hand annotations; measured at two depths to decouple axis from kink offset.
lefts=[(209,12,309),(211,11,337),(213,30,352),(215,64,351),(217,100,348),(221,142,346),(226,155,355)]
def plane_line(ls):
 Ps=[]
 for n,u,vv in ls:
  c,d,M=ray(n,u,vv);normal=np.cross(d,kink-c);normal/=np.linalg.norm(normal);Ps.append(normal)
 u,si,vv=np.linalg.svd(Ps);a=vv[-1]
 if (project(215,kink+a*10)[0]-project(215,kink)[0])>0:a=-a
 return a
arm=plane_line(lefts)
print('axis',arm)
print('proj')
for n in (207,208,209,210,211,212,213,214,215,217,221,226,229,241,264):
 A=im(n).astype(float);B,G0,R0=cv2.split(A);mono=G0-(B+R0)*.5;mask=np.zeros(A.shape[:2],np.uint8)
 p0=project(n,kink);p1=project(n,kink+arm*10);v=p1-p0;v/=np.linalg.norm(v)
 cv2.line(mask,tuple(p0.astype(int)),tuple((p0+v*1100).astype(int)),1,50)
 y,x=np.unravel_index(np.argmax(mono*mask),mono.shape); 
 print(n,np.round(project(n,kink),1),np.round(project(n,kink+arm*25),1),np.round(project(n,kink+arm*50),1),x,y,round(mono[y,x],1))
out={'kink':q,'tip':tip.tolist(),'far_axis':ax.tolist(),'arm_axis':arm.tolist(),'arm_lines':lefts}
(W/'chute_geometry.json').write_text(json.dumps(out,indent=2))
