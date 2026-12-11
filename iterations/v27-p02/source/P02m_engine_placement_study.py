from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
d=Path(__file__).parent;j=json.loads((d/'P02m_locked_full_camera.json').read_text())
marks={648:[[109,47],[148,30],[188,26],[304,36],[349,63]],656:[[115,55],[153,32],[197,28],[299,38],[349,63]],664:[[115,65],[148,36],[190,32],[295,37],[345,72]],672:[[120,67],[151,39],[195,33],[292,38],[343,72]],688:[[126,77],[151,44],[192,37],[291,43],[336,76]]}
keys=sorted(marks)
W=np.array(json.loads((d/"P02j3_direction_scene_trial.json").read_text())["mesh_transform"],float); I=np.linalg.inv(W); Q=W[:3,:3]/10.; cam={}
for n in keys:
 f=1+round(2.5*n);a,l,s=j[str(f if f%2 else f-1)];M=np.array(a); M[:3,3]=(I@M[:,3])[:3]; M[:3,:3]=Q.T@M[:3,:3];cam[n]=(M,460*l/s)
a=np.arange(720)*2*np.pi/720;S=np.c_[np.cos(a),np.sin(a),np.zeros(len(a))]
def project(par,n):
 M,F=cam[n];P=(S*par[3]+par[:3]-M[:3,3])@M[:3,:3]
 xy=P[:,:2]/np.maximum(-P[:,2,None],1e-5)*np.array([F,-F])+[230,90]
 return xy
def err(par,ns):
 v=[]
 for n in ns:
  ring=project(par,n);A=np.array(marks[n]);q=A[:,None,:]-ring[None,:,:]
  i=np.argmin(np.sum(q*q,axis=-1),axis=-1)
  v.extend(q[np.arange(len(A)),i].flatten())
 return np.array(v)
lo=[-6000,-7000,-500,100];hi=[2500,3500,1600,6000];prior=[-1288.78,63.60,360.,483.88]
models=[]
def report(z,fit,test):
 es=err(z,test).reshape(-1,2);v=np.linalg.norm(es,axis=-1)
 return {'par':z.tolist(),'fit':fit,'test':test,'per_frame':dict(zip(test,[np.round(x,2).tolist() for x in v.reshape(-1,5)])),'median':float(np.median(v)),'p90':float(np.percentile(v,90))}
for k in keys:
 train=[n for n in keys if n!=k]
 p=min((least_squares(err,p0,args=(train,),bounds=(lo,hi),loss='soft_l1',f_scale=5,max_nfev=300) for p0 in [prior,[-1400,-450,440,760],[-850,-1500,650,1800],[-400,-2800,730,2600]]),key=lambda o:o.cost).x
 models.append(report(p,train,[k]))
p=min((least_squares(err,p0,args=(keys,),bounds=(lo,hi),loss='soft_l1',f_scale=5,max_nfev=450) for p0 in [prior,[-1400,-450,440,760],[-850,-1500,650,1800],[-400,-2800,730,2600]]),key=lambda o:o.cost).x
models.append(report(p,keys,keys));models.append(report(np.array(prior),[],keys))
(d/'P02m_engine_placement_study.json').write_text(json.dumps(models,indent=1))
for m in models:print(m['test'],np.round(m['par'],2),round(m['median'],2),round(m['p90'],2))


