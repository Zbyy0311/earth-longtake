from data import *
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator as LI,RegularGridInterpolator as GI,PchipInterpolator
od=T/'worker_opening';Q=np.load(od/'stereo_ground_r5.npz')['vertices'];trans=np.array(json.loads((od/'raw_to_survey.json').read_text())['T']);oq=Q@trans[:3,:3].T+trans[:3,3];op=LI(oq[:,:,:2].reshape(-1,2),oq[:,:,2].ravel());oldab=np.load(W/'haulAB_join_v10.npz');xs=np.arange(-234.,-88.,.8);ys=np.arange(-182.,43.,.8);X,Y=np.meshgrid(xs,ys,indexing='ij');xy=np.c_[X.ravel(),Y.ravel()];QO=op(xy).reshape(X.shape);SO=np.isfinite(QO);xidx=lambda d,v:GI((d['x'],d['y']),d[v],bounds_error=False,fill_value=0)(xy).reshape(X.shape)
# Existing opening R10 A/B patch exact shared world heights.
am=xidx(oldab,'weight');az=xidx(oldab,'target');raw=(np.c_[xy,np.nan_to_num(QO,nan=62).ravel()]@np.linalg.inv(trans)[:3,:3].T+np.linalg.inv(trans)[:3,3])[:,:2]-[62.82721,94.13189];OS=(raw@[-.39642461,-.91806728]).reshape(X.shape);OL=(raw@[.91806728,-.39642461]).reshape(X.shape);S=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1));am=np.minimum(am,S((OS-249)/17)*S((-54-OL)/10));QO+=am*(az-QO)
# Four independent body fits agree on one road's oblique longitudinal axis.
M=json.loads((W/'traffic11c.json').read_text());data=json.loads((W/'lane11_axis.json').read_text());O=np.array(data['O']);u=np.array(data['U']);e=np.array(data['S']);ss=((xy-O[:2])@u).reshape(X.shape);ll=((xy-O[:2])@e).reshape(X.shape);f=PchipInterpolator(data['AK'],data['ZK']);nominal=f(np.clip(ss,-70,105))+.056*np.clip(ll+5,-24,14)+.07*np.exp(-((ll+6.)/4.2)**2)
A=np.load(W/'AB_groundgrains10.npy');B=np.load(W/'AB_mvs_ground10.npy');B=B[(B[:,3]>=2)&(B[:,4]>=2)&(B[:,5]<1.55)];C=np.load(W/'FHlong_grains11.npy');E=np.load(W/'FHmvs_ground11.npy');E=E[(E[:,3]>=2)&(E[:,4]>=2)&(E[:,5]<1.55)]
points=np.vstack([np.c_[A[:,:3],np.full(len(A),3.4)],np.c_[B[:,:3],np.full(len(B),1.25)],np.c_[C[:,:3],np.full(len(C),3.2)],np.c_[E[:,:3],np.full(len(E),1.25)]]);ss0=(points[:,:2]-O[:2])@u;ll0=(points[:,:2]-O[:2])@e;z0=f(np.clip(ss0,-70,105))+.056*np.clip(ll0+5,-24,14)+.07*np.exp(-((ll0+6.)/4.2)**2);res=points[:,2]-z0
# Radius-limited residual interpolation for static snow crests / cuts, not separate artificial mounds under each truck.
tr=cKDTree(points[:,:2]);ds,ii=tr.query(xy,18);ww=points[ii,3]*np.exp(-(ds/11.0)**2)/(1.5+ds**2)**.58;rr=np.sum(np.clip(res[ii],-4.3,5.3)*ww,1)/np.maximum(.00001,np.sum(ww,1));support=(1-S((ds[:,0]-2.2)/14.)).reshape(X.shape);target=nominal+(.84*rr.reshape(X.shape)+.16*gaussian_filter(rr.reshape(X.shape),1.2))*support
# Exactly reproduce the source-located wheel-plane within each measured segment without pillbox shoulders.
for k in ['A','B','F','H']:
 m=M[k];V=np.array(m['vel']);po=np.array(m['pos']);sp=np.linalg.norm(V[:2]);vu=V[:2]/sp;t=(X-po[0])*vu[0]+(Y-po[1])*vu[1];l=abs((X-po[0])*vu[1]-(Y-po[1])*vu[0]);s0,s1=(np.array(m['span'])-m['base'])*sp/24;w=S((t-s0+.55*m['L']+3.2)/3.2)*S((s1+.55*m['L']+3.2-t)/3.2)*(1-S((l-.47*m['W'])/3.3));zz=po[2]+t*(V[2]/sp);target+=w*(zz-target)
# Finite strips extend outside both edges of the 2019 8s camera; generous margins, no silhouette formed from visibility windows.
zone=S((ss+65)/23)*S((126-ss)/26)*S((ll+49)/16)*S((32-ll)/15)
# Preserve actual 0–8s anchored functions and the main road. Full shelf lies outward of l<−63; transition approaches it naturally rather than closing on visible wheels.
zone*=S((-43-OL)/16);P=np.genfromtxt(od/'r10_opening_FH_protection.csv',delimiter=',',names=True);pr=np.c_[P['WGS_x'],P['WGS_y']];dd=cKDTree(pr).query(xy,k=1)[0].reshape(X.shape);zone*=S((dd-2.6)/3.5)
E0=np.load(W/'early_surface.npz');S0=np.load(W/'early_protected8.npz');ff=np.load(W/'far_protected7.npz');bg0=GI((ff['x'],ff['y']),ff['h'],bounds_error=False,fill_value=-200)(xy).reshape(X.shape);H=GI((E0['x'],E0['y']),S0['h'],bounds_error=False,fill_value=-140)(xy).reshape(X.shape);OD=GI((E0['x'],E0['y']),S0['opening_dist'],bounds_error=False,fill_value=0)(xy).reshape(X.shape);HH=H+.14;Hh=HH*(1-am)+az*am
BG=np.maximum(np.nan_to_num(QO,nan=-200),np.maximum(bg0,np.where((OD>1.18)&(X<-70)&(X>-254),Hh,-200)))
# The broad shelf does not shrink to knots around the solved cars. Cover falls into the existing measured geology over a physically wide apron.
zt=BG-.19+zone*(target-BG+.19)
# Thirty verified road points must retain a clear direct line to the 2019 camera.
gr=json.loads((od/'seam_trusted_grains.json').read_text(encoding='utf-8-sig'));cap=np.full(X.shape,1000.)
for ns,rows in gr.items():
 n=int(ns);c=ray(n,460,180)[0]
 for a in rows:
  p=np.array(a['wgs']);v=p-c;ra=((X-c[0])*v[0]+(Y-c[1])*v[1])/np.sum(v[:2]**2);rd=np.hypot(X-(c[0]+ra*v[0]),Y-(c[1]+ra*v[1]));valid=(ra>0.01)&(ra<.994)&(rd<2.15);cap=np.minimum(cap,np.where(valid,c[2]+ra*v[2]-.8+rd**2*.24,1000.))
prev=zt.copy();zt=np.minimum(zt,cap)
idx=np.arange(X.size).reshape(X.shape);fc=np.stack([idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]],2);exist=np.maximum.reduce([zone[:-1,:-1],zone[1:,:-1],zone[1:,1:],zone[:-1,1:]])>.014;fc=fc[exist];fi=np.vstack([fc[:,[0,1,2]],fc[:,[0,2,3]]]);vv=np.c_[xy,zt.ravel()];np.savez_compressed(W/'wide_lane11.npz',x=xs,y=ys,vertices=vv.astype('f'),faces=fi.astype('i'),h=zt.astype('f'),w=zone.astype('f'),target=target.astype('f'),BG=BG.astype('f'),s=ss.astype('f'),l=ll.astype('f'));print('zone',exist.sum(),'max allowed retention offset',np.max(prev-zt),'max positive/negative',np.percentile((zt-BG)[zone>.80],[0,25,50,75,100]));print('negative real O legacy area inner',np.sum((QO>zt+.35)&(zone>.75)),np.min((zt-np.nan_to_num(QO,nan=-200))[zone>.75]))
for k in 'ABFH':
 m=M[k];po=np.array(m['pos']);print(k,np.round([GI((xs,ys),a)(po[None,:2])[0] for a in [zt,target,BG,zone]],2))

