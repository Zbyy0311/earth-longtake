from r10_centerline import *
from scipy.ndimage import gaussian_filter, median_filter, gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
F=np.load(ROOT/'R9_wider_fused.npz');v=np.load(ROOT/'R10_all_rail_triangulated.npz')['R'];old=np.load(ROOT/'R9_outer_context_triangulated.npz')['R'];K=np.vstack((v,old));PP=np.vstack([K[:,:3],F['p']]);T=uvh(PP);camj=np.r_[K[:,7],F['j']].astype('i');kflag=np.arange(len(T))<len(K);mask=(T[:,0]>570)&(T[:,0]<623)&(T[:,1]>-44)&(T[:,1]<36)&(PP[:,2]>231)&(PP[:,2]<273);PP=PP[mask];T=T[mask];J=camj[mask];kf=kflag[mask];z=PP[:,2];yy,u=T[:,:2].T
# For blind terrain-depth comparison keep out a pattern of source keyframes/seeds; not treated as independent full camera solution.
test=(J%15==3)|(J%15==0);train=~test
hi=lambda y,u:263.65+.079*u-.363*(y-578.0);lo=lambda y,u:247.65+.084*u-.405*(y-598)
neg=yy>588.;hiM=train&(abs(z-hi(yy,u))<2.30);loM=train&(abs(z-lo(yy,u))<3.65)&(z<hi(yy,u)-3.0)
# Create weighted medians per voxel (avoid a repeated 1000 point photometric patch drowning distinct features).
def stations(mask,vs=.44):
 qa=np.floor(np.c_[yy[mask],u[mask],z[mask]]/np.array([vs,vs,.25])).astype('i');uniq,inv,cnt=np.unique(qa,return_counts=True,return_inverse=True,axis=0);w=1+.40*kf[mask];den=np.bincount(inv,weights=w);cen=np.column_stack([np.bincount(inv,weights=x[mask]*w)/den for x in (yy,u,z)]);hits=np.unique(np.column_stack([inv,J[mask]]),axis=0);nc=np.maximum(1,np.bincount(hits[:,0],minlength=len(cen)));conf=np.clip(np.sqrt(cnt)*.48+.40*np.minimum(nc,7),.5,4.3);return cen,conf
Ah,wh=stations(hiM);Al,wl=stations(loM);uarr=np.arange(-39.5,30.6,.40);yarr=np.arange(573.0,619.65,.38);Y,U=np.meshgrid(yarr,uarr,indexing='ij');flat=np.c_[Y.ravel(),U.ravel()]
def mk(S,w,prior):
 tree=cKDTree(S[:,:2]);dist,ii=tree.query(flat,k=28);h=S[:,2]-prior(S[:,0],S[:,1]);vals=h[ii];weights=np.exp(-.5*(dist/np.maximum(1.1,np.minimum(4.2,dist[:,10])[:,None]))**2)*w[ii]/(.55+dist)**.67
 order=np.argsort(vals,axis=1);vs=np.take_along_axis(vals,order,axis=1);ws=np.take_along_axis(weights,order,axis=1);sel=(np.cumsum(ws,axis=1)>=.5*ws.sum(1)[:,None]).argmax(1);med=vs[np.arange(len(sel)),sel];dd=vals-med[:,None];weights/=1+(dd/.43)**2;res=((weights*vals).sum(1)/(weights.sum(1)+1.e-9)).reshape(Y.shape);m=np.exp(-.5*(dist[:,0]/7.5)**2).reshape(Y.shape)
 res=np.nan_to_num(res)*m;res=.56*res+.44*gaussian_filter(res,(1.28,1.13));return prior(Y,U)+res,dist[:,0].reshape(Y.shape)
H,dh=mk(Ah,wh,hi);B,dl=mk(Al,wl,lo)
kn=[[-39.5,590.0],[-35,590.1],[-31,589.2],[-28.3,589.1],[-26,596.8],[-22.3,597.4],[-18.1,596.1],[-15,598.5],[-11.6,597.7],[-8.6,596.95],[-6.6,596],[-5.65,594.2],[-4.4,591.80],[-3.1,587.30],[0,586.5],[2.9,587.32],[3.9,591.20],[5.5,595.7],[7.5,596.65],[9.0,596.5],[11.1,596.4],[14,597.1],[17,596.1],[20,593.05],[22,589.80],[25.3,586.80],[30.50,586.15]]
k=np.array(kn);edge=PchipInterpolator(k[:,0],k[:,1],extrapolate=True)(uarr)
# Two independent physical stair arrays fix sign and inclination of undercut, correcting the wrong outward protrusion. Profile controls fixed before later held raw image inspections.
V=json.loads((ROOT/'R11_ten_fixed_stair_returns.json').read_text());R=[];zcol=[]
for start in (0,5):
 pts=np.array([V[str(i)]['world_xyz'] for i in range(start,start+5)]);c=uvh(pts);s,b=np.polyfit(pts[:,2],c[:,0],1);R.append((c[:,1].mean(),s,b));zcol.append((c[:,1].mean(),pts[:,2].min()))
R=sorted(R);zcol=sorted(zcol)
def f2(grid,y,u):
 from scipy.ndimage import map_coordinates
 y,u=np.broadcast_arrays(y,u);return map_coordinates(grid,[(y-yarr[0])/(yarr[1]-yarr[0]),(u-uarr[0])/(uarr[1]-uarr[0])],order=1,mode='nearest')
top=f2(H,edge,uarr);alpha=np.interp(uarr,[-40,R[0][0],-5,0,5,R[1][0],31],[.20,R[0][1],.30,.26,.34,R[1][1],.24]);root=edge+0.
for ua,s,b in R:
 fac=np.exp(-.5*((uarr-ua)/1.90)**2);root+=fac*((s*top+b)-.26-root)
footz=f2(B,root-(top-f2(B,root,uarr))*alpha,uarr)-.21
for ua,zm in zcol:
 fac=np.exp(-.5*((uarr-ua)/2.08)**2);footz=np.minimum(footz,zm-.35+(1-fac)*4.0)
footY=root-(top-footz)*alpha;footY=np.where(abs(uarr)<4.2,edge-.6,footY)
# Frame-wise canopy control data -> recover concealed side wings without treating far scene / early platform as the front face.
out=ROOT/'R11_pair_wing_survey.npz';np.savez_compressed(out,y=yarr.astype('f'),u=uarr.astype('f'),H=H.astype('f'),B=B.astype('f'),Hgap=dh.astype('f'),Bgap=dl.astype('f'),edge=edge.astype('f'),root=root.astype('f'),alpha=alpha.astype('f'),footY=footY.astype('f'),footZ=footz.astype('f'),top=top.astype('f'))
# Baseline reference, conditional hold point fit of separated strata. Does not measure synthetic filled voids or vertical faces; those have independent native-projection checks.
checks={}
for tag,M,g in [('upper_shelf',abs(z-hi(yy,u))<2.30,H),('separate_lower_grade',(abs(z-lo(yy,u))<3.65)&(z<hi(yy,u)-3.),B)]:
 m=test&M&(abs(u)>4.25)&(yy>=582)&(yy<615);E=f2(g,yy[m],u[m])-z[m];checks[tag]=dict(samples=int(m.sum()),P50_P90_absZ_m=np.percentile(abs(E),[50,90]).round(3).tolist())
rr={'train_survey_voxels':{'upper':len(Ah),'lower':len(Al)},'edge_stations_from_validated_original':kn,'two_independent_facade_slope_Y_per_true_Z':R,'true_z_holdout':checks,'note':'The two levels frequently overlap in plan but are separately visible around 456–485; a single solid sloping toward the camera wrongly occludes the lower service floor. Extraneous fill is excluded. Controls inside the old reference fixture radius remain protected.'}
(ROOT/'R11_surveyed_roof_levels_and_slope.json').write_text(json.dumps(rr,indent=2));print(rr,flush=True)
