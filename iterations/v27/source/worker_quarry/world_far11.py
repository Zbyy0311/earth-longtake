from terrain import *
from scipy.spatial import cKDTree,Delaunay
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.interpolate import LinearNDInterpolator
cv2.setNumThreads(1)
R=W/'mvs_far11';rawsf=np.load(raw/'sparse_points_metric.npz');g=RR.from_quat(np.array(json.loads((rg/'v3_macro_layout.json').read_text())['r_grav_q_wxyz'])[[1,2,3,0]]).as_matrix();rawp=rawsf['xyz']@g.T
id0=np.arange(len(rawp));use=(rawsf['track_len']>=12)&(rawsf['error_px']<1.55)&(rawsf['src_max']>=252)&(rawsf['src_min']<=356)&(rawp[:,2]>25)&(rawp[:,2]<585)
# Keep the original survey, seven previously untouched frames and split support IDs. For these height fits we explicitly exclude the motion team's 85 far-wall verification coordinates.
pr=rawp[use&(id0%7!=0)];prhold=rawp[use&(id0%7==0)];long=np.load(W/'mvs8'/'verified_tracks8.npz')['p'];pcal=np.vstack((pr,long));kb=cKDTree(pcal)
src=[W/'mvs_far11'/'fused11.npz',W/'mvs_early9'/'fused9.npz',W/'mvs8'/'fused.npz'];pp=[];cc=[]
for fn in src:
 d=np.load(fn);p=d['p'];st,ii=kb.query(p,k=4);rad=8.5+.016*np.linalg.norm(p-cam(310)[0],axis=1);ok=(st[:,0]<rad)&(st[:,3]<rad*2.0);pp.append(p[ok]);cc.append(d['rgb'][ok])
p=np.vstack(pp);co=np.vstack(cc);center=np.array([-600,125]);rad=lambda x:np.linalg.norm((x[...,:2]-center)/np.array([1110.,792.]),axis=-1)
def compact(P,C,step):
 ij=np.floor((P[:,:2]+[4300.,3300.])/step).astype(int);ids=ij[:,0]*10000+ij[:,1];ix=np.argsort(ids);uid,i=np.unique(ids[ix],return_index=True);e=np.r_[i[1:],len(ix)];X=[];K=[];col=[];count=[]
 for l,h in zip(i,e):
  gg=ix[l:h];v=P[gg];q=np.median(v[:,:2],0);vv=np.quantile(v[:,2],[.15,.4,.8]);X.append([*q,vv[0]]);K.append(vv[-1]-vv[0]);count.append(h-l);col.append(float(np.median(C[gg].mean(1))))
 return np.asarray(X),np.array(K),np.array(count),np.asarray(col)
G,spread,count,col=compact(p,co,5.0);kh=cKDTree(G[:,:2]);ds,ii=kh.query(G[:,:2],k=19);zq=G[ii,2];l0=np.percentile(zq,17,axis=1);aver=np.median(zq,axis=1)
# Local lower envelope of static area. Difference separates thin gantries, towers or machinery returning several other depths at same XY.
cand=(spread<12)&(np.abs(G[:,2]-aver)<15.)&(G[:,2]<l0+13.)&(ds[:,12]<57)
# Ground becomes physical only in outside sectors or well behind active site; central foremachine, opening lane, measured late near snow and roof remain protected.
domain=lambda P: (rad(P)>.417)&(((P[...,0]>110)&(P[...,1]>250))|((P[...,0]>180)|(P[...,1]<-243)|(P[...,1]>260)))
truth=G[cand&domain(G)];ststats=[len(p),len(G),len(truth)];ktrue=cKDTree(truth[:,:2]);dnear,inear=ktrue.query(pr[:,:2],1);ok=domain(pr)&(dnear<110)&(np.abs(pr[:,2]-truth[inear,2])<14+np.minimum(dnear*.15,13));S=np.vstack((truth,pr[ok]));sc=np.r_[col[cand&domain(G)],np.full(ok.sum(),135.)]
# Indirect source lower-surface siting from native DEM in sectors near its outer edge. Low-density prior; never use it as measured elevation in unsupported outer reaches.
O=np.load(W/'mine_final10.npz')['p'];tmp=O[domain(O)&(rad(O)<1.32)];O0,sg,ct,co0=compact(tmp,np.ones((len(tmp),1))*120,30.);ko=cKDTree(O0[:,:2]);ds,ii=ko.query(O0[:,:2],k=12);zp=np.percentile(O0[ii,2],21,axis=1);tmp1=O0[(O0[:,2]<zp+24)&(sg<25.)]
print('evidence',ststats,'sparse low-surface',ok.sum(),'prior count',len(tmp1),flush=True)
# Shell follows an anisotropic world field, not a camera's projected texture. The far restored area is a single continuous mining landscape, with broad drifting snow slopes interrupted by finite rock bench scarps.
# Use a regular Cartesian grid rather than concentric rings. Larger boundary variants independently inspectable.
xs=np.arange(-3240.,3631.,12.);ys=np.arange(-2616.,2773.,12.);X,Y=np.meshgrid(xs,ys);Q=np.c_[X.ravel(),Y.ravel()];rr=rad(Q);theta=np.arctan2((Q[:,1]-125)/792,(Q[:,0]+600)/1110)
ks=cKDTree(S[:,:2]);qd,ix=ks.query(Q,10);u=1/(qd+6.0)**2.0;u/=u.sum(1)[:,None];hz=(u*S[ix,2]).sum(1);sd=(u*(S[ix,2]-hz[:,None])**2).sum(1)**.5;near=qd[:,0];dz0=np.maximum(0.,rr-.64)
# Long-distance terrain base is extrapolation only; no sixty complete constant-width lifts or pretend one-to-one skyline. Body of old basin adapts to a handful of detected real wall elevations.
prior=45+np.maximum(0,rr-.49)*208+46*np.maximum(0,rr-1.30)**1.30
prior+=16*np.sin(Q[:,0]/295+Q[:,1]/373)+8*np.cos(Q[:,0]/196-Q[:,1]/324)+7*np.sin(Q[:,0]/133+Q[:,1]/183)
w_meas=np.exp(-(near/(103+32*rr))**1.6)/(1+.0006*sd**2);w_meas=np.clip(w_meas,0,.985)
dd,jj=cKDTree(tmp1[:,:2]).query(Q,5);wp=1/(dd+12.)**2;native=(wp*tmp1[jj,2]).sum(1)/wp.sum(1);wn=np.exp(-(dd[:,0]/97.)**1.6)*np.clip((1.52-rr)/.42,0,1)
zbase=(1-wn)*prior+wn*native;z=zbase*(1-w_meas)+hz*w_meas
# Where a trench is interrupted, berm faces turn and feather into the surrounding face. Natural slope contour, not extrapolated ring count. Very distant weak sectors are left as soft drift, not crowded with fake objects.
saw=np.zeros(len(z));rock=np.zeros(len(z))
# Open-ended east workings and south return bank in same XY directions as independently resected ground; bench elevations irregular and scarps can start/stop, no endless stripes through the world.
for i,(elev,wide,xw,yw,rang,drift) in enumerate([(127,13,370,122,670,18),(155,16,467,-238,725,-16),(191,20,575,173,810,22),(222,21,752,-280,700,18),(259,24,935,65,790,-17),(291,22,1270,305,660,19),(311,27,849,-460,800,-21),(346,23,1285,84,530,22),(204,18,-306,-680,430,15),(241,24,-318,-969,520,15),(290,19,-754,-1270,580,-18),(327,21,-400,-1535,530,17)]):
 run=np.exp(-((Q[:,0]-xw)**2+(Q[:,1]-yw)**2)/rang**2);dz=z-elev+drift*np.sin(Q[:,1]/(159+i*6)+.72*i)+8*np.cos(Q[:,0]/(119+i*5)+.41*i);phase=dz/wide;step=-5.25*np.tanh(phase*2.5)*np.exp(-.78*phase**2);saw+=run*step*(1-.79*w_meas);rock=np.maximum(rock,run*np.exp(-((dz+2.2)/(wide*.29))**2))
# Finer relief fades down at independently measured supports. A compact exposed ground patch below the original score direct sightline is added, not an arbitrary frustum fill.
rug=(2.1*np.sin(Q[:,0]/15+Q[:,1]/24)+1.3*np.sin(Q[:,0]/10-Q[:,1]/14)+.7*np.sin(Q[:,0]/7.3+Q[:,1]/12))*(.55+.45*np.minimum(1,near/22));z+=saw+rug
# Modeled high boundary is a distant mass behind the original footage. It joins the rest at physical grades behind true source points; never creates a ring on the interior.
z+=np.maximum(0,rr-2.12)**1.28*(172+66*np.cos(theta*2.7)+42*np.sin(theta*4+.9));z=z.reshape(X.shape)
# Preserve protected early/slope region and original solved central mining banks. Newly meshed far component starts in the opaque old terrain with a swallowed transition, not a visible vertical edge.
rad0=rr.reshape(X.shape);A=np.c_[X.ravel(),Y.ravel(),z.ravel()];od=cKDTree(O[:,:2]);gg,ix0=od.query(Q,3);ws=1/(gg+2.)**2;oldh=(O[ix0,2]*ws).sum(1)/ws.sum(1);protected=(~domain(Q));lift=np.clip((rad0.ravel()-.62)/.23,0,1);lift=np.where(~protected,lift,np.clip((rad0.ravel()-.86)/.18,0,1));lift*=lift*(3-2*lift)
main=np.where(gg[:,0]<40,np.minimum(z.ravel(),oldh-2.2),z.ravel()-14.0);zdraw=(main*(1-lift)+z.ravel()*lift).reshape(X.shape)
# All new triangles are transparent in NONE of their materials; do not generate a face in central road/near camera territory.
elig=(~protected & (rr>.60))|(rr>.88);elig=elig.reshape(X.shape);f0=elig[:-1,:-1]&elig[1:,:-1]&elig[:-1,1:]&elig[1:,1:];iy,ix=np.where(f0);ii=iy*len(xs)+ix;faces=np.stack((ii,ii+1,ii+1+len(xs),ii+len(xs)),1);P=np.c_[X.ravel(),Y.ravel(),zdraw.ravel()];use=np.unique(faces);idmap=np.full(len(P),-1,int);idmap[use]=np.arange(len(use));faces=idmap[faces];slopeY,slopeX=np.gradient(zdraw,12.,12.)
rock=rock.reshape(X.shape);colour=(np.clip(16.8-6*rock-8.*np.maximum(0.,np.hypot(slopeX,slopeY)-.19)+2.4*np.sin(X/75+Y/87)+1.4*np.cos(Y/39-X/56),5.,21.)).ravel()[ii]
np.savez_compressed(R/'outer_surface11.npz',p=P[use].astype('f4'),f=faces.astype('i4'),mi=np.rint(colour).astype('i1'),zs=zdraw.astype('f4'),xs=xs,ys=ys,support=S,support_d=near.reshape(X.shape).astype('f4'));print('new mesh',len(use),len(faces),zdraw.min(),zdraw.max(),'visible ground evidence radius quant',np.percentile(rad(S),[5,25,50,75,95]))
# True original *withheld* sparse static anchors agreeing with free MVS support conditions before any predicted Z value is read. Signed residual not a guarantee on unobserved silhouettes.
hd,hi=ktrue.query(prhold[:,:2],1);g0=domain(prhold)&(rad(prhold)>.82)&(hd<83)&(np.abs(prhold[:,2]-truth[hi,2])<14+np.minimum(hd*.15,13));qs=prhold[g0];zp=map_coordinates(zdraw.astype('f4'),[(qs[:,1]-ys[0])/12,(qs[:,0]-xs[0])/12],order=1);dz=zp-qs[:,2];audit={'eligible_held_original_points':int(len(qs)),'held_abs_z_p50_p85_p95':np.percentile(np.abs(dz),[50,85,95]).round(2).tolist() if len(qs) else [],'MVS_static_positions':len(p),'survey_low_surfaces':len(S),'definition':'Raw long track IDs i mod7 held out; independently coincident MVS surface signature required to label a point ground. Evaluation is on an irregular 3D field, not a phototexture. Stronger independent 85 late points are held by motion team, excluded entirely.'};(R/'outer_world_meas11.json').write_text(json.dumps(audit));print(audit)
