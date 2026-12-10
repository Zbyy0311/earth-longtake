from r10_centerline import *
F=np.load(ROOT/'R9_wider_fused.npz');P=F['p'];J=F['j'];V=uvh(P);K0=np.load(ROOT/'R10_all_rail_triangulated.npz')['R'];K1=np.load(ROOT/'R9_outer_context_triangulated.npz')['R'];K=np.vstack([K0,K1]);xyz=np.vstack([K[:,:3],P]);vc=uvh(xyz);uk=vc[:,1];yk=vc[:,0];z=xyz[:,2];high=263.65+.079*uk-.363*(yk-578.0);low=247.55+.085*uk-.436*(yk-598);mask=(yk>572)&(yk<616)&(abs(uk)<46)&(z>233)&(z<271)
part=np.where(z>high-2.5,0,np.where(z<low+2.5,2,1))
for n in (450,456,468):
 pic,_=film.load_plate_at_t(n/24);im=cv2.resize(pic,(690,270));m=mask&((np.arange(len(xyz))<len(K))|((np.r_[np.zeros(len(K)),J]==n)))
 loc=xyz[m];u,v,d=proj(n,loc);u=(u+.5)*690/W;v=(v+.5)*270/H;t=part[m];valid=(d>.5)&(u>1)&(u<689)&(v>1)&(v<269);orig=im.copy()
 for x,y,c in zip(u[valid],v[valid],t[valid]):cv2.circle(im,(int(x),int(y)),1,[(45,190,250),(230,130,10),(80,220,80)][c],-1)
 cv2.imwrite(str(ROOT/f'R11_film_levels_{n}.jpg'),cv2.addWeighted(im,.67,orig,.33,0))
for u in np.arange(-36,33,2):
 m=mask&(abs(uk-u)<1)
 hi=m&(part==0)&(abs(z-high)<1.7)&(yk>580)
 # counts of strong near-vertical evidence in transition. yfit ranges among middle layer.
 mid=m&(part==1)&(yk>578);H=yk[hi]
 print(int(u),'H',np.percentile(H,[85,95,99]).round(2).tolist()if len(H)>4 else None,'mid',np.percentile(yk[mid],[10,50,90]).round(2).tolist() if mid.sum()>=5 else None,'nmid',mid.sum())
