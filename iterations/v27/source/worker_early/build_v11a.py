import sys,os
from pathlib import Path
D=Path(os.environ['TEMP'])/'MM_V27'/'worker_early';sys.path.insert(0,str(D))
from geom import *
from mathutils import noise
def clip1(x):return min(1.,max(0.,float(x)))
def ease(x):x=clip1(x);return x*x*(3.-2.*x)
def arr(a):return np.array(a,dtype=float)
def read(k):return json.loads((D/k).read_text())
def v(x):return V(tuple(float(t) for t in x))
def nn(x,y,k):return noise.noise(V((x*k,y*k,-17.73)))
random.seed(87264);rng=random.Random(87264)
s=bpy.data.scenes['V27 film solve | physical reference rebuild'];bpy.context.window.scene=s
def cc(n):
 k=col('W27 E '+n);s.collection.children.link(k);return k
C0=cc('08.46 | twin-ended transfer & trestles');C1=cc('08.46 | surveyed ore and haul floor');C2=cc('11.00 | surveyed yard and snowbanks');C3=cc('11.00 | original-film steel and staging');C4=cc('11.00 | motion-resolved right carrier');C5=cc('08.46 | haul traffic');COLLS=[C0,C1,C2,C3,C4,C5]
oldnames=['V27 | Reprojected narrow conveyor chassis and red end beacon','V27 | Twin lower-left rail approaches in the film staging','V27 | Seated staging vehicles and separate near-right props','V27 | Elevated far-left cross lattice from original 11s background','V27 | Rebuilt 11 second three-tier snow staging apron','V27 | Seated broken ground and dark rock variation around both marked areas']
old={n:bpy.data.objects.get(n) for n in oldnames}
for ob in old.values():
 if ob:ob.hide_render=True;ob.hide_viewport=True
class Sheet:
 def __init__(self,file):
  d=np.load(D/(file+'_surface.npz'));style=np.load(D/('style_'+file+'.npz'));self.x=d['x'];self.dens=style['density'];self.dark=style['dark'];self.y=d['y'];self.h=np.load(D/('physical_grade_08.npy' if file=='early' else 'physical_grade_11.npy'));self.d=d['distance'];self.col=d['rgb'];self.cloud=d['supports']
 def at(self,x,y):
  x0=max(0,min(len(self.x)-1.001,(x-self.x[0])/(self.x[1]-self.x[0])));y0=max(0,min(len(self.y)-1.001,(y-self.y[0])/(self.y[1]-self.y[0])));i,j=int(x0),int(y0);u=x0-i;t=y0-j
  def eval_(a):return (1-u)*(1-t)*a[i,j]+u*(1-t)*a[i+1,j]+(1-u)*t*a[i,j+1]+u*t*a[i+1,j+1]
  return float(eval_(self.h)),float(eval_(self.d)),float(eval_(self.col).mean())
EAR=Sheet('early');PIT=Sheet('yard')
for sheet_,nm_ in [(EAR,'early'),(PIT,'yard')]:
 data5=np.load(D/('grade5_'+nm_+'.npz'));sheet_.h=data5['h'];sheet_.dark=data5['dark'];sheet_.dens=data5['density']
EP=np.load(D/'early_protected8.npz');YP=np.load(D/'yard7_grade.npz');EAR.h=EP['h'];EAR.OD=EP['opening_dist'];PIT.h=YP['h'];PIT.YC=YP['confidence']
EAR.bands9=np.load(D/'early_distribution9.npy');PIT.bands9=np.load(D/'yard_distribution9.npy')
OO=read('object_models.json');F=read('features11.json');FX=read('features_extra11.json');CH=read('chute_geometry.json')
def sm(sheet,x,y,attr):
 i=max(0,min(int(round((x-sheet.x[0])/1.5)),len(sheet.x)-1));j=max(0,min(int(round((y-sheet.y[0])/1.5)),len(sheet.y)-1));return float(getattr(sheet,attr)[i,j])
MOTION=read('traffic11.json');EAR.ceil=np.load(D/'src_visibility_ceiling.npy');ROADS=[]
for desc in MOTION.values():
 X=np.array(desc['pos']);vel=np.array(desc['vel']);n0=desc['base'];lo,hi=desc['span'];V2=np.linalg.norm(vel[:2]);d0=vel[:2]/max(1.e-8,V2);roadlen=(hi-lo)/24*V2+12.;ROADS.append((X,vel,d0,lo,hi,n0,roadlen))
def edrive(x,y,h):
 for X,VV,d0,lo,hi,n0,LL in ROADS:
  delta=np.array([x-X[0],y-X[1]]);u=delta@d0;p=abs(delta[0]*d0[1]-delta[1]*d0[0]);sp=max(.001,np.linalg.norm(VV[:2]));dhi=sp*(hi-n0)/24+6.;dlo=sp*(lo-n0)/24-6.;wh=ease((u-dlo+5.)/5.)*ease((dhi-u+5.)/5.)*(1-ease((p-2.05)/5.5))
  if wh:h=h*(1-wh)+(X[2]+u*VV[2]/sp)*wh
 return h
exec(compile((D/'grade_access11.py').read_text(encoding='utf-8-sig'),'grade_access11.py','exec'))
def eH(x,y):
 hh,dd,co=EAR.at(x,y)
 # Thin microscale relief anchored to measured surface, not an unconstrained inclined world.
 den=sm(EAR,x,y,'dens');hh=hh+.22*den+.08*nn(x,y,.48)+.13*nn(x,y,.147)
 # Measured drop-head leg reaches at least the bottom of n203's frame (z<=64.5m).
 # Do not let an unobserved interpolated hummock pass through the physical steel.
 rr=math.hypot(x+175.,y+67.5)
 wh=(1-ease((rr-3.6)/10.7));hh=min(hh,(1-wh)*hh+wh*64.00)
 # Multiple original-film visibility rays bound an interpolated hump only where it obstructed known steel/contact marks.
 return addFH11(x,y,blend10(ABgrid,x,y,hh))
def bedY(x,y):
 h0,dd,cc=PIT.at(x,y)
 # Moving truck holdout markers determine its road plane. Only taper within this lane, never flatten intervening berm.
 off=(x+496.8)-.028*(y+40.7)
 wm=(1-ease((abs(off)-3.4)/8.5))*ease((y+65)/9)*(1-ease((y+9)/10))
 z0=69.03-.112*(y+40.7)
 h0=h0*(1-wm)+z0*wm
 # Front lip masks older excavation apron behind it. Rigid center carrier top 62.2 m -> grade 58.9.
 off=(x+372.4)-.405*(y-6.)
 fit=(1-ease((abs(off)-4.)/5.8))*ease((y+7.)/5.)*(1-ease((y-20.)/6))
 h0=h0*(1-fit)+58.85*fit
 for P,U,L in [((-424.88,57.61,72.805),(-.883,.430,-.172),61.),((-404.106,94.285,71.914),(-.898,.411,-.158),55.)]:
  dx=x-P[0];dy=y-P[1];den=U[0]**2+U[1]**2;along=(dx*U[0]+dy*U[1])/den
  if -5<along<L+5:
   lateral=abs(dx*U[1]-dy*U[0])/math.sqrt(den);w=(1-ease((lateral-1.24)/3.2))*ease((along+5)/5)*ease((L+5-along)/5)
   target=P[2]+along*U[2]-.64;h0=min(h0,h0*(1-w)+target*w)
 return gradeY10(x,y,h0)
def pH(x,y):return bedY(x,y)+.055*nn(x,y,.55)
# support axle with splayed and lightened rocker; transparent cable and approach trestles.
g=Geo();tip=v(CH['tip']);kink=v(CH['kink']['xyz']);a=v(CH['arm_axis']);green=kink+a*11.2
BF=read('beam_profile.json'); pbeam=v(BF['tip_center']);kink=v(BF['kink']);far=truss(g,pbeam,kink,BF['params'][0]-.143,BF['params'][1]-.166,1.68,1)
ef,uf,zf=far;Lf=(kink-pbeam).length;rw=BF['params'][0]-.143;rh=BF['params'][1]-.166
for jj in range(27):
 p=pbeam+ef*((jj+.5)*Lf/27);le=Lf/27
 g.box(p+zf*(rh*.47),ef,uf,zf,le*1.002,rw*.88,.045,18 if jj%6 else 4)
 if jj%3:
  for sg0 in (-1,1):g.box(p+uf*sg0*rw*.50+zf*rh*.275,ef,uf,zf,le,.035,rh*.16,1)

# near member. Fitted line from original left entry; length is accepted only where supported; far substructure blends with heavy assembly n229+.
B2=read('second_fit6.json'); nearbase=v(B2['base']);a=v(B2['axis']);end=nearbase+a*74.5;ww2=B2['params'][0]-.13;hh2=max(.13,B2['params'][1]-.10);e,u,z=truss(g,nearbase,end,ww2,hh2,2.36,1)
# Hinged/splayed mechanical coupling joins the actual two physical centerlines.
g.beam(kink,nearbase,.63,.33,0)
# exposed belt channels and cover remain open along the frame lower edge
g.box(kink+Z*.27,e,u,z,2.46,1.74,.64,0);g.box(kink+Z*.625,e,u,z,2.2,1.57,.081,18)
Le=(end-nearbase).length
for j in range(25):
 p=nearbase+e*((j+.5)*Le/25);le=Le/25
 g.box(p+z*hh2*.46,e,u,z,le*1.001,ww2*.91,.052,18 if j%3 else 4)
 for sg0 in (-1,1):
  vs=[p-e*le*.492+u*sg0*ww2*.48+z*hh2*.46,p+e*le*.492+u*sg0*ww2*.48+z*hh2*.46,p+e*le*.48+u*sg0*ww2*.46-z*hh2*.28,p-e*le*.49+u*sg0*ww2*.46-z*hh2*.28];g.raw(vs,[(0,1,2,3)],1 if j%7 else 15)
  if j%2==0:g.beam(vs[0],vs[1],.09,.085,18)

for d,ht in [(11.2,9),(35.5,9),(65.,6)]:mast(g,nearbase+a*d-Z*hh2*.47,eH,.32)
mast(g,kink-Z*.97,eH,.68);mast(g,tip-Z*.57,eH,.32)
ep,up,zp=far;g.box(tip,ep,up,zp,.46,1.13,.20,7);g.box(tip+zp*.08,ep,up,zp,.28,.92,.11,7);light(g,tip-up*.45,-up,ep,zp,7,.13);light(g,tip+up*.45,up,ep,zp,7,.13)
# Lens color sits in a small housing rather than a floating sphere.
for pp,nnn,jlamp in read('lamps_bind5.json'):
 pos=v(pp);look=v(nnn);loo=Z.cross(look).normalized();zu=look.cross(loo).normalized();r=.183 if jlamp==0 else .139;st=nearbase+e*max(0,(pos-nearbase).dot(e));side_=(1 if (pos-st).dot(u)>0 else -1);mount=st+u*side_*ww2*.46;g.beam(mount,pos-look*r*.46,.138,.124,1);g.rod(pos-look*r*.42,pos-look*r*.035,r*1.32,2,12,r*1.28)
 g.rod(pos-look*r*.035,pos+look*r*.22,r*(1.12 if jlamp==0 else 1),9 if jlamp==0 else 8,16,r*.92);g.rod(pos+look*r*.21,pos+look*r*.32,r*.54,9 if jlamp==0 else 8,12,r*.23)
g.obj('E08 | Bifurcating conveyor, rolled belt and original red cap',C0)
# Early surface 1.5m survey scale; triangulated 3D, no UVs, plates, screens or alpha materials.
g=Geo();XX,YY=EAR.x,EAR.y;vertices=[];faces=[];materials=[];N=len(YY)
for i,x in enumerate(XX):
 for j,y in enumerate(YY):vertices.append((x,y,eH(x,y)))
for i,x in enumerate(XX[:-1]):
 for j,y in enumerate(YY[:-1]):
  if get10(Fgrid,x+.75,y+.75)[1]>.05:continue
  if EAR.d[i,j]>48 or x<-254 or x>-70 or max(EAR.OD[i,j],EAR.OD[i+1,j],EAR.OD[i,j+1],EAR.OD[i+1,j+1])<1.23:continue
  ix=i*N+j; val=float(EAR.col[i,j].mean());switch=clip1(.82-.64*EAR.dark[i,j]+.07*nn(x,y,.35)+.05*(val-125)/45)
  m=snowids[round(15*switch)]
  if (i+j)%2:faces.extend([(ix,ix+N,ix+N+1),(ix,ix+N+1,ix+1)])
  else:faces.extend([(ix,ix+N,ix+1),(ix+1,ix+N,ix+N+1)])
  materials.extend([m,m])
g.raw(vertices,faces,materials);ob=g.obj('E08 | Fused multiview haul yard, true Z in metres',C1)
for a0 in ob.data.polygons:a0.use_smooth=True
# Replace entire patch on the inherited continuous pit terrain (same topology, border untouched). No doubled surface in original 11-sec bed.
oldbed=old[oldnames[4]]
if oldbed:
 b=oldbed.copy();b.data=oldbed.data.copy();b.name='E11 | Continuous pit ground with surveyed apron grades';C2.objects.link(b);b.hide_render=False;b.hide_viewport=False
 for m0 in pal:b.data.materials.append(m0)
 mo=len(b.data.materials)-len(pal)
 def blendw(x,y,dd):
  lane=(1-ease((abs((x+496.8)-.028*(y+40.7))-4)/10))*ease((y+65)/9)*(1-ease((y+9)/10))
  return max(lane,sm(PIT,x,y,'YC'),1-ease((dd-3.0)/15))*ease((x+531)/14)*ease((-224.-x)/16)*ease((y+111.)/13)*ease((116.-y)/16)
 for vert in b.data.vertices:
  x,y,z=vert.co;h,dd,luma=PIT.at(x,y);w=blendw(x,y,dd);vert.co.z=blend10(SCgrid,x,y,gradeY10(x,y,z*(1-w)+pH(x,y)*w))
 b.data.update()
 for face in b.data.polygons:
  x,y,z=face.center;h,dd,luma=PIT.at(x,y)
  if blendw(x,y,dd)>.25 or get10(SCgrid,x,y)[1]>.08:
   sh=clip1(.81-.61*sm(PIT,x,y,'dark')+.09*nn(x,y,.26)+.06*(luma-125)/45);face.material_index=mo+snowids[round(sh*15)]
  face.use_smooth=True
# physically scattered snow-capped shale and spoil crust, biased by measured dark/bright ground classes and local relief
def boulder(g,x,y,z,r,h,ang,base):
 n=rng.choice((5,6,7));co=math.cos(ang);si=math.sin(ang);v0=[];shape=[rng.uniform(.72,1.20) for t in range(n)];long=rng.uniform(.65,1.40)
 for k,size in enumerate((.84,1.0,.68)):
  for j in range(n):
   th=math.tau*j/n;u=math.cos(th)*r*shape[j]*long*size;v=math.sin(th)*r*shape[j]*size
   v0.append((x+co*u-si*v,y+si*u+co*v,z+(-.16,.37,.80)[k]*h+rng.uniform(-.12,.12)*h))
 v0.append((x-r*.07,y+r*.051,z+h));fs=[];mat=[]
 for k in range(2):
  for j in range(n):fs.append((k*n+j,k*n+(j+1)%n,k*n+(j+1)%n+n,k*n+j+n));mat.append(rng.choice([base,base,14,15,18]) if k==0 else rng.choice([base,base,15,18]))
 for j in range(n):fs.append((2*n+j,2*n+(j+1)%n,3*n));mat.append(rng.choice([16,18,5,15,base]))
 g.raw(v0,fs,mat)
def rockfield(sheet,name,coll,fn,num):
 g=Geo();spts=sheet.cloud
 for i in range(num):
  t=spts[rng.randint(0,len(spts)-1)];x,y=t[0]+rng.uniform(-2.0,2.0),t[1]+rng.uniform(-1.9,1.9);h,d,co=sheet.at(x,y)
  if d>7. or rng.random()>(.14+.86*sm(sheet,x,y,'bands9')):continue
  den=clip1(.18*clip1((158.-co)/65)+.88*sm(sheet,x,y,'dens')+.08*nn(x,y,.18))
  if rng.random()>.012+.75*den**1.6:continue
  # wheel tracks / staged dump pocket and carrier lane remain unblocked
  if name=='11' and (abs(x+496.8)<7 and -66<y<-8 or (x+372.4-.405*(y-6))**2<14 and -6<y<25):continue
  r=(.045+rng.random()**3*.235)*(.72+den*.54);hh=r*rng.uniform(.35,.94);z=fn(x,y)
  boulder(g,x,y,z,r,hh,rng.random()*6.283,rng.choice((13,13,14,15)))
 if g.v:g.obj('E'+name+' | Faceted blasted ore, ice cap and strata scatter',coll)
exec(compile((D/'FHgeo11.py').read_text(encoding='utf-8-sig'),'FHgeo11.py','exec'))
exec(compile((D/'ground_qa11.py').read_text(encoding='utf-8-sig'),str(D/'ground_qa10.py'),'exec'))
exec(compile((D/'features_geom9.py').read_text(encoding='utf-8-sig'),str(D/'features_geom9.py'),'exec'))
rockfield(EAR,'08',C1,eH,34100);rockfield(PIT,'11',C2,pH,55800)
# 11s two narrow foreground feeds rather than a pair of broad, ground-painted railways.
tip1=v(F['near_red_right']['xyz']);g1=v((-466.7211019486,77.9963035333,64.6592751513));u1=(g1-tip1).normalized()
for key,pt,ax,lenm in [('right red-and-green',tip1,u1,60.),('left inset',v(F['left_bent_end1']['xyz']),v((-.898,.411,-.158)).normalized(),54.)]:
 en=pt+ax*lenm;g=Geo();e,u,z=truss(g,pt,en,.96,.55,2.23,1)
 # curve ends before it would cut through the lower terrace; terrain is carved around the lower part downstream.
 for dl in (0.,16.,32.,48.,61.):
  if dl<lenm:mast(g,pt+ax*dl-Z*.32,pH,.225)
 if key.startswith('right'):
  light(g,pt-u*.48+z*.10,-u,e,z,7,.155);light(g,g1+u*.45,u,e,z,9,.125)
 g.obj('E11 | Survey-aligned narrow feed: '+key,C3)
# Far elevated lattice dock: use three static top pins/end. Last shallow diagonal joins the receiving floor.
A=v(FX['back_rails_left2']['xyz']);M=v(FX['back_rails_upper']['xyz']);B=v(F['back_lattice']['xyz']);E=(A-M).normalized();A=A+E*63.
g=Geo();e,u,z=truss(g,A,B,2.6,2.16,3.7,0)
for x in [0.,24.,53.,88.,123.,(B-A).length]:
 q=A+e*x;mast(g,q-Z*.94,pH,.99)
for sgn in [-1,1]:
 a=A+u*sgn*1.38+z*1.18;b=B+u*sgn*1.38+z*1.18;g.beam(a,b,.085,.091,1)
for x in [12.,27.,42.,57.,72.,87.,102.,117.]:g.beam(A+e*x-u*1.4+z*1.13,A+e*x+u*1.4+z*1.13,.082,.089,1)
e2,u2,z2=truss(g,B,v(FX['back_rails_right']['xyz']),1.74,1.24,2.7);light(g,v(F['back_lattice_lamp']['xyz']),-u2,e2,z2,7,.18)
g.obj('E11 | Cross-pit open lattice and lower transfer ramp',C3)
# Fixed physical machines whose visible cab/body anchors were recoverable.
g=Geo();bk=v(F['center_truck_bed']['xyz']);cb=v(F['center_white_cab']['xyz']);ds=cb-bk;ds.z=0;d=ds.normalized();c=.54*bk+.46*cb
carrier(g,(c.x,c.y,58.85),ds.length*1.16,5.0,4.35,math.atan2(d.y,d.x),3)
g.obj('E11 | Survey-anchored loading carriers and open hoppers',C3)
# right moving carrier: handoff point to disallow placement from camera view alone. Absolute scale constrained by nearby surveyed terrain.
sol=OO['truck_dynamic'];prior=np.array(sol['xyz']);velocity=v(sol['velocity']);direction=(v(prior[3])-v(prior[1]));direction.z=0;direction.normalize()
base=v((prior[1]+prior[3])*.5);base.z=69.03;g=Geo();carrier(g,(0,0,0),11.2,4.1,4.8,0.,3)
truck=g.obj('E11 | Independent moving open-bed carrier, n263-281 verified',C4);truck.rotation_euler=(0,.074,math.atan2(direction.y,direction.x))
# No popping: constant continuation outside observed period until wholly out of shot at both endpoints.
for n in [220,244,263,264,268,272,276,281,299,317]:
 t=(n-264)/24;truck.location=base+velocity*t;truck.keyframe_insert(data_path='location',frame=1+2.5*n)
from bpy_extras.anim_utils import action_get_channelbag_for_slot as bag
for f in bag(truck.animation_data.action,truck.animation_data.action_slot).fcurves:
 for k in f.keyframe_points:k.interpolation='LINEAR'
truck['film_requirement']='Right-edge truck is moving; static hypothesis rejected by 19-22px holdouts. 263..281 original-film independent track.'
# Small static jibs on the far right: no disconnected white blocks. The nearby passing giant is integrated by the main scene.
# Output root copies of collections, never the authors' original .blends.
C0['inputs']='2019 original 24fps n196-229; 13-frame terminal; bent transfer recovered independently.'
C2['terrain_method']='28 original-film calibrated plane sweeps; multi-neighbor depth consistency; facets and actual physical snow/ore mesh. Base border preserved.'
# Model-space wheel contacts: sample the physical triangulated surfaces with a vertical ray; fit BOTH axle lines.
from mathutils import Matrix
def curvepose(n,base,span):
 lo,hi=span
 if n<lo:
  d=lo-n;return (lo-base)-8.*(1-math.exp(-d/8.))
 if n>hi:
  d=n-hi;return (hi-base)+8.*(1-math.exp(-d/8.))
 return n-base
def seated(ob,position,vel,nb,span,L,W0,yaw,normalcap=.185):
 ob.animation_data_clear();ps=None
 e=np.array([math.cos(yaw),math.sin(yaw)]);side=np.array([-e[1],e[0]])
 sel=list(range(159,316));az=np.array(position);v0=np.array(vel)
 for nf in sel:
  pos=az+v0*curvepose(nf,nb,span)/24
  lf=[];zf=[]
  for xsign,rad in ([(.421,1),(.174,1),(.064,1),(-.050,1),(-.246,1),(-.354,1),(-.452,1)] if ob.get('native_seven_axle',False) else [(-.34,1),(-.17,1),(.29,.9)]):
   for sgn in (-1,1):
    xi=xsign*L;yi=sgn*(.347 if ob.get('native_seven_axle',False) else .418)*W0;xy=pos[:2]+e*xi+side*yi;hh=physicalH(xy[0],xy[1],lambda a,b:eH(a,b) if a>-254 else pH_math(a,b));lf.append([xi,yi,1.]);zf.append(hh)
  fit=np.linalg.lstsq(np.array(lf),zf,rcond=None)[0];slo=np.clip(fit[:2],-normalcap,normalcap);fit[2]=np.mean(np.array(zf)-np.array(lf)[:,:2]@slo)
  # Active period was solved from film; floor residuals are kept as true suspension travel, not invisibility or model tilting toward camera.
  rot=Matrix.Rotation(yaw,4,'Z')@Matrix.Rotation(-math.atan(slo[0]),4,'Y')@Matrix.Rotation(math.atan(slo[1]),4,'X')
  ob.rotation_mode='QUATERNION';q=rot.to_quaternion()
  if ps and q.dot(ps)<0:q.negate()
  ob.rotation_quaternion=q;ps=q.copy()
  ob.location=(float(pos[0]),float(pos[1]),float(fit[2]+.005));ob.keyframe_insert(data_path='location',frame=1+2.5*nf);ob.keyframe_insert(data_path='rotation_quaternion',frame=1+2.5*nf)
 for f in bag(ob.animation_data.action,ob.animation_data.action_slot).fcurves:
  for k in f.keyframe_points:k.interpolation='LINEAR'
 ob['wheel_contact_method']='6 wheel contact probes / actual composite patch BVH; C1 ease into standby outside surveyed motion.'

exec(compile((D/'receiver_geom8.py').read_text(encoding='utf-8-sig'),'receiver_geom8.py','exec'))
exec(compile((D/'prefab10.py').read_text(encoding='utf-8-sig'),'prefab10.py','exec'))
exec(compile((D/'secondary_livery11.py').read_text(encoding='utf-8-sig'),'secondary_livery11.py','exec'))
for k,ob in TRUCKS8.items():
 m=ALLM10[k];seated(ob,m['pos'],m['vel'],m['base'],m['span'],m['L'],m['W'],m['yaw'])
seated(truck,(-496.62,-40.30,69.03),velocity,264,[263,281],11.2,4.1,math.atan2(direction.y,direction.x))

for addon9 in ['skipgeom9.py','coal9.py','yardsteel10.py','hanging11_geom.py','shader11a.py']:
 exec(compile((D/addon9).read_text(encoding='utf-8-sig'),addon9,'exec'))
s['W27_early_replace']=json.dumps(oldnames)
outfile=D/'W27_early_collections_v11a.blend';bpy.data.libraries.write(str(outfile),set(COLLS),fake_user=True,compress=True)
Q=D/'qa_v11a';Q.mkdir(exist_ok=True)
s.render.resolution_x=920;s.render.resolution_y=360;s.render.resolution_percentage=100;s.render.engine='BLENDER_WORKBENCH';s.render.image_settings.file_format='JPEG';s.render.image_settings.quality=91
s.display.shading.color_type='MATERIAL';s.display.shading.light='STUDIO';s.display.shading.show_shadows=False;s.display.shading.show_cavity=True
report={'source':'2019 original film only','replace':oldnames,'objects':{},'source_world':'True Z / V3 survey'}
for c in COLLS:report['objects'][c.name]=[{'name':o.name,'verts':len(o.data.vertices),'faces':len(o.data.polygons)} for o in c.objects if o.type=='MESH']
(D/'asset_report_v11a.json').write_text(json.dumps(report,indent=2))
for n in [198,203,207,210,211,216,218,225,252,258,264,268,275,281]:
 fr=1+n*2.5;s.frame_set(int(fr),subframe=fr%1);s.render.filepath=str(Q/f'film_{n}.jpg');bpy.ops.render.render(scene=s.name,write_still=True)


# Free views isolated from film camera show actual contact, Z and whether trusses terminate in supported piers.
free=bpy.data.cameras.new('W27 diagnostic only');cam2=bpy.data.objects.new('W27 QA only freemove',free);s.collection.objects.link(cam2)
free.type='ORTHO';oldcam=s.camera;s.camera=cam2;s.frame_set(661)
for title,at,offset,scale in [('8_truss',(-206,-54,76),(-75,-120,42),95),('11_rails',(-443,83,66),(-75,-83,45),106),('11_car',(-497,-41,71),(-29,-43,17),24),('11_top',(-440,30,75),(-1,0,130),183)]:
 C=V(at);cam2.location=C+V(offset);cam2.rotation_euler=(C-cam2.location).to_track_quat('-Z','Y').to_euler();free.ortho_scale=scale;s.render.filepath=str(Q/('free_'+title+'.jpg'));bpy.ops.render.render(scene=s.name,write_still=True)
s.camera=oldcam
