import bpy,os,math,random,json
from pathlib import Path
from mathutils import Vector
from mathutils.noise import noise
T=Path(os.environ['TEMP'])/'MM_V27'
base=(T/'build_survey27b.py').read_text(encoding='utf-8-sig')
# Reuse only concrete geometry helpers from calibration file, never rebuild the camera or prior segment here.
head=base[base.index('def surface'):base.index('# 8.46s')]
s=bpy.data.scenes['V27 film solve | physical reference rebuild']
if bpy.context.window:bpy.context.window.scene=s
C=s.camera
c=bpy.data.collections.new('V27 FILM | 10.5–11.5 measured staging and benches');s.collection.children.link(c)
exec(head)
r=random.Random(27011)
# Reference points correspond to terrain categories projected onto original retained solve at n264
# then spatially traced against n258/261/268/272. Depth mode primitives kept separate from boom.
zones=[
 (-482,-24,70.0,17,32,3.5),(-504,-66,67.9,19,15,1.5),(-465,4,77.2,21,21,2.0),
 (-435,16,70.8,30,22,2.5),(-417,73,65.7,28,21,2.2),(-386,43,66.4,40,33,3.3),
 (-349,54,66.0,52,43,3.1),(-327,62,65.9,41,31,2.8),(-301,90,69.2,41,31,1.8),
 (-289,-14,74,33,28,1.5),(-432,-73,72.7,37,31,2.6),(-459,-45,81,32,27,3.1),
 (-463,-105,79.6,45,28,1.7),(-447,-129,92,45,42,1.6),(-458,-190,93.8,63,35,1.1)]
def ease(x):x=max(0,min(1,x));return x*x*(3-2*x)
def n(x,y,k):return noise(Vector((x*k,y*k,21.5)))
def H(x,y):
 d=sum(a0*math.exp(-((x-a)/w)**2-((y-b)/h0)**2) for a,b,z,w,h0,a0 in zones)
 u=sum(z*a0*math.exp(-((x-a)/w)**2-((y-b)/h0)**2) for a,b,z,w,h0,a0 in zones)
 h=(u+.03*(55+.012*(x+430)))/(d+.03)
 # Front low ridge hoods the lower staging in 10.75, then opens as the camera rises and travels.
 ridge=-439+.16*y+.0018*(y-18)**2
 h+=5.4*math.exp(-((x-ridge)/9.6)**2)*math.exp(-((y-18)/48)**2)
 h+=1.4*n(x,y,.084)+.70*n(x,y,.22)
 # Secondary quarry bench right of the excavator, seen just beyond the scattered props.
 h+=4.1*ease((-65-y)/38)*ease((x+512)/70)
 return h
Nx=183;Ny=181;X0=-560;Y0=-239;step=1.92
for x in range(Nx):
 for y in range(Ny):
  xx=X0+x*step;yy=Y0+y*step
  v.append((xx,yy,H(xx,yy)))
for x in range(Nx-1):
 for y in range(Ny-1):
  i=x*Ny+y;f.append((i,i+Ny,i+Ny+1,i+1));xp=X0+x*step;yp=Y0+y*step;macro=n(xp,yp,.038)+.32*n(xp,yp,.11)
  m.append(6 if (macro<-.17 and 63<H(xp,yp)<76) else (2 if macro<-.06 else 0))
bed=mesh('V27 | Rebuilt 11 second three-tier snow staging apron')
for poly in bed.data.polygons:poly.use_smooth=True

# Two rough rail routes appear near the lower left quadrant. Their feet are drawn onto the resolved terrain.
routes=[([(-500,107),(-449,90),(-415,77),(-383,63),(-352,55),(-319,45)],2.9),
 ([(-484,96),(-450,74),(-418,61),(-384,44),(-361,28),(-327,9)],3.16)]
for P,w0 in routes:
 for (x0,y0),(x1,y1) in zip(P,P[1:]):
  e=Vector((x1-x0,y1-y0,0));L=e.length;e.normalize();aa=Vector((-e.y,e.x,0))
  for k in range(max(1,math.ceil(L/.8))):
   Q=Vector((x0,y0,0))+min(L,k*.8)*e;E=Vector((x0,y0,0))+min(L,(k+1)*.8)*e
   def setZ(T,d=0):return Vector((T.x,T.y,H(T.x,T.y)+d))
   for q in (-1,1):
    a0=Q+q*w0/2*aa;b0=E+q*w0/2*aa;prism(setZ(a0,.11),setZ(b0,.11),.13,.12,3)
   if k%3==0:prism(setZ(Q-aa*w0*.61,.028),setZ(Q+aa*w0*.61,.028),.24,.14,2)
mesh('V27 | Twin lower-left rail approaches in the film staging')

def ft(x,y,z,a,b,ht,q,mat):
 d=Vector((math.cos(q),math.sin(q),0));u=Vector((-d.y,d.x,0));ctr=Vector((x,y,z))
 put([ctr+d*A+u*B+Vector((0,0,K)) for K in (0,ht) for A,B in ((-a/2,-b/2),(a/2,-b/2),(a/2,b/2),(-a/2,b/2))],F,mat)
def truck(x,y,angle,L,k,taper):
 z=H(x,y); a0=Vector((x,y,z)); e=Vector((math.cos(angle),math.sin(angle),0));p=Vector((-e.y,e.x,0))
 def box(off,side,ht,l,w,d,mi):
  z=a0+e*(off*L)+p*(side*L);ft(z.x,z.y,z.z+ht*L,l*L,w*L,d*L,angle,mi)
 box(0,0,.085,1.0,.31,.10,1)
 box(.28,0,.18,.37,.34,.24,k)
 box(.42,0,.32,.034,.252,.069,8)
 box(-.17,0,.17,.55,.38,.055,2)
 box(-.425,0,.22,.04,.39,.16,k)
 for e0 in (-1,1):
  box(-.166,e0*.177,.21,.55,.04,.14,k)
  box(.48,e0*.12,.18,.024,.034,.035,5)
  for a in (-.31,-.17,.21):
   c=a0+e*L*a+p*e0*.155*L
   z0=H(c.x,c.y);q=.078*L;vv=[]
   for b in (-.04*L,.04*L):
    for j in range(12):
     t=j*math.tau/12;v0=c+p*b+e*(math.cos(t)*q)+Vector((0,0,z0-c.z+q+math.sin(t)*q))
     vv.append(v0)
   ff=[(j,(j+1)%12,(j+1)%12+12,j+12) for j in range(12)]+[tuple(range(11,-1,-1)),tuple(range(12,24))]
   put(vv,ff,1)
 for a in (0,1,2):
  box(-.30+a*.15,0,.228,.072,.28,.03,6 if a%2 else 1)
# Matched separate clusters: distant left staging, central settling area and prominent close right props.
fleet=[(-321,78,-.31,12.2,7),(-341,61,.21,9.8,2),(-355,53,.17,12.1,2),(-368,41,.14,10.1,7),
       (-413,76,-.43,9.2,7),(-428,60,-.06,9.7,1),(-438,42,.29,8.7,7),
       (-493,-61,.24,11.2,2),(-511,-67,-.49,10.7,7),(-529,-49,.14,8.0,2),(-474,-89,.47,7.8,2)]
for i,p0 in enumerate(fleet):truck(*p0,i%2)
mesh('V27 | Seated staging vehicles and separate near-right props')
# Lattice bridge reads as skeletal silhouettes in n259–272, not white slabs.
aa=Vector((-271,110,95));bb=Vector((-285,-21,92));d=(bb-aa);LL=d.length;d.normalize();offset=Vector((-d.y,d.x,0))
for q in (-1,1):
 for k in (0.,2.2):
  a=aa+offset*q*1.4+Vector((0,0,k));b=bb+offset*q*1.4+Vector((0,0,k));prism(a,b,.27,.33,2)
 for i in range(33):
  a=aa+offset*q*1.4+d*4*i;b=aa+offset*q*1.4+d*4*(i+1);prism(a,b+Vector((0,0,2.2)),.17,.17,2)
for x in (0,18,42,71,94,119):
 p=aa+d*x
 for q in (-1,1):
  a=p+offset*(q*1.4);prism((a.x,a.y,H(a.x,a.y)),a,.31,.68,2)
mesh('V27 | Elevated far-left cross lattice from original 11s background')
for i in range(6300):
 x=r.uniform(-542,-282);y=r.uniform(-148,128);k=n(x,y,.065)+.7*n(x,y,.12)
 if r.random()>.19+.22*k or (x+454)**2+(y+45)**2<27**2:continue
 if any(math.hypot(x-v[0],y-v[1])<v[3]*.65 for v in fleet):continue
 z=H(x,y)
 rad=r.uniform(.15,.82) if r.random()<.83 else r.uniform(.82,2.0);q0=r.uniform(0,math.tau);q=r.randint(4,7)
 vv=[]
 for dz,fac in ((-.14,.62),(.1,1),(.52,.49)):
  for j in range(q):
   a=q0+j*math.tau/q;rr=rad*fac*r.uniform(.72,1.19)
   vv.append((x+rr*math.cos(a),y+rr*math.sin(a)*r.uniform(.8,1.18),z+dz*rad))
 ff=[];mm=[]
 for j0 in range(2):
  for l in range(q):
   h=(l+1)%q;a=j0*q
   ff.append((a+l,a+h,a+q+h,a+q+l));mm.append(2 if j0==0 else r.choice((0,0,6)))
 ff.append(tuple(range(2*q,3*q)));mm.append(r.choice((0,6,2)));put(vv,ff,mm)
mesh('V27 | Seated broken ground and dark rock variation around both marked areas')
s['V27_11s_scope']='Scoped terrain and props revision, not whole-film approval.'
s.frame_set(661);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(T/'MM_pre_engine_V27_3sections.blend'))
d=T/'survey_11';d.mkdir(exist_ok=True)
for j in (253,256,259,261,264,266,268,272,276):
 fr=1+2.5*j;s.frame_set(int(fr),subframe=fr%1);s.render.filepath=str(d/f'{j:04d}.jpg');bpy.ops.render.render(scene=s.name,write_still=True)

