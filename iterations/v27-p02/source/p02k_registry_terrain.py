import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
d=Path(__file__).parent;s=bpy.context.scene;s.frame_set(1085)
anchor=s.objects['J2 QA | unified rear-chart datum']
W=np.asarray(anchor.matrix_world,dtype=float);I=np.linalg.inv(W)
dg=bpy.context.evaluated_depsgraph_get()
geom_names=('G27 | Mined rock + packed snow drainage','G27 | Actual terraced amphitheatre')
objs=[o for o in s.objects if o.name.startswith(geom_names)]
ref=[o for o in s.objects if o.name.startswith(('MM27S | 01 | Crest roof','MM27S | 03b | Closed portal','MM27S | 04 | Descending slatted'))]
def world_vertices(o):
 e=o.evaluated_get(dg);m=np.array(e.matrix_world);r=np.empty(len(e.data.vertices)*3,'f');e.data.vertices.foreach_get('co',r);v=r.reshape(-1,3)@m[:3,:3].T+m[:3,3]
 return v,[list(f.vertices) for f in e.data.polygons]
def bvh(v,faces):return BVHTree.FromPolygons([Vector(x) for x in v],faces)
D={};base=[];corr=np.concatenate([world_vertices(o)[0] for o in ref],axis=0)
for o in objs:
 v,faces=world_vertices(o);D[o.name]=v;T=bvh(v,faces);base.append((o.name,T))
# Horizontal ridgeline direction follows the actual terminal fixture datum; no frame-dependent material or terrain.
u=W[:2,1].copy();u=u/np.linalg.norm(u);v=np.array([-u[1],u[0]])
ori=np.array([-1750.,510.])
aa=(corr[:,:2]-ori)@u;bb=(corr[:,:2]-ori)@v
F=np.array([aa.min(),aa.max(),bb.min(),bb.max()])
O=ori;DOWN=Vector((0,0,-1))
def sm(t):
 t=np.clip(t,0,1);return t*t*t*(10+t*(-15+6*t))
def ray(T,x,y,z):
 h,*_=T.ray_cast(Vector((x,y,z)),DOWN,4000)
 return None if h is None else h.z
def donor(x,y):
 p=I@np.array([x,y,0.,1.])
 hits=[ray(T,p[0],p[1],900.) for k,T in base]
 hs=[k for k in hits if k is not None]
 if not hs:return None
 return (W@np.array([p[0],p[1],max(hs),1.]))[2]
report={}
for o in objs:
 P=D[o.name].copy();dr=P[:,:2]-O;A=dr@u;B=dr@v
 # Feather a static chart overlap. Keep pre-17s plateau untouched using measured s direction.
 ww=sm((A-max(-65,F[0]-180))/170)*sm((F[1]+170-A)/155)*sm((B-F[2]+150)/120)*sm((F[3]+150-B)/120)
 ww*=sm((-1540-P[:,0])/120)
 ii=np.flatnonzero(ww>1e-7);stats=[0,0];V=P.copy()
 for k in ii:
  tar=donor(*P[k,:2])
  if tar is None:stats[1]+=1;continue
  stats[0]+=1;V[k,2]+=ww[k]*(tar-P[k,2])
 M=np.linalg.inv(np.array(o.matrix_world));o.data=o.data.copy();q=(V@M[:3,:3].T+M[:3,3]).astype('f');o.data.vertices.foreach_set('co',q.ravel());o.data.update()
 report[o.name]={'observed_donor_hit_miss':stats,'edited':int(np.sum(abs(V[:,2]-P[:,2])>1e-4)),'z_range':np.percentile(V[ii,2]-P[ii,2],[0,10,50,90,100]).tolist() if len(ii) else []}
(d/'P02k_registry_terrain.json').write_text(json.dumps({'window':F.tolist(),'report':report},indent=1))
s.frame_set(1);s['P02K']='Experimental terminal-chart terrain graft. Camera and excavators unchanged. Check late occlusion, slopes, and native penetration before counting as repaired.'
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02k_registered_terrain_QA.blend'),relative_remap=False,compress=True)

