import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
d=Path(__file__).parent;s=bpy.context.scene
rr=s.objects['P02N | V3_SpaceStation_Root']
parts=[o for o in rr.children_recursive if o.type=='MESH']
T=[]
for o in parts:
 T.append(BVHTree.FromPolygons([v.co for v in o.data.vertices],[tuple(p.vertices) for p in o.data.polygons]))
xyz=[[] for _ in parts];inv=[[] for _ in parts]
for f in range(2520,2971):
 s.frame_set(f);g=bpy.context.evaluated_depsgraph_get();x=s.camera.evaluated_get(g).matrix_world.translation
 for k,o in enumerate(parts):
  m=o.evaluated_get(g).matrix_world.inverted()
  xyz[k].append(list(m@x));inv[k].append(np.array(m.to_3x3()))
xyz=np.asarray(xyz);inv=np.asarray(inv)
def test(delta,detail=False):
 u=xyz-inv@np.array(delta);clear=900.
 for k,t in enumerate(T):
  for i in range(1,u[k].shape[0]):
   a=Vector(u[k,i-1]);b=Vector(u[k,i]);r=b-a;l=r.length
   if l>.0001 and t.ray_cast(a,r/l,l)[0] is not None:return None
   if i%2==0:
    _,_,_,dist=t.find_nearest(b,clear)
    if dist is not None:clear=min(clear,dist)
 return clear
s.frame_set(2700);g=bpy.context.evaluated_depsgraph_get();R=s.camera.evaluated_get(g).matrix_world.to_3x3();x=R.col[0];y=R.col[1];z=R.col[2]
cand=[];second=[]
for r in (40,80,120,160,220,320,460,640,860,1150,1450,1850):
 for a in range(24):
  theta=a*math.tau/24;dx=math.cos(theta)*x+math.sin(theta)*y
  for q in (0,-.25,.25):
   delta=dx*r+z*(r*q);clear=test(delta)
   if clear is not None and clear>=1.8:cand.append((delta.length,float(clear),list(delta)))
 if cand:break
cand.sort(key=lambda x:(round(x[0]/45),-x[1],x[0]));print('CLEAR',len(cand),cand[:8],flush=True)
(d/'P02p_station_offset_candidates.json').write_text(json.dumps(cand,indent=1))
assert cand,'station collision clearance remains'
W=rr.parent.matrix_world.to_3x3().inverted()
rr.location += W@Vector(cand[0][2])
s.frame_set(1);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02p_54_collision_QA.blend'),relative_remap=False,compress=True)
