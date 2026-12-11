import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
d=Path(__file__).parent;s=bpy.context.scene
s.frame_set(950)
g=s.objects['GiantExcavatorD_Root.001'];base=s.objects['G27R4 | Shrouded landward turntable datum (level foundation)']
original=g.matrix_world.copy()
assert abs(original.translation.x+1272)<.1,original.translation
# Identified in the eight-track seating probe; median support 196.70u, max .07u deviation.
for o in (g,base):o.matrix_world=Matrix.Translation(Vector((6,8,0)))@o.matrix_world.copy()
o11=next(o for o in s.objects if o.name.startswith('MM27S | 11a | Finite surveyed east'))
o11.animation_data_clear();o11.hide_render=True
# Corrections are geometric, away from the 14s witnesses and from crawler feet.
# Cut only the part of the existing snow surface above the now-locked path, with a continuous falloff.
names=('G27 | Mined rock + packed snow drainage','G27 | Actual terraced amphitheatre')
data={}
def hits():
 ret=[];prev=None
 for f in range(1040,1141):
  s.frame_set(f);df=bpy.context.evaluated_depsgraph_get();p=s.camera.evaluated_get(df).matrix_world.translation.copy()
  if prev is not None:
   dx=p-prev;L=dx.length
   if L>.001:
    n=dx.normalized();q=prev
    for _ in range(13):
     rest=L-(q-prev).length
     if rest<=0:break
     yes,v,no,i,o,ma=s.ray_cast(df,q,n,distance=rest)
     if not yes:break
     if not o.hide_render and o.name.startswith(names):ret.append((f,o.name,list(v)));break
     q=v+.003*n
  prev=p
 return ret
def smooth(x):x=np.clip(x,0,1);return x*x*x*(10+x*(-15+6*x))
baseline=hits()
for j in range(2):
 bad=hits()
 if not bad:break
 for objname in set(o for f,o,p in bad):
  ob=s.objects[objname]
  if j==0:ob.data=ob.data.copy()
  wp=np.array(ob.matrix_world);V=np.empty(len(ob.data.vertices)*3,'f');ob.data.vertices.foreach_get('co',V);V=V.reshape(-1,3);w=V@wp[:3,:3].T+wp[:3,3]
  delta=np.zeros(len(w))
  for f,o,p in bad:
   if o!=objname:continue
   xy=np.linalg.norm(w[:,:2]-np.array(p[:2]),axis=1)
   a=(14 if j==0 else 8)*smooth((68-xy)/48)
   delta=np.maximum(delta,a)
  w[:,2]-=delta
  iv=np.linalg.inv(wp)
  V=(w@iv[:3,:3].T+iv[:3,3]).astype('f')
  ob.data.vertices.foreach_set('co',V.ravel());ob.data.update()
  key=data.setdefault(objname,[])
  key.append({'modified_vertices':int(np.count_nonzero(delta)),'z_delta_max':float(delta.max())})
 bpy.context.view_layer.update()
post=hits()
(d/'P02j4_ground_changes.json').write_text(json.dumps({'begin_hits':baseline,'end_hits':post,'moved_giant_xy':[6,8],'geometry':data},indent=1))
# Camera was never edited by this stage.
s.frame_set(1);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02j4_grounded_layout_QA.blend'),relative_remap=False,compress=True)

