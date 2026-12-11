import bpy,math,json
from pathlib import Path
from mathutils import Matrix,Vector
d=Path(__file__).parent;s=bpy.context.scene
src=(bpy.data.collections['V3_25_to_43s_Engine_And_Earth'],bpy.data.collections['V3_43_to_54s_SpaceStation'])
adj=s.objects['J2 QA | unified rear-chart datum']
dest=bpy.data.collections.new('P02N TEST | physically registered Earth and space station')
s.collection.children.link(dest)
old=[o for col in src for o in col.all_objects if o.name not in ('V3_Hero_PlanetaryEngine_Structure','V3_Hero_PlanetaryEngine_CraterCore','V3_Hero_Engine_CloudCollar')]
s.frame_set(1); clones={}
for o in old:
 q=o.copy();q.name='P02N | '+o.name;dest.objects.link(q);clones[o]=q
for o,q in clones.items():
 if o.parent in clones:q.parent=clones[o.parent]
 elif o.parent is None:q.parent=adj;q.matrix_parent_inverse=Matrix.Identity(4)
 else: raise RuntimeError(o.name)
# Ray range must scale with the registered late chart; preserve focal length and camera motion.
s.camera.data=s.camera.data.copy();s.camera.data.clip_end=max(s.camera.data.clip_end,12000000.)
s.frame_set(1);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02n_tail_registered_QA.blend'),relative_remap=False,compress=True)
print('TAIL_OBJECTS',[(o.name,o.type) for o in old])
