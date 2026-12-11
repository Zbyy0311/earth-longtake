import bpy,numpy as np
from pathlib import Path
d=Path(__file__).parent;s=bpy.context.scene
ob=next(o for o in s.objects if o.name.startswith('P02L QA | far quarry wall'));ob.data=ob.data.copy()
for ix,mat in enumerate(list(ob.data.materials)):
 if ix and mat.name.startswith('P02L2'):
  obj=mat.copy(); obj.name='P02 L3 | mixed icy sediment with no repeated material stripes';ob.data.materials[1]=obj
  nt=obj.node_tree;rr=[n for n in nt.nodes if n.type=='VALTORGB']
  for r in rr:
   r.color_ramp.elements[0].color=(.16,.211,.257,1);r.color_ramp.elements[1].color=(.54,.639,.71,1)
  break
m=np.array(ob.matrix_world.to_3x3().inverted().transposed())
for p in ob.data.polygons:
 p.material_index=1
s.frame_set(1);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02l3_farwall_mix_QA.blend'),relative_remap=False,compress=True)

