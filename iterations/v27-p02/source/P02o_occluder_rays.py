import bpy,math,json,numpy as np
from pathlib import Path
from mathutils import Vector
d=Path(__file__).parent;s=bpy.context.scene
named=[o.name for o in s.objects if o.type=='MESH' and (o.hide_render or o.get('air_only_not_geometry') or any(m and m.node_tree and any(n.type=='OUTPUT_MATERIAL' and n.inputs['Volume'].is_linked for n in m.node_tree.nodes) for m in o.data.materials))]
skip=set(named);out=[]
for n in list(range(0,620,6))+[624,627,630,633,636,640,648,656,664,688,720]:
 f=1+n*2.5;s.frame_set(int(f),subframe=f%1);g=bpy.context.evaluated_depsgraph_get();c=s.camera.evaluated_get(g);M=c.matrix_world.copy();P=M.translation
 foc=c.data.lens/(c.data.sensor_width/920);rot=M.to_3x3()
 for y in np.linspace(.035,.965,11):
  for x in np.linspace(.025,.975,18):
   u=(rot@Vector(((x-.5)*920/foc,(.5-y)*360/foc,-1))).normalized();q=P.copy();L=120000.
   for it in range(20):
    yes,h,no,i,o,mat=s.ray_cast(g,q,u,distance=max(0,L-(q-P).length))
    if not yes:break
    if o.type=='MESH' and o.name not in skip and not o.hide_render:
     L=(h-P).length;break
    q=h+u*.02
   out.append((n,list(P),list(u),float(L)))
(d/'P02o_base_occlusion.json').write_text(json.dumps(out,separators=(',',':')))
print('KNOWN_OCCLUSION_RAYS',len(out),flush=True)
