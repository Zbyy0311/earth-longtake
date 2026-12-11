import bpy,json,numpy as np,sys
from pathlib import Path
from mathutils import Vector
from collections import Counter
d=Path(__file__).parent;s=bpy.context.scene
base=Path(bpy.data.filepath).stem
media={o.name for o in s.objects if o.type=='MESH' and (o.hide_render or o.get('air_only_not_geometry') or any(m and m.node_tree and any(n.type=='OUTPUT_MATERIAL' and n.inputs['Volume'].is_linked for n in m.node_tree.nodes) for m in o.data.materials))}
hits=[];P=None;skip=set()
for f in range(1,3242):
 s.frame_set(f);g=bpy.context.evaluated_depsgraph_get();Q=s.camera.evaluated_get(g).matrix_world.translation.copy()
 if P is not None:
  e=Q-P;L=e.length
  if L>.00001:
   u=e/L;q=P.copy()
   for j in range(33):
    rem=L-(q-P).length
    if rem<=0:break
    yes,z,n,i,o,m=s.ray_cast(g,q,u,distance=rem)
    if not yes:break
    if o.name not in media and o.type=='MESH' and not o.hide_render:
     hits.append([f,o.name,list(z),float((z-P).length),len(o.data.polygons)])
    else:skip.add(o.name)
    q=z+u*min(.075,max(.003,L*.0002))
 P=Q
out={'hits':hits,'counts':Counter(k[1] for k in hits),'media_crossed':sorted(skip)}
(d/(base+'_solid_54_native.json')).write_text(json.dumps(out,indent=1))
print('TOTAL',len(hits),out['counts'],flush=True)
