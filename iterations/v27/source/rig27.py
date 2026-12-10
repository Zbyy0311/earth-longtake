import bpy,os,json
from pathlib import Path
from mathutils import Vector
s=bpy.context.scene;O=bpy.data.objects
names=['GiantExcavatorD_Root','Anim_Slew_Turntable.001','Anim_MainBoom_Luff.001','Anim_TripleWheel_Spin','V7_Q1_BWE_Hero_V1','V4_BWE2_BWE_Hero_V1','BWE_Hero_V1']
out={}
for k in [1,800,850,873,900,925,950,980,990,1000,1020,1060]:
 s.frame_set(k)
 d={}
 for n in names:
  o=O[n];d[n]={'local_pos':list(o.location),'rot':list(o.rotation_euler),'drot':list(o.delta_rotation_euler),'pos':list(o.matrix_world.translation),'mat_local':[[v for v in ro] for ro in o.matrix_local],'scl':list(o.scale),'child_count':len(o.children_recursive),'parent':o.parent.name if o.parent else None}
 out[k]=d
(Path(os.environ['TEMP'])/'MM_V27'/'rig_tcp26.json').write_text(json.dumps(out,indent=2))
for k in [1,873,990,1020]:
 print(k,*[(n,[round(x,1) for x in out[k][n]['pos']],[round(x,3) for x in out[k][n]['rot']],out[k][n]['scl'],out[k][n]['child_count']) for n in names[:4]])

