import bpy,sys,os,json,math
from pathlib import Path
from mathutils import Vector
T=Path(os.environ['TEMP'])/'MM_V27';W=T/'worker_quarry';dest=W/'r11f';dest.mkdir(exist_ok=True)
s=bpy.data.scenes['V27 film solve | physical reference rebuild'];bpy.context.window.scene=s;co=bpy.data.collections['QUARRY27 | gravity survey terrain and physical excavators'];# 60Hz centre path sweep - check for solid collisions and near-field inset without camera modification.
dg=bpy.context.evaluated_depsgraph_get();solid={o.name for o in co.all_objects if o.type=='MESH'};previous=None;hits=[];close=[];K=549.437
checks=0
for f in range(1,1155):
 s.frame_set(f);mat=s.camera.matrix_world;C=mat.translation.copy();M=mat.to_3x3()
 if previous is not None:
  d=C-previous
  if d.length>.00001:
   yes,lo,no,fi,o,obmat=s.ray_cast(dg,previous,d.normalized(),distance=d.length)
   if yes:hits.append({'f':f,'original_n':round((f-1)/2.5,2),'object':o.name,'world':list(lo),'owned':o.name in solid})
 previous=C
 for uv in [(460,180),(2,2),(917,2),(917,357),(2,357),(230,95),(690,95),(690,268),(229,268),(460,8),(460,351),(5,180),(914,180)]:
  ray=(M@Vector(((uv[0]-460)/K,(180-uv[1])/K,-1))).normalized()
  yes,lo,no,fi,o,obmat=s.ray_cast(dg,C,ray,distance=1.25)
  if yes:close.append({'f':f,'uv':uv,'object':o.name,'d':(lo-C).length,'owned':o.name in solid})
 checks+=1
(dest/'FULL_60HZ_COLLISIONS.json').write_text(json.dumps({'centre_hits':hits,'near':close,'frames':checks,'nearfield_rays':checks*13,'through_seconds':(1154-1)/60},indent=1));print('DONE60',checks,'hits',[(z['f'],z['object']) for z in hits], 'owned_close',len([r for r in close if r['owned']]),flush=True)









