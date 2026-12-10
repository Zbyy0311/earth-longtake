import bpy,math,json,numpy as np,sys
from pathlib import Path
from mathutils import Vector
W=Path(__file__).resolve().parent;s=bpy.context.scene;tag=sys.argv[-1];A=json.loads((W/'R11_ten_fixed_stair_returns.json').read_text());out=[];DG=bpy.context.evaluated_depsgraph_get()
for c in bpy.data.collections:
 if 'vapour and mist' in c.name:c.hide_viewport=True
for key,v in A.items():
 P=Vector(v['world_xyz'])
 for jtxt,(u,vv) in v['photo_centroid_odd_control'].items():
  j=int(jtxt);f=1+j*2.5;s.frame_set(int(f),subframe=f%1);DG.update();C=s.camera.matrix_world.translation;Q=s.camera.matrix_world.to_quaternion();F=s.camera.data.lens*920/36.;RES=[]
  for du,dv in [(0,0),(-1,-.7),(1,-.7),(-1,.7),(1,.7),(-1.5,-1.35),(1.5,-1.35),(0,-1.5),(0,1.5)]:
   d=(Q@Vector(((u+du-459.5)/F,(179.5-vv-dv)/F,-1))).normalized();hit,X,N,fi,ob,M=s.ray_cast(DG,C,d,distance=500);er=float((X-P).length) if hit else 999;name=ob.name if hit else 'MISS';ma=ob.data.materials[ob.data.polygons[fi].material_index].name if hit and len(ob.data.materials)>0 else '';ok='06j |'in name and er<.72 and ('frost' in ma.lower() or 'ice' in ma.lower() or 'worn' in ma.lower());RES.append([du,dv,name,ma,round(er,3),ok,round((X-C).length,3)if hit else 999])
  out.append(dict(feature=key,n=j,native_uv=[u,vv],exact_independent_center=RES[0],in_1p5pixel_footprint=any(x[5]for x in RES),center_euclidean_world_delta_m=RES[0][4],hits=RES))
q={'n':len(out),'center_own':sum(x['exact_independent_center'][5]for x in out),'own_1p5px':sum(x['in_1p5pixel_footprint']for x in out),'center_delta_median_p90':np.percentile([x['center_euclidean_world_delta_m']for x in out],[50,90]).round(3).tolist(),'by_'+tag:out};(W/f'{tag}_original_vent_blind_rays.json').write_text(json.dumps(q,indent=1));print(tag,{k:v for k,v in q.items() if not k.startswith('by_')},flush=True)
