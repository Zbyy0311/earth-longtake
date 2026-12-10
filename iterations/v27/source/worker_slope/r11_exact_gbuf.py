import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
W=Path(__file__).resolve().parent;s=bpy.data.scenes.get('V27 film solve | physical reference rebuild') or bpy.context.scene
if bpy.context.window:bpy.context.window.scene=s
for o in s.objects:
 if o.type=='MESH' and (any(any(a in m.name.lower() for a in ('fog','volume','mist','vapour','plume','scatter','cloud domain')) for m in o.data.materials if m) or any('vapour' in c.name.lower() for c in o.users_collection)):o.hide_set(True)
dg=bpy.context.evaluated_depsgraph_get();width,height=276,108;K=s.camera.data.lens*width/36;raw=[Vector(((x+.5-width/2)/K,(height/2-y-.5)/K,-1)).normalized()for y in range(height)for x in range(width)];N={};out=W/'r11_merged_nativegbuf';out.mkdir(exist_ok=True)
for n in [445,450,456,468,480,504,528]:
 f=1+2.5*n;s.frame_set(int(f),subframe=f%1);dg.update();Q=s.camera.matrix_world.to_quaternion();O=s.camera.matrix_world.translation;ns=np.full((height,width),-1,'i2');dp=np.full((height,width),np.nan,'f');xyz=np.full((height,width,3),np.nan,'f');angle=np.full((height,width,3),np.nan,'f')
 for i,r in enumerate(raw):
  j,x=divmod(i,width);hit,pt,normal,idx,ob,mt=s.ray_cast(dg,O,Q@r,distance=10000)
  if hit:
   if ob.name not in N:N[ob.name]=len(N)
   ns[j,x]=N[ob.name];dp[j,x]=(pt-O).length;xyz[j,x]=pt;angle[j,x]=normal
 np.savez_compressed(out/f'{n}.npz',ob=ns,depth=dp,p=xyz,n=angle);print(n,len(N),flush=True)
(out/'names.json').write_text(json.dumps(N,indent=2))

