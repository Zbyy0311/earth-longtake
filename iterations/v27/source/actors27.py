import bpy,os,math,json
from pathlib import Path
from mathutils import Vector
T=Path(os.environ['TEMP'])/'MM_V27';s=bpy.data.scenes['V27 film solve | physical reference rebuild']
if bpy.context.window:bpy.context.window.scene=s
base=(T/'build_survey27b.py').read_text(encoding='utf-8-sig')
root=Path(r'E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1')/'v26-original-film-quarry'/'MM_54s_V26_Model.blend'
a=bpy.data.collections.new('V27 FILM | independent refitted machine actors');s.collection.children.link(a)
# File is appended, not linked. Local copies only: prior delivered work is left intact.
sets=(
 ('BWE_Hero_V1',('BWE_','Anim_','Rig_')),
 ('V7_Q1_BWE_Hero_V1',('V7_Q1_',)),
 ('V4_BWE2_BWE_Hero_V1',('V4_BWE2_',)),
 ('GiantExcavatorD_Root',('EXCD_','V19 |','V12 | Upper enclosed service gallery','V12 | Upper service','Anim_TripleWheel','Anim_MainBoom_Luff.001','Anim_Slew_Turntable.001'))
)
def include(name):
 if name in [n for n,b in sets]:return True
 return name.startswith(('BWE_','Rig_Crawler','V7_Q1_','V4_BWE2_','EXCD_','V19 |','V12 | Upper enclosed service gallery','V12 | Upper service','Anim_TripleWheel','Anim_MainBoom_Luff','Anim_Slew_Turntable','Anim_BucketWheel','Anim_CrawlerTrack','Anim_DischargeBoom'))
with bpy.data.libraries.load(str(root),link=False) as (src,dst):
 wanted=[n for n in src.objects if include(n)];dst.objects=wanted.copy()
objs={n:o for n,o in zip(wanted,dst.objects) if o}
places={'BWE_Hero_V1':(-617,14,83),'V7_Q1_BWE_Hero_V1':(-449,-47,78.8),'V4_BWE2_BWE_Hero_V1':(-842,81,110),'GiantExcavatorD_Root':(-1242.9,254.4,208.0)}
for name,loc in places.items():
 R=objs[name]
 R.location=loc
 if name=='V7_Q1_BWE_Hero_V1':
  R.rotation_euler.z+=math.radians(-42)
  R.scale*=1.02
 if name=='V4_BWE2_BWE_Hero_V1':
  R.rotation_euler.z+=math.radians(20)
 if name=='GiantExcavatorD_Root':
  R.scale=(1.17,1.17,1.17);R.rotation_euler=(0.,0.,0.)
  H=objs['Anim_MainBoom_Luff.001'];G=objs['Anim_Slew_Turntable.001'];K=objs['Anim_TripleWheel_Spin']
  H.animation_data_clear();G.animation_data_clear()
  # Extension and axial compensation: housing/truss spans lengthen while cutter teeth preserve proportions.
  H.scale.y=155/74;K.scale.y/=H.scale.y;K.scale*=.88
  # Clear previous temporary fake flyby motions. Angles instead rotate about the real pivots.
  G.delta_rotation_euler=(0,0,0);H.delta_rotation_euler=(0,0,0)
  keys=[(10.4,214,-17),(12.1,208,-18),(13.6,183,-15),(14.25,155,-13),(14.8,145,-11.8),(15.4,139,-10.6),
   (16.5,137.86,-8.7),(17.4,133,-7),(18.05,124,-4),(19,118,-2)]
  for t,azi,luff in keys:
   f=1+t*60
   G.rotation_euler.z=math.radians(azi);G.keyframe_insert('rotation_euler',index=2,frame=f)
   H.rotation_euler.x=math.radians(luff);H.keyframe_insert('rotation_euler',index=0,frame=f)
  from bpy_extras.anim_utils import action_get_channelbag_for_slot as bag
  for ob in (H,G):
   for fc in bag(ob.animation_data.action,ob.animation_data.action_slot).fcurves:
    for q in fc.keyframe_points:q.handle_left_type='AUTO_CLAMPED';q.handle_right_type='AUTO_CLAMPED'
 allpart=[R,*R.children_recursive]
 for ob in allpart:
  if ob.name not in a.objects:
   a.objects.link(ob)
print('IMPORTED',[(n,len(objs[n].children_recursive)) for n in places])
# Ground these actuators on mesh surfaces, not a tilted global scene.
c=a
exec(base[base.index('def surface'):base.index('# 8.46s')])
pts=[(-1239,252,208,83,95),(-843,81,110,51,69),(-617,9,83,58,62)]
from mathutils.noise import noise
import random
Random=random.Random(90271)
def n(x,y,k):return noise(Vector((x*k,y*k,11.5)))
def sm(t):t=max(0,min(1,t));return t*t*(3-2*t)
for xc,yc,zc,L,W in pts:
 N=73
 for i in range(N):
  for j in range(N):
   u=(i/(N-1)-.5)*2; w=(j/(N-1)-.5)*2;x=xc+u*L;y=yc+w*W
   rg=math.sqrt(u*u+w*w)
   # The central feet retain a level bearing surface; grading occurs only near extents.
   z=zc-(19.+7.*n(x,y,.035))*sm((rg-.68)/.49)+(.8*n(x,y,.085))*sm((rg-.62)/.32)
   v.append((x,y,z))
 for i in range(N-1):
  for j in range(N-1):
   k=i*N+j;f.append((k,k+N,k+N+1,k+1));x=xc+(i/(N-1)-.5)*2*L;y=yc+(j/(N-1)-.5)*2*W
   m.append(2 if n(x,y,.054)<-.12 else 0)
 o=mesh(f'V27 | Bearing surfaces at measured machine installation {xc}',a)
 for f0 in o.data.polygons:f0.use_smooth=True
s.frame_set(1);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(T/'MM_pre_engine_V27_actors_candidate.blend'))
d=T/'actor_survey';d.mkdir(exist_ok=True)
for j in (258,264,268,278,294,300,308,318,329,337,341,347,357,365,376,384,396,408,413,424,428,431,437):
 f=1+j*2.5;s.frame_set(int(f),subframe=f%1);s.render.filepath=str(d/f'{j:04}.jpg');bpy.ops.render.render(scene=s.name,write_still=True)

