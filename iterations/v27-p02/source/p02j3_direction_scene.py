import bpy,json,math
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
from bpy_extras.anim_utils import action_get_channelbag_for_slot
d=Path(__file__).parent;s=bpy.context.scene;old=s.camera
dawn=875;a=887;b=1060;end=3241
def yaw(v):return math.atan2(v.y,v.x)
def S(t):
 t=max(0,min(1,t));return t*t*t*(10+t*(-15+6*t))
def sample(f):
 s.frame_set(f);return old.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.copy()
M={f:sample(f) for f in range(834,end+1)}
U=M[859].translation-M[835].translation;U.z=0;U.normalize()
V=M[1096].translation-M[1066].translation;V.z=0;V.normalize()
rz=yaw(U)-yaw(V);Q=Quaternion((0,0,1),rz)
origin=M[a].translation.copy();scale=10.
# Only a trial coordinate normalization; this is not measured film scale.
end_old=M[b].translation.copy()
dist=(b-a)*1.75
end_new=origin+dist*U+Vector((0,0,30.))
W=Matrix.Translation(end_new)@Q.to_matrix().to_4x4()@Matrix.Scale(scale,4)@Matrix.Translation(-end_old)
adj=bpy.data.objects.new('J2 QA | unified rear-chart datum',None);s.collection.objects.link(adj);adj.matrix_world=W
selected=set()
for collection in s.collection.children_recursive:
 if collection.name.startswith(('MM27S | APPROACH TO ENGINE','MM27S | Localized industrial vapour','LOOK27 | distant physical cumuliform bank')):
  selected.update(collection.all_objects)
for obj in sorted(selected,key=lambda k:k.name):
 if obj.parent in selected:continue
 obmat=obj.matrix_world.copy()
 obj.parent=adj;obj.matrix_parent_inverse=Matrix.Identity(4);obj.matrix_basis=obmat
# Use same positive-gravity similarity for terminal camera and terminal geometry.
# Earlier arm passage aligned to the native left heading, no lateral dodge.
def fix_pose(f):
 p=M[f].translation;q=M[f].to_quaternion()
 if f<dawn:return p,q
 if f<=a:
  mix=S((f-dawn)/(a-dawn))
  c=origin+U*((p-origin).dot(U));c.z=p.z
  return p.lerp(c,mix),q
 if f>=b:return W@p,Q@q
 t=(f-a)/(b-a);vel0=max(0.1,(M[a].translation-M[a-1].translation).dot(U));vel1=max(.1,scale*(M[b+1].translation-M[b].translation).dot(V))
 A=(t**3-2*t*t+t)*(b-a);B=-2*t**3+3*t*t;C=(t**3-t*t)*(b-a)
 pp=origin+U*(A*vel0+B*dist+C*vel1)
 pp.z=(2*t**3-3*t*t+1)*origin.z+A*(M[a].translation.z-M[a-1].translation.z)+B*end_new.z+C*scale*(M[b+1].translation.z-M[b].translation.z)
 # Slerp only between the anchored view and the mapped chart; does not steer around objects.
 qq=M[a].to_quaternion().slerp(Q@M[b].to_quaternion(),S(t))
 return pp,qq
cam=bpy.data.objects.new('P02j2 QA | direction locked camera, terminal with same geometry map',old.data);s.collection.objects.link(cam);cam.rotation_mode='QUATERNION';cam.parent=old
last=None
for f in range(dawn-1,end+1):
 p,q=fix_pose(f);s.frame_set(f)
 R=M[f].to_quaternion().inverted()
 loc=R@(p-M[f].translation);r=R@q
 if last:r.make_compatible(last)
 last=r.copy();cam.location=loc;cam.rotation_quaternion=r
 cam.keyframe_insert(data_path='location',frame=f);cam.keyframe_insert(data_path='rotation_quaternion',frame=f)
for fc in action_get_channelbag_for_slot(cam.animation_data.action,cam.animation_data.action_slot).fcurves:
 for k in fc.keyframe_points:k.interpolation='LINEAR'
s.camera=cam;s.frame_set(a)
# Try one rigid, static giant shift constrained by original footprint area and rebuilt ground.
# Keep a single transform for turntable and rotating mechanism.
g=s.objects['GiantExcavatorD_Root.001'];foot=s.objects['G27R4 | Shrouded landward turntable datum (level foundation)']
samples=[(Vector(M[f].translation),fix_pose(f)[0]) for f in (870,882,894,906,918,930,942,954)]
dx=sorted((new-old).x for old,new in samples)[4];dy=sorted((new-old).y for old,new in samples)[4]
terrain=next(x for x in s.objects if x.name.startswith('G27 | Actual terraced amphitheatre'))
dg=bpy.context.evaluated_depsgraph_get();tr=terrain.evaluated_get(dg);im=tr.matrix_world.inverted()
def z_at(p):
 h,z,no,i=tr.ray_cast(im@Vector((p.x,p.y,p.z+500)),im.to_3x3()@Vector((0,0,-1)))
 return (tr.matrix_world@z).z if h else None
p=g.matrix_world.translation.copy();before=z_at(p);after=z_at(p+Vector((dx,dy,0)))
if before is not None and after is not None:
 T=Matrix.Translation(Vector((dx,dy,after-before)))
 for o in (g,foot):o.matrix_world=T@o.matrix_world.copy()
s.frame_set(1)
(d/'P02j3_direction_scene_trial.json').write_text(json.dumps({'controls_a_b':[a,b],'headings_early_late_deg':[math.degrees(yaw(U)),math.degrees(yaw(V))],'scale_trial':scale,'mesh_transform':[list(z) for z in W],'roots_mapped':sum(o.parent==adj for o in selected),'giant_xy_trial':[dx,dy],'ground_sample_old_new':[before,after]},indent=2))
s['P02j2_trial']='Direction-first chart audit. Only explored on independent copy. Absolute scale and terminal visibility not accepted.'
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02j3_direction_scene_QA.blend'),relative_remap=False,compress=True)


