import bpy,os,math,json,sys
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view as project
t=Path(os.environ['TEMP'])/'MM_V27'
s=bpy.data.scenes['V27 film solve | physical reference rebuild'];c=s.camera
if bpy.context.window:bpy.context.window.scene=s
def set_frame(f):s.frame_set(int(f),subframe=f-int(f))
volume_objs=set()
for co in bpy.data.collections:
 if any(t in co.name for t in ('Localized industrial vapour and mist','diffuse daylight and broad aerial perspective')):
  for o in co.all_objects:
   if o.type=='VOLUME' or (o.type=='MESH' and any(
     mat and mat.node_tree and any(n.type in {'PRINCIPLED_VOLUME','VOLUME_SCATTER','VOLUME_ABSORPTION'}
       for n in mat.node_tree.nodes) for mat in o.data.materials)):
    volume_objs.add(o.name)
def solid(o):return not (o.hide_render or o.type=='VOLUME' or o.name in volume_objs or o.get('atmosphere_only_no_collision',False))
trackdata=json.loads((t/'anchors_18to23.json').read_text())['tracks']
trackdata['chute_tip']=json.loads((t/'anchors_08_chute.json').read_text())['chute_tip']
uv_audit={}
for n in ['red_west','red_east','chute_tip']:
 tr=trackdata[n];a=[]
 for f,u,v in tr['observations']:
  set_frame(1+2.5*f);p=project(s,c,Vector(tr['xyz']))
  r=(p.x*920,(1-p.y)*360);e=math.hypot(u-r[0],v-r[1]);a.append(dict(frame=f,film=[u,v],camera_render=[round(x,2) for x in r],err=round(e,3)))
 uv_audit[n]=a
old=None;hits=[];near=[];rates=[];frames=[]; issues=[]; prior_delta=None; prior_step=None
for j in range(1,1580):
 set_frame(j)
 de=bpy.context.evaluated_depsgraph_get();m=c.matrix_world;cp=m.translation.copy();cq=m.to_quaternion()
 if old:
  p,q=old
  dx=cp-p
  if dx.length>1e-6:
   # Full mesh visibility, with invisible survey-only and pure volumetric geometry excluded.
   st=p.copy();left=dx.length
   for _ in range(24):
    if left<1e-5:break
    ok,h,n,k,o,x=s.ray_cast(de,st,dx.normalized(),distance=left)
    if not ok:break
    if solid(o):
     hits.append(dict(frame=j,t=(j-1)/60,object=o.name,point=list(h)));break
    left-=(h-st).length+.003;st=h+dx.normalized()*.003
  q0=q.rotation_difference(cq);ang=math.degrees(min(q0.angle,math.tau-q0.angle))*60
  rates.append([j,dx.length*60,ang])
  if prior_delta is not None:
   accel=(dx-prior_delta).length*3600
   angular_speed_delta=(ang-prior_step)*60
   issues.append(dict(frame=j,t=(j-1)/60,linear_accel=round(accel,5),angular_speed_delta=round(angular_speed_delta,5)))
  prior_delta=dx.copy();prior_step=ang
 old=(cp,cq)
 for dir in (Vector((0,0,-1)),):
  ok,h,n,k,o,x=s.ray_cast(de,cp,dir,distance=6)
  if ok and solid(o):
   if j%10==0:near.append(dict(frame=j,t=(j-1)/60,object=o.name,clearance=round((cp-h).length,4)))
 if j%30==1:frames.append([j,[float(x) for x in cp],float(c.data.lens),[float(x) for x in cq]])
def flatten(g):return [a['err'] for a in g]
rep=dict(source='2019 original film calibrated camera and control point observations',stage=sys.argv[-1],reprojection=uv_audit,max_errors={n:max(flatten(a)) for n,a in uv_audit.items()},collision_scan=dict(range_blender_frames=(1,1579),hits=hits,below_6m_at_sampled_frames=near),poses=frames,rate_extrema={'speed':max(rates,key=lambda z:z[1]),'rotation':max(rates,key=lambda z:z[2])})
rep['excluded_atmosphere_count']=len(volume_objs)
rep['top_motion_changes']={
 'linear_accel':sorted(issues,key=lambda a:a['linear_accel'],reverse=True)[:16],
 'angular_speed_delta':sorted(issues,key=lambda a:abs(a['angular_speed_delta']),reverse=True)[:16],
 'known_seams':{str(at):[d for d in issues if abs(d['t']-at)<=0.0834] for at in (8.10,11.40,13.42,14.21,14.46,15.30,17.95,18.00,19.00,25.25,26.17)}}
(t/f'V27_qa_{sys.argv[-1]}.json').write_text(json.dumps(rep,indent=2))
print(rep['max_errors'],'path issues',len(hits),'examples',hits[0:10])

