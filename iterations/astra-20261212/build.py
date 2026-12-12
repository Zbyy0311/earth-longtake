import bpy,numpy as np,os,math
from mathutils import Matrix,Vector
from bpy_extras.anim_utils import action_get_channelbag_for_slot
s=bpy.context.scene;D=bpy.data
s.frame_set(1)
def find(prefix):return next(o for o in s.objects if o.name.startswith(prefix))
def detach(o,M):
 o.parent=None;o.matrix_parent_inverse=Matrix.Identity(4);o.matrix_world=M
def xyz(o):
 a=np.empty((len(o.data.vertices),3),'f');o.data.vertices.foreach_get('co',a.ravel());return a.astype(float)
def write(o,a):
 if o.data.users>1:o.data=o.data.copy()
 o.data.vertices.foreach_set('co',a.astype('f').ravel());o.data.update()
def world(o):
 m=np.array(o.matrix_world);return xyz(o)@m[:3,:3].T+m[:3,3]
def apply(o,a):
 detach(o,Matrix.Identity(4));write(o,a)
def remove(o):D.objects.remove(o,do_unlink=True)
old=D.scenes['Scene'];print('legacy',len(old.objects),flush=True);D.scenes.remove(old);D.orphans_purge(do_recursive=True)
# remove both trial camera chain and early QA parent transforms
data=s.camera.data.copy();data.animation_data_clear()
for o in list(s.objects):
 if o.type=='CAMERA':remove(o)
cam=D.objects.new('Astra | fixed prime',data);s.collection.children[0].objects.link(cam);s.camera=cam
cam.rotation_mode='QUATERNION';data.sensor_fit='HORIZONTAL';data.clip_end=18000000
for f,c in [(1,.06),(1501,.06),(1621,1),(2101,4),(2461,6),(2641,.5),(3241,.5)]:
 data.clip_start=c;data.keyframe_insert(data_path='clip_start',frame=f)
a=np.load('track.npz');p,q=a['p'],a['q']
for path,values in [('location',p),('rotation_quaternion',q)]:
 setattr(cam,path,values[0]);cam.keyframe_insert(data_path=path,frame=1)
 ad=cam.animation_data
 for fc in action_get_channelbag_for_slot(ad.action,ad.action_slot).fcurves:
  if fc.data_path!=path:continue
  k=fc.keyframe_points;k.add(len(p)-1);k.foreach_set('co',np.c_[np.arange(1,len(p)+1),values[:,fc.array_index]].astype('f').ravel())
  for j in k:j.interpolation='LINEAR'
  fc.update()
# remove non-surface media for layout visibility (retain sidecars)
for o in s.objects:
 if o.type=='VOLUME' or (o.type=='MESH' and (o.get('air_only_not_geometry') or any(m and m.node_tree and any(n.type=='OUTPUT_MATERIAL' and n.inputs['Volume'].is_linked for n in m.node_tree.nodes) for m in o.data.materials))):
  o.hide_render=True;o.hide_viewport=True
datum=find('P01G | vehicle');adapter=find('O | Survey coordinate');root=find('V1_0_to_10s_Rigid');base=find('P01G | world')
for o in [root,*datum.children,*base.children]:
 if o!=adapter and not o.animation_data:detach(o,o.matrix_world.copy())
# tyre media have animated local offsets; leave in survey basis
for o in list(datum.children):
 if o!=adapter:o.parent=find('O | True scale')
remove(adapter);remove(datum);remove(base)
bpy.context.view_layer.update()
# O6: buried supports found under upper shoulder. Re-seat on measured upper envelope.
road=find('O | Continuous')
supports=[o for o in s.objects if o.name.startswith('O6 | Viaduct bent')]
def height(x,y):
 hit,q,n,i=road.ray_cast((x,y,2000),(0,0,-1));assert hit;return q.z
raise_by=max(height(x,y)-z for o in supports for x,y,z in world(o)[:4])+.4
find('O6 | Road').location.z+=raise_by
for o in supports:
 v=world(o);v[4:,2]+=raise_by
 for j,(x,y,z) in enumerate(v[:4]):v[j,2]=height(x,y)-.015
 apply(o,v)
 o.data.flip_normals()
print("bridge lift",raise_by,flush=True)
# stationing of open pit from existing ground survey; preserve positive xy Jacobian
def terrain(v):
 x,y,z=v.T;d=-x
 knots=[300,430,673.7,870.5,1266,1550,1900,2500,3800]
 X=np.interp(d,knots,[300,404,479,567,738,870,1020,1370,2100])
 f=np.interp(d,knots,[1,.74,.38,.44,.50,.46,.44,.5,.56])
 Y=np.interp(d,knots,[0,-5,6,11,0,0,0,0,0])
 Z=np.interp(d,knots,[0,15,43,38,6,12,14,10,10])
 return np.c_[np.where(d<=300,x,-X),y*f+Y,z*f+Z]
for o in list(s.objects):
 if o.parent or o.type!='MESH' or o.hide_render or o.animation_data:continue
 if o.name.startswith(('G27','P02L','E11 | Continuous','E11 | Upper','E11 | Angular','E11 | Faceted','E11 | Surveyed narrow')):
  apply(o,terrain(world(o)))
for tag,fac in [('BWE_Hero',1/2.88),('V4_BWE2_BWE_Hero',1/2.23),('GiantExcavator',.5),('G27R4 | Shrouded',.5),('G27R4 | Q1',.8)]:
 o=find(tag);o.location=terrain(np.array([o.location]))[0];o.scale*=fac
# remove the inherited tenfold survey transform, register gate center to new terrace
rear=find('J2 QA');M=rear.matrix_world.copy()
gate=np.array([-1873.,498.,179.]);goal=np.array([-955.,218.,112.])
for o in list(rear.children):
 if o.name.startswith('P02N'):continue
 m=o.matrix_world.copy();m.translation=Vector(goal+(np.array(m.translation)-gate)/10)
 detach(o,m@Matrix.Scale(.1,4))
# native meter engine model; the rim outside the quarry is below road level
en=find('Neon_Engine_WorldAnchor');en.location=(9400,170,-3900);en.scale=(1,1,1)
def space(tag):return find('P02N | V3_'+tag)
st=space('SpaceStation_Root');m=st.matrix_world.copy();m.translation=Vector(a['station']);detach(st,m@Matrix.Scale(.1,4))
R=6371000.;center=np.array([9400.,170.,-R-4100])
earth=space('Earth_Sphere');earth.animation_data_clear()
v=xyz(earth);v-=(v.max(0)+v.min(0))/2;v*=R/np.linalg.norm(v,axis=1)[:,None]
rot=earth.matrix_world.to_quaternion().to_matrix().to_4x4();rot.translation=Vector(center);detach(earth,rot);write(earth,v)
for k in ['Regional_Planetary','Regional_Plasma','Earth_Cloud']:
 o=space(k);v=world(o)-[9400,786,-225536.5];alt=np.linalg.norm(v,axis=1)-220000
 v[:,2]=np.sqrt((R+alt)**2-(v[:,:2]**2).sum(1))-R
 apply(o,v+[9400,170,-4100])
beam=space('Hero_Plasma');v=world(beam);v-=np.r_[(v.min(0)[:2]+v.max(0)[:2])/2,v[:,2].min()];apply(beam,v+[9400,170,-2360])
sun=space('Sun');detach(sun,sun.matrix_world.copy())
assert not rear.children;remove(rear)
for vol in D.volumes:vol.filepath='//'+os.path.basename(vol.filepath)
s.render.filepath='//frames/f';s.render.image_settings.file_format='PNG'
s.name='Earth Longtake | Astra layout'
s.render.engine='BLENDER_WORKBENCH';s.render.resolution_x=1024;s.render.resolution_y=400;s.render.resolution_percentage=100;s.render.fps=60;s.render.fps_base=1
s.render.use_compositing=False;s.render.use_sequencer=False;s.display.shading.color_type='SINGLE';s.display.shading.show_cavity=True
s.frame_set(1)
for screen in D.screens:
 for area in screen.areas:
  if area.type=='VIEW_3D':
   sp=area.spaces.active;sp.camera=cam;sp.region_3d.view_perspective='CAMERA';sp.shading.type='SOLID';sp.overlay.show_overlays=False
for key in list(s.keys()):
 if key.startswith(('P0','J2')):del s[key]
D.orphans_purge(do_recursive=True);bpy.context.preferences.filepaths.save_version=0
print('SAVE',len(s.objects),flush=True)
assert bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath('Astra.blend'),compress=True,relative_remap=False)=={'FINISHED'}
