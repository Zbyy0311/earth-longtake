import bpy,os,math,json,random
from pathlib import Path
from mathutils import Vector,Quaternion
import numpy as np
home=Path(r'E:\workspace\blender\earth-longtake\output\blender')
T=Path(os.environ['TEMP'])/'MM_V27'
source=bpy.context.scene
r=home/'visual-replica-v3-0_to_54s'
a=json.loads((r/'camera_v3_0_to_54s.json').read_text())['frames']
s=bpy.data.scenes.new('V27 film solve | physical reference rebuild')
s.render.fps=60;s.frame_end=3241;s.world=source.world
s.render.resolution_x=920;s.render.resolution_y=360;s.render.resolution_percentage=71
s.render.engine='BLENDER_WORKBENCH'
s.display.shading.light='STUDIO';s.display.shading.color_type='MATERIAL';s.display.shading.show_cavity=True;s.display.render_aa='FXAA'
s.render.image_settings.file_format='JPEG';s.render.image_settings.quality=90
cam=bpy.data.cameras.new('V27 raw film ray geometry camera')
cam.sensor_fit='HORIZONTAL';cam.sensor_width=36;cam.clip_start=.035;cam.clip_end=140000
C=bpy.data.objects.new('V27 gravity-rebased original-film solved camera',cam);s.collection.objects.link(C);s.camera=C;C.rotation_mode='QUATERNION'
# The solver has per-frame transforms. Preserve trace, sign, and original exact-image timebase.
last=None
for j in a:
 f=j['frame'];C.location=j['location'];q=Quaternion(j['quaternion_wxyz'])
 if last is not None and last.dot(q)<0:q.negate()
 C.rotation_quaternion=q;last=q.copy()
 C.keyframe_insert(data_path='location',frame=f);C.keyframe_insert(data_path='rotation_quaternion',frame=f)
 cam.lens=j['lens'];cam.shift_x=j.get('shift_x',0);cam.shift_y=j.get('shift_y',0)
 cam.keyframe_insert(data_path='lens',frame=f);cam.keyframe_insert(data_path='shift_x',frame=f);cam.keyframe_insert(data_path='shift_y',frame=f)
from bpy_extras.anim_utils import action_get_channelbag_for_slot as bag
for o in (C,cam):
 for fc in bag(o.animation_data.action,o.animation_data.action_slot).fcurves:
  for k in fc.keyframe_points:k.interpolation='LINEAR'
deck=json.loads((T/'anchors_18to23.json').read_text());ch=json.loads((T/'anchors_08_chute.json').read_text())
c=bpy.data.collections.new('V27 FILM | measurably reconstructed sections');s.collection.children.link(c)
g=bpy.data.collections.new('V27 survey overlays AUDIT ONLY');s.collection.children.link(g);g.hide_render=True;g.hide_viewport=True
def surface(name,rgba):
 m=bpy.data.materials.new('Film reconstruction | '+name);m.diffuse_color=(*rgba,1);m.roughness=.80
 return m
pal=[surface(n,z) for n,z in [('snow steel',(.58,.65,.73)),('dark steel',(.13,.17,.225)),('matte iron',(.25,.29,.345)),('rail steel',(.45,.49,.56)),('crimson lens',(.96,.075,.042)),('guide amber',(.77,.23,.065)),('grey earth',(.30,.347,.406)),('brown steel',(.32,.228,.137)),('lit glaze',(.513,.64,.76))]]
v=[];f=[];m=[]
F=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
def put(V,F,M):
 i=len(v);v.extend(V);f.extend(tuple(i+k for k in fs) for fs in F);m.extend(M if isinstance(M,list) else [M]*len(F))
def mesh(name,coll=c):
 eb=bpy.data.meshes.new(name);eb.from_pydata(v,[],f);eb.update()
 for x in pal:eb.materials.append(x)
 eb.polygons.foreach_set('material_index',m);ob=bpy.data.objects.new(name,eb);coll.objects.link(ob)
 v.clear();f.clear();m.clear();return ob
def prism(p,q,w,h,ma):
 p=Vector(p);q=Vector(q);e=q-p
 if e.length<1e-5:return
 e.normalize();u=Vector((0,0,1)).cross(e)
 if u.length<.01:u=Vector((1,0,0))
 u.normalize();z=e.cross(u)
 put([a+u*j*w*.5+z*k*h*.5 for a in (p,q) for j,k in ((-1,-1),(1,-1),(1,1),(-1,1))],F,ma)
def panel(center,dx,dy,dz,ma):
 a,b,z=(k*.5 for k in (dx,dy,dz));x,y,c0=center
 put([(x+i,y+j,c0+k) for k in (-z,z) for i,j in ((-a,-b),(a,-b),(a,b),(-a,b))],F,ma)

# 8.46s marked transfer chute. Endpoint is fitted to 13 red-light observations.
# The rest of the truss is straight actual structure fitted to independent edge planes.
tip=Vector(ch['chute_tip']['xyz']);ax=Vector(ch['chute_axis']).normalized();width=Vector((-ax.y,ax.x,0));vertical=ax.cross(width).normalized()
root=tip+47.1*ax;W=.87;D=.94
for side in (-1,1):
 for sign in (-1,1):
  v0=side*W*.5*width+sign*D*.5*vertical
  prism(tip+v0,root+v0,.086,.102,2 if sign<0 else 3)
 for i in range(23):
  p0=tip+ax*i*2.1+side*W*.5*width;p1=p0+ax*2.1
  prism(p0-vertical*.5,p1+vertical*.5,.081,.081,2)
  prism(p0+vertical*.5,p0-vertical*.5,.086,.086,2)
for j in range(80):
 a0=.48+j*.58;b=tip+ax*a0+vertical*.42
 prism(b-width*.46,b+width*.46,.19,.067,0 if j%4!=0 else 2)
panel(tuple(tip),.28,.19,.16,4)
# Major kink reprojection across n207, 209, 211 and 213 selects length around 47m.
panel(tuple(root+vertical*.62),1.15,1.85,.86,1)
panel(tuple(root+vertical*1.06),1.32,2.04,.14,3)
for side in (-1,1):
 p=root+width*side*.52
 prism(p+Vector((0,0,-25)),p,.14,.15,2)
for q in (-.22,.22):
 p=tip+width*q
 prism(p+Vector((0,0,-22)),p,.11,.15,2)
mesh('V27 | Reprojected narrow conveyor chassis and red end beacon')
# The red signals independently triangulate to 1.46m apart. Camera remains low between them.
red=[Vector(deck['tracks'][k]['xyz']) for k in ('red_west','red_east')]
long=(red[0]-red[1]);fwd=Vector((-long.y,long.x,0)).normalized()
if fwd.y<0:fwd.negate()
for q in red:
 panel(q-fwd*.055,.32,.18,.32,1)
 panel(q+fwd*.045,.16,.04,.19,4)
 for y in (-.15,.15):
  prism(q+Vector((y,0,-.20)),q+Vector((y,0,.26)),.025,.038,2)
 prism(q+Vector((0,0,-1.22)),q-Vector((0,0,.17)),.10,.13,2)
 panel(q-Vector((0,0,1.21)),.29,.31,.12,2)
mesh('V27 | Paired red lamps placed from held-out film landmarks')
# Verified lower cloud clusters show continuous back track descends to the lamp deck
# and then rises mildly after it. Width and crown stay provisional pending more solves.
section=[(560,-1330.8,257.8,8.6),(579,-1330.3,256.2,9.0),(594,-1329.7,252.3,9.0),(610,-1327.8,246.3,8.5),(623,-1326.1,242.9,7.8),(644,-1323.9,242.1,7.4),(660,-1321.6,243.1,7.2),(681,-1318.9,243.8,7.5),(701,-1316.6,243.9,7.7),(723,-1314.4,245.1,8.7),(746,-1310.7,247.7,10.4),(772,-1307.5,251.7,12.0),(795,-1303.4,257.7,13.1)]
def at(y):
 for A,B in zip(section,section[1:]):
  if y<=B[0]:
   u=min(1,max(0,(y-A[0])/(B[0]-A[0])));return tuple(A[j]+u*(B[j]-A[j]) for j in (1,2,3))
 return section[-1][1:]
def pos(y,offset=0,k=0):x,z,_=at(y);return Vector((x+offset,y,z+k))
for i in range(235):
 y=560+i
 x,z,w=at(y);xx,zz,ww=at(y+1)
 # top structural surface plus visible perimeter, no camera-parented geometry.
 put([(x-w/2,y,z),(x+w/2,y,z),(xx+ww/2,y+1,zz),(xx-ww/2,y+1,zz),(x-w/2,y,z-.58),(x+w/2,y,z-.58),(xx+ww/2,y+1,zz-.58),(xx-ww/2,y+1,zz-.58)],[(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)],[2 if i%6==0 else 3,1,2,1,1,1])
 for k in (-2.7,-1.42,1.42,2.7):
  prism(pos(y,k,.056),pos(y+1,k,.056),.044,.061,1)
 if i%2==0:
  prism(pos(y,-w*.47,.025),pos(y,w*.47,.025),.062,.031,2)
 if i%5==0:
  for off in (-.42,.42):panel(pos(y,off,.065),.058,.18,.029,5)
 if i%11==0:
  for sgn in (-1,1):
   bx=x+sgn*(w/2-.4)
   prism((bx,y,z-.56),(bx,y,z-10),.50,.70,1)
mesh('V27 | Multi-level rail approach — measured-section prototype')
# Buildings are controlled from the camera's relation to survey cloud, not literal planes through it.
# Current silhouettes are intentionally kept in the test scene only pending held-out checks.
for q0,q1,z0,z1,L,R in [(569,595,243,263.4,8.8,47.0),(569,595,243,263.0,-46,-9),(598,631,224,237,-59,-9),(611,655,219,239,10,42),
 (633,666,217,231,-49,-11),(654,681,220,242,9.4,35),(662,686,226,245.8,4.8,26.5),(677,704,226,248.0,4.8,28.3),(696,723,226,250.8,5.1,24.3),(718,743,231,254.7,5.5,25.9),(739,765,237,259.7,6.8,27.1),(757,782,243,264.9,7.2,29),(777,804,248,268.8,8.2,30)]:
 u=(q0+q1)*.5;cx,_,_=at(u);x0=cx+L;x1=cx+R
 panel(((x0+x1)*.5,u,(z0+z1)*.5),x1-x0,q1-q0,z1-z0,1 if R<0 else 2)
 panel(((x0+x1)*.5,u,z1+.11),x1-x0+.1,q1-q0+.1,.23,0)
 for j in np.arange(x0+.55,x1-.35,max(1.6,(x1-x0)/13)):
  panel((j,u,z1+.33),.12,q1-q0+.2,.31,2)
 if L>0 and q0>=662:
  for y in np.arange(q0+.77,q1-.65,1.8):
   panel((x0-.035,y,z1-1.52),.11,.26,.18,8)
mesh('V27 | Near and far industrial slopes reconstructed for original film approach')
G=Quaternion(json.loads((r/'v3_macro_layout.json').read_text())['r_grav_q_wxyz'])
P=np.load(home/'camera-solve-haul'/'sparse_points_metric.npz')
puntos=[G@Vector(p) for p in P['xyz'][::4]]
mm=bpy.data.meshes.new('V27 filtered raw sparse film survey');mm.from_pydata(puntos,[],[]);mm.update()
oo=bpy.data.objects.new('V27 film 3D measurements — toggle for overlays',mm);g.objects.link(oo)
s['verification_gate']='Candidate calibration only. Other pre-engine zones not final. Do not submit.'
if bpy.context.window:bpy.context.window.scene=s
s.frame_set(1201);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(T/'MM_pre_engine_V27_calibration_b.blend'))
d=T/'slope_candidate02';d.mkdir(exist_ok=True)
for j in (198,201,203,205,207,211,431,438,444,456,468,475,478,480,482,486,492,504,516,528,540,552,570,588,606,625):
 f=1+2.5*j;s.frame_set(int(f),subframe=f%1);s.render.filepath=str(d/f'{j:04d}.jpg')
 bpy.ops.render.render(scene=s.name,write_still=True)

