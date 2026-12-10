import bpy,json,math
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
D=Path(__file__).parent
def install_r9_qa_survey_camera(scene,directory=None,report=False):
 d=Path(directory or D);j=json.loads((d/'r9_motion_pose.json').read_text());T=Matrix(json.loads((d/'raw_to_survey.json').read_text())['T']);old=scene.camera;now=scene.frame_current+scene.frame_subframe;data=old.data.copy();data.animation_data_clear();o=bpy.data.objects.new('O9 QA | measured original-film camera correction (child of frozen)',data);scene.collection.objects.link(o);o.parent=old;o.matrix_parent_inverse=Matrix.Identity(4);o.rotation_mode='QUATERNION';o['QA_lens_mm']=0;local=[];qu=[];fd=[]
 for n in range(126):
  f=1+n*2.5;scene.frame_set(int(f),subframe=f%1);base=old.matrix_world.copy();want=T@Matrix.LocRotScale(Vector(j['camera_raw_location'][n]),Quaternion(j['camera_raw_wxyz'][n]),None);dl=base.inverted()@want;qq=dl.to_quaternion().normalized()
  if qu:qq.make_compatible(qu[-1])
  local.append(dl.translation.copy());qu.append(qq);fd.append(j['focal_px'][n]*data.sensor_width/920-old.data.lens)
 def smooth(z):v=max(0.,min(1.,z));return v**3*(10+v*(-15+6*v))
 def sample(a,t):
  i=int(t);v=t-i;p0,p1,p2,p3=(a[max(0,min(len(a)-1,k))] for k in [i-1,i,i+1,i+2]);return .5*((2*p1)+(-p0+p2)*v+(2*p0-5*p1+4*p2-p3)*v*v+(-p0+3*p1-3*p2+p3)*v**3)
 qv=[Vector(q) for q in qu];ident=Quaternion((1,0,0,0));prev=None
 for i in range(1246):
  n=i*.1;weight=smooth((124.5-n)/4.5);fr=1+n*2.5
  o.location=sample(local,n)*weight;qq=Quaternion(sample(qv,n));qq.normalize();qq=ident.slerp(qq,weight);o.rotation_quaternion=qq;o['QA_lens_mm']=sample(fd,n)*weight;o.keyframe_insert(data_path='location',frame=fr);o.keyframe_insert(data_path='rotation_quaternion',frame=fr);o.keyframe_insert(data_path='["QA_lens_mm"]',frame=fr)
 from bpy_extras.anim_utils import action_get_channelbag_for_slot
 for fc in action_get_channelbag_for_slot(o.animation_data.action,o.animation_data.action_slot).fcurves:
  for k in fc.keyframe_points:k.interpolation='LINEAR'
 dr=data.driver_add('lens').driver;dr.type='SCRIPTED'
 for name,ID,typ,path in [('base',old.data,'CAMERA','lens'),('delta',o,'OBJECT','["QA_lens_mm"]')]:
  v=dr.variables.new();v.name=name;v.type='SINGLE_PROP';v.targets[0].id_type=typ;v.targets[0].id=ID;v.targets[0].data_path=path
 dr.expression='base+delta';scene.frame_set(int(now),subframe=now%1);return o

