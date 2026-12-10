"""Cold rock flour from actual cutter-to-face contact. Auditable; no camera-time triggers."""
from pathlib import Path
import math,json
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
Z=Vector((0.,0.,1.))
def dust(s,root,scale=1.,audit_out=None):
 dg=bpy.context.evaluated_depsgraph_get();terrain=[];vv=[];ff=[]
 for o in s.objects:
  if o.type!='MESH' or o.hide_render:continue
  nm=o.name.lower()
  if not any(k in nm for k in ('g27 | mined rock + packed','g27 | actual terraced amphitheatre','e11 | continuous pit ground','e08 | surveyed snow face','e11 | upper apron continuation','e08 | fused multiview haul yard','surveyed extraction-side','measured cutting terrace','multiview cutting shelf','continuous working bench','positive-z working ledge')):continue
  ev=o.evaluated_get(dg);me=ev.data;M=ev.matrix_world;off=len(vv);vv.extend([tuple(M@v.co) for v in me.vertices]);ff.extend([tuple(off+i for i in f.vertices) for f in me.polygons]);terrain.append(o.name)
 # Prefer actual cutter semantics. A replaced rig may rename every node but keep its role/axle/radius.
 tagged=[o for o in s.objects if str(o.get('mm27_cutting_role','')) in ('early_left','early_right','late_left','late_right','late_center')]
 fallback=[o for o in s.objects if ((o.name.startswith('G27R4 | Q1 scoop rotor') and not o.name.startswith('G27R4 | Q1 scoop rotor 1')) or o.name.startswith('Anim_Wheel_')) and o.parent and ('head' in o.parent.name.lower() or 'joint' in o.parent.name.lower())]
 def role(o):
  r=str(o.get('mm27_cutting_role',''))
  if r:return r
  if 'rotor' in o.name:return 'early_left' if 'rotor 0' in o.name else 'early_right'
  return 'late_'+('left' if 'left' in o.name.lower() else 'right' if 'right' in o.name.lower() else 'center')
 # Missing or duplicate roles fail closed rather than adding dust at an invented position.
 roles={}
 for o in [*tagged,*fallback]:
  k=role(o)
  if k not in roles:roles[k]=o
 rotors=list(roles.values())
 if not ff or not rotors:return {'result':'no live machine/ground or contact survey; nothing created','terrain':terrain}
 bvh=BVHTree.FromPolygons(vv,ff);del vv,ff;cs=bpy.data.collections.new('LOOK27 | actual cutting-face ice chips and cold mining dust');root.children.link(cs)
 mat=bpy.data.materials.new('LOOK27 | true bounded quartz and blowing snow from cutting face');mat.use_nodes=True;nt=mat.node_tree;nt.nodes.clear();ns=nt.nodes;ll=nt.links
 def new(t,k=''):
  n=ns.new(t);n.label=k;return n
 def feed(x,y):
  if isinstance(x,bpy.types.NodeSocket):ll.new(x,y)
  else:y.default_value=x
 def ma(op,x,y):
  q=new('ShaderNodeMath');q.operation=op;feed(x,q.inputs[0]);feed(y,q.inputs[1]);return q.outputs[0]
 time=new('ShaderNodeValue','Drift in stationary world coordinates, m per 60Hz frame');time.outputs[0].driver_add('default_value').driver.expression='frame/22.0'
 wind=new('ShaderNodeCombineXYZ');feed(ma('MULTIPLY',time.outputs[0], .87),wind.inputs[0]);feed(ma('MULTIPLY',time.outputs[0],.85),wind.inputs[1]);feed(ma('MULTIPLY',time.outputs[0],.22),wind.inputs[2]);geo=new('ShaderNodeNewGeometry');ad=new('ShaderNodeVectorMath');ad.operation='SUBTRACT';feed(geo.outputs['Position'],ad.inputs[0]);feed(wind.outputs[0],ad.inputs[1])
 n=new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=.36;n.inputs['Detail'].default_value=3.2;n.inputs['Roughness'].default_value=.63;feed(ad.outputs[0],n.inputs['Vector'])
 tx=new('ShaderNodeTexCoord');dc=new('ShaderNodeVectorMath');dc.operation='DISTANCE';feed(tx.outputs['Generated'],dc.inputs[0]);dc.inputs[1].default_value=(.50,.50,.48)
 sh=ma('MAXIMUM',0.,ma('SUBTRACT',1.,ma('MULTIPLY',2.06,dc.outputs['Value'])));sh=ma('POWER',sh,.72)
 info=new('ShaderNodeObjectInfo');sp=new('ShaderNodeSeparateColor');feed(info.outputs['Color'],sp.inputs[0]);de=ma('MULTIPLY',sp.outputs[0],ma('MULTIPLY',sh,ma('MAXIMUM',.08,ma('MULTIPLY',2.58,ma('SUBTRACT',n.outputs[0],.22)))))
 sc=new('ShaderNodeVolumeScatter','No self-emission: snow and stone lit only by actual sky, sun and headlights');sc.inputs['Color'].default_value=(.64,.72,.84,1);sc.inputs['Anisotropy'].default_value=.33;feed(de,sc.inputs['Density']);ab=new('ShaderNodeVolumeAbsorption');ab.inputs['Color'].default_value=(.27,.32,.47,1);feed(ma('MULTIPLY',de,.22),ab.inputs['Density']);mix=new('ShaderNodeAddShader');feed(sc.outputs[0],mix.inputs[0]);feed(ab.outputs[0],mix.inputs[1]);out=new('ShaderNodeOutputMaterial');feed(mix.outputs[0],out.inputs['Volume'])
 v=[(x,y,z) for z in (-1.,1.) for y in (-1.,1.) for x in (-1.,1.)];f=[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,0,4,6),(1,3,7,5),(3,2,6,7)];me=bpy.data.meshes.new('LOOK27 | physical cutting flour emitter bounds only');me.from_pydata(v,[],f);me.materials.append(mat)
 frame0=s.frame_current;sub=s.frame_subframe;counts={};samples={o.name:{} for o in rotors};last={};options={}
 for o in rotors:
  options[o.name]=[]
  for j,k in enumerate(('fresh rotor contact','ballistic snow spray below wheel','crosswind trailing ice','airborne cooling of lofted snow')):
   po=bpy.data.objects.new('LOOK27 | '+k+' | '+o.name,me);cs.objects.link(po);po.display_type='WIRE';po['actual_emitter']=o.name;po['adhere_to_ground']=True;po['opacity_source']='measured rotor speed times true nearest terrain separation, no relation to camera';options[o.name].append(po)
 # Time marks follow the movie scene's frame scale, entirely independently of camera or visibility.
 # Supported DCC segment samples: source and drift keep working even outside the displayed shot.
 keys=list(range(0,1297,4))
 if keys[-1]!=1296:keys.append(1296)
 for n in keys:
  fn=1+2.5*n;s.frame_set(math.floor(fn),subframe=fn%1);dg=bpy.context.evaluated_depsgraph_get()
  for o in rotors:
   evalob=o.evaluated_get(dg);M=evalob.matrix_world.copy();ctr=M.translation;idx='XYZ'.find(str(o.get('mm27_axle_axis','X')).upper());idx=max(0,idx);j1=(idx+1)%3;j2=(idx+2)%3;rr=float(o.get('mm27_tip_radius_local',19.2));assert .1<rr<250.,(o.name,rr);ay=M.to_3x3().col[j1];az=M.to_3x3().col[j2];axis=M.to_3x3().col[idx].normalized();a0=math.atan2(az.z,ay.z)+math.pi;prev=last.get(o.name);sing=[];unit=evalob.matrix_local.to_3x3().col[j1].normalized();localaxis=evalob.matrix_local.to_3x3().col[idx].normalized()
   for delta in range(-180,180,6):
    a=a0+math.radians(delta);tip=ctr+rr*(math.cos(a)*ay+math.sin(a)*az);v,no,idx,di=bvh.find_nearest(tip,62.)
    if v is None:continue
    # Lower-half quarry ground preferred only when equally close. If the flank is the real contact we keep it.
    score=di+.10*(tip.z-ctr.z)/max(10.,rr*ay.length)+(.019*min(18,(v-prev[0]).length) if prev else 0)
    sing.append((score,di,tip,v.copy(),no.copy()))
   if not sing:
    hit=ctr-Z*(rr*az.length);gap=99.;tip=hit;normal=Z
   else:
    _,gap,tip,hit,normal=min(sing,key=lambda t:t[0]);normal=normal if normal.z>=0 else -normal
   if prev:
    dt=max(.02,(n-prev[4])/24);w=math.atan2(localaxis.dot(prev[1].cross(unit)),max(-1.,min(1.,prev[1].dot(unit))))/dt;sm=prev[0].lerp(hit,.65) if (prev[0]-hit).length<9 and abs(prev[3]-gap)<2 else hit
   else:w=0.;sm=hit
   activity=max(0.,min(1.,(2.65-gap)/2.12))*max(0.,min(1.,(abs(w)*rr*ay.length-.06)/.85));activity*=activity*(3-2*activity)
   tangent=axis.cross(tip-ctr).normalized() if (tip-ctr).length else Vector((0,-1,0));tangent*=1 if w>=0 else -1
   windv=Vector((.91,.92,0));ball=Vector((tangent.x,tangent.y,0))*.32+windv*.96
   if ball.length>.001:ball.normalize()
   last[o.name]=(sm.copy(),unit.copy(),activity,float(gap),n)
   counts[o.name]=counts.get(o.name,0)+int(activity>.10)
   samples[o.name][n]=[round(float(gap),3),round(float(w),3),round(float(activity),3),[round(v,2) for v in sm]]
   for j,po in enumerate(options[o.name]):
    lag=[0,2,4,7][j];trail=(samples[o.name].get(max(0,n-4*lag)) or samples[o.name][n]);base=Vector(trail[3]);loc=base+ball*([.72,4.40,10.2,17.2][j])+Z*([.76,3.1,5.4,5.9][j]);floor=bvh.ray_cast(loc+Z*6.,-Z,22.)
    if floor[0] is not None and floor[0].z<base.z+5:loc.z=max(loc.z,floor[0].z+[.42,1.17,2.1,2.25][j])
    start=1.0 if role(o).startswith('early') else 1.08;radii=[(3.35,2.80,3.05),(6.9,4.85,5.6),(9.8,6.8,7.4),(12.8,7.9,7.45)][j];po.scale=tuple(r*start for r in radii);po.location=loc;po.rotation_euler.z=math.atan2(ball.y,ball.x);intensity=scale*[.37,.205,.12,.068][j]*max(0.,(.75*trail[2]+.25*activity));po.color=(intensity,intensity,intensity,1)
    for path in ('location','rotation_euler','color'):po.keyframe_insert(data_path=path,frame=fn)
 s.frame_set(frame0,subframe=sub)
 # Linear keys avoid interpolation overshoot; dust density has no negative or camera-keyed rates.
 for ob in cs.objects:
  ac=ob.animation_data.action if ob.animation_data else None
  if not ac:continue
  try:
   curves=[f for lay in ac.layers for st in lay.strips for bag in st.channelbags for f in bag.fcurves]
   for fc in curves:
    for k in fc.keyframe_points:k.interpolation='LINEAR'
  except Exception:pass
 summary={'terrain':terrain,'rotors':list(samples),'live_contact_samples':counts,'sources':{k:[(n,*v[:3]) for n,v in vals.items() if n in (252,256,260,264,268,272,276,280,384,388,392,396,400,404,408,412,416,420)] for k,vals in samples.items()}}
 if audit_out:Path(audit_out).write_text(json.dumps({'summary':summary,'all_keys':samples},indent=1))
 return summary

