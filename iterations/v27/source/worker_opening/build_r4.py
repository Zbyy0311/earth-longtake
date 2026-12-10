# Run in an in-memory copy of MM_54s_V26_Model.blend; write ONLY a self-contained collection library.
import bpy,math,json,os,sys,numpy as np,random
from pathlib import Path
from mathutils import Matrix,Vector

D=Path(os.environ['TEMP'])/'MM_V27'/'worker_opening';H=Path('E:/workspace/blender/earth-longtake/output/blender');G=H/'milestone-d-geo-reset-0_to_10s-v5-route1'
src=bpy.context.scene;src.frame_set(1);root=bpy.data.collections.new('V27 O | Original film - CN171 snowy haul and lower pit 0-8.1')
def group(n):
 c=bpy.data.collections.new('V27 O | '+n);root.children.link(c);return c
fleet=group('CN171 seven axle hero; legacy convoy with animated wheels');steel=group('Only surveyed steelwork S1-S4');geo=group('Quarry road surveyed continuous grade and tread');grit=group('Stone, lee drifts and compacted snow');acc=group('Working front optics, sidelights and mine kit')
raw=Matrix(json.loads((D/'raw_to_survey.json').read_text())['T']);rig=json.loads((D/'rig.json').read_text());A=Matrix(rig['0']['actor']);source=src.objects['HeroAnchor_CN171_v5_route1']; X=A@source.matrix_world.inverted()
def empty(n,c,m):
 o=bpy.data.objects.new(n,None);c.objects.link(o);o.matrix_world=m;o.empty_display_type='PLAIN_AXES';o.empty_display_size=.4;return o
hub=empty('O | Survey coordinate adapter - unchanged original gantry registration',steel,X)
rawroot=empty('O | True scale road survey | apply approved basis to whole section only',geo,raw)
orig=bpy.data.objects['V1_0_to_10s_Rigid_Root']; steel.objects.link(orig);orig.parent=hub
for cn in ['CN171_ContinuousFleet_v5_route1','HeroHaulTruck_CN171_v5_route1_Col']:
 c=bpy.data.collections[cn]
 for o in list(c.objects):
  if o.name not in fleet.objects:fleet.objects.link(o)
for o in bpy.data.collections['GeoResetV3_TriangulatedStructures'].objects:
 if o.name.startswith(('S2_','S3_','S4_','S_yard_mast_')) and not o.hide_render and o.name!='S3_YellowTrolley_Triangulated':steel.objects.link(o)
# Only include triangulated foreground gantries and masts; no art-directed boom/pole rows/oversized mash-up.
for o in bpy.data.collections['V1_IndustrialStructures_3Tier'].objects:
 if o.name in () and not o.hide_render and o.name!='S3_YellowTrolley_Triangulated':steel.objects.link(o)
def princip(m,col,rough=.8,metal=0.,emit=0):
 m.diffuse_color=(*col,1);m.use_nodes=True;p=next((n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
 if not p:p=m.node_tree.nodes.new('ShaderNodeBsdfPrincipled')
 out=next((n for n in m.node_tree.nodes if n.type=='OUTPUT_MATERIAL'),None) or m.node_tree.nodes.new('ShaderNodeOutputMaterial');m.node_tree.links.new(p.outputs[0],out.inputs['Surface'])
 for key,val in [('Base Color',(*col,1)),('Metallic',metal),('Roughness',rough),('Emission Color',(*col,1)),('Emission Strength',emit)]:
  if key in p.inputs:p.inputs[key].default_value=val
 return p
def mat(n,col,rough=.72,metal=0,emit=0):
 m=bpy.data.materials.new('O | '+n);princip(m,col,rough,metal,emit);return m
for mname,cols,rough,met,emit in [('CN171_CabArmor',(.044,.076,.116),.50,.66,0),('CN171_DumpSteel',(.157,.113,.072),.74,.74,0),('CN171_TrimLight',(.3,.34,.38),.43,.72,0),('CN171_TireRubber',(.031,.039,.047),.93,.04,0),('CN171_RimSteel',(.13,.145,.155),.6,.75,0),('CN171_HeadlampEmissive',(1.,.85,.67),.17,.12,20),('CN171_AmberBeacon',(1.,.31,.045),.19,.1,4),('CN171_RedTailLamp',(.98,.055,.018),.22,.05,5),('CN171_CyanHubAccent',(.025,.41,.70),.24,.12,2.1)]:
 mm=bpy.data.materials.get(mname)
 if mm:
  p=princip(mm,cols,rough,met,emit)
  if not emit:
   ns=mm.node_tree.nodes;li=mm.node_tree.links;t=ns.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=31;t.inputs['Detail'].default_value=2.5;b=ns.new('ShaderNodeBump');b.inputs['Strength'].default_value=.17;b.inputs['Distance'].default_value=.017;li.new(t.outputs['Fac'],b.inputs['Height']);li.new(b.outputs[0],p.inputs['Normal'])
# fixed-dimension hero with continuous path, not a changing-size prop. Contact lane receives fitted grade.
jr=json.loads((D/'hero_physical4.json').read_text());rawpos=np.array(jr['raw_pos']);yaw=jr['raw_yaw'];source.parent=rawroot;source.matrix_parent_inverse=Matrix.Identity(4);source.animation_data_clear();source.rotation_mode='XYZ';source.scale=(jr['constant_scale'],)*3
for n in range(0,len(rawpos)):
 source.location=rawpos[n];source.rotation_euler=jr['euler_xyz'][n];ff=1+n*2.5;source.keyframe_insert(data_path='location',frame=ff);source.keyframe_insert(data_path='rotation_euler',frame=ff)
vel=(rawpos[-1]-rawpos[-7])/6
for n in (204,240,300,400):
 source.location=rawpos[-1]+vel*(n-194);source.keyframe_insert(data_path='location',frame=1+n*2.5)
from bpy_extras.anim_utils import action_get_channelbag_for_slot
for fc in action_get_channelbag_for_slot(source.animation_data.action,source.animation_data.action_slot).fcurves:
 for k in fc.keyframe_points:k.interpolation='LINEAR'
D2=np.load(D/'surface.npz');P=np.load(D/'stereo_ground_r4.npz')['vertices'].copy();SS=D2['s'];HH=D2['l'];T=np.load(G/'terrain_heightfield_v5_route1.npz');O=T['road_origin_xy'];dr=T['road_dir_xy'];lft=T['road_left_xy']
sroad=(rawpos[:,:2]-O)@dr;offset=(rawpos[:,:2]-O)@lft
# Adjust height to exactly support the physical truck even in the reconstructed late dip.
def lookup(s,l):
 rawxy=O+dr*s+lft*l;xx=np.clip(np.interp(rawxy[0],T['xs'],np.arange(len(T['xs']))),0,len(T['xs'])-1.001);yy=np.clip(np.interp(rawxy[1],T['ys'],np.arange(len(T['ys']))),0,len(T['ys'])-1.001);ix,iy=int(xx),int(yy);vx,vy=xx-ix,yy-iy;Z=T['Z'];return float((1-vx)*(1-vy)*Z[ix,iy]+vx*(1-vy)*Z[ix+1,iy]+vx*vy*Z[ix+1,iy+1]+(1-vx)*vy*Z[ix,iy+1])
dz=rawpos[:,2]-np.array([lookup(s,l) for s,l in zip(sroad,offset)])-.035
# Physical road remains IDENTICAL to surveyed ground. Only stationary multi-frame snow banks change.
def grade(s,l):
 u=float(np.clip(np.interp(float(s),SS[0],np.arange(SS.shape[1])),0,SS.shape[1]-1.0001));v=float(np.clip(np.interp(float(l),HH[:,0],np.arange(HH.shape[0])),0,HH.shape[0]-1.0001));i,j=int(v),int(u);a,b=u-j,v-i
 val=(1-a)*(1-b)*P[i,j,2]+a*(1-b)*P[i,j+1,2]+(1-a)*b*P[i+1,j,2]+a*b*P[i+1,j+1,2]
 return val-lookup(s,l)
nr,nc=SS.shape;inds=np.arange(nr*nc).reshape(nr,nc);fs=np.stack([inds[:-1,:-1],inds[1:,:-1],inds[1:,1:],inds[:-1,1:]],-1).reshape(-1,4)
pp=P.reshape(-1,3);# Ensure physical upward-facing normals, based on heightfield parameterisation.
if np.cross(pp[fs[0,1]]-pp[fs[0,0]],pp[fs[0,2]]-pp[fs[0,0]])[2]<0:fs=fs[:,::-1]
m=bpy.data.meshes.new('O surveyed continuous road and benches');m.from_pydata(pp.tolist(),[],fs.tolist());m.update();o=bpy.data.objects.new('O | Continuous snowy haul lane and uneven frozen shoulders (actual grade)',m);geo.objects.link(o);o.parent=rawroot
uv=m.uv_layers.new(name='Physical local road atlas');uv.data.foreach_set('uv',np.ascontiguousarray(D2['uv'].reshape(-1,2)[fs.ravel()]).ravel());sm=mat('Packed salt-blue snow and crushed ore',(.47,.51,.57),.84);m.materials.append(sm)
photo=bpy.data.images.load(str(D/'haul_surveyed_snow_r4.jpg'));photo.name='O | Surveyed haul-road terrain material atlas - packed';photo.pack();nodes=sm.node_tree.nodes;links=sm.node_tree.links;tex=nodes.new('ShaderNodeTexImage');tex.image=photo;p=next(n for n in nodes if n.type=='BSDF_PRINCIPLED');links.new(tex.outputs['Color'],p.inputs['Base Color']);b=nodes.new('ShaderNodeBump');b.inputs['Strength'].default_value=.24;b.inputs['Distance'].default_value=.06;links.new(tex.outputs['Color'],b.inputs['Height']);links.new(b.outputs[0],p.inputs['Normal'])
# Simplify integration: material viewport shows the same physical color even with material-only Workbench.
rgb=np.full((nr,nc,4),1.,dtype='f');rgb[:,:,0]=.47;rgb[:,:,1]=.51;rgb[:,:,2]=.57
shore=np.clip((-HH-20)/32,0,1);rgb[:,:,:3]*=(1-.28*shore[:,:,None]);a=m.color_attributes.new(name='O verified snow bed colour',type='FLOAT_COLOR',domain='POINT');a.data.foreach_set('color',rgb.ravel())
# Widespread gravel in the original is low and bedded. Build physical clasts only out of wheel tracks, no particle cards.
rng=np.random.default_rng(2772);V=[];F=[];MI=[]
def add(pr,fa,mi):
 b=len(V);V.extend(pr);F.extend([tuple(b+i for i in f) for f in fa]);MI.extend([mi] * len(fa) if type(mi)==int else mi)
rockmat=[mat('Frozen shale',(.115,.14,.165)),mat('Frosted fracture face',(.46,.53,.61)),mat('Glazed grey gravel',(.24,.28,.33)),mat('Dirty snow ledge',(.53,.58,.62))]
for j in range(6700):
 s=rng.uniform(-44,305);l=rng.uniform(-87,115)
 if -13<l<14:continue
 ridge=np.clip((-l-27)/24,0,1);far=np.clip((l-24)/32,0,1);big=max(ridge,far)
 if rng.random()> .15+.84*big:continue
 xy=O+s*dr+l*lft;z=lookup(s,l)+grade(s,l)
 sz=float(np.clip(rng.lognormal(-1.9+.9*big,.78),.045,1.17));angle=rng.uniform(0,6.28);a0=sz*rng.uniform(.68,1.4);b0=sz*rng.uniform(.47,1.03);height=sz*rng.uniform(.28,.70)
 vs=[]
 for t in range(6):
  aa=angle+t*math.pi/3;rr=rng.uniform(.78,1.18);vs.append((xy[0]+a0*rr*math.cos(aa),xy[1]+b0*rr*math.sin(aa),z-.35*height))
 for t in range(6):
  aa=angle+t*math.pi/3+.17;rr=rng.uniform(.5,.89);vs.append((xy[0]+a0*rr*math.cos(aa),xy[1]+b0*rr*math.sin(aa),z+height*rng.uniform(.45,.98)))
 faces=[(i,(i+1)%6,(i+1)%6+6,i+6) for i in range(6)]+[(6,7,8,9,10,11)];add(vs,faces,[int(rng.choice([0,0,2])) for _ in range(6)]+[int(rng.choice([1,1,2,3]))])
def pack(n,c,materials,parent):
 me=bpy.data.meshes.new(n);me.from_pydata(V,[],F);me.update();[me.materials.append(mat) for mat in materials];me.polygons.foreach_set('material_index',MI);ob=bpy.data.objects.new(n,me);c.objects.link(ob);ob.parent=parent;V.clear();F.clear();MI.clear();return ob
rock=pack('O | Embedded fracture chips and wind-polished mine spoil at shore',grit,rockmat,rawroot)
def box(p,d,mi):
 x,y,z=p;a,b,c=np.array(d)*.5;f=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)];add([(x+i,y+j,z+k) for k in [-c,c] for i,j in [(-a,-b),(a,-b),(a,b),(-a,b)]],f,mi)
shell=mat('Mine truck optic black rubber',(.023,.030,.033),.32,.43);wl=mat('Fog lens warm neutral, not amber',(.99,.88,.73),.13,.1,16);cyan=mat('Cyan low running glass',(.04,.56,.92),.22,.14,3)
for sign in (-1,1):
 x=sign*abs(jr['lamp_b'][0]); ly,lz=jr['lamp_b'][1:];box((x,ly,lz),(.31,.16,1.48),0);box((x,ly-.10,lz+.12),(.23,.06,.95),1);box((x,ly-.10,lz-.51),(.23,.06,.16),1)
 for xx in (2.9,3.4):
  for zz in (3.12,3.46):box((sign*xx,-12.36,zz),(.42,.08,.14),1)
 ll=jr['lower_lamp'];box((sign*abs(ll[0]),ll[1],ll[2]),(.16,.18,.16),2)
# Mount custom optics on animated axle hierarchy; no camera-space overlays.
tt=pack('O | Wet optic housings, stacked beams and twin side markers',acc,[shell,wl,cyan],source)
for sign in (-1,1):
 ld=bpy.data.lights.new('O truck warm headlight','SPOT');ld.energy=5500;ld.color=(1.,.91,.80);ld.spot_size=math.radians(49);ld.spot_blend=.53;ld.shadow_soft_size=.12
 ob=bpy.data.objects.new('O | CN171 projecting headlamp '+str(sign),ld);acc.objects.link(ob);ob.parent=source;ob.location=(sign*3.22,-12.46,3.39);ob.rotation_euler=Vector((sign*.11,-1,-.07)).to_track_quat('-Z','Y').to_euler()
exec((D/'physical_v4.py').read_text(encoding='utf-8-sig'))
root['original_reference']='2019 original; n=round(24*t), Blender f=1+2.5*n. Geometry in stable metric space; no plate or camera-attached cards.';root['basis_note']='Opening 0-4.333 lacks independent COLMAP coverage; supplied rigid correction is separate. Existing later survey untouched.'
out=D/'V27_Open_Haul_R4.blend';bpy.data.libraries.write(str(out),{root},path_remap='RELATIVE_ALL',compress=True)
print('WROTE',out,out.stat().st_size,len(root.all_objects),jr['holdout_rmse'],float(min(dz)),float(max(dz)))

