import bpy,os,math,json,sys,random,argparse
from pathlib import Path
from mathutils import Vector, Matrix
from mathutils.noise import noise
import numpy as np
T=Path(os.environ['TEMP'])/'MM_V27';W=T/'worker_quarry';s=bpy.data.scenes['V27 film solve | physical reference rebuild'];bpy.context.window.scene=s
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
rev=args[0] if len(args)>0 else 'r1';dest=W/rev;dest.mkdir(exist_ok=True)
s.frame_set(1)
old=next(c for c in s.collection.children if 'independent refitted machine actors' in c.name)
c=bpy.data.collections.new('QUARRY27 | gravity survey terrain and physical excavators');s.collection.children.link(c)
machines=bpy.data.collections.new('QUARRY27.01 | actual revolving machinery');c.children.link(machines)
land=bpy.data.collections.new('QUARRY27.02 | contiguous snow cut and benches');c.children.link(land)
small=bpy.data.collections.new('QUARRY27.03 | seated mining yard hardware');c.children.link(small)
for o in list(old.objects):
 if 'Bearing surfaces at measured machine installation' in o.name:continue
 machines.objects.link(o)
s.collection.children.unlink(old)
def smooth(t):t=max(0,min(1,t));return t*t*(3-2*t)
def plain(name,color,metal=0,rough=.7):
 m=bpy.data.materials.new(name);m.diffuse_color=(*color,1.);m.use_nodes=True;n=next((q for q in m.node_tree.nodes if q.type=='BSDF_PRINCIPLED'),None) or m.node_tree.nodes.new('ShaderNodeBsdfPrincipled');n.name='Principled BSDF';out=next((q for q in m.node_tree.nodes if q.type=='OUTPUT_MATERIAL'),None) or m.node_tree.nodes.new('ShaderNodeOutputMaterial');m.node_tree.links.new(n.outputs[0],out.inputs[0]);n.inputs['Base Color'].default_value=m.diffuse_color;n.inputs['Roughness'].default_value=rough;n.inputs['Metallic'].default_value=metal
 return m
materials=[]
def rgb_lin(rgb):
 a=np.array(rgb)/255.;return np.where(a<.04045,a/12.92,((a+.055)/1.055)**2.4)
def tag(o,txt):o['source_context']=txt;return o
def add_obj(name,points,faces,mats,coll,mi=None):
 mm=bpy.data.meshes.new(name);mm.from_pydata(points,[],faces);mm.update();o=bpy.data.objects.new(name,mm);coll.objects.link(o)
 for k in mats:mm.materials.append(k)
 if mi is not None:mm.polygons.foreach_set('material_index',np.ascontiguousarray(mi,dtype=np.int32))
 return o
# Read the project bearing mesh heights to weld at the original early work's XY boundary, not a vertical plate.
D=np.load(W/'mine_final10.npz');P=D['p'].copy();P0=P.copy();faces=D['tri'];bb=P[faces,:2];cm=bb.mean(axis=1);ownership_hole=((cm[:,0]>-548.)&(cm[:,0]<190.)&(cm[:,1]>-245.)&(cm[:,1]<224.));faces=faces[~ownership_hole];rgb=D['rgb'];dnear=D['dist']
bed0=next((o for o in s.objects if 'Rebuilt 11 second three-tier' in o.name),None)
if bed0:
 from mathutils.bvhtree import BVHTree
 bvh=BVHTree.FromObject(bed0,bpy.context.evaluated_depsgraph_get())
 for i in np.flatnonzero((P[:,0]>-614)&(P[:,0]<-542)&(P[:,1]>-238)&(P[:,1]<107)):
  x,y,z=P[i];hit,no,fi,dd=bvh.ray_cast(Vector((-546.0,y,500)),Vector((0,0,-1)),700)
  if hit:
   w=smooth((x+614)/62)
   # two centimeters lower to avoid z-fighting in the 15m neighbouring overlap
   P[i,2]=(1-w)*z+w*(hit.z-.09-.07*max(0,x+560))
# Derive greyscale aggregate materials from measured multiframe ground albedo. All true geometry and physically lit.
terrainpal=[]
for i in range(24):
 sn=i/23;co=rgb_lin([69+148*sn,79+145*sn,94+140*sn]);m=plain('Q27 Ground | charcoal to windpack %02d'%i,co,.045*(1-sn),.79+.14*sn);nt=m.node_tree;bs=nt.nodes.get('Principled BSDF');coord=nt.nodes.new('ShaderNodeTexCoord')
 tex=nt.nodes.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=.73;tex.inputs['Detail'].default_value=4.5;tex.inputs['Roughness'].default_value=.73;nt.links.new(coord.outputs['Object'],tex.inputs['Vector']);ramp=nt.nodes.new('ShaderNodeValToRGB');cr=ramp.color_ramp;cr.elements[0].position=.24;cr.elements[0].color=(*np.clip(co*(.50 if i<15 else .76),0,1),1);cr.elements[1].position=.74;cr.elements[1].color=(*np.clip(co*1.26,0,1),1);nt.links.new(tex.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
 tex2=nt.nodes.new('ShaderNodeTexNoise');tex2.inputs['Scale'].default_value=3.8;tex2.inputs['Detail'].default_value=3.8;nt.links.new(coord.outputs['Object'],tex2.inputs['Vector']);bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.25;bump.inputs['Distance'].default_value=.22;nt.links.new(tex2.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs[0],bs.inputs['Normal']);terrainpal.append(m)
mi=np.clip(np.rint((rgb[faces].mean(axis=(1,2))-82)/141*23),0,23).astype(np.int32)
ground=tag(add_obj('G27 | Mined rock + packed snow drainage • true Z continuous quarry',P.tolist(),faces.tolist(),terrainpal,land,mi),'2019 film n263–432: robust feature tracks + three-view ray-vacancy constraints. Unobserved gutters grade continuously; not confirmed one-to-one.')
ground.data.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
from mathutils.bvhtree import BVHTree
meshb=BVHTree.FromPolygons(P.tolist(),faces.tolist(),all_triangles=True)
def landat(x,y):
 p,n,idx,di=meshb.ray_cast(Vector((x,y,700)),Vector((0,0,-1)),1100)
 return (p.z,n) if p else (None,None)
# All new actor geometry lives in physical local coordinates (never parented to camera).
steel=plain('Q27 | tempered gunmetal',rgb_lin((60,69,81)),.72,.42);brass=plain('Q27 | ochre rolled steel',rgb_lin((130,96,51)),.52,.53);bare=plain('Q27 | exposed edge steel',rgb_lin((125,137,148)),.8,.32);rope=plain('Q27 | braided black steel wire',rgb_lin((59,61,66)),.83,.49);rubber=plain('Q27 | sooted drum',rgb_lin((43,50,60)),.22,.68);snow=terrainpal[20];light=plain('Q27 | amber beacon glass',rgb_lin((238,122,55)),.23,.27);lamp=light.node_tree.nodes.get('Principled BSDF');lamp.inputs['Emission Color'].default_value=(1,.15,.03,1);lamp.inputs['Emission Strength'].default_value=2.1
pal=[steel,brass,bare,rope,rubber,snow,light]
verts=[];polys=[];mid=[]
def put(v,ff,mi):
 a=len(verts);verts.extend(tuple(p) for p in v);polys.extend(tuple(a+j for j in f) for f in ff);mid.extend([mi]*len(ff) if isinstance(mi,int) else mi)
def pack(n,p=None,coll=machines,m=pal):
 o=add_obj(n,verts,polys,m,coll,mid);verts.clear();polys.clear();mid.clear()
 if p:o.parent=p
 return o
def bar(A,B,w,h,ma):
 p=Vector(A);q=Vector(B);e=q-p
 if e.length<.001:return
 e.normalize();u=Vector((0,0,1)).cross(e)
 if u.length<.001:u=Vector((1,0,0))
 u.normalize();v=e.cross(u)
 put([x+u*w*i/2+v*h*j/2 for x in (p,q) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))],[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],ma)
def cyl(A,B,rad,ma,n=18):
 p=Vector(A);q=Vector(B);e=(q-p).normalized();u=e.cross(Vector((0,0,1)))
 if u.length<.01:u=e.cross(Vector((1,0,0)))
 u.normalize();v=e.cross(u);pts=[x+rad*(u*math.cos(t*math.tau/n)+v*math.sin(t*math.tau/n)) for x in [p,q] for t in range(n)];ff=[tuple(reversed(range(n))),tuple(range(n,2*n))]+[(t,(t+1)%n,(t+1)%n+n,t+n) for t in range(n)];put(pts,ff,ma)
def empty(n,parent):
 o=bpy.data.objects.new(n,None);machines.objects.link(o);o.parent=parent;return o
def clear(o):
 if o.animation_data:o.animation_data_clear()
 o.delta_rotation_euler=(0,0,0);o.delta_location=(0,0,0);o.delta_scale=(1,1,1)
def set_anim(o,index,func):
 for t in [0,7.5,10.5,11.5,12.5,13.25,14.46,15.3,16.5,17.95,19,21,27,54]:
  o.rotation_euler[index]=math.radians(func(t));o.keyframe_insert('rotation_euler',index=index,frame=1+t*60)
def keyed_linear(o):
 if not o.animation_data:return
 from bpy_extras.anim_utils import action_get_channelbag_for_slot as bag
 b=bag(o.animation_data.action,o.animation_data.action_slot)
 if not b:return
 for fc in b.fcurves:
  for k in fc.keyframe_points:k.handle_left_type='AUTO_CLAMPED';k.handle_right_type='AUTO_CLAMPED'
# Giant: match all three independently measured rims over 8 frames, while the rotunda remains fixed on its true terrace.
fit=json.loads((W/'fit4.json').read_text());p=fit['giant2'];yaw,dy,luff,dl,arm,rad,sep,dz,headyaw,headtilt,cross,hoff=p
G=s.objects['GiantExcavatorD_Root'];turn=next(o for o in G.children if 'Slew_Turntable' in o.name);boom=next(o for o in turn.children if 'MainBoom_Luff' in o.name);head=next(o for o in boom.children if 'TripleWheel' in o.name)
clear(G);G.location=(-1272.,223.,196.7);clear(turn);clear(boom);clear(head)
# Re-seat crawler feet ~10m below a raised four-pod pedestal, preserving original known rotunda world Z.
delta=(208+dz-G.location.z)/1.17
for o in G.children:
 if o.name.startswith(('EXCD_SlewingRing','EXCD_RingPerimeter','EXCD_RingWalk')):o.location.z+=delta
turn.location.z=18.5+delta
for (u,v) in ((-15,-15),(-15,15),(15,-15),(15,15)):
 cyl((u*.83,v*.83,5.1),(u*.53,v*.53,16.0+delta),3.5,0);cyl((u*.65,v*.65,13),(u*.55,v*.55,14.2+delta),4.0,1)
pack('G27 | Four massive lower pedestal bearing knees',G)
# Key angles are modest, smooth before and after the flyby; no triggered descent.
set_anim(turn,2,lambda t:yaw+dy*min(9,max(-9,t-16.5)));set_anim(boom,0,lambda t:luff+dl*min(8,max(-8,t-16.5)));keyed_linear(turn);keyed_linear(boom)
boom.scale.y=arm/74.0
# Use independent gimbal joint *after* axial compensation to avoid shearing the circular drum.
head.scale=(1,1/boom.scale.y,1);knuckle=empty('G27 | bolted skew cutterhead mounting joint',head);factor=rad/(19.2*1.17);knuckle.rotation_euler=(0,math.radians(headtilt),math.radians(headyaw));knuckle.scale=(factor,)*3
for ob in list(head.children):
 if ob==knuckle:continue
 ob.parent=knuckle
 if ob.name.startswith('Anim_Wheel_'):
  if 'Left' in ob.name:ob.location.x=-sep/(1.17*factor)
  if 'Right' in ob.name:ob.location.x=sep/(1.17*factor)
  ob.location.x+=hoff/(1.17*factor)
  if 'Center' not in ob.name:ob.location.z=cross/(1.17*factor)
# Thick continuous axle and hydraulic bearing across gaps.
ax=(sep+2.2)/(1.17*factor);cyl((-ax,0,0),(ax,0,0),2.9,0,32)
for sig in [-1,1]:
 dd=sep/(1.17*factor)*sig;cyl((dd-4.4,0,0),(dd+4.4,0,0),4.6,2,30)
pack('G27 | Through-shaft, twin gearbox bearing blocks',knuckle)
# Midrange: far cutting wheel and near aft winch are not interchangeable. True world supports never animated.
def setup_mid(key,pos,wheel,scale,yaw,pitch,spin,up):
 R=s.objects[key];clear(R);R.location=pos;R.scale=(scale,)*3;R.rotation_euler=(0,0,0);g=next(o for o in R.children if 'Slew_Turntable' in o.name);b=next(o for o in g.children if 'MainBoom_Luff' in o.name);k=next(o for o in b.children if 'BucketWheel_Spin' in o.name);clear(g);clear(b)
 set_anim(g,2,lambda t:yaw+spin*min(6,max(-6,t-13.25)));set_anim(b,0,lambda t:pitch+up*min(5,max(-5,t-13.25)));keyed_linear(g);keyed_linear(b)
 return R,g,b,k
B1,g1,b1,k1=setup_mid('BWE_Hero_V1',(-673.7,54.2,81.5),None,2.88,112.2,-18.1,-1.0,-.4)
B2,g2,b2,k2=setup_mid('V4_BWE2_BWE_Hero_V1',(-870.5,86.8,93),None,2.23,294.2,-41.9,.45,-2.5)
# Original at n318 clearly shows dark hoist drum(s) on near return end; do not put a second exposed spoke wheel here.
aft=next(o for o in g2.children if 'DischargeBoom_Pivot' in o.name)
for ob in [aft,*aft.children_recursive]:ob.hide_render=True;ob.hide_viewport=True
pivot=empty('G27 | articulated discharge-hoist boom',g2);pivot.location=(0,4.8,6.2);pivot.rotation_euler.z=math.radians(65.9);set_anim(pivot,0,lambda t:6.-2.45*min(5,max(-5,t-13.25)));keyed_linear(pivot)
# Rearwards structural truss, walkways, A-frame, reeving, twin flanged cable drums.
L=62.8
for side in (-1,1):
 for lvl in (0,5.8):
  bar((side*3,0,lvl),(side*3,L,lvl+.32),.62,.68,0)
 for i in range(12):
  a=i*L/12;b=(i+1)*L/12;bar((side*3,a,0),(side*3,b,5.8),.32,.35,2 if i%4==3 else 0);bar((side*3,a,5.8),(side*3,b,0),.25,.34,0)
  bar((side*3,a,0),(side*3,a,5.8),.36,.36,0);bar((-3,a,.15),(3,a,.15),.25,.35,0)
 for i in range(45):bar((side*3,i*L/45,6.15),(side*3,i*L/45,7.0),.09,.09,2)
 bar((side*3,0,7.05),(side*3,L,7.05),.10,.10,2)
 for k in range(5):
  x=side*(1.6+.15*k);bar((x,-2.,25.5),(x,L-1.8,6.1),.076,.076,3)
bar((-4.7,L-4.,4.),(-4.7,L-.4,15.0),.39,.65,2);bar((-4.7,L-.4,15.),(-4.7,L-.4,22.7),.39,.47,2);cyl((-4.7,L-.4,22.6),(-4.7,L-.4,23.4),.42,6,12)
for k in range(61):bar((-3.08,k,5.82),(3.08,k,5.82),.68,.10,4 if k%5 else 2)
for x0 in (-4.5,0,4.5):
 cyl((x0-1.25,L,4.1),(x0+1.25,L,4.1),3.47,4,30)
 for zoff in [-1.32,1.32]:
  cyl((x0+zoff-.11,L,4.1),(x0+zoff+.11,L,4.1),4.16,1,30)
 for ix in range(13):
  t=x0-1.2+ix*.191;cyl((t-.06,L,4.1),(t+.053,L,4.1),3.54,2 if ix in (1,10) else 3,26)
cyl((-6.7,L,4.1),(6.7,L,4.1),1.2,0,22)
pack('G27 | Photographed return assembly: three cable drums, reeving, steel truss and beacon',pivot)
# Authored non-emissive neutral flanges across operating gear make close rims tactile, not featureless black.
materials_summary={'root':'196–197m site pad, level world Z', 'reference':'2019 source original; fixed actual camera', 'early_wheels':'two BWE and separate D tracked', 'projection_fit':'all 8 measured three-cutter wheel observations; central 16.50 target lower edge 203px','quality':'independent reconstruction not a pixel-identical frame overlay'}
c['audit']=json.dumps(materials_summary,ensure_ascii=False)
# Root integrations append just this collection, not the workbench scene.
s.render.resolution_x=920;s.render.resolution_y=360;s.render.resolution_percentage=83;s.render.image_settings.file_format='JPEG';s.render.image_settings.quality=90
s.display.shading.color_type='MATERIAL';s.display.shading.light='STUDIO';s.display.shading.show_cavity=True;s.display.shading.cavity_type='WORLD';s.display.shading.cavity_ridge_factor=1.38;s.display.shading.cavity_valley_factor=1.23;s.display.shading.show_shadows=True
s.frame_set(834);bpy.context.preferences.filepaths.save_version=0
# Additional site accessories and strata can be appended before saving by the independent dressing script.
extra=W/'dress5.py'
if extra.exists():exec(compile(extra.read_text(encoding='utf-8-sig'),str(extra),'exec'))
extra2=W/'fine3.py'
if extra2.exists():exec(compile(extra2.read_text(encoding='utf-8-sig'),str(extra2),'exec'))
extra4=W/'physical4_e11.py'
exec(compile(extra4.read_text(encoding='utf-8-sig'),str(extra4),'exec'))
extra5=W/'physical5.py'
exec(compile(extra5.read_text(encoding='utf-8-sig'),str(extra5),'exec'))
extra6=W/'physical6.py'
exec(compile(extra6.read_text(encoding='utf-8-sig'),str(extra6),'exec'))
extra7=W/'physical7b.py'
exec(compile(extra7.read_text(encoding='utf-8-sig'),str(extra7),'exec'))
extra9=W/'physical9.py';exec(compile(extra9.read_text(encoding='utf-8-sig'),str(extra9),'exec'))
x9b=W/'physical9b.py';exec(compile(x9b.read_text(encoding='utf-8-sig'),str(x9b),'exec'))
ex10=W/'physical10.py';exec(compile(ex10.read_text(encoding='utf-8-sig'),str(ex10),'exec'))
xxs=W/'spin10b.py';exec(compile(xxs.read_text(encoding='utf-8-sig'),str(xxs),'exec'))
ee11=W/'physical11a.py';exec(compile(ee11.read_text(encoding='utf-8-sig'),str(ee11),'exec'))
cb11=W/'cablebody11.py';exec(compile(cb11.read_text(encoding='utf-8-sig'),str(cb11),'exec'))
hd11=W/'headfix11d.py';exec(compile(hd11.read_text(encoding='utf-8-sig'),str(hd11),'exec'))
lam11=W/'q1earlylamp11.py';exec(compile(lam11.read_text(encoding='utf-8-sig'),str(lam11),'exec'))
fb12=W/'farbuild12.py';exec(compile(fb12.read_text(encoding='utf-8-sig'),str(fb12),'exec'))
bpy.data.libraries.write(str(dest/'QUARRY27_COLLECTION.blend'),{c},fake_user=True,compress=True)
bpy.ops.wm.save_as_mainfile(filepath=str(dest/'QUARRY27_QA.blend'),compress=True)
for j in (243,253,259,264,272,278,283,290,294,300,308,318,329,337,341,347,357,365,376,384,396,408,416,420,421,422,423,424,425,426,427,428,429,430,431,432,433,434):
 fr=1+j*2.5;s.frame_set(int(fr),subframe=fr%1);s.render.filepath=str(dest/f'{j:04d}.jpg');bpy.ops.render.render(write_still=True,scene=s.name)



















