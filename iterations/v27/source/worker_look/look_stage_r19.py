"""MM V27 film-replica day exterior. Never writes to a source .blend."""
import bpy,sys,os,json,math,time
from pathlib import Path
from mathutils import Vector
AT=Path(__file__).resolve().parent
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
import argparse
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path);ap.add_argument('--samples',type=int,default=8);ap.add_argument('--percent',type=int,default=48);ap.add_argument('--frames',nargs='*',type=int,default=[]);ap.add_argument('--dir',default='render');ap.add_argument('--no-haze',action='store_true');ap.add_argument('--no-local',action='store_true');ap.add_argument('--no-texture',action='store_true');ap.add_argument('--variant',default='R19');ap.add_argument('--world',type=float,default=2.42);ap.add_argument('--sun',type=float,default=4.15);ap.add_argument('--rho',type=float,default=.00046);ap.add_argument('--gpu',action='store_true')
ap.add_argument('--engine',choices=['CYCLES','EEVEE'],default='CYCLES')
ap.add_argument('--opening',type=Path);ap.add_argument('--open-cam',action='store_true')
ap.add_argument('--persistent',action='store_true')
ap.add_argument('--local-scale',type=float,default=1.)
ap.add_argument('--local-mist-package',type=Path)
ap.add_argument('--near-fog',type=float,default=1.)
ap.add_argument('--terminal-fog',type=float,default=1.)
ap.add_argument('--plume',type=float,default=1.)
ap.add_argument('--tyre-spray',type=float,default=0.0)
ap.add_argument('--cloud-albedo',type=float,default=1.)
ap.add_argument('--south-sky',type=float,default=.78)
ap.add_argument('--cloud-response',type=float,default=.9)
ap.add_argument('--sun-angle',type=float,default=8.)
ap.add_argument('--ray-slices',type=int,default=160);ap.add_argument('--slice-bias',type=float,default=.75);ap.add_argument('--safe-spectra',action='store_true')
ap.add_argument('--micro-weather',action='store_true')
ap.add_argument('--exposure-steps',type=int,default=1)
ap.add_argument('--shutter-fraction',type=float,default=.55,help='Shutter interval in original 24fps frame durations')
ap.add_argument('--crossing-fog',type=Path)
ap.add_argument('--upper-cloud',type=Path)
ap.add_argument('--shelf-density',type=float,default=2.55)
ap.add_argument('--loft-radiance',type=float,default=1.42)
ap.add_argument('--tone',choices=['soft','base','medium'],default='base')
ap.add_argument('--ev',type=float,default=.12)
ap.add_argument('--hollow-extinction',type=float,default=1.)
ap.add_argument('--sun-dir',type=float,nargs=3,default=[.284,.640,.714])
ap.add_argument('--volume-end',type=float,default=2600.)
ap.add_argument('--remote-bank',type=Path)
ap.add_argument('--old-air-high',type=float,default=.17)
ap.add_argument('--vdb-extinction',type=float,default=2.7)
ap.add_argument('--native-column',type=float,default=1.0)
ap.add_argument('--cold-face',type=float,default=1.0)
ap.add_argument('--mine-dust',type=float,default=0.);ap.add_argument('--shroud-mass',type=float,default=1.);ap.add_argument('--shroud-light',type=float,default=1.);ap.add_argument('--foreground-daylight',type=float,default=.83)
ap.add_argument('--old-high-start',type=float,default=271.)
ap.add_argument('--old-high-end',type=float,default=371.)
ap.add_argument('--old-warm-upper',type=float,default=1.)
ap.add_argument('--traced-gi',choices=['off','gi','ao'],default='off')
ap.add_argument('--vacuum-snow',type=float,default=0.)
ap.add_argument('--rear-ice-gain',type=float,default=1.)
ap.add_argument('--emitter-gain',type=float,default=1.)
ap.add_argument('--scatter-gain',type=float,default=1.48)
ap.add_argument('--snow-optics',type=float,default=0.)
a=ap.parse_args(args)
assert 1<=a.exposure_steps<=12 and 0<a.shutter_fraction<=1.0
s=bpy.data.scenes.get('V27 film solve | physical reference rebuild') or bpy.context.scene
if bpy.context.window:bpy.context.window.scene=s
if a.opening and not any(obj.name.startswith('O | CN171 projecting headlamp') for obj in s.objects):
 with bpy.data.libraries.load(str(a.opening),link=False) as (src,dst):
  co='V27 O | Original film - CN171 snowy haul and lower pit 0-8.1'
  assert co in src.collections,src.collections
  dst.collections=[co]
 for c in dst.collections:s.collection.children.link(c)
assert not s.get('LOOK27_settings'), 'Start from an ungraded geometry assembly'
if a.local_mist_package:
 nm='MM27S | Localized industrial vapour and mist'
 old=[co for co in bpy.data.collections if co.name.startswith(nm)]
 for x in old:
  for par in [s.collection,*bpy.data.collections]:
   if x.name in par.children:par.children.unlink(x)
 with bpy.data.libraries.load(str(a.local_mist_package),link=False) as (f,t):
  assert nm in f.collections,f.collections
  t.collections=[nm]
 for x in t.collections:x.hide_render=a.no_local;s.collection.children.link(x)
# Resolve controls exclusively through materials on visible, scene-linked local volumes.
localcols=[c for c in s.collection.children_recursive if c.name.startswith('MM27S | Localized industrial vapour and mist')]
vobs={o for c in localcols for o in c.all_objects if o.type=='MESH'}
vmat={m for o in vobs for m in o.data.materials if m}
controlsets={node.node_tree for m in vmat if m.node_tree for node in m.node_tree.nodes if node.type=='GROUP' and node.node_tree and 'Local density and plume controls' in node.node_tree.name}
if a.local_mist_package:assert controlsets,'No live controls tied to the incoming mist'
for ctl in controlsets:
 for key,val in [('Trench / near fog',a.near_fog),('Terminal local fog',a.terminal_fog),('Pre-rim scattered light',a.plume)]:
  nd=next(n for n in ctl.nodes if n.name==key or n.label==key);nd.outputs[0].default_value=val
print('LIVE MIST:',len(vobs),'objects;',[(c.name,c.users) for c in controlsets])
if a.cloud_albedo!=1:
 # Fine ice at the warm-column core remains luminous. Cold foreground moisture is absorptive.
 for m in vmat:
  if not m.node_tree or 'Sheared luminous' in m.name:continue
  vol=next((n for n in m.node_tree.nodes if n.type=='PRINCIPLED_VOLUME'),None)
  if not vol:continue
  cc=vol.inputs['Color'];c0=tuple(cc.default_value)
  for i in range(3):cc.default_value[i]=c0[i]*(a.cloud_albedo if i<2 else min(1.,a.cloud_albedo*1.30))
# Calibrate three physically different media instead of editing exposure per shot.
t=a.cloud_response
for mat in vmat:
 if not mat.node_tree or t<=0:continue
 nt=mat.node_tree;v=next((z for z in nt.nodes if z.type=='PRINCIPLED_VOLUME'),None)
 if not v:continue
 label=mat.name.lower();fac,emit,roughness,target=1.,1.,0.,None
 if 'distant cold relief' in label or 'lower blue bank occluding' in label or 'cold diagonal foreground' in label:
  fac,emit,target=2.25,.32,(.095,.205,.38)
 elif 'chilled exterior' in label or 'dense grey crossing' in label or 'rightwards wake' in label:
  fac,emit,target=2.0,.68,(.30,.40,.56)
 elif 'foreground graphite-blue rolling' in label or 'cold broken terminal bank' in label:
  fac,emit,target=1.80,.42,(.12,.22,.40)
 elif 'sheared luminous' in label:
  # Very coarse stationary vapour column: fine optical variation vanishes far above the cut.
  noise0=next((z for z in nt.nodes if z.type=='TEX_NOISE'),None)
  if noise0:
   noise0.inputs['Detail'].default_value=max(1.4,noise0.inputs['Detail'].default_value*(1-.36*t))
   noise0.inputs['Roughness'].default_value=.56
  continue
 if not target:continue
 col=v.inputs['Color'];cc=tuple(col.default_value)
 col.default_value=tuple((1-t)*q+t*r for q,r in zip(cc,target))+(1,)
 # Boost optical thickness without boosting directional light output only because it is denser.
 for sock,value in [(v.inputs['Density'],fac),(v.inputs['Emission Strength'],emit)]:
  if not sock.is_linked:continue
  old=sock.links[0].from_socket;nd=nt.nodes.new('ShaderNodeMath');nd.operation='MULTIPLY';nd.label='Local physical optical-depth / emission adjustment';nd.inputs[1].default_value=1+(value-1)*t;nt.links.new(old,nd.inputs[0]);nt.links.new(nd.outputs[0],sock)

def add_package(pa,check):
 if not pa:return None
 with bpy.data.libraries.load(str(pa),link=False) as (pool,chosen):
  hit=[z for z in pool.collections if z.startswith(check)];assert len(hit)==1,(pa,hit);chosen.collections=hit
 co=chosen.collections[0];s.collection.children.link(co);co.hide_render=False;return co
if a.crossing_fog and not a.no_local:
 hollow=add_package(a.crossing_fog,'MM27S R7 | Left rail hollow')
 if a.hollow_extinction>0:
  for mat in {mat for obj in hollow.all_objects for mat in obj.data.materials}:
   nt=mat.node_tree;old=next(q for q in nt.nodes if q.type=='PRINCIPLED_VOLUME');orig=old.inputs['Density'].links[0].from_socket;out=next(q for q in nt.nodes if q.type=='OUTPUT_MATERIAL')
   def scaled(fac):
    m=nt.nodes.new('ShaderNodeMath');m.operation='MULTIPLY';m.inputs[1].default_value=fac;nt.links.new(orig,m.inputs[0]);return m.outputs[0]
   ab=nt.nodes.new('ShaderNodeVolumeAbsorption');ab.label='Ash in shaded left cut';ab.inputs['Color'].default_value=(.16,.27,.48,1);nt.links.new(scaled(.68*a.hollow_extinction),ab.inputs['Density'])
   sc=nt.nodes.new('ShaderNodeVolumeScatter');sc.inputs['Color'].default_value=(.29,.43,.68,1);sc.inputs['Anisotropy'].default_value=.39;nt.links.new(scaled(.50),sc.inputs['Density']);add=nt.nodes.new('ShaderNodeAddShader');nt.links.new(sc.outputs[0],add.inputs[0]);nt.links.new(ab.outputs[0],add.inputs[1]);nt.links.new(add.outputs[0],out.inputs['Volume'])

if a.remote_bank and not a.no_local:
 remote=add_package(a.remote_bank,'LOOK27 | distant physical cumuliform bank and icy scattered daylight')
 for obj in remote.all_objects:
  for mat0 in getattr(obj.data,'materials',[]):
   if not mat0 or not mat0.node_tree:continue
   for nm,coef in [('LOOK27 Shroud mass loading',a.shroud_mass),('LOOK27 Shroud diffuse gain',a.shroud_light),('LOOK27 Foreground daylight',a.foreground_daylight)]:
    k=mat0.node_tree.nodes.get(nm)
    if k:k.outputs[0].default_value=coef
   slider=mat0.node_tree.nodes.get('LOOK27 Native throughput')
   if slider:slider.outputs[0].default_value=a.vdb_extinction
   rear=mat0.node_tree.nodes.get('LOOK27 Vapour envelope')
   if rear:rear.outputs[0].default_value=a.rear_ice_gain
   irradiance=mat0.node_tree.nodes.get('LOOK27 Scatter irradiance')
   if irradiance:irradiance.outputs[0].default_value=a.scatter_gain
   if 'broad distant shaft' in mat0.name.lower() and (a.native_column!=1 or a.emitter_gain!=1):
    v=next((g for g in mat0.node_tree.nodes if g.type=='PRINCIPLED_VOLUME'),None)
    if v:
     for k in ('Density','Emission Strength'):
      so=v.inputs[k]
      if so.is_linked:
       prev=so.links[0].from_socket;m=mat0.node_tree.nodes.new('ShaderNodeMath');m.operation='MULTIPLY';m.inputs[1].default_value=a.native_column*(a.emitter_gain if k=='Emission Strength' else 1.);mat0.node_tree.links.new(prev,m.inputs[0]);mat0.node_tree.links.new(m.outputs[0],so)
 # Keep all near ground/portal air. Avoid incorrectly stacking the old 60m-spaced high puffs
 # on top of the true distant cloud layer. Falloff is spatial (world Z), continuous, no camera dependence.
 for mat in vmat:
  label=mat.name.lower()
  if not any(k in label for k in ('sheared luminous crystal layer','foreground graphite-blue rolling ice','cold broken terminal bank','side billow','cold diagonal foreground')) or not mat.node_tree:continue
  nt=mat.node_tree;v=next((z for z in nt.nodes if z.type=='PRINCIPLED_VOLUME'),None)
  if not v:continue
  geo=nt.nodes.new('ShaderNodeNewGeometry');sep=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(geo.outputs['Position'],sep.inputs[0]);mp=nt.nodes.new('ShaderNodeMapRange');mp.clamp=True;mp.interpolation_type='SMOOTHERSTEP';mp.inputs['From Min'].default_value=a.old_high_start;mp.inputs['From Max'].default_value=a.old_high_end;mp.inputs['To Min'].default_value=1.;mp.inputs['To Max'].default_value=(a.old_air_high*a.old_warm_upper if 'sheared luminous crystal layer' in label else a.old_air_high);nt.links.new(sep.outputs['Z'],mp.inputs[0])
  for tag in ('Density','Emission Strength'):
   sock=v.inputs[tag]
   if sock.is_linked:
    old=sock.links[0].from_socket;m=nt.nodes.new('ShaderNodeMath');m.operation='MULTIPLY';m.label='Upper local vapour thins into remote bank';nt.links.new(old,m.inputs[0]);nt.links.new(mp.outputs[0],m.inputs[1]);nt.links.new(m.outputs[0],sock)
if a.cold_face>0:
 for mat0 in vmat:
  name0=mat0.name.lower()
  if not any(q in name0 for q in ('distant cold relief','near face shroud','distant notch curtain','lower cloud beneath first tier','crossing drift after roof','cold diagonal foreground','veiled shroud / right foreground')) or not mat0.node_tree:continue
  nt0=mat0.node_tree;pr=next((q for q in nt0.nodes if q.type=='PRINCIPLED_VOLUME'),None)
  if not pr or not pr.inputs['Density'].is_linked:continue
  source=pr.inputs['Density'].links[0].from_socket
  # Real medium with a traversable fringe, not a bright solid fill; preserve the scattered native light.
  ab=nt0.nodes.new('ShaderNodeVolumeAbsorption');ab.label='Black coal dust suspended in glacier ice';ab.inputs['Color'].default_value=(.19,.32,.59,1);mul=nt0.nodes.new('ShaderNodeMath');mul.operation='MULTIPLY';mul.inputs[1].default_value=.99*a.cold_face;nt0.links.new(source,mul.inputs[0]);nt0.links.new(mul.outputs[0],ab.inputs['Density'])
  out0=next(n for n in nt0.nodes if n.type=='OUTPUT_MATERIAL');old=out0.inputs['Volume'].links[0].from_socket;ad=nt0.nodes.new('ShaderNodeAddShader');nt0.links.new(old,ad.inputs[0]);nt0.links.new(ab.outputs[0],ad.inputs[1]);nt0.links.new(ad.outputs[0],out0.inputs['Volume'])
if a.upper_cloud and not a.no_local:
 shelf=add_package(a.upper_cloud,'LOOK27 | physical upper blue-grey ice shelf')
 for o in shelf.all_objects:
  if o.type=='MESH':
   for mat in o.data.materials:
    if mat and mat.node_tree and mat.node_tree.nodes.get('LOOK27 local shelf density'):mat.node_tree.nodes['LOOK27 local shelf density'].outputs[0].default_value=a.shelf_density
if a.loft_radiance!=1:
 for mat in vmat:
  if 'Sheared luminous crystal layer' not in mat.name or not mat.node_tree:continue
  nt=mat.node_tree;v=next((q for q in nt.nodes if q.type=='PRINCIPLED_VOLUME'),None)
  if not v:continue
  e=v.inputs['Emission Strength'];old=e.links[0].from_socket if e.is_linked else None
  if old is None:continue
  geo=nt.nodes.new('ShaderNodeNewGeometry');sep=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(geo.outputs['Position'],sep.inputs[0]);mp=nt.nodes.new('ShaderNodeMapRange');mp.clamp=True;mp.label='Silver scattering where shaft emerges above low cloud';mp.inputs['From Min'].default_value=310;mp.inputs['From Max'].default_value=590;mp.inputs['To Min'].default_value=1.;mp.inputs['To Max'].default_value=a.loft_radiance
  nt.links.new(sep.outputs['Z'],mp.inputs[0]);mul=nt.nodes.new('ShaderNodeMath');mul.operation='MULTIPLY';nt.links.new(old,mul.inputs[0]);nt.links.new(mp.outputs[0],mul.inputs[1]);nt.links.new(mul.outputs[0],e)

root=bpy.data.collections.new('LOOK27 | diffuse daylight and broad aerial perspective');s.collection.children.link(root)
where=Path(a.dir);where=where if where.is_absolute() else AT/where
def inwork(f):return f.resolve().is_relative_to(AT.resolve())
if a.out:
 assert a.out.resolve()!=Path(bpy.data.filepath).resolve()
 assert inwork(a.out) or (a.out.resolve().parent==AT.resolve().parent and not a.out.exists() and not a.out.with_name(a.out.stem+'_library.blend').exists()),'Only own renders or a unique new root QA scene'
assert inwork(where)
where.mkdir(exist_ok=True,parents=True)
def new(nt,kind,label=None):
 n=nt.nodes.new(kind)
 if label:n.label=label
 return n
def feed(nt,v,to):
 if isinstance(v,bpy.types.NodeSocket):nt.links.new(v,to)
 else:to.default_value=v
def mathn(nt,op,v,q=None):
 n=new(nt,'ShaderNodeMath');n.operation=op;feed(nt,v,n.inputs[0])
 if q is not None:feed(nt,q,n.inputs[1])
 return n.outputs[0]
def ramp(nt,v,pairs):
 n=new(nt,'ShaderNodeValToRGB');feed(nt,v,n.inputs[0]);rr=n.color_ramp;rr.interpolation='EASE'
 for i,(x,col) in enumerate(pairs):
  e=rr.elements[i] if i<2 else rr.elements.new(x);e.position=x;e.color=tuple(col)+(1,)
 return n.outputs['Color']
def mulvec(nt,v,scale):
 n=new(nt,'ShaderNodeVectorMath');n.operation='MULTIPLY';feed(nt,v,n.inputs[0]);feed(nt,scale,n.inputs[1]);return n.outputs[0]
def noise(nt,p,sc=1,detail=3):
 n=new(nt,'ShaderNodeTexNoise');feed(nt,p,n.inputs['Vector']);n.inputs['Scale'].default_value=sc;n.inputs['Detail'].default_value=detail;n.inputs['Roughness'].default_value=.62;return n.outputs['Fac']
def mix(nt,t,c1,c2,method='MIX'):
 n=new(nt,'ShaderNodeMixRGB');n.blend_type=method;feed(nt,t,n.inputs[0]);feed(nt,c1,n.inputs[1]);feed(nt,c2,n.inputs[2]);return n.outputs[0]
# Fixed world: no screen-space mask or plate input
world=bpy.data.worlds.new('LOOK27 | pallid quarry sky, silver horizon');world.use_nodes=True;s.world=world
nt=world.node_tree;nt.nodes.clear();out=new(nt,'ShaderNodeOutputWorld');tex=new(nt,'ShaderNodeTexCoord');sep=new(nt,'ShaderNodeSeparateXYZ');feed(nt,tex.outputs['Generated'],sep.inputs[0]);z=sep.outputs['Z']
sk=ramp(nt,z,[(0,(.59,.64,.72)),(.13,(.52,.59,.70)),(.55,(.36,.44,.58)),(1,(.28,.37,.51))])
# The ridge beyond the terminal looks toward -Y beneath a layer of colder cloud.
# World-space angular environment, shared by indirect lighting, surface reflections and camera; no frame keys.
axis=new(nt,'ShaderNodeVectorMath','Broad southern cloud shelf over the rail cut');axis.operation='DOT_PRODUCT';feed(nt,tex.outputs['Generated'],axis.inputs[0]);axis.inputs[1].default_value=(.02,-.989,.145)
factor=ramp(nt,axis.outputs['Value'],[(.61,(0,)*3),(.965,(1,)*3)])
sk=mix(nt,mathn(nt,'MULTIPLY',factor,a.south_sky),sk,(.105,.18,.295,1))
back=new(nt,'ShaderNodeBackground');feed(nt,sk,back.inputs[0]);back.inputs[1].default_value=a.world
feed(nt,back.outputs[0],out.inputs['Surface'])
sun=bpy.data.lights.new('LOOK27 | milky direct sun','SUN');sun.energy=a.sun;sun.color=(1,.935,.865);sun.angle=math.radians(a.sun_angle)
ob=bpy.data.objects.new('LOOK27 | solar key above cold excavation',sun);root.objects.link(ob);ob.rotation_euler=(-Vector(a.sun_dir)).to_track_quat('-Z','Y').to_euler()
# Physically finite low-density atmosphere; local plumes remain independent
if not a.no_haze:
 coords=[(x,y,z) for z in (-1,1) for y in (-1,1) for x in (-1,1)]
 faces=[(0,2,3,1),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6)]
 m=bpy.data.meshes.new('LOOK27 | bounded unshaded air extent');m.from_pydata(coords,[],faces)
 ob=bpy.data.objects.new('LOOK27 | exterior Mie-scattering air, no surface',m);root.objects.link(ob);ob.location=(-750,230,500);ob.scale=(2700,2100,640);ob.display_type='WIRE';ob['atmosphere_only_no_collision']=True;ob['physical_density_1_per_m']=a.rho
 vmat=bpy.data.materials.new('LOOK27 | background atmospheric extinction');vmat.use_nodes=True;nt=vmat.node_tree;nt.nodes.clear();out=new(nt,'ShaderNodeOutputMaterial')
 v=new(nt,'ShaderNodeVolumeScatter');# Lower quarry atmosphere. Fade above 400m; no duplicate cloud deck.
 tc=new(nt,'ShaderNodeTexCoord');sep2=new(nt,'ShaderNodeSeparateXYZ');feed(nt,tc.outputs['Generated'],sep2.inputs[0])
 air_curve=ramp(nt,sep2.outputs['Z'],[(0,(.95,)*3),(.24,(1,)*3),(.60,(.49,)*3),(1,(.14,)*3)])
 feed(nt,mathn(nt,'MULTIPLY',a.rho,air_curve),v.inputs['Density']);v.inputs['Color'].default_value=(.82,.87,.96,1);v.inputs['Anisotropy'].default_value=.28;feed(nt,v.outputs[0],out.inputs['Volume']);m.materials.append(vmat)
for ob in s.objects:
 if ob.type=='LIGHT' and ob.name.startswith('MM27S'):ob.hide_render=True
 if a.no_local and any(co.name.startswith('MM27S | Localized industrial vapour') for co in ob.users_collection):ob.hide_render=True
# Material response on actual site surfaces, metre scale. Never replaces existing UV paints.
materials={m for o in s.objects if o.type=='MESH' for m in o.data.materials if m}
tuned=[]
for m in (materials if not a.no_texture else []):
 name=m.name.lower()
 if name.startswith('w27 | ground weld:') or m.get('look27_version') or m.get('preserve_frost_mask') or 'dark exposed roof steel' in name or m.library:continue
 ground=('q27 ground' in name or 'wind-scoured grade' in name or 'wb_benchsnow' in name or 'wb_roadsnow' in name or 'open27' in name and ('ground' in name or 'snow' in name))
 snow=('snow' in name or 'windpack' in name or 'refrozen' in name or 'dirty frost' in name or 'frozen cut talus' in name or 'snowbed' in name)
 rock=any(z in name for z in ('shale','basalt','split rock','silty cut','glacier blue silt','vertical rock','cut talus','blue-grey aggregate','exposed aggregate','wind stripped ledge'))
 steel=any(k in name for k in ('mm27s | mill-scale cast metal','mm27s | oxidised zinc','mm27s | undercut graphite','mm27s | polished rail crown','mm27s | silt in expansion joints','mm27s | scraped industrial ochre'))
 if not (ground or snow or rock or steel) or any(z in name for z in ('snow capped steel','snow steel','lamp','volume','mist','frost glass')):continue
 if not m.node_tree: continue
 bs=next((n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
 if not bs:continue
 nt=m.node_tree;g=new(nt,'ShaderNodeNewGeometry');p=g.outputs['Position']
 coarse=noise(nt,mulvec(nt,p,(.083,.024,.1)),1,3.2)
 fine=noise(nt,mulvec(nt,p,(3.5,2.3,2.9)),1,2.3)
 packed=ramp(nt,coarse,[(.18,(.34,.39,.46)),(.54,(.78,.83,.89)),(.84,(1,1,1))]) 
 inp=bs.inputs['Base Color'];base=inp.links[0].from_socket if inp.links else tuple(inp.default_value)
 result=mix(nt,.33 if steel else .50,base,packed,'MULTIPLY')
 if rock or steel:
  nn=new(nt,'ShaderNodeSeparateXYZ','Up-facing in un-rolled Blender world');feed(nt,g.outputs['True Normal'],nn.inputs[0])
  nz=ramp(nt,nn.outputs['Z'],[(.22,(0,)*3),(.74,(1,)*3)])
  fbr=noise(nt,mulvec(nt,p,(.28,.13,.21)),1,4)
  breakup=ramp(nt,fbr,[(.28,(.025,)*3),(.55,(.54,)*3),(.76,(1,)*3)])
  snowfrac=mathn(nt,'MULTIPLY',mathn(nt,'MULTIPLY',nz,breakup),.14 if steel else .56)
  result=mix(nt,snowfrac,result,(.59,.67,.73,1))
 feed(nt,result,inp)
 # Snow lay on upward-facing strata, limited to snow/aggregate; do not turn asphalt white.
 if not steel:bs.inputs['Roughness'].default_value=.83 if snow or ground else .80
 if not bs.inputs['Normal'].is_linked:
  bump=new(nt,'ShaderNodeBump');bump.inputs['Strength'].default_value=.20 if snow or ground else .30;bump.inputs['Distance'].default_value=.024 if snow or ground else .072;feed(nt,fine,bump.inputs['Height']);feed(nt,bump.outputs['Normal'],bs.inputs['Normal'])
 m['look27_version']=a.variant;tuned.append(m.name)
if a.local_scale!=1:
 assert 0<=a.local_scale<=1.5
 for mat in [m for m in materials if m.name.startswith('MM27S mist |')]:
  if not mat.node_tree:continue
  for vol in [n for n in mat.node_tree.nodes if n.type=='PRINCIPLED_VOLUME']:
   for label in ('Density','Emission Strength'):
    sock=vol.inputs.get(label)
    if sock and sock.is_linked:feed(mat.node_tree,mathn(mat.node_tree,'MULTIPLY',sock.links[0].from_socket,a.local_scale),sock)
# Film exposure fixed over the shot
s.render.engine='CYCLES';s.cycles.samples=a.samples;s.cycles.use_denoising=True;s.cycles.max_bounces=5;s.cycles.volume_bounces=1;s.cycles.transparent_max_bounces=4
if a.gpu:
 try:
  p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='OPTIX';p.refresh_devices()
  gpu=[d for d in p.devices if d.type=='OPTIX']
  if gpu:
   for d in p.devices:d.use=(d.type=='OPTIX')
   s.cycles.device='GPU'
 except Exception as e:print('GPU unavailable',e)
if a.engine=='EEVEE':
 s.render.engine='BLENDER_EEVEE'
 ee=getattr(s,'eevee',None)
 if ee:
  for prop,value in (('taa_render_samples',a.samples),('volumetric_samples',a.ray_slices),('volumetric_tile_size','2'),('use_volume_custom_range',True),('volumetric_start',.15),('volumetric_end',a.volume_end),('volumetric_shadow_samples',24),('volumetric_sample_distribution',a.slice_bias),('use_volumetric_shadows',True)):
   if hasattr(ee,prop):
    try:setattr(ee,prop,value)
    except:pass
if a.engine=='EEVEE' and a.traced_gi!='off':
 ee=s.eevee;ee.use_raytracing=True;ee.ray_tracing_method='SCREEN';ee.use_fast_gi=True;ee.fast_gi_method='GLOBAL_ILLUMINATION' if a.traced_gi=='gi' else 'AMBIENT_OCCLUSION_ONLY'
 ee.fast_gi_distance=29.;ee.fast_gi_thickness_near=.32;ee.fast_gi_quality=.66;ee.fast_gi_step_count=12;ee.fast_gi_ray_count=3;ee.fast_gi_bias=.04;ee.fast_gi_resolution='2'
 rt=ee.ray_tracing_options;rt.resolution_scale='2';rt.trace_max_roughness=.82;rt.screen_trace_thickness=.34;rt.screen_trace_quality=.62;rt.use_denoise=True;rt.denoise_temporal=False
s.render.use_persistent_data=a.persistent
s.view_settings.view_transform='AgX';s.view_settings.look={'soft':'AgX - Medium Low Contrast','base':'AgX - Base Contrast','medium':'AgX - Medium High Contrast'}[a.tone];s.view_settings.exposure=a.ev
s.render.resolution_x=920;s.render.resolution_y=360;s.render.resolution_percentage=a.percent;s.render.film_transparent=False
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.image_settings.color_depth='8'
s.render.use_motion_blur=False
s['LOOK27_sky']='Single physical hemisphere: open polar day to the east, deeper stormbank along the south rail cut. No color keys per frame.'
if a.engine=='CYCLES' or a.safe_spectra:
 spec=importlib.util.spec_from_file_location('volspec',str(AT/'cycles_volume_mix_safe.py'));vfix=importlib.util.module_from_spec(spec);spec.loader.exec_module(vfix);print('AFFINE SPECTRA',vfix.simplify(s),flush=True)
s['LOOK27_source']='Physically lit set. Film-fit targets; no footage textures.';s['LOOK27_settings']=json.dumps({'world':a.world,'sun':a.sun,'rho':a.rho,'local':not a.no_local,'local_volumes':len(vobs),'live_controlsets':[g.name for g in controlsets],'near_terminal_plume':[a.near_fog,a.terminal_fog,a.plume],'materials':len(tuned)})
if a.micro_weather:
 import importlib.util
 spec=importlib.util.spec_from_file_location('patina',str(AT/'weathering.py'));shade=importlib.util.module_from_spec(spec);spec.loader.exec_module(shade);s['LOOK27_weathered_count']=len(shade.apply(s))
if a.tyre_spray>0:
 import importlib.util
 spec=importlib.util.spec_from_file_location('openair',str(AT/'opening_air_r12.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);s['LOOK27_powder']=mod.build(s,root,a.tyre_spray)
if a.snow_optics>0:
 import importlib.util
 spec=importlib.util.spec_from_file_location('iceoptics',str(AT/'polar_ice.py'));smod=importlib.util.module_from_spec(spec);spec.loader.exec_module(smod);s['LOOK27_ice_optics']=len(smod.setup(s,a.snow_optics))
if a.mine_dust>0:
 import importlib.util
 spec=importlib.util.spec_from_file_location('rockflour',str(AT/'mine_powder_r18.py'));dmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(dmod);dsummary=dmod.dust(s,root,a.mine_dust,where/'actual_rotor_contact_and_timing.json');print('ACTUAL POWDER',dsummary.get('live_contact_samples'),flush=True)
if a.out:
 import shutil
 # Native OpenVDB isn't packed by Blender. Copy dependency alongside the new blend and use an absolute path until save writes the new scene.
 sides={}
 for ob in s.objects:
  if ob.type!='VOLUME' or not ob.name.startswith(('LOOK27 | reconstructed ice','LOOK27 | terminal airy diffraction')):continue
  vol=ob.data;srcpath=Path(bpy.path.abspath(vol.filepath));assert srcpath.exists(),srcpath
  suffix='_cold_ice.vdb' if ob.name.startswith('LOOK27 | reconstructed ice') else '_daylit_vapour.vdb'
  side=a.out.with_name(a.out.stem+suffix);assert not side.exists() or side.resolve()==srcpath.resolve(),'Do not replace an older volume sidecar'
  if side.resolve()!=srcpath.resolve():shutil.copyfile(srcpath,side)
  vol.filepath=str(side.resolve());sides[vol]=side.name
 bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(a.out))
 if sides:
  for vol,sname in sides.items():vol.filepath='//'+sname
  # Second save is *inside the new output only*: makes VDBs relocatable without remapping any original artist's resources.
  bpy.ops.wm.save_as_mainfile(filepath=str(a.out),relative_remap=False)
 # standalone world and light/atmosphere package; root script handles material and render settings
 pa=a.out.with_name(a.out.stem+'_library.blend')
 bpy.data.libraries.write(str(pa),{root,world},fake_user=True,compress=True)
if a.frames:
 maincam=s.camera;opencam=None
 if a.open_cam and a.opening:
  import importlib.util
  path=a.opening.parent/'optional_camera_r4.py';spec=importlib.util.spec_from_file_location('openqa',str(path));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);opencam=mod.make_open_qa_camera(s,a.opening.parent)
 times={}
 for n in a.frames:
  s.camera=opencam if opencam and n<=194 else maincam
  f=1+2.5*n
  st=time.perf_counter()
  if a.exposure_steps==1:
   s.frame_set(int(f),subframe=f%1);s.render.filepath=str(where/f'{n:04}.png');bpy.ops.render.render(write_still=True)
  else:
   # True temporal finite-shutter integration in scene-referred radiance, not a dissolve of adjacent pictures.
   import numpy as np
   tmpdir=where/'_physical_shutter';tmpdir.mkdir(exist_ok=True)
   buffer=None;K=a.exposure_steps
   for ii in range(K):
    dt=((ii+.5)/K-.5)*a.shutter_fraction*2.5;t=max(1,f+dt);s.frame_set(int(t),subframe=t%1)
    path=tmpdir/f'{n:04}_{ii:02}.exr';s.render.image_settings.file_format='OPEN_EXR';s.render.image_settings.color_depth='16';s.render.image_settings.color_mode='RGBA';s.render.filepath=str(path)
    bpy.ops.render.render(write_still=True);im=bpy.data.images.load(str(path),check_existing=False);w,h=im.size[:];raw=np.empty(w*h*4,np.float32);im.pixels.foreach_get(raw);bpy.data.images.remove(im)
    if buffer is None:buffer=raw
    else:buffer+=raw
    assert path.parent==tmpdir and str(path.name).endswith('.exr');path.unlink()
   buffer/=K;oi=bpy.data.images.new('LOOK27 linear frame exposure',width=w,height=h,alpha=True,float_buffer=True);oi.pixels.foreach_set(buffer);oi.update()
   s.render.image_settings.file_format='PNG';s.render.image_settings.color_depth='8';s.render.image_settings.color_mode='RGB';oi.save_render(str(where/f'{n:04}.png'),scene=s);bpy.data.images.remove(oi)
  times[n]=round(time.perf_counter()-st,3)
  (where/'latency.json').write_text(json.dumps(times))
(where/'recipe.json').write_text(json.dumps({'source':bpy.data.filepath,'world':world.name,'tuned':sorted(tuned),'collection':root.name,'gpu':s.cycles.device,'options':str(a)},indent=2))
