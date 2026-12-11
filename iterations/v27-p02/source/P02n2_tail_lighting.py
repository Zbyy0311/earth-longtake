import bpy,math
from pathlib import Path
d=Path(__file__).parent;s=bpy.context.scene
C=bpy.data.collections['P02N TEST | physically registered Earth and space station']
def basic(o,name,col,metal=0,rough=.52):
 o.data=o.data.copy();mat=bpy.data.materials.new(name);mat.use_nodes=True;mat.diffuse_color=(*col,1.)
 o.data.materials.clear();o.data.materials.append(mat)
 nt=mat.node_tree;p=next(x for x in nt.nodes if x.type=='BSDF_PRINCIPLED')
 p.inputs['Base Color'].default_value=(*col,1.);p.inputs['Metallic'].default_value=metal;p.inputs['Roughness'].default_value=rough
 return nt,p
def noise(nt,scale,det=5):
 t=nt.nodes.new('ShaderNodeTexCoord');n=nt.nodes.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=det;nt.links.new(t.outputs['Generated'],n.inputs['Vector']);return n
def ramp(nt,source,egs):
 r=nt.nodes.new('ShaderNodeValToRGB');nt.links.new(source,r.inputs[0]);R=r.color_ramp
 for i,(at,c) in enumerate(egs):
  e=R.elements[i] if i<2 else R.elements.new(at)
  e.position=at;e.color=(*c,1.)
 return r.outputs[0]
for o in C.objects:
 l=o.name
 if 'Earth_Sphere' in l:
  nt,p=basic(o,'P02N2 | Earth dark-water and high-latitude snow',(.035,.06,.1))
  n=noise(nt,3.4,7)
  c=ramp(nt,n.outputs['Fac'],[(.34,(.008,.024,.052)),(.75,(.31,.36,.39)),(.54,(.037,.075,.095)),(.64,(.13,.15,.155))]);nt.links.new(c,p.inputs['Base Color'])
  lay=nt.nodes.new('ShaderNodeLayerWeight');at=ramp(nt,lay.outputs['Facing'],[(.04,(0,0,0)),(.99,(.025,.13,.36)),(.82,(.002,.009,.024))]);nt.links.new(at,p.inputs['Emission Color']);p.inputs['Emission Strength'].default_value=.52
  # Near-surface cloud pattern remains separate from the rotating planet.
  o.rotation_mode='XYZ'
  for f,z in [(1,0),(1870,0),(2500,math.radians(14)),(3241,math.radians(19))]:
   o.rotation_euler.z=z;o.keyframe_insert(data_path='rotation_euler',frame=f,index=2)
 elif 'Earth_CloudRelief' in l:
  nt,p=basic(o,'P02N2 | broken polar cloud bands',(.45,.47,.51))
  n=noise(nt,18,7);c=ramp(nt,n.outputs['Fac'],[(.35,(.12,.16,.23)),(.69,(.79,.76,.69)),(.55,(.31,.35,.43))]);nt.links.new(c,p.inputs['Base Color'])
  b=nt.nodes.new('ShaderNodeBump');b.inputs['Strength'].default_value=.34;b.inputs['Distance'].default_value=.1;nt.links.new(n.outputs['Fac'],b.inputs['Height']);nt.links.new(b.outputs[0],p.inputs['Normal'])
 elif 'Station' in l and o.type=='MESH':
  nt,p=basic(o,'P02N2 | station panels and blue-white rim glints',(.075,.101,.14),.64,.29)
  n=noise(nt,230 if 'Wheel' in l else 105,2);pale=ramp(nt,n.outputs['Fac'],[(.64,(0,0,0)),(.79,(.42,.72,1)),(.746,(.045,.12,.25))]);nt.links.new(pale,p.inputs['Emission Color']);p.inputs['Emission Strength'].default_value=3.1
  b=nt.nodes.new('ShaderNodeBump');b.inputs['Strength'].default_value=.25;nt.links.new(n.outputs['Fac'],b.inputs['Height']);nt.links.new(b.outputs[0],p.inputs['Normal'])
 elif 'PlasmaBeam' in l:
  nt,p=basic(o,'P02N2 | plasma column broad azure and hot core',(.018,.08,.25))
  emit=nt.nodes.new('ShaderNodeEmission');g=nt.nodes.new('ShaderNodeLayerWeight');e=ramp(nt,g.outputs['Facing'],[(0,(.55,.78,1)),(1,(.018,.19,.72)),(.62,(.12,.42,1))]);nt.links.new(e,emit.inputs[0]);emit.inputs[1].default_value=2.1
  out=next(x for x in nt.nodes if x.type=='OUTPUT_MATERIAL');nt.links.new(emit.outputs[0],out.inputs['Surface'])
# Darken the sky smoothly above the atmosphere; the original 0–34s sky stays as-is.
s.world=s.world.copy();nt=s.world.node_tree;bg=next(n for n in nt.nodes if n.type=='BACKGROUND')
orig=bg.inputs[0].links[0].from_socket
tex=nt.nodes.new('ShaderNodeTexCoord');vor=nt.nodes.new('ShaderNodeTexVoronoi');vor.inputs['Scale'].default_value=330
nt.links.new(tex.outputs['Normal'],vor.inputs['Vector'])
star=ramp(nt,vor.outputs['Distance'],[(.018,(1.4,1.5,1.8)),(.09,(.001,.0016,.004)),(.055,(.041,.049,.074))])
mix=nt.nodes.new('ShaderNodeMixRGB');nt.links.new(orig,mix.inputs[1]);nt.links.new(star,mix.inputs[2]);nt.links.new(mix.outputs[0],bg.inputs[0])
for f,v in [(1,0),(2050,0),(2290,1),(3241,1)]:
 mix.inputs[0].default_value=v;mix.inputs[0].keyframe_insert(data_path='default_value',frame=f)
s.frame_set(1);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02n2_tail_lighting_QA.blend'),relative_remap=False,compress=True)
