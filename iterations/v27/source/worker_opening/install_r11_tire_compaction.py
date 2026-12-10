import bpy
from pathlib import Path
def install_r11_tire_compaction(scene,directory=None):
 d=Path(directory or Path(__file__).parent);terrain=next(o for o in scene.objects if o.type=='MESH' and o.name.startswith('O | Continuous snowy haul lane'));mat=terrain.data.materials[0];nt=mat.node_tree;ns=nt.nodes;ln=nt.links;assert not ns.get('O11 Physical rut state'),"ruts already installed";bs=next(n for n in ns if n.type=='BSDF_PRINCIPLED');raw=bs.inputs['Base Color'].links[-1].from_socket;normal=bs.inputs['Normal'].links[-1].from_socket if bs.inputs['Normal'].links else None
 im=bpy.data.images.load(str(d/'r11_tracks_physical_controls.png'),check_existing=True);im.name='O11 | Surveyed groove confidence, actual tyre contact, time of passage';im.colorspace_settings.name='Non-Color'
 if not im.packed_file:im.pack()
 tex=ns.new('ShaderNodeTexImage');tex.image=im;tex.interpolation='Linear';tex.extension='EXTEND';tex.name='O11 Physical rut state';tex.label='R stationary ground grooves, G truck contact, B native time';sep=ns.new('ShaderNodeSeparateColor');ln.new(tex.outputs['Color'],sep.inputs[0])
 def math(op,a,b=None):
  n=ns.new('ShaderNodeMath');n.operation=op
  for i,io in enumerate([a,b]):
   if io is None:continue
   if isinstance(io,(int,float)):n.inputs[i].default_value=io
   else:ln.new(io,n.inputs[i])
  return n.outputs[0]
 t=ns.new('ShaderNodeValue');t.label='Native 60fps frame -> source frame';t.outputs[0].default_value=0.;dr=t.outputs[0].driver_add('default_value').driver;dr.expression='(frame-1.0)/525.0'
 ran=ns.new('ShaderNodeMapRange');ran.label='The front wheel stamps the snow; trailing six axles deepen it';ran.interpolation_type='SMOOTHERSTEP';ran.clamp=True;ran.inputs['From Min'].default_value=-.001;ran.inputs['From Max'].default_value=.031;ran.inputs['To Min'].default_value=0;ran.inputs['To Max'].default_value=1;ln.new(math('SUBTRACT',t.outputs[0],sep.outputs['Blue']),ran.inputs['Value'])
 final=math('MAXIMUM',math('MULTIPLY',sep.outputs['Red'],.83),math('MULTIPLY',sep.outputs['Green'],ran.outputs['Result']));fac=math('SUBTRACT',1.,math('MULTIPLY',final,.33));mix=ns.new('ShaderNodeVectorMath');mix.operation='SCALE';ln.new(raw,mix.inputs[0]);ln.new(fac,mix.inputs['Scale']);ln.new(mix.outputs['Vector'],bs.inputs['Base Color'])
 # Ruts are compressed/very slightly glossier, not drawn-on black lines. Previous per-grain normal remains.
 rough=bs.inputs['Roughness'];rr=rough.links[-1].from_socket if rough.links else float(rough.default_value);ln.new(math('MAXIMUM',.47,math('SUBTRACT',rr,math('MULTIPLY',final,.16))),rough)
 bn=ns.new('ShaderNodeBump');bn.label='Actual compressed tyre depth approx 17mm';bn.invert=True;bn.inputs['Distance'].default_value=.022;bn.inputs['Strength'].default_value=.78;ln.new(final,bn.inputs['Height'])
 if normal:ln.new(normal,bn.inputs['Normal'])
 ln.new(bn.outputs['Normal'],bs.inputs['Normal']);return mat

