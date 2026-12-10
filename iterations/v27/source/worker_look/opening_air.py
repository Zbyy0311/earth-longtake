from pathlib import Path
import bpy,math
from mathutils import Vector
def build(s,own,strength=1.0):
 lights=[o for o in s.objects if o.type=='LIGHT' and o.name.startswith('O | CN171 projecting headlamp')]
 if len(lights)!=2: return 'absent'
 hero=lights[0].parent;assert hero is not None
 base=s.frame_current;sub=s.frame_subframe
 c=bpy.data.collections.new('LOOK27 | physical tyre wash and morning spindrift');own.children.link(c)
 mat=bpy.data.materials.new('LOOK27 | bounded suspended snow, LED forward scatter');mat.use_nodes=True;nt=mat.node_tree;nt.nodes.clear();nodes,links=nt.nodes,nt.links
 def new(n):return nodes.new(n)
 def link(i,j):
  if isinstance(i,bpy.types.NodeSocket):links.new(i,j)
  else:j.default_value=i
 def mathn(op,x,y=None):
  v=new('ShaderNodeMath');v.operation=op;link(x,v.inputs[0])
  if y is not None:link(y,v.inputs[1])
  return v.outputs[0]
 def vec(op,x,y):
  v=new('ShaderNodeVectorMath');v.operation=op;link(x,v.inputs[0]);link(y,v.inputs[1]);return v.outputs[0]
 out=new('ShaderNodeOutputMaterial');v=new('ShaderNodeVolumeScatter');v.inputs['Color'].default_value=(.77,.85,.97,1);v.inputs['Anisotropy'].default_value=.58
 tex=new('ShaderNodeTexCoord');pos=new('ShaderNodeNewGeometry')
 nd=new('ShaderNodeVectorMath');nd.operation='DISTANCE';link(tex.outputs['Generated'],nd.inputs[0]);nd.inputs[1].default_value=(.5,.5,.48)
 z=mathn('MAXIMUM',0,mathn('SUBTRACT',1,mathn('MULTIPLY',2.08,nd.outputs['Value'])))
 gradient=mathn('SQRT',z)
 time=new('ShaderNodeValue');time.label='World wind drift: metres per project frame';fc=time.outputs[0].driver_add('default_value');fc.driver.expression='-frame/22.0'
 vel=new('ShaderNodeCombineXYZ');link(time.outputs[0],vel.inputs['X']);link(mathn('MULTIPLY',time.outputs[0],.33),vel.inputs['Y'])
 pp=vec('MULTIPLY',vec('ADD',pos.outputs['Position'],vel.outputs[0]),(.21,.18,.56))
 cloud=new('ShaderNodeTexNoise');link(pp,cloud.inputs[0]);cloud.inputs['Scale'].default_value=1.;cloud.inputs['Detail'].default_value=3;cloud.inputs['Roughness'].default_value=.57
 trem=mathn('MAXIMUM',.08,mathn('MULTIPLY',2.1,mathn('SUBTRACT',cloud.outputs[0],.21)))
 obj=new('ShaderNodeObjectInfo');split=new('ShaderNodeSeparateColor');link(obj.outputs['Color'],split.inputs[0])
 den=mathn('MULTIPLY',strength,mathn('MULTIPLY',split.outputs[0],mathn('MULTIPLY',gradient,trem)))
 link(den,v.inputs['Density']);link(v.outputs[0],out.inputs['Volume'])
 vert=[(x,y,z) for z in [-1,1] for y in [-1,1] for x in [-1,1]];faces=[(0,2,3,1),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6)]
 me=bpy.data.meshes.new('LOOK27 | analytic particle medium boundary, no surface');me.from_pydata(vert,[],faces);me.materials.append(mat);me.update()
 def tr(n):
  f=1+n*2.5;s.frame_set(math.floor(f),subframe=f-math.floor(f));return hero.matrix_world.copy()
 # Seconds of lag physically retain the plume behind the tracking haul. Sampled from truck trajectory, never the camera.
 nkeys=list(range(0,195,7))+[194]
 def plume(name,x,y,z,rx,ry,rz,d,lag):
  ob=bpy.data.objects.new('LOOK27 | '+name,me);c.objects.link(ob);ob.scale=(rx,ry,rz);ob.display_type='WIRE';ob.color=(d,d,d,1);ob.rotation_mode='QUATERNION';prev=None
  for n in nkeys:
   M=tr(max(0,n-lag));rot=M.to_quaternion();point=M@Vector((x,y,z))
   if prev:rot.make_compatible(prev)
   prev=rot.copy();ob.location=point;ob.rotation_quaternion=rot;ob.keyframe_insert(data_path='location',frame=1+2.5*n);ob.keyframe_insert(data_path='rotation_quaternion',frame=1+2.5*n)
  ob['density_peak_per_m']=d;ob['air_only_not_geometry']=True
 for sign in (-1,1):
  plume(('left' if sign<0 else 'right')+' front tyre throw',sign*3.9,-5.2,.6,2.2,7.3,1.85,.27,.8)
  plume(('left' if sign<0 else 'right')+' rear axle windrow',sign*4.1,7.7,1.15,3.4,12.8,2.75,.37,2.7)
 plume('slipstream of lofted fine crystals',1.1,17.5,2.2,7.3,12.5,4.6,.25,5.6)
 plume('low drifting snow crossing the front optic beam',.6,-15.25,1.65,9.5,8.8,3.65,.20,0)
 # Keep real lamp power on scene source. Compositor defocuses only bright physical HDR highlights.
 try:
  node=bpy.data.node_groups.new('LOOK27 | restrained cinema halation on scene highlights','CompositorNodeTree');s.compositing_node_group=node;node.interface.new_socket(name='Image',in_out='OUTPUT',socket_type='NodeSocketColor')
  rl=node.nodes.new('CompositorNodeRLayers');gl=node.nodes.new('CompositorNodeGlare');gl.inputs['Type'].default_value='Fog Glow';gl.inputs['Quality'].default_value='High';gl.inputs['Threshold'].default_value=1.25
  for key,val in [('Size',.53),('Strength',.72),('Saturation',.82)]:
   if gl.inputs.get(key):gl.inputs[key].default_value=val
  co=node.nodes.new('NodeGroupOutput');node.links.new(rl.outputs['Image'],gl.inputs['Image']);node.links.new(gl.outputs['Image'],co.inputs[0])
 except Exception as e:print('Optional bloom bypass',e);s.compositing_node_group=None
 s.frame_set(base,subframe=sub);return '6 bounded world-advection fields, tracked from wheel trajectory, real spotlights'

