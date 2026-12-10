import bpy,openvdb as vd,numpy as np,sys
from pathlib import Path
p=Path(__file__).parent;bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(p/'Look27_R16_dual_scattering.blend'),link=False) as (f,t):t.collections=[k for k in f.collections if k.startswith('LOOK27 | distant physical cumuliform bank')]
root=t.collections[0];bpy.context.scene.collection.children.link(root)
for ob in root.objects:
 cold=ob.name.startswith('LOOK27 | reconstructed ice');rear=ob.name.startswith('LOOK27 | terminal airy')
 if not (cold or rear):continue
 base='cold_lit' if cold else 'daylit_rear';a=np.load(p/('V27_r20_'+base+'.npz'));rho=np.ascontiguousarray(a['density'],dtype='float32');rgb=np.ascontiguousarray(a['irradiance'],dtype='float32');S=float(a['spacing'])
 fg=vd.FloatGrid();fg.name='density';fg.gridClass=vd.GridClass.FOG_VOLUME;fg.copyFromArray(rho,tolerance=.000042);fg.transform=vd.createLinearTransform(voxelSize=S)
 cg=vd.Vec3SGrid();cg.name='color';cg.copyFromArray(rgb,tolerance=(.001,.001,.001));cg.transform=vd.createLinearTransform(voxelSize=S)
 target=p/('V27_LOOK20_'+base+'.vdb');vd.write(str(target),grids=[fg,cg]);ob.data.filepath=str(target.resolve());ob.location=a['origin'].tolist();ob['reconstruction']='genuinely 3D spatial ice lobes and light-ray integration; no image textures; 5m ground-registered cells for cold mass, 12m otherwise'
 print('Native medium',target.stat().st_size,fg.activeVoxelCount(),ob.location[:],flush=True)
 if not cold:continue
 m=ob.data.materials[0];nt=m.node_tree;ns=nt.nodes;ll=nt.links;inf=next(n for n in ns if n.type=='VOLUME_INFO');sc=next(n for n in ns if n.type=='VOLUME_SCATTER');sc.inputs['Color'].default_value=(.22,.34,.54,1.);sc.inputs['Anisotropy'].default_value=.30;ab=next(n for n in ns if n.type=='VOLUME_ABSORPTION');ab.inputs['Color'].default_value=(.06,.18,.36,1.);old=next(n for n in ns if n.type=='OUTPUT_MATERIAL');up=old.inputs['Volume'].links[0].from_socket
 # Native incoming light arrived at the actual ice grain. Additional scatter direction is solved in Blender.
 pr=ns.new('ShaderNodeVolumePrincipled');pr.inputs['Density'].default_value=0.;pr.inputs['Density Attribute'].default_value='';pr.inputs['Color Attribute'].default_value='';pr.inputs['Temperature Attribute'].default_value=''
 ll.new(inf.outputs['Color'],pr.inputs['Emission Color']);kn=ns.new('ShaderNodeValue');kn.name='LOOK27 Foreground daylight';kn.outputs[0].default_value=.83;gain=ns.new('ShaderNodeMath');gain.operation='MULTIPLY';ll.new(inf.outputs['Density'],gain.inputs[0]);ll.new(kn.outputs[0],gain.inputs[1]);ll.new(gain.outputs[0],pr.inputs['Emission Strength']);add=ns.new('ShaderNodeAddShader');ll.new(pr.outputs[0],add.inputs[1]);ll.new(up,add.inputs[0]);ll.new(add.outputs[0],old.inputs['Volume'])
import importlib.util;spec=importlib.util.spec_from_file_location('jet',p/'build_jet_r19.py');jet=importlib.util.module_from_spec(spec);spec.loader.exec_module(jet);jet.construct(root)
bpy.data.libraries.write(str(p/'Look27_R20_rolling_cold_deck.blend'),{root},fake_user=True,compress=True)

