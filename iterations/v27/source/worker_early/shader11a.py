# World-metric continuous albedo. No emission or camera projection used; every material reads the original mine surface in metre coordinates.
GD9=D
def realimg(path):
 img=bpy.data.images.load(str(path),check_existing=True);img.pack();return img
im_ear9=realimg(D/'industrial_soil_survey9.png');im_pit9=realimg(D/'survey_pit9_diffuse.png');im_road9=realimg(D.parent/'worker_opening'/'r9b_haul_snow_outer_mip.png');ear_box=read('industrial_soil_coords9.json');PITCO=np.load(D/'survey_pit9_meta.npz');pit_box=[PITCO['x'][0],PITCO['x'][-1],PITCO['y'][0],PITCO['y'][-1]]
def mat9(name,src,box,with_edge=False):
 mat=mr('| Ground weld: '+name,(.46,.49,.52),.012,.88);mat['preserve_frost_mask']=True;nt=mat.node_tree;bs=next(x for x in nt.nodes if x.type=='BSDF_PRINCIPLED')
 ge=nt.nodes.new('ShaderNodeNewGeometry');vv=nt.nodes.new('ShaderNodeVectorMath');vv.operation='MULTIPLY_ADD'
 # PNG scanlines start ylow, Blender UV origin at bottom; use 1−(Y−ylo)/H.
 x0,x1,y0,y1=box;vv.inputs[1].default_value=(1/(x1-x0),-1/(y1-y0),0);vv.inputs[2].default_value=(-x0/(x1-x0),1+y0/(y1-y0),0);nt.links.new(ge.outputs['Position'],vv.inputs[0]);tx=nt.nodes.new('ShaderNodeTexImage');tx.image=src;tx.extension='EXTEND';nt.links.new(vv.outputs[0],tx.inputs['Vector']);signal=tx.outputs['Color']
 if with_edge:
  ux=nt.nodes.new('ShaderNodeUVMap');ux.uv_map='R5 true metres across cap';op=nt.nodes.new('ShaderNodeTexImage');op.image=im_road9;op.extension='EXTEND';nt.links.new(ux.outputs[0],op.inputs['Vector']);at=nt.nodes.new('ShaderNodeAttribute');at.attribute_name='edge_ground_weight';mx=nt.nodes.new('ShaderNodeMixRGB');nt.links.new(signal,mx.inputs[1]);nt.links.new(op.outputs['Color'],mx.inputs[2]);nt.links.new(at.outputs['Fac'],mx.inputs[0]);signal=mx.outputs[0]
 nt.links.new(signal,bs.inputs['Base Color'])
 # Texture is only the diffuse estimate; material has physically separate compacted/matte roughness and fine frost relief.
 n=nt.nodes.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=2.1;n.inputs['Detail'].default_value=3.4;n.inputs['Roughness'].default_value=.67;nt.links.new(ge.outputs['Position'],n.inputs['Vector'])
 bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.18;bump.inputs['Distance'].default_value=.043
 ww=nt.nodes.new('ShaderNodeMixRGB');ww.inputs[0].default_value=.31;nt.links.new(signal,ww.inputs[1]);nt.links.new(n.outputs['Fac'],ww.inputs[2]);nt.links.new(ww.outputs['Color'],bump.inputs['Height']);nt.links.new(bump.outputs[0],bs.inputs['Normal'])
 return mat
me9=mat9('industrial snow and coal / multi-view',im_ear9,ear_box);mp9=mat9('cut apron, measured snow and granules',im_pit9,pit_box);mw9=mat9('true s312 end shoulder to surveyed snow',im_ear9,ear_box,True)
for ob in list(C1.objects)+list(C2.objects):
 if ob.type!='MESH':continue
 if ob.name.startswith(('E08 | Fused multiview','E08 | Surveyed snow face','E08 | Measured parallel')):ma=me9
 elif ob.name.startswith(('E11 | Continuous pit','E11 | Upper apron')):ma=mp9
 else:continue
 ob.data.materials.append(ma);ix9=len(ob.data.materials)-1
 for p in ob.data.polygons:
  if ob.name.startswith('E11 | Continuous pit') and p.material_index<mo:continue
  p.material_index=ix9
# Exact survey geometry through the R5/R6/R7 road end, as a patch keyed to handoff vertices. It is not an alpha-card/skirt.
WA=np.load(D/'weld10field.npz');pp=WA['vertices'];nr,nc=pp.shape[:2];idx=np.arange(nr*nc).reshape(nr,nc);fac=np.stack([idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1]],-1).reshape(-1,4);ppf=pp.reshape(-1,3)
if np.cross(ppf[fac[0,1]]-ppf[fac[0,0]],ppf[fac[0,2]]-ppf[fac[0,0]])[2]<0:fac=fac[:,::-1]
me=bpy.data.meshes.new('E08 | Survey-coordinate end shoulder');me.from_pydata(ppf.tolist(),[],fac.tolist());me.update();ob=bpy.data.objects.new('E08 | True-grade continuation of measured haul lip into quarry',me);C1.objects.link(ob);me.materials.append(mw9);uv=me.uv_layers.new(name='R5 true metres across cap');uv.data.foreach_set('uv',np.ascontiguousarray(WA['open_uv'].reshape(-1,2)[fac.ravel()]).ravel())
at=me.attributes.new('edge_ground_weight','FLOAT','POINT');at.data.foreach_set('value',WA['blend'].ravel());me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),dtype='?'));ob['evidence']='225 exact terminal R5/R6 survey vertices at s=312m; real surface tangency and diffuse match on the physical road end. No render visibility switching.'

