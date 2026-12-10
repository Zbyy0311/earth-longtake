import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
def install_r10_hero_body(scene,directory=None):
 d=Path(directory or Path(__file__).parent);co=next(c for c in scene.collection.children_recursive if c.name.startswith('V27 O9 |'));h=next(o for o in co.all_objects if o.name.startswith('HeroAnchor_'));shape=next(o for o in h.children_recursive if o.name.startswith('CN171_MiningDumpBed'));assert not shape.get('o10_fixed_body')
 j=json.loads((d/'r10_rigid_bed_fit_physical.json').read_text());par=list(j['constant_bed_param'].values());handle=npy=lambda ob:np.asarray(ob.matrix_world).copy()
 def verts(o):
  vv=np.empty(len(o.data.vertices)*3,'f');o.data.vertices.foreach_get('co',vv);return vv.reshape(-1,3).astype('d')
 def xyz(obj,loc):
  m=handle(h);M=np.linalg.inv(m)@handle(obj);return loc@M[:3,:3].T+M[:3,3]
 def local(obj,p):
  M=np.linalg.inv(np.linalg.inv(handle(h))@handle(obj));return p@M[:3,:3].T+M[:3,3]
 def setar(obj,p):
  obj.data.vertices.foreach_set('co',np.ascontiguousarray(local(obj,p),'f').ravel());obj.data.update()
 def deform(v):
  v=np.asarray(v).copy();a=np.clip((v[:,2]-3.02)/(8.30-3.02),0,1);v[:,0]*=par[2]+(par[3]-par[2])*a;v[:,1]=5.5+(v[:,1]-5.5)*par[0]+par[1];v[:,2]+=a*par[4];return v
 def mat(name,col,rough,metal,spread=.2):
  m=bpy.data.materials.new(name);m.use_nodes=True;m.diffuse_color=(*col,1);nt=m.node_tree;bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
  tex=nt.nodes.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=15.;tex.inputs['Detail'].default_value=3.;tex.inputs['Roughness'].default_value=.71;cr=nt.nodes.new('ShaderNodeValToRGB');cr.color_ramp.elements[0].position=.14;cr.color_ramp.elements[1].position=.86
  for el,g in zip(cr.color_ramp.elements,[1-spread*.95,1+spread*1.5]):el.color=(*[min(1.,i*g) for i in col],1)
  nt.links.new(tex.outputs['Fac'],cr.inputs[0]);nt.links.new(cr.outputs[0],bs.inputs['Base Color']);fi=nt.nodes.new('ShaderNodeTexNoise');fi.inputs['Scale'].default_value=92.;bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.17;bump.inputs['Distance'].default_value=.016;nt.links.new(fi.outputs[0],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],bs.inputs['Normal']);return m
 pan=mat('O10 | dark mill-scale slag tub, worn cold brown',(.073,.061,.050),.68,.72,.42);weld=mat('O10 | recessed workhorse ribs, weathered graphite',(.023,.028,.034),.75,.62,.24);wear=mat('O10 | edges polished by crushed rock',(.083,.088,.090),.48,.72,.36);rust=mat('O10 | iron oxide on weld lips',(.108,.072,.040),.81,.56,.24);ore=mat('O10 | crushed ore in shadow, not reflective snow',(.049,.054,.065),.93,.09,.52);paint=mat('O10 | black-blue pressure cabin panels',(.033,.051,.063),.59,.51,.27);cabtrim=mat('O10 | weathered graphite cab hardware',(.1,.125,.145),.57,.53,.23)
 glass=bpy.data.materials.new('O10 | lined blue-grey laminated mining cab glazing');glass.use_nodes=True;bs=next(n for n in glass.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bs.inputs['Base Color'].default_value=(.023,.050,.059,1);bs.inputs['Metallic'].default_value=.16;bs.inputs['Roughness'].default_value=.18;bs.inputs['Transmission Weight'].default_value=.15;bs.inputs['Coat Weight'].default_value=.22;bs.inputs['Coat Roughness'].default_value=.18;glass.diffuse_color=(.047,.078,.085,1)
 # Literal source bed, all accessories/rims/cargo get one fixed physical change, not animated. OE dump high-pressure mount remains.
 shape.data=shape.data.copy();v=xyz(shape,verts(shape));raw_original=v.copy();native_mats=[m.name.split('.')[0] if m else '' for m in shape.data.materials];old_mats=list(shape.data.materials);tr=deform(v);oreidx=next((i for i,name in enumerate(native_mats) if name=='CN171_OreLoad'),None)
 if oreidx is not None:
  cargo=np.unique([vi for p in shape.data.polygons if p.material_index==oreidx for vi in p.vertices]);tr[cargo,2]=5.8+(tr[cargo,2]-5.8)*.76-.13
 setar(shape,tr);shape['o10_fixed_body']='fixed aspect; per-film held-out native part evidence';mmap={'CN171_DumpSteel':pan,'CN171_ChassisDark':weld,'CN171_OreLoad':ore,'CN171_TrimLight':wear,'CN171_CastSteel':weld,'CN171_MachinedSteel':wear,'CN171_Seam':weld}
 for k,name in enumerate(native_mats):
  if name in mmap:shape.data.materials[k]=mmap[name]
 fit=next(o for o in h.children_recursive if o.name.startswith('CN171_CabAndBedFittings'));fit.data=fit.data.copy();ff=xyz(fit,verts(fit));parts=json.loads((d/'r10_core_native_meshes.json').read_text());indices=[]
 for pi in parts['CN171_CabAndBedFittings']['islands']:
  lo,hi=np.array(pi['bounds']);ii=pi['indices']
  if lo[1]>-3.05 and lo[2]>4.85 and ii:indices+=ii
 if indices:ff[indices]=deform(ff[indices]);setar(fit,ff)
 for k,m in enumerate(list(fit.data.materials)):
  if m and m.name.split('.')[0] in mmap:fit.data.materials[k]=mmap[m.name.split('.')[0]]
 for ob in list(h.children_recursive):
  if ob.type!='MESH' or ob==shape or ob==fit:continue
  if ob.name.startswith('DumpRib_'):
   # Eight separate oversized generic bars on the V26 asset are not the six recessed stamped shapes seen in 2019.
   bpy.data.objects.remove(ob,do_unlink=True);continue
  attached=ob.name.startswith(('CN171_DumpFrontBulkhead','CN171_RearInspectionLadder','LadderRear_Rung','CN171_LiftUpperClevis','CN171_LiftUpperCrossPin','CN171_LiftRodEye'))
  telescopic=ob.name.startswith('CN171_TwinThreeStageLiftCylinders')
  if not(attached or telescopic):continue
  ob.data=ob.data.copy();vs0=xyz(ob,verts(ob))
  if telescopic:
   lo,hi=np.percentile(vs0[:,2],[1,99]);p0=np.clip((vs0[:,2]-lo)/max(.05,hi-lo),0,1)[:,None];vs0=vs0+p0*(deform(vs0)-vs0)
  else:vs0=deform(vs0)
  setar(ob,vs0)
  for k,m in enumerate(list(ob.data.materials)):
   if m and m.name.split('.')[0] in mmap:ob.data.materials[k]=mmap[m.name.split('.')[0]]
 for key in ['CN171_ArmoredCab','CN171_CabArmoredGlass']:
  o=next(o for o in h.children_recursive if o.name.startswith(key));o.data=o.data.copy()
  for k,m in enumerate(list(o.data.materials)):
   if not m:continue
   repl={'CN171_CabArmor':paint,'CN171_GlassTransparent':glass,'CN171_TrimLight':cabtrim,'CN171_DumpSteel':pan}.get(m.name.split('.')[0]); 
   if repl:o.data.materials[k]=repl
  if key=='CN171_ArmoredCab':
   ao=xyz(o,verts(o));top=ao[:,2]>6.72;ao[top,2]=6.72+(ao[top,2]-6.72)*.30;setar(o,ao)
 # New load-bearing lower side rail + authentic six pressed side boxes, measured on stock n96/100/104. True modeled sheets and weld returns.
 group=bpy.data.collections.new('O10 | rebuilt spoil tub lower sill and pressed side stampings');co.children.link(group);vs=[];fs=[];ix=[]
 def faces(pts,ff,idx,cast=True):
  offset=len(vs);vs.extend((deform(np.array(pts)) if cast else np.asarray(pts)).tolist());fs.extend([tuple(offset+i for i in f) for f in ff]);ix.extend([idx]*len(ff) if isinstance(idx,int) else idx)
 def beam(a,b,r,t,idx,cast=True):
  a,b=np.array(a),np.array(b);k=b-a;k=k/np.linalg.norm(k);u=np.cross(k,[0,0,1]);u=u/np.linalg.norm(u) if np.linalg.norm(u)>.001 else np.array([0.,1.,0.]);v=np.cross(k,u);pts=[x+u*rx*r*.5+v*ry*t*.5 for x in [a,b] for rx,ry in [(-1,-1),(1,-1),(1,1),(-1,1)]];faces(pts,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],idx,cast)
 # Outer body surface sampled from exact 60-vertex original main welded tub, not from film coordinates or wheels.
 fa=[list(poly.vertices) for poly in shape.data.polygons];bvh=BVHTree.FromPolygons(raw_original.tolist(),fa)
 def sx(si,y,z):
  x=bvh.ray_cast(Vector((si*6.5,y,z)),Vector((-si,0,0)),12)[0];return abs(float(x[0])) if x is not None else float(np.interp(z,[3.70,5.85,8.2],[2.86,4.32,4.48]))
 for si in [-1,1]:
  # Keep actual front angle of the box and rear discharge bevel, mount below the large side stiffeners.
  for z0,sect,ht,ma in [(4.18,.23,.32,1),(4.48,.20,.15,2),(4.59,.13,.085,0)]:
   ys=np.linspace(1.95,12.05,9);ps=[(si*(sx(si,y,z0)+.075),y,z0) for y in ys]
   for a,b in zip(ps,ps[1:]):beam(a,b,sect,ht,ma)
  for y in np.linspace(.85,12.95,7):
   # Vertical hat profile, actual rib count traced from the near face. Ends share the real metal tub, not freestanding teeth.
   zlo,zhi=5.28,7.86
   ys=np.array([y-.042,y+.043]);zs=np.linspace(zlo,zhi,5)
   atx=[(si*(sx(si,y,z)+.082),y,z) for z in zs]
   for a,b in zip(atx,atx[1:]):beam(a,b,.16,.15,0)
  for y in np.linspace(1.9,12.16,6):
   zz=8.02;ys=y+.44
   beam((si*(sx(si,ys-.055,zz)+.055),ys-.055,zz),(si*(sx(si,ys+.055,zz)+.055),ys+.055,zz),.115,.080,4)
   yz=np.array([[-.78,.07],[-.58,.55],[.53,.55],[.76,.27],[.65,-.47],[.48,-.60],[-.60,-.58],[-.78,-.28]])
   rings=[]
   for fac,stand in [(1.,.115),(.86,.26),(.62,.055)]:
    ring=[]
    for dy,dz in yz:
     yy=y+dy*fac;zz=6.52+dz*fac*1.85;ring.append([si*(sx(si,yy,zz)+stand),yy,zz])
    rings+=ring
   ff=[];mi=[]
   for a0,typ in [(0,2),(8,0)]:
    for ii in range(8):ff.append((a0+ii,a0+(ii+1)%8,a0+(ii+1)%8+8,a0+ii+8));mi.append(typ)
   ff.append(tuple(range(16,24)));mi.append(1);faces(rings,ff,mi)
   for zd in [6.34,6.64]:
    y0=y-.34;y1=y+.36;beam((si*(sx(si,y0,zd)+.067),y0,zd),(si*(sx(si,y1,zd)+.067),y1,zd),.07,.072,2)
 # Two stock bumpers protrude beyond forward bogie; darkened sacrificial rubbing bar does not move true headlamp positions.
 for si in [-1,1]:
  a=(si*3.36,-12.19,3.23);b=(si*4.42,-13.44,3.15);c=(si*3.10,-13.61,3.20);beam(a,b,.38,.37,1,False);beam(b,c,.31,.36,1,False);beam((si*3.2,-13.49,3.40),(si*4.12,-13.43,3.38),.12,.12,2,False)
 lens=mat('O10 | small warm prismatic clearance reflector',(.65,.27,.065),.36,.28,.1);lp=next(z for z in lens.node_tree.nodes if z.type=='BSDF_PRINCIPLED');lp.inputs['Emission Color'].default_value=(1,.47,.16,1);lp.inputs['Emission Strength'].default_value=.85
 me=bpy.data.meshes.new('O10 | pressed hollow ore ribs and stiffener flanges');me.from_pydata(vs,[],fs);me.update();[me.materials.append(m) for m in [pan,weld,wear,rust,lens]];me.polygons.foreach_set('material_index',ix);ob=bpy.data.objects.new('O10 | wear-protected slag body riveted side pressings and bumper rubbars',me);group.objects.link(ob);ob.parent=h
 return dict(real_bed_vertices=len(v),separate_formed_panels=12,independent_rub_bars=2,fixed_param=par,formed_mesh_vertices=len(vs),observed_heldouts=j['heldout_n'])



