import json,bpy,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
d=Path(__file__).parent;s=bpy.context.scene;s.frame_set(1081);dg=bpy.context.evaluated_depsgraph_get()
W=np.asarray(s.objects['J2 QA | unified rear-chart datum'].matrix_world,dtype=float)
J=json.loads((d/'P02k_source_ground_comparison.json').read_text())
raw=J['E_farwalls_registered_from_roof_span.json']
A=np.array(raw['old']); w=A[:,[0,2]];y=A[:,1];base=np.array(raw['existing_ground_z'])
P=[]
for o in s.objects:
 if not o.name.startswith(('G27 | Mined rock + packed snow drainage','G27 | Actual terraced amphitheatre','G27 | Snowed outer ranges')):continue
 ev=o.evaluated_get(dg);M=ev.matrix_world;V=[M@v.co for v in ev.data.vertices]
 P.append(BVHTree.FromPolygons(V,[list(f.vertices) for f in ev.data.polygons]))
def world(x,y,z):return W[:3,:3]@np.array([x,y,z])+W[:3,3]
def H(x,y):
 z=[]
 for o in P:
  v,*_=o.ray_cast(Vector((x,y,1500)),Vector((0,0,-1)),3000)
  if v is not None:z.append(v.z)
 return max(z) if z else None
def local_y(q,train):
 dx=(w[train]-q)/[6.,2.1]; dd=(dx*dx).sum(1)
 mm=np.stack([np.ones(len(dx)),dx[:,0],dx[:,1]],axis=1);ww=(1+dd)**-2
 c=np.linalg.solve((mm.T*ww)@mm+np.diag([1e-8,0.23,.23]),(mm.T*ww)@y[train])
 return float(np.clip(c[0],y.min()-2,y.max()+2))
partition=np.floor((w-w.min(0))/[5,2]).astype(int);train=(partition[:,0]+3*partition[:,1])%5!=2
ve=[]
for z,yy in zip(w[~train],y[~train]):ve.append(abs(yy-local_y(z,train)))
allX=np.ones(len(y),dtype=bool)
xs=np.linspace(A[:,0].min()-8,A[:,0].max()+8,53); levels=np.linspace(0,1,34)
vertices=[];faces=[];mats=[]
def S(t):
 t=max(0,min(1,float(t)));return t*t*(3-2*t)
for x in xs:
 # Only trust rock observations nearby; limit extrapolation at either side.
 band=abs(A[:,0]-x)<8
 climb=np.percentile(A[band,2],96) if band.any() else np.percentile(A[:,2],90)
 yc=local_y([x,climb-2],allX);p=world(x,yc,climb);g=H(*p[:2]);g=float(np.median(base[np.argsort(np.linalg.norm(np.array(raw["mapped"])[:,:2]-p[:2],axis=1))[:5]])) if g is None else g
 zbase=(g-W[2,3])/W[2,2]-.85
 wing=S((x-xs[0])/8)*S((xs[-1]-x)/8);top=zbase+(climb+1.0-zbase)*wing
 for tt in levels:
  z=zbase+(top-zbase)*tt
  zcal=np.clip(z,A[:,2].min(),A[:,2].max())
  yy=local_y([x,zcal],allX)
  # Repeated narrow ledges with rounded edges; the fitted mid-wall anchors maintain priority.
  terrace=(.22*np.sin(2*np.pi*(z-A[:,2].min()+.24*np.sin(x*.31))/2.8)+.08*np.sin(2*np.pi*(z-A[:,2].min())/1.14+.5*np.sin(x*.7)))
  yy+=(1-tt)*1.4+(terrace*wing)
  if tt==0:
   q=world(x,yy,z);h=H(*q[:2]);z=(h-W[2,3])/W[2,2]-1.4 if h is not None else z
  vertices.append(list(world(x,yy,z)))
# Close the relief: slopes converge into sampled terrain along aft return rather than floating planes.
rows=len(levels);n=len(vertices); aft=[]
for k,x in enumerate(xs):
 a=np.asarray(vertices[k*rows+rows-1]);local=np.linalg.inv(W)@[*a,1.]
 back_y=local[1]-11.;p=world(x,back_y,local[2]);h=H(*p[:2]);p[2]=h-6 if h is not None else p[2]-35
 aft.append(len(vertices));vertices.append(list(p))
for i in range(len(xs)-1):
 for j in range(rows-1):
  a=i*rows+j;b=a+rows
  faces.append([a,b,b+1,a+1]);mats.append(1 if (j+int(2.4*np.sin(.63*i)+1.4*np.sin(.18*i)))%7 in (2,3,4) else 0)
 t=i*rows+rows-1;faces.append([t,t+rows,aft[i+1],aft[i]]);mats.append(1)
 f=i*rows;faces.append([f,aft[i],aft[i+1],f+rows]);mats.append(0)
faces += [[aft[0]]+list(range(rows)),[aft[-1]]+list(reversed(range(n-rows,n)))];mats.extend([0,0])
mesh=bpy.data.meshes.new('P02L QA | anchored far terraces, buried toe and rear slope');mesh.from_pydata(vertices,[],faces);mesh.update()
for name in ('Q27 | far exposed vertical rock','Q27 | far shelf snow'):mesh.materials.append(bpy.data.materials[name])
mesh.polygons.foreach_set('material_index',mats)
for ix in range(2):
 mm=mesh.materials[ix].copy();mesh.materials[ix]=mm
 mm.name='P02L2 QA | natural stratified far rock ' + str(ix)
 if not mm.use_nodes: mm.use_nodes=True
 tree=mm.node_tree
 bs=next((n for n in tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
 if bs is None:continue
 tc=tree.nodes.new('ShaderNodeTexCoord')
 ns=tree.nodes.new('ShaderNodeTexNoise');ns.inputs['Scale'].default_value=27.;ns.inputs['Detail'].default_value=4.5;ns.inputs['Roughness'].default_value=.72
 tree.links.new(tc.outputs['Generated'],ns.inputs['Vector'])
 r=tree.nodes.new('ShaderNodeValToRGB')
 r.color_ramp.elements[0].position=.24;r.color_ramp.elements[1].position=.78
 if ix==0:c1,c2=(.105,.151,.19),(.37,.448,.51)
 else:c1,c2=(.29,.38,.46),(.69,.73,.78)
 r.color_ramp.elements[0].color=(*c1,1);r.color_ramp.elements[1].color=(*c2,1)
 tree.links.new(ns.outputs['Fac'],r.inputs[0]);tree.links.new(r.outputs[0],bs.inputs['Base Color'])
 bu=tree.nodes.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.25;bu.inputs['Distance'].default_value=.085
 tree.links.new(ns.outputs['Fac'],bu.inputs['Height']);tree.links.new(bu.outputs[0],bs.inputs['Normal'])
ob=bpy.data.objects.new('P02L QA | far quarry wall, 85 source points and founded tie-in',mesh)
s.collection.objects.link(ob)
(d/'P02l2_farwall_evidence.json').write_text(json.dumps({'total_source_points':len(y),'heldout_count':int((~train).sum()),'heldout_y_p50_p90_old_chart':np.percentile(ve,[50,90]).tolist(),'vertices':len(vertices),'limitations':'Upper wall shape only is supported. Sides, toe, and return use physical connections, not independently surveyed source.'},indent=1))
s.frame_set(1);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02l2_farwall_natural_QA.blend'),relative_remap=False,compress=True)



