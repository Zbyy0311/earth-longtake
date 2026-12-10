import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
def install_r10_AB_world_join(scene,directory=None,target_file=None):
 d=Path(directory or Path(__file__).parent);src=Path(target_file or d.parent/'worker_early'/'haulAB_join_v10.npz');N=np.load(src);GX=N['x'];GY=N['y'];tar=N['target'];wt=N['weight'];O=np.array([62.82721,94.13189]);F=np.array([-.39642461,-.91806728]);L=np.array([.91806728,-.39642461]);T=np.array(json.loads((d/'raw_to_survey.json').read_text())['T'])
 def arr(ob):
  a=np.empty(len(ob.data.vertices)*3,'f');ob.data.vertices.foreach_get('co',a);return a.reshape(-1,3).astype('d')
 def world(ob,a):
  m=np.array(ob.matrix_world);return a@m[:3,:3].T+m[:3,3]
 def raw(p):return (p-T[:3,3])@T[:3,:3]
 def local(ob,w):
  m=np.linalg.inv(np.array(ob.matrix_world));return w@m[:3,:3].T+m[:3,3]
 def setr(o,ar):
  o.data=o.data.copy();o.data.vertices.foreach_set('co',np.ascontiguousarray(ar,dtype='f').ravel());o.data.update()
 def at(p):
  q=raw(p);s=(q[:,:2]-O)@F;l=(q[:,:2]-O)@L
  ix0=(p[:,0]-GX[0])/(GX[1]-GX[0]);iy0=(p[:,1]-GY[0])/(GY[1]-GY[0]);inside=(ix0>=0)&(iy0>=0)&(ix0<=len(GX)-1)&(iy0<=len(GY)-1)
  ix0=np.clip(ix0,0,len(GX)-1.00001);iy0=np.clip(iy0,0,len(GY)-1.00001);ix=ix0.astype(int);iy=iy0.astype(int);a=ix0-ix;b=iy0-iy
  def interp(A):return (1-a)*(1-b)*A[ix,iy]+a*(1-b)*A[ix+1,iy]+(1-a)*b*A[ix,iy+1]+a*b*A[ix+1,iy+1]
  def sm(x):x=np.clip(x,0,1);return x*x*(3-2*x)
  factor=np.minimum(interp(wt)*inside,sm((s-249)/17)*sm((-54-l)/10))
  return s,l,factor*(interp(tar)-p[:,2]),factor
 terrain=next(o for o in scene.objects if o.type=='MESH' and o.name.startswith('O | Continuous snowy haul lane'));rock=next(o for o in scene.objects if o.type=='MESH' and o.name.startswith('O | Embedded fracture chips'));assert not terrain.get('r10_AB_join_applied'),"already joined"
 u=arr(terrain);W=world(terrain,u);s,l,dz,wei=at(W);wa=W.copy();wa[:,2]+=dz
 terrain.data.calc_loop_triangles();tri=np.empty(len(terrain.data.loop_triangles)*3,'i');terrain.data.loop_triangles.foreach_get('vertices',tri);tri=tri.reshape(-1,3).tolist();bvh=BVHTree.FromPolygons(W.tolist(),tri,all_triangles=True);setr(terrain,local(terrain,wa));terrain['r10_AB_join_applied']=True
 # Fused stone mesh stores individual immutable 6-sided rocks as isolated 12-vertex connected components (6 base, 6 top).
 # Anchor each rigid stone on the old topographic surface and move by the identical WGS-Z delta; never stretch it.
 rr=arr(rock);ww=world(rock,rr);assert len(ww)%12==0
 center=ww.reshape(-1,12,3).mean(1);height=center.copy();_,_,_,inside=at(center)
 for i in np.where(inside>1e-5)[0]:
  z=bvh.ray_cast(Vector((float(center[i,0]),float(center[i,1]),330)),Vector((0,0,-1)),500)[0]
  if z is not None:height[i,2]=z.z
 _,_,rocksh,_=at(height);ww[:,2]+=np.repeat(rocksh,12);setr(rock,local(rock,ww));new_bvh=BVHTree.FromPolygons(wa.tolist(),tri,all_triangles=True)
 test={}
 for name,x,y in [('A',-153.86,-119.06),('static1',-152.8,-102.6),('static2',-158.4,-89.9)]:
  def cz(tree):
   pt=tree.ray_cast(Vector((x,y,330)),Vector((0,0,-1)),500)[0];return float(pt.z) if pt else None
  test[name]=[cz(bvh),cz(new_bvh)]
 core=(abs(l)<52)|(s<=249);report=dict(affected_vertices=int((abs(dz)>.00001).sum()),affected_rocks=int((abs(rocksh)>.00001).sum()),survey_z_range_delta=[float(dz.min()),float(dz.max())],maximum_protected_height_difference=float(np.abs(dz[core]).max()),world_xy_max_difference=float(abs(wa[:,:2]-W[:,:2]).max()),probes_oldnew=test,range='s>249; l<−54; all motion is in survey global Z; old shore bench is not a cutout')
 (d/'r10_AB_opening_install_QA.json').write_text(json.dumps(report,indent=1));return report

