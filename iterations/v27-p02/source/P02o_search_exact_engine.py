import bpy,math,json,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from collections import Counter
d=Path(__file__).parent;s=bpy.context.scene;g=bpy.context.evaluated_depsgraph_get()
C=bpy.data.collections['P02M TEST | upright engine in transformed terminal chart'];root=s.objects['Neon_Engine_WorldAnchor'];orig=root.matrix_world.inverted()
W=np.array(s.objects['J2 QA | unified rear-chart datum'].matrix_world);I=np.linalg.inv(W);Q=W[:3,:3]/10
bv={}
for compact in (False,True):
 vs=[];faces=[]
 for o in C.all_objects:
  if o.hide_render or o.type!='MESH':continue
  if compact and any(t in o.name for t in ('MacroShell','OuterButtresses','OuterArmorBay')):continue
  e=o.evaluated_get(g);m=orig@e.matrix_world
  l=len(vs);vs.extend(m@v.co for v in e.data.vertices);faces.extend(tuple(l+i for i in f.vertices) for f in e.data.polygons)
 bv[compact]=BVHTree.FromPolygons(vs,faces)
raw=json.loads((d/'P02o_base_occlusion.json').read_text())
ns=np.array([r[0] for r in raw]);origins=np.array([r[1] for r in raw])@I[:3,:3].T+I[:3,3];direct=np.array([r[2] for r in raw])@I[:3,:3].T;dist=np.array([r[3] for r in raw])
F=json.loads((d/'P02m_locked_full_camera.json').read_text());pos=np.array([np.array(x[0])[:3,3] for x in F.values()])@I[:3,:3].T+I[:3,3]
candidates=json.loads((d/'P02o_layout_analytic_candidates.json').read_text())
out=[]
for row in candidates:
 a,b,z,r=row['p']
 for compact in (False,True):
  for flat in (.58,.88,1.0):
   sc=r/7070.;scale=np.array([sc,sc,sc*flat]);loc=np.array([a,b,z-3415*scale[2]])
   T=bv[compact];p=(pos-loc)/scale
   h=0;near=900000.
   for x,y in zip(p[:-1],p[1:]):
    if np.min([max(abs(x[0]),abs(x[1])),max(abs(y[0]),abs(y[1]))])>9800:continue
    u=Vector(y-x);F=u.length
    if F>.00001:
     A=Vector(x);H,*_=T.ray_cast(A,u/F,F)
     if H is not None:h+=1
     _,_,_,m=T.find_nearest(A,300)
     if m is not None:near=min(near,m)
   if h:continue
   rr=(origins-loc)/scale;uu=direct/scale;Lu=np.linalg.norm(uu,axis=1);uu/=Lu[:,None]; LL=dist*Lu
   cnt=Counter()
   for k,(x,u,l) in enumerate(zip(rr,uu,LL)):
    H,*_=T.ray_cast(Vector(x),Vector(u),float(l))
    if H is not None:cnt[int(ns[k])]+=1
   old=sum(v for n,v in cnt.items() if n<618); newest=sum(cnt.get(n,0) for n in (636,648,664,688));score=old*2.5+row['p90']*1.5+max(0,100-newest)*1.25+(.9 if compact else 0)
   out.append(dict(row,compact=compact,flat=flat,clearance_local=near,pre=old,score=score,hits=cnt,scale=scale.tolist(),loc=loc.tolist()))
out.sort(key=lambda r:r['score'])
(d/'P02o_search_exact_engine.json').write_text(json.dumps(out,indent=1))
print('PASSED-COLLISION COARSE SCREEN',len(out))
for a in out[:18]:print(a['label'],a['compact'],a['flat'],'pre',a['pre'],'p90',round(a['p90'],1),'timing',[(i,a['hits'][i]) for i in a['hits'] if i>=618], 'clear',round(a['clearance_local'],2))
