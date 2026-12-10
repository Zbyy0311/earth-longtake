# Appended between completed ground and foreground steel in a worker-only file.
# Positive Y extension continues the observed 11-second apron past Y=106.6m (previous clip).
base_ob=next(o for o in C2.objects if o.name.startswith('E11 | Continuous'));oldmesh=base_ob.data;ring={}
for vert in oldmesh.vertices:
 x,y,z=vert.co
 if y>106.55 and y<107.0:ring[round(x,2)]=float(z)
OX=sorted(ring)
assert len(OX)>80,(len(OX),max(v.co.y for v in oldmesh.vertices))
stepB=1.92;EYS=[106.60+stepB*j for j in range(0,58)]
g=Geo();vv=[];ff=[];mm=[]
for x in OX:
 for jj,y in enumerate(EYS):
  q=PIT.at(x,y);blend=ease((y-106.60)/9.0);ap=pH(x,y);z=gradeY10(x,y,(1-blend)*ring[x]+blend*ap)
  if y>150:z+=.009*(y-150)+.38*nn(x,y,.045)
  vv.append((x,y,z))
for i in range(len(OX)-1):
 for j in range(len(EYS)-1):
  ix=i*len(EYS)+j;ff.append((ix,ix+len(EYS),ix+len(EYS)+1,ix+1));x,y=OX[i],EYS[j];mm.append(snowids[round(15*clip1(.79-.53*sm(PIT,x,y,'dark')+.10*nn(x,y,.17)))])
g.raw(vv,ff,mm);edge=g.obj('E11 | Upper apron continuation beyond the original clipped left boundary',C2)
for p in edge.data.polygons:p.use_smooth=True
# Use final evaluated geometry rather than interpolation alone when placing trestle feet / carriers.
from mathutils.bvhtree import BVHTree
bpy.context.view_layer.update();DG=bpy.context.evaluated_depsgraph_get();SURF_OB=[o for col_ in (C1,C2) for o in col_.objects if o.name.startswith(('E08 | Fused','E08 | Measured parallel','E11 | Continuous','E11 | Upper apron'))]
trees=[]
for O in SURF_OB:trees.append(BVHTree.FromObject(O,DG))
def physicalH(x,y,fb):
 hit=[q.z for tr in trees if (q:=tr.ray_cast(V((x,y,350)),V((0,0,-1)),690)[0]) is not None]
 return max(hit) if hit else fb(x,y)
pH_math=pH
def pH(x,y):return physicalH(x,y,pH_math)

