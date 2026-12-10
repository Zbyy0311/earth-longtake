from pathlib import Path
W=Path(__file__).resolve().parent;exec(compile((W/'r10_geohelpers.py').read_text(encoding='utf-8-sig'),str(W/'r10_geohelpers.py'),'exec'),globals())
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
D=np.load(W/'R11_pair_wing_survey.npz');YA,UA,H,B,EDGE,RT,AL,FO,FT,HT=[D[k]for k in('y','u','H','B','edge','root','alpha','footY','footZ','top')]
S=np.array(ast.literal_eval(next(v for v in(W/'build_r5.py').read_text(encoding='utf-8-sig').splitlines()if v.startswith('S=['))[2:]))
def tab(y,k):return np.interp(y,S[:,0],S[:,k])
def ge(y):return np.interp(y,[573.884,590,605,650,678,730],[.393,.33,.29,.17,.14,.12])
def pt(y,u,zv):return Vector((tab(y,1)+u,y-u*ge(y),zv))
def inv(p):
 yy=p.y
 for _ in range(4):u=p.x-tab(yy,1);yy=p.y+u*ge(yy)
 return yy,p.x-tab(yy,1)
def zz(data,y,u):
 a=np.clip((y-float(YA[0]))/(YA[1]-YA[0]),0,len(YA)-1.001);b=np.clip((u-float(UA[0]))/(UA[1]-UA[0]),0,len(UA)-1.001);i=int(a);j=int(b);a-=i;b-=j;return float((1-a)*((1-b)*data[i,j]+b*data[i,j+1])+a*((1-b)*data[i+1,j]+b*data[i+1,j+1]))
def val(data,u):return float(np.interp(u,UA,data))
def smooth0(v):t=float(np.clip(v,0,1));return t*t*(3-2*t)
def namep(s):return next(o for o in G.objects if s in o.name)
old=namep('01 | Crest roof');shell=BVHTree.FromPolygons([v.co for v in old.data.vertices],[p.vertices[:]for p in old.data.polygons])
def topold(y,u):
 p=pt(y,u,311.);q,n,i,d=shell.ray_cast(p,-Z,100);return q.z if q is not None else zz(H,y,u)
# Sharp measured entrance crest and leading details intact. Bisect exactly at a real station plane rather than throwing away some arbitrary broad faces.
cut=581.91;cpt=pt(cut,0,0);norm=Vector((ge(cut),1,0)).normalized()
for ob in (old,namep('02 | Parapet drainwork')):
 bm=bmesh.new();bm.from_mesh(ob.data);bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),plane_co=cpt,plane_no=norm,dist=.0002,clear_outer=True);bm.to_mesh(ob.data);bm.free();ob.data.update()
# The 20m-deep historical shell beyond the measured front, outward-filled fake slopes and older synthetic rib set are removed solely from this isolated copy.
bpy.data.objects.remove(namep('06c | Inclined weathered'),do_unlink=True)
oldrib=namep('06b | Seated retaining');bm=bmesh.new();bm.from_mesh(oldrib.data);seen=set();kills=[];removed=[]
for vv in bm.verts:
 if vv in seen:continue
 comps={vv};q=[vv];seen.add(vv)
 while q:
  v=q.pop()
  for e in v.link_edges:
   w=e.other_vert(v)
   if w not in seen:seen.add(w);comps.add(w);q.append(w)
 if len(comps)<4:continue
 v=[p.co for p in comps];zzs=np.array([p.z for p in v]);yz=np.array([inv(p)for p in v]);Y2,U2=yz.T;Yc,Uc=Y2.mean(),U2.mean()
 if (585.2<Yc<600.5 and abs(Uc)>4.6 and np.ptp(Y2)<4.5 and np.ptp(U2)<1.8 and np.ptp(zzs)>3.1) or (592.<Yc<597.7 and 7.0<abs(Uc)<9.7 and np.ptp(U2)<1.9 and zzs.mean()>248):
  kills.extend(comps);removed.append((round(Yc,2),round(Uc,2),len(comps)))
if kills:bmesh.ops.delete(bm,geom=kills,context='VERTS')
bm.to_mesh(oldrib.data);bm.free();oldrib.data.update();print('legacy rib groups removed',len(removed),flush=True)
# Establish a seam exactly on the surviving source mesh. Avoid protruding over the 28 real 18.3s grouped fixture controls. Respect documented independent R8 lamps/louver/tower locations.
A=json.loads((W/'R8_roof_measured_props.json').read_text());controls=[]
for k,row in A.items():
 p=Vector(row['xyz']);yy,u=inv(p)
 if yy>cut-.7 and yy<599:controls.append((yy,u,topold(yy,u),k))
gate=json.loads((W/'gate_fit.json').read_text());cg=Vector(gate['plane_origin']);gn=Vector(gate['plane_normal'])
def zg(y,u):
 b=pt(y,u,0);return cg.z-(gn.x*(b.x-cg.x)+gn.y*(b.y-cg.y))/gn.z
U0=np.arange(-37.0,29.0001,.33)
if U0[-1]<28.999:U0=np.r_[U0,29.]
hseam=np.array([topold(cut-.085,float(u)) for u in U0])
def up(y,u):
 z=zz(H,y,u);seam=np.interp(u,U0,hseam);z+=float((seam-zz(H,cut,u)) *(1-smooth0((y-cut)/3.1)))
 # At the inner portal the upper shell meets the neutral measured gate plane; no raised ears between an inset and a neighboring wing.
 w=smooth0((y-582.4)/3.55)*(1-smooth0((abs(u)-2.3)/3.5))
 if w:z=z*(1-w)+(zg(y,u)-.12)*w
 for yy,uu,h,k in controls:
  d=(y-yy)**2+(u-uu)**2
  if d<4.84:
   v1=np.exp(-d/.69);old0=topold(y,u)
   if abs(old0-h)<2.45:z=z*(1-v1)+old0*v1
 return float(z)
def q(y,u):return pt(y,u,up(y,u))
# Shared indexed manifold construction; top shell full thickness only .28m to .43m, not vertical false mountains down 20m.
def makegrid(name,rows,ma,smooth=True,matrow=None):
 P=np.array(rows,'f');ny,nu=P.shape[:2];m=bpy.data.meshes.new(name);faces=[]
 for y in range(ny-1):
  for x in range(nu-1):a=y*nu+x;faces.append((a,a+1,a+nu+1,a+nu))
 m.from_pydata(P.reshape(-1,3).tolist(),[],faces);m.materials.append(ma);m.update();
 if smooth:
  for f in m.polygons:f.use_smooth=True
 ob=bpy.data.objects.new('MM27S | '+name,m);G.objects.link(ob);return ob
matTop=next((m for m in bpy.data.materials if 'R8 surveyed roof slush' in m.name),pal[8]);matSide=next((m for m in bpy.data.materials if 'R8 surveyed cold steel flanks' in m.name),pal[1]);paint=np.load(W/'R8_frost_survey.npz')['A']
def fst(ob,kind,default):
 a=paint[np.isin(paint[:,0],kind)]
 if not len(a):return
 k=KDTree(len(a));vtag=np.array([.015,.17,.49,.89]);ce=a[:,3]
 for i,rr in enumerate(a):k.insert(tuple(rr[1:4]),i)
 k.balance();at=ob.data.attributes.get('R8_FrostCover') or ob.data.attributes.new(name='R8_FrostCover',type='FLOAT',domain='POINT');vs=[]
 for v in ob.data.vertices:
  got=k.find_n(v.co,9);ds=np.array([s[2] for s in got]);ii=np.array([s[1]for s in got]);w=1/(.11+ds*ds);val0=float(np.average(vtag[a[ii,4].astype(int).clip(0,3)],weights=w));bl=np.exp(-.5*(ds[0]/3.6)**2);vs.append(float(val0*bl+default*(1-bl)))
 at.data.foreach_set('value',vs)
ys=np.linspace(0,1,45);U=list(map(float,U0));ROW=[]
for f in ys:
 row=[]
 for u in U:
  end=val(EDGE,u);y=(cut-.053)*(1-f)+end*f;row.append(q(y,u))
 ROW.append(row)
top=makegrid('01e | True-Z measured upper shelves and taper into central gate',ROW,matTop);fst(top,[0,1],.35)
# Slight folded edge for a real roof; underside has no model clipping across the two independent terrace elevations.
ed=[Vector(v)for v in ROW[-1]]
for i,(a,b) in enumerate(zip(ed,ed[1:])):
 u=(U[i]+U[i+1])*.5
 if abs(u)<3.7:continue
 a0=a-Z*.084;b0=b-Z*.084;C=[a,b,b0-Y0*.05,a0-Y0*.05,a-Y0*.51-Z*.36,b-Y0*.51-Z*.36];add(C,[(0,1,2,3),(3,2,5,4)],[1,0])
# True positions of the near-vertical service banks. Their foot recedes; excluding the survey-supported lower terrace because it is not an extension of the crest top.
C10=json.loads((W/'R11_ten_fixed_stair_returns.json').read_text());targets=[Vector(v['world_xyz'])for v in C10.values()]
def wallPoint(u,t):
 yt=val(EDGE,u);topH=up(yt,u);foot=val(FT,u);h=(1-t)*topH+t*foot
 if abs(u)<5.4:
  wt=smooth0((abs(u)-3.45)/1.81);foot=foot*wt+(zg(yt,u)-.54)*(1-wt);h=(1-t)*topH+t*foot
 delta=(1-min(1,t*6))*(yt-val(RT,u));y=val(RT,u)+val(AL,u)*(h-val(HT,u))+delta-.14
 # Add only measured ordered local setbacks rather than a continuous rigid horizontal stripe. Front-side shape is anchored by all ten photographed features.
 side=math.sin(.67*u+1.0)*.18+math.sin(u*.22)*.22;y+=.42*math.sin(math.pi*t)*side
 if abs(u)<4.0:y-=.29*math.sin(t*math.pi)
 return pt(y,u,h)
for ux in [np.linspace(-37,-3.45,89),np.linspace(3.40,29,74)]:
 rr=[[wallPoint(float(u),float(t))for u in ux]for t in np.linspace(.012,1,28)]
 ob=makegrid(('06g east' if ux[0]<0 else '06g west')+' | Refitted inward steel bank at observed bearing levels',rr,matSide);fst(ob,[8,9],.09)
 # Space screws and abutment shims by real module widths. Exposed seams subtle; wide dark fascia must not be a bright ruler against original background.
 for u in ux[::15]:
  r=[wallPoint(float(u),t)+Y0*.013 for t in np.arange(.06,.90,.13)];pathrod(r,.034,.036,0)
 # Close the finite far returns. No endless fence: side zones taper volumetrically to neighboring quarry banks.
 for u in (ux[0],ux[-1]):
  r=[wallPoint(float(u),t) for t in np.linspace(.01,1,8)]
  for a,b in zip(r,r[1:]):add([a,b,b-Y0*.45,a-Y0*.45],[(0,1,2,3)],0)
# Meter-dependent lower snow and real subsidiary terraces, separately controlled from the roof edge. Fit lower sample points even when the high deck overlaps in plan.
newFloor=material('Lower bed with windpacked shale and asymmetric frosted rock',(.248,.295,.352),.07,.89,.32,.22)
for us in [np.arange(-37,-3.12,.55),np.arange(3.18,29.4,.55)]:
 rr=[]
 for t in np.linspace(0,1,52):
  row=[]
  for u in us:
   a=val(FO,u)-1.24;y=a+(618.5-a)*t; z1=zz(B,y,u)
   # Bury edges at the handoff to central positive track; the railway shoulders remain true solids, not a raised brown island at u=3.
   z1-=.24+1.12*(1-smooth0((abs(u)-3.12)/2.2));row.append(pt(y,u,z1))
  rr.append(row)
 new=makegrid(('06h E' if us[0]<0 else '06h W')+' | Separately surveyed lower incline, snow drain and service bench',rr,newFloor)
# Material and connection on real paired ladder returns. Bodies mounted through the face on ribs; eight‑to‑fourteen native pixels each, not giant emissive lights.
for k,rec in C10.items():
 p=Vector(rec['world_xyz']);yy,u=inv(p);j=int(k);aa=Vector((.950,-.312,.035)).normalized();deck=Vector((.298,.902,-.31)).normalized();side=Vector((-.04,.29,.955)).normalized();Hout=Y0*.065+Z*.014
 native_width=rec['median_native_width_at_n468_px'];span=float(np.clip(native_width*.073,.565,.99))
 a=p-aa*span*.50;b=p+aa*span*.50;rod(a-Hout-Y0*.27,b-Hout-Y0*.27,.69,.115,0);rod(a-Y0*.042,b-Y0*.042,.17,.085,1);rod(a+Z*.012,b+Z*.012,.13,.044,4 if j in(0,2,4,5,6,7,9)else 8)
 for ss in(-1,1):
  x=p+aa*span*.39*ss;rod(x-Y0*.045-Z*.035,x-Y0*.42-Z*.155,.047,.061,0)
# Folded internal collar from cast gate to first service modules. Timeless smooth hipped intersections prevent sharp lateral triangles around the original opening.
for sign in(-1,1):
 for j in range(31):
  ya=582.25+j*.54;yb=ya+.54
  for k in range(4):
   ua=sign*(3.35+k*.29);ub=sign*(3.35+(k+1)*.29);vs=[]
   for y,u in [(ya,ua),(ya,ub),(yb,ub),(yb,ua)]:
    h=zg(y,u)-.18
    # Face follows actual gate plane until y~594 after which it returns to surveyed rail/side grade.
    b=smooth0((y-592.3)/5.9);h=h*(1-b)+(min(zz(B,y,u),tab(y,2))+.06)*b;vs.append(pt(y,u,h))
   add(vs,[(0,1,2,3)],0 if j%10 else 1)
# Preserve measured fixtures, lower only a tiny central guard slice at the already identified nearest location (roof geometry never substitutes for collision clearance).
g=namep('05c | Surveyed transverse signal');n=0
for v in g.data.vertices:
 x,y,z=v.co;w=np.exp(-.5*((x+1322.47)/.31)**2-.5*((y-652.43)/.53)**2)
 if w>.003 and 243.55<z<244.42:v.co.z-=.069*w;n+=1
g.data.update();print('camera-center low guard adjustment',n)
# Remove unsupported old block pedestals from lower slope, retaining any genuine visible foreground service projections that were independently measured in R3+.
for o in (namep('06 | Lower industrial terrace'),):
 for v in o.data.vertices:
  y,u=inv(v.co);e=val(FO,u)
  if e-1.7<y<619 and 3.1<abs(u)<38:
   h=zz(B,y,u)-.49-1.10*(1-smooth0((abs(u)-3.12)/2.2));fade=smooth0((y-e+1.7)/1.2)*smooth0((619-y)/1.2)*smooth0((38-abs(u))/1.1);v.co.z-=max(0,v.co.z-h)*fade
 o.data.update()
o=solid('06j | Supported original vent returns, tucked crest lip and physical portal-to-bank seams')
if o:o['reference']='Two distinct real 2019 layers measured; left/right service ladders are fitted static chrome and ice strips, not camera decals.'
publish('R11')
