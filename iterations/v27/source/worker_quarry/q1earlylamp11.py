# Independent very early lamp: original n226 (864.5,80.5), n227(775.1,94.6), n228(715.5,103.5); nonlinear resection XYZ below has 0.4px median, 0.8px maximum residual.
# This compact rear electrical compartment is the first entering object at viewer right. It is a separate component, even though its distant projection n243 coincides with a different cab light.
s.frame_set(568,subframe=.5);bpy.context.view_layer.update();MV=swA.matrix_world.inverted_safe();fw=lambda v:MV@Vector(tuple(v));lx,ly,lz=(-295.80,-48.68,93.96);p0=np.array([lx,ly,lz])
outline=[(0,0,0),(-.8,-.35,1.05),(-6.3,-2.1,4.35),(-14.5,-3.0,4.25),(-17.1,-6.2,1.4),(-16.9,-7.5,-5.2),(-10.8,-5.7,-4.7),(-3.0,-2.65,-2.5),(-1.05,-.67,-1.15)]
shell0=[p0+np.array(v) for v in outline];ext=np.array([2.45,-4.6,-.24]);shell1=[v+ext for v in shell0];N=len(shell0);put([fw(v) for v in shell0+shell1],[tuple(range(N-1,-1,-1)),tuple(range(N,2*N))]+[(i,(i+1)%N,(i+1)%N+N,i+N) for i in range(N)],[0,0]+[(2 if i in (0,1,3) else 0) for i in range(N)])
for i in [0,1,3,4,5,7]:bar(fw(shell0[i]),fw(shell0[(i+1)%N]),.11,.16,2)
for i in [.15,.37,.62,.83]:
 a0=shell0[2]*(1-i)+shell0[3]*i;b0=shell0[6]*(1-i)+shell0[5]*i;bar(fw(a0),fw(b0),.11,.19,2)
# Real flange ties into the near-side flank of the machine room instead of floating.
for a,b in [((-309.3,-52,93.1),(-316,-46,90.8)),((-309,-52,97),(-316,-46.6,96)),((-313,-55,90.2),(-321,-49,84.2))]:bar(fw(a),fw(b),1.1,1.4,0)
ps=pack('G27R11 | First-pass original n226 right electrical nacelle and its welded frame',swA,machines,coat)
em=plain('Q27R11 | Water-vapour yellow industrial floodlamp',rgb_lin((246,205,109)),.20,.30);bs=em.node_tree.nodes.get('Principled BSDF');bs.inputs['Emission Color'].default_value=(*rgb_lin((255,207,103)),1.);bs.inputs['Emission Strength'].default_value=2.35
nv=np.array([-.18,.79,.30]);nv/=np.linalg.norm(nv);cyl(fw(p0-nv*.29),fw(p0+nv*.045),.32,0,20);cyl(fw(p0+nv*.046),fw(p0+nv*.099),.185,1,24)
pL=pack('G27R11 | Precisely resected first starboard lamp at n226 exposure edge',swA,machines,[coat[0],em])
# early rear triangular pulley threshold. Only near end is altered. Independent rows 0–10m: authentic measured Z≤85.7 on camera side,≤89.8 on the far side. >11.6m genuine high pulley/ties at Z94.5 persist.
# Transform original rear truss vertices (at n243 rigid fitted pose) into true world position; limit change to upper chord. No view-dependent modifier.
s.frame_set(608,subframe=.5);bpy.context.view_layer.update();U=np.array(rack.matrix_world);V=np.array([v.co[:] for v in rack.data.vertices]);WW=V@U[:3,:3].T+U[:3,3];T0=(WW[:,:2]-np.array([-310.,-21.]))@np.array([.432,.902]);F0=(WW[:,:2]-np.array([-310.,-21.]))@np.array([-.902,.432]);xv=lambda v:np.clip(v,0,1);w0=xv((14.1-T0)/5.3)*xv((T0+4)/5);x0=xv((WW[:,2]-83.6)/5.45);drop=w0*x0*(2.57+xv((-F0+2)/5)*2.12);WW[:,2]-=drop;UU=np.linalg.inv(U);V=WW@UU[:3,:3].T+UU[:3,3];rack.data.vertices.foreach_set('co',np.ascontiguousarray(V,'f4').ravel());rack.data.update()
