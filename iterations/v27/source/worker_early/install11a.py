from pathlib import Path
D=Path(__file__).parent
def get(n):return (D/n).read_text(encoding='utf-8-sig')
def put(n,a):(D/n).write_text(a,encoding='utf8')
def rep(a,f,t):assert f in a,f;return a.replace(f,t)
b=get('build_v10.py').replace('traffic10.json','traffic11.json').replace('collections_v10','collections_v11a').replace('asset_report_v10','asset_report_v11a').replace("'qa_v10'","'qa_v11a'")
a=get('grade_access10.py')+"""
f11=np.load(D/'roadpatchFH11.npz');Fgrid=(f11['x'][0],f11['y'][0],f11['x'][1]-f11['x'][0],f11['y'][1]-f11['y'][0],f11['h'],f11['w'])
def addFH11(x,y,z):
 h,w=get10(Fgrid,x,y);return h if w>.021 else z
"""
put('grade_access11.py',a);b=rep(b,'grade_access10.py','grade_access11.py');b=rep(b,'return blend10(ABgrid,x,y,hh)','return addFH11(x,y,blend10(ABgrid,x,y,hh))');b=rep(b,"if EAR.d[i,j]>48 or","if get10(Fgrid,x+.75,y+.75)[1]>.05:continue\n  if EAR.d[i,j]>48 or")
b=rep(b,"exec(compile((D/'ground_qa10.py')","exec(compile((D/'FHgeo11.py').read_text(encoding='utf-8-sig'),'FHgeo11.py','exec'))\nexec(compile((D/'ground_qa11.py')");g=get('ground_qa10.py').replace("'E08 | Fused','E11 | Continuous'","'E08 | Fused','E08 | Measured parallel','E11 | Continuous'");put('ground_qa11.py',g)
b=rep(b,"for addon9 in ['skipgeom9.py','coal9.py','yardsteel10.py','shader10.py']:","for addon9 in ['skipgeom9.py','coal9.py','yardsteel10.py','hanging11_geom.py','shader11a.py']:")
b=rep(b,"exec(compile((D/'prefab10.py').read_text(encoding='utf-8-sig'),'prefab10.py','exec'))","exec(compile((D/'prefab10.py').read_text(encoding='utf-8-sig'),'prefab10.py','exec'))\nexec(compile((D/'secondary_livery11.py').read_text(encoding='utf-8-sig'),'secondary_livery11.py','exec'))")
sh=get('shader10.py').replace("'E08 | Fused multiview','E08 | Surveyed snow face'","'E08 | Fused multiview','E08 | Surveyed snow face','E08 | Measured parallel'");put('shader11a.py',sh);put('build_v11a.py',b)

