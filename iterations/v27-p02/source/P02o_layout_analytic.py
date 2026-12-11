from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
d=Path(__file__).parent
ss=(d/'P02m_engine_placement_study.py').read_text(encoding='utf-8-sig').split('lo=[-6000')[0]
exec(ss)
out=[]
for z in [125,155,185,205,220,230,240,250,260,270,285,302,325,350,380,425,475,520]:
 for scale in (.78,.90,1.):
  def fun(q):
   return err([q[0],q[1],z,q[2]],keys)
  sols=[least_squares(fun,a,bounds=([-4300,-6000,100],[2500,3200,4200]),loss='soft_l1',f_scale=5,max_nfev=135) for a in [(-1200,-500,900),(-850,-1350,1500)]]
  a=min(sols,key=lambda a:a.cost).x;p=[float(a[0]),float(a[1]),z,float(a[2]*scale)]
  er=np.linalg.norm(err(p,keys).reshape(-1,2),axis=1)
  out.append(dict(p=p,med=float(np.median(er)),p90=float(np.percentile(er,90)),label=f'{z}-{scale}'))
(d/'P02o_layout_analytic_candidates.json').write_text(json.dumps(out,indent=1))
