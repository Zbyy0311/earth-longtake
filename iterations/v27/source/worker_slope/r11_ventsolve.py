from track import *
from r10_centerline import uvh
p=[(410.4,99),(409.7,106),(409.9,115),(407.9,122),(407.4,130),(631.3,115),(632.0,123),(631.0,134),(629.8,141),(627.5,150)];Q=track(468,p,20);out={}
for k,q in enumerate(Q):
 if q:
  pt=np.array(q['xyz']);q['Y_u_relative']=uvh(pt[None,:])[0].tolist();out[k]=q;print(k,np.round(pt,2),np.round(q['Y_u_relative'],2),q['n'],q['med'])
 else:print(k,'-')
(ROOT/'R11_native_vent_ladder_3d_initial.json').write_text(json.dumps(out,indent=2))
