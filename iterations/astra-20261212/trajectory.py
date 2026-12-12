import numpy as np,json,glob
from scipy.interpolate import CubicSpline,PchipInterpolator
from scipy.spatial.transform import Rotation,RotationSpline
from scipy.ndimage import gaussian_filter1d
d=json.load(open(glob.glob('../v27-review/p02/earth*/iterations/v27-p02/source/*locked*')[0]))
f=np.array(list(map(int,d)));a=np.array([v[0] for v in d.values()])
t=np.arange(3241)/60
orig=CubicSpline((f-1)/60,a[:,:3,3])(t)
r=RotationSpline((f-1)/60,Rotation.from_matrix(a[:,:3,:3]))(t).as_matrix()
p=orig.copy()
def smooth(t):return np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
# opening camera lowered to axle sightline. Match inherited pose before gantries.
k=np.array([[0,1.25,-1.5,-1.55],[.5,.6,-.9,-1.25],[1,.1,-.4,-1.13],[1.75,0,0,-.91],[2.6,0,0,-.65],[3.5,0,0,-.2],[4.4,0,0,0],[6,0,0,0]])
p+=CubicSpline(k[:,0],k[:,1:],bc_type='clamped')(t.clip(0,6))
e=Rotation.from_matrix(r).as_euler('ZXZ',degrees=True)
k=np.array([[0,-1.5,74,0],[.6,4,83,.5],[1,5,88,1],[1.75,3.9,88,1.5],[2.6,0,84,2],[3,0,81,2],[4,0,65,3.5],[4.5,0,62,4],[5.5,0,54,2]])
j=CubicSpline(k[:,0],k[:,1:])(t.clip(0,5.5))
e[:,0]+=j[:,0];w=smooth((5.5-t)/2)[:,None];e[:,1:]=e[:,1:]*(1-w)+w*j[:,1:]
e[:180,0]+=(gaussian_filter1d(e[:,0],12)[:180]-e[:180,0])*smooth(t[:180]*2)*smooth((3-t[:180])*2)
r=Rotation.from_euler('ZXZ',e,degrees=True).as_matrix()
# continuous survey stations, independent of terrain vertex map
sections=[
[[7,-111,-72,91],[7.5,-140,-69,88],[8,-174,-64,84],[8.5,-213,-54,87],[9,-257,-41,91],[9.5,-301,-24,101],[10,-347,-7,105],[10.5,-390,9,105]],
[[11,-437,25,105],[11.5,-489,48,112],[12,-548,76,120],[12.5,-606,99,125],[13,-661,129,127],[13.5,-710,151,128],[14,-749,168,129],[14.5,-775,178,135],[15,-796,184,140]],
[[15.5,-813,187,142],[16,-828,189,144],[16.5,-847,191,147],[17,-870,193,146],[17.5,-893,200,141],[18,-920,208,131],[18.5,-948,215,121],[19,-973,221,111],[19.5,-995,226,105]],
[[20,-1016,231,102],[21,-1046,238,103],[22,-1074,244,105],[23,-1108,252,110],[24,-1143,260,116],[25,-1181,269,125],[25.25,-1193,272,131]],
[[25.5,-1270,270,340],[26,-2320,240,3110],[26.5,-3460,225,5650],[27,-4100,210,7940],[28,-4710,200,12450],[29,-3120,170,18300],[30,-650,160,24200]],
]
# orbit station at fixed world position, fit final passage using native station model landmarks
station=np.array([-175000,9800,350000.])
# Truss pass in station coordinates, cubic route through clearances, then arc around rim
orbit=np.array([[43,4300,510,-8600],[43.5,1150,685,-2150],[43.75,533,702,-922],[44,322,681,-514],
 [44.25,199,597,-348],[44.5,121,530,-247],[45,18,434,-114],[45.5,-99,339,40],[46,-212,253,192],[46.5,-334,163,354],[47,-479,29,530],[47.5,-641,-92,733],[47.75,-728,-107,858],[48,-814,-9,1025],[48.5,-1000,520,1510],[49,-1210,1120,1950],[50,-1850,1870,2690],[51,-2200,2300,3100],[52.5,-2470,2670,3510],[54,-2700,2910,3830]])
upper=np.array([[31,-2500,150,31200],[32,-8700,150,39000],[33,-18500,300,51400],[34,-31800,580,71600],[35,-46100,1000,97200],[36,-60800,1500,126300],[37,-76000,2100,157000],[38,-91800,2700,189000],[39,-108000,3700,221800],[40,-124500,4900,255000],[41,-141000,6400,288000],[42,-157000,8200,319000],[43,-170700,10310,341400]])
k=np.vstack([np.array(sum(sections[:5],[])),upper,orbit[1:]+np.r_[0,station]])
b=CubicSpline(k[:,0],k[:,1:])(t.clip(7,54))
idx=(t>=25.25)&(t<=26)
b[idx]=PchipInterpolator(k[:,0],k[:,1:])(t[idx])
w=smooth((t-7.5)/1.4)[:,None];p=p*(1-w)+w*b
for l,h,s in [(24.4,26.5,5),(42,43.6,5)]:
 w=(smooth((t-l)*4)*smooth((h-t)*4))[:,None];p+=w*(gaussian_filter1d(p,s,axis=0)-p)
# ease angular velocity across the bridge
rt=Rotation.from_matrix(r);rt0=rt[840];dr=(rt0.inv()*rt).as_rotvec();w=np.exp(-((t-14)/.23)**2);r=(rt0*Rotation.from_rotvec(dr*(1-.26*w[:,None]))).as_matrix()
print("peak dps",np.degrees((Rotation.from_matrix(r[:-1]).inv()*Rotation.from_matrix(r[1:])).magnitude()).max()*60)
q=Rotation.from_matrix(r).as_quat()[:,[3,0,1,2]]
q*=np.r_[1,np.cumprod(np.sign((q[1:]*q[:-1]).sum(1)) )][:,None]
np.savez('track.npz',p=p,q=q,station=station)
for i in range(0,3240,120):
 v=np.linalg.norm(np.diff(p[i:i+121],axis=0),axis=1)*60;print(i//60,np.percentile(v,[0,50,100]).round(1))
