"""True low inversion over the terminal quarry. Height above the surveyed workings, never camera-attached. Air remains clear below the deck where the rail camera and transport traffic run."""
import numpy as np
from pathlib import Path
p=Path(__file__).parent;A=np.load(p/'V27_r20_cumulus_density.npz');ori=A['origin'];st=float(A['spacing']);rho=A['density'];shape=rho.shape
def rmp(a,b,V):
 t=np.clip((V-a)/(b-a),0,1);return t*t*(3-2*t)
for start in range(0,shape[0],8):
 sli=slice(start,min(shape[0],start+8));x,y,z=np.ogrid[sli,0:shape[1],0:shape[2]];x=x*st+ori[0];y=y*st+ori[1];z=z*st+ori[2]
 wind=np.sin((x+1350)*.019+(y-666)*.011)+.55*np.cos(y*.041-x*.009)+.26*np.cos((x+y)*.069)
 vapor=np.sin(x*.055+y*.022-z*.021)*.35+np.cos(y*.060+z*.047-x*.031)*.24+np.sin(z*.091-x*.017)*.21+.20*np.cos(x*.113-y*.083)
 # Stable elevated inversion between ground temperatures and the warm plume. Wind ripples and billows break the upper interface.
 bottom=245.+2.5*wind+2.2*np.sin(x*.011);thickness=31.+10.1*wind+6.8*np.sin(x*.012+y*.028);top=bottom+np.maximum(14.,thickness)+7.5*vapor
 v=rmp(bottom-4,bottom+9,z)*(1-rmp(top-9,top+7,z))
 # Deck rests over the 0.5–1km basin, never above the young early roadside nor on the moving camera.
 xy=np.exp(-.5*((x+1247)/335)**2-.5*((y-529)/185)**2);xy*=rmp(276,374,y)*(1-rmp(795,860,y))
 d=(.040+.014*vapor)*v*xy;rho[sli]+=d.astype('float32')
rho[rho<.000036]=0;np.savez_compressed(p/'V27_r20_grounded_density.npz',density=rho,origin=ori,spacing=st);print('peak',rho.max(),'mass',rho.sum(),'occupied',np.count_nonzero(rho))
