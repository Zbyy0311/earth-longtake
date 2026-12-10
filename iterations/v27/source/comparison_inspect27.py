import cv2,os,sys,importlib.util,numpy as np
from pathlib import Path
w=Path(os.environ['TEMP'])/'MM_V27'
s=importlib.util.spec_from_file_location('film',r'E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1\04_composite_v3p2_compare.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
folder=w/sys.argv[1]; frames=[int(j) for j in sys.argv[2:]]
def side(n):
 a,k=m.load_plate_at_t(n/24)
 assert n==k,(n,k)
 b=cv2.imread(str(folder/f'{n:04}.jpg'))
 assert b is not None,n
 d=np.zeros((152,700,3),dtype=np.uint8)
 d[15:,:350]=cv2.resize(a,(350,137));d[15:,350:]=cv2.resize(b,(350,137))
 cv2.putText(d,f'{n/24:.3f} s | film F{n}',(5,11),0,.37,(235,235,235),1)
 cv2.putText(d,'integrated local QA / no atmospherics',(355,11),0,.37,(235,235,235),1)
 return d
for start in range(0,len(frames),5):
 cv2.imwrite(str(w/f'{folder.name}_{start//5}.jpg'),np.vstack([side(n) for n in frames[start:start+5]]))
