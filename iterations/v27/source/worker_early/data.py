from pathlib import Path
import os,importlib.util,sys,json,cv2,numpy as np
T=Path(__file__).resolve().parent.parent
W=Path(__file__).resolve().parent
exec((T/'solve_slope27.py').read_text().split('controls={')[0])
W=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('filmplate',Path(r'E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1')/'04_composite_v3p2_compare.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def im(n):
 a,j=m.load_plate_at_t(n/24);assert j==n,(n,j);return a
def uv(n,x):
 c,r0,M=ray(n,460,180);d=(x-c)@M;return np.c_[460+549.437*d[:,0]/-d[:,2],180-549.437*d[:,1]/-d[:,2]],-d[:,2]
def al(n,o):
 a=im(n).copy()
 for x in range(0,a.shape[1],50):cv2.line(a,(x,0),(x,359),(80,90,60),1);cv2.putText(a,str(x),(x,354),0,.32,(255,255,255),1)
 for y in range(0,360,25):cv2.line(a,(0,y),(919,y),(80,90,65),1);cv2.putText(a,str(y),(0,y+11),0,.32,(255,255,255),1)
 cv2.imwrite(str(W/o),a)
if __name__=='__main__':
 for n in [207,209,211,213,215,217,221,226,261,264,269]:al(n,f'grid{n}.jpg')
 for n in [203,211,215,220,227,264]:cv2.imwrite(str(W/f'raw{n}.jpg'),im(n))
