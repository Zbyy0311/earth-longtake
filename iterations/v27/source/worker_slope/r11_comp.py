from dense import *
for j in (439,445,448,450,456,468,474,480,504,516,528):
 src,_=film.load_plate_at_t(j/24);ar=[]
 for im in [src,cv2.imread(str(ROOT/'R10_joint_real'/f'{j:04d}.png')),cv2.imread(str(ROOT/'R11_joint_real'/f'{j:04d}.png'))]:
  ar.append(cv2.resize(im if im is not None else np.zeros((220,552,3),np.uint8),(460,180)))
 cv2.imwrite(str(ROOT/f'r11_comp{j}.jpg'),np.vstack(ar))
