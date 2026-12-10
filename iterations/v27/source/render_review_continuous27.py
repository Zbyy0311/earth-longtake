import bpy,time,sys,os,json
from pathlib import Path
w=Path(os.environ['TEMP'])/'MM_V27'
args=sys.argv[sys.argv.index('--')+1:]; target=w/args[0]
assert target.resolve().parent==w.resolve()
target.mkdir(exist_ok=True)
s=bpy.data.scenes['V27 film solve | physical reference rebuild']
if bpy.context.window:bpy.context.window.scene=s
s.render.engine='BLENDER_EEVEE';s.render.resolution_x=920;s.render.resolution_y=360
s.render.resolution_percentage=int(args[1]);s.render.image_settings.file_format='JPEG';s.render.image_settings.quality=92
s.render.film_transparent=False
opts=list(args[2:]); nvals=[]
for i in opts:
 if ':' in i:
  k=list(map(int,i.split(':')));nvals.extend(range(k[0],k[1]+1,k[2] if len(k)>2 else 1))
 else:nvals.append(int(i))
stat={}
for n in nvals:
 f=1+2.5*n;s.frame_set(int(f),subframe=f%1)
 dest=target/f'{n:04}.jpg'
 if dest.is_file() and dest.stat().st_size>500:continue
 s.render.filepath=str(dest)
 t=time.monotonic();bpy.ops.render.render(write_still=True)
 stat[n]=round(time.monotonic()-t,3)
 (target/'time.json').write_text(json.dumps(stat))
