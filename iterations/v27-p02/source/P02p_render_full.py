import bpy,sys
from pathlib import Path
d=Path(__file__).parent;s=bpy.context.scene;out=d/'P02P_54s_frames';out.mkdir(exist_ok=True)
r=s.render;r.engine='BLENDER_EEVEE';r.resolution_x=640;r.resolution_y=250;r.resolution_percentage=100
s.eevee.taa_render_samples=5;s.eevee.volumetric_samples=32
r.image_settings.file_format='JPEG';r.image_settings.quality=90
for n in range(1296):
 dest=out/f'f{n:04}.jpg'
 if dest.is_file() and dest.stat().st_size>350:continue
 f=1+n*2.5;s.frame_set(int(f),subframe=f%1)
 r.filepath=str(dest);bpy.ops.render.render(write_still=True)
 if n%24==0:print(f'DELIVERY_RENDER_CHECKPOINT {n}/1296',flush=True)
bad=[str(out/f'f{n:04}.jpg') for n in range(1296) if not (out/f'f{n:04}.jpg').is_file() or (out/f'f{n:04}.jpg').stat().st_size<=350]
assert not bad,bad[:20]
print('DELIVERY_RENDER_COMPLETE',flush=True)
