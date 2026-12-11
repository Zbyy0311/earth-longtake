import bpy,os,shutil
from pathlib import Path
d=Path(os.environ['EARTH_P02_PUBLIC_OUT']).resolve()
for v in bpy.data.volumes:
 p=Path(bpy.path.abspath(v.filepath));assert p.is_file(),p
 shutil.copy2(p,d/p.name);v.filepath='//'+p.name
for im in bpy.data.images:
 if im.packed_file and im.filepath:
  name=Path(im.filepath).name
  im.filepath_raw='//'+name
  for pf in im.packed_files:
   try:pf.filepath='//'+name
   except (TypeError,AttributeError):pass
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'Earth-Longtake-V27-P02.blend'),relative_remap=False,compress=True)
