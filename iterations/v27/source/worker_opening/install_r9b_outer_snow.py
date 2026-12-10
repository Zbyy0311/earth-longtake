import bpy
from pathlib import Path
def install_r9b_outer_snow(scene,directory=None):
 d=Path(directory or Path(__file__).parent);ms={m for o in scene.objects if o.type=='MESH' and o.name.startswith('O | Continuous snowy haul lane') for m in o.data.materials if m and m.use_nodes};assert len(ms)==1,('One copy of the opening Snow mesh is required',len(ms))
 m=next(iter(ms));im=bpy.data.images.load(str(d/'r9b_haul_snow_outer_mip.png'),check_existing=True);im.name='O9b | Actual outer snow and weathered lower bench (packed)';im.colorspace_settings.name='sRGB'
 if not im.packed_file:im.pack()
 node=next(n for n in m.node_tree.nodes if n.type=='TEX_IMAGE');node.image=im;return m
