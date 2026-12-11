import bpy,json,sys
from pathlib import Path
from mathutils import Vector,Matrix
d=Path(__file__).parent;s=bpy.context.scene
index=int(sys.argv[sys.argv.index('--')+1])
a=json.loads((d/'P02o_search_exact_engine.json').read_text())[index]
W=s.objects['J2 QA | unified rear-chart datum'].matrix_world.copy()
root=s.objects['Neon_Engine_WorldAnchor']
root.matrix_world=W@Matrix.Translation(Vector(a['loc']))@Matrix.Diagonal(Vector((*a['scale'],1)))
C=bpy.data.collections['P02M TEST | upright engine in transformed terminal chart']
for o in list(C.all_objects):
 if a['compact'] and any(t in o.name for t in ('MacroShell','OuterButtresses','OuterArmorBay')):
  o.hide_render=True;o.hide_viewport=True
s.frame_set(1);s['P02_ENGINE_LAYOUT']=a['label'];bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/f'P02o{index}_compact_engine_QA.blend'),relative_remap=False,compress=True)

