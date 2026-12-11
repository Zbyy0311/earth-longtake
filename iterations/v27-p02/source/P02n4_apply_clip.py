import bpy
from pathlib import Path
from bpy_extras.anim_utils import action_get_channelbag_for_slot
d=Path(__file__).parent;s=bpy.context.scene;c=s.camera.data
for f,v in [(1,.035),(2341,.035),(2501,5.),(3241,5.)]:
 c.clip_start=v;c.keyframe_insert(data_path='clip_start',frame=f)
for fc in action_get_channelbag_for_slot(c.animation_data.action,c.animation_data.action_slot).fcurves:
 if fc.data_path=='clip_start':
  for k in fc.keyframe_points:k.handle_left_type='AUTO_CLAMPED';k.handle_right_type='AUTO_CLAMPED'
s.frame_set(1);s['P02N4']='Tail clip precision recovered from same-world A/B. Locked path and lens unchanged. Engine visibility/penetration and tail art are not accepted.'
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02n4_tail_clip_QA.blend'),relative_remap=False,compress=True)
