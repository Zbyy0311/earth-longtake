import bpy,sys
from pathlib import Path
W=Path(__file__).resolve().parent;s=bpy.data.scenes.get('V27 film solve | physical reference rebuild') or bpy.context.scene
if bpy.context.window:bpy.context.window.scene=s
tag='R8';lib=W/'Slope27_approach_R11.blend'
names=['MM27S | APPROACH TO ENGINE | original-film physical reconstruction','MM27S | Localized industrial vapour and mist']
for n in names:
 for old in list(bpy.data.collections):
  if old.name.startswith(n):
   for par in list(bpy.data.collections)+[s.collection]:
    if old in list(par.children):par.children.unlink(old)
   old.name='INACTIVE R2 '+old.name
with bpy.data.libraries.load(str(lib),link=False) as (a,b):
 assert all(n in a.collections for n in names);b.collections=names
for cl in b.collections:s.collection.children.link(cl)
assert len(b.collections[0].objects)>=23
# QA scene intentionally copied from other agents' latest read-only assembly, NEVER opens/saves their file in-place.
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(W/'R11_joint_QA.blend'),compress=True)




