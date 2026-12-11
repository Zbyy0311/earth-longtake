import bpy,json,math,os
from pathlib import Path
from mathutils import Vector,Matrix
d=Path(__file__).parent;s=bpy.context.scene
src=Path(os.environ["EARTH_LONGTAKE_NEON_BLEND"])
with bpy.data.libraries.load(str(src),link=False) as (f,t):
 t.collections=['Neon_Engine_01_Structure','Neon_Engine_02_GlowTest']
c=bpy.data.collections.new('P02M TEST | upright engine in transformed terminal chart')
s.collection.children.link(c)
for co in t.collections:c.children.link(co)
root=s.objects['Neon_Engine_WorldAnchor'];assert root.parent is None
for o in t.collections[1].objects:
 if o.type=='LIGHT' or any(k in o.name for k in ('HighAltitudeColumn','PlasmaCurtains')):o.hide_render=True
a,b,z,r=json.loads((d/'P02m_engine_placement_study.json').read_text())[-2]['par']
sc=r/5400
W=s.objects['J2 QA | unified rear-chart datum'].matrix_world.copy()
root.matrix_world=W@Matrix.Translation(Vector((a,b,z-2520*sc)))@Matrix.Scale(sc,4)
# Candidate only: identical native camera across all 54 seconds.
s.frame_set(1);bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(d/'P02m_arc_engine_QA.blend'),relative_remap=False,compress=True)
