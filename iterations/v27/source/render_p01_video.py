"""Render 30 fps comparison source: 1024x400 EEVEE frames with P0-1 camera override on f841-1080.

Reads the official P0-1 camera JSON, overrides ONLY the camera transform in memory
(never saves the .blend), then renders frames 1..3241 step 2 (1621 frames -> 54.0 s @ 30 fps).
"""
import bpy, json, os, sys
from mathutils import Matrix, Quaternion

JSON_PATH = r"E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1\v27-scratch\V27_P01_camera_f841_1081.json"
OUT_DIR = r"E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1\v27-scratch\p01_video_frames"

def load_poses():
    d = json.load(open(JSON_PATH, encoding="utf-8"))
    poses = {}
    for fr in d["frames"]:
        w, x, y, z = fr["quaternion_wxyz"]
        poses[int(fr["frame"])] = (Matrix.Translation(fr["location"]) @ Quaternion((w, x, y, z)).to_matrix().to_4x4())
    return poses, d

poses, meta = load_poses()
scn = bpy.context.scene
cam = scn.camera
print("CAMERA", cam.name, "parent", cam.parent.name if cam.parent else None)
print("JSON range", meta["solved_frame_range_inclusive"], "locked", meta["exact_v3_locked_from_frame"])

lo, hi = meta["solved_frame_range_inclusive"]
applied = 0
for f in range(lo, hi + 1):
    if f not in poses:
        continue
    scn.frame_set(f)
    cam.matrix_world = poses[f]
    cam.keyframe_insert(data_path="location", frame=f)
    cam.keyframe_insert(data_path="rotation_quaternion", frame=f)
    applied += 1
print("KEYS_APPLIED", applied)

r = scn.render
r.engine = "BLENDER_EEVEE"
r.resolution_x, r.resolution_y, r.resolution_percentage = 1024, 400, 100
r.fps, r.fps_base = 60, 1.0
scn.frame_start, scn.frame_end, scn.frame_step = 1, 3241, 2
e = scn.eevee
e.taa_render_samples = 4
e.volumetric_samples = 32
e.volumetric_tile_size = "4"
r.image_settings.file_format = "JPEG"
r.image_settings.quality = 92
r.use_file_extension = True
os.makedirs(OUT_DIR, exist_ok=True)
r.filepath = os.path.join(OUT_DIR, "f_")
r.use_overwrite = False
r.use_placeholder = True
print("RENDER_START", r.resolution_x, r.resolution_y, scn.frame_start, scn.frame_end, scn.frame_step)
sys.stdout.flush()
bpy.ops.render.render(animation=True)
print("RENDER_DONE")
