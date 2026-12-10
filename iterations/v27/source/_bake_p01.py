import bpy, json
from mathutils import Matrix, Quaternion
JSON_PATH = r"E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1\v27-scratch\V27_P01_camera_f841_1081.json"
OUT = r"E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1\v27-scratch\V27_Look_All_Working_0700_R10c_R17_P01cam.blend"
d=json.load(open(JSON_PATH,encoding="utf-8"))
scn=bpy.context.scene; cam=scn.camera
poses={}
for fr in d["frames"]:
    w,x,y,z=fr["quaternion_wxyz"]
    poses[int(fr["frame"])]=Matrix.Translation(fr["location"])@Quaternion((w,x,y,z)).to_matrix().to_4x4()
n=0
for f in sorted(poses):
    scn.frame_set(f); cam.matrix_world=poses[f]
    cam.keyframe_insert(data_path="location",frame=f)
    cam.keyframe_insert(data_path="rotation_quaternion",frame=f)
    n+=1
scn.frame_set(841)
print("BAKED",n,"cam",cam.name,"loc@841",tuple(round(v,2) for v in cam.matrix_world.translation))
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=False)
print("SAVED",OUT)
