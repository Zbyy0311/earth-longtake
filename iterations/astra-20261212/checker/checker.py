"""Read-only P02 audit. Run via Blender -b --factory-startup --disable-autoexec."""
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

scene = bpy.context.scene
objects = scene.objects
cam = scene.camera
source = Path(bpy.data.filepath)
if not bpy.app.background or not cam or not cam.name.startswith("P02j2"):
    raise RuntimeError("Expected P02 active camera in background Blender")
with source.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
published = digest == "e06ea2f059baff864a0837acd7b5f14719cc11e359e6dc7a8c0065e1378e7238"
fps = scene.render.fps / scene.render.fps_base
unit = scene.unit_settings.scale_length
checks = {}
Z = Vector((0, 0, 1))


def add(key, status, rule, measured, hard=True):
    checks[key] = dict(status=status, hard=hard, rule="GEMINI.md " + rule, measured=measured)


def verdict(ok):
    return "PASS" if ok else "FAIL"


def stats(values):
    return dict(zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100]).tolist()))


def target(prefix):
    obj, = [o for o in objects if o.name.startswith(prefix)]
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


def tilt(matrix):
    v = matrix.to_3x3() @ Z
    return math.degrees(math.atan2(math.hypot(v.x, v.y), v.z))


def vertices(obj):
    xyz = np.empty((len(obj.data.vertices), 3), dtype="f")
    obj.data.vertices.foreach_get("co", xyz.ravel())
    m = obj.matrix_world
    return (xyz @ np.array(m.to_3x3()).T + np.array(m.translation)) * unit


def opening():
    road = target("O | Continuous snowy")
    inv = road.matrix_world.inverted()
    gaps = {}
    for obj in objects:
        if not obj.name.startswith("Wheel_Axle"):
            continue
        pts = vertices(target(obj.name))
        p = Vector(pts[pts[:, 2].argmin()]) / unit
        hit, q, normal, _ = road.ray_cast(inv @ (p + Z*5), inv.to_3x3() @ -Z, distance=10)
        gaps[obj.name] = dict(
            gap_m=(p - road.matrix_world @ q).z * unit if hit else None,
            road_normal_deg=math.degrees((inv.to_3x3().transposed() @ normal).angle(Z)) if hit else None)
    add("contact", "BLOCKED", "§6/10 Layout |gap|≤0.02 m，雪面与基准路面关系未证实，仅 f1 轮底竖射",
        dict(road=road.name, samples=gaps, abs_gap_m=stats([abs(x["gap_m"]) for x in gaps.values()
             if x["gap_m"] is not None]) if any(x["gap_m"] is not None for x in gaps.values()) else None))
    o = target("O6 | Road-coordinate")
    parent = o.parent
    local = o.matrix_parent_inverse @ o.matrix_basis
    chain = dict(child=o.name, parent=parent.name, local_deg=tilt(local),
                 parent_deg=tilt(parent.matrix_world), world_deg=tilt(o.matrix_world),
                 euler_deg=list(map(math.degrees, o.rotation_euler)),
                 parent_world=list(map(list, parent.matrix_world)), local=list(map(list, local)),
                 world=list(map(list, o.matrix_world)))
    cancel = chain["world_deg"] < min(chain["local_deg"], chain["parent_deg"])
    known = published and cancel and parent.name.startswith("P01G | vehicle datum")
    add("compensation", "FAIL" if known else "BLOCKED",
        "§10 明列 P02 O6 反向补偿案例，核对文件、父级和组合倾角抵消，其他装配语义待审", chain)
    trucks = [tilt(x.matrix_world) for x in objects if "CN171" in x.name or "truck" in x.name.lower()]
    add("grade", "BLOCKED", "§8/10 缺纵坡账本与原片依据，单位 °",
        dict(survey=tilt(target("O | True scale road").matrix_world), datum=tilt(o.matrix_world),
             children=stats([tilt(c.matrix_world) for c in objects[o.name].children]),
             trucks=len(trucks), truck_tilt=stats(trucks),
             road_normal_deg=stats([g["road_normal_deg"] for g in gaps.values()
                                    if g["road_normal_deg"] is not None])))
    piers = {x.name: tilt(x.matrix_world) for x in objects if x.name.startswith("O6 | Viaduct bent")}
    add("piers", verdict(len(piers) == 4 and max(piers.values()) < 1e-4),
        "§8 世界 +Z 铅垂，轴向计算容差 0.0001°", piers)
    for key, prefix in [("tower", "BWE_Tower_MainPylon.001"), ("bridge", "G27 | Measured inclined"),
                        ("pit", "G27 | Actual terraced")]:
        a = target(prefix)
        box = np.array([a.matrix_world @ Vector(c) for c in a.bound_box]) * unit
        add(key, "BLOCKED", "§9 缺独立尺寸真值，世界 m",
            dict(name=a.name, box_m=np.ptp(box, axis=0).tolist(),
                 mesh_m=np.ptp(vertices(a), axis=0).tolist()))
    for prefix in ("Actual terraced", "Snowed outer", "Mined rock"):
        a = target("G27 | " + prefix)
        polys = a.data.polygons
        normals = np.empty((len(polys), 3), dtype="f")
        polys.foreach_get("normal", normals.ravel())
        m = np.array(a.matrix_world.to_3x3())
        nz = normals @ np.linalg.inv(m)[:, 2] * np.sign(np.linalg.det(m))
        down = int(np.count_nonzero(nz < 0))
        add(prefix, verdict(len(polys) > 0 and down == 0),
            "§8 空间真实性未定量。沿用 REVIEW G27 地表向下面数 0",
            dict(name=a.name, faces=len(polys), down=down), False)
    rear = target("J2 QA | unified rear")
    add("scale_domain", "FAIL" if published and np.allclose(rear.scale, [10]*3) else "BLOCKED",
        "§9 禁局部整体缩放。按发布文件哈希关联条文明列的 P02 后段 10× 缺陷，datum 仅旁证",
        dict(name=rear.name, scale=list(rear.scale), children=len(objects[rear.name].children),
             published=published))


def sample():
    pos, rot, roll, horizon = [], [], [], []
    start, sub = scene.frame_current, scene.frame_subframe
    try:
        for f in range(1, 3242):
            scene.frame_set(f)
            if f == 1:
                opening()
            m = cam.matrix_world.copy()
            horizon.append(math.degrees(math.asin(max(-1, min(1, m.col[0].xyz.normalized().z)))))
            pos.append(list(m.translation))
            rot.append(m.to_quaternion())
            roll.append(math.degrees(math.atan2(m[2][0], m[2][1])))
            if f % 600 == 0:
                print("frame", f, flush=True)
    finally:
        scene.frame_set(start, subframe=sub)
    return np.array(pos)*unit, rot, roll, horizon


pos, rot, roll, horizon = sample()
add("time", verdict((scene.frame_start, scene.frame_end, fps) == (1, 3241, 60)),
    "第一章 60/1，P02 54 s 含末端采样", [scene.frame_start, scene.frame_end, fps])
steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
# Match quaternion hemispheres before the short-arc chord calculation.
q = np.array([list(r) for r in rot], dtype=float)
q /= np.linalg.norm(q, axis=1)[:, None]
a, b = q[:-1], q[1:]
b = np.where((a*b).sum(axis=1)[:, None] < 0, -b, b)
ang = np.degrees(4*np.arctan2(np.linalg.norm(a-b, axis=1), np.linalg.norm(a+b, axis=1)))
legacy = [math.degrees(x.rotation_difference(y).angle) for x, y in zip(rot, rot[1:])]
legacy = np.minimum(legacy, 360-np.array(legacy))
windows = []
for i in range(0, len(steps), 120):
    v = stats(steps[i:i+120]*fps)
    ratio = v["median"]/windows[-1]["median"] if i and windows[-1]["median"] else None
    windows.append(dict(frames=[i+1, i+121], **v, ratio=ratio,
                        flag=ratio is not None and (ratio > 2 or ratio < 0.5),
                        status=verdict(len(steps[i:i+120]) == 120)))
add("speed", verdict(len(windows) == 27 and all(w["status"] == "PASS" for w in windows)),
    "§9 27 窗采样完整，m/s。相邻中位比超出 [0.5,2] 为自定提示，无速度硬限", windows, False)
add("evidence", "BLOCKED", "§3/9 同地标深度比跳变≤2% 或逐段独立验尺。无已认证对应点或定尺寸记录",
    [dict(frames=w["frames"], status="BLOCKED", landmarks=[], references=[]) for w in windows])
add("roll", verdict(len(roll) == 3241 and np.isfinite(roll).all()),
    "§9 全帧曲线完整性，°，下标 0 对应 f1，无幅度硬限",
    dict(roll_deg=roll, right_elevation_deg=horizon), False)
add("angular", verdict(max(ang)*fps <= 40), "§3 角速度≤40°/s，全程筛查",
    dict(**stats(ang*fps), end_frame=int(ang.argmax()+2), float_peak=float(max(legacy)*fps),
         float_end=int(legacy.argmax()+2)))
for end in (841, 1073):
    add("seam"+str(end), "BLOCKED", "§3 C⁰/C¹，未给位移容差，缺路高与主体距离序列。角速度另判",
        [dict(end=j+2, m=steps[j], deg=ang[j], float_deg=float(legacy[j]), deg_s=ang[j]*fps)
         for j in range(end-3, end)])
names = [o.name for o in bpy.data.objects]
base = Counter(re.sub(r"\.\d+$", "", n) for n in names)
dup = {k: v for k, v in base.items() if v > 1}
linked = {o.name for sc in bpy.data.scenes for o in sc.objects}
add("inventory", "BLOCKED", "§4 独立复算，规范无重名数量限制或清理白名单",
    dict(scenes={sc.name: len(sc.objects) for sc in bpy.data.scenes}, total=len(names),
         families=len(dup), members=sum(dup.values()), originals=len(set(dup) & set(names)),
         unsuffixed=sum(not re.search(r"\.\d+$", n) for n in names),
         unlinked=len(set(names)-linked)), False)
hard = [k for k, v in checks.items() if v["hard"] and v["status"] == "FAIL"]
overall = "FAIL" if hard else ("BLOCKED" if any(v["status"] != "PASS" for v in checks.values()) else "PASS")
result = dict(overall=overall, defects=hard, source=str(source), sha256=digest,
              blender=bpy.app.version_string, camera=cam.name, unit_m=unit,
              f2521_m=pos[2520].tolist(), checks=checks)
out = Path(__file__).resolve().with_name("P02.json")
tmp = out.with_suffix(".json.tmp")
with tmp.open("x", encoding="utf8") as stream:
    json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
tmp.replace(out)
print(overall, hard, out)
for k, v in checks.items():
    print(k, v["status"], str(v["measured"])[:135], flush=True)
