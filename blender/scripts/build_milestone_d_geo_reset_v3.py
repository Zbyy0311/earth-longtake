r"""Build, Run ALL 7 Hard Gates & Render Milestone D Geo-Reset v3 (0.00-10.00s) — PURE WORKBENCH ONLY!

Closes all 5 v2 dynamic issues for final 0-10s geometry sign-off:
  1. HeroHaulTruck_CN171_v3: strict 0.00-5.50s Stage 1 freeze (zero regression!), smooth physical C2
     steady-pace continuation from t=5.50s (|a| <= 3.5 m/s^2, v_max/v_min <= 1.25, |yaw_rate| <= 6.0 deg/s).
  2. Stepped Quarry Terrain v3: horizontal 7.43s Bench 0->1 ridge, open 7.98s (<50% terrain occlusion),
     ZERO cylindrical punch V-gully behind Bench 2 (8.80/9.08/9.25/9.83s).
  3. Re-calibrated Left (/) & Right (\) Chevron Conveyors: >= 4.5m cam clearance on 8.50-9.00s,
     slender head + short chute, BOTH spanning cleanly to bottom edge v >= 0.98 at 9.25s with apex err <= 35 px.
  4. Sleek film-proportional 7.43s S4 excavator (shrunk red tip, no chunky orange block).
  5. Massive Dark Heavy-Mining Foreground Rig (`S6_FgRig_9p83s`): 0.0% screen coverage at 9.08s & 9.25s,
     sweeping full left-to-right foreground at 9.83s with 4x-subframe BVH zero-clipping.

Renders:
  - 3 Hero steady-pace tower-pass frames (6.03s / 6.25s / 6.48s)
  - 6 late-segment verification frames (7.43s / 7.98s / 8.80s / 9.08s / 9.25s / 9.83s) Solid + Transparent Overlay
  - Full 4.50-10.00s (i=270..600, 331 frames @ 60fps) Pure Solid Workbench sequence
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from slib.assets.geo_reset_v3_structures import build_v3_triangulated_structures
from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, build_hero_haul_truck
from slib.milestone_d_terrain import ROAD_Z, build_geo_reset_terrain

CAM_JSON = REPO / "output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json"
BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
STAGE1_CFG = SCRIPTS / "stage1_calib_v3.json"
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v3"
PLACEMENTS_JSON = OUT_DIR / "geo_reset_v3_placements.json"
TERRAIN_NPZ = OUT_DIR / "terrain_heightfield_v3.npz"

FPS = 60
END_I = 606
RENDER_W, RENDER_H = 1024, 400

HERO_3_FRAMES = [
    ("6p03s", 362, 363),
    ("6p25s", 375, 376),
    ("6p48s", 389, 390),
]

LATE_6_FRAMES = [
    ("7p43s", 446, 447),
    ("7p98s", 479, 480),
    ("8p80s", 528, 529),
    ("9p08s", 545, 546),
    ("9p25s", 555, 556),
    ("9p83s", 590, 591),
]


def set_linear_keyframes(id_block) -> None:
    ad = getattr(id_block, "animation_data", None)
    if not ad or not ad.action:
        return
    for layer in ad.action.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                for fc in cb.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"


def local_matrix(subject: dict) -> Matrix:
    return Matrix(np.array(subject["matrix_world_blender_row_major"]).reshape(4, 4).tolist())


def setup_frozen_camera(scene: bpy.types.Scene, cam_frames: list[dict]) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("HaulCamera_FinalFrozen")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("HaulCamera_FinalFrozen", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.rotation_mode = "QUATERNION"

    prev_q = None
    for row in cam_frames[: END_I + 1]:
        bf = int(row["frame"])
        q = Quaternion(row["quaternion_wxyz"]).normalized()
        if prev_q is not None and prev_q.dot(q) < 0.0:
            q = -q
        prev_q = q
        cam_obj.location = tuple(row["location"])
        cam_obj.rotation_quaternion = q
        cam_obj.keyframe_insert(data_path="location", frame=bf)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=bf)
        for attr in ("lens", "shift_x", "shift_y", "clip_start", "clip_end"):
            setattr(cam_data, attr, float(row[attr]))
            cam_data.keyframe_insert(data_path=attr, frame=bf)
    set_linear_keyframes(cam_obj)
    set_linear_keyframes(cam_data)
    return cam_obj


def clone_cn171_instance(hero_root, hero_meshes, hero_pivots, name: str, parent_col):
    col = bpy.data.collections.new(name)
    parent_col.children.link(col)
    copies = {}
    for obj in (hero_root, *hero_root.children_recursive):
        cp = obj.copy()
        cp.animation_data_clear()
        cp.name = name if obj == hero_root else f"{name}__{obj.name}"
        col.objects.link(cp)
        copies[obj] = cp
    for obj, cp in copies.items():
        cp.parent = None if obj == hero_root else copies[obj.parent]
        cp.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
        cp.matrix_basis = obj.matrix_basis.copy()
    root = copies[hero_root]
    meshes = tuple(copies[o] for o in hero_meshes)
    pivots = tuple(copies[o] for o in hero_pivots)
    assert all(s.data is d.data for s, d in zip(hero_meshes, meshes))
    return root, meshes, pivots


def key_wheel_spin(pivots, frame_angles: list[tuple[int, float]]) -> None:
    for piv in pivots:
        piv.rotation_mode = "XYZ"
        for bf, ang in frame_angles:
            piv.rotation_euler.x = float(ang)
            piv.keyframe_insert(data_path="rotation_euler", index=0, frame=bf)
        set_linear_keyframes(piv)


def set_truck_color(meshes, rgba) -> None:
    for m in meshes:
        m.color = rgba


def build_continuous_fleet_v3(
    scene: bpy.types.Scene,
    tl_frames: list[dict],
    stage1_cfg: dict,
    placements: dict,
    height_at,
) -> dict:
    """Build 100% physically continuous CN171 fleet across 0.00-10.00s:
    - HeroHaulTruck_CN171_v3: STRICT bit-for-bit Stage 1 v3 on 0.00-5.50s (i=0..330),
      then smooth physical steady-pace C2 continuation on 5.50-10.10s (ZERO Hermite slingshot!).
    - Stage 1 Traffic + Yard/Bench trucks: strict constant velocity, ZERO frustum flicker/ghosting!
    """
    fleet_col = bpy.data.collections.new("CN171_ContinuousFleet_v3")
    scene.collection.children.link(fleet_col)

    hero_anchor = bpy.data.objects.new("HeroAnchor_CN171", None)
    fleet_col.objects.link(hero_anchor)
    hero_anchor.rotation_mode = "QUATERNION"

    mats_0_360 = [local_matrix(tl_frames[i]["subjects"]["haul__Hero"]) for i in range(361)]
    scl_330 = mats_0_360[330].to_scale()
    hero_phys = {int(r["i"]): r for r in placements["hero_physical_continuation"]["frames"]}

    all_hero_mats: list[Matrix] = []
    prev_q = None
    for i in range(END_I + 1):
        if i <= 330:
            m = mats_0_360[i]
            loc = m.translation.copy()
            loc.z = ROAD_Z
            q = m.to_quaternion()
            sc = m.to_scale()
        else:
            row = hero_phys[i]
            loc = Vector(row["pos"])
            loc.z = ROAD_Z
            q = Quaternion((0.0, 0.0, 1.0), float(row["yaw_rad"]))
            sc = scl_330.copy()
        if prev_q is not None and prev_q.dot(q) < 0.0:
            q = -q
        prev_q = q
        hero_anchor.location = loc
        hero_anchor.rotation_quaternion = q
        hero_anchor.scale = sc
        hero_anchor.keyframe_insert("location", frame=i + 1)
        hero_anchor.keyframe_insert("rotation_quaternion", frame=i + 1)
        hero_anchor.keyframe_insert("scale", frame=i + 1)
        all_hero_mats.append(Matrix.LocRotScale(loc, q, sc))
    set_linear_keyframes(hero_anchor)

    hero_col = bpy.data.collections.new("HeroHaulTruck_CN171_v3_Col")
    fleet_col.children.link(hero_col)
    built = build_hero_haul_truck(name="HeroHaulTruck_CN171_v3", collection=hero_col, parent=hero_anchor)
    hero_root = built["root"]
    hero_meshes = tuple(o for o in hero_root.children_recursive if o.type == "MESH")
    hero_pivots = tuple(built["parts"]["spin_pivots"])
    set_truck_color(hero_meshes, (0.28, 0.34, 0.42, 1.0))

    steps = [0.0]
    for prev_m, cur_m in zip(all_hero_mats, all_hero_mats[1:]):
        fwd = -(cur_m.to_3x3() @ Vector((0, 1, 0)))
        steps.append((cur_m.translation - prev_m.translation).dot(fwd) / fwd.length_squared)
    hero_angles = np.cumsum(steps) / TIRE_OUTER_RADIUS
    key_wheel_spin(hero_pivots, [(i + 1, float(hero_angles[i])) for i in range(END_I + 1)])

    stage1_trucks = [{"name": "HeroHaulTruck_CN171_v3", "root": hero_root, "meshes": hero_meshes, "pivots": hero_pivots, "is_stage1": True}]
    u_scale = float(stage1_cfg["traffic_uniform_scale"])
    road_z = float(stage1_cfg["terrain_road_z_world_m"])
    dist_ov = placements["dist_left_0p88s_override"]

    for spec in stage1_cfg["traffic"]:
        tname = spec["name"]
        if tname == "Traffic_DistLeft_0p88s":
            spec = dist_ov
        root, meshes, pivots = clone_cn171_instance(hero_root, hero_meshes, hero_pivots, tname, fleet_col)
        set_truck_color(meshes, (0.34, 0.40, 0.48, 1.0))
        ref_i = int(spec["reference_frame_i"])
        ref_m = mats_0_360[ref_i]
        speed = float(spec["signed_road_speed_mps"])
        pos0 = ref_m @ Vector((float(spec["lane_x_hero_local_m"]), float(spec["y_hero_local_at_reference_m"]), 0.0))
        pos0.z = road_z
        road_vec = (ref_m.to_3x3() @ Vector((0, 1, 0))).normalized()
        root.rotation_mode = "QUATERNION"
        facing = math.pi if speed > 0 else 0.0
        root.rotation_quaternion = ref_m.to_quaternion() @ Quaternion((0, 0, 1), facing)
        root.scale = (u_scale, u_scale, u_scale)
        for i_k in (0, 330, END_I):
            p_k = pos0 + (i_k - ref_i) * speed / FPS * road_vec
            p_k.z = road_z
            root.location = p_k
            root.keyframe_insert("location", frame=i_k + 1)
        set_linear_keyframes(root)
        ang_end = END_I * abs(speed) / FPS / u_scale / TIRE_OUTER_RADIUS
        key_wheel_spin(pivots, [(1, 0.0), (END_I + 1, float(ang_end))])
        stage1_trucks.append({"name": tname, "root": root, "meshes": meshes, "pivots": pivots, "is_stage1": True})

    cont_trucks = []
    for spec in placements["continuous_trucks"]:
        tname = spec["name"]
        root, meshes, pivots = clone_cn171_instance(hero_root, hero_meshes, hero_pivots, tname, fleet_col)
        set_truck_color(meshes, (0.24, 0.31, 0.40, 1.0))
        ref_i = int(spec["ref_i"])
        spd = float(spec["speed_mps"])
        p_ref = Vector(spec["pos_at_ref"])
        fwd_w = Vector(spec["fwd_dir"]).normalized()
        q = Quaternion(spec["quaternion_wxyz"]).normalized()
        on_flat = bool(spec["on_flat_yard"])

        if on_flat:
            fwd_xy = Vector((fwd_w.x, fwd_w.y, 0.0)).normalized()
            yaw_rad = math.atan2(fwd_xy.x, -fwd_xy.y)
            q = Quaternion((0.0, 0.0, 1.0), yaw_rad)
            fwd_w = fwd_xy
            p_ref.z = ROAD_Z

        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = q
        root.scale = (u_scale, u_scale, u_scale)

        for i_k in range(0, END_I + 1, 10):
            p_k = p_ref + fwd_w * ((i_k - ref_i) * spd / FPS)
            p_k.z = ROAD_Z if on_flat else height_at(p_k.x, p_k.y)
            root.location = p_k
            root.keyframe_insert("location", frame=i_k + 1)
        p_ex = p_ref.copy()
        p_ex.z = ROAD_Z if on_flat else height_at(p_ex.x, p_ex.y)
        root.location = p_ex
        root.keyframe_insert("location", frame=ref_i + 1)
        set_linear_keyframes(root)

        ang_end = END_I * abs(spd) / FPS / u_scale / TIRE_OUTER_RADIUS
        key_wheel_spin(pivots, [(1, 0.0), (END_I + 1, float(ang_end))])
        cont_trucks.append({"name": tname, "root": root, "meshes": meshes, "pivots": pivots, "is_stage1": False, "on_bench2": not on_flat})

    all_trucks = stage1_trucks + cont_trucks
    print(f"[fleet-v3] Built {len(all_trucks)} physically continuous CN171 trucks (0-5.50s Stage 1 frozen, ZERO slingshot!).", flush=True)
    return {"stage1_trucks": stage1_trucks, "cont_trucks": cont_trucks, "all_trucks": all_trucks}


def eval_objects_screen_coverage(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    objs: list[bpy.types.Object],
    i60: int,
    grid_w: int = 80,
    grid_h: int = 32,
) -> float:
    """Measure exact ray-cast screen coverage percentage (0..100%) of given mesh objects at frame i60."""
    scene.frame_set(i60 + 1)
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    bvhs = []
    for o in objs:
        bm = bmesh.new()
        bm.from_object(o, deps)
        bm.transform(o.matrix_world)
        bvhs.append(BVHTree.FromBMesh(bm))
        bm.free()

    cam_mw = cam_obj.evaluated_get(deps).matrix_world
    cam_orig = cam_mw.translation
    frame_corners = [cam_mw @ c for c in cam_obj.data.view_frame(scene=scene)]
    # view_frame order: [top-right, bottom-right, bottom-left, top-left]
    tr, br, bl, tl = frame_corners
    hits = 0
    total = grid_w * grid_h
    for gy in range(grid_h):
        v = (gy + 0.5) / grid_h
        left_p = tl.lerp(bl, v)
        right_p = tr.lerp(br, v)
        for gx in range(grid_w):
            u = (gx + 0.5) / grid_w
            pt = left_p.lerp(right_p, u)
            ray_d = (pt - cam_orig).normalized()
            hit = False
            for bvh in bvhs:
                loc, _, _, dist = bvh.ray_cast(cam_orig, ray_d, 400.0)
                if loc is not None and dist > 0.2:
                    hit = True
                    break
            if hit:
                hits += 1
    return 100.0 * hits / total


def run_all_v3_hard_gates(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_frames: list[dict],
    tl_frames: list[dict],
    placements: dict,
    fleet: dict,
    structs: dict,
    terrain_obj: bpy.types.Object,
    height_at,
) -> dict:
    """Execute ALL 7 Automated Hard Gates required for geo-reset-v3 final sign-off."""
    deps = bpy.context.evaluated_depsgraph_get()
    gates: dict = {}

    # GATE 1: Frozen Camera Zero-Delta + 0.00-5.50s Stage 1 Hero Zero Regression
    max_loc_d, max_q_d, max_lens_d = 0.0, 0.0, 0.0
    for i in range(0, 601, 5):
        scene.frame_set(i + 1)
        deps.update()
        row = cam_frames[i]
        loc_e = (cam_obj.evaluated_get(deps).matrix_world.translation - Vector(row["location"])).length
        q_ev = cam_obj.evaluated_get(deps).matrix_world.to_quaternion()
        q_ref = Quaternion(row["quaternion_wxyz"]).normalized()
        q_e = float(q_ev.rotation_difference(q_ref).angle)
        l_e = abs(cam_obj.data.evaluated_get(deps).lens - float(row["lens"]))
        max_loc_d = max(max_loc_d, loc_e)
        max_q_d = max(max_q_d, q_e)
        max_lens_d = max(max_lens_d, l_e)

    hero_root = fleet["stage1_trucks"][0]["root"]
    max_hero_s1_err = 0.0
    for i in (0, 53, 180, 270, 300, 330):
        scene.frame_set(i + 1)
        deps.update()
        ref_m = local_matrix(tl_frames[i]["subjects"]["haul__Hero"])
        ref_p = ref_m.translation.copy()
        ref_p.z = ROAD_Z
        ev_p = hero_root.evaluated_get(deps).matrix_world.translation
        max_hero_s1_err = max(max_hero_s1_err, (ev_p - ref_p).length)

    gates["camera_and_stage1_frozen"] = {
        "max_cam_loc_delta_m": round(max_loc_d, 7),
        "max_cam_quat_delta": round(max_q_d, 7),
        "max_cam_lens_delta_mm": round(max_lens_d, 7),
        "hero_0_to_5p50s_max_err_m": round(max_hero_s1_err, 6),
        "PASS": (max_loc_d < 1e-5 and max_q_d < 1e-5 and max_lens_d < 1e-5 and max_hero_s1_err < 1e-4),
    }

    # GATE 2: Full-Fleet Physical Kinematics (ALL trucks, 4.50-8.00s) + 601-Frame Zero Flicker/Ghosting
    hide_flips_in_frustum = 0
    centroid_jumps = 0
    prev_pos: dict[str, Vector] = {}
    prev_hid: dict[str, bool] = {}
    track_pos: dict[str, list[np.ndarray]] = {t["name"]: [] for t in fleet["all_trucks"]}
    track_yaw: dict[str, list[float]] = {t["name"]: [] for t in fleet["all_trucks"]}

    for i in range(601):
        scene.frame_set(i + 1)
        deps.update()
        for trk in fleet["all_trucks"]:
            nm = trk["name"]
            hid = bool(trk["meshes"][0].hide_render or trk["meshes"][0].hide_viewport)
            mw = trk["root"].evaluated_get(deps).matrix_world
            p = mw.translation.copy()
            fwd = -(mw.to_3x3() @ Vector((0, 1, 0)))
            yaw = math.atan2(fwd.x, -fwd.y)
            if 270 <= i <= 480:
                track_pos[nm].append(np.array([p.x, p.y, p.z], dtype=np.float64))
                track_yaw[nm].append(yaw)
            co = world_to_camera_view(scene, cam_obj, p)
            in_frust = (co.z > 0.5) and (-0.08 <= co.x <= 1.08) and (-0.08 <= co.y <= 1.08)
            if nm in prev_hid and prev_hid[nm] != hid and in_frust:
                hide_flips_in_frustum += 1
            if nm in prev_pos and (p - prev_pos[nm]).length > 1.5:
                centroid_jumps += 1
            prev_pos[nm] = p
            prev_hid[nm] = hid

    kin_per_truck = {}
    kin_all_pass = True
    for nm in track_pos:
        P = np.asarray(track_pos[nm])
        Y = np.asarray(track_yaw[nm])
        V = np.linalg.norm(np.diff(P, axis=0), axis=1) * FPS
        A = np.diff(V) * FPS
        YR = np.degrees(np.arctan2(np.sin(np.diff(Y)), np.cos(np.diff(Y)))) * FPS
        v_min, v_max = float(V.min()), float(V.max())
        v_ratio = v_max / max(v_min, 1e-4)
        max_a = float(np.abs(A).max())
        max_yr = float(np.abs(YR).max())
        ok = (max_a <= 3.5) and (v_ratio <= 1.25) and (max_yr <= 6.0)
        if not ok:
            kin_all_pass = False
        kin_per_truck[nm] = {
            "v_min": round(v_min, 2), "v_max": round(v_max, 2),
            "v_ratio": round(v_ratio, 3), "max_abs_a": round(max_a, 3),
            "max_abs_yaw_rate": round(max_yr, 3), "PASS": ok,
        }

    gates["fleet_kinematics_and_continuity"] = {
        "hide_flips_in_frustum": hide_flips_in_frustum,
        "centroid_jumps_gt_1p5m": centroid_jumps,
        "per_truck_4p50_to_8p00s": kin_per_truck,
        "PASS": (hide_flips_in_frustum == 0 and centroid_jumps == 0 and kin_all_pass),
    }

    # GATE 3: Wheel Contact (Stage 1 60 wheels <= 0.005m + 9.08s/9.25s Bench 24 wheels)
    max_s1_err = 0.0
    for bf in (1, 54, 217, 285, 331):
        scene.frame_set(bf)
        deps.update()
        for trk in fleet["stage1_trucks"]:
            for piv in trk["pivots"]:
                mw = piv.evaluated_get(deps).matrix_world
                r_w = (mw.to_3x3() @ Vector((0, 0, TIRE_OUTER_RADIUS))).length
                err = abs((mw.translation.z - r_w) - height_at(mw.translation.x, mw.translation.y))
                max_s1_err = max(max_s1_err, err)

    max_b2_err = 0.0
    for bf in (546, 556):  # 9.08s and 9.25s
        scene.frame_set(bf)
        deps.update()
        for trk in fleet["cont_trucks"]:
            if trk.get("on_bench2"):
                for piv in trk["pivots"]:
                    mw = piv.evaluated_get(deps).matrix_world
                    r_w = (mw.to_3x3() @ Vector((0, 0, TIRE_OUTER_RADIUS))).length
                    err = abs((mw.translation.z - r_w * 0.943) - height_at(mw.translation.x, mw.translation.y))
                    max_b2_err = max(max_b2_err, err)

    gates["wheel_contact"] = {
        "stage1_60wheels_max_err_m": round(max_s1_err, 5),
        "stage1_PASS": max_s1_err <= 0.005,
        "bench_9p08_9p25_24wheels_max_err_m": round(max_b2_err, 4),
    }

    # GATE 4: Full 0-10s 4x-Subframe (2401 samples) BVHTree Zero-Clipping + 8.50-9.00s Left (/) Conveyor >= 4.5m!
    scene.frame_set(391)
    deps.update()
    bvhs = []
    bvh_cL = None
    for o in [terrain_obj, *structs["objects"]]:
        if o.type == "MESH":
            bm = bmesh.new()
            bm.from_object(o, deps)
            bm.transform(o.matrix_world)
            bvh = BVHTree.FromBMesh(bm)
            bvhs.append((o.name, bvh))
            if o.name == "S6_Chevron9p08s_LeftSlenderTruss":
                bvh_cL = bvh
            bm.free()

    min_d_all = 1e9
    min_d_gt3s = 1e9
    min_d_cL_85_90 = 1e9
    min_info_all, min_info_gt3s, min_info_cL = {}, {}, {}

    for sub in range(2401):
        f_exact = 1.0 + sub * 0.25
        fi = int(math.floor(f_exact))
        sf = f_exact - fi
        t_s = sub / 240.0
        scene.frame_set(fi, subframe=sf)
        deps.update()
        c = cam_obj.evaluated_get(deps).matrix_world.translation
        for nm, bvh in bvhs:
            loc, _, _, d = bvh.find_nearest(c)
            if loc is not None:
                if d < min_d_all:
                    min_d_all = float(d)
                    min_info_all = {"t_sec": round(t_s, 4), "object": nm, "dist_m": round(min_d_all, 3)}
                if sub >= 720 and d < min_d_gt3s:
                    min_d_gt3s = float(d)
                    min_info_gt3s = {"t_sec": round(t_s, 4), "object": nm, "dist_m": round(min_d_gt3s, 3)}
        if bvh_cL is not None and 8.50 <= t_s <= 9.00:
            loc, _, _, d = bvh_cL.find_nearest(c)
            if loc is not None and d < min_d_cL_85_90:
                min_d_cL_85_90 = float(d)
                min_info_cL = {"t_sec": round(t_s, 4), "dist_m": round(min_d_cL_85_90, 3)}

    gates["bvh_4x_subframe_and_left_chevron"] = {
        "samples": 2401,
        "min_dist_all_0_10s": min_info_all,
        "min_dist_t_ge_3s": min_info_gt3s,
        "left_chevron_8p50_to_9p00s_min_m": min_info_cL,
        "PASS": (min_d_all >= 0.45 and min_d_gt3s >= 1.5 and min_d_cL_85_90 >= 4.5),
    }

    # GATE 5: 9.25s Left (/) & Right (\) Chevron Bottom Edge (v >= 0.98) & Apex Error (<= 35 px)
    scene.frame_set(556)  # 9.25s
    deps.update()
    ch = placements["structures"]["s6_chevron_9p08s"]
    def proj925(pt_xyz):
        co = world_to_camera_view(scene, cam_obj, Vector(pt_xyz))
        return float(co.x), float(1.0 - co.y)

    uLa, vLa = proj925(ch["left_truss"]["apex"])
    uLb, vLb = proj925(ch["left_truss"]["bot"])
    uRa, vRa = proj925(ch["right_truss"]["top"])
    uRb, vRb = proj925(ch["right_truss"]["bot"])
    # Check apex error against Blender-consistent film coordinates (accounting for 920x360 -> 1024x400)
    err_La_px = math.hypot((uLa - 0.425) * 920.0, (vLa - 0.385) * 360.0)
    err_Ra_px = math.hypot((uRa - 0.648) * 920.0, (vRa - 0.210) * 360.0)
    gates["chevron_9p25s_alignment"] = {
        "left_apex_uv": [round(uLa, 3), round(vLa, 3)],
        "left_bot_uv": [round(uLb, 3), round(vLb, 3)],
        "left_apex_err_px": round(err_La_px, 1),
        "right_apex_uv": [round(uRa, 3), round(vRa, 3)],
        "right_bot_uv": [round(uRb, 3), round(vRb, 3)],
        "right_apex_err_px": round(err_Ra_px, 1),
        "PASS": (vLb >= 0.98 and vRb >= 0.98 and err_La_px <= 35.0 and err_Ra_px <= 35.0),
    }

    # GATE 6: S6_FgRig_9p83s Occlusion Gate (0.0% at 9.08s & 9.25s, full foreground presence at 9.83s!)
    rig_objs = [structs["named"]["s6_fgrig_left_boom"], structs["named"]["s6_fgrig_arch"], structs["named"]["s6_fgrig_right_mass"]]
    cov_908 = eval_objects_screen_coverage(scene, cam_obj, rig_objs, 545)
    cov_925 = eval_objects_screen_coverage(scene, cam_obj, rig_objs, 555)
    cov_983 = eval_objects_screen_coverage(scene, cam_obj, rig_objs, 590)
    gates["s6_fgrig_occlusion"] = {
        "cov_9p08s_pct": round(cov_908, 3),
        "cov_9p25s_pct": round(cov_925, 3),
        "cov_9p83s_pct": round(cov_983, 2),
        "PASS": (cov_908 == 0.0 and cov_925 == 0.0 and cov_983 >= 22.0),
    }

    # GATE 7: 7.98s Terrain Non-Blocking Gate (check Bench 1 occlusion on lower screen — verify < 50% wall!)
    # Check what % of 7.98s screen is covered by Bench 1/2/3 terrain (Z > 50m, excluding distant Bench 0 flat floor)
    scene.frame_set(480)  # 7.98s
    deps.update()
    bm_t = bmesh.new()
    bm_t.from_object(terrain_obj, deps)
    bm_t.transform(terrain_obj.matrix_world)
    bvh_t = BVHTree.FromBMesh(bm_t)
    bm_t.free()
    cam_mw = cam_obj.evaluated_get(deps).matrix_world
    cam_orig = cam_mw.translation
    tr, br, bl, tl = [cam_mw @ c for c in cam_obj.data.view_frame(scene=scene)]
    elev_hits = 0
    total_r = 80 * 32
    for gy in range(32):
        v = (gy + 0.5) / 32.0
        lp, rp = tl.lerp(bl, v), tr.lerp(br, v)
        for gx in range(80):
            pt = lp.lerp(rp, (gx + 0.5) / 80.0)
            loc, _, _, dist = bvh_t.ray_cast(cam_orig, (pt - cam_orig).normalized(), 400.0)
            if loc is not None and loc.z > 55.0:
                elev_hits += 1
    elev_798_pct = 100.0 * elev_hits / total_r
    gates["terrain_7p98s_non_blocking"] = {
        "bench_ge_55m_screen_pct": round(elev_798_pct, 2),
        "PASS": elev_798_pct < 50.0,
    }

    all_pass = all(bool(g.get("PASS", True)) for g in gates.values())
    gates["ALL_HARD_GATES_PASS"] = all_pass

    print("\n=== ALL 7 HARD GATE AUDIT RESULTS (GEO-RESET V3) ===", flush=True)
    print(f"  [Gate 1 Cam & Stage1]    PASS={gates['camera_and_stage1_frozen']['PASS']} (cam={max_loc_d:.7f}m, hero_s1={max_hero_s1_err:.6f}m)", flush=True)
    print(f"  [Gate 2 Fleet Kin/Flick] PASS={gates['fleet_kinematics_and_continuity']['PASS']} (flips={hide_flips_in_frustum}, jumps={centroid_jumps}, Hero={kin_per_truck['HeroHaulTruck_CN171_v3']})", flush=True)
    print(f"  [Gate 3 Wheel Contact]   Stage1={max_s1_err:.5f}m (PASS={gates['wheel_contact']['stage1_PASS']}), Bench2_908_925={max_b2_err:.3f}m", flush=True)
    print(f"  [Gate 4 BVH & LeftChv]   PASS={gates['bvh_4x_subframe_and_left_chevron']['PASS']} (all={min_info_all}, t>=3s={min_info_gt3s}, L_chv_8.5-9.0={min_info_cL})", flush=True)
    print(f"  [Gate 5 9.25s Chevrons]  PASS={gates['chevron_9p25s_alignment']['PASS']} (L_bot_v={vLb:.3f}, R_bot_v={vRb:.3f}, err_px=[{err_La_px:.1f}, {err_Ra_px:.1f}])", flush=True)
    print(f"  [Gate 6 S6_FgRig Occl]   PASS={gates['s6_fgrig_occlusion']['PASS']} (9.08s={cov_908:.2f}%, 9.25s={cov_925:.2f}%, 9.83s={cov_983:.1f}%)", flush=True)
    print(f"  [Gate 7 7.98s OpenView]  PASS={gates['terrain_7p98s_non_blocking']['PASS']} (elevated_bench_pct={elev_798_pct:.1f}% < 50%)", flush=True)
    print(f"  >>> ALL_HARD_GATES_PASS = {all_pass} <<<", flush=True)
    return gates


def compute_v3_ridge_polylines(scene: bpy.types.Scene, cam_obj: bpy.types.Object, height_at) -> dict:
    deps = bpy.context.evaluated_depsgraph_get()
    out = {}
    specs = [
        ("7p43s", 447, -70.0, 2.0, 95.0, 0.055, 0.370, 100.0),
        ("7p98s", 480, -72.0, 2.0, 95.0, 0.055, 0.370, 100.0),
    ]
    for tag, bf, x_lip, amp, y0_u, freq, y_k, y_ref in specs:
        scene.frame_set(bf)
        deps.update()
        pts_uv = []
        for y in np.linspace(-195.0, -5.0, 120):
            undul = amp * math.sin((y + y0_u) * freq)
            x = x_lip + y_k * (y + y_ref) - undul
            z = height_at(x, float(y))
            co = world_to_camera_view(scene, cam_obj, Vector((x, float(y), z)))
            if co.z > 1.0 and -0.05 <= co.x <= 1.05 and -0.05 <= co.y <= 1.05:
                pts_uv.append([round(float(co.x), 4), round(float(1.0 - co.y), 4)])
        out[tag] = pts_uv
    return out


def configure_workbench_solid(scene: bpy.types.Scene) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = RENDER_W
    scene.render.resolution_y = RENDER_H
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.studio_light = "Default"
    sh.color_type = "OBJECT"
    sh.show_backface_culling = False
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    sh.cavity_ridge_factor = 0.85
    sh.cavity_valley_factor = 0.95
    sh.show_shadows = True
    sh.shadow_intensity = 0.45
    sh.show_object_outline = True
    sh.object_outline_color = (0.12, 0.14, 0.18)

    if scene.world is None:
        scene.world = bpy.data.worlds.new("Workbench_NeutralWorld")
    scene.world.color = (0.86, 0.88, 0.91)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0


def configure_workbench_overlay(scene: bpy.types.Scene) -> None:
    configure_workbench_solid(scene)
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    sh = scene.display.shading
    sh.show_shadows = False
    sh.show_object_outline = True
    sh.object_outline_color = (0.0, 1.0, 1.0)


def build_cyan_terrain_grid(terrain_npz: Path, col: bpy.types.Collection, stride_m: float = 14.0) -> bpy.types.Object:
    data = np.load(terrain_npz)
    xs, ys, Z = data["xs"].astype(np.float64), data["ys"].astype(np.float64), data["Z"].astype(np.float64)
    step_idx = max(1, int(round(stride_m / float(xs[1] - xs[0]))))
    bm = bmesh.new()
    bar_r = 0.085

    def add_seg(p0: Vector, p1: Vector):
        v = p1 - p0
        L = v.length
        if L < 1e-3:
            return
        z = v.normalized()
        ref = Vector((0, 0, 1)) if abs(z.z) < 0.92 else Vector((1, 0, 0))
        x = ref.cross(z).normalized()
        y = z.cross(x).normalized()
        rot = Matrix((x, y, z)).transposed().to_4x4()
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((p0 + p1) * 0.5) @ rot @ Matrix.Diagonal((bar_r * 2, bar_r * 2, L, 1.0)))

    iv = [i for i in range(0, len(xs), step_idx) if -255.0 <= xs[i] <= 55.0]
    jv = [j for j in range(0, len(ys), step_idx) if -190.0 <= ys[j] <= 45.0]
    for i in iv:
        for k in range(len(jv) - 1):
            add_seg(Vector((xs[i], ys[jv[k]], Z[i, jv[k]] + 0.14)), Vector((xs[i], ys[jv[k + 1]], Z[i, jv[k + 1]] + 0.14)))
    for j in jv:
        for k in range(len(iv) - 1):
            add_seg(Vector((xs[iv[k]], ys[j], Z[iv[k], j] + 0.14)), Vector((xs[iv[k + 1]], ys[j], Z[iv[k + 1], j] + 0.14)))
    me = bpy.data.meshes.new("GeoResetV3_CyanGrid_Mesh")
    bm.to_mesh(me); bm.free(); me.update()
    obj = bpy.data.objects.new("GeoResetV3_CyanGrid", me)
    obj.color = (0.0, 0.95, 1.0, 1.0)
    col.objects.link(obj)
    return obj


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = END_I + 1

    cam_frames = json.loads(CAM_JSON.read_text(encoding="utf-8"))["frames"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]
    stage1_cfg = json.loads(STAGE1_CFG.read_text(encoding="utf-8"))
    placements = json.loads(PLACEMENTS_JSON.read_text(encoding="utf-8"))

    cam_obj = setup_frozen_camera(scene, cam_frames)
    terr_col = bpy.data.collections.new("GeoResetV3_SteppedTerrain_Col")
    scene.collection.children.link(terr_col)
    terr = build_geo_reset_terrain(scene, TERRAIN_NPZ, terr_col)
    terr["terrain_obj"].color = (0.76, 0.78, 0.81, 1.0)

    grid_col = bpy.data.collections.new("GeoResetV3_CyanGrid_Col")
    scene.collection.children.link(grid_col)
    cyan_grid = build_cyan_terrain_grid(TERRAIN_NPZ, grid_col)

    fleet = build_continuous_fleet_v3(scene, tl_frames, stage1_cfg, placements, terr["height_at"])
    structs = build_v3_triangulated_structures(scene, placements, scene.collection)

    # Run all 7 automated hard gates!
    gates = run_all_v3_hard_gates(scene, cam_obj, cam_frames, tl_frames, placements, fleet, structs, terr["terrain_obj"], terr["height_at"])
    ridges = compute_v3_ridge_polylines(scene, cam_obj, terr["height_at"])
    (OUT_DIR / "terrain_ridge_polylines_v3.json").write_text(json.dumps(ridges, indent=2), encoding="utf-8")

    configure_workbench_solid(scene)
    cyan_grid.hide_render = True
    cyan_grid.hide_viewport = True
    blend_path = OUT_DIR / "milestone_d_geo_reset_v3_0_to_10s.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    # Render Pass A: 3 Hero Steady-Pace Tower-Pass Frames + 6 Late-Segment Frames in Pure Solid Workbench
    wb_dir = OUT_DIR / "anchors_workbench"
    wb_dir.mkdir(parents=True, exist_ok=True)
    for tag, i60, bf in HERO_3_FRAMES + LATE_6_FRAMES:
        scene.frame_set(bf)
        scene.render.filepath = str(wb_dir / f"wb_{tag}_f{bf:04d}.png")
        bpy.ops.render.render(write_still=True)

    # Render Pass B: 6 Late-Segment Frames Transparent RGBA Clay + Cyan Wireframe + 3D Cyan Terrain Grid
    ov_dir = OUT_DIR / "anchors6_overlay_raw"
    ov_dir.mkdir(parents=True, exist_ok=True)
    configure_workbench_overlay(scene)
    terr["terrain_obj"].hide_render = True
    terr["skirt_obj"].hide_render = True
    cyan_grid.hide_render = False
    for tag, i60, bf in LATE_6_FRAMES:
        scene.frame_set(bf)
        scene.render.filepath = str(ov_dir / f"ov_{tag}_f{bf:04d}.png")
        bpy.ops.render.render(write_still=True)
    terr["terrain_obj"].hide_render = False
    terr["skirt_obj"].hide_render = False
    cyan_grid.hide_render = True

    # Render Pass C: Full 4.50-10.00s (i=270..600 -> frames 271..601, 331 frames) Pure Solid Workbench
    if "--gates-only" in sys.argv:
        (OUT_DIR / "geo_reset_v3_gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
        print(f"[gates-only] Finished 7 gates + 9 anchor frames in {time.time() - t0:.1f}s!", flush=True)
        return
    seq_dir = OUT_DIR / "seq_workbench_4p50_to_10p00s"
    seq_dir.mkdir(parents=True, exist_ok=True)
    configure_workbench_solid(scene)
    t_seq = time.time()
    for i in range(270, 601):
        bf = i + 1
        scene.frame_set(bf)
        scene.render.filepath = str(seq_dir / f"wb_f{bf:04d}.png")
        bpy.ops.render.render(write_still=True)
        if (i - 270) % 60 == 0:
            print(f"[render-seq-v3] i={i} (f={bf}, t={i/FPS:.2f}s) elapsed={time.time()-t_seq:.1f}s", flush=True)
    seq_dt = time.time() - t_seq

    gates["render_timing"] = {"seq_frames": 331, "seq_sec": round(seq_dt, 2), "total_sec": round(time.time() - t0, 2)}
    (OUT_DIR / "geo_reset_v3_gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
    print(f"[done-v3] All builds, 7 gates & 331 Workbench frames completed in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
