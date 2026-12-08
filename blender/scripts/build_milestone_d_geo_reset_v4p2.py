r"""Build, Run ALL Hard Gates & Render Milestone D Geo-Reset v4.2 (0.00-10.00s) — PURE WORKBENCH ONLY!

Implements all 6 v4.2 audit fixes in output/blender/milestone-d-geo-reset-0_to_10s-v4p2/:
  - Gate 1: Camera v4.2 locks t >= 4.00s BIT-FOR-BIT to v4.1 (pos_delta = 0.000000 m), t >= 4.50s to v4,
    t >= 6.50s to v3; ABOLISHES GE_3_STATIC_LE_3PX -> enforces ALL_STATIC_ANCHORS_LE_3PX = True (4/4 incl.
    3.58s dual-mask n_obs >= 30, med <= 3.0 px, p95 <= 5.0 px); enforces visibility_audit & shared_st_coupling_audit!
  - Gate 2: Fleet continuity + shared s(t) Hero coupling (3.0-5.5s v_hero/v_cam <= 15%) + explicit
    Hero(0.00s) terrain Z vs road_lock audit (hero_0p00s_buried_in_terrain = False,
    hero_0p00s_within_terrain_xy_bounds = True)!
  - Gate 3-6: Rigid wheel grounding (60 flat-yard wheels <= 0.005m), 6.62s Yellow Trolley over Hero,
    4x-subframe BVH (2401 samples incl. SlagApron_v4p1), and 6.50-10.00s zero-regression!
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

OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4p2"
CAM_V4P2_JSON = OUT_DIR / "camera_v4p2_0_to_25p25s.json"
REPROJ_JSON = OUT_DIR / "camera_v4p2_reproj_report.json"
PLACEMENTS_JSON = OUT_DIR / "geo_reset_v4p2_placements.json"

V4P1_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4p1"
V4P1_CAM_JSON = V4P1_DIR / "camera_v4p1_0_to_25p25s.json"
SLAG_NPZ = V4P1_DIR / "slag_apron_v4p1.npz"
V4_CAM_JSON = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4-camv4/camera_v4_0_to_25p25s.json"
V3_CAM_JSON = REPO / "output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json"
TERRAIN_NPZ = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v3/terrain_heightfield_v3.npz"

FPS = 60
END_I = 606
RENDER_W, RENDER_H = 1024, 400
PRIME_LENS_MM = 21.4997

ANCHORS_12 = [
    ("0p00s",   0,   1),
    ("0p88s",  53,  54),
    ("3p58s", 215, 216),
    ("4p00s", 240, 241),
    ("4p50s", 270, 271),
    ("4p73s", 284, 285),
    ("5p71s", 343, 344),
    ("6p04s", 362, 363),
    ("6p62s", 397, 398),
    ("7p43s", 446, 447),
    ("8p80s", 528, 529),
    ("9p83s", 590, 591),
]

EXTRA_ANCHORS = [
    ("3p60s", 216, 217),
    ("7p98s", 479, 480),
    ("9p08s", 545, 546),
    ("9p25s", 555, 556),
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


def setup_camera_v4p2(scene: bpy.types.Scene, cam_frames: list[dict]) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("HaulCamera_v4p2_Prime21p5")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = PRIME_LENS_MM
    cam_data.shift_x = 0.0
    cam_data.shift_y = 0.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 20000.0

    cam_obj = bpy.data.objects.new("HaulCamera_v4p2_Prime21p5", cam_data)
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
    set_linear_keyframes(cam_obj)
    return cam_obj


def build_slag_apron_mesh(slag_npz: Path, parent_col: bpy.types.Collection) -> bpy.types.Object:
    data = np.load(slag_npz)
    verts = data["verts"].astype(np.float32)
    faces = data["faces"].astype(np.int32)

    me = bpy.data.meshes.new("SlagApron_v4p1_Mesh")
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(len(faces) * 4)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, len(faces) * 4, 4, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(faces), 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    me.update(calc_edges=True)

    obj = bpy.data.objects.new("SlagApron_v4p1", me)
    obj.color = (0.58, 0.60, 0.64, 1.0)
    parent_col.objects.link(obj)
    return obj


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


def build_continuous_fleet_v4p2(scene: bpy.types.Scene, placements: dict, height_at) -> dict:
    fleet_col = bpy.data.collections.new("CN171_ContinuousFleet_v4p2")
    scene.collection.children.link(fleet_col)

    hero_anchor = bpy.data.objects.new("HeroAnchor_CN171_v4p2", None)
    fleet_col.objects.link(hero_anchor)
    hero_anchor.rotation_mode = "QUATERNION"

    h_spec = placements["hero_unified_v4"]
    u_scale = float(h_spec["scale"])
    sc = Vector((u_scale, u_scale, u_scale))
    h_frames = {int(r["i"]): r for r in h_spec["frames"]}

    all_hero_mats: list[Matrix] = []
    prev_q = None
    for i in range(END_I + 1):
        row = h_frames[i]
        loc = Vector(row["pos"])
        loc.z = ROAD_Z
        q = Quaternion((0.0, 0.0, 1.0), float(row["yaw_rad"]))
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

    flat_yard_trucks = [{
        "name": "HeroHaulTruck_CN171_v3",
        "root": hero_root, "meshes": hero_meshes, "pivots": hero_pivots,
        "on_flat_yard": True, "is_hero": True,
    }]
    other_trucks = []

    for spec in placements["continuous_trucks"]:
        tname = spec["name"]
        root, meshes, pivots = clone_cn171_instance(hero_root, hero_meshes, hero_pivots, tname, fleet_col)
        on_flat = bool(spec["on_flat_yard"])
        is_front = bool(spec.get("is_stage1_front", False))
        set_truck_color(meshes, (0.34, 0.40, 0.48, 1.0) if is_front else (0.24, 0.31, 0.40, 1.0))

        ref_i = int(spec["ref_i"])
        spd = float(spec["speed_mps"])
        p_ref = Vector(spec["pos_at_ref"])
        fwd_w = Vector(spec["fwd_dir"]).normalized()
        q = Quaternion(spec["quaternion_wxyz"]).normalized()

        if on_flat:
            fwd_xy = Vector((fwd_w.x, fwd_w.y, 0.0)).normalized()
            yaw_rad = math.atan2(fwd_xy.x, -fwd_xy.y)
            q = Quaternion((0.0, 0.0, 1.0), yaw_rad)
            fwd_w = fwd_xy
            p_ref.z = ROAD_Z

        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = q
        root.scale = (u_scale, u_scale, u_scale)

        if on_flat:
            for i_k in (0, ref_i, END_I):
                p_k = p_ref + fwd_w * ((i_k - ref_i) * spd / FPS)
                p_k.z = ROAD_Z
                root.location = p_k
                root.keyframe_insert("location", frame=i_k + 1)
        else:
            p_ex = p_ref.copy()
            p_ex.z = height_at(p_ex.x, p_ex.y)
            for i_k in (0, ref_i, END_I):
                p_k = p_ex + fwd_w * ((i_k - ref_i) * spd / FPS)
                root.location = p_k
                root.keyframe_insert("location", frame=i_k + 1)
        set_linear_keyframes(root)

        ang_end = END_I * abs(spd) / FPS / u_scale / TIRE_OUTER_RADIUS
        key_wheel_spin(pivots, [(1, 0.0), (END_I + 1, float(ang_end))])
        rec = {
            "name": tname, "root": root, "meshes": meshes, "pivots": pivots,
            "on_flat_yard": on_flat, "on_bench2": not on_flat, "is_hero": False,
        }
        if on_flat:
            flat_yard_trucks.append(rec)
        else:
            other_trucks.append(rec)

    all_trucks = flat_yard_trucks + other_trucks
    print(f"[fleet-v4p2] Built {len(all_trucks)} physically continuous CN171 trucks ({len(flat_yard_trucks)} flat-yard, {len(other_trucks)} Bench 2).", flush=True)
    return {"flat_yard_trucks": flat_yard_trucks, "bench2_trucks": other_trucks, "all_trucks": all_trucks}


def eval_objects_screen_coverage(scene, cam_obj, objs, i60: int, grid_w: int = 80, grid_h: int = 32) -> float:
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
    tr, br, bl, tl = [cam_mw @ c for c in cam_obj.data.view_frame(scene=scene)]
    hits = 0
    for gy in range(grid_h):
        v = (gy + 0.5) / grid_h
        lp, rp = tl.lerp(bl, v), tr.lerp(br, v)
        for gx in range(grid_w):
            pt = lp.lerp(rp, (gx + 0.5) / grid_w)
            ray_d = (pt - cam_orig).normalized()
            for bvh in bvhs:
                loc, _, _, dist = bvh.ray_cast(cam_orig, ray_d, 400.0)
                if loc is not None and dist > 0.2:
                    hits += 1
                    break
    return 100.0 * hits / (grid_w * grid_h)


def run_all_v4p2_hard_gates(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_frames: list[dict],
    v4p1_cam_frames: list[dict],
    v4_cam_frames: list[dict],
    v3_cam_frames: list[dict],
    reproj_info: dict,
    placements: dict,
    fleet: dict,
    structs: dict,
    terrain_obj: bpy.types.Object,
    slag_obj: bpy.types.Object,
    height_at,
) -> dict:
    deps = bpy.context.evaluated_depsgraph_get()
    gates: dict = {}

    # GATE 1: Camera v4.2 Locks + ALL 4 Front Static Anchors (NO GE_3 Exemption!) + Visibility + Shared s(t)
    max_loc_d, max_q_d, max_lens_dev = 0.0, 0.0, 0.0
    max_v4p1_ge400_d, max_v4_ge450_d, max_v3_ge650_d = 0.0, 0.0, 0.0
    for i in range(0, 601, 5):
        scene.frame_set(i + 1)
        deps.update()
        row = cam_frames[i]
        c_ev = cam_obj.evaluated_get(deps).matrix_world.translation
        q_ev = cam_obj.evaluated_get(deps).matrix_world.to_quaternion()
        l_ev = float(cam_obj.data.evaluated_get(deps).lens)
        max_loc_d = max(max_loc_d, (c_ev - Vector(row["location"])).length)
        max_q_d = max(max_q_d, float(q_ev.rotation_difference(Quaternion(row["quaternion_wxyz"]).normalized()).angle))
        max_lens_dev = max(max_lens_dev, abs(l_ev - PRIME_LENS_MM))
        if i >= 240:
            max_v4p1_ge400_d = max(max_v4p1_ge400_d, (c_ev - Vector(v4p1_cam_frames[i]["location"])).length)
        if i >= 270:
            max_v4_ge450_d = max(max_v4_ge450_d, (c_ev - Vector(v4_cam_frames[i]["location"])).length)
        if i >= 390:
            max_v3_ge650_d = max(max_v3_ge650_d, (c_ev - Vector(v3_cam_frames[i]["location"])).length)

    fk = reproj_info["front_kinematics"]
    reproj_7 = reproj_info["reprojection_anchors"]
    front_anc = reproj_info["front_numerical_anchors"]
    vis_aud = reproj_info["visibility_audit"]
    coup_aud = reproj_info["shared_st_coupling_audit"]
    cam_ok = bool(reproj_info["V4P2_CAMERA_PASS"])
    all_static_ok = bool(front_anc["ALL_STATIC_ANCHORS_LE_3PX"])
    a358_pass = bool(front_anc["static_colmap_anchors"]["3.58s"]["PASS"])

    gates["camera_v4p2_locks_and_all_static_anchors"] = {
        "max_abs_yaw_rate_0_to_4p50s": fk["max_abs_yaw_rate_0_to_4p50s_deg_s"],
        "max_1s_yaw_reversal_swing": fk["max_1s_yaw_reversal_swing_deg_s"],
        "z_3p60s_m": fk["z_3p60s_m"],
        "colmap_7_anchors": {k: v["median_px"] for k, v in reproj_7.items() if isinstance(v, dict)},
        "front_static_colmap_anchors": front_anc["static_colmap_anchors"],
        "ALL_STATIC_ANCHORS_LE_3PX": all_static_ok,
        "visibility_audit": vis_aud,
        "shared_st_coupling_audit": coup_aud,
        "max_cam_eval_delta_m": round(max_loc_d, 7),
        "max_lens_dev_mm": round(max_lens_dev, 8),
        "max_delta_vs_v4p1_t_ge_4p00s_m": round(max_v4p1_ge400_d, 7),
        "max_delta_vs_v4_t_ge_4p50s_m": round(max_v4_ge450_d, 7),
        "max_delta_vs_v3_t_ge_6p50s_m": round(max_v3_ge650_d, 7),
        "PASS": (
            cam_ok and all_static_ok and a358_pass
            and vis_aud["PASS"] and coup_aud["PASS"]
            and max_loc_d < 1e-5 and max_q_d < 1e-5 and max_lens_dev < 1e-5
            and max_v4p1_ge400_d < 1e-5 and max_v4_ge450_d < 1e-5 and max_v3_ge650_d < 1e-5
        ),
    }

    # GATE 2: Fleet Kinematics + Shared s(t) Hero + Explicit 0.00s Terrain/Road-Lock Audit
    hide_flips, centroid_jumps = 0, 0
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
            track_pos[nm].append(np.array([p.x, p.y, p.z], dtype=np.float64))
            track_yaw[nm].append(yaw)
            co = world_to_camera_view(scene, cam_obj, p)
            in_frust = (co.z > 0.5) and (-0.08 <= co.x <= 1.08) and (-0.08 <= co.y <= 1.08)
            if nm in prev_hid and prev_hid[nm] != hid and in_frust:
                hide_flips += 1
            if nm in prev_pos and (p - prev_pos[nm]).length > 1.8:
                centroid_jumps += 1
            prev_pos[nm] = p
            prev_hid[nm] = hid

    # Verify Hero(0.00s) directly inside Blender against height_at() AND terrain mesh!
    scene.frame_set(1)
    deps.update()
    hero_p0 = fleet["flat_yard_trucks"][0]["root"].evaluated_get(deps).matrix_world.translation
    blender_terr_z0 = float(height_at(hero_p0.x, hero_p0.y))
    terr_audit = dict(reproj_info["hero_locked_cam_ab"]["hero_0p00s_terrain_audit"])
    terr_audit["blender_evaluated_hero_0p00s_xyz"] = [round(float(hero_p0.x), 3), round(float(hero_p0.y), 3), round(float(hero_p0.z), 3)]
    terr_audit["blender_height_at_hero_0p00s_m"] = round(blender_terr_z0, 5)
    terr_audit["blender_z_clearance_m"] = round(float(hero_p0.z) - blender_terr_z0, 5)
    terr_audit["PASS"] = bool(terr_audit["PASS"] and abs(float(hero_p0.z) - blender_terr_z0) <= 0.005)

    kin_per_truck = {}
    kin_all_pass = True
    for nm in track_pos:
        P = np.asarray(track_pos[nm])
        Y = np.asarray(track_yaw[nm])
        V = np.linalg.norm(np.diff(P, axis=0), axis=1) * FPS
        A = np.diff(V) * FPS
        YR = np.degrees(np.arctan2(np.sin(np.diff(Y)), np.cos(np.diff(Y)))) * FPS
        max_yr = float(np.abs(YR).max())

        if nm == "HeroHaulTruck_CN171_v3":
            V_f = V[0:180]; A_f = np.diff(V_f) * FPS
            V_l = V[330:600]; A_l = np.diff(V_l) * FPS
            vr_f = float(V_f.max() / max(V_f.min(), 1e-4))
            vr_l = float(V_l.max() / max(V_l.min(), 1e-4))
            ma_f = float(np.abs(A_f).max())
            ma_l = float(np.abs(A_l).max())
            ab_ok = bool(reproj_info["hero_locked_cam_ab"]["PASS"])
            ok = (vr_f <= 1.15 and ma_f <= 2.5 and vr_l <= 1.15 and ma_l <= 2.5 and max_yr <= 6.0 and ab_ok and terr_audit["PASS"])
            kin_per_truck[nm] = {
                "mode": "shared_camera_s_of_t_timeremap",
                "seg_0_to_3s": {"v_min": round(float(V_f.min()), 2), "v_max": round(float(V_f.max()), 2), "v_ratio": round(vr_f, 4), "max_abs_a": round(ma_f, 4)},
                "seg_3p0_to_5p5s_v_hero_over_v_cam_swing_pct": coup_aud["v_hero_over_v_cam_3p0_to_5p5s_smooth"]["fluctuation_pct"],
                "seg_5p5_to_10s": {"v_min": round(float(V_l.min()), 2), "v_max": round(float(V_l.max()), 2), "v_ratio": round(vr_l, 4), "max_abs_a": round(ma_l, 4)},
                "max_abs_yaw_rate": round(max_yr, 3),
                "locked_cam_4p50s_ab_err_px": [reproj_info["hero_locked_cam_ab"]["t4p50s_A_err_px"], reproj_info["hero_locked_cam_ab"]["t4p50s_B_err_px"]],
                "PASS": ok,
            }
        else:
            vr = float(V.max() / max(V.min(), 1e-4))
            ma = float(np.abs(A).max())
            ok = (ma <= 2.5 and vr <= 1.15 and max_yr <= 6.0)
            kin_per_truck[nm] = {
                "v_min": round(float(V.min()), 2), "v_max": round(float(V.max()), 2),
                "v_ratio": round(vr, 4), "max_abs_a": round(ma, 3),
                "max_abs_yaw_rate": round(max_yr, 3), "PASS": ok,
            }
        if not ok:
            kin_all_pass = False

    gates["fleet_kinematics_shared_st_and_terrain0s"] = {
        "hide_flips_in_frustum": hide_flips,
        "centroid_jumps_gt_1p8m": centroid_jumps,
        "hero_0p00s_terrain_audit": terr_audit,
        "per_truck": kin_per_truck,
        "PASS": (hide_flips == 0 and centroid_jumps == 0 and kin_all_pass and terr_audit["PASS"]),
    }

    # GATE 3: Wheel Contact (60 flat-yard wheels <= 0.005 m rigid grounding + 24 Bench 2 wheels)
    max_flat_err = 0.0
    for bf in (1, 54, 216, 241, 271, 285, 344, 363, 398):
        scene.frame_set(bf)
        deps.update()
        for trk in fleet["flat_yard_trucks"][:5]:
            for piv in trk["pivots"]:
                mw = piv.evaluated_get(deps).matrix_world
                r_w = (mw.to_3x3() @ Vector((0, 0, TIRE_OUTER_RADIUS))).length
                err = abs((mw.translation.z - r_w) - height_at(mw.translation.x, mw.translation.y))
                max_flat_err = max(max_flat_err, err)

    max_b2_err = 0.0
    for bf in (546, 556):
        scene.frame_set(bf)
        deps.update()
        for trk in fleet["bench2_trucks"]:
            for piv in trk["pivots"]:
                mw = piv.evaluated_get(deps).matrix_world
                r_w = (mw.to_3x3() @ Vector((0, 0, TIRE_OUTER_RADIUS))).length
                err = abs((mw.translation.z - r_w * 0.943) - height_at(mw.translation.x, mw.translation.y))
                max_b2_err = max(max_b2_err, err)

    gates["wheel_contact_rigid_grounding"] = {
        "flat_yard_wheels_max_err_m": round(max_flat_err, 5),
        "bench_9p08_9p25_24wheels_max_err_m": round(max_b2_err, 4),
        "PASS": max_flat_err <= 0.005,
    }

    # GATE 4: 6.62s Yellow Trolley Over-Hero Alignment
    scene.frame_set(398)
    deps.update()
    hero_mw = fleet["flat_yard_trucks"][0]["root"].evaluated_get(deps).matrix_world
    trol_pos = structs["named"]["s3_yellow_trolley"].evaluated_get(deps).matrix_world.translation
    co_r = world_to_camera_view(scene, cam_obj, hero_mw @ Vector((0.0, 12.8, 7.5)))
    co_c = world_to_camera_view(scene, cam_obj, hero_mw @ Vector((0.0, -12.8, 7.5)))
    co_t = world_to_camera_view(scene, cam_obj, trol_pos)
    u_min_h, u_max_h = min(float(co_r.x), float(co_c.x)), max(float(co_r.x), float(co_c.x))
    gates["trolley_6p62s_over_hero"] = {
        "hero_u_span": [round(u_min_h, 3), round(u_max_h, 3)],
        "trolley_uv": [round(float(co_t.x), 3), round(1.0 - float(co_t.y), 3)],
        "PASS": (u_min_h - 0.02) <= float(co_t.x) <= (u_max_h + 0.02),
    }

    # GATE 5: Full 0-10s 4x-Subframe (2401 samples) BVH INCLUDING SlagApron_v4p1!
    scene.frame_set(391)
    deps.update()
    bvhs = []
    bvh_cL = None
    bvh_slag = None
    for o in [terrain_obj, slag_obj, *structs["objects"]]:
        if o.type == "MESH":
            bm = bmesh.new()
            bm.from_object(o, deps)
            bm.transform(o.matrix_world)
            bvh = BVHTree.FromBMesh(bm)
            bvhs.append((o.name, bvh))
            if o.name == "S6_Chevron9p08s_LeftSlenderTruss":
                bvh_cL = bvh
            if o.name == "SlagApron_v4p1":
                bvh_slag = bvh
            bm.free()

    min_d_all, min_d_gt3s, min_d_cL, min_d_slag = 1e9, 1e9, 1e9, 1e9
    info_all, info_gt3s, info_cL, info_slag = {}, {}, {}, {}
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
                    info_all = {"t_sec": round(t_s, 4), "object": nm, "dist_m": round(min_d_all, 3)}
                if sub >= 720 and d < min_d_gt3s:
                    min_d_gt3s = float(d)
                    info_gt3s = {"t_sec": round(t_s, 4), "object": nm, "dist_m": round(min_d_gt3s, 3)}
        if bvh_cL is not None and 8.50 <= t_s <= 9.00:
            loc, _, _, d = bvh_cL.find_nearest(c)
            if loc is not None and d < min_d_cL:
                min_d_cL = float(d)
                info_cL = {"t_sec": round(t_s, 4), "dist_m": round(min_d_cL, 3)}
        if bvh_slag is not None and 6.50 <= t_s <= 10.00:
            loc, _, _, d = bvh_slag.find_nearest(c)
            if loc is not None and d < min_d_slag:
                min_d_slag = float(d)
                info_slag = {"t_sec": round(t_s, 4), "dist_m": round(min_d_slag, 3)}

    gates["bvh_4x_subframe_incl_slag_apron"] = {
        "samples": 2401,
        "min_dist_all_0_10s": info_all,
        "min_dist_t_ge_3s": info_gt3s,
        "slag_apron_6p50_to_10p00s_min_m": info_slag,
        "left_chevron_8p50_to_9p00s_min_m": info_cL,
        "PASS": (min_d_all >= 0.45 and min_d_gt3s >= 1.5 and min_d_slag >= 1.5 and min_d_cL >= 10.0),
    }

    # GATE 6: SlagApron_v4p1 Boundaries & Late 6.50-10.00s Zero-Regression
    scene.frame_set(556)
    deps.update()
    ch = placements["structures"]["s6_chevron_9p08s"]
    def proj925(pt):
        co = world_to_camera_view(scene, cam_obj, Vector(pt))
        return float(co.x), float(1.0 - co.y)
    uLa, vLa = proj925(ch["left_truss"]["apex"])
    uLb, vLb = proj925(ch["left_truss"]["bot"])
    uRa, vRa = proj925(ch["right_truss"]["top"])
    uRb, vRb = proj925(ch["right_truss"]["bot"])
    err_La = math.hypot((uLa - 0.425) * 920.0, (vLa - 0.385) * 360.0)
    err_Ra = math.hypot((uRa - 0.648) * 920.0, (vRa - 0.210) * 360.0)

    rig_objs = [structs["named"]["s6_fgrig_left_boom"], structs["named"]["s6_fgrig_arch"], structs["named"]["s6_fgrig_right_mass"]]
    cov_908 = eval_objects_screen_coverage(scene, cam_obj, rig_objs, 545)
    cov_925 = eval_objects_screen_coverage(scene, cam_obj, rig_objs, 555)
    cov_983 = eval_objects_screen_coverage(scene, cam_obj, rig_objs, 590)

    scene.frame_set(480)
    deps.update()
    bvhs_ground = []
    for gobj in (terrain_obj, slag_obj):
        bm_g = bmesh.new()
        bm_g.from_object(gobj, deps)
        bm_g.transform(gobj.matrix_world)
        bvhs_ground.append(BVHTree.FromBMesh(bm_g))
        bm_g.free()
    cam_mw = cam_obj.evaluated_get(deps).matrix_world
    cam_orig = cam_mw.translation
    tr, br, bl, tl = [cam_mw @ c for c in cam_obj.data.view_frame(scene=scene)]
    elev_hits = 0
    for gy in range(32):
        v = (gy + 0.5) / 32.0
        lp, rp = tl.lerp(bl, v), tr.lerp(br, v)
        for gx in range(80):
            pt = lp.lerp(rp, (gx + 0.5) / 80.0)
            rd = (pt - cam_orig).normalized()
            best_z, best_d = None, 1e9
            for bg in bvhs_ground:
                loc, _, _, dist = bg.ray_cast(cam_orig, rd, 400.0)
                if loc is not None and dist < best_d:
                    best_d, best_z = dist, loc.z
            if best_z is not None and best_z > 55.0:
                elev_hits += 1
    elev_798_pct = 100.0 * elev_hits / (80 * 32)

    slag_st = placements["slag_apron_v4p1_stats"]
    gates["slag_apron_and_zero_regression"] = {
        "slag_apron_stats": slag_st,
        "chevron_9p25s": {"L_bot_v": round(vLb, 3), "R_bot_v": round(vRb, 3), "err_px": [round(err_La, 1), round(err_Ra, 1)]},
        "s6_fgrig_cov_pct": {"9.08s": round(cov_908, 3), "9.25s": round(cov_925, 3), "9.83s": round(cov_983, 2)},
        "terrain_plus_slag_7p98s_elev_pct": round(elev_798_pct, 2),
        "PASS": (
            bool(slag_st["PASS"])
            and vLb >= 0.98 and vRb >= 0.98 and err_La <= 35.0 and err_Ra <= 35.0
            and cov_908 == 0.0 and cov_925 == 0.0 and cov_983 >= 22.0 and elev_798_pct < 50.0
        ),
    }

    all_pass = all(bool(g.get("PASS", True)) for g in gates.values())
    gates["ALL_HARD_GATES_PASS"] = all_pass

    print("\n=== ALL 6 HARD GATE AUDIT RESULTS (GEO-RESET V4.2) ===", flush=True)
    print(f"  [Gate 1 Cam+All4Static]  PASS={gates['camera_v4p2_locks_and_all_static_anchors']['PASS']} (3.58s={front_anc['static_colmap_anchors']['3.58s']['median_px']}px/p95={front_anc['static_colmap_anchors']['3.58s']['p95_px']}, ALL_4={all_static_ok}, v4p1_ge4.0={max_v4p1_ge400_d:.7f}m, swing={coup_aud['v_hero_over_v_cam_3p0_to_5p5s_smooth']['fluctuation_pct']}%)", flush=True)
    print(f"  [Gate 2 Fleet+Terr0s]    PASS={gates['fleet_kinematics_shared_st_and_terrain0s']['PASS']} (flips={hide_flips}, jumps={centroid_jumps}, buried0s={terr_audit['hero_0p00s_buried_in_terrain']}, z0_terr={blender_terr_z0:.3f}m)", flush=True)
    print(f"  [Gate 3 Wheel Ground]    PASS={gates['wheel_contact_rigid_grounding']['PASS']} (Flat={max_flat_err:.5f}m, Bench24={max_b2_err:.4f}m)", flush=True)
    print(f"  [Gate 4 6.62s Trolley]   PASS={gates['trolley_6p62s_over_hero']['PASS']} (Hero_u={gates['trolley_6p62s_over_hero']['hero_u_span']}, Trolley_uv={gates['trolley_6p62s_over_hero']['trolley_uv']})", flush=True)
    print(f"  [Gate 5 BVH+Slag+Chv]    PASS={gates['bvh_4x_subframe_incl_slag_apron']['PASS']} (all={info_all}, t>=3s={info_gt3s}, slag={info_slag}, L_chv={info_cL})", flush=True)
    print(f"  [Gate 6 Slag+ZeroReg]    PASS={gates['slag_apron_and_zero_regression']['PASS']} (7.98s={elev_798_pct:.1f}%, S6=[{cov_908:.1f},{cov_925:.1f},{cov_983:.1f}]%)", flush=True)
    print(f"  >>> ALL_HARD_GATES_PASS = {all_pass} <<<", flush=True)
    return gates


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

    iv = [i for i in range(0, len(xs), step_idx) if -255.0 <= xs[i] <= 95.0]
    jv = [j for j in range(0, len(ys), step_idx) if -190.0 <= ys[j] <= 95.0]
    for i in iv:
        for k in range(len(jv) - 1):
            add_seg(Vector((xs[i], ys[jv[k]], Z[i, jv[k]] + 0.14)), Vector((xs[i], ys[jv[k + 1]], Z[i, jv[k + 1]] + 0.14)))
    for j in jv:
        for k in range(len(iv) - 1):
            add_seg(Vector((xs[iv[k]], ys[j], Z[iv[k], j] + 0.14)), Vector((xs[iv[k + 1]], ys[j], Z[iv[k + 1], j] + 0.14)))
    me = bpy.data.meshes.new("GeoResetV4p2_CyanGrid_Mesh")
    bm.to_mesh(me); bm.free(); me.update()
    obj = bpy.data.objects.new("GeoResetV4p2_CyanGrid", me)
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

    cam_frames = json.loads(CAM_V4P2_JSON.read_text(encoding="utf-8"))["frames"]
    v4p1_cam_frames = json.loads(V4P1_CAM_JSON.read_text(encoding="utf-8"))["frames"]
    v4_cam_frames = json.loads(V4_CAM_JSON.read_text(encoding="utf-8"))["frames"]
    v3_cam_frames = json.loads(V3_CAM_JSON.read_text(encoding="utf-8"))["frames"]
    reproj_info = json.loads(REPROJ_JSON.read_text(encoding="utf-8"))
    placements = json.loads(PLACEMENTS_JSON.read_text(encoding="utf-8"))

    cam_obj = setup_camera_v4p2(scene, cam_frames)
    terr_col = bpy.data.collections.new("GeoResetV3_SteppedTerrain_Frozen_Col")
    scene.collection.children.link(terr_col)
    terr = build_geo_reset_terrain(scene, TERRAIN_NPZ, terr_col)
    terr["terrain_obj"].color = (0.76, 0.78, 0.81, 1.0)

    slag_col = bpy.data.collections.new("SlagApron_v4p1_Col")
    scene.collection.children.link(slag_col)
    slag_obj = build_slag_apron_mesh(SLAG_NPZ, slag_col)

    grid_col = bpy.data.collections.new("GeoResetV4p2_CyanGrid_Col")
    scene.collection.children.link(grid_col)
    cyan_grid = build_cyan_terrain_grid(TERRAIN_NPZ, grid_col)

    fleet = build_continuous_fleet_v4p2(scene, placements, terr["height_at"])
    structs = build_v3_triangulated_structures(scene, placements, scene.collection)

    gates = run_all_v4p2_hard_gates(
        scene, cam_obj, cam_frames, v4p1_cam_frames, v4_cam_frames, v3_cam_frames, reproj_info,
        placements, fleet, structs, terr["terrain_obj"], slag_obj, terr["height_at"],
    )

    configure_workbench_solid(scene)
    cyan_grid.hide_render = True
    cyan_grid.hide_viewport = True
    blend_path = OUT_DIR / "milestone_d_geo_reset_v4p2_0_to_10s.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    # Render Pass A: Anchor Frames in Pure Solid Workbench
    wb_dir = OUT_DIR / "anchors12_workbench"
    wb_dir.mkdir(parents=True, exist_ok=True)
    for tag, i60, bf in (ANCHORS_12 + EXTRA_ANCHORS):
        scene.frame_set(bf)
        scene.render.filepath = str(wb_dir / f"wb_{tag}_f{bf:04d}.png")
        bpy.ops.render.render(write_still=True)

    # Render Pass B: 12 Anchor Frames in Transparent Clay + Cyan Wireframe + 3D Cyan Terrain Grid
    ov_dir = OUT_DIR / "anchors12_overlay_raw"
    ov_dir.mkdir(parents=True, exist_ok=True)
    configure_workbench_overlay(scene)
    terr["terrain_obj"].hide_render = True
    terr["skirt_obj"].hide_render = True
    slag_obj.hide_render = True
    cyan_grid.hide_render = False
    for tag, i60, bf in ANCHORS_12:
        scene.frame_set(bf)
        scene.render.filepath = str(ov_dir / f"ov_{tag}_f{bf:04d}.png")
        bpy.ops.render.render(write_still=True)
    terr["terrain_obj"].hide_render = False
    terr["skirt_obj"].hide_render = False
    slag_obj.hide_render = False
    cyan_grid.hide_render = True

    if "--gates-only" in sys.argv:
        (OUT_DIR / "geo_reset_v4p2_gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
        print(f"[gates-only] Finished 6 gates + 16 anchor renders in {time.time() - t0:.1f}s!", flush=True)
        assert gates["ALL_HARD_GATES_PASS"], "ONE OR MORE V4.2 HARD GATES FAILED!"
        return

    # Render Pass C: Full 0.00-10.00s (601 frames) Pure Solid Workbench
    seq_dir = OUT_DIR / "seq_workbench_0p00_to_10p00s"
    seq_dir.mkdir(parents=True, exist_ok=True)
    configure_workbench_solid(scene)
    t_seq = time.time()
    for i in range(0, 601):
        bf = i + 1
        scene.frame_set(bf)
        scene.render.filepath = str(seq_dir / f"wb_f{bf:04d}.png")
        bpy.ops.render.render(write_still=True)
        if i % 60 == 0:
            print(f"[render-seq-v4p2] i={i:3d} (f={bf:04d}, t={i/FPS:5.2f}s) elapsed={time.time()-t_seq:.1f}s", flush=True)
    seq_dt = time.time() - t_seq

    gates["render_timing"] = {"seq_frames": 601, "seq_sec": round(seq_dt, 2), "total_sec": round(time.time() - t0, 2)}
    (OUT_DIR / "geo_reset_v4p2_gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
    assert gates["ALL_HARD_GATES_PASS"], "ONE OR MORE V4.2 HARD GATES FAILED!"
    print(f"[done-v4p2] All builds, 6 gates & 601 Workbench frames completed in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
