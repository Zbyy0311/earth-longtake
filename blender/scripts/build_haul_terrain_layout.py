"""Build, audit, and render Milestone C Stage 2: 0.00-25.25s unified continuous haul terrain + macro structural blockout."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import build_stage1_layout_v2 as s1v2
import import_layout_timeline as bridge_import
from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, build_hero_haul_truck
from slib.haul_terrain_layout import build_macro_blockouts, build_unified_terrain_mesh

FPS = 60
HAUL_END_FRAME_EXCL = 1515      # 0.00-25.25s = 1515 frames (Blender f1..f1515)
HAUL_FROZEN_CAM_FRAMES = 1575   # 0.00-26.25s = 1575 frames in bridge timeline
STAGE1_FRAMES = 360
AUDIT_WIDTH, AUDIT_HEIGHT = 920, 360
FULL_WIDTH, FULL_HEIGHT = 1024, 400
CAM_FIELDS = s1v2.CAM_FIELDS

BRIDGE_DIR = REPO / "output/bridge/v2-full-cam-r7"
V3_CAM_JSON = REPO / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json"
STAGE1_CALIB_JSON = SCRIPTS / "stage1_calib_v3.json"
OUT_DIR = REPO / "output/blender/milestone-c-haul-terrain-layout"

ANCHORS_10 = [
    ("0p88s", 53),
    ("4p73s", 284),
    ("5p50s", 330),
    ("9p08s", 545),
    ("12p50s", 750),
    ("14p08s", 845),
    ("15p50s", 930),
    ("16p50s", 990),
    ("20p50s", 1230),
    ("24p50s", 1470),
]
EXTRA_OVERLAY = [
    ("14p67s", 880),
    ("14p87s", 892),
]


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=Path, default=BRIDGE_DIR)
    parser.add_argument("--v3-cam", type=Path, default=V3_CAM_JSON)
    parser.add_argument("--stage1-calib", type=Path, default=STAGE1_CALIB_JSON)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--mode", choices=("anchors", "full"), default="anchors")
    return parser.parse_args(argv)


def build_merged_frozen_camera(timeline: dict, v3_cam_data: dict) -> list[dict]:
    """Merge Stage 1 frozen v3 camera (i in [0, 360)) + bridge frozen haul camera (i in [360, 1575))."""
    v3_frames = v3_cam_data["frames"]
    assert len(v3_frames) == STAGE1_FRAMES
    merged = []
    for i in range(HAUL_FROZEN_CAM_FRAMES):
        row = timeline["frames"][i]
        assert "haul" in row["cameras"], f"Missing haul camera at i={i}"
        if i < STAGE1_FRAMES:
            src = v3_frames[i]
            cam = {field: src[field] for field in CAM_FIELDS}
        else:
            src = row["cameras"]["haul"]
            cam = {field: src[field] for field in CAM_FIELDS}
        merged.append({"i": i, "frame": i + 1, "t": i / FPS, "cam": cam})
    return merged


def key_merged_camera(camera: bpy.types.Object, merged_cam: list[dict]) -> None:
    camera.animation_data_clear()
    camera.data.animation_data_clear()
    prev_q = None
    for row in merged_cam:
        cam = row["cam"]
        f = row["frame"]
        q = Quaternion(cam["quaternion_wxyz"])
        if prev_q is not None and prev_q.dot(q) < 0.0:
            q = -q
        prev_q = q
        camera.location = cam["location"]
        camera.rotation_quaternion = q
        camera.keyframe_insert(data_path="location", frame=f)
        camera.keyframe_insert(data_path="rotation_quaternion", frame=f)
        for field in CAM_FIELDS[2:]:
            setattr(camera.data, field, cam[field])
            camera.data.keyframe_insert(data_path=field, frame=f)
    bridge_import.set_all_keyframes_linear(camera)
    bridge_import.set_all_keyframes_linear(camera.data)


def audit_camera_zero_regression(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    merged_cam: list[dict],
    timeline: dict,
    v3_cam_data: dict,
) -> dict:
    """Verify exact maxDelta == 0.0 on merged JSON + evaluated Blender camera across 0.00-26.25s."""
    max_json_v3 = 0.0
    max_json_bridge = 0.0
    for i in range(HAUL_FROZEN_CAM_FRAMES):
        actual = merged_cam[i]["cam"]
        ref = v3_cam_data["frames"][i] if i < STAGE1_FRAMES else timeline["frames"][i]["cameras"]["haul"]
        for field in CAM_FIELDS:
            diff = float(np.max(np.abs(np.asarray(actual[field]) - np.asarray(ref[field]))))
            if i < STAGE1_FRAMES:
                max_json_v3 = max(max_json_v3, diff)
            else:
                max_json_bridge = max(max_json_bridge, diff)

    # Also verify Blender evaluated keyframes match merged_cam within float32 precision
    max_bl_loc = 0.0
    max_bl_quat = 0.0
    max_bl_lens = 0.0
    sample_indices = sorted(set(list(range(0, HAUL_FROZEN_CAM_FRAMES, 15)) + [0, 53, 284, 330, 359, 360, 545, 750, 845, 880, 892, 930, 990, 1230, 1470, 1514, 1574]))
    for i in sample_indices:
        scene.frame_set(i + 1)
        ref = merged_cam[i]["cam"]
        max_bl_loc = max(max_bl_loc, float((Vector(ref["location"]) - camera.location).length))
        q_ref = Quaternion(ref["quaternion_wxyz"]).normalized()
        q_act = camera.rotation_quaternion.normalized()
        if q_ref.dot(q_act) < 0.0:
            q_act = -q_act
        max_bl_quat = max(max_bl_quat, float(max(abs(a - b) for a, b in zip(q_ref, q_act))))
        max_bl_lens = max(max_bl_lens, float(abs(ref["lens"] - camera.data.lens)))

    passed = (
        max_json_v3 == 0.0
        and max_json_bridge == 0.0
        and max_bl_loc <= 1e-4
        and max_bl_quat <= 1e-5
        and max_bl_lens <= 1e-4
    )
    return {
        "checked_frame_count": HAUL_FROZEN_CAM_FRAMES,
        "time_range_sec": [0.0, (HAUL_FROZEN_CAM_FRAMES - 1) / FPS],
        "max_json_delta_v3_0_to_6s": max_json_v3,
        "max_json_delta_bridge_6_to_26p25s": max_json_bridge,
        "max_blender_eval_loc_err_m": max_bl_loc,
        "max_blender_eval_quat_err": max_bl_quat,
        "max_blender_eval_lens_err_mm": max_bl_lens,
        "camera_freeze_pass": passed,
    }


def _world_bvh(obj: bpy.types.Object) -> tuple[BVHTree, Vector, Vector]:
    mesh = obj.data
    mesh.calc_loop_triangles()
    n_v = len(mesh.vertices)
    coords = np.empty((n_v, 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", coords.ravel())
    m = np.asarray(obj.matrix_world, dtype=np.float64)
    world_pts = coords @ m[:3, :3].T + m[:3, 3]
    tris = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris.ravel())
    tree = BVHTree.FromPolygons(world_pts.tolist(), tris.tolist(), all_triangles=True)
    return tree, Vector(world_pts.min(axis=0)), Vector(world_pts.max(axis=0))


def audit_stage1_wheel_ground_contact(
    scene: bpy.types.Scene,
    fleet: list[s1v2.Truck],
    terrain_obj: bpy.types.Object,
    terrain_bvh: BVHTree,
) -> dict:
    """Verify every one of the 5 Stage 1 CN171 trucks' 12 wheel bottoms sits within <= 0.005 m of new terrain over 0-6s."""
    sample_frames = list(range(0, STAGE1_FRAMES + 1, 15))
    per_truck = {}
    global_max_err = 0.0
    total_checks = 0
    for truck in fleet:
        per_truck[truck.root.name] = {"max_abs_err_m": 0.0, "min_signed_dz_m": math.inf, "max_signed_dz_m": -math.inf}

    for i in sample_frames:
        scene.frame_set(i + 1)
        for truck in fleet:
            rec = per_truck[truck.root.name]
            for pivot in truck.pivots:
                # Bottom of tire in world space: pivot parent is aligned with truck chassis (+Z up), tire center at pivot, bottom at -TIRE_OUTER_RADIUS
                patch = pivot.parent.matrix_world @ Vector((0.0, 0.0, -TIRE_OUTER_RADIUS))
                hit_loc, _, _, _ = terrain_bvh.ray_cast(Vector((patch.x, patch.y, patch.z + 50.0)), Vector((0.0, 0.0, -1.0)), 120.0)
                assert hit_loc is not None, f"Terrain miss under {truck.root.name} {pivot.name} @ i={i} ({patch})"
                dz = float(patch.z - hit_loc.z)
                err = abs(dz)
                rec["max_abs_err_m"] = max(rec["max_abs_err_m"], err)
                rec["min_signed_dz_m"] = min(rec["min_signed_dz_m"], dz)
                rec["max_signed_dz_m"] = max(rec["max_signed_dz_m"], dz)
                global_max_err = max(global_max_err, err)
                total_checks += 1

    return {
        "sampled_frame_count": len(sample_frames),
        "total_wheel_contact_checks": total_checks,
        "threshold_m": 0.005,
        "global_max_abs_err_m": global_max_err,
        "trucks": per_truck,
        "stage1_ground_contact_pass": global_max_err <= 0.005,
    }


def audit_full_bvh_clearance(
    scene: bpy.types.Scene,
    terrain_obj: bpy.types.Object,
    blockout_objs: list[bpy.types.Object],
    fleet: list[s1v2.Truck],
) -> dict:
    """Full-segment 0.00-25.25s BVH anti-clipping sweep against unified terrain, all macro blockouts, and Stage 1 fleet."""
    scene.frame_set(1)
    static_shapes: list[tuple[str, BVHTree, Vector, Vector]] = []
    terrain_bvh, t_lo, t_hi = _world_bvh(terrain_obj)
    static_shapes.append((terrain_obj.name, terrain_bvh, t_lo, t_hi))
    for obj in blockout_objs:
        tree, lo, hi = _world_bvh(obj)
        static_shapes.append((obj.name, tree, lo, hi))

    # Build fleet shapes (used on 0.00-6.50s)
    vertices = {o.data: s1v2.mesh_vertices(o.data) for truck in fleet for o in truck.meshes}
    fleet_shapes = s1v2.sweep_shapes(fleet, vertices)

    per_obj_min = {name: {"min_center_m": math.inf, "min_near_m": math.inf, "min_at_i": -1, "ray_hits": 0, "corner_hits": 0}
                   for name, _, _, _ in static_shapes}
    for truck in fleet:
        per_obj_min[truck.root.name] = {"min_center_m": math.inf, "min_near_m": math.inf, "min_at_i": -1, "ray_hits": 0, "corner_hits": 0}

    key_frames_clear: dict[str, dict] = {}
    key_frame_map = {
        880: "14p67s",
        892: "14p87s",
        930: "15p50s",
        990: "16p50s",
        1170: "19p50s",
        1230: "20p50s",
        1320: "22p00s",
        1470: "24p50s",
    }
    corridor_min_m = math.inf
    corridor_min_at = (-1, "")
    overhang_14p67_m = math.inf
    overhang_14p87_m = math.inf

    near_pairs = [(0, j) for j in range(1, 6)] + [(2, 3), (3, 4), (4, 5), (5, 2), (2, 4), (3, 5)]
    prev_pts: list[Vector] | None = None
    total_ray_hits = 0
    total_corner_hits = 0
    total_subsamples = 0

    for i in range(HAUL_END_FRAME_EXCL):
        # 4x substeps on close-proximity intervals [0..365] and [820..1020], 2x elsewhere
        substeps = 4 if (i <= 365 or 820 <= i <= 1020) else 2
        for sub in range(substeps):
            scene.frame_set(i + 1, subframe=sub / substeps)
            pts = s1v2.near_plane_points(scene)
            cam_center = pts[0]
            total_subsamples += 1

            frame_nearest_m = math.inf
            frame_nearest_obj = ""

            for name, tree, lo, hi in static_shapes:
                rec = per_obj_min[name]
                # Fast AABB distance check for nearest-point query (search up to 600m for key frames/corridor)
                search_r = 600.0 if (1170 <= i <= 1350 or i in key_frame_map) else min(120.0, rec["min_near_m"] + 1.0)
                if not any(cam_center[k] < lo[k] - search_r or cam_center[k] > hi[k] + search_r for k in range(3)):
                    hit, _, _, dist = tree.find_nearest(cam_center, search_r)
                    if hit is not None:
                        d_m = float(dist)
                        if d_m < rec["min_center_m"]:
                            rec["min_center_m"] = d_m
                            rec["min_at_i"] = i
                        if d_m < frame_nearest_m:
                            frame_nearest_m = d_m
                            frame_nearest_obj = name
                        if i == 880 and sub == 0 and "UpperOverhang" in name:
                            overhang_14p67_m = min(overhang_14p67_m, d_m)
                        if i == 892 and sub == 0 and "UpperOverhang" in name:
                            overhang_14p87_m = min(overhang_14p87_m, d_m)
                    for p in pts[1:]:
                        hit2, _, _, dist2 = tree.find_nearest(p, min(40.0, rec["min_near_m"] + 0.5))
                        if hit2 is not None and float(dist2) < rec["min_near_m"]:
                            rec["min_near_m"] = float(dist2)
                # Ray hits (near plane edges + temporal sweep from previous substep)
                for a_idx, b_idx in near_pairs:
                    h = s1v2.ray_segment(tree, pts[a_idx], pts[b_idx], lo, hi)
                    if h:
                        rec["corner_hits"] += h
                        total_corner_hits += h
                if prev_pts is not None:
                    for p_prev, p_cur in zip(prev_pts, pts):
                        h = s1v2.ray_segment(tree, p_prev, p_cur, lo, hi)
                        if h:
                            rec["ray_hits"] += h
                            total_ray_hits += h

            # Fleet sweep during Stage 1 & early Zone 2 (i <= 390)
            if i <= 390:
                for truck, parts in zip(fleet, fleet_shapes):
                    rec = per_obj_min[truck.root.name]
                    scale = truck.root.matrix_world.to_scale().x
                    for obj, tree, lo, hi in parts:
                        inv = obj.matrix_world.inverted()
                        local_pts = [inv @ p for p in pts]
                        for idx, lp in enumerate(local_pts):
                            field = "min_center_m" if idx == 0 else "min_near_m"
                            limit = min(40.0, rec[field]) / scale
                            if not any(lp[k] < lo[k] - limit or lp[k] > hi[k] + limit for k in range(3)):
                                hit, _, _, dist = tree.find_nearest(lp, limit)
                                if hit is not None and float(dist) * scale < rec[field]:
                                    rec[field] = float(dist) * scale
                                    if idx == 0:
                                        rec["min_at_i"] = i
                        for a_idx, b_idx in near_pairs:
                            h = s1v2.ray_segment(tree, local_pts[a_idx], local_pts[b_idx], lo, hi)
                            if h:
                                rec["corner_hits"] += h
                                total_corner_hits += h
                        if prev_pts is not None:
                            local_prev = [inv @ p for p in prev_pts]
                            for lp0, lp1 in zip(local_prev, local_pts):
                                h = s1v2.ray_segment(tree, lp0, lp1, lo, hi)
                                if h:
                                    rec["ray_hits"] += h
                                    total_ray_hits += h

            if 1170 <= i <= 1350 and frame_nearest_m < corridor_min_m:
                corridor_min_m = frame_nearest_m
                corridor_min_at = (i, frame_nearest_obj)

            if sub == 0 and i in key_frame_map:
                label = key_frame_map[i]
                key_frames_clear[label] = {
                    "i": i, "t_sec": round(i / FPS, 4),
                    "nearest_world_m": None if math.isinf(frame_nearest_m) else round(frame_nearest_m, 3),
                    "nearest_object": frame_nearest_obj or None,
                }
            prev_pts = pts

    # Sanitize infinities for JSON
    clean_per_obj = {}
    for name, rec in per_obj_min.items():
        clean_per_obj[name] = {
            "min_center_m": None if math.isinf(rec["min_center_m"]) else round(rec["min_center_m"], 4),
            "min_near_m": None if math.isinf(rec["min_near_m"]) else round(rec["min_near_m"], 4),
            "min_at_i": rec["min_at_i"],
            "min_at_t_sec": round(rec["min_at_i"] / FPS, 3) if rec["min_at_i"] >= 0 else None,
            "ray_hits": rec["ray_hits"],
            "corner_hits": rec["corner_hits"],
        }

    bvh_pass = (
        total_ray_hits == 0
        and total_corner_hits == 0
        and corridor_min_m > 6.0
        and (overhang_14p67_m > 2.0)
        and (overhang_14p87_m > 2.0)
    )
    return {
        "frame_range_exclusive": [0, HAUL_END_FRAME_EXCL],
        "total_subsamples": total_subsamples,
        "total_subframe_ray_hits": total_ray_hits,
        "total_near_clip_corner_hits": total_corner_hits,
        "clearance_14p67s_overhang_m": None if math.isinf(overhang_14p67_m) else round(overhang_14p67_m, 3),
        "clearance_14p87s_overhang_m": None if math.isinf(overhang_14p87_m) else round(overhang_14p87_m, 3),
        "corridor_19p50_to_22p50s_min_clearance_m": None if math.isinf(corridor_min_m) else round(corridor_min_m, 3),
        "corridor_19p50_to_22p50s_min_at_i": corridor_min_at[0],
        "corridor_19p50_to_22p50s_min_object": corridor_min_at[1],
        "corridor_gate_gt_6m_pass": corridor_min_m > 6.0,
        "key_frame_clearances": key_frames_clear,
        "per_object_clearance": clean_per_obj,
        "bvh_anti_clipping_pass": bvh_pass,
    }, terrain_bvh


def configure_workbench_clay(scene: bpy.types.Scene, width: int, height: int, transparent: bool = False) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = transparent
    scene.render.use_compositing = True
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World_HaulStage2")
    scene.world.use_nodes = False
    scene.world.color = (0.04, 0.055, 0.08)

    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "OBJECT"
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    shading.cavity_ridge_factor = 1.05
    shading.cavity_valley_factor = 1.15
    shading.show_shadows = False
    shading.show_object_outline = True
    shading.object_outline_color = (0.05, 0.08, 0.12)
    shading.show_backface_culling = False
    shading.show_xray = False
    shading.show_specular_highlight = False
    scene.display.render_aa = "8"


def render_anchor_passes(
    scene: bpy.types.Scene,
    out_dir: Path,
    terrain_obj: bpy.types.Object,
    blockout_objs: list[bpy.types.Object],
) -> None:
    """Render 10 anchor frames + 2 clearance frames (920x360 clay RGBA for transparent movie overlay)."""
    wb_dir = out_dir / "wb_anchors"
    wb_dir.mkdir(parents=True, exist_ok=True)
    frames_to_render = ANCHORS_10 + EXTRA_OVERLAY

    configure_workbench_clay(scene, AUDIT_WIDTH, AUDIT_HEIGHT, transparent=True)
    for label, i in frames_to_render:
        scene.frame_set(i + 1)
        scene.render.filepath = str(wb_dir / f"clay_{label}_i{i:04d}.png")
        bpy.ops.render.render(write_still=True)


def render_full_sequence(scene: bpy.types.Scene, out_dir: Path) -> None:
    seq_dir = out_dir / "wb_seq_1k60"
    seq_dir.mkdir(parents=True, exist_ok=True)
    configure_workbench_clay(scene, FULL_WIDTH, FULL_HEIGHT, transparent=False)
    t0 = time.perf_counter()
    for i in range(HAUL_END_FRAME_EXCL):
        f = i + 1
        scene.frame_set(f)
        scene.render.filepath = str(seq_dir / f"f{f:05d}.png")
        bpy.ops.render.render(write_still=True)
        if f % 150 == 0 or f == HAUL_END_FRAME_EXCL:
            dt = time.perf_counter() - t0
            print(f"[render] {f}/{HAUL_END_FRAME_EXCL} ({dt:.1f}s, {dt/f:.3f}s/frame)", flush=True)


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timeline = s1v2.read_json(args.bridge / "layout_timeline.json")
    v3_cam_data = s1v2.read_json(args.v3_cam)
    stage1_cfg = s1v2.read_json(args.stage1_calib)

    # 1. Build merged frozen camera stream (0.00-26.25s = 1575 frames)
    merged_cam = build_merged_frozen_camera(timeline, v3_cam_data)
    cam_xyz = np.array([row["cam"]["location"] for row in merged_cam], dtype=np.float64)

    # 2. Import bridge haul scene (for exact ANCHOR__haul__Hero, compositor scale, and camera setup)
    scene = bpy.context.scene
    scene.name = "Scene_Haul_Stage2_TerrainLayout"
    imported = bridge_import.import_single_scene(
        scene, "haul", args.bridge, timeline, 0, HAUL_FROZEN_CAM_FRAMES, "compositor", "whitebox",
    )
    scene.frame_start = 1
    scene.frame_end = HAUL_END_FRAME_EXCL

    # 3. Hide ALL legacy Three.js STATIC__haul__* and DYN__haul__* objects permanently!
    legacy_hidden = []
    for obj in list(scene.objects):
        if obj.name.startswith("STATIC__haul__") or obj.name.startswith("DYN__haul__"):
            obj.animation_data_clear()
            obj.hide_viewport = True
            obj.hide_render = True
            obj["legacy_disabled"] = True
            legacy_hidden.append(obj.name)
    print(f"[legacy] Permanently hidden {len(legacy_hidden)} legacy haul objects", flush=True)

    # 4. Mount Stage 1 signed-off HeroHaulTruck_CN171_v3 + 4 GPU-instanced traffic trucks + 60 LINEAR wheel-spin curves
    scene.frame_set(1)
    hero_anchor = imported["anchors"]["haul__Hero"][0]
    hero_col = bpy.data.collections.new("Stage1_HeroHaulTruck_CN171_v3")
    scene.collection.children.link(hero_col)
    built = build_hero_haul_truck(name="HeroHaulTruck_CN171_v3", collection=hero_col, parent=hero_anchor)
    root = built["root"]
    parts = built["parts"]
    hero = s1v2.Truck(
        root,
        tuple(o for o in root.children_recursive if o.type == "MESH"),
        tuple(parts["spin_pivots"]),
        parts["cab"],
        parts["dump_bed"],
    )
    frames = timeline["frames"]
    hero_subjects = [row["subjects"]["haul__Hero"] for row in frames[:STAGE1_FRAMES + 1]]
    hero_mats = [s1v2.local_matrix(subj) for subj in hero_subjects]
    # Remove Three.js +-2.4cm road-suspension micro-noise on Hero over 0-6s so all 12 tires lock strictly to Z=45.000m (<=0.005m gate!)
    road_z = float(stage1_cfg["terrain_road_z_world_m"])
    for i in range(STAGE1_FRAMES + 1):
        az = float(hero_mats[i].translation.z)
        az_scale = float(hero_mats[i].to_scale().z)
        root.location.z = (road_z - az) / az_scale
        root.keyframe_insert(data_path="location", index=2, frame=i + 1)
    # Smoothly fade back to 0.0 after Stage 1 (6.00-7.00s)
    root.location.z = 0.0
    root.keyframe_insert(data_path="location", index=2, frame=STAGE1_FRAMES + 61)
    bridge_import.set_all_keyframes_linear(root)

    steps = []
    for prev_m, cur_m in zip(hero_mats, hero_mats[1:]):
        fwd = -(cur_m.to_3x3() @ Vector((0.0, 1.0, 0.0)))
        steps.append((cur_m.translation - prev_m.translation).dot(fwd) / fwd.length_squared)
    s1v2.key_wheels(hero, np.r_[0.0, np.cumsum(steps)] / TIRE_OUTER_RADIUS)

    traffic = []
    for spec in stage1_cfg["traffic"]:
        truck, angles = s1v2.clone_truck(hero, spec, scene, frames, stage1_cfg)
        s1v2.key_wheels(truck, angles)
        traffic.append(truck)
    fleet = [hero, *traffic]

    # 5. Key merged frozen camera (0.00-26.25s)
    camera = imported["camera"]
    key_merged_camera(camera, merged_cam)
    scene.camera = camera

    # 6. Build ONE continuous unified Z-Up mining pit terrain + all gravity-vertical macro structural blockouts
    stage2_col = bpy.data.collections.new("Stage2_UnifiedPitTerrain_And_Blockouts")
    scene.collection.children.link(stage2_col)
    terrain_obj, terrain_stats = build_unified_terrain_mesh(stage2_col, cam_xyz=cam_xyz)
    blockout_objs = build_macro_blockouts(stage2_col, cam_xyz=cam_xyz)
    print(f"[stage2] Built unified terrain ({terrain_stats['triangle_count']} tris) + {len(blockout_objs)} macro blockout groups", flush=True)

    # 7. Run ALL Automated Hard Gates
    cam_audit = audit_camera_zero_regression(scene, camera, merged_cam, timeline, v3_cam_data)
    bvh_audit, terrain_bvh = audit_full_bvh_clearance(scene, terrain_obj, blockout_objs, fleet)
    ground_audit = audit_stage1_wheel_ground_contact(scene, fleet, terrain_obj, terrain_bvh)

    all_gates_pass = bool(
        cam_audit["camera_freeze_pass"]
        and ground_audit["stage1_ground_contact_pass"]
        and bvh_audit["bvh_anti_clipping_pass"]
        and terrain_stats["single_connected_sheet"]
    )
    audit_payload = {
        "mode": args.mode,
        "legacy_hidden_count": len(legacy_hidden),
        "legacy_hidden_names": sorted(legacy_hidden),
        "terrain_continuity": terrain_stats,
        "blockout_objects": [o.name for o in blockout_objs],
        "camera_freeze_audit": cam_audit,
        "stage1_ground_contact_audit": ground_audit,
        "full_bvh_clearance_audit": bvh_audit,
        "all_gates_pass": all_gates_pass,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    s1v2.write_json(out_dir / "haul_terrain_audit_metrics.json", audit_payload)
    print(
        f"[audit] cam_freeze={cam_audit['camera_freeze_pass']} | "
        f"s1_ground={ground_audit['stage1_ground_contact_pass']} (max={ground_audit['global_max_abs_err_m']:.5f}m) | "
        f"bvh_pass={bvh_audit['bvh_anti_clipping_pass']} (rays={bvh_audit['total_subframe_ray_hits']}, "
        f"corners={bvh_audit['total_near_clip_corner_hits']}, "
        f"14.67s_ovh={bvh_audit['clearance_14p67s_overhang_m']}m, "
        f"14.87s_ovh={bvh_audit['clearance_14p87s_overhang_m']}m, "
        f"19.5-22.5s_min={bvh_audit['corridor_19p50_to_22p50s_min_clearance_m']}m)",
        flush=True,
    )

    # 8. Render Anchor Overlay Passes (always)
    render_anchor_passes(scene, out_dir, terrain_obj, blockout_objs)

    # 9. In full mode, save .blend and render all 1,515 1K60 Workbench frames
    if args.mode == "full":
        blend_path = out_dir / "haul_terrain_layout_0_to_25p25s.blend"
        configure_workbench_clay(scene, FULL_WIDTH, FULL_HEIGHT, transparent=False)
        scene.frame_set(1)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        print(f"[blend] Saved {blend_path}", flush=True)
        render_full_sequence(scene, out_dir)

    print(f"[done] Stage 2 ({args.mode}) completed in {time.perf_counter() - t_start:.1f}s | all_gates_pass={all_gates_pass}", flush=True)


if __name__ == "__main__":
    main()
