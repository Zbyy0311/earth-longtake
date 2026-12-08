"""Build, audit (including full-scene visibility hard gates), and render Milestone C Zone 2A v2r
(0.00-11.50s) using the frozen C2 climbing camera `calibrated_camera_zone2a_v2.json`."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import build_haul_terrain_layout_v2 as v2_build
import build_stage1_layout_v2 as stage1
import build_zone2a_layout as z2a_v1
import build_zone2a_v2 as z2a_v2
import import_layout_timeline as bridge
from slib.zone2a_v2_layout import ZONE2A_V2_TRUCKS
from slib.zone2a_v2r_layout import (
    ENTITY2_V2R_ANCHORS,
    build_zone2a_v2r_terrain_mesh,
    build_zone2a_v2r_whitelisted_entities,
)

FPS = 60
STAGE1_END_INDEX = 360
ZONE2A_END_INDEX = 690
SEQ_START_INDEX = 300
SEQ_FRAME_COUNT = 390
FULL_SIZE = (1024, 400)
ANCHOR_SIZE = (920, 360)

BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
V3_CAMERA_JSON = REPO / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json"
FROZEN_V2_CAMERA_JSON = REPO / "output/blender/milestone-c-zone2a-v2/calibrated_camera_zone2a_v2.json"
STAGE1_CONFIG = SCRIPTS / "stage1_calib_v3.json"
OUT_DIR = REPO / "output/blender/milestone-c-zone2a-v2r"

STRIP14_FRAMES = z2a_v2.STRIP14_FRAMES
COMPARE5_FRAMES = (
    ("7p50s", 450),
    ("9p08s", 545),
    ("9p25s", 555),
    ("9p50s", 570),
    ("10p20s", 612),
)
WHITELIST_NAMES = z2a_v2.WHITELIST_NAMES

# Multi-frame film observations for Entity #2 chevron verification (920x360 raster)
E2_LEFT_APEX_OBS = (
    (535, 0.405, 0.335),
    (545, 0.415, 0.370),
    (555, 0.402, 0.390),
    (565, 0.390, 0.405),
)
E2_RIGHT_TOP_OBS = (
    (535, 0.840, 0.055),
    (545, 0.715, 0.165),
    (555, 0.635, 0.155),
    (565, 0.585, 0.190),
)


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("strip", "full"), default="strip")
    return parser.parse_args(argv)


def _camera_ray(camera: bpy.types.Object, u: float, v: float, aspect: float) -> tuple[Vector, Vector]:
    mat = camera.matrix_world
    origin = mat.translation.copy()
    right = mat.col[0].xyz.normalized()
    up = mat.col[1].xyz.normalized()
    fwd = (-mat.col[2].xyz).normalized()
    focal = camera.data.lens / camera.data.sensor_width
    cx = 0.5 - camera.data.shift_x
    cy = 0.5 + camera.data.shift_y * aspect
    ex = (u - cx) / focal
    ey = -(v - cy) / (focal * aspect)
    direction = (fwd + ex * right + ey * up).normalized()
    return origin, direction


def _project_point(camera: bpy.types.Object, pt: Vector, aspect: float) -> tuple[float, float, float] | None:
    mat = camera.matrix_world
    rel = pt - mat.translation
    right = mat.col[0].xyz.normalized()
    up = mat.col[1].xyz.normalized()
    fwd = (-mat.col[2].xyz).normalized()
    ez = float(rel.dot(fwd))
    if ez <= 1e-4:
        return None
    ex = float(rel.dot(right))
    ey = float(rel.dot(up))
    focal = camera.data.lens / camera.data.sensor_width
    cx = 0.5 - camera.data.shift_x
    cy = 0.5 + camera.data.shift_y * aspect
    return cx + (ex / ez) * focal, cy - (ey / ez) * focal * aspect, ez


def audit_entity2_chevron_residuals(scene: bpy.types.Scene, camera: bpy.types.Object) -> dict:
    w, h = 920.0, 360.0
    aspect = w / h
    checks = {}
    for label, pt_xyz, obs in (
        ("left_apex_8p92_to_9p42s", ENTITY2_V2R_ANCHORS["left_apex"], E2_LEFT_APEX_OBS),
        ("right_top_8p92_to_9p42s", ENTITY2_V2R_ANCHORS["right_top"], E2_RIGHT_TOP_OBS),
    ):
        pt = Vector(pt_xyz)
        rows = []
        max_err = 0.0
        for idx, u_obs, v_obs in obs:
            scene.frame_set(idx + 1)
            pr = _project_point(camera, pt, aspect)
            if pr is None:
                err = 999.0
                rows.append({"i": idx, "t_sec": round(idx / FPS, 3), "status": "BEHIND", "err_px": err})
            else:
                du = (pr[0] - u_obs) * w
                dv = (pr[1] - v_obs) * h
                err = math.hypot(du, dv)
                rows.append({
                    "i": idx, "t_sec": round(idx / FPS, 3),
                    "obs_uv": [u_obs, v_obs],
                    "proj_uv": [round(pr[0], 4), round(pr[1], 4)],
                    "depth_m": round(pr[2], 1),
                    "err_px": round(err, 2),
                })
            max_err = max(max_err, err)
        checks[label] = {
            "pt_xyz_m": list(pt_xyz),
            "max_err_px": round(max_err, 2),
            "threshold_px": 35.0,
            "pass": max_err <= 35.0,
            "per_frame": rows,
        }
    return {
        "anchors": checks,
        "entity2_chevron_residuals_pass": all(v["pass"] for v in checks.values()),
    }


def audit_full_scene_visibility(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    terrain_name: str,
    static_surfaces: dict,
) -> dict:
    """Hard full-scene visibility audit with ALL 4 whitelisted entities + terrain active simultaneously.

    Hard gates:
    1. 9.08s (f0546) & 9.25s (f0556):
       - Right '\\' conveyor (Entity2, u >= 0.50) occlusion by Entity3 == 0.0%
       - Entity3 visible pixels in right half (u >= 0.50) == 0.0% (no premature dark foreground wall)
    2. 10.20s (f0613):
       - Bottom band v in [0.80, 1.00]: zero wide horizontal solid occlusion bar
         (Entity4 bottom-band coverage == 0.0% AND max per-row non-terrain solid span < 25.0%)
    """
    e2_name = WHITELIST_NAMES[1]
    e3_name = WHITELIST_NAMES[2]
    e4_name = WHITELIST_NAMES[3]
    all_names = [terrain_name, *WHITELIST_NAMES]
    trees = {name: static_surfaces[name][0] for name in all_names}

    w_s, h_s = 256, 100
    aspect = FULL_SIZE[0] / FULL_SIZE[1]
    us = np.linspace(0.5 / w_s, 1.0 - 0.5 / w_s, w_s)
    vs = np.linspace(0.5 / h_s, 1.0 - 0.5 / h_s, h_s)

    def cast_first(origin: Vector, direction: Vector, names: list[str]) -> str | None:
        best_d = 1e9
        best_n = None
        for nm in names:
            loc, _, _, dist = trees[nm].ray_cast(origin, direction)
            if loc is not None and dist < best_d:
                best_d = dist
                best_n = nm
        return best_n

    frame_reports = {}
    for stamp, idx in COMPARE5_FRAMES:
        scene.frame_set(idx + 1)
        counts = {nm: 0 for nm in all_names}
        e3_right_hits = 0
        e2_right_alone = 0
        e2_right_occ_e3 = 0
        e3_us, e3_vs = [], []

        bot_total = 0
        bot_e4_hits = 0
        bot_nonterrain_max_row_pct = 0.0
        bot_nonterrain_max_row_v = None

        for v in vs:
            vf = float(v)
            row_nonterrain = 0
            in_bot = vf >= 0.80
            for u in us:
                uf = float(u)
                o, d = _camera_ray(camera, uf, vf, aspect)
                hit = cast_first(o, d, all_names)
                if hit is not None:
                    counts[hit] += 1
                if hit == e3_name:
                    e3_us.append(uf)
                    e3_vs.append(vf)
                    if uf >= 0.50:
                        e3_right_hits += 1
                if uf >= 0.50 and idx in (545, 555, 570):
                    h_alone = cast_first(o, d, [terrain_name, e2_name])
                    if h_alone == e2_name:
                        e2_right_alone += 1
                        if hit == e3_name:
                            e2_right_occ_e3 += 1
                if in_bot:
                    bot_total += 1
                    if hit == e4_name:
                        bot_e4_hits += 1
                    if hit is not None and hit != terrain_name:
                        row_nonterrain += 1
            if in_bot:
                row_pct = 100.0 * row_nonterrain / w_s
                if row_pct > bot_nonterrain_max_row_pct:
                    bot_nonterrain_max_row_pct = row_pct
                    bot_nonterrain_max_row_v = round(vf, 3)

        tot = w_s * h_s
        occ_pct = (100.0 * e2_right_occ_e3 / e2_right_alone) if e2_right_alone > 0 else 0.0
        e3_right_pct = 100.0 * e3_right_hits / (tot * 0.5)
        rep = {
            "project_i": idx,
            "blender_frame": idx + 1,
            "t_sec": round(idx / FPS, 4),
            "sample_grid": [w_s, h_s],
            "entity_coverage_pct": {nm: round(100.0 * counts[nm] / tot, 3) for nm in WHITELIST_NAMES},
            "entity3_right_half_coverage_pct": round(e3_right_pct, 4),
            "entity3_screen_bbox_uv": (
                [round(min(e3_us), 3), round(max(e3_us), 3), round(min(e3_vs), 3), round(max(e3_vs), 3)]
                if e3_us else None
            ),
        }
        if idx in (545, 555, 570):
            rep["entity2_right_conveyor_samples"] = e2_right_alone
            rep["entity2_right_occluded_by_entity3_samples"] = e2_right_occ_e3
            rep["entity2_right_occluded_by_entity3_pct"] = round(occ_pct, 4)
        if idx == 612:
            rep["bottom_band_v_0p80_to_1p00"] = {
                "entity4_coverage_pct": round(100.0 * bot_e4_hits / max(1, bot_total), 4),
                "max_row_nonterrain_pct": round(bot_nonterrain_max_row_pct, 3),
                "max_row_v": bot_nonterrain_max_row_v,
                "max_row_threshold_pct": 25.0,
            }
        frame_reports[stamp] = rep

    gate_908 = (
        frame_reports["9p08s"]["entity2_right_occluded_by_entity3_pct"] == 0.0
        and frame_reports["9p08s"]["entity3_right_half_coverage_pct"] == 0.0
    )
    gate_925 = (
        frame_reports["9p25s"]["entity2_right_occluded_by_entity3_pct"] == 0.0
        and frame_reports["9p25s"]["entity3_right_half_coverage_pct"] == 0.0
    )
    bot1020 = frame_reports["10p20s"]["bottom_band_v_0p80_to_1p00"]
    gate_1020 = (
        bot1020["entity4_coverage_pct"] == 0.0
        and bot1020["max_row_nonterrain_pct"] < 25.0
    )

    return {
        "frames": frame_reports,
        "gate_9p08s_right_conveyor_unoccluded": gate_908,
        "gate_9p25s_right_conveyor_unoccluded": gate_925,
        "gate_10p20s_bottom_band_clean": gate_1020,
        "full_scene_visibility_pass": bool(gate_908 and gate_925 and gate_1020),
    }


def render_strip_and_compare5(scene: bpy.types.Scene) -> None:
    strip_dir = OUT_DIR / "wb_strip14"
    cmp5_dir = OUT_DIR / "wb_compare5"
    strip_dir.mkdir(parents=True, exist_ok=True)
    cmp5_dir.mkdir(parents=True, exist_ok=True)

    # 1. 14-frame evenly-spaced solid Workbench strip (5.00..11.50s step 0.50s)
    v2_build.configure_workbench(scene, ANCHOR_SIZE, transparent=False)
    for stamp, idx in STRIP14_FRAMES:
        scene.frame_set(idx + 1)
        scene.render.filepath = str(strip_dir / f"solid_{stamp}_i{idx:04d}.png")
        bpy.ops.render.render(write_still=True)

    # 2. 5-frame dedicated full-scene comparison frames at 1024x400 (matching v2 sequence resolution)
    v2_build.configure_workbench(scene, FULL_SIZE, transparent=False)
    for stamp, idx in COMPARE5_FRAMES:
        scene.frame_set(idx + 1)
        scene.render.filepath = str(cmp5_dir / f"full_{stamp}_f{idx + 1:05d}.png")
        bpy.ops.render.render(write_still=True)


def save_and_render_sequence(scene: bpy.types.Scene) -> None:
    folder = OUT_DIR / "wb_seq_5_to_11p50s_1k60"
    folder.mkdir(parents=True, exist_ok=True)
    v2_build.configure_workbench(scene, FULL_SIZE, transparent=False)
    scene.frame_set(1)
    scene.render.filepath = "//wb_seq_5_to_11p50s_1k60/f#####"
    blend_path = OUT_DIR / "zone2a_v2r_layout_0_to_11p50s.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[blend] Saved {blend_path}", flush=True)

    started = time.perf_counter()
    start_f = SEQ_START_INDEX + 1
    end_f = SEQ_START_INDEX + SEQ_FRAME_COUNT
    for frame in range(start_f, end_f + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"f{frame:05d}.png")
        bpy.ops.render.render(write_still=True)
        done = frame - start_f + 1
        if done % 60 == 0 or frame == end_f:
            print(f"[render] {done}/{SEQ_FRAME_COUNT} (frame {frame}, {time.perf_counter() - started:.1f}s)", flush=True)


def main() -> None:
    args = arguments()
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    timeline = stage1.read_json(BRIDGE_JSON)
    v3_camera = stage1.read_json(V3_CAMERA_JSON)
    frozen_cam_frames = stage1.read_json(FROZEN_V2_CAMERA_JSON)["frames"]
    config = stage1.read_json(STAGE1_CONFIG)
    sensor_width = float(timeline["contract"]["sensor_width_mm"])

    merged = [
        {
            "i": i,
            "frame": i + 1,
            "t": i / FPS,
            "cam": {field: frozen_cam_frames[i][field] for field in v2_build.CAM_FIELDS},
        }
        for i in range(ZONE2A_END_INDEX + 1)
    ]
    cam_xyz = np.array([row["cam"]["location"] for row in merged], dtype=np.float64)

    scene = bpy.context.scene
    bridge.clear_scene_objects(scene)
    scene.name = "Scene_Haul_Zone2A_v2r_0_to_11p50s"
    scene.frame_start = 1
    scene.frame_end = ZONE2A_END_INDEX + 1
    v2_build.configure_workbench(scene, FULL_SIZE, transparent=False)

    camera = v2_build.build_camera(scene, merged, sensor_width)
    stage1_fleet = v2_build.build_stage1_fleet(scene, timeline["frames"], config)

    col = bpy.data.collections.new("Zone2A_v2r_Terrain_And_4Entities")
    scene.collection.children.link(col)
    terrain, terrain_stats = build_zone2a_v2r_terrain_mesh(col, cam_xyz=cam_xyz)

    scene.frame_set(1)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    terrain_surface = v2_build.world_surface(terrain, depsgraph)
    terrain_tree, terrain_low, terrain_high = terrain_surface
    ray_z = terrain_high.z + 10.0
    ray_len = ray_z - terrain_low.z + 10.0
    down = Vector((0, 0, -1))

    def height_at_xy(x: float, y: float) -> float:
        loc, _, _, _ = terrain_tree.ray_cast(Vector((x, y, ray_z)), down, ray_len)
        if loc is None:
            raise ValueError(f"No terrain under ({x:.3f}, {y:.3f})")
        local, _, _, _ = terrain_tree.ray_cast(Vector((x, y, loc.z + 1.0)), down, 2.0)
        return float(local.z if local is not None else loc.z)

    entities = build_zone2a_v2r_whitelisted_entities(col, height_at_xy)
    whitelist_pass = tuple(o.name for o in entities) == WHITELIST_NAMES

    hero = stage1_fleet[0]
    scale_val = float(config["traffic_uniform_scale"])
    z2a_truck_pairs = [
        (z2a_v1.clone_zone2a_truck(hero, spec, scene, scale_val, height_at_xy), spec)
        for spec in ZONE2A_V2_TRUCKS
    ]
    full_fleet = stage1_fleet + [t for t, _ in z2a_truck_pairs]
    scene.frame_set(1)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    static_surfaces = {terrain.name: terrain_surface}
    static_surfaces.update({o.name: v2_build.world_surface(o, depsgraph) for o in entities})
    print(f"[zone2a-v2r] {terrain_stats['triangle_count']} terrain tris, {len(entities)} whitelisted entities, {len(full_fleet)} instanced CN171 trucks", flush=True)

    cam_audit = z2a_v2.audit_camera_stage1_and_new(scene, camera, merged, v3_camera, frozen_cam_frames)
    stage1_ground = v2_build.audit_stage1_ground_contact(scene, stage1_fleet, height_at_xy, config["terrain_road_z_world_m"])
    trucks_audit = z2a_v1.audit_zone2a_trucks(scene, full_fleet, z2a_truck_pairs, height_at_xy)
    bvh_audit = z2a_v1.audit_zone2a_bvh_clearance(scene, static_surfaces, full_fleet)
    chevron_audit = audit_entity2_chevron_residuals(scene, camera)
    visibility_audit = audit_full_scene_visibility(scene, camera, terrain.name, static_surfaces)

    gates = {
        "stage1_camera_zero_regression_and_v2_match": cam_audit["camera_pass"],
        "stage1_ground_contact_zero_regression": stage1_ground["stage1_ground_contact_pass"],
        "strict_4_entity_whitelist": whitelist_pass,
        "zone2a_hero_gpu_instancing": trucks_audit["instancing_pass"],
        "zone2a_truck_ground_contact": trucks_audit["zone2a_ground_contact_pass"],
        "terrain_single_connected_sheet": terrain_stats["single_connected_sheet"],
        "bvh_anti_clipping_0_to_11p50s": bvh_audit["bvh_anti_clipping_pass"],
        "entity2_chevron_residuals_le_35px": chevron_audit["entity2_chevron_residuals_pass"],
        "full_scene_visibility_9p08s_unoccluded": visibility_audit["gate_9p08s_right_conveyor_unoccluded"],
        "full_scene_visibility_9p25s_unoccluded": visibility_audit["gate_9p25s_right_conveyor_unoccluded"],
        "full_scene_visibility_10p20s_bottom_clean": visibility_audit["gate_10p20s_bottom_band_clean"],
    }
    payload = {
        "mode": args.mode,
        "frozen_camera_json": str(FROZEN_V2_CAMERA_JSON),
        "whitelisted_entities": list(WHITELIST_NAMES),
        "camera_audit": cam_audit,
        "terrain_continuity": terrain_stats,
        "stage1_ground_contact_audit": stage1_ground,
        "zone2a_instanced_trucks_audit": trucks_audit,
        "bvh_clearance_audit_0_to_11p50s": bvh_audit,
        "entity2_chevron_residuals_audit": chevron_audit,
        "full_scene_visibility_audit": visibility_audit,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "elapsed_sec": round(time.perf_counter() - started, 2),
    }
    audit_path = OUT_DIR / "zone2a_v2r_audit_metrics.json"
    stage1.write_json(audit_path, payload)
    print(f"[audit] {gates}", flush=True)
    if not payload["all_gates_pass"]:
        raise RuntimeError(f"Zone 2A v2r audit gates failed! Inspect {audit_path}")

    render_strip_and_compare5(scene)
    if args.mode == "strip":
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / "zone2a_v2r_layout_0_to_11p50s.blend"))
    else:
        save_and_render_sequence(scene)
    print(f"[done] mode={args.mode} finished in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
