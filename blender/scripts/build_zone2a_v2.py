"""Build, audit, and render Milestone C Zone 2A v2 (0.00-11.50s) with C2 climbing camera
and strict 4-entity whitelist in Blender 5.3."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import build_haul_terrain_layout_v2 as v2_build
import build_stage1_layout_v2 as stage1
import build_zone2a_layout as z2a_v1
import import_layout_timeline as bridge
from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS
from slib.zone2a_v2_layout import (
    ZONE2A_V2_TRUCKS,
    build_zone2a_v2_terrain_mesh,
    build_zone2a_v2_whitelisted_entities,
)

FPS = 60
SUBSTEPS = 4
STAGE1_END_INDEX = 360
ZONE2A_END_INDEX = 690
SEQ_START_INDEX = 300
SEQ_FRAME_COUNT = 390
FULL_SIZE = (1024, 400)
ANCHOR_SIZE = (920, 360)
GROUND_LIMIT_M = 0.005

BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
V3_CAMERA_JSON = REPO / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json"
NEW_CAMERA_JSON = REPO / "output/blender/milestone-c-zone2a-v2/calibrated_camera_zone2a_v2.json"
STAGE1_CONFIG = SCRIPTS / "stage1_calib_v3.json"
OUT_DIR = REPO / "output/blender/milestone-c-zone2a-v2"

# 14 evenly-spaced frames from 5.00s to 11.50s (step 0.50s = 30 project frames)
STRIP14_FRAMES = tuple((f"{i/60:.2f}s".replace(".", "p"), i) for i in range(300, 691, 30))
# Key 7 anchors (includes 9.08s, 9.25s, 10.20s not on the 0.5s grid)
MAIN7_ANCHORS = (
    ("6p50s", 390), ("7p50s", 450), ("8p50s", 510),
    ("9p08s", 545), ("9p25s", 555), ("10p20s", 612), ("11p00s", 660),
)
WHITELIST_NAMES = (
    "Entity1_OverheadCableGantry_4p7_7p5s",
    "Entity2_ChevronConveyorSystem_8p0_9p8s",
    "Entity3_HeavyCrawlerRig_9p5_10p6s",
    "Entity4_PitHeavyDrumMachine_10p6_11p5s",
)


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("strip", "full"), default="strip")
    return parser.parse_args(argv)


def audit_camera_stage1_and_new(
    scene: bpy.types.Scene, camera: bpy.types.Object, merged: list[dict],
    stage1_camera: dict, new_cam_frames: list[dict],
) -> dict:
    n_frames = len(merged)
    s1_delta = max(
        float(np.max(np.abs(np.asarray(merged[i]["cam"][k]) - np.asarray(stage1_camera["frames"][i][k]))))
        for i in range(STAGE1_END_INDEX) for k in v2_build.CAM_FIELDS
    )
    new_delta = max(
        float(np.max(np.abs(np.asarray(merged[i]["cam"][k]) - np.asarray(new_cam_frames[i][k]))))
        for i in range(n_frames) for k in v2_build.CAM_FIELDS
    )
    eval_f32_max = 0.0
    for row in merged:
        scene.frame_set(row["frame"])
        src = row["cam"]
        vals = {
            "location": tuple(camera.location),
            "quaternion_wxyz": tuple(camera.rotation_quaternion),
            **{k: getattr(camera.data, k) for k in v2_build.CAM_FIELDS[2:]},
        }
        for k, actual in vals.items():
            expected_f32 = np.asarray(src[k], dtype=np.float32).astype(np.float64)
            eval_f32_max = max(eval_f32_max, float(np.max(np.abs(np.asarray(actual) - expected_f32))))
    return {
        "checked_frame_count": n_frames,
        "stage1_0_to_6s_max_delta": s1_delta,
        "calibrated_v2_json_max_delta": new_delta,
        "blender_eval_float32_max_delta": eval_f32_max,
        "camera_pass": bool(s1_delta == 0.0 and new_delta == 0.0 and eval_f32_max == 0.0),
    }


def render_strip_anchors_and_4entity_clay(
    scene: bpy.types.Scene, terrain_obj: bpy.types.Object,
    entities: list[bpy.types.Object], fleet: list[stage1.Truck],
) -> None:
    strip_dir = OUT_DIR / "wb_strip14"
    anchor_dir = OUT_DIR / "wb_anchors"
    clay_dir = OUT_DIR / "clay_4entities"
    for d in (strip_dir, anchor_dir, clay_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Render 14 evenly-spaced solid Workbench frames (5.00s..11.50s step 0.50s)
    v2_build.configure_workbench(scene, ANCHOR_SIZE, transparent=False)
    for stamp, idx in STRIP14_FRAMES:
        scene.frame_set(idx + 1)
        scene.render.filepath = str(strip_dir / f"solid_{stamp}_i{idx:04d}.png")
        bpy.ops.render.render(write_still=True)

    # 2. Render 7 main anchors in solid RGB & transparent clay RGBA
    for role in ("solid", "clay"):
        v2_build.configure_workbench(scene, ANCHOR_SIZE, transparent=(role == "clay"))
        for stamp, idx in MAIN7_ANCHORS:
            scene.frame_set(idx + 1)
            scene.render.filepath = str(anchor_dir / f"{role}_{stamp}_i{idx:04d}.png")
            bpy.ops.render.render(write_still=True)

    # 3. Pure white-clay studio proof shots for EACH of the 4 whitelisted entities!
    v2_build.configure_workbench(scene, ANCHOR_SIZE, transparent=False)
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.83, 0.83, 0.83)
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_ridge_factor = 0.85
    scene.display.shading.cavity_valley_factor = 1.05
    scene.world.color = (0.14, 0.16, 0.19)

    by_name = {o.name: o for o in entities}
    fleet_meshes = [o for t in fleet for o in t.meshes]
    all_meshes = [terrain_obj, *entities, *fleet_meshes]

    def show_only(objs):
        keep = set(objs)
        for o in all_meshes:
            o.hide_render = o not in keep

    shots = [
        ("entity1_6p50s_yfork_gantry.png", 390, [terrain_obj, by_name[WHITELIST_NAMES[0]], *fleet_meshes]),
        ("entity2_9p08s_chevron_dike.png", 545, [terrain_obj, by_name[WHITELIST_NAMES[1]], *fleet_meshes]),
        ("entity3_10p20s_heavy_crawler.png", 612, [terrain_obj, by_name[WHITELIST_NAMES[2]], *fleet_meshes]),
        ("entity4_11p00s_twin_drum_pit.png", 660, [terrain_obj, by_name[WHITELIST_NAMES[3]], *fleet_meshes]),
    ]
    for fname, idx, visible in shots:
        show_only(visible)
        scene.frame_set(idx + 1)
        scene.render.filepath = str(clay_dir / fname)
        bpy.ops.render.render(write_still=True)

    show_only(all_meshes)
    v2_build.configure_workbench(scene, FULL_SIZE, transparent=False)


def save_and_render_sequence(scene: bpy.types.Scene) -> None:
    folder = OUT_DIR / "wb_seq_5_to_11p50s_1k60"
    folder.mkdir(parents=True, exist_ok=True)
    v2_build.configure_workbench(scene, FULL_SIZE, transparent=False)
    scene.frame_set(1)
    scene.render.filepath = "//wb_seq_5_to_11p50s_1k60/f#####"
    blend_path = OUT_DIR / "zone2a_v2_layout_0_to_11p50s.blend"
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
    new_cam_payload = stage1.read_json(NEW_CAMERA_JSON)
    new_cam_frames = new_cam_payload["frames"]
    config = stage1.read_json(STAGE1_CONFIG)
    sensor_width = float(timeline["contract"]["sensor_width_mm"])

    merged = [
        {
            "i": i,
            "frame": i + 1,
            "t": i / FPS,
            "cam": {field: new_cam_frames[i][field] for field in v2_build.CAM_FIELDS},
        }
        for i in range(ZONE2A_END_INDEX + 1)
    ]
    cam_xyz = np.array([row["cam"]["location"] for row in merged], dtype=np.float64)

    scene = bpy.context.scene
    bridge.clear_scene_objects(scene)
    scene.name = "Scene_Haul_Zone2A_v2_0_to_11p50s"
    scene.frame_start = 1
    scene.frame_end = ZONE2A_END_INDEX + 1
    v2_build.configure_workbench(scene, FULL_SIZE, transparent=False)

    camera = v2_build.build_camera(scene, merged, sensor_width)
    stage1_fleet = v2_build.build_stage1_fleet(scene, timeline["frames"], config)

    col = bpy.data.collections.new("Zone2A_v2_Terrain_And_4Entities")
    scene.collection.children.link(col)
    terrain, terrain_stats = build_zone2a_v2_terrain_mesh(col, cam_xyz=cam_xyz)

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

    entities = build_zone2a_v2_whitelisted_entities(col, height_at_xy)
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
    print(f"[zone2a-v2] {terrain_stats['triangle_count']} terrain tris, {len(entities)} whitelisted entities, {len(full_fleet)} instanced CN171 trucks", flush=True)

    cam_audit = audit_camera_stage1_and_new(scene, camera, merged, v3_camera, new_cam_frames)
    stage1_ground = v2_build.audit_stage1_ground_contact(scene, stage1_fleet, height_at_xy, config["terrain_road_z_world_m"])
    trucks_audit = z2a_v1.audit_zone2a_trucks(scene, full_fleet, z2a_truck_pairs, height_at_xy)
    bvh_audit = z2a_v1.audit_zone2a_bvh_clearance(scene, static_surfaces, full_fleet)

    gates = {
        "stage1_camera_zero_regression_and_v2_match": cam_audit["camera_pass"],
        "stage1_ground_contact_zero_regression": stage1_ground["stage1_ground_contact_pass"],
        "strict_4_entity_whitelist": whitelist_pass,
        "zone2a_hero_gpu_instancing": trucks_audit["instancing_pass"],
        "zone2a_truck_ground_contact": trucks_audit["zone2a_ground_contact_pass"],
        "terrain_single_connected_sheet": terrain_stats["single_connected_sheet"],
        "bvh_anti_clipping_0_to_11p50s": bvh_audit["bvh_anti_clipping_pass"],
    }
    payload = {
        "mode": args.mode,
        "whitelisted_entities": list(WHITELIST_NAMES),
        "camera_audit": cam_audit,
        "terrain_continuity": terrain_stats,
        "stage1_ground_contact_audit": stage1_ground,
        "zone2a_instanced_trucks_audit": trucks_audit,
        "bvh_clearance_audit_0_to_11p50s": bvh_audit,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "elapsed_sec": round(time.perf_counter() - started, 2),
    }
    audit_path = OUT_DIR / "zone2a_v2_audit_metrics.json"
    stage1.write_json(audit_path, payload)
    print(f"[audit] {gates}", flush=True)
    if not payload["all_gates_pass"]:
        raise RuntimeError(f"Zone 2A v2 audit gates failed! Inspect {audit_path}")

    render_strip_anchors_and_4entity_clay(scene, terrain, entities, full_fleet)
    if args.mode == "strip":
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / "zone2a_v2_layout_0_to_11p50s.blend"))
    else:
        save_and_render_sequence(scene)
    print(f"[done] mode={args.mode} finished in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
