"""Build, audit, and render Milestone C Zone 2A (0.00-11.50s) Workbench layout in Blender 5.3."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import build_haul_terrain_layout_v2 as v2_build
import build_stage1_layout_v2 as stage1
import import_layout_timeline as bridge
from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS
from slib.zone2a_terrain_layout import (
    ZONE2A_TRUCKS,
    Zone2ATruckSpec,
    build_zone2a_structures,
    build_zone2a_terrain_mesh,
)

FPS = 60
SUBSTEPS = 4
STAGE1_END_INDEX = 360
ZONE2A_END_INDEX = 690          # t = 11.50s -> frames i in [0, 690) (690 frames total; 5.00-11.50s is i in [300, 690))
SEQ_START_INDEX = 300           # t = 5.00s (Blender frame 301)
SEQ_FRAME_COUNT = 390           # 6.500000s @ 60fps (Blender frames 301..690)
FULL_SIZE = (1024, 400)
ANCHOR_SIZE = (920, 360)
FULL_ASPECT = FULL_SIZE[0] / FULL_SIZE[1]
GROUND_LIMIT_M = 0.005
EXPECTED_UNIQUE_MESHES = 44
EXPECTED_UNIQUE_TRIS = 587886

BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
V3_CAMERA_JSON = REPO / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json"
STAGE1_CONFIG = SCRIPTS / "stage1_calib_v3.json"
OUT_DIR = REPO / "output/blender/milestone-c-zone2a"

# The 7 required Zone 2A anchor frames + 5.50s Stage-1 boundary check
MAIN7_ANCHORS = (
    ("6p50s", 390),
    ("7p50s", 450),
    ("8p50s", 510),
    ("9p08s", 545),
    ("9p25s", 555),
    ("10p20s", 612),
    ("11p00s", 660),
)
EXTRA_ANCHORS = (
    ("5p50s", 330),
    ("6p00s", 360),
)


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("anchors", "full"), default="anchors")
    return parser.parse_args(argv)


def clone_zone2a_truck(hero: stage1.Truck, spec: Zone2ATruckSpec, scene: bpy.types.Scene,
                       scale_val: float, height_at_xy) -> stage1.Truck:
    """True Blender GPU mesh-datablock instance of HeroHaulTruck_CN171_v3 (0 extra unique meshes!)."""
    collection = bpy.data.collections.new(spec.name)
    scene.collection.children.link(collection)
    copies = {}
    for obj in (hero.root, *hero.root.children_recursive):
        copy = obj.copy()
        copy.animation_data_clear()
        copy.name = spec.name if obj == hero.root else f"{spec.name}__{obj.name}"
        collection.objects.link(copy)
        copies[obj] = copy
    for obj, copy in copies.items():
        copy.parent = None if obj == hero.root else copies[obj.parent]
        copy.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
        copy.matrix_basis = obj.matrix_basis.copy()

    root = copies[hero.root]
    root.rotation_mode = "QUATERNION"
    rot_q = Quaternion((0.0, 0.0, 1.0), math.radians(spec.yaw_deg))
    root.rotation_quaternion = rot_q
    root.scale = (scale_val, scale_val, scale_val)

    # Local forward of HeroHaulTruck_CN171_v3 is -Y
    fwd_world = (rot_q.to_matrix() @ Vector((0.0, -1.0, 0.0))).normalized()
    base_pos = Vector((spec.x, spec.y, spec.z))

    # Animate smoothly across Zone 2A (keeping truck within its flat bench pad around ref_frame_i)
    # Clamp travel to +/- 18m from ref position so wheels never leave the flat bench pad!
    for i in (0, ZONE2A_END_INDEX):
        dt = (i - spec.ref_frame_i) / FPS
        travel = max(-16.0, min(16.0, dt * spec.speed_mps))
        pos = base_pos + travel * fwd_world
        pos.z = height_at_xy(pos.x, pos.y)
        root.location = pos
        root.keyframe_insert(data_path="location", frame=i + 1)
    # Also key exact position at ref_frame_i so it hits spec.x, spec.y, spec.z with zero drift
    root.location = Vector((spec.x, spec.y, height_at_xy(spec.x, spec.y)))
    root.keyframe_insert(data_path="location", frame=spec.ref_frame_i + 1)
    bridge.set_all_keyframes_linear(root)

    truck = stage1.Truck(
        root,
        tuple(copies[o] for o in hero.meshes),
        tuple(copies[o] for o in hero.pivots),
        copies[hero.cab],
        copies[hero.bed],
    )
    assert all(src.data is dst.data for src, dst in zip(hero.meshes, truck.meshes))

    # Spin wheels smoothly matching travel speed
    if abs(spec.speed_mps) > 1e-4:
        for pivot in truck.pivots:
            pivot.rotation_mode = "XYZ"
            for i in (0, ZONE2A_END_INDEX):
                ang = i * abs(spec.speed_mps) / FPS / scale_val / TIRE_OUTER_RADIUS
                pivot.rotation_euler.x = float(ang)
                pivot.keyframe_insert(data_path="rotation_euler", index=0, frame=i + 1)
            bridge.set_all_keyframes_linear(pivot)
    return truck


def audit_camera_freeze_zone2a(
    scene: bpy.types.Scene, camera: bpy.types.Object, merged: list[dict],
    timeline: dict, stage1_camera: dict,
) -> dict:
    n_frames = len(merged)
    source_channels = {
        field: np.array([
            (stage1_camera["frames"][i] if i < STAGE1_END_INDEX else timeline["frames"][i]["cameras"]["haul"])[field]
            for i in range(n_frames)
        ], dtype=np.float64)
        for field in v2_build.CAM_FIELDS
    }
    merged_channels = {
        field: np.array([row["cam"][field] for row in merged], dtype=np.float64)
        for field in v2_build.CAM_FIELDS
    }
    stage1_delta = max(
        float(np.max(np.abs(merged_channels[k][:STAGE1_END_INDEX] - v[:STAGE1_END_INDEX])))
        for k, v in source_channels.items()
    )
    bridge_delta = max(
        float(np.max(np.abs(merged_channels[k][STAGE1_END_INDEX:] - v[STAGE1_END_INDEX:])))
        for k, v in source_channels.items()
    )
    evaluated = {field: np.empty_like(values) for field, values in source_channels.items()}
    for row in merged:
        i = row["i"]
        scene.frame_set(row["frame"])
        evaluated["location"][i] = tuple(camera.location)
        evaluated["quaternion_wxyz"][i] = tuple(camera.rotation_quaternion)
        for field in v2_build.CAM_FIELDS[2:]:
            evaluated[field][i] = getattr(camera.data, field)
    f32_delta = {
        field: float(np.max(np.abs(actual - source_channels[field].astype(np.float32).astype(np.float64))))
        for field, actual in evaluated.items()
    }
    return {
        "checked_frame_count": n_frames,
        "frame_range_exclusive": [0, n_frames],
        "max_json_delta_v3_0_to_6s": stage1_delta,
        "max_json_delta_bridge_6_to_11p50s": bridge_delta,
        "max_blender_eval_float32_delta_by_channel": f32_delta,
        "camera_freeze_pass": bool(stage1_delta == 0.0 and bridge_delta == 0.0 and max(f32_delta.values()) == 0.0),
    }


def audit_zone2a_trucks(scene: bpy.types.Scene, full_fleet: list[stage1.Truck],
                        zone2a_trucks: list[tuple[stage1.Truck, Zone2ATruckSpec]],
                        height_at_xy) -> dict:
    # 1. Strict GPU mesh-datablock instancing audit across ALL 12 trucks (5 Stage1 + 7 Zone2A)
    hero_meshes = {o.data for o in full_fleet[0].meshes}
    all_meshes = set.union(*({o.data for o in t.meshes} for t in full_fleet))
    unique_tris = sum(len(m.loop_triangles) if len(m.loop_triangles) else sum(max(0, len(p.vertices) - 2) for p in m.polygons) for m in all_meshes)
    instancing_pass = bool(
        len(all_meshes) == EXPECTED_UNIQUE_MESHES
        and all({o.data for o in t.meshes} == hero_meshes for t in full_fleet)
    )

    # 2. Wheel-to-terrain grounding audit at each Zone 2A truck's anchor frame
    tire_bottom = Vector((0, 0, -TIRE_OUTER_RADIUS))
    per_truck = {}
    global_max = 0.0
    for truck, spec in zone2a_trucks:
        scene.frame_set(spec.ref_frame_i + 1)
        max_err = 0.0
        for pivot in truck.pivots:
            contact = pivot.parent.matrix_world @ tire_bottom
            surf_z = height_at_xy(contact.x, contact.y)
            err = abs(float(contact.z - surf_z))
            max_err = max(max_err, err)
            global_max = max(global_max, err)
        per_truck[spec.name] = {
            "ref_frame_i": spec.ref_frame_i,
            "target_z_m": spec.z,
            "wheel_count": len(truck.pivots),
            "max_abs_err_m": round(max_err, 6),
        }

    return {
        "total_fleet_trucks": len(full_fleet),
        "stage1_trucks": 5,
        "zone2a_instanced_trucks": len(zone2a_trucks),
        "unique_mesh_datablocks": len(all_meshes),
        "expected_unique_mesh_datablocks": EXPECTED_UNIQUE_MESHES,
        "unique_triangles": unique_tris,
        "extra_unique_meshes": len(all_meshes - hero_meshes),
        "instancing_pass": instancing_pass,
        "zone2a_global_max_ground_err_m": round(global_max, 6),
        "zone2a_ground_threshold_m": GROUND_LIMIT_M,
        "zone2a_ground_contact_pass": bool(global_max <= GROUND_LIMIT_M),
        "zone2a_trucks": per_truck,
    }


def audit_zone2a_bvh_clearance(scene: bpy.types.Scene, static_surfaces: dict, fleet: list[stage1.Truck]) -> dict:
    """Quarter-frame BVH anti-clipping sweep across the entire 0.00-11.50s Zone 2A span."""
    scene.frame_set(1)
    vertices = {mesh: stage1.mesh_vertices(mesh) for mesh in {o.data for t in fleet for o in t.meshes}}
    rig_parts = stage1.sweep_shapes(fleet, vertices)
    records = {name: v2_build.SweepStats() for name in (*static_surfaces, *(t.root.name for t in fleet))}
    previous_points = None
    previous_rig_points = {}
    previous_radius = 0.0
    sample_count = ZONE2A_END_INDEX * SUBSTEPS

    for tick in range(sample_count):
        idx, sub = divmod(tick, SUBSTEPS)
        scene.frame_set(idx + 1, subframe=sub / SUBSTEPS)
        points = stage1.near_plane_points(scene)
        radius = max((p - points[0]).length for p in points[1:])
        swept_radius = max(radius, previous_radius) + 1e-6

        for name, surface in static_surfaces.items():
            v2_build.probe_surface(surface, points, previous_points, radius, swept_radius,
                                   records[name], tick, name, 1.0, 0.0)
        for truck, parts in zip(fleet, rig_parts):
            name = truck.root.name
            scale = truck.root.matrix_world.to_scale().x
            for obj, tree, low, high in parts:
                inv = obj.matrix_world.inverted()
                local = [inv @ p for p in points]
                v2_build.probe_surface(
                    (tree, low, high), local, previous_rig_points.get(obj),
                    radius / scale, swept_radius / scale, records[name], tick, obj.name, scale, 0.0,
                )
                previous_rig_points[obj] = local
        previous_points = points
        previous_radius = radius
        if tick and tick % 1000 == 0:
            print(f"[bvh] {tick}/{sample_count} quarter-frame samples", flush=True)

    rays = sum(r.ray_hits for r in records.values())
    corners = sum(r.corner_hits for r in records.values())
    small_gaps = sum(r.small_gap_hits for r in records.values())
    return {
        "frame_range_exclusive": [0, ZONE2A_END_INDEX],
        "substeps_per_frame": SUBSTEPS,
        "total_subsamples": sample_count,
        "total_subframe_ray_hits": rays,
        "total_near_clip_corner_hits": corners,
        "total_small_gap_hits": small_gaps,
        "per_object_clearance": {name: r.metrics() for name, r in records.items()},
        "bvh_anti_clipping_pass": bool(sample_count == ZONE2A_END_INDEX * SUBSTEPS and rays == corners == small_gaps == 0),
    }


def render_anchors_and_isolated_clay(scene: bpy.types.Scene, terrain_obj: bpy.types.Object,
                                     struct_objs: list[bpy.types.Object], fleet: list[stage1.Truck]) -> None:
    folder = OUT_DIR / "wb_anchors"
    folder.mkdir(parents=True, exist_ok=True)
    all_anchors = MAIN7_ANCHORS + EXTRA_ANCHORS

    # 1. Standard solid (RGB) & transparent clay (RGBA) Workbench renders for all 7+2 anchors
    for role in ("solid", "clay"):
        v2_build.configure_workbench(scene, ANCHOR_SIZE, transparent=(role == "clay"))
        for stamp, idx in all_anchors:
            scene.frame_set(idx + 1)
            scene.render.filepath = str(folder / f"{role}_{stamp}_i{idx:04d}.png")
            bpy.ops.render.render(write_still=True)

    # 2. Pure white-clay (SINGLE light gray shading, bright studio clay) isolated shots for side-by-side shape proof!
    clay_dir = OUT_DIR / "clay_proof"
    clay_dir.mkdir(parents=True, exist_ok=True)
    v2_build.configure_workbench(scene, ANCHOR_SIZE, transparent=False)
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.82, 0.82, 0.82)
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_ridge_factor = 0.80
    scene.display.shading.cavity_valley_factor = 1.05
    scene.world.color = (0.14, 0.16, 0.19)

    by_name = {o.name: o for o in struct_objs}
    fleet_meshes = [o for t in fleet for o in t.meshes]
    all_scene_meshes = [terrain_obj, *struct_objs, *fleet_meshes]

    def set_visible(keep_objs):
        keep = set(keep_objs)
        for o in all_scene_meshes:
            o.hide_render = o not in keep

    # Shot A: Pure white clay of Chevron Conveyors + Slag Dike + Instanced Truck Fleet at 9.08s
    set_visible([terrain_obj, by_name["Zone2A_ChevronHoodedConveyors_8p5_9p5s"], *fleet_meshes])
    scene.frame_set(545 + 1)
    scene.render.filepath = str(clay_dir / "pureclay_9p08s_chevron_dike_fleet.png")
    bpy.ops.render.render(write_still=True)

    # Shot B: Pure white clay of Chevron Conveyors ONLY (isolated silhouette against clean backdrop at 9.08s)
    set_visible([by_name["Zone2A_ChevronHoodedConveyors_8p5_9p5s"]])
    scene.frame_set(545 + 1)
    scene.render.filepath = str(clay_dir / "pureclay_9p08s_chevrons_isolated.png")
    bpy.ops.render.render(write_still=True)

    # Shot C: Pure white clay of 6.50s Sweeping Gantry/Stays + Stage 1 Fleet + Terrain
    set_visible([terrain_obj, by_name["Zone2A_FgSweepGantryAndStays_5p5_7p5s"], by_name["Zone2A_RoadLatticeMasts_0_6s"], *fleet_meshes])
    scene.frame_set(390 + 1)
    scene.render.filepath = str(clay_dir / "pureclay_6p50s_gantry_stays.png")
    bpy.ops.render.render(write_still=True)

    # Shot D: Pure white clay of 11.00s Pit Floor + Slag Band + Upper-Right Heavy Machine + Pit Truck
    set_visible([terrain_obj, by_name["Zone2A_HeavyPitMachine_11p00s"], *fleet_meshes])
    scene.frame_set(660 + 1)
    scene.render.filepath = str(clay_dir / "pureclay_11p00s_pit_machine_floor.png")
    bpy.ops.render.render(write_still=True)

    # Restore full visibility & vertex color mode
    set_visible(all_scene_meshes)
    v2_build.configure_workbench(scene, FULL_SIZE, transparent=False)


def save_and_render_sequence(scene: bpy.types.Scene) -> None:
    folder = OUT_DIR / "wb_seq_5_to_11p50s_1k60"
    folder.mkdir(parents=True, exist_ok=True)
    v2_build.configure_workbench(scene, FULL_SIZE, transparent=False)
    scene.frame_set(1)
    scene.render.filepath = "//wb_seq_5_to_11p50s_1k60/f#####"
    blend_path = OUT_DIR / "zone2a_layout_0_to_11p50s.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[blend] Saved {blend_path}", flush=True)

    started = time.perf_counter()
    start_f = SEQ_START_INDEX + 1                # 301 (t=5.00s)
    end_f = SEQ_START_INDEX + SEQ_FRAME_COUNT    # 690 (t=11.4833s -> 390 frames = 6.500000s)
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
    config = stage1.read_json(STAGE1_CONFIG)
    sensor_width = float(timeline["contract"]["sensor_width_mm"])

    # Build frozen camera stream strictly over 0..ZONE2A_END_INDEX (inclusive)
    merged = []
    for i in range(ZONE2A_END_INDEX + 1):
        row = timeline["frames"][i]
        src = v3_camera["frames"][i] if i < STAGE1_END_INDEX else row["cameras"]["haul"]
        merged.append({
            "i": i,
            "frame": row["frame"],
            "t": i / FPS,
            "cam": {field: src[field] for field in v2_build.CAM_FIELDS},
        })
    cam_xyz = np.array([row["cam"]["location"] for row in merged], dtype=np.float64)

    scene = bpy.context.scene
    bridge.clear_scene_objects(scene)
    scene.name = "Scene_Haul_Zone2A_0_to_11p50s"
    scene.frame_start = 1
    scene.frame_end = ZONE2A_END_INDEX
    v2_build.configure_workbench(scene, FULL_SIZE, transparent=False)

    camera = v2_build.build_camera(scene, merged, sensor_width)
    stage1_fleet = v2_build.build_stage1_fleet(scene, timeline["frames"], config)

    col = bpy.data.collections.new("Zone2A_Terrain_And_CoreStructures")
    scene.collection.children.link(col)
    terrain, terrain_stats = build_zone2a_terrain_mesh(col, cam_xyz=cam_xyz)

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

    struct_objs = build_zone2a_structures(col, height_at_xy)

    # Instance ALL Zone 2A mid-ground & pit-floor trucks from approved HeroHaulTruck_CN171_v3!
    hero = stage1_fleet[0]
    scale_val = float(config["traffic_uniform_scale"])
    zone2a_truck_pairs = [
        (clone_zone2a_truck(hero, spec, scene, scale_val, height_at_xy), spec)
        for spec in ZONE2A_TRUCKS
    ]
    full_fleet = stage1_fleet + [t for t, _ in zone2a_truck_pairs]
    scene.frame_set(1)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    static_surfaces = {terrain.name: terrain_surface}
    static_surfaces.update({obj.name: v2_build.world_surface(obj, depsgraph) for obj in struct_objs})
    print(f"[zone2a] {terrain_stats['triangle_count']} terrain tris, {len(struct_objs)} structure groups, {len(full_fleet)} instanced CN171 trucks", flush=True)

    cam_audit = audit_camera_freeze_zone2a(scene, camera, merged, timeline, v3_camera)
    stage1_ground = v2_build.audit_stage1_ground_contact(scene, stage1_fleet, height_at_xy, config["terrain_road_z_world_m"])
    z2a_trucks_audit = audit_zone2a_trucks(scene, full_fleet, zone2a_truck_pairs, height_at_xy)
    bvh_audit = audit_zone2a_bvh_clearance(scene, static_surfaces, full_fleet)

    gates = {
        "camera_freeze_0_to_11p50s": cam_audit["camera_freeze_pass"],
        "stage1_ground_contact_zero_regression": stage1_ground["stage1_ground_contact_pass"],
        "zone2a_hero_gpu_instancing": z2a_trucks_audit["instancing_pass"],
        "zone2a_truck_ground_contact": z2a_trucks_audit["zone2a_ground_contact_pass"],
        "terrain_single_connected_sheet": terrain_stats["single_connected_sheet"],
        "bvh_anti_clipping_0_to_11p50s": bvh_audit["bvh_anti_clipping_pass"],
    }
    payload = {
        "mode": args.mode,
        "legacy_post_11p50s_structures_removed": True,
        "camera_freeze_audit": cam_audit,
        "terrain_continuity": terrain_stats,
        "stage1_ground_contact_audit": stage1_ground,
        "zone2a_instanced_trucks_audit": z2a_trucks_audit,
        "bvh_clearance_audit_0_to_11p50s": bvh_audit,
        "structure_objects": [o.name for o in struct_objs],
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "elapsed_sec": round(time.perf_counter() - started, 2),
    }
    audit_path = OUT_DIR / "zone2a_audit_metrics.json"
    stage1.write_json(audit_path, payload)
    print(f"[audit] {gates}", flush=True)
    if not payload["all_gates_pass"]:
        raise RuntimeError(f"Zone 2A audit gates failed! Inspect {audit_path}")

    if args.mode == "anchors":
        render_anchors_and_isolated_clay(scene, terrain, struct_objs, full_fleet)
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / "zone2a_layout_0_to_11p50s.blend"))
    else:
        render_anchors_and_isolated_clay(scene, terrain, struct_objs, full_fleet)
        save_and_render_sequence(scene)
    print(f"[done] mode={args.mode} finished in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
