"""Build, audit, and render the Milestone C Stage 2 v2 Workbench layout."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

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

import build_stage1_layout_v2 as stage1
import import_layout_timeline as bridge
from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, build_hero_haul_truck
from slib.haul_terrain_layout_v2 import (
    audit_convoy_flat_benches,
    audit_macro_projections,
    audit_triple_bucket_wheel_exposure,
    build_macro_blockouts,
    build_unified_terrain_mesh,
    excavator_3frame_diagnostic,
)


FPS = 60
SUBSTEPS = 4
FRAME_COUNT = 1515
FROZEN_FRAME_COUNT = 1575
STAGE1_END_INDEX = 360
FULL_SIZE = (1024, 400)
ANCHOR_SIZE = (920, 360)
FULL_ASPECT = FULL_SIZE[0] / FULL_SIZE[1]
CORRIDOR_WINDOW = (1170, 1350)
SURFACE_GAP_EPSILON_M = 0.001
GROUND_LIMIT_M = 0.005
CAM_FIELDS = stage1.CAM_FIELDS

BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
V3_CAMERA_JSON = REPO / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json"
STAGE1_CONFIG = SCRIPTS / "stage1_calib_v3.json"
OUT_DIR = REPO / "output/blender/milestone-c-haul-terrain-layout-v2"

ANCHORS = (
    ("0p88s", 53), ("4p73s", 284), ("5p50s", 330), ("9p08s", 545),
    ("11p00s", 660), ("12p50s", 750), ("14p08s", 845), ("15p50s", 930),
    ("16p50s", 990), ("19p50s", 1170), ("20p50s", 1230), ("24p50s", 1470),
)
DIAGNOSTIC_ANCHORS = (("13p30s", 798), ("22p00s", 1320))
CLEARANCE_ANCHORS = (("14p67s", 880), ("14p87s", 892))
CORRIDOR_GROUPS = {
    "deck_and_gantries": "Block_Z3_ElevatedCorridor_18_23s",
    "left_flanking_structures": "Block_Z3_CanyonFlankingPlants_18_23s_Left",
    "right_flanking_structures": "Block_Z3_CanyonFlankingPlants_18_23s_Right",
    "terrain": "Haul_UnifiedPitTerrain",
}
# Inclusive project-frame windows. The last frame is sampled at subframe 0.
STRUCTURE_DISTANCE_WINDOWS = {
    "foreground_bridge_12p50s": ("Block_Z3_FgBridgeDeck_12p50s", 750, 750, 20.0),
    "overhang_close_pass": ("Block_Z3_UpperOverhang_14p67_14p87s", 845, 892, 6.0),
    "triple_wheel_bridge": ("Block_Z3_BucketWheelBridgeAndTransfer", 930, 990, 12.0),
    "distant_pylon_22_to_25s": ("Block_Z3_DistantEnginePylon_24p50s", 1320, 1500, 60.0),
}
NEAR_EDGES = (
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
    (2, 3), (3, 4), (4, 5), (5, 2), (2, 4), (3, 5),
)
NEAR_PYRAMID = ((0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 2), (2, 3, 4), (2, 4, 5))


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("anchors", "full"), default="anchors")
    return parser.parse_args(argv)


def frozen_camera_rows(timeline: dict, stage1_camera: dict) -> list[dict]:
    if len(stage1_camera["frames"]) != STAGE1_END_INDEX:
        raise ValueError("The frozen Stage 1 camera must contain 360 frames")
    result = []
    for index in range(FROZEN_FRAME_COUNT):
        row = timeline["frames"][index]
        r7_camera = row["cameras"]["haul"]
        projection = r7_camera["projection_override"]
        if row["i"] != index or row["frame"] != index + 1:
            raise ValueError(f"Unexpected frozen Haul timecode at project frame {index}")
        if (projection["compositor_scale_x"], projection["compositor_scale_y"]) != (1, 1):
            raise ValueError(f"Unexpected Haul compositor transform at project frame {index}")
        source = stage1_camera["frames"][index] if index < STAGE1_END_INDEX else r7_camera
        result.append({
            "i": index,
            "frame": row["frame"],
            "t": index / FPS,
            "cam": {field: source[field] for field in CAM_FIELDS},
        })
    return result


def build_camera(scene: bpy.types.Scene, merged: list[dict], sensor_width: float) -> bpy.types.Object:
    data = bpy.data.cameras.new("CamData_Haul_Frozen")
    data.type = "PERSP"
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = sensor_width
    camera = bpy.data.objects.new("Cam_Haul_Frozen", data)
    camera.rotation_mode = "QUATERNION"
    scene.collection.objects.link(camera)
    scene.camera = camera

    previous = None
    for row in merged:
        frame = row["frame"]
        channels = row["cam"]
        rotation = Quaternion(channels["quaternion_wxyz"])
        if previous is not None and previous.dot(rotation) <= 0:
            raise ValueError(f"Frozen quaternion is discontinuous at Blender frame {frame}")
        previous = rotation
        camera.location = channels["location"]
        camera.rotation_quaternion = rotation
        camera.keyframe_insert(data_path="location", frame=frame)
        camera.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        for field in CAM_FIELDS[2:]:
            setattr(data, field, channels[field])
            data.keyframe_insert(data_path=field, frame=frame)
    bridge.set_all_keyframes_linear(camera)
    bridge.set_all_keyframes_linear(data)
    return camera


def audit_camera_freeze(
    scene: bpy.types.Scene, camera: bpy.types.Object, merged: list[dict],
    timeline: dict, stage1_camera: dict,
) -> dict:
    source_channels = {
        field: np.array([
            (stage1_camera["frames"][index] if index < STAGE1_END_INDEX
             else timeline["frames"][index]["cameras"]["haul"])[field]
            for index in range(FROZEN_FRAME_COUNT)
        ], dtype=np.float64)
        for field in CAM_FIELDS
    }
    merged_channels = {
        field: np.array([row["cam"][field] for row in merged], dtype=np.float64)
        for field in CAM_FIELDS
    }
    stage1_delta = max(float(np.max(np.abs(merged_channels[name][:STAGE1_END_INDEX]
                                          - values[:STAGE1_END_INDEX])))
                       for name, values in source_channels.items())
    bridge_delta = max(float(np.max(np.abs(merged_channels[name][STAGE1_END_INDEX:]
                                          - values[STAGE1_END_INDEX:])))
                       for name, values in source_channels.items())

    # Compare stored keys directly with the nearest representable Blender float32.
    # Evaluate every frame separately to catch an incorrect action or scene binding.
    expected_curves = {}
    expected_fields = {**source_channels, "rotation_quaternion": source_channels["quaternion_wxyz"]}
    del expected_fields["quaternion_wxyz"]
    for field, values in expected_fields.items():
        columns = values.reshape(FROZEN_FRAME_COUNT, -1).astype(np.float32)
        for axis in range(columns.shape[1]):
            expected_curves[(field, axis)] = columns[:, axis]
    actual_curves = {
        (curve.data_path, curve.array_index): curve
        for curve in (*stage1.fcurves(camera), *stage1.fcurves(camera.data))
    }
    keys_valid = actual_curves.keys() == expected_curves.keys()
    max_key_delta = 0.0
    frame_numbers = np.arange(1, FROZEN_FRAME_COUNT + 1, dtype=np.float32)
    for key, expected_y in expected_curves.items():
        curve = actual_curves.get(key)
        if curve is None or len(curve.keyframe_points) != FROZEN_FRAME_COUNT:
            keys_valid = False
            continue
        coordinates = np.empty((FROZEN_FRAME_COUNT, 2), dtype=np.float32)
        curve.keyframe_points.foreach_get("co", coordinates.ravel())
        keys_valid &= np.array_equal(coordinates[:, 0], frame_numbers)
        keys_valid &= all(point.interpolation == "LINEAR" for point in curve.keyframe_points)
        max_key_delta = max(max_key_delta, float(np.max(np.abs(coordinates[:, 1] - expected_y))))

    evaluated = {field: np.empty_like(values) for field, values in source_channels.items()}
    for row in merged:
        index = row["i"]
        scene.frame_set(row["frame"])
        evaluated["location"][index] = tuple(camera.location)
        evaluated["quaternion_wxyz"][index] = tuple(camera.rotation_quaternion)
        for field in CAM_FIELDS[2:]:
            evaluated[field][index] = getattr(camera.data, field)
    evaluated_delta = {
        field: float(np.max(np.abs(actual - source_channels[field])))
        for field, actual in evaluated.items()
    }
    evaluated_float32_delta = {
        field: float(np.max(np.abs(actual - source_channels[field].astype(np.float32).astype(np.float64))))
        for field, actual in evaluated.items()
    }
    return {
        "checked_frame_count": len(merged),
        "frame_range_exclusive": [0, FROZEN_FRAME_COUNT],
        "max_json_delta_v3_0_to_6s": stage1_delta,
        "max_json_delta_bridge_6_to_26p25s": bridge_delta,
        "max_blender_key_float32_delta": max_key_delta,
        "key_count_time_and_linear_interpolation_pass": bool(keys_valid),
        "max_blender_eval_loc_err_m": float(np.max(np.linalg.norm(
            evaluated["location"] - source_channels["location"], axis=1))),
        "max_blender_eval_quat_err": evaluated_delta["quaternion_wxyz"],
        "max_blender_eval_lens_err_mm": evaluated_delta["lens"],
        "max_blender_eval_delta_by_channel": evaluated_delta,
        "max_blender_eval_float32_delta_by_channel": evaluated_float32_delta,
        "camera_freeze_pass": bool(
            stage1_delta == bridge_delta == max_key_delta == 0.0
            and keys_valid and max(evaluated_float32_delta.values()) == 0.0
        ),
    }


def build_stage1_fleet(scene: bpy.types.Scene, frames: list[dict], config: dict) -> list[stage1.Truck]:
    anchor = bpy.data.objects.new("ANCHOR__haul__Hero", None)
    anchor.empty_display_type = "ARROWS"
    anchor.empty_display_size = 2.5
    anchor.rotation_mode = "QUATERNION"
    scene.collection.objects.link(anchor)
    for row in frames[:FROZEN_FRAME_COUNT]:
        source = row["subjects"]["haul__Hero"]
        if not source["visible"]:
            raise ValueError(f"Frozen Hero visibility changed at project frame {row['i']}")
        anchor.location = source["location"]
        anchor.rotation_quaternion = source["quaternion_wxyz"]
        anchor.scale = source["scale"]
        for channel in ("location", "rotation_quaternion", "scale"):
            anchor.keyframe_insert(data_path=channel, frame=row["frame"])
    bridge.set_all_keyframes_linear(anchor)

    scene.frame_set(1)
    collection = bpy.data.collections.new("Stage1_HeroHaulTruck_CN171_v3")
    scene.collection.children.link(collection)
    asset = build_hero_haul_truck(name="HeroHaulTruck_CN171_v3", collection=collection, parent=anchor)
    root = asset["root"]
    parts = asset["parts"]
    hero = stage1.Truck(root, tuple(obj for obj in root.children_recursive if obj.type == "MESH"),
                        tuple(parts["spin_pivots"]), parts["cab"], parts["dump_bed"])

    # Workbench's display-only palette keeps the existing authored materials and mesh instances.
    for material in asset["materials"]:
        red, green, blue, _ = material.diffuse_color
        value = 0.18 + 0.77 * (0.2126 * red + 0.7152 * green + 0.0722 * blue)
        material.diffuse_color = (value, value, value, 1.0)
    for mesh in {obj.data for obj in hero.meshes}:
        palette = np.array([tuple(mat.diffuse_color) for mat in mesh.materials], dtype=np.float32)
        if not len(palette):
            palette = np.array([(0.55, 0.55, 0.55, 1.0)], dtype=np.float32)
        slots = np.empty(len(mesh.polygons), dtype=np.int32)
        counts = np.empty_like(slots)
        mesh.polygons.foreach_get("material_index", slots)
        mesh.polygons.foreach_get("loop_total", counts)
        display_color = mesh.color_attributes.new(name="WorkbenchGrayscale", type="FLOAT_COLOR", domain="CORNER")
        display_color.data.foreach_set("color", np.repeat(palette[slots], counts, axis=0).ravel())
        mesh.color_attributes.active_color = display_color

    hero_matrices = [stage1.local_matrix(row["subjects"]["haul__Hero"])
                     for row in frames[:STAGE1_END_INDEX + 1]]
    road_z = config["terrain_road_z_world_m"]
    for index, source_matrix in enumerate(hero_matrices):
        root.location.z = (road_z - source_matrix.translation.z) / source_matrix.to_scale().z
        root.keyframe_insert(data_path="location", index=2, frame=index + 1)
    root.location.z = 0.0
    root.keyframe_insert(data_path="location", index=2, frame=STAGE1_END_INDEX + FPS + 1)
    bridge.set_all_keyframes_linear(root)

    local_steps = []
    for previous, current in zip(hero_matrices, hero_matrices[1:]):
        forward = -(current.to_3x3() @ Vector((0, 1, 0)))
        local_steps.append((current.translation - previous.translation).dot(forward) / forward.length_squared)
    stage1.key_wheels(hero, np.r_[0.0, np.cumsum(local_steps)] / TIRE_OUTER_RADIUS)

    scene.frame_set(1)
    fleet = [hero]
    for spec in config["traffic"]:
        truck, angles = stage1.clone_truck(hero, spec, scene, frames, config)
        stage1.key_wheels(truck, angles)
        fleet.append(truck)
    return fleet


def world_surface(obj: bpy.types.Object, depsgraph) -> tuple[BVHTree, Vector, Vector]:
    evaluated = obj.evaluated_get(depsgraph)
    if evaluated.matrix_world == Matrix.Identity(4):
        bounds = np.array(evaluated.bound_box)
        return (BVHTree.FromObject(obj, depsgraph), Vector(bounds.min(axis=0)), Vector(bounds.max(axis=0)))
    # A transformed static mesh is triangulated in world space, including any scale.
    mesh = evaluated.to_mesh()
    try:
        points = stage1.mesh_vertices(mesh)
        matrix = np.asarray(evaluated.matrix_world)
        vertices = points @ matrix[:3, :3].T + matrix[:3, 3]
        mesh.calc_loop_triangles()
        triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
        return (
            BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True),
            Vector(vertices.min(axis=0)), Vector(vertices.max(axis=0)),
        )
    finally:
        evaluated.to_mesh_clear()


def audit_stage1_ground_contact(scene: bpy.types.Scene, fleet: list[stage1.Truck],
                                height_at_xy, road_z: float) -> dict:
    per_truck = {
        truck.root.name: {"wheel_count": len(truck.pivots), "max_abs_err_m": 0.0,
                          "min_signed_dz_m": math.inf, "max_signed_dz_m": -math.inf, "misses": 0}
        for truck in fleet
    }
    total_checks = 0
    global_max = 0.0
    road_max = 0.0
    worst = None
    tire_bottom = Vector((0, 0, -TIRE_OUTER_RADIUS))
    for index in range(STAGE1_END_INDEX + 1):
        scene.frame_set(index + 1)
        for truck in fleet:
            record = per_truck[truck.root.name]
            for pivot in truck.pivots:
                total_checks += 1
                contact = pivot.parent.matrix_world @ tire_bottom
                try:
                    surface_z = height_at_xy(contact.x, contact.y)
                except ValueError:
                    record["misses"] += 1
                    continue
                error = float(contact.z - surface_z)
                record["max_abs_err_m"] = max(record["max_abs_err_m"], abs(error))
                record["min_signed_dz_m"] = min(record["min_signed_dz_m"], error)
                record["max_signed_dz_m"] = max(record["max_signed_dz_m"], error)
                road_max = max(road_max, abs(surface_z - road_z))
                if worst is None or abs(error) > global_max:
                    global_max = abs(error)
                    worst = {"project_i": index, "truck": truck.root.name, "wheel": pivot.name,
                             "wheel_bottom_z_m": float(contact.z), "terrain_z_m": surface_z}
    wheel_count = sum(len(truck.pivots) for truck in fleet)
    misses = sum(record["misses"] for record in per_truck.values())
    for record in per_truck.values():
        for field in ("min_signed_dz_m", "max_signed_dz_m"):
            if not math.isfinite(record[field]):
                record[field] = None
    return {
        "sampled_frame_count": STAGE1_END_INDEX + 1,
        "wheel_count": wheel_count,
        "total_wheel_contact_checks": total_checks,
        "misses": misses,
        "threshold_m": GROUND_LIMIT_M,
        "road_datum_z_m": road_z,
        "max_abs_terrain_vs_datum_m": road_max,
        "global_max_abs_err_m": global_max if worst is not None else None,
        "worst_contact": worst,
        "trucks": per_truck,
        "stage1_ground_contact_pass": (
            len(fleet) == 5 and all(len(truck.pivots) == 12 for truck in fleet)
            and misses == 0 and max(global_max, road_max) <= GROUND_LIMIT_M
        ),
    }


@dataclass(slots=True)
class SweepStats:
    min_center_m: float = math.inf
    min_near_m: float = math.inf
    min_tick: int | None = None
    closest_part: str | None = None
    ray_hits: int = 0
    corner_hits: int = 0
    small_gap_hits: int = 0
    first_hit_tick: int | None = None

    def metrics(self) -> dict:
        return {
            "min_center_m": self.min_center_m if self.min_tick is not None else None,
            "min_near_m": self.min_near_m if math.isfinite(self.min_near_m) else None,
            "min_at_i": self.min_tick / SUBSTEPS if self.min_tick is not None else None,
            "closest_part": self.closest_part,
            "ray_hits": self.ray_hits,
            "corner_hits": self.corner_hits,
            "small_gap_hits": self.small_gap_hits,
            "first_hit_i": self.first_hit_tick / SUBSTEPS if self.first_hit_tick is not None else None,
        }


@dataclass(slots=True)
class DistanceWindow:
    sample_count: int = 0
    minimum: float = math.inf
    maximum: float = -math.inf
    min_tick: int | None = None
    max_tick: int | None = None
    ray_hits: int = 0
    corner_hits: int = 0
    small_gap_hits: int = 0

    def observe(self, tick: int, distance: float, hits: tuple[int, int, int]) -> None:
        if math.isfinite(distance):
            self.sample_count += 1
            if distance < self.minimum:
                self.minimum, self.min_tick = distance, tick
            if distance > self.maximum:
                self.maximum, self.max_tick = distance, tick
        rays, corners, small = hits
        self.ray_hits += rays
        self.corner_hits += corners
        self.small_gap_hits += small

    def metrics(self) -> dict:
        return {
            "sample_count": self.sample_count,
            "minimum_camera_to_bvh_m": self.minimum if self.min_tick is not None else None,
            "maximum_camera_to_bvh_m": self.maximum if self.max_tick is not None else None,
            "min_at_i": self.min_tick / SUBSTEPS if self.min_tick is not None else None,
            "max_at_i": self.max_tick / SUBSTEPS if self.max_tick is not None else None,
            "ray_hits": self.ray_hits,
            "corner_hits": self.corner_hits,
            "small_gap_hits": self.small_gap_hits,
        }


def nearest_distance(tree: BVHTree, point: Vector, low: Vector, high: Vector, limit: float) -> float:
    distance_sq = (max(low.x - point.x, point.x - high.x, 0.0) ** 2
                   + max(low.y - point.y, point.y - high.y, 0.0) ** 2
                   + max(low.z - point.z, point.z - high.z, 0.0) ** 2)
    if distance_sq > limit * limit:
        return math.inf
    location, _, _, distance = tree.find_nearest(point, limit)
    return float(distance) if location is not None else math.inf


def probe_surface(
    surface: tuple[BVHTree, Vector, Vector],
    points: list[Vector], previous: list[Vector] | None, radius: float, swept_radius: float,
    record: SweepStats, tick: int, name: str, scale: float, scene_query_limit: float,
) -> tuple[float, tuple[int, int, int]]:
    tree, low, high = surface
    center = points[0]
    old_center = previous[0] if previous is not None else center
    epsilon = SURFACE_GAP_EPSILON_M / scale
    center_limit = max(
        record.min_center_m / scale, scene_query_limit / scale,
        radius + max(record.min_near_m / scale, epsilon),
    )
    center_distance = nearest_distance(tree, center, low, high, center_limit)
    if center_distance * scale < record.min_center_m:
        record.min_center_m = center_distance * scale
        record.min_tick = tick
        record.closest_part = name
    near_distance = math.inf
    if center_distance <= radius + max(record.min_near_m / scale, epsilon):
        for point in points[1:]:
            near_limit = max(epsilon, min(near_distance, record.min_near_m / scale))
            near_distance = min(near_distance, nearest_distance(tree, point, low, high, near_limit))
        record.min_near_m = min(record.min_near_m, near_distance * scale)

    ray_hits = 0
    corner_hits = 0
    # All near-plane sample trajectories lie inside the swept center AABB expanded
    # by the larger of the two near-plane radii, including relative truck motion.
    if not any(
        max(current, old) + swept_radius < lo or min(current, old) - swept_radius > hi
        for current, old, lo, hi in zip(center, old_center, low, high)
    ):
        corner_hits = sum(stage1.ray_segment(tree, points[a], points[b], low, high) for a, b in NEAR_EDGES)
        if corner_hits == 0 and center_distance <= radius:
            # Catch narrow structure that crosses a face between the edge and diagonal rays.
            near_volume = BVHTree.FromPolygons(points, NEAR_PYRAMID, all_triangles=True)
            corner_hits = int(bool(tree.overlap(near_volume)))
        if previous is not None:
            ray_hits = sum(stage1.ray_segment(tree, a, b, low, high) for a, b in zip(previous, points))
    small_gap_hits = int(min(center_distance, near_distance) <= epsilon)
    if ray_hits or corner_hits or small_gap_hits:
        if record.first_hit_tick is None:
            record.first_hit_tick = tick
        record.ray_hits += ray_hits
        record.corner_hits += corner_hits
        record.small_gap_hits += small_gap_hits
    return center_distance * scale, (ray_hits, corner_hits, small_gap_hits)


def audit_full_bvh_clearance(scene: bpy.types.Scene, static_surfaces: dict, fleet: list[stage1.Truck]) -> tuple[dict, dict]:
    scene.frame_set(1)
    vertices = {mesh: stage1.mesh_vertices(mesh)
                for mesh in {obj.data for truck in fleet for obj in truck.meshes}}
    rig_parts = stage1.sweep_shapes(fleet, vertices)
    records = {name: SweepStats() for name in (*static_surfaces, *(truck.root.name for truck in fleet))}
    group_by_object = {name: key for key, name in CORRIDOR_GROUPS.items()}
    corridor_stats = {key: DistanceWindow() for key in CORRIDOR_GROUPS}
    window_stats = {key: DistanceWindow() for key in STRUCTURE_DISTANCE_WINDOWS}
    windows_by_object = {
        name: (key, start, stop) for key, (name, start, stop, _) in STRUCTURE_DISTANCE_WINDOWS.items()
    }
    key_frames = {index: stamp for stamp, index in (*ANCHORS, *DIAGNOSTIC_ANCHORS, *CLEARANCE_ANCHORS)}
    key_distances = {}
    previous_points = None
    previous_rig_points = {}
    previous_radius = 0.0
    corridor_min = math.inf
    corridor_nearest_tick = None
    corridor_nearest_name = None

    sample_count = FRAME_COUNT * SUBSTEPS
    for tick in range(sample_count):
        index, sub = divmod(tick, SUBSTEPS)
        scene.frame_set(index + 1, subframe=sub / SUBSTEPS)
        points = stage1.near_plane_points(scene)
        radius = max((point - points[0]).length for point in points[1:])
        swept_radius = max(radius, previous_radius) + 1e-6
        in_corridor = CORRIDOR_WINDOW[0] * SUBSTEPS <= tick <= CORRIDOR_WINDOW[1] * SUBSTEPS
        key_frame = sub == 0 and index in key_frames
        need_scene_distance = in_corridor or key_frame
        scene_distance, scene_name = math.inf, None
        distances = {}

        for name, surface in static_surfaces.items():
            window = windows_by_object.get(name)
            in_window = window is not None and window[1] * SUBSTEPS <= tick <= window[2] * SUBSTEPS
            exact = in_window or (in_corridor and name in group_by_object) or key_frame
            query = math.inf if exact else (scene_distance if need_scene_distance else 0.0)
            distance, hits = probe_surface(surface, points, previous_points, radius, swept_radius,
                                           records[name], tick, name, 1.0, query)
            if in_corridor and name in group_by_object:
                corridor_stats[group_by_object[name]].observe(tick, distance, hits)
            if in_window:
                window_stats[window[0]].observe(tick, distance, hits)
            if key_frame:
                distances[name] = distance if math.isfinite(distance) else None
            if need_scene_distance and distance < scene_distance:
                scene_distance, scene_name = distance, name

        for truck, parts in zip(fleet, rig_parts):
            name = truck.root.name
            scale = truck.root.matrix_world.to_scale().x
            truck_distance = math.inf
            for obj, tree, low, high in parts:
                inverse = obj.matrix_world.inverted()
                local = [inverse @ point for point in points]
                query = math.inf if key_frame else (scene_distance if need_scene_distance else 0.0)
                distance, _ = probe_surface(
                    (tree, low, high), local, previous_rig_points.get(obj), radius / scale,
                    swept_radius / scale, records[name], tick, obj.name, scale, query,
                )
                previous_rig_points[obj] = local
                truck_distance = min(truck_distance, distance)
                if need_scene_distance and distance < scene_distance:
                    scene_distance, scene_name = distance, name
            if key_frame:
                distances[name] = truck_distance if math.isfinite(truck_distance) else None

        if in_corridor and scene_distance < corridor_min:
            corridor_min, corridor_nearest_tick, corridor_nearest_name = scene_distance, tick, scene_name
        if key_frame:
            key_distances[key_frames[index]] = {
                "i": index, "t_sec": index / FPS, "nearest_world_m": scene_distance,
                "nearest_object": scene_name, "per_object_center_distance_m": distances,
            }
        previous_points = points
        previous_radius = radius
        if tick and tick % 1200 == 0:
            print(f"[bvh] {tick}/{sample_count} quarter-frame samples", flush=True)

    rays = sum(record.ray_hits for record in records.values())
    corners = sum(record.corner_hits for record in records.values())
    small_gaps = sum(record.small_gap_hits for record in records.values())
    overhang = STRUCTURE_DISTANCE_WINDOWS["overhang_close_pass"][0]
    overhang_880 = key_distances["14p67s"]["per_object_center_distance_m"].get(overhang)
    overhang_892 = key_distances["14p87s"]["per_object_center_distance_m"].get(overhang)
    corridor_min_pass = math.isfinite(corridor_min) and corridor_min > 6.0
    structure_metrics = {
        key: {
            "object": name, "frame_range_inclusive": [start, end],
            "threshold_m": limit, "clearance_gt_threshold": window_stats[key].min_tick is not None
            and window_stats[key].minimum > limit,
            **window_stats[key].metrics(),
        }
        for key, (name, start, end, limit) in STRUCTURE_DISTANCE_WINDOWS.items()
    }
    bvh_metrics = {
        "frame_range_exclusive": [0, FRAME_COUNT],
        "substeps_per_frame": SUBSTEPS,
        "total_subsamples": sample_count,
        "total_subframe_ray_hits": rays,
        "total_near_clip_corner_hits": corners,
        "total_small_gap_hits": small_gaps,
        "small_gap_epsilon_m": SURFACE_GAP_EPSILON_M,
        "full_span_fleet_sweep": [truck.root.name for truck in fleet],
        "clearance_14p67s_overhang_m": overhang_880,
        "clearance_14p87s_overhang_m": overhang_892,
        "corridor_19p50_to_22p50s_min_clearance_m": corridor_min if math.isfinite(corridor_min) else None,
        "corridor_19p50_to_22p50s_min_at_i": (
            corridor_nearest_tick / SUBSTEPS if corridor_nearest_tick is not None else None
        ),
        "corridor_19p50_to_22p50s_min_object": corridor_nearest_name,
        "corridor_gate_gt_6m_pass": corridor_min_pass,
        "structure_clearance_windows": structure_metrics,
        "key_frame_clearances": key_distances,
        "per_object_clearance": {name: record.metrics() for name, record in records.items()},
        "bvh_anti_clipping_pass": (
            sample_count == 6060 and rays == corners == small_gaps == 0 and corridor_min_pass
            and overhang_880 is not None and overhang_892 is not None
            and min(overhang_880, overhang_892) > 3.0
        ),
    }
    corridor_count = (CORRIDOR_WINDOW[1] - CORRIDOR_WINDOW[0]) * SUBSTEPS + 1
    limits = (6.0, 160.0)
    bilateral_pass = corridor_min_pass and all(
        stats.sample_count == corridor_count and stats.minimum > limits[0]
        and stats.ray_hits == stats.corner_hits == stats.small_gap_hits == 0
        for stats in corridor_stats.values()
    ) and all(
        corridor_stats[side].maximum < limits[1]
        for side in ("left_flanking_structures", "right_flanking_structures")
    )
    corridor_metrics = {
        "frame_range_inclusive": list(CORRIDOR_WINDOW),
        "subsamples": corridor_count,
        "minimum_clearance_exclusive_m": limits[0],
        "maximum_flank_distance_exclusive_m": limits[1],
        "groups": {
            key: {"object": CORRIDOR_GROUPS[key], "present": CORRIDOR_GROUPS[key] in static_surfaces,
                  **stats.metrics()}
            for key, stats in corridor_stats.items()
        },
        "bilateral_enclosed_and_clear_pass": bilateral_pass,
    }
    return bvh_metrics, corridor_metrics


def configure_workbench(scene: bpy.types.Scene, size: tuple[int, int], *, transparent: bool) -> None:
    render = scene.render
    render.engine = "BLENDER_WORKBENCH"
    render.resolution_x, render.resolution_y = size
    render.resolution_percentage = 100
    render.pixel_aspect_x = FULL_ASPECT * size[1] / size[0]
    render.pixel_aspect_y = 1.0
    render.fps = FPS
    render.fps_base = 1.0
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    render.image_settings.color_depth = "8"
    render.film_transparent = transparent
    render.use_compositing = False
    render.use_sequencer = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.52
    scene.view_settings.gamma = 1.0
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World_Haul_Stage2_v2")
    scene.world.color = (0.055, 0.055, 0.055)
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "VERTEX"
    shading.show_cavity = True
    shading.cavity_type = "WORLD"
    shading.cavity_ridge_factor = 0.65
    shading.cavity_valley_factor = 0.85
    shading.show_shadows = False
    shading.show_object_outline = True
    shading.object_outline_color = (0.12, 0.12, 0.12)
    shading.show_backface_culling = False
    shading.show_xray = False
    shading.show_specular_highlight = False
    scene.display.render_aa = "8"


def render_anchors(scene: bpy.types.Scene) -> None:
    folder = OUT_DIR / "wb_anchors"
    folder.mkdir(exist_ok=True)
    comparisons = ANCHORS + DIAGNOSTIC_ANCHORS
    for role, frames in (("clay", comparisons + CLEARANCE_ANCHORS), ("solid", comparisons)):
        configure_workbench(scene, ANCHOR_SIZE, transparent=role == "clay")
        for stamp, index in frames:
            scene.frame_set(index + 1)
            scene.render.filepath = str(folder / f"{role}_{stamp}_i{index:04d}.png")
            bpy.ops.render.render(write_still=True)


def save_and_render_sequence(scene: bpy.types.Scene) -> None:
    folder = OUT_DIR / "wb_seq_1k60"
    folder.mkdir(exist_ok=True)
    configure_workbench(scene, FULL_SIZE, transparent=False)
    scene.frame_set(1)
    scene.render.filepath = "//wb_seq_1k60/f#####"
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / "haul_terrain_layout_0_to_25p25s_v2.blend"))
    started = time.perf_counter()
    for frame in range(1, FRAME_COUNT + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"f{frame:05d}.png")
        bpy.ops.render.render(write_still=True)
        if frame % 150 == 0 or frame == FRAME_COUNT:
            print(f"[render] {frame}/{FRAME_COUNT} ({time.perf_counter() - started:.1f}s)", flush=True)


def main() -> None:
    args = arguments()
    started = time.perf_counter()
    timeline = stage1.read_json(BRIDGE_JSON)
    v3_camera = stage1.read_json(V3_CAMERA_JSON)
    config = stage1.read_json(STAGE1_CONFIG)
    merged = frozen_camera_rows(timeline, v3_camera)
    sensor_width = float(timeline["contract"]["sensor_width_mm"])
    cam_xyz = np.array([row["cam"]["location"] for row in merged], dtype=np.float64)

    scene = bpy.context.scene
    bridge.clear_scene_objects(scene)
    scene.name = "Scene_Haul_Stage2_TerrainLayout_v2"
    scene.frame_start = 1
    scene.frame_end = FRAME_COUNT
    configure_workbench(scene, FULL_SIZE, transparent=False)
    camera = build_camera(scene, merged, sensor_width)
    fleet = build_stage1_fleet(scene, timeline["frames"], config)
    collection = bpy.data.collections.new("Stage2_UnifiedPitTerrain_And_Blockouts_v2")
    scene.collection.children.link(collection)
    terrain, terrain_stats = build_unified_terrain_mesh(collection, cam_xyz=cam_xyz)
    scene.frame_set(1)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    terrain_surface = world_surface(terrain, depsgraph)
    terrain_tree, terrain_low, terrain_high = terrain_surface
    ray_origin_z = terrain_high.z + 10.0
    ray_length = ray_origin_z - terrain_low.z + 10.0
    down = Vector((0, 0, -1))

    def height_at_xy(x: float, y: float) -> float:
        location, _, _, _ = terrain_tree.ray_cast(Vector((x, y, ray_origin_z)), down, ray_length)
        if location is None:
            raise ValueError(f"No terrain under world coordinate ({x:.4f}, {y:.4f})")
        # Shorten the second ray to recover height at local float32 precision.
        local, _, _, _ = terrain_tree.ray_cast(Vector((x, y, location.z + 1.0)), down, 2.0)
        return float(local.z if local is not None else location.z)

    blockouts = build_macro_blockouts(collection, height_at_xy)
    scene.frame_set(1)
    expected = {terrain, *blockouts, *(obj for truck in fleet for obj in truck.meshes)}
    rendered = {obj for obj in scene.objects if obj.type == "MESH" and not obj.hide_render}
    coverage_pass = expected == rendered
    static_surfaces = {terrain.name: terrain_surface}
    static_surfaces.update({obj.name: world_surface(obj, depsgraph) for obj in blockouts})
    print(f"[layout] {terrain_stats['triangle_count']} terrain triangles, {len(blockouts)} blockout groups", flush=True)

    camera_metrics = audit_camera_freeze(scene, camera, merged, timeline, v3_camera)
    ground = audit_stage1_ground_contact(scene, fleet, height_at_xy, config["terrain_road_z_world_m"])
    exposure = audit_triple_bucket_wheel_exposure(height_at_xy)
    convoy = audit_convoy_flat_benches(blockouts, height_at_xy)
    diagnostic = excavator_3frame_diagnostic(merged, sensor_width, FULL_ASPECT)
    macro_projections = audit_macro_projections(merged, sensor_width, FULL_ASPECT, blockouts)
    bvh, corridor = audit_full_bvh_clearance(scene, static_surfaces, fleet)
    overhang = macro_projections["frustum_clipped_geometry_uv"][STRUCTURE_DISTANCE_WINDOWS["overhang_close_pass"][0]]
    overhang_845, overhang_880, overhang_892 = (overhang[str(i)] for i in (845, 880, 892))
    overhang_polish_pass = bool(
        overhang_880 and 0.12 <= overhang_880["u_min"] <= 0.24
        and overhang_892 and overhang_892["u_min"] <= 0.12
        and math.isclose(overhang_892["u_max"], 1.0, rel_tol=0.0, abs_tol=1e-12)
        and 0.28 <= overhang_892["v_max"] <= 0.36
    )

    gates = {
        "camera_freeze": camera_metrics["camera_freeze_pass"],
        "stage1_ground_contact": ground["stage1_ground_contact_pass"],
        "terrain_continuity": bool(
            terrain_stats["single_connected_sheet"]
            and max(terrain_stats["near_mid_corridor_max_ds_m"],
                    terrain_stats["near_mid_corridor_max_dn_m"]) <= 2.5
        ),
        "rendered_mesh_coverage": coverage_pass,
        "full_bvh_anti_clipping": bvh["bvh_anti_clipping_pass"],
        "structure_clearance_windows": all(
            window["clearance_gt_threshold"] for window in bvh["structure_clearance_windows"].values()
        ),
        "overhang_14p08s_top_right": bool(
            overhang_845 and overhang_845["u_min"] > 0.80 and overhang_845["v_max"] < 0.24
        ),
        "wheel_exposure": exposure["all_wheels_ge_78pct_pass"],
        "convoy_flat_benches": convoy["all_convoy_flat_pass"],
        "excavator_diagnostic_complete": diagnostic["diagnostic_complete"] and diagnostic["exceeds_60px_redline"],
        "corridor_bilateral_enclosure": corridor["bilateral_enclosed_and_clear_pass"],
    }
    payload = {
        "mode": args.mode,
        "camera_source_files": [path.relative_to(REPO).as_posix() for path in (V3_CAMERA_JSON, BRIDGE_JSON)],
        "legacy_glb_imported": False,
        "camera_freeze_audit": camera_metrics,
        "terrain_continuity": terrain_stats,
        "stage1_ground_contact_audit": ground,
        "full_bvh_clearance_audit": bvh,
        "triple_bucket_wheel_exposure_audit": exposure,
        "convoy_flat_bench_audit": convoy,
        "excavator_3frame_diagnostic": diagnostic,
        "corridor_bilateral_enclosure_audit": corridor,
        "macro_anchor_projections": macro_projections,
        "blockout_objects": [obj.name for obj in blockouts],
        "rendered_mesh_count": len(rendered),
        "unexpected_render_meshes": sorted(obj.name for obj in rendered - expected),
        "missing_render_meshes": sorted(obj.name for obj in expected - rendered),
        "anchor_frames": {
            "main": [{"stamp": stamp, "project_i": index} for stamp, index in ANCHORS],
            "diagnostic": [{"stamp": stamp, "project_i": index} for stamp, index in DIAGNOSTIC_ANCHORS],
            "clearance": [{"stamp": stamp, "project_i": index} for stamp, index in CLEARANCE_ANCHORS],
        },
        "overhang_14p67s_14p87s_polish_pass": overhang_polish_pass,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "audit_elapsed_sec": time.perf_counter() - started,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = OUT_DIR / "haul_terrain_audit_metrics_v2.json"
    temporary_audit = audit_path.with_suffix(".json.tmp")
    stage1.write_json(temporary_audit, payload)
    temporary_audit.replace(audit_path)
    print(f"[audit] {gates}", flush=True)
    if not payload["all_gates_pass"]:
        raise RuntimeError(f"Stage 2 v2 audit gates failed. See {audit_path}")
    if not overhang_polish_pass:
        raise RuntimeError(f"Stage 2 v2 overhang projection missed a clearance anchor. See {audit_path}")

    if args.mode == "anchors":
        render_anchors(scene)
    else:
        save_and_render_sequence(scene)
    print(f"[done] {args.mode} completed in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
