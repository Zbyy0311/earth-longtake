"""Build and verify the six-second Milestone C layout in Blender 5.3."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations, product
import json
import math
from pathlib import Path
import re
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
    sys.path.insert(0, str(folder))

import build_stage1_layout as v1
import import_layout_timeline as bridge_import
from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, build_hero_haul_truck

FPS = 60
FRAMES = 360
AUDIT_WIDTH, AUDIT_HEIGHT = 920, 360
V1_DIR = REPO / "output/blender/milestone-c-stage1-layout"
OUT_DIR = V1_DIR.with_name("milestone-c-stage1-layout-v2")
BRIDGE_DIR = REPO / "output/bridge/v2-full-cam-r7"
LEGACY = re.compile(r"DYN__haul__(?:Hero|HaulTraffic-\d+|L1|RightTruck1|stage2OreTruck)(?:\.\d+)?$")
CAM_FIELDS = ("location", "quaternion_wxyz", "lens", "shift_x", "shift_y", "clip_start", "clip_end")
TRAFFIC_COLORS = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0))
PART_COLORS = {"cab": (1.0, 0.0, 1.0), "bed": (0.0, 1.0, 1.0)}
HERO_COLOR = (1.0, 1.0, 1.0)
WHEEL_NAMES = ("Wheel_Axle1_FrontSteer", "Wheel_Axle6_TrailerRear")


@dataclass
class Truck:
    root: bpy.types.Object
    meshes: tuple
    pivots: tuple
    cab: bpy.types.Object
    bed: bpy.types.Object


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=Path, default=BRIDGE_DIR)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--calib", type=Path, default=SCRIPTS / "stage1_calib_v2_r2.json")
    parser.add_argument("--mode", choices=("anchors", "full"), default="full")
    return parser.parse_args(argv)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def local_matrix(subject):
    return Matrix(np.array(subject["matrix_world_blender_row_major"]).reshape(4, 4).tolist())


def calibrated_stream(timeline, config, v1_config):
    """Keep all camera entries on the source timeline, replacing only the calibrated Haul samples."""
    profile = config["camera"]
    fade_start = profile["fade_start_sec"]
    fade_end = profile["fade_end_sec"]
    merge = profile["merge_sec"]
    coefficients = np.array(profile["polynomial_coefficients_ascending"])
    assert 0 <= fade_start < fade_end <= merge <= 5.9
    assert merge == v1_config["t_merge"]
    result = []
    for row in timeline["frames"]:
        t = row["i"] / FPS
        cameras = dict(row["cameras"])
        if t < merge:
            cam = v1.compute_calibrated_camera_frame(row, v1_config)
            if t < fade_end:
                # A cubic correction with a quintic fade has zero value, slope and curvature at fade_end.
                s = min(1.0, max(0.0, (t - fade_start) / (fade_end - fade_start)))
                dx, dy, dz, yaw, pitch, lens, shift_x, shift_y = (
                    np.polynomial.polynomial.polyval(t / fade_end, coefficients)
                    * (1 - s) ** 3 * (1 + 3 * s + 6 * s * s)
                )
                matrix = local_matrix(row["subjects"]["haul__Hero"])
                cam["location"] = list(Vector(cam["location"]) + matrix.to_3x3() @ Vector((dx, dy, dz)))
                rotation = Quaternion(cam["quaternion_wxyz"])
                rotation = Quaternion((0, 0, 1), math.radians(yaw)) @ rotation
                rotation = rotation @ Quaternion((1, 0, 0), math.radians(pitch))
                cam["quaternion_wxyz"] = list(rotation.normalized())
                cam["lens"] += float(lens)
                cam["shift_x"] += float(shift_x)
                cam["shift_y"] += float(shift_y)
            cameras["haul"] = {field: cam[field] for field in CAM_FIELDS}
        result.append({"i": row["i"], "frame": row["frame"], "t": t, "cameras": cameras})
    return result


def key_camera(camera, stream):
    camera.animation_data_clear()
    camera.data.animation_data_clear()
    previous = None
    for row in stream[:FRAMES + 7]:
        cam, frame = row["cameras"]["haul"], row["frame"]
        rotation = Quaternion(cam["quaternion_wxyz"])
        if previous is not None:
            assert previous.dot(rotation) > 0, f"Quaternion hemisphere changed at frame {frame}"
        previous = rotation
        camera.location = cam["location"]
        camera.rotation_quaternion = rotation
        for field in ("location", "rotation_quaternion"):
            camera.keyframe_insert(data_path=field, frame=frame)
        for field in CAM_FIELDS[2:]:
            setattr(camera.data, field, cam[field])
            camera.data.keyframe_insert(data_path=field, frame=frame)
    bridge_import.set_all_keyframes_linear(camera)
    bridge_import.set_all_keyframes_linear(camera.data)


def clone_truck(hero, spec, scene, frames, config):
    name = spec["name"]
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    copies = {}
    for obj in (hero.root, *hero.root.children_recursive):
        copy = obj.copy()
        copy.animation_data_clear()
        copy.name = name if obj == hero.root else f"{name}__{obj.name}"
        collection.objects.link(copy)
        copies[obj] = copy
    for obj, copy in copies.items():
        copy.parent = None if obj == hero.root else copies[obj.parent]
        copy.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
        copy.matrix_basis = obj.matrix_basis.copy()
    root = copies[hero.root]
    frame_i = spec["reference_frame_i"]
    ref = local_matrix(frames[frame_i]["subjects"]["haul__Hero"])
    speed = spec["signed_road_speed_mps"]
    position = ref @ Vector((spec["lane_x_hero_local_m"], spec["y_hero_local_at_reference_m"], 0))
    position.z = config["terrain_road_z_world_m"]
    road = (ref.to_3x3() @ Vector((0, 1, 0))).normalized()
    root.rotation_mode = "QUATERNION"
    facing = math.pi if speed > 0 else 0.0
    root.rotation_quaternion = ref.to_quaternion() @ Quaternion((0, 0, 1), facing)
    root.scale = (config["traffic_uniform_scale"],) * 3
    root["lane_x_hero_local_m"] = spec["lane_x_hero_local_m"]
    root["signed_road_speed_mps"] = speed
    locations = [position + (i - frame_i) * speed / FPS * road for i in range(FRAMES + 1)]
    for i in (0, FRAMES):
        root.location = locations[i]
        root.keyframe_insert(data_path="location", frame=i + 1)
    bridge_import.set_all_keyframes_linear(root)
    truck = Truck(root, tuple(copies[o] for o in hero.meshes), tuple(copies[o] for o in hero.pivots),
                  copies[hero.cab], copies[hero.bed])
    assert all(source.data is instance.data for source, instance in zip(hero.meshes, truck.meshes))
    angles = np.arange(FRAMES + 1) * abs(speed) / FPS / root.scale.x / TIRE_OUTER_RADIUS
    return truck, angles


def key_wheels(truck, angles):
    assert len(truck.pivots) == 12
    for pivot in truck.pivots:
        pivot.rotation_mode = "XYZ"
        for i, angle in enumerate(angles, 1):
            pivot.rotation_euler.x = float(angle)
            pivot.keyframe_insert(data_path="rotation_euler", index=0, frame=i)
        bridge_import.set_all_keyframes_linear(pivot)


def build_scene(bridge_dir, timeline, config, stream):
    scene = bpy.context.scene
    scene.name = "Scene_Haul_Stage1_Layout_v2"
    imported = bridge_import.import_single_scene(
        scene, "haul", bridge_dir, timeline, 0, FRAMES + 1, "compositor", "whitebox",
    )
    scene.frame_end = FRAMES
    legacy = [obj for obj in scene.objects if LEGACY.fullmatch(obj.name)]
    for obj in legacy:
        obj.animation_data_clear()
        obj.hide_viewport = obj.hide_render = True
        obj["legacy_disabled"] = True

    scene.frame_set(1)
    hero_anchor = imported["anchors"]["haul__Hero"][0]
    collection = bpy.data.collections.new("HeroHaulTruck_CN171_v3_Col")
    scene.collection.children.link(collection)
    built = build_hero_haul_truck(name="HeroHaulTruck_CN171_v3", collection=collection, parent=hero_anchor)
    root = built["root"]
    parts = built["parts"]
    hero = Truck(root, tuple(o for o in root.children_recursive if o.type == "MESH"),
                 tuple(parts["spin_pivots"]), parts["cab"], parts["dump_bed"])
    frames = timeline["frames"]
    subjects = [row["subjects"]["haul__Hero"] for row in frames[:FRAMES + 1]]
    matrices = [local_matrix(subject) for subject in subjects]
    steps = []
    for previous, current in zip(matrices, matrices[1:]):
        forward = -(current.to_3x3() @ Vector((0, 1, 0)))
        steps.append((current.translation - previous.translation).dot(forward) / forward.length_squared)
    key_wheels(hero, np.r_[0, np.cumsum(steps)] / TIRE_OUTER_RADIUS)
    traffic = []
    for spec in config["traffic"]:
        truck, angles = clone_truck(hero, spec, scene, frames, config)
        key_wheels(truck, angles)
        traffic.append(truck)
    assert len(traffic) == 4
    key_camera(imported["camera"], stream)
    scene.frame_set(1)
    return scene, hero, traffic, legacy


def mesh_vertices(mesh):
    coords = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", coords.ravel())
    return coords


def transform(points, matrix):
    m = np.asarray(matrix, dtype=np.float64)
    return points @ m[:3, :3].T + m[:3, 3]


def image_projection(scene):
    """Return world-to-eye and horizontal sensor-fit coefficients for the current image raster."""
    camera = scene.camera
    aspect = (scene.render.resolution_x * scene.render.pixel_aspect_x
              / (scene.render.resolution_y * scene.render.pixel_aspect_y))
    focal = camera.data.lens / camera.data.sensor_width
    return camera.matrix_world.inverted(), np.array((focal, -focal * aspect)), np.array((
        0.5 - camera.data.shift_x, 0.5 + camera.data.shift_y * aspect,
    ))


def project_vertices(objects, projection, vertices):
    world_to_eye, focal, center = projection
    out = []
    for obj in objects:
        eye = transform(vertices[obj.data], world_to_eye @ obj.matrix_world)
        front = eye[:, 2] < 0.0
        out.append(eye[front, :2] * focal / -eye[front, 2, None] + center)
    return np.concatenate(out)


def projected_bounds(uv):
    horizontal = uv[(0 <= uv[:, 1]) & (uv[:, 1] <= 1), 0]
    vertical = uv[(0 <= uv[:, 0]) & (uv[:, 0] <= 1), 1]
    top, bottom = float(vertical.min()), float(vertical.max())
    return {"u_left": float(horizontal.min()), "u_right": float(horizontal.max()),
            "v_top": top, "v_bottom": bottom, "v_center_topdown": (top + bottom) / 2}


def measure_hero(scene, hero, projection, vertices):
    result = projected_bounds(project_vertices(hero.meshes, projection, vertices))
    eye = hero.root.matrix_world.inverted() @ scene.camera.matrix_world.translation
    side = "R" if eye.x < 0 else "L"
    for end, wheel in zip(("front", "rear"), WHEEL_NAMES):
        obj = next(o for o in hero.meshes if o.name == f"{wheel}_{side}")
        result[f"v_{end}_wheel_bottom"] = float(project_vertices((obj,), projection, vertices)[:, 1].max())
    result["delta_v_wheels"] = result["v_front_wheel_bottom"] - result["v_rear_wheel_bottom"]
    return result


def frozen_audit(timeline, stream, old_camera, merge_i):
    maxima = {key: 0.0 for key in CAM_FIELDS}
    entries = 0
    for original, actual in zip(timeline["frames"][FRAMES:], stream[FRAMES:], strict=True):
        assert original["cameras"].keys() == actual["cameras"].keys()
        for scene_name, before in original["cameras"].items():
            after = actual["cameras"][scene_name]
            for key in maxima:
                maxima[key] = max(maxima[key], float(np.max(np.abs(
                    np.asarray(before[key]) - np.asarray(after[key]),
                ))))
            entries += 1
    late_diff = max(
        float(np.max(np.abs(np.asarray(old_camera[i][key]) - np.asarray(stream[i]["cameras"]["haul"][key]))))
        for i in range(216, FRAMES) for key in CAM_FIELDS
    )
    exact_merge = all(stream[i]["cameras"] == timeline["frames"][i]["cameras"]
                      for i in range(merge_i, len(stream)))
    return {
        "checked_frame_range": [FRAMES, len(stream)],
        "checked_frame_count": len(stream) - FRAMES,
        "checked_scene_camera_entries": entries,
        "max_abs_location_diff": maxima["location"],
        "max_abs_quaternion_diff": maxima["quaternion_wxyz"],
        "max_abs_lens_diff": maxima["lens"],
        "max_abs_shift_diff": max(maxima["shift_x"], maxima["shift_y"]),
        "max_abs_clip_diff": max(maxima["clip_start"], maxima["clip_end"]),
        "exact_frozen_from_frame_i": merge_i,
        "exact_merge_pass": exact_merge,
        "preserved_v1_frame_range": [216, FRAMES],
        "max_abs_approved_v1_late_camera_diff": late_diff,
        "zero_regression_pass": len(stream) == 3255 and entries == 3064
        and not any(maxima.values()) and exact_merge and late_diff <= 1e-6,
    }


def kinematics_audit(stream, timeline, merge_i):
    cameras = [row["cameras"]["haul"] for row in stream[:FRAMES + 7]]
    frozen = [row["cameras"]["haul"] for row in timeline["frames"][:FRAMES + 7]]

    def channels(samples):
        angles = np.array([v1._cam_euler_ypr(cam["quaternion_wxyz"]) for cam in samples])
        angles[:, 0] = np.rad2deg(np.unwrap(np.deg2rad(angles[:, 0])))
        return np.column_stack(([cam["location"] for cam in samples], angles,
                                [[cam[key] for key in ("lens", "shift_x", "shift_y")] for cam in samples]))

    samples, baseline = channels(cameras), channels(frozen)
    velocity = np.diff(samples, axis=0) * FPS
    accel = np.diff(velocity, axis=0) * FPS
    speed = np.linalg.norm(velocity[:, :3], axis=1)
    accel_norm = np.linalg.norm(accel[:, :3], axis=1)
    signed_yaw = np.sign(velocity[:216, 3])
    signed_yaw = signed_yaw[signed_yaw != 0]
    flips = int(np.count_nonzero(np.diff(signed_yaw)))
    seam = abs(velocity[FRAMES] - velocity[FRAMES - 1])
    seam_velocity_jump = float(np.linalg.norm(seam[:3]))
    result = {
        "sample_rate_hz": FPS,
        "max_speed_mps": float(speed[:FRAMES].max()),
        "max_accel_mps2": float(accel_norm[:FRAMES - 1].max()),
        "min_vz_mps": float(velocity[:FRAMES, 2].min()),
        "max_abs_vertical_accel_mps2": float(np.abs(accel[:FRAMES - 1, 2]).max()),
        "max_abs_yaw_rate_dps": float(np.abs(velocity[:FRAMES, 3]).max()),
        "max_abs_yaw_accel_dps2": float(np.abs(accel[:FRAMES - 1, 3]).max()),
        "max_abs_pitch_rate_dps": float(np.abs(velocity[:FRAMES, 4]).max()),
        "max_abs_pitch_accel_dps2": float(np.abs(accel[:FRAMES - 1, 4]).max()),
        "max_abs_roll_deg": float(np.abs(samples[:FRAMES, 5]).max()),
        "max_abs_roll_rate_dps": float(np.abs(velocity[:FRAMES, 5]).max()),
        "max_abs_lens_rate_mmps": float(np.abs(velocity[:FRAMES, 6]).max()),
        "yaw_sign_flips_0_to_3p6s": flips,
        "yaw_rate_range_0_to_3p6s_dps": [float(velocity[:216, 3].min()), float(velocity[:216, 3].max())],
        "seam_at_6p00s": {"vel_jump_mps": seam_velocity_jump, "yaw_rate_jump_dps": float(seam[3]),
                          "pitch_rate_jump_dps": float(seam[4]), "lens_rate_jump_mmps": float(seam[6])},
        "c2_calibration_envelope_end_frame_i": merge_i,
        "seam_max_abs_delta_vs_frozen": [
            float(np.abs(np.diff(samples - baseline, n=order, axis=0)[FRAMES - 2:FRAMES + 2]).max())
            * FPS ** order for order in range(3)
        ],
        "derivative_channels": ["x", "y", "z", "yaw", "pitch", "roll", "lens", "shift_x", "shift_y"],
        "forward_first_difference_per_sec": velocity.tolist(),
        "forward_second_difference_per_sec_squared": accel.tolist(),
    }
    result["kinematics_pass"] = bool(
        result["max_accel_mps2"] <= 65 and result["max_abs_yaw_rate_dps"] <= 55
        and result["max_abs_pitch_rate_dps"] <= 45 and result["max_abs_roll_deg"] <= 2.5
        and result["max_abs_roll_rate_dps"] <= 8 and flips <= 1 and seam_velocity_jump <= 0.5
        and seam[3] <= 1 and seam[4] <= 1 and not any(result["seam_max_abs_delta_vs_frozen"])
    )
    return result


def fcurves(id_block):
    animation = id_block.animation_data
    if animation is None or animation.action is None:
        return []
    return [curve for layer in animation.action.layers for strip in layer.strips
            if (bag := strip.channelbag(animation.action_slot)) is not None for curve in bag.fcurves]


def wheel_and_legacy_audit(scene, fleet, legacy):
    mesh_sets = [{o.data for o in truck.meshes} for truck in fleet]
    fleet_meshes = set.union(*mesh_sets)
    counts = [sum(len(poly.vertices) - 2 for mesh in meshes for poly in mesh.polygons)
              for meshes in (mesh_sets[0], fleet_meshes)]
    report = {
        "unique_mesh_datablocks": len(fleet_meshes), "unique_triangles": counts[1],
        "extra_unique_meshes": len(fleet_meshes) - len(mesh_sets[0]), "extra_unique_triangles": counts[1] - counts[0],
        "fleet_mesh_objects": sum(len(truck.meshes) for truck in fleet),
        "legacy_disabled_count": len(legacy), "legacy_disabled_names": sorted(o.name for o in legacy),
        "legacy_permanently_hidden": len(legacy) == 21 and all(
            o.hide_render and o.hide_viewport and not fcurves(o) for o in legacy
        ),
    }
    report["instancing_pass"] = (
        len(fleet_meshes) == 44 and counts[1] == 567094 and all(meshes == fleet_meshes for meshes in mesh_sets)
    )
    radii = TIRE_OUTER_RADIUS
    positions = [[] for _ in fleet]
    contact_checks = [[] for _ in fleet]
    for i in range(FRAMES + 1):
        scene.frame_set(i + 1)
        for j, truck in enumerate(fleet):
            matrix = truck.root.matrix_world
            positions[j].append((matrix.translation.copy(), -(matrix.to_3x3() @ Vector((0, 1, 0)))))
            if i in (10, 106, 216):
                patch_points = []
                for pivot in truck.pivots:
                    start = pivot.parent.matrix_world @ Vector((0, 0, -radii))
                    patch_points.append((pivot, pivot.matrix_world.inverted() @ start, start))
                contact_checks[j].append(patch_points)
            if i in (11, 107, 217):
                before = positions[j][-2][0]
                forward = positions[j][-1][1]
                ds = (matrix.translation - before).dot(forward.normalized())
                step_angle = ds / forward.length / radii
                ideal = ds - forward.length * radii * math.sin(step_angle)
                checks = contact_checks[j].pop()
                contact_checks[j].extend(
                    abs((pivot.matrix_world @ point - start).dot(forward.normalized()) - ideal)
                    for pivot, point, start in checks
                )
    report["tire_radius_local_m"] = radii
    report["trucks"] = {}
    for j, truck in enumerate(fleet):
        steps_local = np.array([
            (p1 - p0).dot(forward) / forward.length_squared
            for (p0, _), (p1, forward) in zip(positions[j], positions[j][1:])
        ])
        counts = []
        errors = []
        linear = True
        for pivot in truck.pivots:
            curve, = [c for c in fcurves(pivot) if c.data_path == "rotation_euler" and c.array_index == 0]
            keys = curve.keyframe_points
            counts.append(len(keys))
            linear &= all(key.interpolation == "LINEAR" and key.co.x == i for i, key in enumerate(keys, 1))
            errors.append(float(np.max(np.abs(np.diff([key.co.y for key in keys]) - steps_local / radii))))
        cycloid_err, angle_err = max(contact_checks[j]), max(errors)
        report["trucks"][truck.root.name] = {
            "wheel_count": len(truck.pivots), "key_count_per_wheel": sorted(set(counts)),
            "all_spin_keys_linear": linear, "total_arc_length_local_m": float(steps_local.sum()),
            "max_angle_error_rad": angle_err, "max_cycloid_forward_error_m": cycloid_err,
            "wheel_slip_pass": len(counts) == 12 and min(counts) == FRAMES + 1 and linear
            and angle_err <= 0.0001 and cycloid_err <= 0.002,
        }
    report["wheel_slip_pass"] = all(truck["wheel_slip_pass"] for truck in report["trucks"].values())
    return report


def hierarchy_bvh(objects, root_inverse, vertices):
    geometry, triangles = [], []
    offset = 0
    for obj in objects:
        points = transform(vertices[obj.data], root_inverse @ obj.matrix_world)
        mesh = obj.data
        mesh.calc_loop_triangles()
        indices = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", indices.ravel())
        geometry.append(points)
        triangles.append(indices + offset)
        offset += len(points)
    geometry = np.concatenate(geometry)
    return (BVHTree.FromPolygons(geometry.tolist(), np.concatenate(triangles).tolist(), all_triangles=True),
            Vector(geometry.min(axis=0)), Vector(geometry.max(axis=0)))


def sweep_shapes(fleet, vertices):
    hero = fleet[0]
    body = [o for o in hero.meshes if o.parent not in hero.pivots]
    rigid = hierarchy_bvh(body, hero.root.matrix_world.inverted(), vertices)
    wheel_shapes = {}
    result = []
    for truck in fleet:
        parts = [(truck.root, *rigid)]
        for obj in truck.meshes:
            if obj.parent in truck.pivots:
                if obj.data not in wheel_shapes:
                    wheel_shapes[obj.data] = hierarchy_bvh((obj,), obj.matrix_world.inverted(), vertices)
                parts.append((obj, *wheel_shapes[obj.data]))
        assert len(parts) == 13
        result.append(parts)
    return result


def ray_segment(tree, a, b, low, high):
    if any(min(x, y) > hi or max(x, y) < lo for x, y, lo, hi in zip(a, b, low, high)):
        return 0
    delta = b - a
    length = delta.length
    return int(length > 1e-10 and tree.ray_cast(a, delta / length, length)[0] is not None)


def near_plane_points(scene):
    camera = scene.camera
    end = camera.data.clip_start
    corners = [(p * (end / -p.z)) for p in camera.data.view_frame(scene=scene)]
    return [camera.matrix_world @ p for p in (Vector((0, 0, 0)), sum(corners, Vector()) / 4, *corners)]


def clearance_audit(scene, fleet, vertices):
    scene.frame_set(1)
    shapes = sweep_shapes(fleet, vertices)
    substeps = 4
    previous = {}
    results = {truck.root.name: {"min_center_world_m": math.inf, "min_near_plane_world_m": math.inf,
                                "subframe_ray_hits": 0, "near_clip_corner_hits": 0} for truck in fleet}
    near_pairs = [(0, j) for j in range(1, 6)] + [(2, 3), (3, 4), (4, 5), (5, 2), (2, 4), (3, 5)]
    for tick in range(FRAMES * substeps + 1):
        i, subframe = divmod(tick, substeps)
        scene.frame_set(i + 1, subframe=subframe / substeps)
        points = near_plane_points(scene)
        for truck, parts in zip(fleet, shapes):
            record = results[truck.root.name]
            scale = truck.root.matrix_world.to_scale().x
            for obj, tree, low, high in parts:
                inv = obj.matrix_world.inverted()
                local = [inv @ p for p in points]
                for index, p in enumerate(local):
                    field = "min_center_world_m" if index == 0 else "min_near_plane_world_m"
                    limit = record[field] / scale
                    if any(x < lo - limit or x > hi + limit for x, lo, hi in zip(p, low, high)):
                        continue
                    hit, _, _, distance = tree.find_nearest(p, limit)
                    if hit is not None and distance * scale < record[field]:
                        record[field] = float(distance) * scale
                        if index == 0:
                            record["closest_frame_i"] = tick / substeps
                            record["closest_part"] = obj.name
                for a, b in near_pairs:
                    record["near_clip_corner_hits"] += ray_segment(tree, local[a], local[b], low, high)
                if obj in previous:
                    record["subframe_ray_hits"] += sum(
                        ray_segment(tree, a, b, low, high) for a, b in zip(previous[obj], local)
                    )
                previous[obj] = local
        if tick and tick % (90 * substeps) == 0:
            print(f"[stage1-v2] BVH swept {i}/{FRAMES} frames", flush=True)
    hero = results[fleet[0].root.name]["min_center_world_m"]
    traffic = min(results[t.root.name]["min_center_world_m"] for t in fleet[1:])
    near = min(r["min_near_plane_world_m"] for r in results.values())
    rays = sum(r["subframe_ray_hits"] for r in results.values())
    corners = sum(r["near_clip_corner_hits"] for r in results.values())
    return {
        "frames_audited": FRAMES, "substeps_per_frame": substeps, "evaluated_poses": FRAMES * substeps + 1,
        "rigs": results, "min_clearance_hero_world_m": hero, "min_clearance_traffic_world_m": traffic,
        "min_near_plane_clearance_world_m": near, "subframe_ray_hits": rays, "near_clip_corner_hits": corners,
        "bvhtree_anti_clipping_pass": min(hero, traffic) >= 0.25 and near > 0 and rays == corners == 0,
    }


def truck_box(truck):
    inv = truck.root.matrix_world.inverted()
    points = np.array([inv @ obj.matrix_world @ Vector(p) for obj in truck.meshes for p in obj.bound_box])
    return points.min(axis=0), points.max(axis=0)


def road_audit(scene, fleet, config):
    scene.frame_set(1)
    reference = fleet[0].root.matrix_world
    lateral = (reference.to_3x3() @ Vector((1, 0, 0))).normalized()
    along = (reference.to_3x3() @ Vector((0, 1, 0))).normalized()
    bounds = [truck_box(truck) for truck in fleet]
    terrain = next(o for o in scene.objects if o.name == "STATIC__haul__terrain")
    tree = BVHTree.FromObject(terrain, bpy.context.evaluated_depsgraph_get())
    inv_terrain = terrain.matrix_world.inverted()
    down = (inv_terrain.to_3x3() @ Vector((0, 0, -1))).normalized()
    records = {truck.root.name: {"road_rays": 0, "road_misses": 0, "out_of_tolerance": 0,
                               "max_ground_height_error_m": 0.0} for truck in fleet[1:]}
    pair_gaps = {f"{a.root.name} / {b.root.name}": math.inf for a, b in combinations(fleet, 2)}
    min_hero_gap = math.inf
    ref_offsets = {}
    for i in range(FRAMES + 1):
        scene.frame_set(i + 1)
        road_boxes = []
        for truck, (low, high) in zip(fleet, bounds):
            corners = [truck.root.matrix_world @ Vector(p) for p in product(*zip(low, high))]
            xy = np.array([(p.dot(lateral), p.dot(along)) for p in corners])
            road_boxes.append((xy.min(axis=0), xy.max(axis=0)))
        for (a, a_box), (b, b_box) in combinations(zip(fleet, road_boxes), 2):
            a_min, a_max = a_box
            b_min, b_max = b_box
            separation = float(np.max(np.maximum(a_min - b_max, b_min - a_max)))
            pair_key = f"{a.root.name} / {b.root.name}"
            pair_gaps[pair_key] = min(pair_gaps[pair_key], separation)
            if a == fleet[0]:
                min_hero_gap = min(min_hero_gap, separation)
        for truck, spec in zip(fleet[1:], config["traffic"]):
            record = records[truck.root.name]
            if i == spec["reference_frame_i"]:
                offset = fleet[0].root.matrix_world.inverted() @ truck.root.matrix_world.translation
                ref_offsets[truck.root.name] = list(offset)
            for pivot in truck.pivots:
                patch = pivot.parent.matrix_world @ Vector((0, 0, -TIRE_OUTER_RADIUS))
                start = inv_terrain @ (patch + Vector((0, 0, 2)))
                hit, _, _, _ = tree.ray_cast(start, down, 4)
                record["road_rays"] += 1
                if hit is None:
                    record["road_misses"] += 1
                else:
                    error = abs((terrain.matrix_world @ hit).z - patch.z)
                    record["max_ground_height_error_m"] = max(record["max_ground_height_error_m"], error)
                    record["out_of_tolerance"] += int(error > 0.04)
    return {
        "sampled_reference_offsets_hero_local_m": ref_offsets,
        "distant_left_position_is_ahead_in_minus_y": ref_offsets[fleet[1].root.name][1] < 0,
        "min_hero_traffic_box_separation_m": min_hero_gap,
        "pair_min_box_separation_m": pair_gaps, "collision_free": min(pair_gaps.values()) > 0,
        "contact_by_traffic_unit": records,
        "ground_contact_pass": all(x["road_misses"] == x["out_of_tolerance"] == 0 for x in records.values()),
    }


def inside_frustum(candidate, projection, camera, u_low=0.0, u_high=1.0):
    eye, focal, center = projection
    p = transform(candidate, eye)
    d = -p[:, 2]
    u = p[:, 0] * focal[0] + center[0] * d
    v = p[:, 1] * focal[1] + center[1] * d
    return bool(np.any(d >= camera.data.clip_start)
                and np.any(u >= u_low * d) and np.any(u <= u_high * d)
                and np.any(v >= 0) and np.any(v <= d))


def traffic_frustum_audit(scene, traffic):
    scene.frame_set(1)
    boxes = [np.array(list(product(*zip(low - 0.03, high + 0.03)))) for low, high in map(truck_box, traffic)]
    right_side_candidates, foreground_exit_candidates = [], []
    for i in (*range(70), *range(216, FRAMES)):
        scene.frame_set(i + 1)
        projection = image_projection(scene)
        for j, (truck, box) in enumerate(zip(traffic, boxes)):
            corners = transform(box, truck.root.matrix_world)
            if i < 70 and inside_frustum(corners, projection, scene.camera, u_low=0.5):
                right_side_candidates.append([i, truck.root.name])
            if i >= 216 and j == 1 and inside_frustum(corners, projection, scene.camera):
                foreground_exit_candidates.append(i)
    return {"early_right_half_frame_range": [0, 70], "right_side_candidates": right_side_candidates,
            "foreground_candidates_at_or_after_3p60s": foreground_exit_candidates}


def static_wipe_audit(scene):
    close_static = Counter()
    count = 0
    camera = scene.camera
    for i in range(165, 196):
        scene.frame_set(i + 1)
        _, focal, center = image_projection(scene)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        origin = camera.matrix_world.translation
        rotation = camera.matrix_world.to_3x3()
        for u, v in product(np.linspace(0.05, 0.95, 11), np.linspace(0.06, 0.94, 7)):
            x, y = (np.array((u, v)) - center) / focal
            direction = (rotation @ Vector((x, y, -1))).normalized()
            _, _, _, _, obj, _ = scene.ray_cast(depsgraph, origin, direction, distance=6.0)
            count += 1
            if obj is not None and obj.name.startswith("STATIC__") and not obj.name.startswith(
                ("STATIC__haul__terrain", "STATIC__haul__world_geometry", "STATIC__haul__Gravel")
            ):
                close_static[obj.name] += 1
    return {"frames": [165, 196], "rays": count, "ray_length_world_m": 6.0,
            "close_non_ground_static_hits": dict(close_static), "no_close_static_blocker": not close_static}


@contextmanager
def preserved_mesh_display(scene):
    saved = {obj: (tuple(obj.color), obj.hide_render) for obj in scene.objects if obj.type == "MESH"}
    try:
        yield saved
    finally:
        v1.restore_scene_object_colors(saved)


def workbench_png(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def png_array(path):
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        pixels = np.empty(AUDIT_WIDTH * AUDIT_HEIGHT * 4, dtype=np.float32)
        img.pixels.foreach_get(pixels)
        return pixels.reshape((AUDIT_HEIGHT, AUDIT_WIDTH, 4))[::-1]
    finally:
        bpy.data.images.remove(img)


def pixel_bounds(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        return {"pixels": 0}
    return {"pixels": int(len(x)), "u_left": (float(x.min()) + 0.5) / AUDIT_WIDTH,
            "u_right": (float(x.max()) + 0.5) / AUDIT_WIDTH,
            "v_top": (float(y.min()) + 0.5) / AUDIT_HEIGHT,
            "v_bottom": (float(y.max()) + 0.5) / AUDIT_HEIGHT,
            "u_centroid": (float(x.mean()) + 0.5) / AUDIT_WIDTH,
            "v_centroid": (float(y.mean()) + 0.5) / AUDIT_HEIGHT}


def color_mask(pixels, color):
    return (pixels[:, :, 3] >= 0.94) & np.all(np.abs(pixels[:, :, :3] - color) <= 0.08, axis=2)


def hero_mask_audit(scene, hero, vertices, out):
    result = {}
    v1.configure_workbench_for_overlay(scene, AUDIT_WIDTH, AUDIT_HEIGHT)
    with preserved_mesh_display(scene) as saved:
        for obj in saved.keys() - set(hero.meshes):
            obj.hide_render = True
        for label, ref_t, i in v1.ANCHOR_SPECS:
            scene.frame_set(i + 1)
            metric = measure_hero(scene, hero, image_projection(scene), vertices)
            path = out / f"hero_{label}.png"
            workbench_png(scene, path)
            mask = pixel_bounds(png_array(path)[:, :, 3] >= 0.5)
            error = {key: abs(mask[key] - min(1.0, max(0.0, metric[key]))) * extent
                     for key, extent in (("u_left", AUDIT_WIDTH), ("u_right", AUDIT_WIDTH),
                                         ("v_top", AUDIT_HEIGHT), ("v_bottom", AUDIT_HEIGHT))}
            result[label] = {**metric, "t": ref_t, "project_i": i, "blender_frame": i + 1,
                             "rendered_hero_mask": mask, "mask_projection_error_px": error,
                             "mask_cross_check_pass": max(error.values()) <= 2.5}
    return result


def framing_pass(data):
    start, left, close, late = (data[k] for k in ("0p00s", "0p88s", "1p76s", "4p73s"))
    return (
        0.25 <= start["u_left"] <= 0.34 and 0.92 <= start["u_right"] <= 1.05
        and 0.74 <= start["v_bottom"] <= 0.83 and start["v_top"] < 0
        and 0.32 <= left["u_left"] <= 0.40 and left["u_right"] >= 0.96 and left["delta_v_wheels"] >= 0.06
        and 0.20 <= close["u_left"] <= 0.30 and close["delta_v_wheels"] >= 0.08
        and 0.38 <= late["v_center_topdown"] <= 0.48
        and all(x["mask_cross_check_pass"] for x in data.values())
    )


def render_fleet_ids(scene, fleet, i, path, isolate=None):
    target, relative_colors = fleet[-1], {}
    if i == 299:
        relative_colors = {target.cab: PART_COLORS["cab"], target.bed: PART_COLORS["bed"]}
    palette = {obj: color for truck, color in zip(fleet, (HERO_COLOR, *TRAFFIC_COLORS)) for obj in truck.meshes}
    palette.update(relative_colors)
    scene.frame_set(i + 1)
    v1.configure_workbench_for_overlay(scene, AUDIT_WIDTH, AUDIT_HEIGHT)
    shading = scene.display.shading
    shading.light = "FLAT"
    shading.show_cavity = shading.show_object_outline = False
    with preserved_mesh_display(scene) as saved:
        for obj in saved:
            obj.color = (*palette.get(obj, (0.0, 0.0, 0.0)), 1.0)
            if isolate is not None and obj not in isolate:
                obj.hide_render = True
        workbench_png(scene, path)
    pixels = png_array(path)
    masks = {truck.root.name: color_mask(pixels, color)
             for truck, color in zip(fleet, (HERO_COLOR, *TRAFFIC_COLORS))}
    if relative_colors:
        for part, color in PART_COLORS.items():
            masks[part] = color_mask(pixels, color)
            masks[target.root.name] |= masks[part]
    return masks


def traffic_visibility_audit(scene, fleet, vertices, out):
    hero, distant, foreground, oncoming1, oncoming2 = (truck.root.name for truck in fleet)
    frame_indices = (0, 53, 69, 164, 165, 170, 174, 177, 180, 183, 186, 190, 195, 210, 216, 232, 299)
    report = {}
    for i in frame_indices:
        masks = render_fleet_ids(scene, fleet, i, out / f"fleet_f{i + 1:05d}.png")
        entry = {name: pixel_bounds(mask) for name, mask in masks.items()}
        entry["visible_traffic_count"] = sum(entry[t.root.name]["pixels"] > 0 for t in fleet[1:])
        if i in (232, 299):
            truck = fleet[3 if i == 232 else 4]
            alone = render_fleet_ids(scene, fleet, i, out / f"isolated_f{i + 1:05d}.png", set(truck.meshes))
            covered = alone[truck.root.name] & masks[hero]
            entry["oncoming_pixels_occluded_by_hero"] = int(covered.sum())
            if i == 232:
                # The reference red box includes the bed lip visible above the junction.
                left, right = round(0.38 * AUDIT_WIDTH), round(0.65 * AUDIT_WIDTH)
                visible = masks[oncoming1][:, left:right]
                entry["junction_band_visible_pixels"] = int(visible.sum())
                entry["junction_band_visible_fraction"] = int(visible.sum()) / max(entry[oncoming1]["pixels"], 1)
            else:
                hero_bed = projected_bounds(project_vertices((fleet[0].bed,), image_projection(scene), vertices))
                edge = round(hero_bed["u_left"] * AUDIT_WIDTH)
                entry["hero_dump_bed"] = hero_bed
                entry["cab_pixels_left_of_hero_bed"] = int(masks["cab"][:, :edge].sum())
                entry["bed_pixels_occluded_by_hero"] = int((alone["bed"] & masks[hero]).sum())
        report[str(i + 1)] = entry
    left = report["54"][distant]
    first, second = report["233"], report["300"]
    wipe = {str(i + 1): report[str(i + 1)][foreground]["pixels"] / (AUDIT_WIDTH * AUDIT_HEIGHT)
            for i in frame_indices if 165 <= i <= 195}
    return {
        "render_id_pixels": report, "foreground_screen_fraction_at_samples": wipe,
        "right_edge_clear_at_f1": all(report["1"][key].get("u_right", 0) < 0.5
                                      for key in (distant, foreground, oncoming1, oncoming2)),
        "distant_left_pass": 0.12 <= left.get("u_centroid", -1) <= 0.28
        and left.get("u_right", 1) < 0.32 and left["pixels"] >= 500,
        "foreground_pass": max(wipe[str(i + 1)] for i in (177, 180, 183)) >= 0.8
        and report["217"][foreground]["pixels"] == 0,
        "f233_single_oncoming_at_junction_pass": first["visible_traffic_count"] == 1
        and first["junction_band_visible_pixels"] >= 500 and first["junction_band_visible_fraction"] >= 0.5
        and first["oncoming_pixels_occluded_by_hero"] > 0,
        "f300_single_oncoming_behind_bed_pass": second["visible_traffic_count"] == 1
        and second[oncoming2]["pixels"] >= 500 and second["cab_pixels_left_of_hero_bed"] >= 50
        and second["bed_pixels_occluded_by_hero"] >= 50,
    }


def sharp_edges(mesh):
    attribute = mesh.attributes.get("sharp_edge")
    if attribute is None:
        return np.empty((0, 2), dtype=np.int32)
    sharp = np.empty(len(mesh.edges), dtype=np.bool_)
    attribute.data.foreach_get("value", sharp)
    edges = np.empty((len(mesh.edges), 2), dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges.ravel())
    return edges[sharp]


def render_visible_wires(scene, fleet, vertices, edges, path):
    """Rasterize visible mesh feature edges without modifying any fleet meshes."""
    camera = scene.camera
    eye, focal, center = image_projection(scene)
    origin = camera.matrix_world.translation
    depsgraph = bpy.context.evaluated_depsgraph_get()
    dimensions = np.array((AUDIT_WIDTH, AUDIT_HEIGHT))
    pixels = np.zeros((AUDIT_HEIGHT, AUDIT_WIDTH, 4), dtype=np.float32)
    for truck in fleet:
        for obj in truck.meshes:
            if not len(edges[obj.data]):
                continue
            world = transform(vertices[obj.data], obj.matrix_world)
            camera_points = transform(world, eye)
            pair = edges[obj.data]
            pair = pair[np.all(camera_points[pair, 2] < -camera.data.clip_start, axis=1)]
            endpoints = camera_points[pair]
            uv = (endpoints[:, :, :2] * focal / -endpoints[:, :, 2, None] + center) * dimensions
            length = np.linalg.norm(uv[:, 1] - uv[:, 0], axis=1)
            visible = ((length >= 3.5) & np.all(uv.min(axis=1) <= dimensions, axis=1)
                       & np.all(uv.max(axis=1) >= 0, axis=1))
            for line, midpoint, size in zip(uv[visible], world[pair[visible]].mean(axis=1), length[visible]):
                direction = Vector(midpoint) - origin
                hit, *_ = scene.ray_cast(depsgraph, origin, direction.normalized(),
                                         distance=max(0.0, direction.length - 0.012))
                if hit:
                    continue
                samples = np.floor(np.linspace(*line, num=math.ceil(size * 1.5) + 1)).astype(int)
                samples = samples[np.all((samples >= 0) & (samples < dimensions), axis=1)]
                pixels[samples[:, 1], samples[:, 0]] = (0.35, 0.91, 1.0, 0.78)
    img = bpy.data.images.new(path.stem, width=AUDIT_WIDTH, height=AUDIT_HEIGHT, alpha=True)
    try:
        img.pixels.foreach_set(np.ascontiguousarray(pixels[::-1]).ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def style_fleet(scene, fleet, overlay):
    v1.style_scene_object_colors(scene, fleet[0].root, overlay)
    # Keep the signed-off part colors readable while distinguishing the cool distant
    # silhouette, the dark foreground pass, and the two slate-colored oncoming rigs.
    base_tints = ((0.12, 0.35, 0.65), (0.14, 0.17, 0.21), (0.30, 0.37, 0.43), (0.36, 0.41, 0.46))
    for truck, tint in zip(fleet[1:], base_tints):
        for original, obj in zip(fleet[0].meshes, truck.meshes):
            obj.hide_render = False
            original_rgb = np.asarray(original.color[:3])
            color = 0.37 * original_rgb + 0.63 * np.asarray(tint)
            obj.color = (*color, 1.0)


def render_overlays(scene, fleet, vertices, out):
    out.mkdir(exist_ok=True)
    v1.configure_workbench_for_overlay(scene, AUDIT_WIDTH, AUDIT_HEIGHT)
    edges = {mesh: sharp_edges(mesh) for mesh in vertices}
    with preserved_mesh_display(scene):
        style_fleet(scene, fleet, overlay=True)
        for label, _, i in v1.ANCHOR_SPECS:
            scene.frame_set(i + 1)
            workbench_png(scene, out / f"wb_{label}.png")
            render_visible_wires(scene, fleet, vertices, edges, out / f"wire_{label}.png")


def main():
    args = arguments()
    start = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    masks = out / "audit_masks"
    masks.mkdir(exist_ok=True)
    config = read_json(args.calib)
    timeline = read_json(args.bridge / "layout_timeline.json")
    approved = read_json(V1_DIR / "calibrated_camera_0_to_6s.json")
    stream = calibrated_stream(timeline, config, approved["calibration_config"])
    merge_i = round(config["camera"]["merge_sec"] * FPS)
    frozen = frozen_audit(timeline, stream, approved["frames"], merge_i)
    kinematics = kinematics_audit(stream, timeline, merge_i)

    scene, hero, traffic, legacy = build_scene(args.bridge, timeline, config, stream)
    fleet = [hero, *traffic]
    vertices = {mesh: mesh_vertices(mesh) for mesh in {o.data for o in hero.meshes}}
    build_time = time.perf_counter() - start
    print(f"[stage1-v2] built 5 rigs and keyframes in {build_time:.2f}s", flush=True)

    wheels = wheel_and_legacy_audit(scene, fleet, legacy)
    clearance = clearance_audit(scene, fleet, vertices)
    framing = hero_mask_audit(scene, hero, vertices, masks)
    frusta = traffic_frustum_audit(scene, traffic)
    road = road_audit(scene, fleet, config)
    static = static_wipe_audit(scene)
    visible = traffic_visibility_audit(scene, fleet, vertices, masks)
    traffic_pass = (
        wheels["instancing_pass"] and wheels["legacy_permanently_hidden"]
        and road["collision_free"] and road["ground_contact_pass"] and static["no_close_static_blocker"]
        and not frusta["right_side_candidates"] and not frusta["foreground_candidates_at_or_after_3p60s"]
        and all(visible[key] for key in (
            "right_edge_clear_at_f1", "distant_left_pass", "foreground_pass", "f233_single_oncoming_at_junction_pass",
            "f300_single_oncoming_behind_bed_pass",
        ))
    )
    gates = {
        "framing_gates_pass": framing_pass(framing), "traffic_gates_pass": traffic_pass,
        "wheel_slip_pass": wheels["wheel_slip_pass"], "zero_regression_pass": frozen["zero_regression_pass"],
        "kinematics_pass": kinematics["kinematics_pass"], "bvhtree_anti_clipping_pass": clearance["bvhtree_anti_clipping_pass"],
    }
    audit = {
        **gates, "all_gates_pass": all(gates.values()), "blender_version": bpy.app.version_string,
        "build_seconds": build_time, "audit_raster": [AUDIT_WIDTH, AUDIT_HEIGHT],
        "calibration_config": config, "anchor_framing": framing,
        "traffic_visibility": visible, "traffic_frustum": frusta, "traffic_ground_and_collision": road,
        "static_wipe_check": static, "wheel_and_instancing": wheels,
        "frozen_6_to_54p25s_zero_regression": frozen, "kinematics_0_to_6s": kinematics,
        "bvhtree_camera_sweep_0_to_6s": clearance,
    }
    write_json(out / "stage1_v2_audit_metrics.json", audit)
    print(f"[stage1-v2] {json.dumps(gates)}", flush=True)
    write_json(out / "calibrated_camera_v2_0_to_6s.json", {
        "source_bridge": args.bridge.name, "frame_range_exclusive": [0, FRAMES],
        "blender_frame_range_inclusive": [1, FRAMES], "fps": FPS,
        "t_merge_sec": config["camera"]["merge_sec"], "merge_frame_i": merge_i,
        "calibration_config": config["camera"], "frozen_comparison": frozen,
        "frames": [{"i": row["i"], "frame": row["frame"], "t": row["t"],
                    **{k: row["cameras"]["haul"][k] for k in CAM_FIELDS}} for row in stream[:FRAMES]],
    })
    if not audit["all_gates_pass"]:
        raise SystemExit("Stage 1 v2 gate failure. Inspect stage1_v2_audit_metrics.json")
    render_overlays(scene, fleet, vertices, out / "overlay_raw")
    if args.mode == "full":
        seq = out / "wb_seq_1k60"
        seq.mkdir(exist_ok=True)
        v1.configure_workbench_for_sequence(scene)
        style_fleet(scene, fleet, overlay=False)
        scene.frame_set(1)
        scene.render.filepath = "//wb_seq_1k60/f#####"
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "stage1_layout_v2_0_to_6s.blend"))
        render_start = time.perf_counter()
        bpy.ops.render.render(animation=True)
        rendered = sorted(p.name for p in seq.glob("f*.png"))
        expected = [f"f{i:05d}.png" for i in range(1, FRAMES + 1)]
        if rendered != expected:
            raise RuntimeError(f"Unexpected rendered frame sequence ({len(rendered)} frames) in {seq}")
        audit["workbench_sequence"] = {"raster": [1024, 400], "fps": FPS, "frame_count": len(rendered),
                                      "wall_time_seconds": time.perf_counter() - render_start}
        write_json(out / "stage1_v2_audit_metrics.json", audit)


if __name__ == "__main__":
    main()
