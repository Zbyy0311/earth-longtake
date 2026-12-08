"""Build and verify Milestone C Stage 1 Layout v3 (parallel-line tilt alignment + armored rear tailgate) in Blender 5.3."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    sys.path.insert(0, str(folder))

import build_stage1_layout as v1
import build_stage1_layout_v2 as v2
import import_layout_timeline as bridge_import
from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, TRACK_HALF_X, build_hero_haul_truck

FPS = v2.FPS
FRAMES = v2.FRAMES
AUDIT_WIDTH, AUDIT_HEIGHT = v2.AUDIT_WIDTH, v2.AUDIT_HEIGHT
V1_DIR = REPO / "output/blender/milestone-c-stage1-layout"
V2_DIR = REPO / "output/blender/milestone-c-stage1-layout-v2"
OUT_DIR = REPO / "output/blender/milestone-c-stage1-layout-v3"
BRIDGE_DIR = REPO / "output/bridge/v2-full-cam-r7"
CAM_FIELDS = v2.CAM_FIELDS
EXPECTED_UNIQUE_MESHES = 44
EXPECTED_UNIQUE_TRIS = 587886

# Exact Hero local baseline endpoints for parallel-line screen tilt audit
HERO_WHEEL_REAR_LOCAL = Vector((-TRACK_HALF_X, +10.45, 0.0))
HERO_WHEEL_FRONT_LOCAL = Vector((-TRACK_HALF_X, -11.15, 0.0))
HERO_BED_REAR_LOCAL = Vector((-4.52, +12.75, 8.15))
HERO_BED_FRONT_LOCAL = Vector((-4.52, +0.45, 8.15))
# Oncoming trucks face +Y (180 deg Z rotated relative to Hero), so their camera-facing (-X_hero) side is local +X!
ONCOMING_WHEEL_A_LOCAL = Vector((+TRACK_HALF_X, +10.45, 0.0))
ONCOMING_WHEEL_B_LOCAL = Vector((+TRACK_HALF_X, -11.15, 0.0))
ONCOMING_BED_A_LOCAL = Vector((+4.52, +12.75, 8.15))
ONCOMING_BED_B_LOCAL = Vector((+4.52, +0.45, 8.15))


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=Path, default=BRIDGE_DIR)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--calib", type=Path, default=SCRIPTS / "stage1_calib_v3.json")
    parser.add_argument("--mode", choices=("anchors", "full"), default="full")
    return parser.parse_args(argv)


def _c2_bell(u: float) -> float:
    if u <= 0.0 or u >= 1.0:
        return 0.0
    return (4.0 * u * (1.0 - u)) ** 3


def _eval_late_parallel(t: float, late_cfg: dict) -> tuple[float, float, float, float, float]:
    t0 = float(late_cfg["start_sec"])
    t1 = float(late_cfg["merge_sec"])
    if t <= t0 or t >= t1:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    u = (t - t0) / (t1 - t0)
    w = _c2_bell(u)

    def poly(coeffs):
        return w * sum(float(c) * (u ** k) for k, c in enumerate(coeffs))

    return (
        poly(late_cfg["dy_h_coeffs_ascending"]),
        poly(late_cfg["dz_h_coeffs_ascending"]),
        poly(late_cfg["dyaw_deg_coeffs_ascending"]),
        poly(late_cfg["dpitch_deg_coeffs_ascending"]),
        poly(late_cfg["droll_deg_coeffs_ascending"]),
    )


def calibrated_stream_v3(timeline: dict, config: dict, v1_config: dict) -> list[dict]:
    """Start from exact v2 stream, preserving [0.00, 3.55s] and [5.90, 54.25s] bit-for-bit,
    and apply the smooth C2 late_parallel_alignment strictly on (3.55s, 5.90s)."""
    stream = v2.calibrated_stream(timeline, config, v1_config)
    late_cfg = config["camera"]["late_parallel_alignment"]
    assert float(late_cfg["start_sec"]) >= 3.50
    assert float(late_cfg["merge_sec"]) <= float(config["camera"]["merge_sec"]) <= 5.90

    prev_q = None
    for row, src_row in zip(stream, timeline["frames"], strict=True):
        t = row["t"]
        dy_h, dz_h, dyaw, dpitch, droll = _eval_late_parallel(t, late_cfg)
        if dy_h != 0.0 or dz_h != 0.0 or dyaw != 0.0 or dpitch != 0.0 or droll != 0.0:
            cam = dict(row["cameras"]["haul"])
            m_hero = v2.local_matrix(src_row["subjects"]["haul__Hero"])
            cam["location"] = list(Vector(cam["location"]) + m_hero.to_3x3() @ Vector((0.0, dy_h, dz_h)))
            rot = Quaternion(cam["quaternion_wxyz"]).normalized()
            rot = Quaternion((0.0, 0.0, 1.0), math.radians(dyaw)) @ rot
            rot = rot @ Quaternion((1.0, 0.0, 0.0), math.radians(dpitch))
            rot = rot @ Quaternion((0.0, 0.0, 1.0), math.radians(droll))
            rot.normalize()
            if prev_q is not None and prev_q.dot(rot) < 0.0:
                rot = -rot
            cam["quaternion_wxyz"] = [float(rot.w), float(rot.x), float(rot.y), float(rot.z)]
            row["cameras"]["haul"] = {field: cam[field] for field in CAM_FIELDS}
            prev_q = rot
        elif "haul" in row["cameras"]:
            prev_q = Quaternion(row["cameras"]["haul"]["quaternion_wxyz"])
    return stream


def frozen_and_early_audit(timeline: dict, stream: list[dict], v2_camera_frames: list[dict], merge_i: int) -> dict:
    # 1. Strict 6.00-54.25s zero regression vs frozen bridge timeline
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
    exact_merge = all(stream[i]["cameras"] == timeline["frames"][i]["cameras"]
                      for i in range(merge_i, len(stream)))

    # 2. Strict 0.00-3.50s (i in [0, 211)) zero regression vs approved v2 camera
    early_end_i = 211  # i=210 => t=3.500s inclusive
    early_diff = max(
        float(np.max(np.abs(np.asarray(v2_camera_frames[i][key]) - np.asarray(stream[i]["cameras"]["haul"][key]))))
        for i in range(early_end_i) for key in CAM_FIELDS
    )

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
        "preserved_v2_early_frame_range": [0, early_end_i],
        "max_abs_approved_v2_early_0_to_3p50s_diff": early_diff,
        "zero_regression_pass": (
            len(stream) == 3255 and entries == 3064
            and not any(maxima.values()) and exact_merge and early_diff == 0.0
        ),
    }


def kinematics_audit_v3(stream: list[dict], timeline: dict, merge_i: int) -> dict:
    result = v2.kinematics_audit(stream, timeline, merge_i)
    # Also compute roll derivative oscillation check over [3.50s, 5.90s]
    vel = np.asarray(result["forward_first_difference_per_sec"], dtype=np.float64)
    roll_rate_late = vel[210:355, 5]
    nz = np.sign(roll_rate_late[np.abs(roll_rate_late) > 0.05])
    roll_deriv_flips = int(np.count_nonzero(np.diff(nz))) if len(nz) > 1 else 0
    result["roll_deriv_sign_flips_3p50_to_5p90s"] = roll_deriv_flips
    seam = result["seam_at_6p00s"]
    result["kinematics_pass"] = bool(
        result["max_accel_mps2"] <= 65.0
        and result["max_abs_yaw_rate_dps"] <= 55.0
        and result["max_abs_pitch_rate_dps"] <= 45.0
        and result["max_abs_roll_deg"] <= 6.0
        and result["max_abs_roll_rate_dps"] <= 12.0
        and roll_deriv_flips <= 1
        and result["yaw_sign_flips_0_to_3p6s"] <= 1
        and seam["vel_jump_mps"] <= 0.5
        and seam["yaw_rate_jump_dps"] <= 1.0
        and seam["pitch_rate_jump_dps"] <= 1.0
        and not any(result["seam_max_abs_delta_vs_frozen"])
    )
    return result


def wheel_and_legacy_audit_v3(scene, fleet, legacy) -> dict:
    report = v2.wheel_and_legacy_audit(scene, fleet, legacy)
    mesh_sets = [{o.data for o in truck.meshes} for truck in fleet]
    fleet_meshes = set.union(*mesh_sets)
    report["expected_unique_mesh_datablocks"] = EXPECTED_UNIQUE_MESHES
    report["expected_unique_triangles"] = EXPECTED_UNIQUE_TRIS
    report["instancing_pass"] = bool(
        len(fleet_meshes) == EXPECTED_UNIQUE_MESHES
        and report["unique_triangles"] == EXPECTED_UNIQUE_TRIS
        and report["extra_unique_meshes"] == 0
        and report["extra_unique_triangles"] == 0
        and all(meshes == fleet_meshes for meshes in mesh_sets)
    )
    return report


def _project_point_px(world_pt: Vector, projection) -> tuple[float, float]:
    world_to_eye, focal, center = projection
    eye = world_to_eye @ world_pt
    assert eye.z < 0.0, f"Point behind camera: {world_pt}"
    u = float(eye.x * focal[0] / -eye.z + center[0])
    v = float(eye.y * focal[1] / -eye.z + center[1])
    return u * AUDIT_WIDTH, v * AUDIT_HEIGHT


def _line_angle_deg(p0: tuple[float, float], p1: tuple[float, float]) -> float:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    if dx < 0.0:
        dx, dy = -dx, -dy
    return math.degrees(math.atan2(dy, dx))


def parallel_tilt_audit(scene, fleet: list[v2.Truck], config: dict) -> dict:
    """Measure 920x360 projected wheel-bottom, dump-bed, and oncoming truck baseline angles."""
    hero = fleet[0]
    oncoming_by_label = {"3p87s": fleet[3], "4p98s": fleet[4]}
    targets = config["parallel_tilt_targets_deg"]
    v1.configure_workbench_for_overlay(scene, AUDIT_WIDTH, AUDIT_HEIGHT)

    frames_report = {}
    all_pass = True
    max_abs_delta = 0.0
    for label, spec in targets.items():
        i = int(spec["project_i"])
        f = int(spec["blender_frame"])
        a_ref = float(spec["ref_angle_deg"])
        scene.frame_set(f)
        proj = v2.image_projection(scene)
        m_hero = hero.root.matrix_world

        w0 = _project_point_px(m_hero @ HERO_WHEEL_REAR_LOCAL, proj)
        w1 = _project_point_px(m_hero @ HERO_WHEEL_FRONT_LOCAL, proj)
        b0 = _project_point_px(m_hero @ HERO_BED_REAR_LOCAL, proj)
        b1 = _project_point_px(m_hero @ HERO_BED_FRONT_LOCAL, proj)

        a_wheel = _line_angle_deg(w0, w1)
        a_bed = _line_angle_deg(b0, b1)
        delta_ref = a_wheel - a_ref
        max_abs_delta = max(max_abs_delta, abs(delta_ref))
        frame_pass = abs(delta_ref) <= 1.5
        if label in ("4p73s", "4p98s"):
            frame_pass = frame_pass and (abs(a_wheel) <= 1.5)

        entry = {
            "project_i": i,
            "blender_frame": f,
            "t_sec": round(i / FPS, 6),
            "alpha_ref_deg": a_ref,
            "ref_line_y_px": spec["ref_line_y_px"],
            "alpha_wheel_deg": round(a_wheel, 4),
            "alpha_bed_deg": round(a_bed, 4),
            "delta_wheel_vs_ref_deg": round(delta_ref, 4),
            "wheel_line_px": [[round(w0[0], 2), round(w0[1], 2)], [round(w1[0], 2), round(w1[1], 2)]],
            "bed_line_px": [[round(b0[0], 2), round(b0[1], 2)], [round(b1[0], 2), round(b1[1], 2)]],
        }

        if label in oncoming_by_label:
            onc = oncoming_by_label[label]
            m_onc = onc.root.matrix_world
            ow0 = _project_point_px(m_onc @ ONCOMING_WHEEL_A_LOCAL, proj)
            ow1 = _project_point_px(m_onc @ ONCOMING_WHEEL_B_LOCAL, proj)
            ob0 = _project_point_px(m_onc @ ONCOMING_BED_A_LOCAL, proj)
            ob1 = _project_point_px(m_onc @ ONCOMING_BED_B_LOCAL, proj)
            a_onc_w = _line_angle_deg(ow0, ow1)
            a_onc_b = _line_angle_deg(ob0, ob1)
            parallel_diff = abs(a_onc_w - a_wheel)
            entry["oncoming_truck"] = onc.root.name
            entry["alpha_oncoming_wheel_deg"] = round(a_onc_w, 4)
            entry["alpha_oncoming_bed_deg"] = round(a_onc_b, 4)
            entry["oncoming_vs_hero_diff_deg"] = round(parallel_diff, 4)
            entry["oncoming_wheel_line_px"] = [[round(ow0[0], 2), round(ow0[1], 2)], [round(ow1[0], 2), round(ow1[1], 2)]]
            entry["oncoming_bed_line_px"] = [[round(ob0[0], 2), round(ob0[1], 2)], [round(ob1[0], 2), round(ob1[1], 2)]]
            frame_pass = frame_pass and (parallel_diff <= 1.5)

        entry["frame_tilt_pass"] = bool(frame_pass)
        all_pass = all_pass and frame_pass
        frames_report[label] = entry

    return {
        "angle_convention": "degrees in 920x360 image raster (+ = downward-right, 0 = strictly horizontal)",
        "tolerance_deg": 1.5,
        "max_abs_delta_vs_ref_deg": round(max_abs_delta, 4),
        "frames": frames_report,
        "parallel_tilt_gates_pass": bool(all_pass),
    }


def main():
    args = arguments()
    start = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    masks = out / "audit_masks"
    masks.mkdir(exist_ok=True)

    config = v2.read_json(args.calib)
    timeline = v2.read_json(args.bridge / "layout_timeline.json")
    v1_approved = v2.read_json(V1_DIR / "calibrated_camera_0_to_6s.json")
    v2_approved = v2.read_json(V2_DIR / "calibrated_camera_v2_0_to_6s.json")

    stream = calibrated_stream_v3(timeline, config, v1_approved["calibration_config"])
    merge_i = round(config["camera"]["merge_sec"] * FPS)
    frozen = frozen_and_early_audit(timeline, stream, v2_approved["frames"], merge_i)
    kinematics = kinematics_audit_v3(stream, timeline, merge_i)

    scene, hero, traffic, legacy = v2.build_scene(args.bridge, timeline, config, stream)
    scene.name = "Scene_Haul_Stage1_Layout_v3"
    fleet = [hero, *traffic]
    vertices = {mesh: v2.mesh_vertices(mesh) for mesh in {o.data for o in hero.meshes}}
    build_time = time.perf_counter() - start
    print(f"[stage1-v3] built 5 rigs (with armored tailgate) & keyframes in {build_time:.2f}s", flush=True)

    wheels = wheel_and_legacy_audit_v3(scene, fleet, legacy)
    clearance = v2.clearance_audit(scene, fleet, vertices)
    framing = v2.hero_mask_audit(scene, hero, vertices, masks)
    tilt = parallel_tilt_audit(scene, fleet, config)
    frusta = v2.traffic_frustum_audit(scene, traffic)
    road = v2.road_audit(scene, fleet, config)
    static = v2.static_wipe_audit(scene)
    visible = v2.traffic_visibility_audit(scene, fleet, vertices, masks)

    traffic_pass = (
        wheels["instancing_pass"] and wheels["legacy_permanently_hidden"]
        and road["collision_free"] and road["ground_contact_pass"] and static["no_close_static_blocker"]
        and not frusta["right_side_candidates"] and not frusta["foreground_candidates_at_or_after_3p60s"]
        and all(visible[key] for key in (
            "right_edge_clear_at_f1", "distant_left_pass", "foreground_pass",
            "f233_single_oncoming_at_junction_pass", "f300_single_oncoming_behind_bed_pass",
        ))
    )
    gates = {
        "framing_gates_pass": v2.framing_pass(framing),
        "parallel_tilt_gates_pass": tilt["parallel_tilt_gates_pass"],
        "traffic_gates_pass": traffic_pass,
        "wheel_slip_pass": wheels["wheel_slip_pass"],
        "zero_regression_pass": frozen["zero_regression_pass"],
        "kinematics_pass": kinematics["kinematics_pass"],
        "bvhtree_anti_clipping_pass": clearance["bvhtree_anti_clipping_pass"],
    }
    audit = {
        **gates,
        "all_gates_pass": all(gates.values()),
        "blender_version": bpy.app.version_string,
        "build_seconds": build_time,
        "audit_raster": [AUDIT_WIDTH, AUDIT_HEIGHT],
        "calibration_config": config,
        "anchor_framing": framing,
        "parallel_tilt_5frame": tilt,
        "traffic_visibility": visible,
        "traffic_frustum": frusta,
        "traffic_ground_and_collision": road,
        "static_wipe_check": static,
        "wheel_and_instancing": wheels,
        "frozen_6_to_54p25s_zero_regression": frozen,
        "kinematics_0_to_6s": kinematics,
        "bvhtree_camera_sweep_0_to_6s": clearance,
    }
    v2.write_json(out / "stage1_v3_audit_metrics.json", audit)
    print(f"[stage1-v3] GATES: {json.dumps(gates)}", flush=True)
    for lbl, e in tilt["frames"].items():
        onc_txt = f" | a_onc={e['alpha_oncoming_wheel_deg']:+.2f} (diff={e['oncoming_vs_hero_diff_deg']:.2f})" if "alpha_oncoming_wheel_deg" in e else ""
        print(
            f"[stage1-v3] TILT {lbl} f{e['blender_frame']}: "
            f"a_ref={e['alpha_ref_deg']:+.2f} a_whl={e['alpha_wheel_deg']:+.2f} "
            f"a_bed={e['alpha_bed_deg']:+.2f} d={e['delta_wheel_vs_ref_deg']:+.2f}{onc_txt} pass={e['frame_tilt_pass']}",
            flush=True,
        )

    v2.write_json(out / "calibrated_camera_v3_0_to_6s.json", {
        "source_bridge": args.bridge.name,
        "frame_range_exclusive": [0, FRAMES],
        "blender_frame_range_inclusive": [1, FRAMES],
        "fps": FPS,
        "t_merge_sec": config["camera"]["merge_sec"],
        "merge_frame_i": merge_i,
        "calibration_config": config["camera"],
        "frozen_comparison": frozen,
        "frames": [
            {"i": row["i"], "frame": row["frame"], "t": row["t"],
             **{k: row["cameras"]["haul"][k] for k in CAM_FIELDS}}
            for row in stream[:FRAMES]
        ],
    })
    if not audit["all_gates_pass"]:
        raise SystemExit("Stage 1 v3 gate failure. Inspect stage1_v3_audit_metrics.json")

    v2.render_overlays(scene, fleet, vertices, out / "overlay_raw")
    if args.mode == "full":
        seq = out / "wb_seq_1k60"
        seq.mkdir(exist_ok=True)
        v1.configure_workbench_for_sequence(scene)
        v2.style_fleet(scene, fleet, overlay=False)
        scene.frame_set(1)
        scene.render.filepath = "//wb_seq_1k60/f#####"
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "stage1_layout_v3_0_to_6s.blend"))
        render_start = time.perf_counter()
        bpy.ops.render.render(animation=True)
        rendered = sorted(p.name for p in seq.glob("f*.png"))
        expected = [f"f{i:05d}.png" for i in range(1, FRAMES + 1)]
        if rendered != expected:
            raise RuntimeError(f"Unexpected rendered frame sequence ({len(rendered)} frames) in {seq}")
        audit["workbench_sequence"] = {
            "raster": [1024, 400], "fps": FPS, "frame_count": len(rendered),
            "wall_time_seconds": time.perf_counter() - render_start,
        }
        v2.write_json(out / "stage1_v3_audit_metrics.json", audit)
        print(f"[stage1-v3] Rendered 360 1K60 Workbench frames in {audit['workbench_sequence']['wall_time_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
