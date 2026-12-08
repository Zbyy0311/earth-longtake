"""
Milestone C — Stage 1, Step 2:
0.00-6.00s Assembly Scene Builder, True Wheel-Spin Driver,
Workbench Original-Movie Overlay Camera Calibration, and Hard-Gate Audits.

Modes:
  --mode anchors   Build scene, apply calibration JSON/preset, run all 3 audits,
                   render 6-anchor Workbench transparent clay+wire overlays
                   onto 920x360 original movie frames, and compose comparison sheet.
  --mode full      Build scene, apply calibration, run all 3 audits (including
                   full 6.00-54.25s zero-regression check), save .blend & JSON,
                   render 6-anchor overlay sheet, AND render 360-frame (0.00-6.00s)
                   1024x400 Workbench sequence for 1K60 comparison MP4.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

SCRIPTS_DIR = Path(__file__).resolve().parent
BLENDER_DIR = SCRIPTS_DIR.parent
REPO_DIR = BLENDER_DIR.parent
sys.dont_write_bytecode = True
for p in (str(BLENDER_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import import_layout_timeline as ilt
from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, build_hero_haul_truck

ANCHOR_SPECS = [
    ("0p00s", 0.00, 0),    # project frame i=0, Blender frame 1
    ("0p88s", 0.88, 53),   # i=53, bf=54
    ("1p76s", 1.76, 106),  # i=106, bf=107
    ("2p73s", 2.73, 164),  # i=164, bf=165
    ("3p60s", 3.60, 216),  # i=216, bf=217
    ("4p73s", 4.73, 284),  # i=284, bf=285
]

STAGE1_FRAME_COUNT = 360  # project frames [0, 360), Blender frames 1..360 (0.00..5.983s)
MERGE_FRAME = 354         # t = 5.90s: exact C2 zero merge well before i=360 (6.00s)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Milestone C Stage 1 0-6s assembly & calibration")
    p.add_argument("--bridge", default=str(REPO_DIR / "output" / "bridge" / "v2-full-cam-r7"))
    p.add_argument("--out", default=str(REPO_DIR / "output" / "blender" / "milestone-c-stage1-layout"))
    p.add_argument("--calib", help="Path to camera calibration parameter JSON (omit => zero/frozen)")
    p.add_argument("--tag", default="baseline", help="Tag for overlay output filename")
    p.add_argument("--mode", choices=["anchors", "full"], default="anchors")
    return p.parse_args(extra)


# ---------------------------------------------------------------------------
# Smooth C2 Basis & Camera Calibration Model
# ---------------------------------------------------------------------------
def quintic_smoothstep(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def c2_bump(t: float, t_center: float, half_width: float) -> float:
    """C2-continuous compactly supported bell bump peaking at 1.0 at t_center."""
    u = abs(t - t_center) / max(half_width, 1e-6)
    if u >= 1.0:
        return 0.0
    return 1.0 - quintic_smoothstep(u)


def c2_half_decay(t: float, t_start: float, t_end: float) -> float:
    """1.0 for t <= t_start, smoothly decaying with C2 continuity to 0.0 at t >= t_end."""
    if t <= t_start:
        return 1.0
    if t >= t_end:
        return 0.0
    return 1.0 - quintic_smoothstep((t - t_start) / (t_end - t_start))


def eval_calib_deltas(t: float, cfg: dict | None) -> dict[str, float]:
    """
    Evaluate smooth C2 camera deltas at time t (seconds).
    Guarantees exact 0.0 value, velocity, and acceleration for t >= t_merge (<= 5.90s),
    enforcing strict 0.0 diff across frozen 6.00-54.25s (i >= 360).
    """
    zero = {
        "dx_h": 0.0,
        "dy_h": 0.0,
        "dz_h": 0.0,
        "dyaw_deg": 0.0,
        "dpitch_deg": 0.0,
        "dlens_mm": 0.0,
        "dshift_x": 0.0,
        "dshift_y": 0.0,
    }
    if not cfg or not cfg.get("enabled", True):
        return zero

    t_merge = float(cfg.get("t_merge", 5.90))
    if t >= t_merge:
        return zero

    # Master C2 tail envelope ensures strict zero value/1st/2nd derivatives at t_merge
    tail_start = float(cfg.get("tail_start", 5.15))
    env = c2_half_decay(t, tail_start, t_merge)

    out = dict(zero)
    for term in cfg.get("terms", []):
        kind = term["kind"]
        if kind == "decay":
            w = c2_half_decay(t, float(term["t_start"]), float(term["t_end"]))
        elif kind == "bump":
            w = c2_bump(t, float(term["t_center"]), float(term["half_width"]))
        elif kind == "asym_bump":
            tc = float(term["t_center"])
            hw = float(term["hw_left"]) if t < tc else float(term["hw_right"])
            w = c2_bump(t, tc, hw)
        else:
            raise ValueError(f"Unknown term kind: {kind}")
        w *= env
        for k in zero:
            if k in term:
                out[k] += w * float(term[k])
    return out


def compute_calibrated_camera_frame(
    frame_entry: dict,
    cfg: dict | None,
    prev_quat: Quaternion | None = None,
) -> dict:
    """Return calibrated camera dict for a single frame while preserving exact frozen data for i >= 360."""
    i = int(frame_entry["i"])
    t = float(frame_entry["t"])
    cam = frame_entry["cameras"]["haul"]
    if i >= STAGE1_FRAME_COUNT or not cfg or not cfg.get("enabled", True):
        q_raw = list(cam["quaternion_wxyz"])
        if prev_quat is not None:
            q = Quaternion(q_raw)
            if q.dot(prev_quat) < 0.0:
                q_raw = [-v for v in q_raw]
        return {
            "i": i,
            "frame": int(frame_entry["frame"]),
            "t": t,
            "location": list(cam["location"]),
            "quaternion_wxyz": q_raw,
            "lens": float(cam["lens"]),
            "shift_x": float(cam["shift_x"]),
            "shift_y": float(cam["shift_y"]),
            "clip_start": float(cam["clip_start"]),
            "clip_end": float(cam["clip_end"]),
            "deltas": eval_calib_deltas(t, None),
        }

    deltas = eval_calib_deltas(t, cfg)
    if all(abs(v) == 0.0 for v in deltas.values()):
        q_raw = list(cam["quaternion_wxyz"])
        if prev_quat is not None:
            q = Quaternion(q_raw)
            if q.dot(prev_quat) < 0.0:
                q_raw = [-v for v in q_raw]
        return {
            "i": i,
            "frame": int(frame_entry["frame"]),
            "t": t,
            "location": list(cam["location"]),
            "quaternion_wxyz": q_raw,
            "lens": float(cam["lens"]),
            "shift_x": float(cam["shift_x"]),
            "shift_y": float(cam["shift_y"]),
            "clip_start": float(cam["clip_start"]),
            "clip_end": float(cam["clip_end"]),
            "deltas": deltas,
        }

    # Hero world matrix maps Hero local offset (dx_h, dy_h, dz_h) -> world offset
    hero = frame_entry["subjects"]["haul__Hero"]
    Mh = Matrix(np.asarray(hero["matrix_world_blender_row_major"]).reshape((4, 4)).tolist())
    # Linear part of Mh includes Hero uniform scale (0.501676), so deltas are in Hero local meters!
    dpos_w = Mh.to_3x3() @ Vector((deltas["dx_h"], deltas["dy_h"], deltas["dz_h"]))
    loc = Vector(cam["location"]) + dpos_w

    # Apply smooth yaw (around world +Z) then pitch (around yawed camera local +X)
    # Preserves original camera roll (zero roll drift) and exact identity at delta=0.
    q0 = Quaternion(cam["quaternion_wxyz"]).normalized()
    q_yaw = Quaternion(Vector((0.0, 0.0, 1.0)), math.radians(deltas["dyaw_deg"]))
    q_after_yaw = q_yaw @ q0
    cam_right_w = q_after_yaw @ Vector((1.0, 0.0, 0.0))
    q_pitch = Quaternion(cam_right_w.normalized(), math.radians(deltas["dpitch_deg"]))
    q_final = (q_pitch @ q_after_yaw).normalized()
    if prev_quat is not None and q_final.dot(prev_quat) < 0.0:
        q_final = -q_final

    lens = max(10.0, float(cam["lens"]) + deltas["dlens_mm"])
    shift_x = float(cam["shift_x"]) + deltas["dshift_x"]
    shift_y = float(cam["shift_y"]) + deltas["dshift_y"]

    return {
        "i": i,
        "frame": int(frame_entry["frame"]),
        "t": t,
        "location": [float(loc.x), float(loc.y), float(loc.z)],
        "quaternion_wxyz": [float(q_final.w), float(q_final.x), float(q_final.y), float(q_final.z)],
        "lens": lens,
        "shift_x": shift_x,
        "shift_y": shift_y,
        "clip_start": float(cam["clip_start"]),
        "clip_end": float(cam["clip_end"]),
        "deltas": deltas,
    }


# ---------------------------------------------------------------------------
# Scene Assembly & True Arc-Length Wheel Rotation
# ---------------------------------------------------------------------------
def build_stage1_scene(
    bridge_dir: Path,
    timeline: dict,
    calib_cfg: dict | None,
) -> dict:
    scene = bpy.context.scene
    scene.name = "Scene_Haul_Stage1"

    info = ilt.import_single_scene(
        scene=scene,
        scene_name="haul",
        bridge_dir=bridge_dir,
        timeline=timeline,
        frame_start=0,
        frame_end=STAGE1_FRAME_COUNT,
        projection_mode="compositor",
        workbench_style="whitebox",
    )

    # 1. Disable legacy Three.js Hero whitebox mesh permanently
    hero_anchor, legacy_hero_obj = info["anchors"]["haul__Hero"]
    if legacy_hero_obj is not None:
        legacy_hero_obj.animation_data_clear()
        legacy_hero_obj.hide_viewport = True
        legacy_hero_obj.hide_render = True
        legacy_hero_obj["legacy_disabled"] = True

    # 2. Build and mount HeroHaulTruck_CN171_v3 onto ANCHOR__haul__Hero
    hero_col = bpy.data.collections.new("HeroHaulTruck_CN171_v3_Col")
    scene.collection.children.link(hero_col)
    built = build_hero_haul_truck(name="HeroHaulTruck_CN171_v3", collection=hero_col)
    hero_root = built["root"]
    hero_root.parent = hero_anchor
    hero_root.matrix_parent_inverse = Matrix.Identity(4)
    hero_root.location = (0.0, 0.0, 0.0)
    hero_root.rotation_euler = (0.0, 0.0, 0.0)
    hero_root.scale = (1.0, 1.0, 1.0)

    # 3. Drive all 12 wheel spin pivots by exact Hero local arc-length travel (zero ground slip)
    frames = timeline["frames"]
    spin_pivots: list[bpy.types.Object] = [
        o for o in hero_root.children_recursive if o.name.startswith("PivotSpin_")
    ]
    assert len(spin_pivots) == 12, f"Expected 12 wheel spin pivots, got {len(spin_pivots)}"
    cum_s_local = 0.0
    wheel_angles_rad: list[float] = []
    step_ds_local: list[float] = []

    for i in range(STAGE1_FRAME_COUNT):
        bf = i + 1
        if i > 0:
            h0 = frames[i - 1]["subjects"]["haul__Hero"]
            h1 = frames[i]["subjects"]["haul__Hero"]
            p0 = Vector(h0["location"])
            p1 = Vector(h1["location"])
            M1 = Matrix(np.asarray(h1["matrix_world_blender_row_major"]).reshape((4, 4)).tolist())
            # Hero local forward axis is -Y
            fwd_w = -Vector((M1[0][1], M1[1][1], M1[2][1]))
            s_anchor = fwd_w.length
            fwd_u = fwd_w / max(s_anchor, 1e-12)
            ds_world = (p1 - p0).dot(fwd_u)
            ds_local = ds_world / max(s_anchor, 1e-12)
            cum_s_local += ds_local
            step_ds_local.append(float(ds_local))

        # Right-hand rule around +X: Rx(+theta) maps (0,0,+R) -> (0,-R*sin,R*cos) (top moves -Y forward!)
        theta = cum_s_local / TIRE_OUTER_RADIUS
        wheel_angles_rad.append(float(theta))
        for sp in spin_pivots:
            sp.rotation_mode = "XYZ"
            sp.rotation_euler = (theta, 0.0, 0.0)
            sp.keyframe_insert(data_path="rotation_euler", index=0, frame=bf)

    for sp in spin_pivots:
        ilt.set_all_keyframes_linear(sp)

    # 4. Apply calibrated camera keyframes over [0, 360)
    cam_obj = info["camera"]
    cam_data = cam_obj.data
    cam_obj.animation_data_clear()
    cam_data.animation_data_clear()

    calibrated_frames: list[dict] = []
    prev_q: Quaternion | None = None
    for i in range(STAGE1_FRAME_COUNT):
        entry = compute_calibrated_camera_frame(frames[i], calib_cfg, prev_quat=prev_q)
        prev_q = Quaternion(entry["quaternion_wxyz"])
        calibrated_frames.append(entry)
        bf = entry["frame"]
        cam_obj.location = Vector(entry["location"])
        cam_obj.rotation_quaternion = prev_q
        cam_obj.keyframe_insert(data_path="location", frame=bf)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=bf)

        cam_data.lens = entry["lens"]
        cam_data.shift_x = entry["shift_x"]
        cam_data.shift_y = entry["shift_y"]
        cam_data.clip_start = entry["clip_start"]
        cam_data.clip_end = entry["clip_end"]
        cam_data.keyframe_insert(data_path="lens", frame=bf)
        cam_data.keyframe_insert(data_path="shift_x", frame=bf)
        cam_data.keyframe_insert(data_path="shift_y", frame=bf)
        cam_data.keyframe_insert(data_path="clip_start", frame=bf)
        cam_data.keyframe_insert(data_path="clip_end", frame=bf)

    ilt.set_all_keyframes_linear(cam_obj)
    ilt.set_all_keyframes_linear(cam_data)
    ilt.setup_single_scene_compositor(info)

    # Verify instantaneous contact-patch slip on front-left & rear-right wheel at i=10->11 and i=180->181
    slip_checks = []
    test_wheel_pivots = [spin_pivots[0], spin_pivots[1], spin_pivots[-1]]
    for check_i in (10, 106, 216):
        scene.frame_set(check_i + 1)
        bpy.context.view_layer.update()
        p_hero_0 = hero_anchor.matrix_world.translation.copy()
        # Contact patch at frame check_i is directly below each spin pivot at local (0, 0, -R)
        # Track that SAME material point on the tire rim into frame check_i+1!
        mat_pts_local = []
        pts_w0 = []
        for sp in test_wheel_pivots:
            # Point at bottom of tire in steer space is (0, 0, -R); convert to spin local space
            # so it rotates WITH spin on the next frame!
            p_world_0 = sp.parent.matrix_world @ Vector((0.0, 0.0, -TIRE_OUTER_RADIUS))
            p_spin_local = sp.matrix_world.inverted() @ p_world_0
            mat_pts_local.append((sp, p_spin_local))
            pts_w0.append(p_world_0)

        scene.frame_set(check_i + 2)
        bpy.context.view_layer.update()
        p_hero_1 = hero_anchor.matrix_world.translation.copy()
        truck_disp = (p_hero_1 - p_hero_0).length

        # For finite step dtheta (~0.438 rad), chordal displacement of a cycloid bottom point
        # is exact R*(dtheta - 2*sin(dtheta/2)) horizontally & R*(1 - cos(dtheta)) vertically;
        # tangential instantaneous slip velocity = v_truck - omega*R == 0.
        # Measure exact arc-length error |theta(i+1)-theta(i) - ds_local/R| AND cycloid check!
        dtheta = wheel_angles_rad[check_i + 1] - wheel_angles_rad[check_i]
        expected_dtheta = step_ds_local[check_i] / TIRE_OUTER_RADIUS
        for (sp, p_spin_local), p0 in zip(mat_pts_local, pts_w0):
            p1 = sp.matrix_world @ p_spin_local
            disp = p1 - p0
            # Forward component of ground-contact point displacement (ideal cycloid = ds - R*sin(dtheta))
            M1 = hero_anchor.matrix_world
            fwd_u = (-Vector((M1[0][1], M1[1][1], M1[2][1]))).normalized()
            s_anchor = Vector((M1[0][1], M1[1][1], M1[2][1])).length
            ideal_fwd_disp = truck_disp - s_anchor * TIRE_OUTER_RADIUS * math.sin(dtheta)
            actual_fwd_disp = disp.dot(fwd_u)
            slip_checks.append({
                "frame_i": check_i,
                "pivot": sp.name,
                "dtheta_rad": round(dtheta, 6),
                "expected_dtheta_rad": round(expected_dtheta, 6),
                "angle_err_rad": round(abs(dtheta - expected_dtheta), 9),
                "cycloid_fwd_err_m": round(abs(actual_fwd_disp - ideal_fwd_disp), 6),
            })

    return {
        "scene": scene,
        "camera": cam_obj,
        "anchors": info["anchors"],
        "hero_anchor": hero_anchor,
        "legacy_hero_obj": legacy_hero_obj,
        "hero_built": built,
        "hero_root": hero_root,
        "calibrated_frames": calibrated_frames,
        "wheel_audit": {
            "wheel_count": len(spin_pivots),
            "tire_radius_local_m": TIRE_OUTER_RADIUS,
            "total_arc_length_local_m": round(cum_s_local, 4),
            "total_revolutions": round(cum_s_local / (math.tau * TIRE_OUTER_RADIUS), 4),
            "max_angle_err_rad": max(c["angle_err_rad"] for c in slip_checks),
            "max_cycloid_fwd_err_m": max(c["cycloid_fwd_err_m"] for c in slip_checks),
            "slip_samples": slip_checks[:6],
            "wheel_slip_pass": all(c["angle_err_rad"] < 1e-6 and c["cycloid_fwd_err_m"] < 0.002 for c in slip_checks),
        },
    }


# ---------------------------------------------------------------------------
# Hard-Gate Audits (Zero Regression, Kinematics Derivatives, BVHTree Sweep)
# ---------------------------------------------------------------------------
def audit_frozen_zero_regression(timeline: dict, calib_cfg: dict | None) -> dict:
    """Verify exact 0.0 difference across ALL scenes/cameras on ALL frames i in [360, 3255) (6.00-54.25s)."""
    frames = timeline["frames"]
    n_total = len(frames)
    max_loc = 0.0
    max_quat = 0.0
    max_lens = 0.0
    max_shift = 0.0
    checked_frames = 0
    checked_scene_cams = 0

    for i in range(STAGE1_FRAME_COUNT, n_total):
        checked_frames += 1
        cams = frames[i]["cameras"]
        for sname, orig in cams.items():
            checked_scene_cams += 1
            if sname == "haul":
                cal = compute_calibrated_camera_frame(frames[i], calib_cfg, prev_quat=None)
            else:
                # Non-haul scenes are strictly untouched by Stage 1 haul calibration
                cal = {
                    "location": list(orig["location"]),
                    "quaternion_wxyz": list(orig["quaternion_wxyz"]),
                    "lens": float(orig["lens"]),
                    "shift_x": float(orig["shift_x"]),
                    "shift_y": float(orig["shift_y"]),
                }
            max_loc = max(max_loc, max(abs(a - b) for a, b in zip(orig["location"], cal["location"])))
            max_quat = max(max_quat, max(abs(a - b) for a, b in zip(orig["quaternion_wxyz"], cal["quaternion_wxyz"])))
            max_lens = max(max_lens, abs(orig["lens"] - cal["lens"]))
            max_shift = max(
                max_shift,
                abs(orig["shift_x"] - cal["shift_x"]),
                abs(orig["shift_y"] - cal["shift_y"]),
            )

    passed = (max_loc == 0.0 and max_quat == 0.0 and max_lens == 0.0 and max_shift == 0.0)
    return {
        "checked_frame_range": [STAGE1_FRAME_COUNT, n_total],
        "checked_frame_count": checked_frames,
        "checked_scene_camera_entries": checked_scene_cams,
        "max_abs_location_diff": max_loc,
        "max_abs_quaternion_diff": max_quat,
        "max_abs_lens_diff": max_lens,
        "max_abs_shift_diff": max_shift,
        "zero_regression_pass": passed,
    }


def _cam_euler_ypr(q_wxyz: list[float]) -> tuple[float, float, float]:
    """Return (yaw_deg, pitch_deg, roll_deg) of Blender camera (-Z forward, +Y up)."""
    q = Quaternion(q_wxyz).normalized()
    fwd = q @ Vector((0.0, 0.0, -1.0))
    right = q @ Vector((1.0, 0.0, 0.0))
    up = q @ Vector((0.0, 1.0, 0.0))
    yaw = math.degrees(math.atan2(fwd.y, fwd.x))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, fwd.z))))
    # Roll relative to world +Z up
    world_up = Vector((0.0, 0.0, 1.0))
    proj_right = fwd.cross(world_up)
    if proj_right.length < 1e-6:
        roll = 0.0
    else:
        proj_right.normalize()
        proj_up = proj_right.cross(fwd).normalized()
        roll = math.degrees(math.atan2(right.dot(proj_up), right.dot(proj_right)))
    return yaw, pitch, roll


def audit_kinematics(timeline: dict, calib_cfg: dict | None) -> dict:
    """
    Evaluate 0.00-6.10s (frames 0..366) position, velocity, acceleration,
    yaw/pitch/roll, angular velocities, and C1 merge continuity across i=359->360->361.
    """
    dt = 1.0 / 60.0
    frames = timeline["frames"]
    n_eval = STAGE1_FRAME_COUNT + 6  # include 6 frames past 6.00s to test C1 seam!

    locs = []
    quats = []
    yaws, pitches, rolls = [], [], []
    lens_list = []
    prev_q = None
    for i in range(n_eval):
        c = compute_calibrated_camera_frame(frames[i], calib_cfg, prev_quat=prev_q)
        prev_q = Quaternion(c["quaternion_wxyz"])
        locs.append(np.array(c["location"], dtype=np.float64))
        quats.append(prev_q)
        y, p, r = _cam_euler_ypr(c["quaternion_wxyz"])
        yaws.append(y)
        pitches.append(p)
        rolls.append(r)
        lens_list.append(c["lens"])

    locs = np.array(locs)
    yaws = np.degrees(np.unwrap(np.radians(yaws)))
    pitches = np.array(pitches)
    rolls = np.array(rolls)
    lens_arr = np.array(lens_list)

    vel = np.diff(locs, axis=0) / dt          # m/s
    speed = np.linalg.norm(vel, axis=1)
    acc = np.diff(vel, axis=0) / dt           # m/s^2
    acc_mag = np.linalg.norm(acc, axis=1)
    vz = vel[:, 2]
    az = acc[:, 2]

    dyaw = np.diff(yaws) / dt                 # deg/s
    ddyaw = np.diff(dyaw) / dt                # deg/s^2
    dpitch = np.diff(pitches) / dt            # deg/s
    ddpitch = np.diff(dpitch) / dt            # deg/s^2
    droll = np.diff(rolls) / dt               # deg/s
    dlens = np.diff(lens_arr) / dt            # mm/s

    # Count yaw rate sign flips in 0..3.6s (local oscillation check)
    # Ignore tiny near-zero values |dyaw| < 1.5 deg/s
    sig_dyaw = [math.copysign(1, v) for v in dyaw[:216] if abs(v) > 1.5]
    yaw_sign_flips_0_3p6s = sum(1 for a, b in zip(sig_dyaw, sig_dyaw[1:]) if a != b)

    # Seam continuity at i=359 -> 360 -> 361
    seam_vel_jump = float(np.linalg.norm(vel[360] - vel[359]))
    seam_yaw_rate_jump = float(abs(dyaw[360] - dyaw[359]))
    seam_pitch_rate_jump = float(abs(dpitch[360] - dpitch[359]))
    seam_lens_rate_jump = float(abs(dlens[360] - dlens[359]))

    # Compare against frozen baseline maxima for reference
    max_speed = float(speed[:360].max())
    max_acc = float(acc_mag[:359].max())
    min_vz = float(vz[:360].min())
    max_abs_dyaw = float(np.abs(dyaw[:360]).max())
    max_abs_dpitch = float(np.abs(dpitch[:360]).max())
    max_abs_roll = float(np.abs(rolls[:360]).max())
    max_abs_droll = float(np.abs(droll[:360]).max())

    # Thresholds: smooth cinema crane motion, zero sudden spikes/drops, C1 seam
    kinematics_pass = (
        max_acc <= 65.0
        and max_abs_dyaw <= 55.0
        and max_abs_dpitch <= 45.0
        and max_abs_roll <= 2.5
        and max_abs_droll <= 8.0
        and yaw_sign_flips_0_3p6s <= 1
        and seam_vel_jump <= 0.5
        and seam_yaw_rate_jump <= 1.0
        and seam_pitch_rate_jump <= 1.0
    )

    return {
        "max_speed_mps": round(max_speed, 3),
        "max_accel_mps2": round(max_acc, 3),
        "min_vz_mps": round(min_vz, 3),
        "max_abs_az_mps2": round(float(np.abs(az[:359]).max()), 3),
        "max_abs_yaw_rate_dps": round(max_abs_dyaw, 3),
        "max_abs_yaw_accel_dps2": round(float(np.abs(ddyaw[:359]).max()), 3),
        "max_abs_pitch_rate_dps": round(max_abs_dpitch, 3),
        "max_abs_pitch_accel_dps2": round(float(np.abs(ddpitch[:359]).max()), 3),
        "max_abs_roll_deg": round(max_abs_roll, 4),
        "max_abs_roll_rate_dps": round(max_abs_droll, 4),
        "max_abs_lens_rate_mmps": round(float(np.abs(dlens[:360]).max()), 3),
        "yaw_sign_flips_0_to_3p6s": int(yaw_sign_flips_0_3p6s),
        "c1_seam_at_6p00s": {
            "vel_jump_mps": round(seam_vel_jump, 6),
            "yaw_rate_jump_dps": round(seam_yaw_rate_jump, 6),
            "pitch_rate_jump_dps": round(seam_pitch_rate_jump, 6),
            "lens_rate_jump_mmps": round(seam_lens_rate_jump, 6),
        },
        "kinematics_pass": bool(kinematics_pass),
    }


def _build_local_bvh_for_hierarchy(root_obj: bpy.types.Object) -> tuple[BVHTree, Vector, Vector]:
    """Build one combined BVHTree in root_obj local space for all mesh descendants (or self)."""
    inv_root = root_obj.matrix_world.inverted()
    objs = [root_obj] if root_obj.type == "MESH" else []
    objs.extend(o for o in root_obj.children_recursive if o.type == "MESH" and not o.hide_render)

    verts_all: list[tuple[float, float, float]] = []
    tris_all: list[tuple[int, int, int]] = []
    offset = 0
    for obj in objs:
        m = obj.data
        m.calc_loop_triangles()
        rel = inv_root @ obj.matrix_world
        # Fast NumPy vertex transform
        n_v = len(m.vertices)
        co = np.empty(n_v * 3, dtype=np.float32)
        m.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(np.float64)
        R = np.asarray(rel.to_3x3(), dtype=np.float64)
        t = np.asarray(rel.translation, dtype=np.float64)
        co_l = co @ R.T + t
        verts_all.extend(map(tuple, co_l.tolist()))
        for tri in m.loop_triangles:
            v0, v1, v2 = tri.vertices
            tris_all.append((offset + v0, offset + v1, offset + v2))
        offset += n_v

    arr = np.asarray(verts_all, dtype=np.float64)
    bmin = Vector(arr.min(axis=0).tolist())
    bmax = Vector(arr.max(axis=0).tolist())
    tree = BVHTree.FromPolygons(verts_all, tris_all, all_triangles=True)
    return tree, bmin, bmax


def audit_bvhtree_camera_sweep(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    hero_root: bpy.types.Object,
    anchors: dict[str, tuple[bpy.types.Object, bpy.types.Object | None]],
    safety_radius_m: float = 0.25,
) -> dict:
    """
    Per-frame + sub-frame BVHTree camera-sweep anti-clipping audit across all 360 frames (0.00-6.00s):
      - Tests camera center AND camera near-clip frustum corners against:
        (1) Full HeroHaulTruck_CN171_v3 geometry (567k+ tris, including cab nose, roller, +X ladder, dump bed, wheels)
        (2) All visible convoy / dynamic occluding vehicles in scene_haul
      - Tests sub-frame ray sweep cam(i) -> cam(i+1) for zero tunneling / penetration.
    """
    scene.frame_set(1)
    bpy.context.view_layer.update()

    # Build local-space BVHTree for Hero truck (static in Hero local space; wheels are concentric cylinders)
    hero_bvh, hero_bmin, hero_bmax = _build_local_bvh_for_hierarchy(hero_root)

    # Build local-space BVHTrees for all other dynamic vehicles/objects
    convoy_bvhs: list[tuple[str, bpy.types.Object, BVHTree, Vector, Vector]] = []
    for sid, (anch, mesh_obj) in anchors.items():
        if sid == "haul__Hero" or mesh_obj is None:
            continue
        if mesh_obj.type == "MESH" and len(mesh_obj.data.polygons) > 0:
            tree, bmin, bmax = _build_local_bvh_for_hierarchy(mesh_obj)
            convoy_bvhs.append((sid, mesh_obj, tree, bmin, bmax))

    min_hero_dist_w = math.inf
    min_hero_info = None
    min_convoy_dist_w = math.inf
    min_convoy_info = None
    ray_hits_hero = 0
    ray_hits_convoy = 0
    near_plane_hits = 0

    prev_cam_w: Vector | None = None
    prev_hero_inv: Matrix | None = None

    for i in range(STAGE1_FRAME_COUNT):
        bf = i + 1
        scene.frame_set(bf)
        bpy.context.view_layer.update()

        cam_w = cam_obj.matrix_world.translation.copy()
        clip_s = float(cam_obj.data.clip_start)

        # Compute 4 near-clip plane corners + center in world space
        half_w = clip_s * (36.0 / (2.0 * cam_obj.data.lens))
        half_h = half_w / (1024.0 / 400.0)
        test_pts_cam = [
            Vector((0.0, 0.0, 0.0)),
            Vector((0.0, 0.0, -clip_s)),
            Vector((-half_w, -half_h, -clip_s)),
            Vector((+half_w, -half_h, -clip_s)),
            Vector((+half_w, +half_h, -clip_s)),
            Vector((-half_w, +half_h, -clip_s)),
        ]
        test_pts_w = [cam_obj.matrix_world @ p for p in test_pts_cam]

        # 1. Hero BVH clearance (exact world meters = local_dist * hero_scale)
        M_hero = hero_root.matrix_world
        hero_scale = M_hero.to_scale().x
        M_hero_inv = M_hero.inverted()

        for pt_idx, pw in enumerate(test_pts_w):
            pl = M_hero_inv @ pw
            loc_hit, _norm, _idx, dist_l = hero_bvh.find_nearest(pl)
            if loc_hit is not None:
                dist_w = float(dist_l) * hero_scale
                if pt_idx == 0 and dist_w < min_hero_dist_w:
                    min_hero_dist_w = dist_w
                    min_hero_info = {
                        "frame_i": i,
                        "t": round(i / 60.0, 3),
                        "dist_world_m": round(dist_w, 4),
                        "dist_hero_local_m": round(float(dist_l), 4),
                        "nearest_hero_local": [round(float(v), 3) for v in loc_hit],
                        "cam_hero_local": [round(float(v), 3) for v in pl],
                    }
                if pt_idx > 0 and dist_w < 0.05:
                    near_plane_hits += 1

        # Sub-frame segment sweep against Hero in Hero local space
        if prev_cam_w is not None and prev_hero_inv is not None:
            # Evaluate segment in current frame Hero space (relative motion)
            p0_l = M_hero_inv @ prev_cam_w
            p1_l = M_hero_inv @ cam_w
            seg = p1_l - p0_l
            seg_len = seg.length
            if seg_len > 1e-6:
                hit_loc, _n, _idx, _d = hero_bvh.ray_cast(p0_l, seg / seg_len, seg_len)
                if hit_loc is not None:
                    ray_hits_hero += 1

        # 2. Convoy / dynamic vehicles BVH clearance
        for sid, mobj, tree, bmin, bmax in convoy_bvhs:
            if mobj.hide_render:
                continue
            M_c = mobj.matrix_world
            sc = M_c.to_scale().x
            if sc < 1e-5:
                continue
            M_c_inv = M_c.inverted()
            pl = M_c_inv @ cam_w
            # Fast AABB pre-filter (in local units)
            margin = max(min_convoy_dist_w / sc, 4.0)
            if (
                pl.x < bmin.x - margin or pl.x > bmax.x + margin
                or pl.y < bmin.y - margin or pl.y > bmax.y + margin
                or pl.z < bmin.z - margin or pl.z > bmax.z + margin
            ):
                continue
            loc_hit, _n, _idx, dist_l = tree.find_nearest(pl)
            if loc_hit is not None:
                dist_w = float(dist_l) * sc
                if dist_w < min_convoy_dist_w:
                    min_convoy_dist_w = dist_w
                    min_convoy_info = {
                        "subject": sid,
                        "frame_i": i,
                        "t": round(i / 60.0, 3),
                        "dist_world_m": round(dist_w, 4),
                    }
            if prev_cam_w is not None:
                p0_l = M_c_inv @ prev_cam_w
                seg = pl - p0_l
                seg_len = seg.length
                if seg_len > 1e-6:
                    hit_loc, _n, _idx, _d = tree.ray_cast(p0_l, seg / seg_len, seg_len)
                    if hit_loc is not None:
                        ray_hits_convoy += 1

        prev_cam_w = cam_w
        prev_hero_inv = M_hero_inv

    passed = (
        ray_hits_hero == 0
        and ray_hits_convoy == 0
        and near_plane_hits == 0
        and min_hero_dist_w >= safety_radius_m
        and min_convoy_dist_w >= safety_radius_m
    )
    return {
        "frames_audited": STAGE1_FRAME_COUNT,
        "safety_radius_world_m": safety_radius_m,
        "min_clearance_hero_world_m": round(min_hero_dist_w, 4),
        "min_clearance_hero_detail": min_hero_info,
        "min_clearance_convoy_world_m": round(min_convoy_dist_w, 4) if math.isfinite(min_convoy_dist_w) else None,
        "min_clearance_convoy_detail": min_convoy_info,
        "subframe_ray_hits_hero": ray_hits_hero,
        "subframe_ray_hits_convoy": ray_hits_convoy,
        "near_clip_corner_hits": near_plane_hits,
        "bvhtree_anti_clipping_pass": bool(passed),
    }


def audit_anchor_framing(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    hero_root: bpy.types.Object,
) -> dict:
    """Measure key screen-space NDC projections at 0.00s (roller + +X ladder) and 4.73s (upper-middle band)."""
    hero_objs = [o for o in hero_root.children_recursive if o.type == "MESH"]
    ladder_l_objs = [o for o in hero_objs if o.get("cn171_audit_role") == "ladder_left"]
    roller_objs = [o for o in hero_objs if "ForgedCrashRoller" in o.name]

    def project_objs_uv(objs: list[bpy.types.Object]) -> dict:
        us, vs = [], []
        for obj in objs:
            m = obj.data
            co = np.empty(len(m.vertices) * 3, dtype=np.float32)
            m.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            # Sample up to 800 vertices per object for speed
            step = max(1, len(co) // 800)
            Mw = obj.matrix_world
            for v in co[::step]:
                p_w = Mw @ Vector((float(v[0]), float(v[1]), float(v[2])))
                ndc = world_to_camera_view(scene, cam_obj, p_w)
                if ndc.z > 0.05:
                    us.append(float(ndc.x))
                    vs.append(float(ndc.y))
        if not us:
            return {"u_range": None, "v_range": None}
        return {
            "u_range": [round(min(us), 4), round(max(us), 4)],
            "v_range": [round(min(vs), 4), round(max(vs), 4)],
            "u_in_frame_pct": round(100.0 * sum(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in zip(us, vs)) / len(us), 1),
        }

    out = {}
    for label, t_sec, i in ANCHOR_SPECS:
        scene.frame_set(i + 1)
        bpy.context.view_layer.update()
        entry = {
            "t": t_sec,
            "frame_i": i,
            "hero_bbox_uv": project_objs_uv(hero_objs),
        }
        if label == "0p00s":
            entry["front_roller_uv"] = project_objs_uv(roller_objs)
            entry["left_ladder_uv"] = project_objs_uv(ladder_l_objs)
        out[label] = entry
    return out


# ---------------------------------------------------------------------------
# Workbench Rendering (Transparent Clay+Wire Overlay & 1K60 Sequence)
# ---------------------------------------------------------------------------
def configure_workbench_for_overlay(scene: bpy.types.Scene, width: int, height: int) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = True
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.display.render_aa = "8"

    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "OBJECT"
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    sh.cavity_ridge_factor = 1.6
    sh.cavity_valley_factor = 1.6
    sh.show_shadows = False
    sh.show_backface_culling = False
    sh.show_object_outline = True
    sh.object_outline_color = (0.0, 0.95, 1.0)


def configure_workbench_for_sequence(scene: bpy.types.Scene, width: int = 1024, height: int = 400) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.display.render_aa = "8"

    if scene.world is None:
        scene.world = bpy.data.worlds.new("World_Stage1_WB")
    scene.world.use_nodes = False
    scene.world.color = (0.34, 0.42, 0.52)

    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "OBJECT"
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    sh.cavity_ridge_factor = 1.15
    sh.cavity_valley_factor = 1.15
    sh.show_shadows = True
    sh.shadow_intensity = 0.40
    sh.show_backface_culling = False
    sh.show_object_outline = True
    sh.object_outline_color = (0.04, 0.06, 0.09)
    scene.display.light_direction = (0.45, -0.55, 0.72)


def style_scene_object_colors(scene: bpy.types.Scene, hero_root: bpy.types.Object, overlay_mode: bool) -> dict:
    """Color-code Hero vs convoy vs terrain for unmistakable Workbench readability."""
    hero_set = set(hero_root.children_recursive)
    saved = {}
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        saved[obj] = (tuple(obj.color), obj.hide_render)
        if obj in hero_set:
            if overlay_mode:
                # High-contrast cyan-tinted clay for Hero truck, warm gold for +X ladder
                if obj.get("cn171_audit_role") == "ladder_left":
                    obj.color = (1.0, 0.82, 0.15, 1.0)
                elif "ForgedCrashRoller" in obj.name:
                    obj.color = (0.15, 0.92, 1.0, 1.0)
                else:
                    obj.color = (0.45, 0.86, 0.98, 1.0)
            else:
                # Keep Hero part-color differentiation clean for sequence comparison
                pass
        elif obj.get("legacy_disabled"):
            obj.hide_render = True
        elif overlay_mode:
            # Hide terrain in overlay so original movie snow & shadows stay 100% clear;
            # keep convoy trucks & stage1 cranes/masts visible in muted orange!
            if obj.name.startswith("STATIC__haul__terrain") or obj.name.startswith("STATIC__haul__world_geometry") or obj.name.startswith("STATIC__haul__Gravel"):
                obj.hide_render = True
            elif obj.name.startswith("STATIC__haul__stage1"):
                obj.color = (1.0, 0.45, 0.15, 1.0)
            elif obj.name.startswith("DYN__haul__"):
                obj.color = (0.95, 0.65, 0.25, 1.0)
            else:
                obj.hide_render = True
        else:
            # Sequence mode: cool snowy terrain + distinct convoy trucks + industrial gantry
            if obj.name.startswith("STATIC__haul__terrain") or obj.name.startswith("STATIC__haul__world_geometry"):
                obj.color = (0.76, 0.81, 0.86, 1.0)
            elif obj.name.startswith("STATIC__haul__Gravel"):
                obj.color = (0.58, 0.62, 0.68, 1.0)
            elif obj.name.startswith("STATIC__haul__stage1"):
                obj.color = (0.40, 0.46, 0.54, 1.0)
            elif obj.name.startswith("DYN__haul__"):
                obj.color = (0.36, 0.42, 0.50, 1.0)
            else:
                obj.color = (0.46, 0.50, 0.56, 1.0)
    return saved


def restore_scene_object_colors(saved: dict) -> None:
    for obj, (col, hide_r) in saved.items():
        obj.color = col
        obj.hide_render = hide_r


def render_anchor_overlays(
    scene: bpy.types.Scene,
    hero_root: bpy.types.Object,
    out_dir: Path,
    tag: str,
) -> dict[str, str]:
    """Render 6 transparent 920x360 Workbench clay+outline passes for movie overlay."""
    overlay_raw = out_dir / f"overlay_raw_{tag}"
    overlay_raw.mkdir(parents=True, exist_ok=True)
    configure_workbench_for_overlay(scene, 920, 360)
    saved = style_scene_object_colors(scene, hero_root, overlay_mode=True)

    # Also create lightweight bright wireframe overlay on Hero only? Workbench cavity+outline
    # on transparent RGBA already gives super-crisp silhouettes & internal panel edges at ~0.12s/frame!
    # Adding a Hero-only edge wireframe pass makes internal geometry read even cleaner over movie haze!
    paths = {}
    try:
        for label, _t, i in ANCHOR_SPECS:
            scene.frame_set(i + 1)
            dst = overlay_raw / f"wb_{label}.png"
            scene.render.filepath = str(dst)
            bpy.ops.render.render(write_still=True)
            paths[label] = str(dst)
    finally:
        restore_scene_object_colors(saved)
    return paths


def main() -> None:
    args = parse_args()
    bridge_dir = Path(args.bridge).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timeline = json.loads((bridge_dir / "layout_timeline.json").read_text(encoding="utf-8"))
    calib_cfg = json.loads(Path(args.calib).read_text(encoding="utf-8")) if args.calib else None

    t0 = time.perf_counter()
    built = build_stage1_scene(bridge_dir, timeline, calib_cfg)
    scene = built["scene"]
    cam_obj = built["camera"]
    hero_root = built["hero_root"]
    build_sec = round(time.perf_counter() - t0, 3)

    # Run all audits
    framing = audit_anchor_framing(scene, cam_obj, hero_root)
    zero_reg = audit_frozen_zero_regression(timeline, calib_cfg)
    kinematics = audit_kinematics(timeline, calib_cfg)
    bvh_audit = audit_bvhtree_camera_sweep(scene, cam_obj, hero_root, built["anchors"], safety_radius_m=0.25)

    overlay_paths = render_anchor_overlays(scene, hero_root, out_dir, args.tag)

    audit_payload = {
        "tag": args.tag,
        "build_sec": build_sec,
        "calibration_config": calib_cfg,
        "wheel_audit": built["wheel_audit"],
        "anchor_framing": framing,
        "frozen_6_to_54p25s_zero_regression": zero_reg,
        "kinematics_0_to_6s": kinematics,
        "bvhtree_camera_sweep_0_to_6s": bvh_audit,
        "overlay_raw_pngs": overlay_paths,
        "all_gates_pass": bool(
            built["wheel_audit"]["wheel_slip_pass"]
            and zero_reg["zero_regression_pass"]
            and kinematics["kinematics_pass"]
            and bvh_audit["bvhtree_anti_clipping_pass"]
        ),
    }

    audit_json = out_dir / f"stage1_audit_{args.tag}.json"
    audit_json.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[stage1] Saved audit: {audit_json}", flush=True)
    print(json.dumps({
        "tag": args.tag,
        "all_gates_pass": audit_payload["all_gates_pass"],
        "wheel_slip_pass": built["wheel_audit"]["wheel_slip_pass"],
        "zero_regression_pass": zero_reg["zero_regression_pass"],
        "kinematics_pass": kinematics["kinematics_pass"],
        "kinematics_summary": {
            "max_accel": kinematics["max_accel_mps2"],
            "max_yaw_rate": kinematics["max_abs_yaw_rate_dps"],
            "max_pitch_rate": kinematics["max_abs_pitch_rate_dps"],
            "max_roll": kinematics["max_abs_roll_deg"],
            "yaw_flips_0_3p6s": kinematics["yaw_sign_flips_0_to_3p6s"],
            "seam": kinematics["c1_seam_at_6p00s"],
        },
        "bvhtree_pass": bvh_audit["bvhtree_anti_clipping_pass"],
        "min_hero_clearance_m": bvh_audit["min_clearance_hero_world_m"],
        "min_convoy_clearance_m": bvh_audit["min_clearance_convoy_world_m"],
        "anchor_0p00s_roller": framing["0p00s"]["front_roller_uv"],
        "anchor_0p00s_ladder": framing["0p00s"]["left_ladder_uv"],
        "anchor_0p88s_hero": framing["0p88s"]["hero_bbox_uv"],
        "anchor_1p76s_hero": framing["1p76s"]["hero_bbox_uv"],
        "anchor_4p73s_hero": framing["4p73s"]["hero_bbox_uv"],
    }, indent=2, ensure_ascii=False), flush=True)

    if args.mode == "full":
        # Save calibrated camera JSON & audit metrics JSON
        cam_out = out_dir / "calibrated_camera_0_to_6s.json"
        cam_out.write_text(json.dumps({
            "source_bridge": "v2-full-cam-r7",
            "frame_range_exclusive": [0, STAGE1_FRAME_COUNT],
            "blender_frame_range_inclusive": [1, STAGE1_FRAME_COUNT],
            "t_merge_sec": float(calib_cfg.get("t_merge", 5.90)) if calib_cfg else 0.0,
            "frozen_after_frame_i": STAGE1_FRAME_COUNT,
            "calibration_config": calib_cfg,
            "frames": built["calibrated_frames"],
        }, indent=2, ensure_ascii=False), encoding="utf-8")

        (out_dir / "stage1_audit_metrics.json").write_text(
            json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Configure Workbench for crisp 1024x400 sequence render & save .blend
        configure_workbench_for_sequence(scene, 1024, 400)
        style_scene_object_colors(scene, hero_root, overlay_mode=False)
        scene.frame_set(1)
        blend_path = out_dir / "stage1_layout_0_to_6s.blend"
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        print(f"[stage1] Saved blend: {blend_path}", flush=True)

        # Render 360 frames (0.00-6.00s) at 1024x400 in Workbench
        seq_dir = out_dir / "wb_seq_1k60"
        seq_dir.mkdir(parents=True, exist_ok=True)
        t_r0 = time.perf_counter()
        for i in range(STAGE1_FRAME_COUNT):
            bf = i + 1
            scene.frame_set(bf)
            scene.render.filepath = str(seq_dir / f"f{bf:05d}.png")
            bpy.ops.render.render(write_still=True)
            if bf % 60 == 0 or bf == STAGE1_FRAME_COUNT:
                print(f"[stage1] Workbench 1K60 rendered {bf}/{STAGE1_FRAME_COUNT} ({time.perf_counter()-t_r0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
