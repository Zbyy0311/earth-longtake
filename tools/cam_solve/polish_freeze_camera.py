"""Step 1 of Milestone D: Polish thick-fog tail jitter (22.60-25.25s) and permanently
freeze the 0.00-25.25s camera track to solved_camera_haul_0_to_25p25s_final.json.

Guarantees:
  - 0.00-5.50s (i=0..330): bit-for-bit identical to Stage 1 v3 (max diff == 0.0).
  - 5.50-22.60s (i=331..1356): bit-for-bit identical to signed-off v1 camera solve
    (explicitly preserving 17.875s real film speed-ramp/wipe & 26.66 deg corridor tilt).
  - 22.60-25.25s (i=1356..1515): C2-continuous low-pass fog continuation that
    eliminates 22.80-24.21s high-frequency velocity/angular-rate oscillation and
    smoothly settles to the 25.25s cloud-fog handoff velocity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "output" / "blender" / "camera-solve-haul"
V1_CAM_JSON = OUT_DIR / "solved_camera_haul_0_to_25p25s.json"
V3_CAM_JSON = REPO_ROOT / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json"
BRIDGE_JSON = REPO_ROOT / "output/bridge/v2-full-cam-r7/layout_timeline.json"
FINAL_CAM_JSON = OUT_DIR / "solved_camera_haul_0_to_25p25s_final.json"

FPS = 60.0
DT = 1.0 / FPS
STAGE1_END_I = 330     # 5.500s
FOG_START_SEC = 22.60
FOG_START_I = 1356     # 22.600s (src=542.4)
TOTAL_FRAMES = 1516    # 0..1515 inclusive (0.000..25.250s)


def wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def rot_to_wxyz(R: np.ndarray, ref_q: np.ndarray | None = None) -> np.ndarray:
    xyzw = Rotation.from_matrix(R).as_quat()
    q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    q /= np.linalg.norm(q)
    if ref_q is not None and np.dot(q, ref_q) < 0.0:
        q = -q
    return q


def rot_to_ypr_deg(R: np.ndarray) -> tuple[float, float, float]:
    fwd = -R[:, 2]
    right = R[:, 0]
    yaw = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(fwd[2])))))
    roll = math.degrees(math.asin(max(-1.0, min(1.0, float(right[2])))))
    return yaw, pitch, roll


def quintic_blend_decay(u: np.ndarray, d0: np.ndarray, dv0: np.ndarray, da0: np.ndarray, T: float) -> np.ndarray:
    """Unique quintic p(u) on u in [0,1] with p(0)=d0, p'(0)=dv0*T, p''(0)=da0*T^2 and p(1)=p'(1)=p''(1)=0."""
    c0 = d0
    c1 = dv0 * T
    c2 = 0.5 * da0 * (T * T)
    c3 = -10.0 * c0 - 6.0 * c1 - 3.0 * c2
    c4 = 15.0 * c0 + 8.0 * c1 + 3.0 * c2
    c5 = -6.0 * c0 - 3.0 * c1 - 1.0 * c2
    u = np.asarray(u, dtype=np.float64)[..., None]
    return c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5))))


def compute_kinematics(frames: list[dict]) -> dict[str, np.ndarray]:
    locs = np.array([f["location"] for f in frames], dtype=np.float64)
    qs = np.array([f["quaternion_wxyz"] for f in frames], dtype=np.float64)
    rots = [wxyz_to_rot(q) for q in qs]
    vel = np.diff(locs, axis=0) * FPS
    spd = np.linalg.norm(vel, axis=1)
    acc = np.diff(vel, axis=0) * FPS
    acc_mag = np.linalg.norm(acc, axis=1)
    ang_rate = np.array([
        math.degrees(Rotation.from_matrix(rots[k].T @ rots[k + 1]).magnitude()) * FPS
        for k in range(len(rots) - 1)
    ], dtype=np.float64)
    ang_acc = np.diff(ang_rate) * FPS
    ypr = np.array([rot_to_ypr_deg(R) for R in rots], dtype=np.float64)
    return {
        "locs": locs,
        "qs": qs,
        "rots": rots,
        "vel": vel,
        "spd": spd,
        "acc_mag": acc_mag,
        "ang_rate": ang_rate,
        "ang_acc": ang_acc,
        "ypr": ypr,
    }


def main() -> None:
    v1_data = json.loads(V1_CAM_JSON.read_text(encoding="utf-8"))
    v3_frames = json.loads(V3_CAM_JSON.read_text(encoding="utf-8"))["frames"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]

    v1_frames = v1_data["frames"]
    assert len(v1_frames) == TOTAL_FRAMES
    kin_v1 = compute_kinematics(v1_frames)

    print(
        f"[polish] v1 tail (22.60-25.25s) BEFORE: "
        f"spd=[{kin_v1['spd'][FOG_START_I:].min():.2f}, {kin_v1['spd'][FOG_START_I:].max():.2f}] m/s, "
        f"max_acc={kin_v1['acc_mag'][FOG_START_I:].max():.2f} m/s^2, "
        f"max_ang_rate={kin_v1['ang_rate'][FOG_START_I:].max():.2f} deg/s, "
        f"max_ang_acc={np.abs(kin_v1['ang_acc'][FOG_START_I:]).max():.1f} deg/s^2",
        flush=True,
    )

    # 1. Exact boundary state at i0 = FOG_START_I (t0 = 22.600s) using backward finite diffs
    # strictly inside [0, FOG_START_I] so frames 0..1356 remain 100% untouched.
    locs_v1 = kin_v1["locs"]
    rots_v1 = kin_v1["rots"]

    def fd2_backward(arr: np.ndarray, idx: int):
        f0 = arr[idx]
        fm1 = arr[idx - 1]
        fm2 = arr[idx - 2]
        v = (3.0 * f0 - 4.0 * fm1 + fm2) / (2.0 * DT)
        a = (f0 - 2.0 * fm1 + fm2) / (DT * DT)
        return f0, v, a

    p0, v0_fd, a0_fd = fd2_backward(locs_v1, FOG_START_I)
    R0 = rots_v1[FOG_START_I]

    # Measure low-frequency trend across [22.20s .. 24.20s] (reliable fog-entry drift direction)
    # and gently damp toward clean 25.25s handoff velocity.
    # First, compute a strongly low-pass filtered reference curve across [21.50s .. 25.25s]
    # using a wide Gaussian on velocities & incremental rotvecs so all 22.80-24.21s buzz vanishes.
    tail_len = TOTAL_FRAMES - FOG_START_I  # 160 frames (2.65s)
    t_rel = np.arange(tail_len, dtype=np.float64) * DT  # 0.0 .. 2.65s
    T_tail = float(t_rel[-1])

    # Extract true low-frequency flight direction & speed from 22.00-23.80s (before fog wipes features)
    # Average velocity in 22.00-22.60s (clean corridor) vs 22.60-23.80s (fog entry)
    v_pre = np.mean(kin_v1["vel"][FOG_START_I - 36 : FOG_START_I], axis=0)   # 22.00-22.60s
    v_fog_mid = np.mean(kin_v1["vel"][FOG_START_I : FOG_START_I + 72], axis=0)  # 22.60-23.80s
    v_dir_ref = 0.55 * v_pre + 0.45 * v_fog_mid
    v_dir_unit = v_dir_ref / np.linalg.norm(v_dir_ref)

    # Frozen engine 25.25s speed for handoff reference
    eng_25 = tl_frames[1515]["cameras"]["engine"]
    eng_24 = tl_frames[1514]["cameras"]["engine"]
    v_eng25 = (np.asarray(eng_25["location"]) - np.asarray(eng_24["location"])) * FPS
    spd_eng25 = float(np.linalg.norm(v_eng25))

    # Target terminal speed at 25.25s: smooth deceleration from corridor ~46 m/s toward fog handoff ~33 m/s
    spd_pre = float(np.linalg.norm(v_pre))
    spd_fog_mid = float(np.linalg.norm(v_fog_mid))
    # Use realistic fog-entry cruise speed blending gently toward ~34 m/s (close to engine 30.24 m/s)
    spd_target_end = min(spd_pre, max(spd_eng25 + 2.0, 0.5 * (spd_fog_mid + spd_eng25)))
    v_target_end = v_dir_unit * spd_target_end

    print(
        f"[polish] Boundary t=22.60s: |v0_fd|={np.linalg.norm(v0_fd):.2f} m/s, |v_pre|={spd_pre:.2f} m/s, "
        f"|v_fog_mid|={spd_fog_mid:.2f} m/s, engine@25.25={spd_eng25:.2f} m/s -> target_end={spd_target_end:.2f} m/s",
        flush=True,
    )

    # Construct a C2 smooth velocity profile v(t) on t in [0, T_tail]:
    # Starts smoothly from (v0_fd, a0_fd) at t=0, settles smoothly via damped exponential + cosine ease
    # to v_target_end with zero acceleration at t=T_tail!
    # Specifically, build a smooth base curve p_base(t) that integrates a smooth velocity profile,
    # and match p(0)=p0, v(0)=v0_fd, a(0)=a0_fd EXACTLY via a 0.45s C2 quintic correction!
    u_tail = t_rel / T_tail
    # Smooth C2 S-curve s(u) = 10 u^3 - 15 u^4 + 6 u^5 (s(0)=s'(0)=s''(0)=0, s(1)=1, s'(1)=s''(1)=0)
    s_curve = u_tail ** 3 * (10.0 + u_tail * (-15.0 + 6.0 * u_tail))
    v_base = (1.0 - s_curve[:, None]) * v_pre[None, :] + s_curve[:, None] * v_target_end[None, :]
    # Integrate v_base analytically via cumulative trapezoid
    p_base = np.zeros((tail_len, 3), dtype=np.float64)
    p_base[0] = p0
    p_base[1:] = p0 + np.cumsum(0.5 * (v_base[:-1] + v_base[1:]) * DT, axis=0)

    # Compute exact initial mismatch between (p0, v0_fd, a0_fd) and p_base(0)
    # p_base(0)=p0, v_base(0)=v_pre, a_base(0)=0
    T_match = 0.55  # seconds for C2 boundary acceleration matching
    d0_p = np.zeros(3, dtype=np.float64)
    dv0_p = v0_fd - v_pre
    da0_p = a0_fd - np.zeros(3, dtype=np.float64)

    p_tail = p_base.copy()
    mask_m = t_rel <= T_match
    p_tail[mask_m] += quintic_blend_decay(t_rel[mask_m] / T_match, d0_p, dv0_p, da0_p, T_match)

    # Orientation: express R(t) = R0 @ exp(rv(t)) in tangent space around R0.
    # Measure smooth target orientation trend across [22.60..24.10s] (heavily low-pass filtered),
    # then smoothly damp angular velocity to 0 by 25.25s while matching (rv(0)=0, rv'(0)=w0, rv''(0)=alpha0) C2!
    rv_v1_window = np.array([
        Rotation.from_matrix(R0.T @ rots_v1[k]).as_rotvec()
        for k in range(FOG_START_I - 4, TOTAL_FRAMES)
    ], dtype=np.float64)
    # Backward finite diff at index 4 (which corresponds to FOG_START_I)
    rv0, w0_fd, alpha0_fd = fd2_backward(rv_v1_window, 4)

    # Robust low-frequency rotation drift across [22.60..23.90s] (before fog collapse)
    rv_fog_span = rv_v1_window[4 : 4 + 78]  # 0..1.30s into fog
    t_fog_span = np.arange(len(rv_fog_span), dtype=np.float64) * DT
    # Linear trend of rotvec in early fog (captures genuine gentle bank/pitch drift without jitter)
    omega_trend = np.array([np.polyfit(t_fog_span, rv_fog_span[:, c], 1)[0] for c in range(3)], dtype=np.float64)
    # Clamp trend magnitude conservatively (<= 6 deg/s) and damp smoothly to 0 with tau=0.95s
    omega_mag = float(np.linalg.norm(omega_trend))
    max_trend_rad = math.radians(6.0)
    if omega_mag > max_trend_rad:
        omega_trend *= max_trend_rad / omega_mag

    tau_rot = 0.95
    # Smooth damped angular velocity: w_base(t) = omega_trend * exp(-t / tau_rot) * (1 - s_curve(u))
    # Integrate to rv_base(t)
    w_base = omega_trend[None, :] * (np.exp(-t_rel / tau_rot) * (1.0 - s_curve))[:, None]
    rv_base = np.zeros((tail_len, 3), dtype=np.float64)
    rv_base[1:] = np.cumsum(0.5 * (w_base[:-1] + w_base[1:]) * DT, axis=0)
    # Initial derivatives of rv_base at t=0: rv_base(0)=0, w_base(0)=omega_trend, alpha_base(0)=-omega_trend/tau_rot
    d0_r = np.zeros(3, dtype=np.float64)
    dv0_r = w0_fd - omega_trend
    da0_r = alpha0_fd - (-omega_trend / tau_rot)

    rv_tail = rv_base.copy()
    rv_tail[mask_m] += quintic_blend_decay(t_rel[mask_m] / T_match, d0_r, dv0_r, da0_r, T_match)

    # 2. Assemble final frozen frames
    final_frames: list[dict] = []
    prev_q: np.ndarray | None = None
    for i in range(TOTAL_FRAMES):
        if i <= FOG_START_I:
            row = dict(v1_frames[i])
            prev_q = np.asarray(row["quaternion_wxyz"], dtype=np.float64)
            final_frames.append(row)
        else:
            k = i - FOG_START_I
            row = dict(v1_frames[i])
            R_out = R0 @ Rotation.from_rotvec(rv_tail[k]).as_matrix()
            q_out = rot_to_wxyz(R_out, prev_q)
            prev_q = q_out
            row["location"] = [float(x) for x in p_tail[k]]
            row["quaternion_wxyz"] = [float(x) for x in q_out]
            row["solve_status"] = "fog_polished_c2_continuation"
            final_frames.append(row)

    # 3. Strict Verification Gates
    cam_fields = ("location", "quaternion_wxyz", "lens", "shift_x", "shift_y", "clip_start", "clip_end")
    # Gate A: 0.00-5.50s vs Stage 1 v3 == 0.0
    max_stage1_diff = 0.0
    for i in range(STAGE1_END_I + 1):
        for fld in cam_fields:
            d = float(np.max(np.abs(np.asarray(final_frames[i][fld]) - np.asarray(v3_frames[i][fld]))))
            max_stage1_diff = max(max_stage1_diff, d)
    assert max_stage1_diff == 0.0, f"Stage 1 0-5.50s regression: {max_stage1_diff}"

    # Gate B: 0.00-22.60s vs signed-off v1 == 0.0 (preserves 17.875s real cut & 26.66 deg corridor tilt!)
    max_core_diff = 0.0
    for i in range(FOG_START_I + 1):
        for fld in cam_fields:
            d = float(np.max(np.abs(np.asarray(final_frames[i][fld]) - np.asarray(v1_frames[i][fld]))))
            max_core_diff = max(max_core_diff, d)
    assert max_core_diff == 0.0, f"Core 0-22.60s drift: {max_core_diff}"

    # Gate C: Quaternion continuity
    min_qdot = min(
        float(np.dot(final_frames[i]["quaternion_wxyz"], final_frames[i - 1]["quaternion_wxyz"]))
        for i in range(1, TOTAL_FRAMES)
    )
    assert min_qdot > 0.99, f"Quat discontinuity: {min_qdot}"

    kin_final = compute_kinematics(final_frames)

    # Check seam at 22.60s (i=1356)
    seam_22p60 = {
        "vel_jump_mps": round(float(np.linalg.norm(kin_final["vel"][FOG_START_I] - kin_final["vel"][FOG_START_I - 1])), 4),
        "acc_at_seam_mps2": round(float(kin_final["acc_mag"][FOG_START_I - 1]), 2),
        "ang_rate_jump_dps": round(float(abs(kin_final["ang_rate"][FOG_START_I] - kin_final["ang_rate"][FOG_START_I - 1])), 4),
    }

    tail_before = {
        "speed_min_mps": round(float(kin_v1["spd"][FOG_START_I:].min()), 2),
        "speed_max_mps": round(float(kin_v1["spd"][FOG_START_I:].max()), 2),
        "speed_std_mps": round(float(kin_v1["spd"][FOG_START_I:].std()), 2),
        "max_accel_mps2": round(float(kin_v1["acc_mag"][FOG_START_I:].max()), 2),
        "p95_accel_mps2": round(float(np.percentile(kin_v1["acc_mag"][FOG_START_I:], 95)), 2),
        "max_ang_rate_dps": round(float(kin_v1["ang_rate"][FOG_START_I:].max()), 2),
        "max_ang_accel_dps2": round(float(np.abs(kin_v1["ang_acc"][FOG_START_I:]).max()), 2),
        "handoff_25p25s_speed_mps": round(float(kin_v1["spd"][-1]), 2),
        "handoff_25p25s_ang_rate_dps": round(float(kin_v1["ang_rate"][-1]), 3),
    }
    tail_after = {
        "speed_min_mps": round(float(kin_final["spd"][FOG_START_I:].min()), 2),
        "speed_max_mps": round(float(kin_final["spd"][FOG_START_I:].max()), 2),
        "speed_std_mps": round(float(kin_final["spd"][FOG_START_I:].std()), 2),
        "max_accel_mps2": round(float(kin_final["acc_mag"][FOG_START_I:].max()), 2),
        "p95_accel_mps2": round(float(np.percentile(kin_final["acc_mag"][FOG_START_I:], 95)), 2),
        "max_ang_rate_dps": round(float(kin_final["ang_rate"][FOG_START_I:].max()), 2),
        "max_ang_accel_dps2": round(float(np.abs(kin_final["ang_acc"][FOG_START_I:]).max()), 2),
        "handoff_25p25s_speed_mps": round(float(kin_final["spd"][-1]), 2),
        "handoff_25p25s_ang_rate_dps": round(float(kin_final["ang_rate"][-1]), 3),
        "handoff_25p25s_speed_delta_vs_engine_mps": round(float(kin_final["spd"][-1] - spd_eng25), 2),
    }
    print(f"[polish] Seam 22.60s: {json.dumps(seam_22p60)}", flush=True)
    print(f"[polish] Tail BEFORE: {json.dumps(tail_before)}", flush=True)
    print(f"[polish] Tail AFTER:  {json.dumps(tail_after)}", flush=True)

    # 4. Save permanently frozen camera JSON
    final_payload = dict(v1_data)
    final_payload["version"] = "camera-solve-haul-final-frozen"
    final_payload["frozen_status"] = "PERMANENTLY_FROZEN_DO_NOT_MODIFY"
    final_payload["pure_sfm_range_sec"] = [6.5, FOG_START_SEC]
    final_payload["fog_polished_c2_range_sec"] = [FOG_START_SEC, 25.25]
    final_payload["preserved_features"] = [
        "0.00-5.50s bit-for-bit Stage 1 v3 (max diff = 0.0)",
        "5.50-6.50s C2 quintic seam blend",
        "17.875s real film speed-ramp/foreground girder wipe preserved untouched",
        "19.00-22.50s 26.66 deg corridor plane tilt preserved untouched",
    ]
    final_payload["tail_polish_22p60_to_25p25s"] = {
        "fog_start_sec": FOG_START_SEC,
        "fog_start_frame_i": FOG_START_I,
        "c2_match_window_sec": T_match,
        "zero_regression_0_to_5p50s_max_diff": max_stage1_diff,
        "zero_regression_0_to_22p60s_max_diff": max_core_diff,
        "min_adjacent_quat_dot": round(min_qdot, 6),
        "seam_22p60s": seam_22p60,
        "before_v1": tail_before,
        "after_final": tail_after,
    }
    final_payload["frames"] = final_frames
    FINAL_CAM_JSON.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save standalone metrics JSON
    (OUT_DIR / "camera_tail_polish_metrics.json").write_text(
        json.dumps(final_payload["tail_polish_22p60_to_25p25s"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 5. Plot Before vs After diagnostic comparison (20.50-25.25s zoom + full-span summary)
    t60 = np.arange(TOTAL_FRAMES) / FPS
    fig, axes = plt.subplots(4, 1, figsize=(13, 11.5), sharex=True)
    fig.patch.set_facecolor("#0E131B")
    for ax in axes:
        ax.set_facecolor("#151C27")
        ax.tick_params(colors="#D8E2EE", labelsize=9)
        ax.grid(True, color="#263244", linewidth=0.6)
        for sp in ax.spines.values():
            sp.set_color("#33445B")
        ax.axvline(FOG_START_SEC, color="#38BDF8", linestyle="--", linewidth=1.1, alpha=0.9)
        ax.axvspan(FOG_START_SEC, 25.25, color="#38BDF8", alpha=0.08)
        ax.axvspan(24.21, 25.25, color="#F59E0B", alpha=0.10)

    # Panel 1: Speed
    axes[0].plot(t60[:-1], kin_v1["spd"], color="#F43F5E", linewidth=1.3, alpha=0.80, label="Before (v1, fog start 24.21s)")
    axes[0].plot(t60[:-1], kin_final["spd"], color="#34D399", linewidth=2.0, label="After (Final Frozen, C2 fog polish from 22.60s)")
    axes[0].axhline(spd_eng25, color="#FBBF24", linestyle=":", linewidth=1.2, label=f"Frozen Engine 25.25s speed ({spd_eng25:.1f} m/s)")
    axes[0].set_ylabel("Speed (m/s)", color="#E2E8F0")
    axes[0].set_title(
        f"Camera Tail Polish (22.60-25.25s) Before vs After | 0-5.50s Regression=0.0 | "
        f"Max Accel {tail_before['max_accel_mps2']:.0f} -> {tail_after['max_accel_mps2']:.1f} m/s^2 | "
        f"Max AngRate {tail_before['max_ang_rate_dps']:.1f} -> {tail_after['max_ang_rate_dps']:.1f} deg/s",
        color="#F8FAFC", fontsize=10.5, pad=8,
    )
    axes[0].legend(loc="upper right", facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.5)

    # Panel 2: Linear Acceleration
    axes[1].plot(t60[:-2], kin_v1["acc_mag"], color="#F43F5E", linewidth=1.3, alpha=0.80, label="Before Accel (m/s^2)")
    axes[1].plot(t60[:-2], kin_final["acc_mag"], color="#34D399", linewidth=2.0, label="After Accel (m/s^2)")
    axes[1].set_ylabel("Accel (m/s^2)", color="#E2E8F0")
    axes[1].legend(loc="upper right", facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.5)

    # Panel 3: Angular Rate
    axes[2].plot(t60[:-1], kin_v1["ang_rate"], color="#F43F5E", linewidth=1.3, alpha=0.80, label="Before Ang Rate (deg/s)")
    axes[2].plot(t60[:-1], kin_final["ang_rate"], color="#34D399", linewidth=2.0, label="After Ang Rate (deg/s)")
    axes[2].set_ylabel("Ang Rate (deg/s)", color="#E2E8F0")
    axes[2].legend(loc="upper right", facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.5)

    # Panel 4: Yaw / Pitch / Roll flow
    axes[3].plot(t60, kin_v1["ypr"][:, 0], color="#FB7185", linestyle="--", linewidth=1.0, alpha=0.7, label="Yaw Before")
    axes[3].plot(t60, kin_final["ypr"][:, 0], color="#38BDF8", linewidth=1.7, label="Yaw After")
    axes[3].plot(t60, kin_v1["ypr"][:, 1], color="#FDBA74", linestyle="--", linewidth=1.0, alpha=0.7, label="Pitch Before")
    axes[3].plot(t60, kin_final["ypr"][:, 1], color="#34D399", linewidth=1.7, label="Pitch After")
    axes[3].plot(t60, kin_v1["ypr"][:, 2], color="#C4B5FD", linestyle="--", linewidth=1.0, alpha=0.7, label="Roll Before")
    axes[3].plot(t60, kin_final["ypr"][:, 2], color="#FBBF24", linewidth=1.7, label="Roll After")
    axes[3].set_ylabel("Euler (deg)", color="#E2E8F0")
    axes[3].set_xlabel("Time (s)  [Blue dashed line = 22.60s fog polish start; 17.875s real cut preserved untouched]", color="#E2E8F0")
    axes[3].set_xlim(20.5, 25.30)
    axes[3].legend(loc="lower left", ncol=3, facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.0)

    plt.tight_layout()
    out_png = OUT_DIR / "camera_tail_polish_before_after.png"
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[polish] Saved {FINAL_CAM_JSON} and {out_png}", flush=True)


if __name__ == "__main__":
    main()
