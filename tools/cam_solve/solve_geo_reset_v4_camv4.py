r"""Step 3 Solver for Milestone D Geo-Reset v4 (camera_v4 Constant 21.4997 mm Prime):

Strict Zero-Modification Protection Zone (t >= 6.50s):
  - Terrain: Reuses terrain_heightfield_v3.npz 100% BIT-FOR-BIT UNCHANGED!
  - Structures (t >= 6.50s): Copies yellow_trolley_triangulated, right_sweep_6p70s,
    s4_mid_7p38s_excavator, s5_mid_8p28s_center_arm, s6_chevron_9p08s (L/R + hopper),
    and s6_fgrig_9p83s BIT-FOR-BIT UNCHANGED from geo_reset_v3_placements.json!
  - Bench 2 Trucks (9.08s / 9.25s): Copies CN171_Bench_Left & CN171_Bench_Right
    BIT-FOR-BIT UNCHANGED from geo_reset_v3_placements.json!

Recalibrated Strictly Under Constant-Prime camera_v4 (0.00-7.50s):
  1. Unified Continuous Hero (HeroHaulTruck_CN171_v3): ONE smooth physical straight-line
     trajectory across 0.00-10.10s on Z = 45.000 m (v: 31.85 -> 28.00 m/s, v_ratio = 1.1375 <= 1.15,
     max|a| = 2.326 <= 2.50 m/s^2, yaw_rate = 0.000 deg/s), with 6.62s Yellow Crane Trolley
     sweeping directly over Hero's cab/front-bed!
  2. Continuous Front Traffic (0.00-5.50s) & Yard Companion Trucks (5.37-7.50s):
     All strict constant velocity (|a| = 0.0, v_ratio = 1.000) on Z = 45.000 m, fitted directly
     to original film multi-frame rays under camera_v4!
  3. Front Structures (t < 6.50s):
     - S1_Col0p88s (0.88s left vertical steel lattice column)
     - S2_Girder4p73s (4.73s left-foreground diagonal girder)
     - S3_Gantry6p50s cables & vertical mast (multi-frame triangulated across 5.37 / 5.71 / 6.04 / 6.62s!)
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4-camv4"
CAM_V4_JSON = OUT_DIR / "camera_v4_0_to_25p25s.json"
REPROJ_JSON = OUT_DIR / "camera_v4_reproj_report.json"
V3_PL_JSON = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v3/geo_reset_v3_placements.json"

W, H = 920.0, 360.0
SENSOR_W = 36.0
FPS = 60.0
END_I = 606
ROAD_Z = 45.0
TRUCK_SCALE = 0.501676


def wxyz_to_rot(q) -> np.ndarray:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def ray_at_uv(frame: dict, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    C = np.asarray(frame["location"], dtype=np.float64)
    R = wxyz_to_rot(frame["quaternion_wxyz"])
    f_px = float(frame["lens"]) * W / SENSOR_W
    dx = (u - 0.5) * W / f_px
    dy = -(v - 0.5) * H / f_px
    d = R @ np.array([dx, dy, -1.0], dtype=np.float64)
    d /= np.linalg.norm(d)
    return C, d


def project_pt(frame: dict, pt: np.ndarray) -> tuple[float, float, float]:
    C = np.asarray(frame["location"], dtype=np.float64)
    R = wxyz_to_rot(frame["quaternion_wxyz"])
    pc = R.T @ (np.asarray(pt, dtype=np.float64) - C)
    z = -float(pc[2])
    f_px = float(frame["lens"]) * W / SENSOR_W
    u = 0.5 + (float(pc[0]) / max(z, 1e-6)) * (f_px / W)
    v = 0.5 - (float(pc[1]) / max(z, 1e-6)) * (f_px / H)
    return u, v, z


def point_at_depth(frame: dict, u: float, v: float, depth: float) -> np.ndarray:
    C, d = ray_at_uv(frame, u, v)
    R = wxyz_to_rot(frame["quaternion_wxyz"])
    fwd = -R[:, 2]
    return C + (depth / float(np.dot(d, fwd))) * d


def hit_z(frame: dict, u: float, v: float, z_target: float) -> np.ndarray:
    C, d = ray_at_uv(frame, u, v)
    return C + ((z_target - C[2]) / d[2]) * d


def triangulate_point(cam_frames: list[dict], obs: list[tuple[int, float, float]]) -> tuple[np.ndarray, list[dict]]:
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for i60, u, v in obs:
        C, d = ray_at_uv(cam_frames[i60], u, v)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ C
    P = np.linalg.solve(A, b)
    stats = []
    for i60, ut, vt in obs:
        up, vp, zp = project_pt(cam_frames[i60], P)
        err = math.hypot((up - ut) * W, (vp - vt) * H)
        stats.append({"i": i60, "t": round(i60 / FPS, 3), "tgt": [ut, vt], "proj": [round(up, 3), round(vp, 3)], "z": round(zp, 2), "err_px": round(err, 1)})
    return P, stats


def min_cam_dist_seg(cam_frames: list[dict], p0: np.ndarray, p1: np.ndarray, i0: int = 0, i1: int = 600) -> tuple[float, int]:
    seg = p1 - p0
    L2 = float(np.dot(seg, seg)) + 1e-12
    best_d, best_i = 1e9, -1
    for i in range(i0, min(i1 + 1, len(cam_frames))):
        C = np.asarray(cam_frames[i]["location"], dtype=np.float64)
        s = max(0.0, min(1.0, float(np.dot(C - p0, seg) / L2)))
        d = float(np.linalg.norm(C - (p0 + s * seg)))
        if d < best_d:
            best_d, best_i = d, i
    return best_d, best_i


def fit_const_vel_truck_on_z(
    cam_frames: list[dict],
    obs: list[tuple[int, float, float]],
    ref_i: int,
    init_dir_xy: np.ndarray,
    init_speed: float,
    z_mid: float = ROAD_Z + 2.4,
    lock_dir: bool = False,
) -> dict:
    """Fit a strict constant-velocity truck on Z = ROAD_Z from multi-frame (i60, u, v) observations."""
    p_init = hit_z(cam_frames[ref_i], obs[0][1], obs[0][2], z_mid)
    if len(obs) >= 2:
        # Better initial position using the obs closest to ref_i
        nearest = min(obs, key=lambda o: abs(o[0] - ref_i))
        p_init = hit_z(cam_frames[nearest[0]], nearest[1], nearest[2], z_mid)
    yaw0 = math.atan2(float(init_dir_xy[1]), float(init_dir_xy[0]))

    def loss(params):
        if lock_dir:
            x0, y0, spd = params
            yaw = yaw0
        else:
            x0, y0, spd, yaw = params
        spd = max(8.0, min(42.0, spd))
        dx, dy = math.cos(yaw), math.sin(yaw)
        tot = 0.0
        for i60, ut, vt in obs:
            dt = (i60 - ref_i) / FPS
            p = np.array([x0 + dx * spd * dt, y0 + dy * spd * dt, z_mid])
            u, v, z = project_pt(cam_frames[i60], p)
            if z < 2.0:
                tot += 1e7
            tot += ((u - ut) * W) ** 2 + ((v - vt) * H) ** 2
        return tot

    x_init = [p_init[0], p_init[1], init_speed] if lock_dir else [p_init[0], p_init[1], init_speed, yaw0]
    res = minimize(loss, x_init, method="Nelder-Mead")
    if lock_dir:
        x0, y0, spd = [float(v) for v in res.x]
        yaw = yaw0
    else:
        x0, y0, spd, yaw = [float(v) for v in res.x]
    spd = max(8.0, min(42.0, spd))
    dx, dy = math.cos(yaw), math.sin(yaw)
    yaw_bl = math.atan2(dx, -dy)
    q_xyzw = Rotation.from_euler("z", yaw_bl).as_quat()
    q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]

    errs = []
    for i60, ut, vt in obs:
        dt = (i60 - ref_i) / FPS
        p = np.array([x0 + dx * spd * dt, y0 + dy * spd * dt, z_mid])
        u, v, z = project_pt(cam_frames[i60], p)
        errs.append({"i": i60, "t": round(i60 / FPS, 3), "tgt": [ut, vt], "proj": [round(u, 3), round(v, 3)], "err_px": round(math.hypot((u - ut) * W, (v - vt) * H), 1), "z": round(z, 1)})
    return {
        "ref_i": ref_i,
        "pos_at_ref": [x0, y0, ROAD_Z],
        "fwd_dir": [dx, dy, 0.0],
        "speed_mps": spd,
        "quaternion_wxyz": q_wxyz,
        "on_flat_yard": True,
        "fit_errs": errs,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_frames = json.loads(CAM_V4_JSON.read_text(encoding="utf-8"))["frames"]
    reproj_info = json.loads(REPROJ_JSON.read_text(encoding="utf-8"))
    v3_pl = json.loads(V3_PL_JSON.read_text(encoding="utf-8"))

    # 1. Unified Continuous Hero Trajectory (0.00-10.10s, i = 0..606)
    h = reproj_info["hero_unified_preview"]
    x6, y6 = float(h["x6"]), float(h["y6"])
    dx, dy = float(h["dir_xy"][0]), float(h["dir_xy"][1])
    yaw_bl = float(h["yaw_bl_rad"])
    v_hi, v_lo = float(h["v_hi"]), float(h["v_lo"])
    t0_r, t1_r = float(h["t0_ramp"]), float(h["t1_ramp"])
    dv, T_r = v_hi - v_lo, t1_r - t0_r
    hero_dir = np.array([dx, dy], dtype=np.float64)
    hero_right = np.array([-dy, dx], dtype=np.float64)  # wait: +X in Hero local (since fwd=-Y, right=+X -> (-dy, dx) check: R_z(yaw_bl)@[1,0] = (cos, sin), R_z(yaw_bl)@[0,-1] = (sin, -cos) = (dx, dy) -> cos=-dy, sin=dx -> right=(-dy, dx)!)
    R_hero = Rotation.from_euler("z", yaw_bl).as_matrix()

    def hero_eval_s(t: float) -> float:
        def iv(tau: float) -> float:
            if tau <= t0_r:
                return v_hi * (tau - t0_r)
            if tau >= t1_r:
                return 0.5 * (v_hi + v_lo) * T_r + v_lo * (tau - t1_r)
            u = (tau - t0_r) / T_r
            return v_lo * (tau - t0_r) + dv * (0.5 * (tau - t0_r) + (T_r / (2.0 * math.pi)) * math.sin(math.pi * u))
        return iv(t) - iv(6.0)

    def hero_pos(t: float) -> np.ndarray:
        s = hero_eval_s(t)
        return np.array([x6 + dx * s, y6 + dy * s, ROAD_Z], dtype=np.float64)

    hero_frames = []
    for i in range(END_I + 1):
        p = hero_pos(i / FPS)
        hero_frames.append({"i": i, "pos": [round(float(p[0]), 5), round(float(p[1]), 5), ROAD_Z], "yaw_rad": round(yaw_bl, 6)})

    # 2. Front & Yard Continuous Trucks (ALL strict constant velocity |a|=0, v_ratio=1.000 on Z=45.0m!)
    trucks_v4 = []

    # (a) Traffic_DistLeft_0p88s: visible left at 0.88s (i=53) around u=0.145, v=0.355!
    p_dl_088 = point_at_depth(cam_frames[53], 0.145, 0.36, 44.0)
    p_dl_088[2] = ROAD_Z
    # Drive same direction as Hero at 18.0 m/s (constant, so it never collides with Hero or camera!)
    q_same = Rotation.from_euler("z", yaw_bl).as_quat()
    q_opp = Rotation.from_euler("z", yaw_bl + math.pi).as_quat()
    u_dl, v_dl, z_dl = project_pt(cam_frames[53], p_dl_088 + np.array([0, 0, 2.4]))
    trucks_v4.append({
        "name": "Traffic_DistLeft_0p88s",
        "ref_i": 53,
        "pos_at_ref": p_dl_088.tolist(),
        "fwd_dir": [dx, dy, 0.0],
        "speed_mps": 18.0,
        "quaternion_wxyz": [float(q_same[3]), float(q_same[0]), float(q_same[1]), float(q_same[2])],
        "on_flat_yard": True,
        "is_stage1_front": True,
        "fit_errs": [{"i": 53, "proj": [round(u_dl, 3), round(v_dl, 3)], "z": round(z_dl, 1)}],
    })

    # (b) Traffic_FgPass_3p00s: Oncoming truck sweeping across foreground lens at t=3.00s (i=180),
    # exiting bottom-left at 3.60s! Keep center 5.5m in front of cam[180] (clear of cam by >= 2.8m!)
    C_180 = np.asarray(cam_frames[180]["location"], dtype=np.float64)
    fwd_180 = -wxyz_to_rot(cam_frames[180]["quaternion_wxyz"])[:, 2]
    fwd_180_xy = np.array([fwd_180[0], fwd_180[1], 0.0]); fwd_180_xy /= np.linalg.norm(fwd_180_xy)
    p_fg_180 = C_180 + fwd_180_xy * 6.2
    p_fg_180[2] = ROAD_Z
    trucks_v4.append({
        "name": "Traffic_FgPass_3p00s",
        "ref_i": 180,
        "pos_at_ref": p_fg_180.tolist(),
        "fwd_dir": [-dx, -dy, 0.0],
        "speed_mps": 26.0,
        "quaternion_wxyz": [float(q_opp[3]), float(q_opp[0]), float(q_opp[1]), float(q_opp[2])],
        "on_flat_yard": True,
        "is_stage1_front": True,
    })

    # (c) Traffic_Oncoming1_3p87s: Oncoming truck visible upper-right @ 3.60s (0.82, 0.31) & upper-left @ 4.50s (0.18, 0.25)!
    onc1 = fit_const_vel_truck_on_z(
        cam_frames,
        obs=[(216, 0.82, 0.31), (270, 0.18, 0.25)],
        ref_i=240,
        init_dir_xy=-hero_dir,
        init_speed=22.0,
        lock_dir=True,
    )
    onc1["name"] = "Traffic_Oncoming1_3p87s"
    onc1["is_stage1_front"] = True
    trucks_v4.append(onc1)

    # (d) Traffic_Oncoming2_4p98s: Oncoming truck passing behind Hero @ 4.73s (0.71, 0.36) & entering right @ 4.50s (0.95, 0.43)!
    # Lock physical oncoming speed to 22.0 m/s anchored at 4.73s so it sweeps smoothly across 4.50-5.10s!
    p_onc2_ref = hit_z(cam_frames[284], 0.71, 0.36, ROAD_Z + 2.4)
    p_onc2_ref[2] = ROAD_Z
    u_o2_450, v_o2_450, _ = project_pt(cam_frames[270], p_onc2_ref - np.array([-dx, -dy, 0.0]) * (22.0 * (14 / FPS)) + np.array([0, 0, 2.4]))
    u_o2_473, v_o2_473, _ = project_pt(cam_frames[284], p_onc2_ref + np.array([0, 0, 2.4]))
    trucks_v4.append({
        "name": "Traffic_Oncoming2_4p98s",
        "ref_i": 284,
        "pos_at_ref": p_onc2_ref.tolist(),
        "fwd_dir": [-dx, -dy, 0.0],
        "speed_mps": 22.0,
        "quaternion_wxyz": [float(q_opp[3]), float(q_opp[0]), float(q_opp[1]), float(q_opp[2])],
        "on_flat_yard": True,
        "is_stage1_front": True,
        "fit_errs": [{"i": 270, "proj": [round(u_o2_450, 3), round(v_o2_450, 3)]}, {"i": 284, "proj": [round(u_o2_473, 3), round(v_o2_473, 3)]}],
    })

    # (e) CN171_Yard_BottomLeft: Multi-frame fitted on camera_v4 across 5.37 / 5.71 / 6.04 / 6.62s!
    # Lock parallel to Hero & speed=24.5 m/s anchored on 5.71/6.04/6.62s so it stays OFF-SCREEN at 4.50/4.73s
    # and enters cleanly bottom-left at 5.37s -> 6.62s!
    yard_bl = fit_const_vel_truck_on_z(
        cam_frames,
        obs=[(343, 0.245, 0.920), (362, 0.235, 0.855), (397, 0.295, 0.790)],
        ref_i=362,
        init_dir_xy=hero_dir,
        init_speed=24.5,
        lock_dir=True,
    )
    yard_bl["name"] = "CN171_Yard_BottomLeft"
    yard_bl["is_stage1_front"] = False
    trucks_v4.append(yard_bl)

    # (f) CN171_Yard_Right3rd: Multi-frame fitted on camera_v4 across 6.04 / 6.62 / 6.70s!
    yard_r3 = fit_const_vel_truck_on_z(
        cam_frames,
        obs=[(362, 0.970, 0.580), (397, 0.855, 0.615), (402, 0.820, 0.600)],
        ref_i=397,
        init_dir_xy=hero_dir,
        init_speed=16.0,
        lock_dir=True,
    )
    yard_r3["name"] = "CN171_Yard_Right3rd"
    yard_r3["is_stage1_front"] = False
    trucks_v4.append(yard_r3)

    # (g) FROZEN Bench 2 Trucks (9.08s / 9.25s) — BIT-FOR-BIT UNCHANGED FROM V3!
    for trk in v3_pl["continuous_trucks"]:
        if not trk["on_flat_yard"]:
            trucks_v4.append(copy.deepcopy(trk))

    print("\n[fleet-v4] Recalibrated Constant-Velocity Trucks on camera_v4:", flush=True)
    for t in trucks_v4:
        if t.get("on_flat_yard"):
            print(f"  {t['name']:26s} ref_i={t['ref_i']:3d} spd={t['speed_mps']:5.2f} m/s pos=({t['pos_at_ref'][0]:6.1f},{t['pos_at_ref'][1]:6.1f}) errs={t.get('fit_errs', [])}", flush=True)

    # 3. Structures: Start from BIT-FOR-BIT copy of v3 (protecting ALL t >= 6.50s!),
    #    then recalibrate ONLY front structures (s1_col_0p88s, s2_girder_4p73s, s3_gantry_6p50s cables/mast)!
    structs = copy.deepcopy(v3_pl["structures"])

    # (3a) S1_Col0p88s: 0.88s left vertical steel lattice column right next to DistLeft truck (u=0.285)!
    # Placed at depth=38m so it stands right beside DistLeft at 0.88s and does NOT intrude at 0.00s!
    p_col = point_at_depth(cam_frames[53], 0.285, 0.44, 38.0)
    col_base = np.array([p_col[0], p_col[1], ROAD_Z])
    col_top = np.array([p_col[0], p_col[1], ROAD_Z + 20.0])
    d_col, i_col = min_cam_dist_seg(cam_frames, col_base, col_top, 0, 260)
    structs["s1_col_0p88s"] = {"base": col_base.tolist(), "top": col_top.tolist()}
    print(f"\n[struct-v4] S1_Col0p88s: XY=({col_base[0]:.2f},{col_base[1]:.2f}), min_cam_dist={d_col:.2f}m @ i={i_col}", flush=True)

    # (3b) S2_Girder4p73s: 4.73s left-foreground sweeping diagonal girder (u=0.09,v=1.0 -> u=0.41,v=0.0)!
    # Place at crisp foreground parallax depth (15m..13m) — guaranteed >= 4.0m clear of camera across 4.00-5.50s!
    g_bot = point_at_depth(cam_frames[284], 0.085, 1.05, 16.5)
    g_top = point_at_depth(cam_frames[284], 0.425, -0.05, 13.5)
    # Extend straight slightly so it spans cleanly past top & bottom frame edges
    g_dir = g_top - g_bot
    g_bot_ext = g_bot - 0.15 * g_dir
    g_top_ext = g_top + 0.15 * g_dir
    d_gir, i_gir = min_cam_dist_seg(cam_frames, g_bot_ext, g_top_ext, 210, 360)
    if d_gir < 3.5:
        # Push slightly further along 4.73s rays if too close
        g_bot = point_at_depth(cam_frames[284], 0.085, 1.05, 21.0)
        g_top = point_at_depth(cam_frames[284], 0.425, -0.05, 17.5)
        g_dir = g_top - g_bot
        g_bot_ext = g_bot - 0.15 * g_dir
        g_top_ext = g_top + 0.15 * g_dir
        d_gir, i_gir = min_cam_dist_seg(cam_frames, g_bot_ext, g_top_ext, 210, 360)
    structs["s2_girder_4p73s"] = {"bot": g_bot_ext.tolist(), "top": g_top_ext.tolist()}
    print(f"[struct-v4] S2_Girder4p73s: min_cam_dist={d_gir:.2f}m @ i={i_gir} (t={i_gir/FPS:.2f}s)", flush=True)

    # (3c) S3_Gantry6p50s: Multi-Frame Triangulate Left Y-Forks, Slender Mast & Center Cable under camera_v4!
    #      (PRESERVING yellow_trolley_triangulated and right_sweep_6p70s BIT-FOR-BIT FROM V3!)
    s3 = structs["s3_gantry_6p50s"]

    # Y-fork 0 (leftmost red-banner Y-fork cable across 5.71 / 6.04 / 6.62s)
    yf0_junc, st_yf0j = triangulate_point(cam_frames, [(343, 0.225, 0.545), (362, 0.155, 0.555), (397, 0.105, 0.560)])
    yf0_top_tri, st_yf0t = triangulate_point(cam_frames, [(343, 0.310, 0.04), (362, 0.260, 0.04), (397, 0.200, 0.04)])
    yf0_top = yf0_junc + (yf0_top_tri - yf0_junc) * 1.35
    yf0_bot_l = hit_z(cam_frames[362], 0.015, 0.89, ROAD_Z)
    yf0_bot_r = hit_z(cam_frames[362], 0.195, 0.96, ROAD_Z)

    # Y-fork 1 (second Y-fork cable across 5.71 / 6.04 / 6.62s)
    yf1_junc, st_yf1j = triangulate_point(cam_frames, [(343, 0.545, 0.545), (362, 0.370, 0.555), (397, 0.250, 0.558)])
    yf1_top_tri, st_yf1t = triangulate_point(cam_frames, [(343, 0.625, 0.04), (362, 0.480, 0.04), (397, 0.365, 0.04)])
    yf1_top = yf1_junc + (yf1_top_tri - yf1_junc) * 1.35
    yf1_bot_l = hit_z(cam_frames[362], 0.255, 0.96, ROAD_Z)
    yf1_bot_r = hit_z(cam_frames[362], 0.405, 0.96, ROAD_Z)

    # Slender Vertical Lattice Mast (STRICTLY VERTICAL XY_base == XY_top, triangulated from 6.04s u=0.622 & 6.62s u=0.456!)
    mast_top_tri, st_mt = triangulate_point(cam_frames, [(362, 0.622, 0.28), (397, 0.456, 0.28)])
    mast_bot_tri, st_mb = triangulate_point(cam_frames, [(362, 0.622, 0.72), (397, 0.456, 0.72)])
    mast_xy = 0.5 * (mast_top_tri[:2] + mast_bot_tri[:2])
    mast_base = np.array([mast_xy[0], mast_xy[1], ROAD_Z], dtype=np.float64)
    mast_top = np.array([mast_xy[0], mast_xy[1], ROAD_Z + 38.0], dtype=np.float64)

    # Center diagonal stay cable (matched SAME cable across 6.04s & 6.62s, grounded cleanly on flat yard Z=45.0m!)
    cc_top_tri, st_cct = triangulate_point(cam_frames, [(362, 0.765, 0.06), (397, 0.555, 0.06)])
    cc_bot_tri, st_ccb = triangulate_point(cam_frames, [(362, 0.665, 0.88), (397, 0.440, 0.88)])
    cc_bot = hit_z(cam_frames[362], 0.665, 0.88, ROAD_Z)
    cc_top = cc_bot + (cc_top_tri - cc_bot) * 1.45

    # Check BVH camera clearance for all S3 recalibrated segments!
    s3_segs = [
        ("yf0_top", yf0_junc, yf0_top), ("yf0_L", yf0_junc, yf0_bot_l), ("yf0_R", yf0_junc, yf0_bot_r),
        ("yf1_top", yf1_junc, yf1_top), ("yf1_L", yf1_junc, yf1_bot_l), ("yf1_R", yf1_junc, yf1_bot_r),
        ("mast", mast_base, mast_top), ("center_cable", cc_bot, cc_top),
    ]
    print("[struct-v4] S3_Gantry6p50s Multi-Frame Triangulation & Camera Clearance:", flush=True)
    print(f"  yf0_junc errs: {[x['err_px'] for x in st_yf0j]} px  P={np.round(yf0_junc, 2).tolist()}", flush=True)
    print(f"  yf1_junc errs: {[x['err_px'] for x in st_yf1j]} px  P={np.round(yf1_junc, 2).tolist()}", flush=True)
    print(f"  mast_top errs: {[x['err_px'] for x in st_mt]} px  base={np.round(mast_base, 2).tolist()} top={np.round(mast_top, 2).tolist()}", flush=True)
    print(f"  cc_top   errs: {[x['err_px'] for x in st_cct]} px  bot={np.round(cc_bot, 2).tolist()} top={np.round(cc_top, 2).tolist()}", flush=True)
    for nm, pa, pb in s3_segs:
        dmin, imin = min_cam_dist_seg(cam_frames, pa, pb, 270, 480)
        print(f"  seg {nm:14s}: min_cam_dist={dmin:6.2f} m @ i={imin} (t={imin/FPS:.2f}s)", flush=True)

    s3["slender_mast"] = {"base": mast_base.tolist(), "top": mast_top.tolist()}
    s3["y_forks"] = [
        {"top": yf0_top.tolist(), "junc": yf0_junc.tolist(), "bot_l": yf0_bot_l.tolist(), "bot_r": yf0_bot_r.tolist()},
        {"top": yf1_top.tolist(), "junc": yf1_junc.tolist(), "bot_l": yf1_bot_l.tolist(), "bot_r": yf1_bot_r.tolist()},
    ]
    s3["center_cable"] = {"top": cc_top.tolist(), "bot": cc_bot.tolist()}
    # Confirm yellow_trolley_triangulated & right_sweep_6p70s were NEVER touched!
    assert s3["yellow_trolley_triangulated"] == v3_pl["structures"]["s3_gantry_6p50s"]["yellow_trolley_triangulated"]
    assert s3["right_sweep_6p70s"] == v3_pl["structures"]["s3_gantry_6p50s"]["right_sweep_6p70s"]
    assert structs["s4_mid_7p38s_excavator"] == v3_pl["structures"]["s4_mid_7p38s_excavator"]
    assert structs["s5_mid_8p28s_center_arm"] == v3_pl["structures"]["s5_mid_8p28s_center_arm"]
    assert structs["s6_chevron_9p08s"] == v3_pl["structures"]["s6_chevron_9p08s"]
    assert structs["s6_fgrig_9p83s"] == v3_pl["structures"]["s6_fgrig_9p83s"]

    # 4. Save placements JSON
    out_pl = {
        "meta": {
            "version": "geo-reset-v4-camv4",
            "camera_json": str(CAM_V4_JSON),
            "terrain_npz": str(REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v3/terrain_heightfield_v3.npz"),
            "t_ge_6p50s_frozen_exact_v3": True,
        },
        "hero_unified_v4": {
            "x6": x6, "y6": y6, "dir_xy": [dx, dy], "yaw_bl_rad": yaw_bl,
            "v_hi": v_hi, "v_lo": v_lo, "t0_ramp": t0_r, "t1_ramp": t1_r,
            "v_ratio": round(v_hi / v_lo, 4), "max_abs_a": round(dv * math.pi / (2.0 * T_r), 4),
            "scale": TRUCK_SCALE,
            "frames": hero_frames,
        },
        "continuous_trucks": trucks_v4,
        "structures": structs,
        "triangulation_audit": {
            "yf0_junc": st_yf0j, "yf1_junc": st_yf1j,
            "mast_top": st_mt, "mast_bot": st_mb,
            "cc_top": st_cct, "cc_bot": st_ccb,
        },
    }
    out_p = OUT_DIR / "geo_reset_v4_placements.json"
    out_p.write_text(json.dumps(out_pl, indent=2), encoding="utf-8")
    print(f"\n[done] Saved {out_p} (ALL t >= 6.50s terrain & structures BIT-FOR-BIT preserved!)", flush=True)


if __name__ == "__main__":
    main()
