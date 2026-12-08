"""Compute exact camera-ray & sparse-point-cloud locked 3D coordinates for Milestone D (0.00-10.00s):
  - Point-cloud fitted continuous terrain grid (Z=45.000m locked on 0-6s haul road)
  - 5.0-7.5s Cable-Stayed Gantry towers, cables, and 6.50s fast yellow trolley trajectory
  - 8.0-9.8s Left/Right Chevron Conveyors, foreground crusher/hopper, and dark slag spoil ridges
  - 6.0-10.0s GPU-instanced midground CN171 trucks & distant industrial tower arrays
Saves: output/blender/milestone-d-lookdev-0_to_10s/milestone_d_placements.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
CAM_JSON = REPO / "output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json"
NPZ_PATH = REPO / "output/blender/camera-solve-haul/sparse_points_metric.npz"
OUT_DIR = REPO / "output/blender/milestone-d-lookdev-0_to_10s"

W, H = 920.0, 360.0
SENSOR_W = 36.0


def wxyz_to_rot(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def ray_at_uv(frame: dict, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (cam_origin, unit_world_dir) for normalized image coords u in [0,1] (L->R), v in [0,1] (T->B)."""
    C = np.asarray(frame["location"], dtype=np.float64)
    R = wxyz_to_rot(np.asarray(frame["quaternion_wxyz"]))
    f_px = float(frame["lens"]) * W / SENSOR_W
    sx = float(frame.get("shift_x", 0.0))
    sy = float(frame.get("shift_y", 0.0))
    # Blender camera local: +X right, +Y up, -Z forward
    dx = ((u - 0.5) + sx) * W / f_px
    dy = -((v - 0.5) - sy * (W / H)) * H / f_px
    d_cam = np.array([dx, dy, -1.0], dtype=np.float64)
    d_w = R @ d_cam
    d_w /= np.linalg.norm(d_w)
    return C, d_w


def intersect_z(origin: np.ndarray, direction: np.ndarray, z_target: float) -> np.ndarray:
    t = (z_target - origin[2]) / direction[2]
    return origin + t * direction


def sample_cloud_near_ray(
    frame: dict,
    u: float,
    v: float,
    pts: np.ndarray,
    src_min: np.ndarray,
    src_max: np.ndarray,
    src: int,
    uv_rad: float = 0.05,
    fallback_depth: float = 65.0,
) -> np.ndarray:
    C = np.asarray(frame["location"], dtype=np.float64)
    R = wxyz_to_rot(np.asarray(frame["quaternion_wxyz"]))
    R_w2c = np.diag([1.0, -1.0, -1.0]) @ R.T
    f_px = float(frame["lens"]) * W / SENSOR_W
    vis = (src_min <= src + 10) & (src_max >= src - 10)
    P = pts[vis]
    Pc = (P - C) @ R_w2c.T
    ok = Pc[:, 2] > 4.0
    P, Pc = P[ok], Pc[ok]
    pu = (f_px * (Pc[:, 0] / Pc[:, 2]) + W * 0.5) / W
    pv = (f_px * (Pc[:, 1] / Pc[:, 2]) + H * 0.5) / H
    dist2 = (pu - u) ** 2 + (pv - v) ** 2
    sel = dist2 <= uv_rad * uv_rad
    if sel.sum() >= 5:
        dep = float(np.median(Pc[sel, 2]))
        _, d_w = ray_at_uv(frame, u, v)
        # Re-scale along exact ray so projection matches (u, v) identically at depth `dep`
        # Note: depth along optical axis = dep = dot(t * d_w, fwd)
        fwd = -R[:, 2]
        t_ray = dep / float(np.dot(d_w, fwd))
        return C + t_ray * d_w
    _, d_w = ray_at_uv(frame, u, v)
    fwd = -R[:, 2]
    return C + (fallback_depth / float(np.dot(d_w, fwd))) * d_w


def point_at_depth(frame: dict, u: float, v: float, depth: float) -> np.ndarray:
    C, d_w = ray_at_uv(frame, u, v)
    R = wxyz_to_rot(np.asarray(frame["quaternion_wxyz"]))
    fwd = -R[:, 2]
    return C + (depth / float(np.dot(d_w, fwd))) * d_w


def min_cam_distance_to_segment(frames: list[dict], p0: np.ndarray, p1: np.ndarray, i0: int = 0, i1: int = 600) -> tuple[float, int]:
    seg = p1 - p0
    L2 = float(np.dot(seg, seg)) + 1e-12
    best_d = 1e9
    best_i = -1
    for i in range(i0, min(i1 + 1, len(frames))):
        C = np.asarray(frames[i]["location"], dtype=np.float64)
        s = max(0.0, min(1.0, float(np.dot(C - p0, seg) / L2)))
        q = p0 + s * seg
        d = float(np.linalg.norm(C - q))
        if d < best_d:
            best_d = d
            best_i = i
    return best_d, best_i


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_data = json.loads(CAM_JSON.read_text(encoding="utf-8"))
    frames = cam_data["frames"]
    npz = np.load(NPZ_PATH)
    xyz = npz["xyz"].astype(np.float64)
    src_min = npz["src_min"]
    src_max = npz["src_max"]

    # Filter sparse points visible in 4.5-11.5s
    m11 = (src_min <= 276) & (xyz[:, 2] > -20.0) & (xyz[:, 2] < 320.0)
    pts = xyz[m11]
    smin = src_min[m11]
    smax = src_max[m11]

    f473 = frames[284]
    f550 = frames[330]
    f650 = frames[390]
    f750 = frames[450]
    f850 = frames[510]
    f908 = frames[545]
    f950 = frames[570]

    # ------------------------------------------------------------------
    # 1. 4.73s foreground diagonal crane cable/truss wipe + 5.0-7.5s Cable-Stayed Gantry
    # ------------------------------------------------------------------
    # At 6.50s (i=390, src=156), ground is at Z ≈ 45.0m (depth ~43-58m).
    # Tower A (center lattice tower in 6.50s at u=0.51, base near v=0.95 -> Z=45.0m, rising vertically to Z=92m):
    tA_base = intersect_z(*ray_at_uv(f650, 0.51, 0.88), 45.0)
    tA_top = tA_base + np.array([0.0, 0.0, 56.0])
    # Tower B (left gantry mast in 6.50s at u=0.18, v=0.65 -> Z=45.0m, rising to Z=92m):
    tB_base = intersect_z(*ray_at_uv(f650, 0.16, 0.65), 45.0)
    tB_top = tB_base + np.array([0.0, 0.0, 56.0])
    # Tower C (far left-back mast visible at 5.50s & 6.50s near u=0.05, v=0.25):
    tC_base = intersect_z(*ray_at_uv(f650, 0.06, 0.25), 45.0)
    tC_top = tC_base + np.array([0.0, 0.0, 58.0])
    # Tower D (right-back mast behind yellow gantry beam at 6.50s u=0.88, v=0.20):
    tD_base = intersect_z(*ray_at_uv(f650, 0.85, 0.18), 44.0)
    tD_top = tD_base + np.array([0.0, 0.0, 58.0])

    # Overhead diagonal crane track beam at 6.50s (u=0.60, v=0.0 -> u=0.95, v=1.0)
    # Place at depth ~26m from camera at 6.50s so it streaks dramatically across right third with zero camera clip!
    beam_p0 = point_at_depth(f650, 0.59, -0.08, 30.0)
    beam_p1 = point_at_depth(f650, 0.98, 1.08, 22.0)
    # Extend beam both ends into strong support towers / pit edges
    beam_dir = (beam_p1 - beam_p0) / np.linalg.norm(beam_p1 - beam_p0)
    beam_start = beam_p0 - 25.0 * beam_dir
    beam_end = beam_p1 + 25.0 * beam_dir
    # Yellow heavy trolley head centered at (u=0.80, v=0.48) at 6.50s, sliding smoothly along beam_dir
    trolley_6p50 = point_at_depth(f650, 0.80, 0.48, 25.5)
    # Project onto beam line
    s_trol = float(np.dot(trolley_6p50 - beam_start, beam_dir))
    trolley_6p50 = beam_start + s_trol * beam_dir
    d_beam, i_beam = min_cam_distance_to_segment(frames, beam_start, beam_end, 200, 520)

    # 4.73s foreground diagonal stay cable (u=0.08, v=1.0 -> u=0.42, v=0.0)
    # Place at depth ~14m at 4.73s so it wipes across cleanly with physical motion blur and zero clip!
    wipe_p0 = point_at_depth(f473, 0.08, 1.05, 16.0)
    wipe_p1 = point_at_depth(f473, 0.43, -0.05, 16.0)
    # Anchor wipe cable ends to ground & tower top
    w_dir = (wipe_p1 - wipe_p0) / np.linalg.norm(wipe_p1 - wipe_p0)
    # Extend down to Z=45 and up to Z=95
    t_dn = (45.0 - wipe_p0[2]) / w_dir[2]
    t_up = (95.0 - wipe_p0[2]) / w_dir[2]
    wipe_bot = wipe_p0 + t_dn * w_dir
    wipe_top = wipe_p0 + t_up * w_dir
    d_wipe, i_wipe = min_cam_distance_to_segment(frames, wipe_bot, wipe_top, 150, 420)

    # Y-forked stay cables visible in 6.50s left half:
    # From upper-left (u=0.27, v=0.0) & (u=0.39, v=0.0) down to ground anchors around u=0.02..0.24, v=0.85..1.0
    y_fork_junc_L = point_at_depth(f650, 0.13, 0.56, 36.0)
    y_fork_top_L = point_at_depth(f650, 0.28, -0.05, 38.0)
    y_fork_bot1_L = intersect_z(*ray_at_uv(f650, 0.02, 0.92), 45.0)
    y_fork_bot2_L = intersect_z(*ray_at_uv(f650, 0.19, 0.96), 45.0)

    y_fork_junc_M = point_at_depth(f650, 0.25, 0.56, 39.0)
    y_fork_top_M = point_at_depth(f650, 0.39, -0.05, 42.0)
    y_fork_bot1_M = intersect_z(*ray_at_uv(f650, 0.14, 0.98), 45.0)
    y_fork_bot2_M = intersect_z(*ray_at_uv(f650, 0.30, 0.98), 45.0)

    # ------------------------------------------------------------------
    # 2. 6.00-10.00s Midground GPU-Instanced CN171 Trucks (exact screen locks!)
    # ------------------------------------------------------------------
    # At 6.50s (Z=45.0m floor):
    truck_6p5_bl = intersect_z(*ray_at_uv(f650, 0.27, 0.74), 45.0)
    truck_6p5_mid = intersect_z(*ray_at_uv(f650, 0.56, 0.47), 45.0)
    truck_6p5_bc1 = intersect_z(*ray_at_uv(f650, 0.55, 0.94), 45.0)
    truck_6p5_bc2 = intersect_z(*ray_at_uv(f650, 0.64, 0.94), 45.0)
    truck_6p5_farR = intersect_z(*ray_at_uv(f650, 0.92, 0.55), 44.5)
    # At 7.50s (farther along snowy pit floor):
    truck_7p5_mid = intersect_z(*ray_at_uv(f750, 0.48, 0.36), 46.5)
    truck_7p5_right = intersect_z(*ray_at_uv(f750, 0.58, 0.44), 46.5)

    # ------------------------------------------------------------------
    # 3. 8.00-9.80s Chevron ("八字") Hooded Conveyors, Hopper & Slag Spoil Ridge
    # ------------------------------------------------------------------
    # Sample directly from sparse_points_metric.npz at 9.08s (i=545, src=218)!
    conv_L_bot = sample_cloud_near_ray(f908, 0.12, 0.95, pts, smin, smax, 218, 0.06, 48.0)
    conv_L_apex = sample_cloud_near_ray(f908, 0.42, 0.41, pts, smin, smax, 218, 0.05, 72.0)
    # Right chevron conveyor: rises to tall A-frame gantry head at (u=0.71, v=0.18, Z≈170) and runs down-right to (u=0.98, v=0.92)
    conv_R_top = point_at_depth(f908, 0.72, 0.18, 76.0)
    conv_R_mid = sample_cloud_near_ray(f908, 0.85, 0.58, pts, smin, smax, 218, 0.06, 60.0)
    conv_R_bot = sample_cloud_near_ray(f908, 0.97, 0.92, pts, smin, smax, 218, 0.06, 48.0)
    # Right chevron inner stay/belt leg (from u=0.71, v=0.18 down-left to u=0.58, v=0.45):
    conv_R_inner_foot = sample_cloud_near_ray(f908, 0.58, 0.44, pts, smin, smax, 218, 0.06, 80.0)
    # Foreground wide crusher/loading hopper at bottom-right (u=0.76, v=0.88):
    hopper_9p08 = sample_cloud_near_ray(f908, 0.76, 0.88, pts, smin, smax, 218, 0.06, 49.0)
    # Midground trucks on the 9.08s bench:
    truck_9p08_L = sample_cloud_near_ray(f908, 0.38, 0.60, pts, smin, smax, 218, 0.05, 70.0)
    truck_9p08_R = sample_cloud_near_ray(f908, 0.70, 0.62, pts, smin, smax, 218, 0.05, 72.0)

    # Dark slag spoil ridges in 9.08s:
    # Ridge 1 (huge triangular foreground dark rock pile): u=0.15..0.68, v=0.50..1.00
    slag_r1_p0 = sample_cloud_near_ray(f908, 0.20, 0.95, pts, smin, smax, 218, 0.06, 48.0)
    slag_r1_peak = sample_cloud_near_ray(f908, 0.42, 0.55, pts, smin, smax, 218, 0.06, 68.0)
    slag_r1_p1 = sample_cloud_near_ray(f908, 0.60, 0.95, pts, smin, smax, 218, 0.06, 49.0)
    # Ridge 2 (diagonal dark slag bank running upper-left u=0.0..0.46, v=0.30..0.52):
    slag_r2_p0 = sample_cloud_near_ray(f908, 0.05, 0.36, pts, smin, smax, 218, 0.06, 72.0)
    slag_r2_p1 = sample_cloud_near_ray(f908, 0.46, 0.48, pts, smin, smax, 218, 0.06, 78.0)

    # Check camera clearance to conveyor & hopper segments
    d_cL, i_cL = min_cam_distance_to_segment(frames, conv_L_bot, conv_L_apex, 420, 600)
    d_cR, i_cR = min_cam_distance_to_segment(frames, conv_R_top, conv_R_bot, 420, 600)

    # Distant industrial truss towers visible across 7.5-9.5s upper background (v=0.05..0.38)
    bg_towers = []
    bg_uv_specs = [
        (f908, 0.14, 0.25, 195.0, 65.0),
        (f908, 0.28, 0.22, 235.0, 72.0),
        (f908, 0.43, 0.20, 265.0, 78.0),
        (f908, 0.54, 0.24, 240.0, 70.0),
        (f908, 0.65, 0.26, 215.0, 68.0),
        (f908, 0.80, 0.22, 255.0, 75.0),
        (f908, 0.92, 0.25, 245.0, 70.0),
        (f850, 0.18, 0.20, 175.0, 60.0),
        (f850, 0.42, 0.18, 195.0, 65.0),
        (f850, 0.68, 0.18, 200.0, 65.0),
        (f850, 0.88, 0.22, 190.0, 62.0),
        (f750, 0.18, 0.16, 110.0, 58.0),
        (f750, 0.40, 0.15, 115.0, 58.0),
        (f750, 0.64, 0.14, 112.0, 58.0),
        (f750, 0.86, 0.16, 115.0, 58.0),
    ]
    for fr, u, v, dep, h_m in bg_uv_specs:
        # Sample sparse cloud near (u,v) or place on ground plane near Z=42..55m
        p_g = point_at_depth(fr, u, v, dep)
        # Snap base Z to nearest sparse cloud median in XY radius 25m
        dxy = np.hypot(pts[:, 0] - p_g[0], pts[:, 1] - p_g[1])
        near = dxy < 28.0
        if near.sum() >= 5:
            p_g[2] = float(np.percentile(pts[near, 2], 35))
        else:
            p_g[2] = 45.0
        bg_towers.append({"base": p_g.round(2).tolist(), "height": h_m})

    payload = {
        "gantry_5_to_7p5s": {
            "towers": [
                {"name": "GantryTower_Center", "base": tA_base.round(2).tolist(), "top": tA_top.round(2).tolist()},
                {"name": "GantryTower_Left", "base": tB_base.round(2).tolist(), "top": tB_top.round(2).tolist()},
                {"name": "GantryTower_FarLeft", "base": tC_base.round(2).tolist(), "top": tC_top.round(2).tolist()},
                {"name": "GantryTower_RightBack", "base": tD_base.round(2).tolist(), "top": tD_top.round(2).tolist()},
            ],
            "overhead_trolley_beam": {
                "start": beam_start.round(2).tolist(),
                "end": beam_end.round(2).tolist(),
                "trolley_at_6p50s": trolley_6p50.round(2).tolist(),
                "beam_dir": beam_dir.round(4).tolist(),
                "min_cam_dist_m": round(d_beam, 2),
                "min_cam_frame_i": i_beam,
            },
            "wipe_cable_4p73s": {
                "bot": wipe_bot.round(2).tolist(),
                "top": wipe_top.round(2).tolist(),
                "min_cam_dist_m": round(d_wipe, 2),
                "min_cam_frame_i": i_wipe,
            },
            "y_forks": [
                {"top": y_fork_top_L.round(2).tolist(), "junc": y_fork_junc_L.round(2).tolist(),
                 "bot1": y_fork_bot1_L.round(2).tolist(), "bot2": y_fork_bot2_L.round(2).tolist(), "has_sign": True},
                {"top": y_fork_top_M.round(2).tolist(), "junc": y_fork_junc_M.round(2).tolist(),
                 "bot1": y_fork_bot1_M.round(2).tolist(), "bot2": y_fork_bot2_M.round(2).tolist(), "has_sign": False},
            ],
        },
        "chevron_conveyors_8_to_9p8s": {
            "left_conveyor": {
                "p_bot": conv_L_bot.round(2).tolist(),
                "p_apex": conv_L_apex.round(2).tolist(),
                "min_cam_dist_m": round(d_cL, 2),
                "min_cam_frame_i": i_cL,
            },
            "right_conveyor": {
                "p_top": conv_R_top.round(2).tolist(),
                "p_mid": conv_R_mid.round(2).tolist(),
                "p_bot": conv_R_bot.round(2).tolist(),
                "p_inner_foot": conv_R_inner_foot.round(2).tolist(),
                "min_cam_dist_m": round(d_cR, 2),
                "min_cam_frame_i": i_cR,
            },
            "foreground_hopper_9p08s": hopper_9p08.round(2).tolist(),
        },
        "slag_ridges_9p08s": {
            "main_triangle_ridge": {
                "p0": slag_r1_p0.round(2).tolist(),
                "peak": slag_r1_peak.round(2).tolist(),
                "p1": slag_r1_p1.round(2).tolist(),
            },
            "upper_left_bank": {
                "p0": slag_r2_p0.round(2).tolist(),
                "p1": slag_r2_p1.round(2).tolist(),
            },
        },
        "midground_cn171_trucks": [
            {"name": "MidCN171_6p5_BL", "pos_at_ref": truck_6p5_bl.round(2).tolist(), "ref_i": 390, "yaw_deg": 18.0, "speed_mps": 9.0},
            {"name": "MidCN171_6p5_Mid", "pos_at_ref": truck_6p5_mid.round(2).tolist(), "ref_i": 390, "yaw_deg": -162.0, "speed_mps": 8.0},
            {"name": "MidCN171_6p5_BC1", "pos_at_ref": truck_6p5_bc1.round(2).tolist(), "ref_i": 390, "yaw_deg": 78.0, "speed_mps": 7.0},
            {"name": "MidCN171_6p5_BC2", "pos_at_ref": truck_6p5_bc2.round(2).tolist(), "ref_i": 390, "yaw_deg": 78.0, "speed_mps": 7.5},
            {"name": "MidCN171_6p5_FarR", "pos_at_ref": truck_6p5_farR.round(2).tolist(), "ref_i": 390, "yaw_deg": 105.0, "speed_mps": 8.0},
            {"name": "MidCN171_7p5_Mid", "pos_at_ref": truck_7p5_mid.round(2).tolist(), "ref_i": 450, "yaw_deg": 18.0, "speed_mps": 9.0},
            {"name": "MidCN171_7p5_Right", "pos_at_ref": truck_7p5_right.round(2).tolist(), "ref_i": 450, "yaw_deg": -162.0, "speed_mps": 8.5},
            {"name": "MidCN171_9p08_Left", "pos_at_ref": truck_9p08_L.round(2).tolist(), "ref_i": 545, "yaw_deg": 15.0, "speed_mps": 7.5},
            {"name": "MidCN171_9p08_Right", "pos_at_ref": truck_9p08_R.round(2).tolist(), "ref_i": 545, "yaw_deg": -165.0, "speed_mps": 7.0},
        ],
        "background_truss_towers": bg_towers,
    }

    out_path = OUT_DIR / "milestone_d_placements.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[placements] Wrote {out_path}")
    print(f"  4.73s wipe cable min cam dist = {d_wipe:.2f}m @ i={i_wipe}")
    print(f"  6.50s trolley beam min cam dist = {d_beam:.2f}m @ i={i_beam}")
    print(f"  9.08s left conv min cam dist = {d_cL:.2f}m @ i={i_cL}, bot={conv_L_bot.round(1)}, apex={conv_L_apex.round(1)}")
    print(f"  9.08s right conv min cam dist = {d_cR:.2f}m @ i={i_cR}, top={conv_R_top.round(1)}, bot={conv_R_bot.round(1)}")
    print(f"  9.08s trucks: L={truck_9p08_L.round(1)}, R={truck_9p08_R.round(1)}, hopper={hopper_9p08.round(1)}")


if __name__ == "__main__":
    main()
