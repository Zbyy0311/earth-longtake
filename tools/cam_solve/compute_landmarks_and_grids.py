"""Compute exact metric 3D coordinates for:
  - 5 Tiered Ground Reference Grids fitted directly to high-stability sparse 3D points per zone
  - 7 Core 3D Landmark Crosshair Rigs (Main Haul Road, 9s Chevron Apex, 11s Pit Floor,
    12.5-14.1s Midground Excavator, 14.1-14.9s Stepped Rotunda & Cantilever,
    15.5-17.0s Triple Bucket Wheel, 19.5-22.5s Elevated Corridor Axis)
  - Evenly-distributed subset of ~3,000 high-stability 3D sparse track points for Blender verification.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "output" / "blender" / "camera-solve-haul"
CAM_JSON = OUT_DIR / "solved_camera_haul_0_to_25p25s.json"
PTS_NPZ = OUT_DIR / "sparse_points_metric.npz"
BRIDGE_JSON = REPO_ROOT / "output/bridge/v2-full-cam-r7/layout_timeline.json"

WIDTH, HEIGHT = 920.0, 360.0
ASPECT = WIDTH / HEIGHT
SENSOR_W = 36.0
FPS_60 = 60.0


def wxyz_to_rot(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def project_pts(cam: dict, pts: np.ndarray):
    loc = np.asarray(cam["location"], dtype=np.float64)
    R = wxyz_to_rot(cam["quaternion_wxyz"])
    rel = pts - loc
    ex = rel @ R[:, 0]
    ey = rel @ R[:, 1]
    ez = rel @ (-R[:, 2])
    focal = float(cam["lens"]) / SENSOR_W
    cx = 0.5 - float(cam.get("shift_x", 0.0))
    cy = 0.5 + float(cam.get("shift_y", 0.0)) * ASPECT
    valid = ez > 1.0
    u = np.full(len(pts), -1.0, dtype=np.float64)
    v = np.full(len(pts), -1.0, dtype=np.float64)
    u[valid] = cx + (ex[valid] / ez[valid]) * focal
    v[valid] = cy - (ey[valid] / ez[valid]) * focal * ASPECT
    return u, v, ez


def cam_ray(cam: dict, u_norm: float, v_norm: float):
    loc = np.asarray(cam["location"], dtype=np.float64)
    R = wxyz_to_rot(cam["quaternion_wxyz"])
    focal = float(cam["lens"]) / SENSOR_W
    cx = 0.5 - float(cam.get("shift_x", 0.0))
    cy = 0.5 + float(cam.get("shift_y", 0.0)) * ASPECT
    ex = (u_norm - cx) / focal
    ey = -(v_norm - cy) / (focal * ASPECT)
    d = (-R[:, 2]) + ex * R[:, 0] + ey * R[:, 1]
    d /= np.linalg.norm(d)
    return loc, d


def triangulate_rays(cams: list[dict], obs: list[tuple[int, float, float]]) -> tuple[np.ndarray, float]:
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for idx, u, v in obs:
        o, d = cam_ray(cams[idx], u, v)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    pt = np.linalg.solve(A, b)
    errs = []
    for idx, u, v in obs:
        uu, vv, ez = project_pts(cams[idx], pt[None, :])
        if ez[0] > 0:
            errs.append(math.hypot((uu[0] - u) * WIDTH, (vv[0] - v) * HEIGHT))
    return pt, (float(max(errs)) if errs else 999.0)


def snap_sparse_cluster(cam: dict, pts_xyz: np.ndarray, src_min: np.ndarray, src_max: np.ndarray,
                        target_src: int, u_range: tuple[float, float], v_range: tuple[float, float],
                        depth_percentile: float = 40.0) -> np.ndarray:
    """Find robust 3D centroid of sparse track points visible around target_src inside (u_range, v_range)."""
    vis = (src_min <= target_src + 6) & (src_max >= target_src - 6)
    sub = pts_xyz[vis]
    u, v, ez = project_pts(cam, sub)
    in_box = (ez > 2.0) & (u >= u_range[0]) & (u <= u_range[1]) & (v >= v_range[0]) & (v <= v_range[1])
    if int(in_box.sum()) < 5:
        # Fallback: relax time filter
        sub = pts_xyz
        u, v, ez = project_pts(cam, sub)
        in_box = (ez > 2.0) & (u >= u_range[0]) & (u <= u_range[1]) & (v >= v_range[0]) & (v <= v_range[1])
    cand = sub[in_box]
    depths = ez[in_box]
    # Take foreground/main surface cluster around depth_percentile (+/- 20% depth band)
    d_ref = float(np.percentile(depths, depth_percentile))
    band = (depths >= d_ref * 0.78) & (depths <= d_ref * 1.25)
    chosen = cand[band] if int(band.sum()) >= 5 else cand
    return np.median(chosen, axis=0).astype(np.float64)


def fit_zone_grid(pts_xyz: np.ndarray, src_min: np.ndarray, src_max: np.ndarray,
                  cam_mid: dict, s0: int, s1: int, dist_thresh: float,
                  fixed_normal: np.ndarray | None = None, fixed_z: float | None = None,
                  cell_size: float = 20.0, extent_percentile: tuple[float, float] = (8.0, 92.0)) -> dict:
    """Fit a local RANSAC ground plane to sparse points visible in [s0, s1] and return grid basis + bounds."""
    mask = (src_max >= s0) & (src_min <= s1)
    P = pts_xyz[mask].astype(np.float64)
    cam_pos = np.asarray(cam_mid["location"], dtype=np.float64)
    # Remove extreme outliers by distance from median
    med = np.median(P, axis=0)
    rad = np.linalg.norm(P - med, axis=1)
    P = P[rad < np.percentile(rad, 93)]

    if fixed_normal is not None:
        n = fixed_normal / np.linalg.norm(fixed_normal)
        if fixed_z is not None:
            inl = np.abs(P[:, 2] - fixed_z) < dist_thresh
            Pin = P[inl] if int(inl.sum()) >= 20 else P
            origin = np.array([float(np.median(Pin[:, 0])), float(np.median(Pin[:, 1])), float(fixed_z)])
        else:
            d_med = -float(np.median(P @ n))
            inl = np.abs(P @ n + d_med) < dist_thresh
            Pin = P[inl] if int(inl.sum()) >= 20 else P
            origin = np.median(Pin, axis=0)
    else:
        rng = np.random.default_rng(s0 + s1)
        best = None
        for _ in range(2500):
            idx = rng.choice(len(P), 3, replace=False)
            nv = np.cross(P[idx[1]] - P[idx[0]], P[idx[2]] - P[idx[0]])
            nn = float(np.linalg.norm(nv))
            if nn < 1e-8:
                continue
            nv /= nn
            dv = -float(np.dot(nv, P[idx[0]]))
            inl = np.abs(P @ nv + dv) < dist_thresh
            if best is None or int(inl.sum()) > int(best.sum()):
                best = inl
        Pin = P[best]
        origin = np.mean(Pin, axis=0)
        _, _, Vt = np.linalg.svd(Pin - origin)
        n = Vt[2]
        if float(np.dot(n, cam_pos - origin)) < 0.0:
            n = -n

    # Construct orthonormal tangent basis (u_axis, v_axis, n) aligned with principal spread of Pin
    rel = Pin - origin
    rel_proj = rel - np.outer(rel @ n, n)
    _, _, Vtp = np.linalg.svd(rel_proj, full_matrices=False)
    u_axis = Vtp[0]
    u_axis -= np.dot(u_axis, n) * n
    u_axis /= np.linalg.norm(u_axis)
    v_axis = np.cross(n, u_axis)
    v_axis /= np.linalg.norm(v_axis)

    u_coords = rel_proj @ u_axis
    v_coords = rel_proj @ v_axis
    u_min, u_max = np.percentile(u_coords, extent_percentile)
    v_min, v_max = np.percentile(v_coords, extent_percentile)

    # Snap extents to clean multiples of cell_size
    u_min = math.floor(u_min / cell_size) * cell_size
    u_max = math.ceil(u_max / cell_size) * cell_size
    v_min = math.floor(v_min / cell_size) * cell_size
    v_max = math.ceil(v_max / cell_size) * cell_size

    # Cap huge grids so cells stay crisp & never clip close to neighboring cameras
    max_span = cell_size * 14
    if u_max - u_min > max_span:
        uc = 0.5 * (u_min + u_max)
        u_min, u_max = uc - 0.5 * max_span, uc + 0.5 * max_span
    if v_max - v_min > max_span:
        vc = 0.5 * (v_min + v_max)
        v_min, v_max = vc - 0.5 * max_span, vc + 0.5 * max_span

    return {
        "origin": [round(float(x), 3) for x in origin],
        "u_axis": [round(float(x), 6) for x in u_axis],
        "v_axis": [round(float(x), 6) for x in v_axis],
        "normal": [round(float(x), 6) for x in n],
        "u_range_m": [round(float(u_min), 2), round(float(u_max), 2)],
        "v_range_m": [round(float(v_min), 2), round(float(v_max), 2)],
        "cell_size_m": cell_size,
        "inlier_points": int(len(Pin)),
        "total_zone_points": int(len(P)),
        "plane_std_m": round(float(np.std((Pin - origin) @ n)), 3),
    }


def main() -> None:
    cam_data = json.loads(CAM_JSON.read_text(encoding="utf-8"))
    cams = cam_data["frames"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]
    npz = np.load(PTS_NPZ)
    pts_xyz = npz["xyz"].astype(np.float64)
    pts_rgb = npz["rgb"]
    pts_err = npz["error_px"]
    pts_tlen = npz["track_len"]
    src_min = npz["src_min"]
    src_max = npz["src_max"]
    n_corr = npz["corridor_plane_normal"].astype(np.float64)

    # 1. Fit 5 Tiered Ground Reference Grids
    grids = [
        {
            "name": "Grid_01_MainHaulRoad_Z45m",
            "color_rgba": [0.0, 0.90, 1.0, 1.0],
            "time_window_sec": [4.5, 8.5],
            **fit_zone_grid(
                pts_xyz, src_min, src_max, cams[330], 108, 195,
                dist_thresh=2.5, fixed_normal=np.array([0.0, 0.0, 1.0]), fixed_z=45.0,
                cell_size=12.0, extent_percentile=(5.0, 95.0),
            ),
        },
        {
            "name": "Grid_02_PitTerrace_9s_to_12s",
            "color_rgba": [0.22, 1.0, 0.30, 1.0],
            "time_window_sec": [8.5, 12.2],
            **fit_zone_grid(
                pts_xyz, src_min, src_max, cams[630], 204, 292,
                dist_thresh=14.0, cell_size=35.0, extent_percentile=(10.0, 90.0),
            ),
        },
        {
            "name": "Grid_03_ExcavatorRotunda_12s_to_15s",
            "color_rgba": [1.0, 0.88, 0.08, 1.0],
            "time_window_sec": [12.0, 15.2],
            **fit_zone_grid(
                pts_xyz, src_min, src_max, cams[820], 288, 364,
                dist_thresh=16.0, cell_size=35.0, extent_percentile=(12.0, 88.0),
            ),
        },
        {
            "name": "Grid_04_TripleWheelRidge_15p5s_to_18s",
            "color_rgba": [1.0, 0.25, 0.65, 1.0],
            "time_window_sec": [15.2, 18.2],
            **fit_zone_grid(
                pts_xyz, src_min, src_max, cams[990], 365, 434,
                dist_thresh=6.0, cell_size=14.0, extent_percentile=(10.0, 90.0),
            ),
        },
        {
            "name": "Grid_05_ElevatedCorridor_18p5s_to_24s",
            "color_rgba": [0.05, 1.0, 0.80, 1.0],
            "time_window_sec": [18.5, 24.2],
            **fit_zone_grid(
                pts_xyz, src_min, src_max, cams[1230], 450, 575,
                dist_thresh=3.5, fixed_normal=n_corr, cell_size=10.0, extent_percentile=(16.0, 84.0),
            ),
        },
    ]

    # 2. Compute 7 Core 3D Landmark Crosshairs
    # Landmark 1: Main Haul Road center near Hero at 4.73s (Z = 45.000m)
    m_hero_284 = np.asarray(tl_frames[284]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4)
    lm1_pos = np.array([float(m_hero_284[0, 3]), float(m_hero_284[1, 3]), 45.0])

    # Landmark 2: 9s Chevron Conveyor Apex — triangulate directly from 9s multi-frame tracks!
    lm2_pos, lm2_err = triangulate_rays(cams, [
        (525, 0.370, 0.250), (535, 0.405, 0.335), (545, 0.415, 0.370),
        (555, 0.402, 0.390), (565, 0.390, 0.405),
    ])
    # Snap/check against 9.08s sparse cluster if multi-frame observation had minor manual jitter
    lm2_sparse = snap_sparse_cluster(cams[545], pts_xyz, src_min, src_max, 218, (0.35, 0.48), (0.30, 0.45), depth_percentile=35.0)
    print(f"[lm] 9s Chevron Apex triangulated err={lm2_err:.1f}px pos={[round(x,1) for x in lm2_pos]} | sparse={[round(x,1) for x in lm2_sparse]}", flush=True)
    if lm2_err > 12.0:
        lm2_pos = lm2_sparse

    # Landmark 3: 11s Pit Floor (src=264, i=660) — center-lower pit floor sparse cluster
    lm3_pos = snap_sparse_cluster(cams[660], pts_xyz, src_min, src_max, 264, (0.38, 0.62), (0.52, 0.78), depth_percentile=45.0)

    # Landmark 4: 12.5-14.1s Midground Bucket-Wheel Excavator — triangulate tower/pivot across 12.50s..14.08s!
    lm4_pos, lm4_err = triangulate_rays(cams, [
        (750, 0.575, 0.450), (798, 0.535, 0.505), (845, 0.495, 0.510),
    ])
    lm4_sparse = snap_sparse_cluster(cams[750], pts_xyz, src_min, src_max, 300, (0.44, 0.64), (0.28, 0.52), depth_percentile=35.0)
    print(f"[lm] 12.5-14.1s Excavator triangulated err={lm4_err:.1f}px pos={[round(x,1) for x in lm4_pos]} | sparse={[round(x,1) for x in lm4_sparse]}", flush=True)
    if lm4_err > 15.0:
        lm4_pos = lm4_sparse

    # Landmark 5: 14.1-14.9s Stepped Circular Rotunda & Cantilever (right side of 14.08s, center-right of 14.87s)
    lm5_pos = snap_sparse_cluster(cams[845], pts_xyz, src_min, src_max, 338, (0.72, 0.96), (0.35, 0.78), depth_percentile=30.0)

    # Landmark 6: 15.5-17.0s Triple Bucket Wheel (center-upper at 16.50s, i=990, src=396)
    lm6_pos = snap_sparse_cluster(cams[990], pts_xyz, src_min, src_max, 396, (0.42, 0.76), (0.20, 0.55), depth_percentile=25.0)

    # Landmark 7: 19.5-22.5s Elevated Corridor Centerline Axis
    # Camera flies straight backward along the elevated corridor axis in 19.5-22.5s -> project onto corridor deck plane!
    lm7_mid = snap_sparse_cluster(cams[1230], pts_xyz, src_min, src_max, 492, (0.42, 0.58), (0.52, 0.74), depth_percentile=38.0)
    v_cam_corr = np.asarray(cams[1350]["location"]) - np.asarray(cams[1170]["location"])
    axis_dir = v_cam_corr - np.dot(v_cam_corr, n_corr) * n_corr
    axis_dir /= np.linalg.norm(axis_dir)

    landmarks = [
        {
            "name": "LM_01_MainHaulRoad",
            "label": "Main Haul Road (Z=45m)",
            "target_t_sec": 4.73,
            "target_i": 284,
            "position": [round(float(x), 3) for x in lm1_pos],
            "normal": [0.0, 0.0, 1.0],
            "radius_m": 16.0,
            "color_rgba": [0.0, 0.95, 1.0, 1.0],
        },
        {
            "name": "LM_02_9s_ChevronConveyorApex",
            "label": "9s Chevron Conveyor Apex",
            "target_t_sec": 9.08,
            "target_i": 545,
            "position": [round(float(x), 3) for x in lm2_pos],
            "normal": [0.0, 0.0, 1.0],
            "radius_m": 28.0,
            "color_rgba": [0.20, 1.0, 0.25, 1.0],
        },
        {
            "name": "LM_03_11s_PitFloor",
            "label": "11s Pit Floor",
            "target_t_sec": 11.00,
            "target_i": 660,
            "position": [round(float(x), 3) for x in lm3_pos],
            "normal": [0.0, 0.0, 1.0],
            "radius_m": 40.0,
            "color_rgba": [0.55, 1.0, 0.15, 1.0],
        },
        {
            "name": "LM_04_13s_MidgroundExcavator",
            "label": "12.5-14.1s Midground Excavator",
            "target_t_sec": 12.50,
            "target_i": 750,
            "position": [round(float(x), 3) for x in lm4_pos],
            "normal": [0.0, 0.0, 1.0],
            "radius_m": 48.0,
            "color_rgba": [1.0, 0.90, 0.05, 1.0],
        },
        {
            "name": "LM_05_14p5s_SteppedRotunda",
            "label": "14.1-14.9s Stepped Rotunda & Cantilever",
            "target_t_sec": 14.08,
            "target_i": 845,
            "position": [round(float(x), 3) for x in lm5_pos],
            "normal": [0.0, 0.0, 1.0],
            "radius_m": 32.0,
            "color_rgba": [1.0, 0.55, 0.0, 1.0],
        },
        {
            "name": "LM_06_16s_TripleBucketWheel",
            "label": "15.5-17.0s Triple Bucket Wheel",
            "target_t_sec": 16.50,
            "target_i": 990,
            "position": [round(float(x), 3) for x in lm6_pos],
            "normal": [0.0, 0.0, 1.0],
            "radius_m": 18.0,
            "color_rgba": [1.0, 0.18, 0.60, 1.0],
        },
        {
            "name": "LM_07_20p5s_ElevatedCorridorAxis",
            "label": "19.5-22.5s Elevated Corridor Axis",
            "target_t_sec": 20.50,
            "target_i": 1230,
            "position": [round(float(x), 3) for x in lm7_mid],
            "normal": [round(float(x), 6) for x in n_corr],
            "axis_dir": [round(float(x), 6) for x in axis_dir],
            "axis_half_length_m": 95.0,
            "radius_m": 14.0,
            "color_rgba": [0.05, 1.0, 0.85, 1.0],
        },
    ]

    # Verify projection of every landmark on its target anchor frame!
    print("\n--- 7 Core 3D Landmarks Verification ---")
    for lm in landmarks:
        ti = lm["target_i"]
        u, v, ez = project_pts(cams[ti], np.asarray(lm["position"])[None, :])
        lm["verified_proj_uv"] = [round(float(u[0]), 4), round(float(v[0]), 4)]
        lm["verified_depth_m"] = round(float(ez[0]), 1)
        print(f"  {lm['name']:36s} @ t={lm['target_t_sec']:5.2f}s: pos={lm['position']} -> uv=({u[0]:.3f},{v[0]:.3f}) depth={ez[0]:.1f}m", flush=True)

    # 3. Build evenly-sampled high-stability sparse point cloud (~3,200 points across all time windows) for Blender 3D markers
    selected_idx = set()
    for s_bin in range(108, 582, 12):
        in_bin = np.where((src_min <= s_bin + 12) & (src_max >= s_bin) & (pts_err <= 0.90) & (pts_tlen >= 5))[0]
        if len(in_bin) == 0:
            in_bin = np.where((src_min <= s_bin + 12) & (src_max >= s_bin))[0]
        # Rank by highest track length / lowest error
        score = pts_tlen[in_bin].astype(np.float64) / (pts_err[in_bin].astype(np.float64) + 0.15)
        top = in_bin[np.argsort(-score)[:110]]
        selected_idx.update(int(i) for i in top)
    sel = np.array(sorted(selected_idx), dtype=np.int32)
    print(f"\n[lm] Selected {len(sel)} evenly-distributed ultra-stable 3D track points for Blender verification", flush=True)

    np.savez_compressed(
        OUT_DIR / "sparse_points_display_subset.npz",
        xyz=pts_xyz[sel].astype(np.float32),
        rgb=pts_rgb[sel],
        error_px=pts_err[sel],
        track_len=pts_tlen[sel],
        src_min=src_min[sel],
        src_max=src_max[sel],
    )

    payload = {
        "grids": grids,
        "landmarks": landmarks,
        "display_sparse_point_count": int(len(sel)),
    }
    (OUT_DIR / "landmarks_and_grids.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[lm] Wrote {OUT_DIR / 'landmarks_and_grids.json'}", flush=True)


if __name__ == "__main__":
    main()
