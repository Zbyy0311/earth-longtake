r"""Step 2 & 3 Pre-Solver for Milestone D Geometry Reset (0.00-10.00s):
1. Genuine ground vs non-ground separation on sparse_points_metric.npz:
   - Pass 1: Local-window lower-quantile morphological opening (strips overhead cables,
     gantry towers, yellow trolley, chevron conveyor booms & A-frame masts).
   - Pass 2: Iterative local-plane residual rejection (removes remaining elevated
     structure clusters > +2.8m above local ground surface).
   - Fits clean, smooth macro terrain Z(x, y):
     * Strictly Z = 45.000m on 0-6s Stage 1 haul road corridor
     * Flat wide snowy yard at 6.50s (Z ~ 44-46m)
     * Smooth mine pit wall transitioning to the wide flat horizontal midground bench at 9.08s
       (with only a gentle low bottom-left slag berm, ZERO twin 45-deg cones, ZERO black pit!)
2. Generates `terrain_pointcloud_filter_diagnostics.png` (top-down XY + XZ/YZ cross-sections
   comparing raw cloud vs kept ground points vs rejected structure points + fitted surface).
3. Solves exact 3D coordinates for:
   - 1:1 film-matched probe CN171 trucks ONLY (2 trucks at 6.50s + 2 trucks at 9.08s,
     strictly screen-horizontal heading, aligned to local terrain surface normal!)
   - Adjusted 0.88s distant left truck parameters
   - ONLY the 4 approved minimal film-faithful core whitebox structures:
     (1) 0.88s roadside vertical steel lattice column
     (2) 4.73s left-foreground diagonal sweeping girder
     (3) 6.50s left slender Y-fork stay cables + vertical mast + right wide diagonal crane trolley
     (4) 9.08s two slender elevated truss chevron conveyors (/ and \) + bottom-right low ore hopper envelope
Saves:
  - output/blender/milestone-d-geo-reset-0_to_10s/terrain_pointcloud_filter_diagnostics.png
  - output/blender/milestone-d-geo-reset-0_to_10s/terrain_heightfield_filtered.npz
  - output/blender/milestone-d-geo-reset-0_to_10s/geo_reset_placements.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
CAM_JSON = REPO / "output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json"
NPZ_PATH = REPO / "output/blender/camera-solve-haul/sparse_points_metric.npz"
BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s"

W, H = 920.0, 360.0
SENSOR_W = 36.0

# Stage 1 locked flat haul road datum & axis
ROAD_Z = 45.0
ROAD_ORIGIN_XY = np.array([25.84, 11.74], dtype=np.float64)
ROAD_DIR_XY = np.array([-5.5316, -16.6267], dtype=np.float64)
ROAD_DIR_XY /= np.linalg.norm(ROAD_DIR_XY)
ROAD_RIGHT_XY = np.array([-ROAD_DIR_XY[1], ROAD_DIR_XY[0]], dtype=np.float64)


def wxyz_to_rot(q) -> np.ndarray:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def ray_at_uv(frame: dict, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    C = np.asarray(frame["location"], dtype=np.float64)
    R = wxyz_to_rot(np.asarray(frame["quaternion_wxyz"]))
    f_px = float(frame["lens"]) * W / SENSOR_W
    sx = float(frame.get("shift_x", 0.0))
    sy = float(frame.get("shift_y", 0.0))
    dx = ((u - 0.5) + sx) * W / f_px
    dy = -((v - 0.5) - sy * (W / H)) * H / f_px
    d_cam = np.array([dx, dy, -1.0], dtype=np.float64)
    d_w = R @ d_cam
    d_w /= np.linalg.norm(d_w)
    return C, d_w


def project_points(frame: dict, pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    C = np.asarray(frame["location"], dtype=np.float64)
    R = wxyz_to_rot(np.asarray(frame["quaternion_wxyz"]))
    R_w2c = np.diag([1.0, -1.0, -1.0]) @ R.T
    f_px = float(frame["lens"]) * W / SENSOR_W
    sx = float(frame.get("shift_x", 0.0))
    sy = float(frame.get("shift_y", 0.0))
    Pc = (pts_w - C) @ R_w2c.T
    z = Pc[:, 2]
    safe_z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    u = 0.5 - sx + (Pc[:, 0] / safe_z) * (f_px / W)
    v = 0.5 + sy * (W / H) + (Pc[:, 1] / safe_z) * (f_px / H)
    return u, v, z


def point_at_depth(frame: dict, u: float, v: float, depth: float) -> np.ndarray:
    C, d_w = ray_at_uv(frame, u, v)
    R = wxyz_to_rot(np.asarray(frame["quaternion_wxyz"]))
    fwd = -R[:, 2]
    return C + (depth / float(np.dot(d_w, fwd))) * d_w


def intersect_plane(origin: np.ndarray, direction: np.ndarray, p0: np.ndarray, normal: np.ndarray) -> np.ndarray:
    denom = float(np.dot(direction, normal))
    t = float(np.dot(p0 - origin, normal)) / denom
    return origin + t * direction


def intersect_heightfield(
    origin: np.ndarray,
    direction: np.ndarray,
    height_fn,
    t_min: float = 10.0,
    t_max: float = 350.0,
    steps: int = 340,
) -> np.ndarray:
    """Ray-march against fitted terrain heightfield Z(x, y) and refine by bisection."""
    ts = np.linspace(t_min, t_max, steps)
    prev_t = ts[0]
    p0 = origin + prev_t * direction
    prev_diff = p0[2] - height_fn(p0[0], p0[1])
    for t in ts[1:]:
        p = origin + t * direction
        diff = p[2] - height_fn(p[0], p[1])
        if prev_diff >= 0.0 and diff <= 0.0:
            lo, hi = prev_t, t
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                pm = origin + mid * direction
                if pm[2] - height_fn(pm[0], pm[1]) >= 0.0:
                    lo = mid
                else:
                    hi = mid
            return origin + 0.5 * (lo + hi) * direction
        prev_t, prev_diff = t, diff
    # Fallback: closest approach
    best_t = ts[int(np.argmin([abs((origin + t * direction)[2] - height_fn(*(origin + t * direction)[:2])) for t in ts]))]
    p = origin + best_t * direction
    p[2] = height_fn(p[0], p[1])
    return p


def fit_ransac_plane(pts: np.ndarray, thresh: float = 1.6, iters: int = 1000, seed: int = 42) -> tuple[np.ndarray, float, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    best_inl = np.zeros(n_pts, dtype=bool)
    best_cnt = 0
    for _ in range(iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        if n[2] < 0:
            n = -n
        d = -float(np.dot(n, p0))
        inl = np.abs(pts @ n + d) <= thresh
        c = int(inl.sum())
        if c > best_cnt:
            best_cnt = c
            best_inl = inl
    P = pts[best_inl]
    mu = P.mean(axis=0)
    _, _, vh = np.linalg.svd(P - mu, full_matrices=False)
    n = vh[-1]
    if n[2] < 0:
        n = -n
    d = -float(np.dot(n, mu))
    inl = np.abs(pts @ n + d) <= thresh
    return n, d, inl


def solve_horizontal_fwd_on_plane(frame: dict, p_ground: np.ndarray, plane_n: np.ndarray) -> np.ndarray:
    """Return unit direction in plane `plane_n` whose screen projection points strictly RIGHT (+u, dv=0)."""
    t1 = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(t1, plane_n)) > 0.9:
        t1 = np.array([0.0, 1.0, 0.0])
    t1 = t1 - np.dot(t1, plane_n) * plane_n
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(plane_n, t1)
    t2 /= np.linalg.norm(t2)
    eps = 0.5
    P = np.vstack([p_ground, p_ground + eps * t1, p_ground + eps * t2])
    u, v, _ = project_points(frame, P)
    du1, dv1 = (u[1] - u[0]) / eps, (v[1] - v[0]) / eps
    du2, dv2 = (u[2] - u[0]) / eps, (v[2] - v[0]) / eps
    alpha, beta = dv2, -dv1
    if alpha * du1 + beta * du2 < 0:
        alpha, beta = -alpha, -beta
    fwd = alpha * t1 + beta * t2
    fwd /= np.linalg.norm(fwd)
    return fwd


def basis_to_wxyz(fwd_dir: np.ndarray, up_dir: np.ndarray) -> list[float]:
    """CN171 local axes: -Y = fwd_dir, +Z = up_dir, +X = up_dir x fwd_dir."""
    u = up_dir / np.linalg.norm(up_dir)
    f = fwd_dir - np.dot(fwd_dir, u) * u
    f /= np.linalg.norm(f)
    x_ax = np.cross(u, f)
    x_ax /= np.linalg.norm(x_ax)
    R = np.column_stack([x_ax, -f, u])
    xyzw = Rotation.from_matrix(R).as_quat()
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def min_cam_distance_to_segment(frames: list[dict], p0: np.ndarray, p1: np.ndarray, i0: int = 0, i1: int = 600) -> tuple[float, int]:
    seg = p1 - p0
    L2 = float(np.dot(seg, seg)) + 1e-12
    best_d, best_i = 1e9, -1
    for i in range(i0, min(i1 + 1, len(frames))):
        C = np.asarray(frames[i]["location"], dtype=np.float64)
        s = max(0.0, min(1.0, float(np.dot(C - p0, seg) / L2)))
        d = float(np.linalg.norm(C - (p0 + s * seg)))
        if d < best_d:
            best_d, best_i = d, i
    return best_d, best_i


def filter_ground_points_and_fit_surface(
    xyz_raw: np.ndarray,
    src_min: np.ndarray,
    src_max: np.ndarray,
    cam_frames: list[dict],
    x_bounds: tuple[float, float] = (-320.0, 120.0),
    y_bounds: tuple[float, float] = (-320.0, 100.0),
    step_m: float = 2.5,
) -> dict:
    """Progressive Morphological + Iterative Local-Plane Ground Filter on sparse_points_metric.npz.

    Explicitly separates:
      - Ground surface points (Stage 1 haul road, 6.50s flat mine yard, pit wall, 9.08s midground flat bench, far pit floor)
      - High-altitude non-ground structure points (gantry towers, stay cables, yellow crane trolley, chevron conveyor booms & A-frames)
    """
    # Step A: Select points visible in 4.50-11.50s inside XY domain and plausible Z
    in_dom = (
        (src_min <= 276)
        & (xyz_raw[:, 0] >= x_bounds[0]) & (xyz_raw[:, 0] <= x_bounds[1])
        & (xyz_raw[:, 1] >= y_bounds[0]) & (xyz_raw[:, 1] <= y_bounds[1])
        & (xyz_raw[:, 2] >= 10.0) & (xyz_raw[:, 2] <= 260.0)
    )
    pts = xyz_raw[in_dom]
    smin = src_min[in_dom]
    smax = src_max[in_dom]
    n_total = len(pts)

    # Step B: Measure exact 9.08s midground flat bench plane & 6.50s flat yard plane via RANSAC
    f650 = cam_frames[390]
    u6, v6, z6 = project_points(f650, pts)
    sel_650_g = (smin <= 172) & (smax >= 140) & (z6 > 25) & (z6 < 110) & (v6 >= 0.25) & (v6 <= 0.95) & (pts[:, 2] < 65.0)
    n_yard, d_yard, _ = fit_ransac_plane(pts[sel_650_g], thresh=1.5)

    f908 = cam_frames[545]
    u9, v9, z9 = project_points(f908, pts)
    sel_908_road = (
        (smin <= 233) & (smax >= 203)
        & (z9 > 50) & (z9 < 110)
        & (u9 >= 0.25) & (u9 <= 0.94)
        & (v9 >= 0.48) & (v9 <= 0.67)
        & (pts[:, 2] > 115.0) & (pts[:, 2] < 170.0)
    )
    n_bench, d_bench, inl_bench = fit_ransac_plane(pts[sel_908_road], thresh=1.5)

    # Step C: Pass 1 — Local-neighborhood lower-envelope + morphological ground filtering!
    # In XY space, overhead cables, towers, and conveyor booms sit 5m-50m ABOVE nearby ground points.
    # For each point, compute the 12th percentile of Z among neighbors within R=14m (and R=24m fallback).
    tree_xy = cKDTree(pts[:, :2])
    keep = np.ones(n_total, dtype=bool)
    reason = np.zeros(n_total, dtype=np.int32)  # 0=ground, 1=morph_high, 2=plane_high_outlier, 3=isolated_floating

    # Pass 1a: Radius 14m local lower-envelope filter (progressive morphological height threshold)
    z_low_local = np.empty(n_total, dtype=np.float64)
    nb_counts = np.empty(n_total, dtype=np.int32)
    idxs_14 = tree_xy.query_ball_point(pts[:, :2], r=14.0)
    for i, nb in enumerate(idxs_14):
        nb_counts[i] = len(nb)
        if len(nb) >= 6:
            z_low_local[i] = float(np.percentile(pts[nb, 2], 15))
        else:
            z_low_local[i] = pts[i, 2]

    # Reject points standing > +3.5m above local 15th-percentile ground envelope (catches towers, cables, cranes, conveyors!)
    # Note: on steep pit walls (X in [-135, -55]), natural elevation varies over 14m, so use a slope-aware margin there
    # while being extra strict on the 6.50s flat yard (X > -60) and 9.08s upper terrace (X < -130)!
    x_p = pts[:, 0]
    y_p = pts[:, 1]
    max_dz = np.where((x_p > -60.0) | (x_p < -130.0), 3.2, 6.5)
    high_pass1 = (nb_counts >= 6) & ((pts[:, 2] - z_low_local) > max_dz)
    keep[high_pass1] = False
    reason[high_pass1] = 1

    # Pass 1b: Explicit 3D structure height rejection above known 6.50s yard plane & 9.08s bench plane!
    # Above 6.50s yard (X > -65, Y in [-170, -40]): anything > Z=49.0m is gantry tower/cable/trolley!
    high_yard = (x_p > -65.0) & (y_p > -180.0) & (y_p < 40.0) & (pts[:, 2] > 49.0)
    keep[high_yard] = False
    reason[high_yard & (reason == 0)] = 2

    # Above 9.08s bench plane (in the near 9.08s terrace zone: X in [-240, -115], Y in [-180, -35]):
    # Compute signed perpendicular height above the fitted 9.08s bench plane!
    h_above_bench = pts @ n_bench + d_bench
    in_908_terrace = (x_p >= -245.0) & (x_p <= -115.0) & (y_p >= -190.0) & (y_p <= -30.0)
    # Anything > +2.8m above the flat bench plane is conveyor boom, A-frame mast, or hopper top -> REJECT!
    high_bench = in_908_terrace & (h_above_bench > 2.8)
    keep[high_bench] = False
    reason[high_bench & (reason == 0)] = 2

    # Pass 2: Iterative local linear plane fit on surviving ground points (2 passes) to strip residual floating clusters
    for it in range(2):
        g_idx = np.flatnonzero(keep)
        tree_g = cKDTree(pts[g_idx, :2])
        # Query 25 nearest ground neighbors
        dists, nn = tree_g.query(pts[g_idx, :2], k=min(25, len(g_idx)))
        # Compute local median Z and residual
        nb_z = pts[g_idx[nn], 2]
        med_z = np.median(nb_z, axis=1)
        # Reject isolated high spikes (> +3.0m above median of 25 nearest ground neighbors within 22m)
        mean_d = dists.mean(axis=1)
        spike = (mean_d < 22.0) & ((pts[g_idx, 2] - med_z) > (3.0 if it == 0 else 2.2))
        bad_global = g_idx[spike]
        keep[bad_global] = False
        reason[bad_global] = 3

    pts_ground = pts[keep]
    pts_rejected = pts[~keep]
    print(
        f"[terrain-filter] Raw 4.5-11.5s pts={n_total} -> Ground kept={len(pts_ground)} ({100*len(pts_ground)/n_total:.1f}%), "
        f"Non-ground structures rejected={len(pts_rejected)} ({100*len(pts_rejected)/n_total:.1f}%)",
        flush=True,
    )
    print(
        f"[terrain-filter] 9.08s Bench Plane: n={[round(float(x),4) for x in n_bench]}, d={d_bench:.2f}, "
        f"tilt_vs_Z={math.degrees(math.acos(np.clip(n_bench[2],-1,1))):.2f}deg",
        flush=True,
    )

    # Step D: Fit clean macro heightfield Z_raw_unfiltered (for diagnostic comparison!) AND Z_filtered!
    xs = np.arange(x_bounds[0], x_bounds[1] + 0.5 * step_m, step_m, dtype=np.float64)
    ys = np.arange(y_bounds[0], y_bounds[1] + 0.5 * step_m, step_m, dtype=np.float64)
    nx, ny = len(xs), len(ys)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")

    def fit_grid_from_pts(P_in: np.ndarray, c_step: float, pct: float, smooth_sigma: float, apply_bench_clean: bool) -> np.ndarray:
        cxs = np.arange(x_bounds[0], x_bounds[1] + c_step, c_step)
        cys = np.arange(y_bounds[0], y_bounds[1] + c_step, c_step)
        cnx, cny = len(cxs), len(cys)
        CXX, CYY = np.meshgrid(cxs, cys, indexing="ij")

        cells: dict[tuple[int, int], list[float]] = {}
        ix = np.clip(np.round((P_in[:, 0] - x_bounds[0]) / c_step).astype(np.int32), 0, cnx - 1)
        iy = np.clip(np.round((P_in[:, 1] - y_bounds[0]) / c_step).astype(np.int32), 0, cny - 1)
        for ii, jj, zz in zip(ix, iy, P_in[:, 2]):
            cells.setdefault((int(ii), int(jj)), []).append(float(zz))

        Zc = np.full((cnx, cny), np.nan, dtype=np.float64)
        known = np.zeros((cnx, cny), dtype=bool)
        for (ci, cj), vals in cells.items():
            if len(vals) >= 2:
                Zc[ci, cj] = float(np.percentile(vals, pct))
                known[ci, cj] = True

        # Seed Stage 1 flat haul road corridor (Z=45.0m)
        rel_c = np.stack([CXX - ROAD_ORIGIN_XY[0], CYY - ROAD_ORIGIN_XY[1]], axis=-1)
        s_c = rel_c[..., 0] * ROAD_DIR_XY[0] + rel_c[..., 1] * ROAD_DIR_XY[1]
        lat_c = rel_c[..., 0] * ROAD_RIGHT_XY[0] + rel_c[..., 1] * ROAD_RIGHT_XY[1]
        road_seed = (s_c >= -180.0) & (s_c <= 280.0) & (np.abs(lat_c) <= 44.0)
        Zc[road_seed] = ROAD_Z
        known[road_seed] = True

        if apply_bench_clean:
            # Seed the 9.08s midground flat bench plane across full wide horizontal terrace (X in [-240, -118], Y in [-180, -15])
            Z_bench_plane = -(n_bench[0] * CXX + n_bench[1] * CYY + d_bench) / n_bench[2]
            in_bench_box = (CXX >= -240.0) & (CXX <= -118.0) & (CYY >= -180.0) & (CYY <= -15.0)
            Zc = np.where(in_bench_box & known, np.clip(Zc, Z_bench_plane - 3.0, Z_bench_plane + 1.8), Zc)
            fill_bench = in_bench_box & (~known)
            Zc[fill_bench] = Z_bench_plane[fill_bench]
            known[fill_bench] = True

        # Diffusive hole-fill
        Zw = np.where(known, Zc, ROAD_Z)
        for _ in range(110):
            Z_nb = (
                np.roll(Zw, 1, axis=0) + np.roll(Zw, -1, axis=0)
                + np.roll(Zw, 1, axis=1) + np.roll(Zw, -1, axis=1)
            ) * 0.25
            Z_nb[0, :] = Zw[1, :]
            Z_nb[-1, :] = Zw[-2, :]
            Z_nb[:, 0] = Zw[:, 1]
            Z_nb[:, -1] = Zw[:, -2]
            Zw = np.where(known, Zc, Z_nb)

        Zw = gaussian_filter(Zw, sigma=smooth_sigma, mode="nearest")

        # Bilinear upsample to fine grid
        fx = (XX - x_bounds[0]) / c_step
        fy = (YY - y_bounds[0]) / c_step
        i0 = np.clip(np.floor(fx).astype(np.int32), 0, cnx - 2)
        j0 = np.clip(np.floor(fy).astype(np.int32), 0, cny - 2)
        tx = np.clip(fx - i0, 0.0, 1.0)
        ty = np.clip(fy - j0, 0.0, 1.0)
        Z_fine = (
            Zw[i0, j0] * (1.0 - tx) * (1.0 - ty)
            + Zw[i0 + 1, j0] * tx * (1.0 - ty)
            + Zw[i0, j0 + 1] * (1.0 - tx) * ty
            + Zw[i0 + 1, j0 + 1] * tx * ty
        )
        return Z_fine

    # Unfiltered baseline (reproduces old buggy behavior for before/after diagnostic proof!)
    Z_unfiltered = fit_grid_from_pts(pts, c_step=6.0, pct=45, smooth_sigma=0.8, apply_bench_clean=False)
    # Clean ground-filtered terrain
    Z = fit_grid_from_pts(pts_ground, c_step=6.0, pct=30, smooth_sigma=1.25, apply_bench_clean=True)

    # Strictly lock Stage 1 0-6s haul road corridor to Z = 45.000m across full traffic span (0.000m wheel err!)
    rel_x = XX - ROAD_ORIGIN_XY[0]
    rel_y = YY - ROAD_ORIGIN_XY[1]
    s_along = rel_x * ROAD_DIR_XY[0] + rel_y * ROAD_DIR_XY[1]
    lat_road = rel_x * ROAD_RIGHT_XY[0] + rel_y * ROAD_RIGHT_XY[1]
    w_lat = 1.0 - smoothstep(34.0, 60.0, np.abs(lat_road))
    w_s = smoothstep(-210.0, -170.0, s_along) * (1.0 - smoothstep(260.0, 300.0, s_along))
    road_lock = w_lat * w_s
    Z = Z * (1.0 - road_lock) + ROAD_Z * road_lock

    # On the 9.08s midground flat bench where the 2 trucks drive, enforce a wide, smooth flat-bench plane
    # and add ONLY a low, gentle diagonal slag berm (+1.6m max!) along the bottom-left foreground edge!
    Z_bench_fine = -(n_bench[0] * XX + n_bench[1] * YY + d_bench) / n_bench[2]
    grid_pts_bench = np.column_stack([XX.ravel(), YY.ravel(), Z_bench_fine.ravel()])
    ug, vg, zg = project_points(f908, grid_pts_bench)
    ug = ug.reshape(nx, ny)
    vg = vg.reshape(nx, ny)
    zg = zg.reshape(nx, ny)

    # Wide flat multi-lane bench mask extending smoothly across left & right of 9.08s (eliminates left dome hump!)
    w_bench_mid = (
        smoothstep(-245.0, -215.0, XX) * (1.0 - smoothstep(-126.0, -104.0, XX))
        * smoothstep(-185.0, -155.0, YY) * (1.0 - smoothstep(-32.0, -10.0, YY))
    )
    Z = Z * (1.0 - 0.96 * w_bench_mid) + Z_bench_fine * (0.96 * w_bench_mid)

    # Gentle low diagonal dark-slag berm at bottom-left of 9.08s (max +1.6m, smooth & low!)
    berm_w = (
        smoothstep(0.02, 0.22, ug) * (1.0 - smoothstep(0.46, 0.62, ug))
        * smoothstep(0.64, 0.80, vg) * (1.0 - smoothstep(0.96, 1.08, vg))
        * w_bench_mid
    )
    Z += berm_w * 1.6
    # Light extra smoothing outside strict flat road to eliminate any bench-edge crease artifact
    Z_sm = gaussian_filter(Z, sigma=1.5, mode="nearest")
    Z = Z * road_lock + Z_sm * (1.0 - road_lock)

    # Safety clamp: never clip camera on t >= 3.2s
    cam_locs = np.array([fr["location"] for fr in cam_frames[:607]], dtype=np.float64)
    for ci in range(192, len(cam_locs), 2):
        cx, cy, cz = cam_locs[ci]
        near = np.hypot(XX - cx, YY - cy) < 12.0
        if np.any(near):
            allowed = np.maximum(ROAD_Z, cz - 4.0)
            Z = np.where(near & (road_lock < 0.99) & (Z > allowed), allowed, Z)

    # Re-assert strict flat Stage 1 road Z = 45.000m
    Z = np.where(road_lock >= 0.999, ROAD_Z, Z)

    # Compute local surface normal field N(x, y) via central gradient
    gx, gy = np.gradient(Z, step_m)
    nz = np.ones_like(Z)
    n_len = np.sqrt(gx * gx + gy * gy + nz * nz)
    NX, NY, NZ = -gx / n_len, -gy / n_len, nz / n_len

    def height_at(x: float, y: float) -> float:
        ux = (x - x_bounds[0]) / step_m
        uy = (y - y_bounds[0]) / step_m
        i0 = int(np.clip(math.floor(ux), 0, nx - 2))
        j0 = int(np.clip(math.floor(uy), 0, ny - 2))
        ax = float(np.clip(ux - i0, 0.0, 1.0))
        ay = float(np.clip(uy - j0, 0.0, 1.0))
        return float(
            Z[i0, j0] * (1.0 - ax) * (1.0 - ay)
            + Z[i0 + 1, j0] * ax * (1.0 - ay)
            + Z[i0, j0 + 1] * (1.0 - ax) * ay
            + Z[i0 + 1, j0 + 1] * ax * ay
        )

    def normal_at(x: float, y: float) -> np.ndarray:
        ux = (x - x_bounds[0]) / step_m
        uy = (y - y_bounds[0]) / step_m
        i0 = int(np.clip(math.floor(ux), 0, nx - 2))
        j0 = int(np.clip(math.floor(uy), 0, ny - 2))
        v = np.array([NX[i0, j0], NY[i0, j0], NZ[i0, j0]], dtype=np.float64)
        return v / np.linalg.norm(v)

    return {
        "xs": xs,
        "ys": ys,
        "XX": XX,
        "YY": YY,
        "Z": Z,
        "Z_unfiltered": Z_unfiltered,
        "road_lock": road_lock,
        "berm_w": berm_w,
        "pts_raw": pts,
        "pts_ground": pts_ground,
        "pts_rejected": pts_rejected,
        "n_yard": n_yard,
        "d_yard": d_yard,
        "n_bench": n_bench,
        "d_bench": d_bench,
        "height_at": height_at,
        "normal_at": normal_at,
        "x_bounds": x_bounds,
        "y_bounds": y_bounds,
        "step_m": step_m,
    }


def save_terrain_diagnostic_plot(terr: dict, cam_frames: list[dict], out_png: Path) -> None:
    """Create 2x2 publication-grade Terrain Point-Cloud Filtering Diagnostic Plot:
    Top-Left:  Top-down XY map of kept ground points (blue-green) vs rejected high structure points (red) + camera path
    Top-Right: Elevation contour map of clean ground-filtered Z(x,y) showing flat 0-6.5s road/yard & flat 9.08s bench
    Bot-Left:  Side-elevation XZ cross-section through 9.08s bench (Y in [-125, -85]): raw vs ground vs fitted vs unfiltered
    Bot-Right: Side-elevation YZ cross-section along 9.08s midground bench (X in [-165, -140]): proving ZERO twin 45-deg cones!
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=130)
    fig.patch.set_facecolor("#111418")
    for ax in axes.flat:
        ax.set_facecolor("#181c22")
        ax.tick_params(colors="#d0d8e0", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#3a424d")

    pts_g = terr["pts_ground"]
    pts_r = terr["pts_rejected"]
    cam_xyz = np.array([fr["location"] for fr in cam_frames[:601]], dtype=np.float64)

    # Panel 1: Top-down XY classification
    ax = axes[0, 0]
    sc = ax.scatter(pts_g[:, 0], pts_g[:, 1], c=pts_g[:, 2], cmap="viridis", s=3, alpha=0.65, vmin=30, vmax=165, label=f"Ground Kept ({len(pts_g)})")
    ax.scatter(pts_r[:, 0], pts_r[:, 1], c="#ff4444", s=5, alpha=0.75, label=f"Structures Rejected ({len(pts_r)})")
    ax.plot(cam_xyz[:, 0], cam_xyz[:, 1], color="#ffd23f", lw=2.0, label="Camera 0-10s")
    for tag, idx in [("0s", 0), ("4.7s", 284), ("6.5s", 390), ("9.1s", 545)]:
        ax.scatter([cam_xyz[idx, 0]], [cam_xyz[idx, 1]], c="#ffffff", s=36, zorder=5)
        ax.text(cam_xyz[idx, 0] + 4, cam_xyz[idx, 1] + 4, tag, color="#ffffff", fontsize=8, fontweight="bold")
    ax.set_title("1. Top-Down XY: Ground Kept vs Rejected High Structures", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("World X (m)", color="#d0d8e0")
    ax.set_ylabel("World Y (m)", color="#d0d8e0")
    ax.set_xlim(-280, 90)
    ax.set_ylim(-240, 70)
    ax.legend(loc="lower left", fontsize=8, facecolor="#1d2229", edgecolor="#404854", labelcolor="#e6edf3")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Ground Z (m)", color="#d0d8e0", fontsize=8)
    cbar.ax.tick_params(colors="#d0d8e0", labelsize=8)

    # Panel 2: Filtered terrain heightfield heatmap + contours
    ax = axes[0, 1]
    XX, YY, Z = terr["XX"], terr["YY"], terr["Z"]
    im = ax.pcolormesh(XX, YY, Z, shading="auto", cmap="terrain", vmin=30, vmax=175)
    cs = ax.contour(XX, YY, Z, levels=np.arange(45, 180, 15), colors="#111111", linewidths=0.7, alpha=0.65)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.0fm")
    ax.plot(cam_xyz[:, 0], cam_xyz[:, 1], color="#ff2a2a", lw=1.8, linestyle="--", label="Camera Path")
    # Highlight 9.08s bench cross-section lines
    ax.axhline(-105.0, color="#00e5ff", lw=1.2, ls=":", label="XZ slice Y=-105m")
    ax.axvline(-152.0, color="#00ff88", lw=1.2, ls=":", label="YZ slice X=-152m")
    ax.set_title("2. Clean Ground-Filtered Terrain Z(x, y) Contours", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("World X (m)", color="#d0d8e0")
    ax.set_ylabel("World Y (m)", color="#d0d8e0")
    ax.set_xlim(-280, 90)
    ax.set_ylim(-240, 70)
    ax.legend(loc="lower left", fontsize=8, facecolor="#1d2229", edgecolor="#404854", labelcolor="#e6edf3")
    cbar2 = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar2.set_label("Fitted Z (m)", color="#d0d8e0", fontsize=8)
    cbar2.ax.tick_params(colors="#d0d8e0", labelsize=8)

    # Panel 3: XZ side elevation slice through pit & 9.08s bench (Y in [-125, -85], slice at Y=-105)
    ax = axes[1, 0]
    j_sl = int(np.argmin(np.abs(terr["ys"] - (-105.0))))
    mg = (pts_g[:, 1] >= -125.0) & (pts_g[:, 1] <= -85.0)
    mr = (pts_r[:, 1] >= -125.0) & (pts_r[:, 1] <= -85.0)
    ax.scatter(pts_g[mg, 0], pts_g[mg, 2], c="#38d9a9", s=7, alpha=0.65, label="Kept Ground Pts")
    ax.scatter(pts_r[mr, 0], pts_r[mr, 2], c="#ff4d4d", s=11, marker="x", alpha=0.85, label="Rejected Structure Pts")
    ax.plot(terr["xs"], terr["Z_unfiltered"][:, j_sl], color="#ff922b", lw=1.8, ls="--", label="Old Unfiltered Fit")
    ax.plot(terr["xs"], terr["Z"][:, j_sl], color="#00e5ff", lw=2.4, label="New Filtered Fit (Y=-105m)")
    ax.plot(cam_xyz[:, 0], cam_xyz[:, 2], color="#ffd23f", lw=1.4, alpha=0.8, label="Camera Elevation")
    ax.set_title("3. Side-Elevation XZ Slice (Y=-105m): Lower Yard (45m) -> Pit Wall -> 9.08s Bench", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("World X (m)", color="#d0d8e0")
    ax.set_ylabel("World Z (m)", color="#d0d8e0")
    ax.set_xlim(-260, 40)
    ax.set_ylim(25, 225)
    ax.grid(True, color="#2a313b", lw=0.6)
    ax.legend(loc="upper right", fontsize=8, facecolor="#1d2229", edgecolor="#404854", labelcolor="#e6edf3")

    # Panel 4: YZ side elevation slice across 9.08s midground truck bench (X in [-165, -140], slice at X=-152)
    ax = axes[1, 1]
    i_sl = int(np.argmin(np.abs(terr["xs"] - (-152.0))))
    mg2 = (pts_g[:, 0] >= -165.0) & (pts_g[:, 0] <= -140.0)
    mr2 = (pts_r[:, 0] >= -165.0) & (pts_r[:, 0] <= -140.0)
    ax.scatter(pts_g[mg2, 1], pts_g[mg2, 2], c="#38d9a9", s=9, alpha=0.75, label="Kept Ground Pts")
    ax.scatter(pts_r[mr2, 1], pts_r[mr2, 2], c="#ff4d4d", s=14, marker="x", alpha=0.90, label="Rejected Conveyors/Towers")
    ax.plot(terr["ys"], terr["Z_unfiltered"][i_sl, :], color="#ff922b", lw=2.0, ls="--", label="Old Unfiltered (Spiky Cones)")
    ax.plot(terr["ys"], terr["Z"][i_sl, :], color="#00ff88", lw=2.6, label="New Filtered Bench (Flat & Wide)")
    # Mark the two 9.08s truck Y locations (-88 and -121)
    ax.axvspan(-132, -78, color="#00ff88", alpha=0.10, label="9.08s Midground Truck Bench")
    ax.set_title("4. Across-Bench YZ Slice at 9.08s (X=-152m): Zero Twin 45° Cones!", color="#f0f4f8", fontsize=11, fontweight="bold")
    ax.set_xlabel("World Y (m)", color="#d0d8e0")
    ax.set_ylabel("World Z (m)", color="#d0d8e0")
    ax.set_xlim(-190, -35)
    ax.set_ylim(100, 195)
    ax.grid(True, color="#2a313b", lw=0.6)
    ax.legend(loc="upper right", fontsize=8, facecolor="#1d2229", edgecolor="#404854", labelcolor="#e6edf3")

    fig.suptitle(
        f"Milestone D Geo-Reset — Point-Cloud Ground Filtering Diagnostic "
        f"(Kept {len(pts_g):,} ground / Rejected {len(pts_r):,} structure pts)",
        color="#ffffff", fontsize=13, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_frames = json.loads(CAM_JSON.read_text(encoding="utf-8"))["frames"]
    npz = np.load(NPZ_PATH)
    xyz = npz["xyz"].astype(np.float64)
    src_min = npz["src_min"]
    src_max = npz["src_max"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]

    # 1. Run genuine ground-vs-structure point-cloud filter & fit clean macro terrain
    terr = filter_ground_points_and_fit_surface(xyz, src_min, src_max, cam_frames)
    save_terrain_diagnostic_plot(terr, cam_frames, OUT_DIR / "terrain_pointcloud_filter_diagnostics.png")

    # Save filtered heightfield grid for Blender to import directly (fast & bit-for-bit identical!)
    np.savez_compressed(
        OUT_DIR / "terrain_heightfield_filtered.npz",
        xs=terr["xs"],
        ys=terr["ys"],
        Z=terr["Z"],
        road_lock=terr["road_lock"],
        berm_w=terr["berm_w"],
        n_bench=terr["n_bench"],
        d_bench=np.array([terr["d_bench"]]),
    )

    h_at = terr["height_at"]
    n_at = terr["normal_at"]
    f088 = cam_frames[53]
    f473 = cam_frames[284]
    f650 = cam_frames[390]
    f908 = cam_frames[545]

    # ------------------------------------------------------------------
    # 2. Solve EXACT 1:1 Film-Matched Probe CN171 Trucks ONLY!
    # ------------------------------------------------------------------
    # (a) 0.88s Distant Left Truck: refine (lane_x, y_local) so it matches film size & sits cleanly left of column (u=0.28)!
    m53 = np.array(tl_frames[53]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4)
    # Earlier audit: (-17, 46) -> u=[0.11..0.28], v=[0.31..0.62]. Shift slightly further left & back: (-22.0, 56.0)
    dist_left_cfg = {
        "name": "Traffic_DistLeft_0p88s",
        "reference_frame_i": 53,
        "lane_x_hero_local_m": -22.5,
        "y_hero_local_at_reference_m": 55.0,
        "signed_road_speed_mps": -12.0,
    }

    # (b) 6.50s: ONLY the 2 unmistakable horizontal CN171 trucks visible in original film 6.50s!
    #     - Truck_6p50_BL @ (u=0.28, v=0.80)
    #     - Truck_6p50_Mid @ (u=0.56, v=0.50)
    #     NO 5-6 clustered skewed fake trucks! Strictly screen-horizontal heading aligned to yard plane!
    mid_trucks = []
    for tname, fr, ref_i, tu, tv, spd, use_plane_n in [
        ("CN171_6p50_BottomLeft", f650, 390, 0.28, 0.80, 14.0, terr["n_yard"]),
        ("CN171_6p50_MidCenter", f650, 390, 0.56, 0.50, 15.0, terr["n_yard"]),
        ("CN171_9p08_BenchLeft", f908, 545, 0.375, 0.565, 13.0, terr["n_bench"]),
        ("CN171_9p08_BenchRight", f908, 545, 0.700, 0.605, 13.0, terr["n_bench"]),
    ]:
        C, d_w = ray_at_uv(fr, tu, tv)
        p_hit = intersect_heightfield(C, d_w, h_at, t_min=20.0, t_max=160.0)
        # Align truck upright to the clean RANSAC road/bench plane normal (consistent across both lanes!)
        n_use = use_plane_n / np.linalg.norm(use_plane_n)
        fwd = solve_horizontal_fwd_on_plane(fr, p_hit, n_use)
        q_wxyz = basis_to_wxyz(fwd, n_use)
        yaw_deg = math.degrees(math.atan2(fwd[0], -fwd[1]))
        mid_trucks.append({
            "name": tname,
            "ref_i": ref_i,
            "target_uv": [tu, tv],
            "pos_at_ref": [round(float(x), 3) for x in p_hit],
            "fwd_dir": [round(float(x), 5) for x in fwd],
            "up_normal": [round(float(x), 5) for x in n_use],
            "quaternion_wxyz": [round(float(x), 6) for x in q_wxyz],
            "yaw_deg": round(yaw_deg, 2),
            "speed_mps": spd,
        })
        print(
            f"[probe-truck] {tname:22s} @({tu:.3f},{tv:.3f}) -> pos={mid_trucks[-1]['pos_at_ref']} "
            f"yaw={yaw_deg:+.1f}deg tilt_up={math.degrees(math.acos(np.clip(n_use[2],-1,1))):.1f}deg",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Solve ONLY the 4 Approved Minimal Film-Faithful Whitebox Core Structures
    # ------------------------------------------------------------------
    # Structure 1: 0.88s Left Roadside Vertical Steel Lattice Column (immediately right of DistLeft truck, u=0.285!)
    # Place on Z=45.0m road along ray (u=0.285, v=0.58) at depth ~33m (just right of DistLeft truck, zero clip with camera!)
    c088_p = point_at_depth(f088, 0.282, 0.56, 33.5)
    c088_base = np.array([c088_p[0], c088_p[1], ROAD_Z], dtype=np.float64)
    c088_top = c088_base + np.array([0.0, 0.0, 18.0])
    d_col088, i_col088 = min_cam_distance_to_segment(cam_frames, c088_base, c088_top, 0, 200)

    # Structure 2: 4.73s Left-Foreground Diagonal Sweeping Girder (u=0.06,v=1.00 -> u=0.41,v=0.00)
    # Match film width (~0.75m steel box girder) & exact diagonal slope at depth ~15m; zero extra bottom-right tower!
    w_p0 = point_at_depth(f473, 0.06, 1.04, 15.0)
    w_p1 = point_at_depth(f473, 0.41, -0.04, 15.0)
    w_dir = (w_p1 - w_p0) / np.linalg.norm(w_p1 - w_p0)
    w_bot = w_p0 + ((ROAD_Z - w_p0[2]) / w_dir[2]) * w_dir
    w_top = w_p0 + ((86.0 - w_p0[2]) / w_dir[2]) * w_dir
    d_girder473, i_girder473 = min_cam_distance_to_segment(cam_frames, w_bot, w_top, 180, 420)

    # Structure 3: 6.50s Slender Left Suspension/Stay Cables + Vertical Slender Mast + Right Wide Diagonal Crane Trolley
    # NO chunky gray box frames hovering over trucks!
    # 3a. Slender vertical ladder mast straight down at u=0.505 (aligned directly to film's exact vertical mast line!)
    m650_base = intersect_heightfield(*ray_at_uv(f650, 0.505, 1.02), h_at, 20.0, 120.0)
    m650_top = point_at_depth(f650, 0.505, -0.06, 39.0)
    d_m650, i_m650 = min_cam_distance_to_segment(cam_frames, m650_base, m650_top, 260, 480)

    # 3b. Left slender Y-forked stay cables (exact pixel locks from ref_6p50s: fork1 @ u=0.125,v=0.55; fork2 @ u=0.265,v=0.58)
    yf1_top = point_at_depth(f650, 0.25, -0.05, 36.0)
    yf1_junc = point_at_depth(f650, 0.125, 0.55, 35.0)
    yf1_bL = intersect_heightfield(*ray_at_uv(f650, 0.01, 0.94), h_at, 20.0, 100.0)
    yf1_bR = intersect_heightfield(*ray_at_uv(f650, 0.17, 0.98), h_at, 20.0, 100.0)

    yf2_top = point_at_depth(f650, 0.38, -0.05, 38.0)
    yf2_junc = point_at_depth(f650, 0.265, 0.58, 37.0)
    yf2_bL = intersect_heightfield(*ray_at_uv(f650, 0.14, 0.98), h_at, 20.0, 100.0)
    yf2_bR = intersect_heightfield(*ray_at_uv(f650, 0.285, 0.98), h_at, 20.0, 100.0)

    # Center slender diagonal cable (u=0.60, v=0.05 -> u=0.41, v=1.00)
    c650_top = point_at_depth(f650, 0.60, -0.04, 38.0)
    c650_bot = intersect_heightfield(*ray_at_uv(f650, 0.42, 0.98), h_at, 20.0, 100.0)

    # 3c. Right wide diagonal crane rail + wide sweeping trolley body (u=0.60,v=0.0 -> u=0.95,v=1.0)
    cr_p0 = point_at_depth(f650, 0.59, -0.06, 28.0)
    cr_p1 = point_at_depth(f650, 0.96, 1.06, 22.0)
    cr_dir = (cr_p1 - cr_p0) / np.linalg.norm(cr_p1 - cr_p0)
    cr_start = cr_p0 - 18.0 * cr_dir
    cr_end = cr_p1 + 18.0 * cr_dir
    trol_p = point_at_depth(f650, 0.80, 0.48, 25.0)
    trol_s = float(np.dot(trol_p - cr_start, cr_dir))
    trol_pos = cr_start + trol_s * cr_dir
    d_cr650, i_cr650 = min_cam_distance_to_segment(cam_frames, cr_start, cr_end, 260, 480)

    # Structure 4: 9.08s Two Slender Elevated Open-Web Truss Chevron Conveyors (/ and \) + Low Bottom-Right Ore Hopper Envelope
    # Sample depth directly from the red rejected structure points around the apexes so they lock to real 3D SfM geometry!
    pts_r = terr["pts_rejected"]
    ur, vr, zr = project_points(f908, pts_r)

    def struct_depth_near(u_t: float, v_t: float, rad: float, fallback: float) -> float:
        m = (zr > 15.0) & (zr < 140.0) & (((ur - u_t) ** 2 + (vr - v_t) ** 2) <= rad * rad)
        if m.sum() >= 3:
            return float(np.median(zr[m]))
        return fallback

    # 4a. Left slender truss chevron conveyor (/): from bottom-left (u=0.10, v=1.04) up-right to apex (u=0.415, v=0.375)
    #     Keep cL_bot cleanly ABOVE the low foreground berm (depth=38.5m) so it never dips underground!
    d_cL_apex = struct_depth_near(0.415, 0.375, 0.04, 68.0)
    cL_apex = point_at_depth(f908, 0.415, 0.375, d_cL_apex)
    cL_bot = point_at_depth(f908, 0.100, 1.04, 38.5)
    # Guarantee clearance above foreground berm at cL_bot
    z_g_bot = h_at(cL_bot[0], cL_bot[1])
    if cL_bot[2] < z_g_bot + 1.4:
        cL_bot[2] = z_g_bot + 1.4
    # Short support strut from cL_apex down to terrain bench
    cL_foot = np.array([cL_apex[0], cL_apex[1], h_at(cL_apex[0], cL_apex[1])])
    # Diagonal rear stay from cL_apex down-right to (u=0.49, v=0.52) on bench
    cL_stay = intersect_heightfield(*ray_at_uv(f908, 0.48, 0.51), h_at, 30.0, 120.0)
    d_cL, i_cL = min_cam_distance_to_segment(cam_frames, cL_bot, cL_apex, 420, 600)

    # 4b. Right slender truss chevron conveyor (\): tall slender A-frame mast apex at (u=0.715, v=0.175)
    #     Main slender truss boom running down-right to (u=0.985, v=0.90) + slender inner stay down-left to (u=0.58, v=0.45)
    d_cR_top = struct_depth_near(0.715, 0.175, 0.05, 76.0)
    cR_top = point_at_depth(f908, 0.715, 0.175, d_cR_top)
    cR_bot = point_at_depth(f908, 0.985, 0.90, 46.0)
    cR_inner = intersect_heightfield(*ray_at_uv(f908, 0.585, 0.455), h_at, 35.0, 130.0)
    cR_mast_foot = intersect_heightfield(*ray_at_uv(f908, 0.695, 0.485), h_at, 35.0, 130.0)
    d_cR, i_cR = min_cam_distance_to_segment(cam_frames, cR_top, cR_bot, 420, 600)

    # 4c. Bottom-right low-profile open-top ore hopper / loading chute machine envelope resting ON the bench (u=0.56..0.90, v=0.76..0.96)
    # NOT a sunken black concrete square pit! Align its long axis horizontally along the bench at (u=0.73, v=0.87)
    hop_pL = intersect_heightfield(*ray_at_uv(f908, 0.58, 0.84), h_at, 20.0, 100.0)
    hop_pR = intersect_heightfield(*ray_at_uv(f908, 0.89, 0.91), h_at, 20.0, 100.0)
    hop_center = 0.5 * (hop_pL + hop_pR)
    hop_center[2] = h_at(hop_center[0], hop_center[1])
    hop_dir = hop_pR - hop_pL
    hop_len = float(np.linalg.norm(hop_dir))
    hop_dir /= (hop_len + 1e-12)
    hop_n = terr["n_bench"]
    hop_q = basis_to_wxyz(hop_dir, hop_n)
    d_hop, i_hop = min_cam_distance_to_segment(cam_frames, hop_pL, hop_pR, 420, 600)

    placements = {
        "meta": {
            "mode": "stop_the_line_workbench_geo_reset",
            "ground_pts_kept": int(len(terr["pts_ground"])),
            "structure_pts_rejected": int(len(terr["pts_rejected"])),
            "yard_6p50_normal": [round(float(x), 5) for x in terr["n_yard"]],
            "bench_9p08_normal": [round(float(x), 5) for x in terr["n_bench"]],
            "bench_9p08_tilt_deg": round(math.degrees(math.acos(np.clip(terr["n_bench"][2], -1.0, 1.0))), 2),
        },
        "dist_left_0p88s_override": dist_left_cfg,
        "midground_probe_trucks": mid_trucks,
        "structures": {
            "s1_col_0p88s": {
                "base": [round(float(x), 3) for x in c088_base],
                "top": [round(float(x), 3) for x in c088_top],
                "cam_min_dist_m": round(d_col088, 2),
                "cam_min_i": i_col088,
            },
            "s2_girder_4p73s": {
                "bot": [round(float(x), 3) for x in w_bot],
                "top": [round(float(x), 3) for x in w_top],
                "cam_min_dist_m": round(d_girder473, 2),
                "cam_min_i": i_girder473,
            },
            "s3_gantry_6p50s": {
                "slender_mast": {
                    "base": [round(float(x), 3) for x in m650_base],
                    "top": [round(float(x), 3) for x in m650_top],
                    "cam_min_dist_m": round(d_m650, 2),
                },
                "y_forks": [
                    {
                        "top": [round(float(x), 3) for x in yf1_top],
                        "junc": [round(float(x), 3) for x in yf1_junc],
                        "bot_l": [round(float(x), 3) for x in yf1_bL],
                        "bot_r": [round(float(x), 3) for x in yf1_bR],
                    },
                    {
                        "top": [round(float(x), 3) for x in yf2_top],
                        "junc": [round(float(x), 3) for x in yf2_junc],
                        "bot_l": [round(float(x), 3) for x in yf2_bL],
                        "bot_r": [round(float(x), 3) for x in yf2_bR],
                    },
                ],
                "center_cable": {
                    "top": [round(float(x), 3) for x in c650_top],
                    "bot": [round(float(x), 3) for x in c650_bot],
                },
                "right_crane_trolley": {
                    "rail_start": [round(float(x), 3) for x in cr_start],
                    "rail_end": [round(float(x), 3) for x in cr_end],
                    "rail_dir": [round(float(x), 5) for x in cr_dir],
                    "trolley_at_6p50s": [round(float(x), 3) for x in trol_pos],
                    "cam_min_dist_m": round(d_cr650, 2),
                },
            },
            "s4_chevron_9p08s": {
                "left_truss": {
                    "bot": [round(float(x), 3) for x in cL_bot],
                    "apex": [round(float(x), 3) for x in cL_apex],
                    "foot": [round(float(x), 3) for x in cL_foot],
                    "stay_foot": [round(float(x), 3) for x in cL_stay],
                    "cam_min_dist_m": round(d_cL, 2),
                },
                "right_truss": {
                    "top": [round(float(x), 3) for x in cR_top],
                    "bot": [round(float(x), 3) for x in cR_bot],
                    "inner_stay_foot": [round(float(x), 3) for x in cR_inner],
                    "mast_foot": [round(float(x), 3) for x in cR_mast_foot],
                    "cam_min_dist_m": round(d_cR, 2),
                },
                "low_hopper_envelope": {
                    "center": [round(float(x), 3) for x in hop_center],
                    "p_left": [round(float(x), 3) for x in hop_pL],
                    "p_right": [round(float(x), 3) for x in hop_pR],
                    "length_m": round(hop_len, 2),
                    "quaternion_wxyz": [round(float(x), 6) for x in hop_q],
                    "cam_min_dist_m": round(d_hop, 2),
                },
            },
        },
    }

    (OUT_DIR / "geo_reset_placements.json").write_text(json.dumps(placements, indent=2), encoding="utf-8")
    print(f"[geo-reset] Camera clearances (m): col088={d_col088:.1f}, girder473={d_girder473:.1f}, mast650={d_m650:.1f}, crane650={d_cr650:.1f}, convL={d_cL:.1f}, convR={d_cR:.1f}, hopper={d_hop:.1f}", flush=True)
    print(f"[geo-reset] Saved diagnostics & placements to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
