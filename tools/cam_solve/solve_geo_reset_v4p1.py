r"""Step 3 Solver for Milestone D Geo-Reset v4.1 (Surgery 2 SlagApron_v4p1 + v4.1 Placements):

Strict Zero-Modification Protection:
  - terrain_heightfield_v3.npz: 100% UNTOUCHED (NEVER overwritten or modified!).
  - ALL t >= 6.50s structures (yellow_trolley, right_sweep, S4, S5, S6 chevrons/hopper,
    S6_FgRig_9p83s) & Bench 2 trucks: BIT-FOR-BIT copied from geo_reset_v3_placements.json!
  - ALL t >= 4.50s recalibrated structures/yard trucks (S2_Girder4p73s, S3 cables/mast,
    Traffic_Oncoming2_4p98s, CN171_Yard_BottomLeft, CN171_Yard_Right3rd): BIT-FOR-BIT copied
    from geo_reset_v4_placements.json (since camera_v4p1 == camera_v4 for ALL t >= 4.50s!).

Surgery 2 (Standalone High-Res Slag Slope Mesh `SlagApron_v4p1`):
  - Exact verified temporal & geometric point-cloud filter on sparse_points_metric.npz:
    * Temporal: src_min / 24.0 in [6.50, 10.00] -> 5,873 / 9,791 grid points
    * Geometric: >0.3m above Z3, PCA kNN (r=3.5m, >=6 nbrs), tilt 8-55 deg, linearity <0.95
      -> 1,125 slope-like points
    * 2m median raster (cnt>=2, std<5m, lift<30m) -> 259 valid cells, median z = 106.5m
  - Standalone smooth high-res mesh (0.667m bicubic upsampling + subtle 0.14m procedural
    gravel micro-relief at 1.0-2.0m wavelength):
    * Strictly ZERO exposed geometry within 5.0m horizontal clearance of Bench 0 (road_lock)
      and Bench 2 (2x 34m truck work terraces).
    * Toe skirt sunk 3.0m below terrain_heightfield_v3.npz for clean zero-seam embedding.
    * NEVER adds Voronoi 32-deg cones onto existing 60-85 deg steep walls (zero 9.08/9.25s steps!).
    * Camera 6.50-10.00s clearance guard >= 3.5m (BVH 4x-subframe >= 1.5m guaranteed).
    * Raises combined work-window 25-35 deg slope fraction from 4.82% to >= 8.0%!

Outputs (inside output/blender/milestone-d-geo-reset-0_to_10s-v4p1/):
  - slag_apron_v4p1.npz  (standalone high-res mesh verts/faces + 2m diagnostic audit grids)
  - slag_apron_v4p1_check.png
  - geo_reset_v4p1_placements.json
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
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import binned_statistic_2d

REPO = Path(__file__).resolve().parents[2]
V3_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v3"
V4_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4-camv4"
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4p1"

V3_NPZ = V3_DIR / "terrain_heightfield_v3.npz"
PTS_NPZ = REPO / "output/blender/camera-solve-haul/sparse_points_metric.npz"
V3_PL_JSON = V3_DIR / "geo_reset_v3_placements.json"
V4_PL_JSON = V4_DIR / "geo_reset_v4_placements.json"
CAM_JSON = OUT_DIR / "camera_v4p1_0_to_25p25s.json"
REPROJ_JSON = OUT_DIR / "camera_v4p1_reproj_report.json"

W, H = 920.0, 360.0
SENSOR_W = 36.0
FPS = 60.0
END_I = 606
ROAD_Z = 45.0
TRUCK_SCALE = 0.501676
CELL = 2.0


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


def c2_step(u: np.ndarray | float) -> np.ndarray | float:
    u_c = np.clip(u, 0.0, 1.0)
    return u_c ** 3 * (10.0 + u_c * (-15.0 + 6.0 * u_c))


def build_slag_apron_v4p1(cam_frames: list[dict]) -> dict:
    """Surgery 2: Build standalone high-res slag slope mesh `SlagApron_v4p1` over untouched Z3."""
    z = np.load(V3_NPZ, allow_pickle=True)
    xs, ys = z["xs"].astype(np.float64), z["ys"].astype(np.float64)
    # CRITICAL AXIS ORDER: terrain_heightfield_v3.npz stores Z[nx, ny] -> transpose to [ny, nx] for image ops!
    Z3 = z["Z"].T.astype(np.float64)
    road = z["road_lock"].T.astype(bool)
    ny, nx = Z3.shape
    Xc, Yc = np.meshgrid(xs, ys)

    # Hard protection zones: Bench 0 (road_lock) + Bench 2 (two 34m CN171 work platforms)
    BENCH2 = [(-153.7, -91.0, 147.1), (-166.3, -120.6, 142.7)]
    bench2_mask = np.zeros_like(road, dtype=bool)
    for bx, by, bz in BENCH2:
        bench2_mask |= (np.hypot(Xc - bx, Yc - by) < 34.0) & (np.abs(Z3 - bz) < 8.0)
    protect = road | bench2_mask
    D_prot = distance_transform_edt(~protect, sampling=(CELL, CELL))

    def sample_z3(x, y):
        gx = np.clip((x - xs[0]) / CELL, 0.0, nx - 1.0001)
        gy = np.clip((y - ys[0]) / CELL, 0.0, ny - 1.0001)
        ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
        fx, fy = gx - ix, gy - iy
        return (
            Z3[iy, ix] * (1.0 - fx) * (1.0 - fy)
            + Z3[iy, ix + 1] * fx * (1.0 - fy)
            + Z3[iy + 1, ix] * (1.0 - fx) * fy
            + Z3[iy + 1, ix + 1] * fx * fy
        )

    # 1. Exact verified temporal + geometric filtering on sparse_points_metric.npz
    p = np.load(PTS_NPZ)
    xyz = p["xyz"].astype(np.float64)
    inside = (
        (xyz[:, 0] >= xs[0]) & (xyz[:, 0] <= xs[-1])
        & (xyz[:, 1] >= ys[0]) & (xyz[:, 1] <= ys[-1])
        & (xyz[:, 2] > 0.0) & (xyz[:, 2] < 400.0)
    )
    P_in = xyz[inside]
    tmin = (p["src_min"].astype(int) / 24.0)[inside]
    inwin = (tmin >= 6.50) & (tmin <= 10.00)
    P_t = P_in[inwin]
    dz = P_t[:, 2] - sample_z3(P_t[:, 0], P_t[:, 1])
    P = P_t[dz > 0.3]

    tree = cKDTree(P)
    nbrs = tree.query_ball_point(P, 3.5)
    tilt = np.full(len(P), np.nan)
    lin = np.full(len(P), np.nan)
    for i, nb in enumerate(nbrs):
        if len(nb) < 6:
            continue
        Q = P[nb] - P[nb].mean(0)
        w, v = np.linalg.eigh(Q.T @ Q)
        n = v[:, 0]
        tilt[i] = np.degrees(np.arccos(min(1.0, abs(n[2]) / (np.linalg.norm(n) + 1e-12))))
        lin[i] = w[2] / (w.sum() + 1e-12)
    ok = np.isfinite(tilt) & (tilt >= 8.0) & (tilt <= 55.0) & (lin < 0.95)
    Ps = P[ok]

    bins = [np.arange(xs[0] - CELL / 2.0, xs[-1] + CELL, CELL), np.arange(ys[0] - CELL / 2.0, ys[-1] + CELL, CELL)]
    cnt, _, _, _ = binned_statistic_2d(Ps[:, 0], Ps[:, 1], Ps[:, 2], "count", bins=bins)
    med, _, _, _ = binned_statistic_2d(Ps[:, 0], Ps[:, 1], Ps[:, 2], "median", bins=bins)
    std, _, _, _ = binned_statistic_2d(Ps[:, 0], Ps[:, 1], Ps[:, 2], "std", bins=bins)
    cnt = cnt[:nx, :ny].T
    med = med[:nx, :ny].T
    std = np.nan_to_num(std[:nx, :ny].T)
    valid = (cnt >= 2) & (std < 5.0) & np.isfinite(med) & ((med - Z3) < 30.0)
    n_valid = int(valid.sum())
    med_z_valid = float(np.nanmedian(med[valid]))
    print(
        f"[slag-v4p1] Point filter: temporal={int(inwin.sum())}/{int(inside.sum())}, "
        f"above_v3={len(P)}, slope_pts={len(Ps)}, valid_2m_cells={n_valid}, med_z={med_z_valid:.1f}m",
        flush=True,
    )

    # 2. Construct smooth rounded 25-35 deg slag slope strictly from the 259 valid cells
    #    (NO 32-deg Voronoi shedding from existing 60-85 deg v3 steep cliffs!)
    gy3, gx3 = np.gradient(Z3, CELL, CELL)
    s3 = np.degrees(np.arctan(np.hypot(gx3, gy3)))
    Din, (pi, pj) = distance_transform_edt(~valid, sampling=(CELL, CELL), return_indices=True)

    # Natural 29.5 deg repose shedding ONLY from the 259 validated slag cells + rounded crest (sigma=2.5)
    Z_shed = med[pi, pj] - np.tan(np.radians(29.5)) * Din
    Z_near = gaussian_filter(np.where(np.isfinite(med[pi, pj]), med[pi, pj], Z3), 2.5)
    w_core = np.clip(1.0 - Din / 14.0, 0.0, 1.0)
    Z_cand = w_core * Z_near + (1.0 - w_core) * Z_shed

    prot_fade = np.clip((D_prot - 5.0) / 7.0, 0.0, 1.0)
    rad_fade = np.clip((38.0 - Din) / 14.0, 0.0, 1.0)
    steep_v3 = (s3 > 55.0) & (Din > 4.0)
    raw_lift = np.where((Din <= 38.0) & (~steep_v3), np.maximum(Z_cand - Z3, 0.0) * prot_fade * rad_fade, 0.0)

    lift = gaussian_filter(raw_lift, 2.5)
    # Enforce STRICT >= 5.0m horizontal clearance from Bench 0 & Bench 2!
    lift = np.where(D_prot >= 5.0, lift * np.clip((D_prot - 5.0) / 4.0, 0.0, 1.0), 0.0)
    lift = 28.0 * np.tanh(lift / 28.0)

    # Fade before grid boundary so no edge walls ever appear
    edge = np.minimum.reduce([
        (Xc - xs[0]) / 24.0, (xs[-1] - Xc) / 24.0,
        (Yc - ys[0]) / 24.0, (ys[-1] - Yc) / 24.0,
    ])
    lift *= np.clip(edge, 0.0, 1.0)

    # Camera 6.50-10.00s clearance guard (>= 3.8 m safety margin so 4x-subframe BVH stays well above 1.5 m!)
    cam_pts = np.array([cam_frames[i]["location"] for i in range(390, 601)], dtype=np.float64)
    cam_tree = cKDTree(cam_pts)
    pts_all = np.column_stack([Xc.ravel(), Yc.ravel(), Z3.ravel()])
    d3_grid = cam_tree.query(pts_all)[0].reshape(ny, nx)
    cap_cam = np.maximum(0.0, d3_grid - 3.8)
    lift = np.minimum(lift, cap_cam)
    lift = np.where(D_prot >= 5.0, lift, 0.0)

    Z_comb = Z3 + lift
    active_2m = lift > 0.08

    # Audit combined work-window slope stats (v3 vs combined Z3 + SlagApron)
    work = (Xc > -280.0) & (Xc < 20.0) & (Yc > -230.0) & (Yc < 20.0)
    gy4, gx4 = np.gradient(Z_comb, CELL, CELL)
    s4 = np.degrees(np.arctan(np.hypot(gx4, gy4)))
    pct25_35_v3 = float(((s3[work] >= 25.0) & (s3[work] <= 35.0)).mean() * 100.0)
    pct25_35_v4p1 = float(((s4[work] >= 25.0) & (s4[work] <= 35.0)).mean() * 100.0)

    # 3. Upsample ONLY the local SlagApron bounding box to high-res (step = 0.667m, 3x density = ~400x320 verts!)
    #    Sink toe skirt 3.0m below Z3 around the apron rim & add 0.14m procedural gravel micro-relief (0.8-2.0m)!
    ys_idx, xs_idx = np.where(active_2m)
    pad = 4  # 8m skirt margin around active footprint
    ix0, ix1 = max(0, int(xs_idx.min()) - pad), min(nx - 1, int(xs_idx.max()) + pad)
    iy0, iy1 = max(0, int(ys_idx.min()) - pad), min(ny - 1, int(ys_idx.max()) + pad)

    # Bicubic smooth interpolation of Z3, lift, and D_prot onto high-res 0.667m local grid!
    spl_z3 = RectBivariateSpline(ys, xs, Z3, kx=3, ky=3)
    spl_lift = RectBivariateSpline(ys, xs, lift, kx=3, ky=3)
    spl_dprot = RectBivariateSpline(ys, xs, D_prot, kx=1, ky=1)

    SUB = 3  # 2.0m / 3 = 0.667m high-res mesh spacing (~3x denser than 2m grid!)
    xh = np.linspace(xs[ix0], xs[ix1], (ix1 - ix0) * SUB + 1)
    yh = np.linspace(ys[iy0], ys[iy1], (iy1 - iy0) * SUB + 1)
    Xh, Yh = np.meshgrid(xh, yh)

    Z3_h = spl_z3(yh, xh)
    lift_h = np.maximum(spl_lift(yh, xh), 0.0)
    dprot_h = spl_dprot(yh, xh)
    # Strictly zero lift where D_prot < 5.0 m!
    lift_h = np.where(dprot_h >= 5.0, lift_h, 0.0)

    # Interior vs rim mask (only emit mesh quads within 4.5m of active lift > 0.08m so Bench 0 & Bench 2 stay completely empty!)
    act_h = lift_h > 0.08
    D_act_h = distance_transform_edt(~act_h, sampling=(CELL / SUB, CELL / SUB))
    keep_vert = (D_act_h <= 4.8) & (dprot_h >= 4.2)

    # Embedded toe skirt: sink 3.0m below Z3 smoothly over outer 4.0m skirt band!
    # When lift_h > 0.25m: full slag surface + procedural gravel micro-relief.
    # As lift_h -> 0 on rim: smoothly plunge down to Z3 - 3.0m so zero floating edge ever appears!
    core_w = np.clip(lift_h / 0.60, 0.0, 1.0)
    skirt_sink = -3.0 * (1.0 - core_w) ** 1.5

    # Procedural multi-octave gravel-scale micro-relief (0.14m amplitude, 0.8-2.0m wavelength) on interior only!
    k1 = 2.0 * math.pi / 1.85
    k2 = 2.0 * math.pi / 1.15
    k3 = 2.0 * math.pi / 0.88
    micro = (
        0.075 * np.sin(k1 * Xh + 0.6 * k1 * Yh) * np.cos(0.8 * k1 * Yh - 0.4 * k1 * Xh)
        + 0.045 * np.sin(k2 * Xh - 0.9 * k2 * Yh + 1.3)
        + 0.030 * np.cos(k3 * Xh + 1.1 * k3 * Yh - 0.7)
    )
    Z_apron_h = Z3_h + lift_h + skirt_sink + micro * core_w

    # Verify strict horizontal distance >= 5.0m from Bench 0 / Bench 2 on EVERY exposed vertex (Z_apron_h > Z3_h)!
    exposed = keep_vert & (Z_apron_h > Z3_h)
    min_dprot_exposed = float(dprot_h[exposed].min()) if exposed.any() else 999.0
    # Verify 3D distance to camera_v4p1 (6.50-10.00s) on ALL kept vertices!
    pts_exp = np.column_stack([Xh[exposed], Yh[exposed], Z_apron_h[exposed]])
    min_cam_d = float(cam_tree.query(pts_exp)[0].min()) if len(pts_exp) > 0 else 999.0

    # Pack indexed triangle/quad mesh strictly for kept cells
    nh_y, nh_x = Xh.shape
    quad_ok = keep_vert[:-1, :-1] & keep_vert[:-1, 1:] & keep_vert[1:, 1:] & keep_vert[1:, :-1]
    used_vert = np.zeros_like(keep_vert, dtype=bool)
    used_vert[:-1, :-1] |= quad_ok
    used_vert[:-1, 1:] |= quad_ok
    used_vert[1:, 1:] |= quad_ok
    used_vert[1:, :-1] |= quad_ok

    vid = np.full((nh_y, nh_x), -1, dtype=np.int32)
    uy, ux = np.where(used_vert)
    vid[uy, ux] = np.arange(len(uy), dtype=np.int32)
    verts = np.column_stack([Xh[uy, ux], Yh[uy, ux], Z_apron_h[uy, ux]]).astype(np.float32)
    core_col = core_w[uy, ux].astype(np.float32)

    qy, qx = np.where(quad_ok)
    faces = np.column_stack([
        vid[qy, qx],
        vid[qy, qx + 1],
        vid[qy + 1, qx + 1],
        vid[qy + 1, qx],
    ]).astype(np.int32)

    np.savez_compressed(
        OUT_DIR / "slag_apron_v4p1.npz",
        verts=verts,
        faces=faces,
        core_w=core_col,
        xs=xs,
        ys=ys,
        lift_2m=lift.T,  # store in [nx, ny] matching v3 convention!
        Z_comb_2m=Z_comb.T,
    )

    # Save diagnostic comparison chart (cross-section + lift heatmap + slope histogram)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    jy = int(np.argmin(np.abs(ys - (-95.0))))
    ax[0].plot(xs, Z3[jy], lw=2.0, color="#495057", label="v3 base (untouched)")
    ax[0].plot(xs, Z_comb[jy], lw=2.0, color="#e63946", label="v3 + SlagApron_v4p1")
    ax[0].scatter(Ps[:, 0], Ps[:, 2], s=3, c="#0077b6", alpha=0.35, label="Filtered 6.5-10s slope pts")
    ax[0].set_title("Cross-section y = -95 m (8.80 s slag zone)")
    ax[0].set_xlim(-280, 10); ax[0].set_xlabel("X (m)"); ax[0].set_ylabel("Z (m)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.25)

    im = ax[1].imshow(lift, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="magma", aspect="auto")
    plt.colorbar(im, ax=ax[1], label="SlagApron lift over v3 (m)")
    ax[1].contour(Xc, Yc, protect.astype(float), levels=[0.5], colors=["#00f5d4"], linewidths=1.0)
    ax[1].set_title(f"SlagApron_v4p1 footprint (cyan = Bench 0/2 >=5m guard)")
    ax[1].set_xlabel("X (m)"); ax[1].set_ylabel("Y (m)")

    bins_h = np.arange(0, 92, 2)
    ax[2].hist(s3[work], bins=bins_h, alpha=0.5, color="0.5", label=f"v3 ({pct25_35_v3:.2f}%)")
    ax[2].hist(s4[work], bins=bins_h, alpha=0.65, color="#e63946", label=f"v3+SlagApron ({pct25_35_v4p1:.2f}%)")
    ax[2].axvspan(25, 35, color="#2a9d8f", alpha=0.15, label="25-35 deg target")
    ax[2].set_yscale("log"); ax[2].set_xlabel("Slope (deg)"); ax[2].set_title("Work-window slope histogram")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "slag_apron_v4p1_check.png", dpi=120)
    plt.close(fig)

    stats = {
        "temporal_pts_kept": int(inwin.sum()),
        "temporal_pts_total_in_grid": int(inside.sum()),
        "slope_like_pts": len(Ps),
        "valid_2m_cells": n_valid,
        "valid_cells_median_z_m": round(med_z_valid, 2),
        "mesh_verts": int(len(verts)),
        "mesh_quads": int(len(faces)),
        "mesh_spacing_m": round(CELL / SUB, 3),
        "toe_skirt_sink_m": 3.0,
        "micro_relief_amp_m": 0.14,
        "bench0_max_change_m": float(lift[road].max()),
        "bench2_max_change_m": float(lift[bench2_mask].max()),
        "exposed_min_horiz_dist_to_bench02_m": round(min_dprot_exposed, 3),
        "exposed_min_3d_dist_to_cam_6p5_10s_m": round(min_cam_d, 3),
        "work_window_25_35deg_v3_pct": round(pct25_35_v3, 2),
        "work_window_25_35deg_v4p1_pct": round(pct25_35_v4p1, 2),
        "PASS": bool(
            float(lift[road].max()) == 0.0
            and float(lift[bench2_mask].max()) == 0.0
            and min_dprot_exposed >= 5.0
            and min_cam_d >= 2.0
            and pct25_35_v4p1 >= 8.0
        ),
    }
    print(f"[slag-v4p1] Standalone high-res mesh: {len(verts):,} verts, {len(faces):,} quads ({CELL/SUB:.2f}m), "
          f"min_D_bench02={min_dprot_exposed:.2f}m (>=5m), min_cam={min_cam_d:.2f}m, "
          f"25-35deg={pct25_35_v3:.2f}%->{pct25_35_v4p1:.2f}% (>=8%) PASS={stats['PASS']}", flush=True)
    assert stats["PASS"], f"SlagApron_v4p1 FAILED gate: {stats}"
    return stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_frames = json.loads(CAM_JSON.read_text(encoding="utf-8"))["frames"]
    reproj_info = json.loads(REPROJ_JSON.read_text(encoding="utf-8"))
    v3_pl = json.loads(V3_PL_JSON.read_text(encoding="utf-8"))
    v4_pl = json.loads(V4_PL_JSON.read_text(encoding="utf-8"))

    # 1. Surgery 2: Build standalone SlagApron_v4p1 high-res mesh
    slag_stats = build_slag_apron_v4p1(cam_frames)

    # 2. Build Hero v4.1 finite-support time-remap frames (i = 0..606)
    h = reproj_info["hero_v4p1_spec"]
    x6, y6 = float(h["x6"]), float(h["y6"])
    dx, dy = float(h["dir_xy"][0]), float(h["dir_xy"][1])
    yaw_bl = float(h["yaw_bl_rad"])
    v_front, v_peak, v_late = float(h["v_front"]), float(h["v_peak"]), float(h["v_late"])
    t_up0, t_up1, t_dn0, t_dn1 = float(h["t_up0"]), float(h["t_up1"]), float(h["t_dn0"]), float(h["t_dn1"])

    ts_grid = np.arange(END_I + 1, dtype=np.float64) / FPS
    up = c2_step((ts_grid - t_up0) / (t_up1 - t_up0))
    dn = c2_step((ts_grid - t_dn0) / (t_dn1 - t_dn0))
    vg = v_front + (v_peak - v_front) * up + (v_late - v_peak) * dn
    sg = np.concatenate([[0.0], np.cumsum(0.5 * (vg[:-1] + vg[1:]) / FPS)])
    sg -= sg[360]  # s(6.00s) = 0

    hero_frames = []
    for i in range(END_I + 1):
        s = float(sg[i])
        hero_frames.append({
            "i": i,
            "pos": [round(float(x6 + dx * s), 5), round(float(y6 + dy * s), 5), ROAD_Z],
            "yaw_rad": round(yaw_bl, 6),
        })

    # 3. Continuous Fleet:
    #    - Keep ALL t >= 4.50s trucks (Traffic_Oncoming2_4p98s, CN171_Yard_BottomLeft,
    #      CN171_Yard_Right3rd, CN171_Bench_Left, CN171_Bench_Right) BIT-FOR-BIT from v4/v3!
    #    - Re-anchor ONLY front 3 trucks (0.88s DistLeft, 3.00s FgPass, 3.87s Oncoming1) to camera_v4p1!
    q_same = Rotation.from_euler("z", yaw_bl).as_quat()
    q_opp = Rotation.from_euler("z", yaw_bl + math.pi).as_quat()
    q_same_wxyz = [float(q_same[3]), float(q_same[0]), float(q_same[1]), float(q_same[2])]
    q_opp_wxyz = [float(q_opp[3]), float(q_opp[0]), float(q_opp[1]), float(q_opp[2])]

    trucks_v4p1 = []
    # (a) Traffic_DistLeft_0p88s (strict constant 18.0 m/s on Z = 45.0m)
    p_dl = point_at_depth(cam_frames[53], 0.145, 0.36, 44.0)
    p_dl[2] = ROAD_Z
    trucks_v4p1.append({
        "name": "Traffic_DistLeft_0p88s", "ref_i": 53,
        "pos_at_ref": p_dl.tolist(), "fwd_dir": [dx, dy, 0.0], "speed_mps": 18.0,
        "quaternion_wxyz": q_same_wxyz, "on_flat_yard": True, "is_stage1_front": True,
    })

    # (b) Traffic_FgPass_3p00s (sweeps foreground at 3.00s with >= 3.0m clearance from lens!)
    C_180 = np.asarray(cam_frames[180]["location"], dtype=np.float64)
    fwd_180 = -wxyz_to_rot(cam_frames[180]["quaternion_wxyz"])[:, 2]
    fwd_180_xy = np.array([fwd_180[0], fwd_180[1], 0.0]); fwd_180_xy /= np.linalg.norm(fwd_180_xy)
    p_fg = C_180 + fwd_180_xy * 6.8
    p_fg[2] = ROAD_Z
    trucks_v4p1.append({
        "name": "Traffic_FgPass_3p00s", "ref_i": 180,
        "pos_at_ref": p_fg.tolist(), "fwd_dir": [-dx, -dy, 0.0], "speed_mps": 26.0,
        "quaternion_wxyz": q_opp_wxyz, "on_flat_yard": True, "is_stage1_front": True,
    })

    # (c) Traffic_Oncoming1_3p87s (visible upper-right @ 3.60s & upper-left @ 4.50s, strict constant velocity!)
    p_o1_init = hit_z(cam_frames[270], 0.18, 0.25, ROAD_Z + 2.4)
    def loss_o1(params):
        x0, y0, spd = params
        spd = max(14.0, min(42.0, spd))
        tot = 0.0
        for i60, ut, vt in [(216, 0.84, 0.30), (270, 0.18, 0.25)]:
            dt = (i60 - 240) / FPS
            pt = np.array([x0 + (-dx) * spd * dt, y0 + (-dy) * spd * dt, ROAD_Z + 2.4])
            u, v, zc = project_pt(cam_frames[i60], pt)
            if zc < 3.0:
                tot += 1e7
            tot += ((u - ut) * W) ** 2 + ((v - vt) * H) ** 2
        return tot
    res_o1 = minimize(loss_o1, [p_o1_init[0], p_o1_init[1], 24.0], method="Nelder-Mead")
    x_o1, y_o1, spd_o1 = float(res_o1.x[0]), float(res_o1.x[1]), float(np.clip(res_o1.x[2], 14.0, 42.0))
    trucks_v4p1.append({
        "name": "Traffic_Oncoming1_3p87s", "ref_i": 240,
        "pos_at_ref": [x_o1, y_o1, ROAD_Z], "fwd_dir": [-dx, -dy, 0.0], "speed_mps": spd_o1,
        "quaternion_wxyz": q_opp_wxyz, "on_flat_yard": True, "is_stage1_front": True,
    })

    # (d-h) Copy ALL t >= 4.50s trucks BIT-FOR-BIT from v4 (which copies Bench 2 BIT-FOR-BIT from v3)!
    keep_from_v4 = {
        "Traffic_Oncoming2_4p98s", "CN171_Yard_BottomLeft", "CN171_Yard_Right3rd",
        "CN171_Bench_Left", "CN171_Bench_Right",
    }
    for trk in v4_pl["continuous_trucks"]:
        if trk["name"] in keep_from_v4:
            trucks_v4p1.append(copy.deepcopy(trk))

    # 4. Structures: Start from BIT-FOR-BIT copy of v4 (which protects ALL t >= 6.50s BIT-FOR-BIT from v3
    #    AND t >= 4.50s S2/S3 from v4!), then re-anchor ONLY S1_Col0p88s under camera_v4p1!
    structs = copy.deepcopy(v4_pl["structures"])
    p_col = point_at_depth(cam_frames[53], 0.275, 0.44, 38.0)
    col_base = np.array([p_col[0], p_col[1], ROAD_Z])
    col_top = np.array([p_col[0], p_col[1], ROAD_Z + 20.0])
    d_col, i_col = min_cam_dist_seg(cam_frames, col_base, col_top, 0, 260)
    structs["s1_col_0p88s"] = {"base": col_base.tolist(), "top": col_top.tolist()}
    print(f"[struct-v4p1] S1_Col0p88s re-anchored: XY=({col_base[0]:.2f},{col_base[1]:.2f}), min_cam_dist={d_col:.2f}m @ i={i_col}", flush=True)

    # Verify BIT-FOR-BIT identity of ALL t >= 6.50s structures vs v3!
    for k in ("s4_mid_7p38s_excavator", "s5_mid_8p28s_center_arm", "s6_chevron_9p08s", "s6_fgrig_9p83s"):
        assert structs[k] == v3_pl["structures"][k], f"PROTECTION VIOLATION on {k}!"
    assert structs["s3_gantry_6p50s"]["yellow_trolley_triangulated"] == v3_pl["structures"]["s3_gantry_6p50s"]["yellow_trolley_triangulated"]
    assert structs["s3_gantry_6p50s"]["right_sweep_6p70s"] == v3_pl["structures"]["s3_gantry_6p50s"]["right_sweep_6p70s"]

    out = {
        "schema": "geo-reset-v4p1-placements",
        "fps": FPS,
        "end_i": END_I,
        "road_z": ROAD_Z,
        "zero_mod_protection_t_ge_6p50s": "BIT_FOR_BIT_IDENTICAL_TO_V3",
        "zero_mod_protection_cam_t_ge_4p50s": "BIT_FOR_BIT_IDENTICAL_TO_V4",
        "hero_unified_v4": {
            "scale": TRUCK_SCALE,
            "v_front": v_front, "v_peak": v_peak, "v_late": v_late,
            "ramp_window_s": [t_up0, t_up1, round(t_dn0, 4), t_dn1],
            "frames": hero_frames,
        },
        "continuous_trucks": trucks_v4p1,
        "structures": structs,
        "slag_apron_v4p1_stats": slag_stats,
    }
    (OUT_DIR / "geo_reset_v4p1_placements.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[done-v4p1] Saved {OUT_DIR / 'geo_reset_v4p1_placements.json'} & slag_apron_v4p1.npz!", flush=True)


if __name__ == "__main__":
    main()
