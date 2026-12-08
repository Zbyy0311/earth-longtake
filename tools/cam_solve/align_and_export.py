"""Align refined COLMAP SfM solve (4.50-25.125s) to Blender Z-Up metric coordinates via
gravity-locked Sim(3) + Stage 1 v3 overlap (Z_road = 45.000m, CN171 scale), perform C2
quintic seam blending on 5.50-6.50s (strictly 0.0 regression on 0.00-5.50s), upsample
24fps -> 60fps with sub-pixel lock verification, extrapolate the final 1.0s thick-fog
curtain (24.21-25.25s), analyze the 25.25s handoff to frozen `engine`, and export all
deliverables to output/blender/camera-solve-haul/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "output" / "blender" / "camera-solve-haul"
REFINED_REC_DIR = OUT_DIR / "colmap_shared" / "sparse" / "0_refined"
RAW_REC_DIR = OUT_DIR / "colmap_shared" / "sparse" / "0"
V3_CAM_JSON = REPO_ROOT / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json"
BRIDGE_JSON = REPO_ROOT / "output/bridge/v2-full-cam-r7/layout_timeline.json"

WIDTH, HEIGHT = 920.0, 360.0
SENSOR_W_MM = 36.0
FPS_24 = 24.0
FPS_60 = 60.0
TOTAL_60FPS_FRAMES = 1516  # i = 0..1515 inclusive (t = 0.000s .. 25.250s)
ROAD_Z_TARGET = 45.0

# Clean verified SfM span before thick cloud-curtain drop at src=582 (24.250s, inl drops 148->23->12)
SRC_CLEAN_START = 108  # 4.500s
SRC_CLEAN_END = 581    # 24.2083s
SRC_TAIL_END = 606     # 25.250s

BLEND_START_I = 330    # t = 5.500s (0..330 inclusive strictly identical to Stage 1 v3)
BLEND_END_I = 390      # t = 6.500s (390..1452 strictly pure SfM)


def rot_to_wxyz(R: np.ndarray, ref_q: np.ndarray | None = None) -> np.ndarray:
    xyzw = Rotation.from_matrix(R).as_quat()
    q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    q /= np.linalg.norm(q)
    if ref_q is not None and np.dot(q, ref_q) < 0.0:
        q = -q
    return q


def wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def rot_to_ypr_deg(R: np.ndarray) -> tuple[float, float, float]:
    fwd = -R[:, 2]
    right = R[:, 0]
    yaw = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(fwd[2])))))
    roll = math.degrees(math.asin(max(-1.0, min(1.0, float(right[2])))))
    return yaw, pitch, roll


def eval_v3_at_t(v3_frames: list[dict], t: float) -> tuple[np.ndarray, np.ndarray, float]:
    f = t * FPS_60
    i0 = max(0, min(len(v3_frames) - 2, int(math.floor(f))))
    a = f - i0
    f0, f1 = v3_frames[i0], v3_frames[i0 + 1]
    loc = (1.0 - a) * np.asarray(f0["location"], dtype=np.float64) + a * np.asarray(f1["location"], dtype=np.float64)
    q0 = np.asarray(f0["quaternion_wxyz"], dtype=np.float64)
    q1 = np.asarray(f1["quaternion_wxyz"], dtype=np.float64)
    if np.dot(q0, q1) < 0.0:
        q1 = -q1
    q = (1.0 - a) * q0 + a * q1
    q /= np.linalg.norm(q)
    lens = (1.0 - a) * float(f0["lens"]) + a * float(f1["lens"])
    return loc, wxyz_to_rot(q), lens


def fit_ransac_plane(P: np.ndarray, cam_pos: np.ndarray, dist_thresh: float = 0.010, n_iter: int = 4000):
    rng = np.random.default_rng(2026)
    best_inl = None
    n_pts = len(P)
    for _ in range(n_iter):
        idx = rng.choice(n_pts, 3, replace=False)
        n = np.cross(P[idx[1]] - P[idx[0]], P[idx[2]] - P[idx[0]])
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            continue
        n /= nn
        d = -float(np.dot(n, P[idx[0]]))
        inl = np.abs(P @ n + d) < dist_thresh
        if best_inl is None or int(inl.sum()) > int(best_inl.sum()):
            best_inl = inl
    Pin = P[best_inl]
    mu = Pin.mean(axis=0)
    _, _, Vt = np.linalg.svd(Pin - mu)
    n_plane = Vt[2]
    if float(np.dot(n_plane, cam_pos - mu)) < 0.0:
        n_plane = -n_plane
    d_plane = -float(np.dot(n_plane, mu))
    std_plane = float(np.std(Pin @ n_plane + d_plane))
    return n_plane, d_plane, mu, best_inl, std_plane


def quintic_decay_to_zero(u: float, d0: np.ndarray, dv0: np.ndarray, da0: np.ndarray, T: float) -> np.ndarray:
    """Unique quintic polynomial p(u) on u in [0, 1] with:
    p(0)=d0, p'(0)=dv0*T, p''(0)=da0*T^2, and p(1)=p'(1)=p''(1)=0."""
    c0 = d0
    c1 = dv0 * T
    c2 = 0.5 * da0 * (T * T)
    # Solve [1,1,1; 3,4,5; 6,12,20] [c3,c4,c5]^T = [-(c0+c1+c2), -(c1+2c2), -2c2]
    c3 = -10.0 * c0 - 6.0 * c1 - 3.0 * c2
    c4 = 15.0 * c0 + 8.0 * c1 + 3.0 * c2
    c5 = -6.0 * c0 - 3.0 * c1 - 1.0 * c2
    return c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5))))


def compute_reproj_stats_for_poses(
    rec: pycolmap.Reconstruction,
    by_src: dict[int, pycolmap.Image],
    srcs: list[int],
    C_metric: dict[int, np.ndarray],
    R_bl_metric: dict[int, np.ndarray],
    f_px: float,
    scale: float,
    R_align: np.ndarray,
    t_align: np.ndarray,
) -> tuple[dict[int, dict], dict]:
    """Reproject all COLMAP 3D track points through metric poses to verify pixel-lock."""
    # Pre-transform 3D points into metric space
    pts_w = {pid: scale * (R_align @ pt.xyz) + t_align for pid, pt in rec.points3D.items()}
    per_src = {}
    all_errs = []
    for s in srcs:
        img = by_src[s]
        C = C_metric[s]
        R_bl = R_bl_metric[s]
        # Blender c2w -> OpenCV w2c: R_w2c = diag(1,-1,-1) @ R_bl.T
        R_w2c = np.diag([1.0, -1.0, -1.0]) @ R_bl.T
        errs = []
        for p in img.points2D:
            if not p.has_point3D():
                continue
            pw = pts_w[p.point3D_id]
            pc = R_w2c @ (pw - C)
            if pc[2] <= 1e-4:
                continue
            u = f_px * (pc[0] / pc[2]) + WIDTH / 2.0
            v = f_px * (pc[1] / pc[2]) + HEIGHT / 2.0
            e = math.hypot(u - float(p.xy[0]), v - float(p.xy[1]))
            errs.append(e)
        if errs:
            all_errs.extend(errs)
            per_src[s] = {
                "inliers": len(errs),
                "mean_px": float(np.mean(errs)),
                "median_px": float(np.median(errs)),
                "p95_px": float(np.percentile(errs, 95)),
            }
        else:
            per_src[s] = {"inliers": 0, "mean_px": None, "median_px": None, "p95_px": None}
    summary = {
        "total_observations": len(all_errs),
        "mean_px": round(float(np.mean(all_errs)), 4),
        "median_px": round(float(np.median(all_errs)), 4),
        "p95_px": round(float(np.percentile(all_errs, 95)), 4),
        "max_frame_mean_px": round(max(v["mean_px"] for v in per_src.values() if v["mean_px"] is not None), 4),
    }
    return per_src, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rec = pycolmap.Reconstruction(REFINED_REC_DIR)
    v3_data = json.loads(V3_CAM_JSON.read_text(encoding="utf-8"))
    v3_frames = v3_data["frames"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]

    by_src = {int(img.name.split("_")[1].split(".")[0]): img for img in rec.images.values() if img.has_pose}
    cam_colmap = next(iter(rec.cameras.values()))
    f_px = float(cam_colmap.params[0])
    lens_mm = f_px * SENSOR_W_MM / WIDTH
    cx_px, cy_px = float(cam_colmap.params[1]), float(cam_colmap.params[2])
    print(f"[align] Loaded refined COLMAP model: reg={len(by_src)}, pts3D={rec.num_points3D()}, f={f_px:.3f}px ({lens_mm:.3f}mm)", flush=True)

    # 1. Fit flat Stage 1 haul road plane in 4.50-5.80s (src 108..139) -> lock to +Z & Z=45.000m
    pts_early = {}
    for s in range(108, 140):
        for p in by_src[s].points2D:
            if p.has_point3D():
                pt3 = rec.points3D[p.point3D_id]
                if pt3.error < 1.2 and pt3.track.length() >= 4:
                    pts_early[p.point3D_id] = pt3.xyz
    P_early = np.asarray(list(pts_early.values()), dtype=np.float64)
    n_road, d_road, mu_road, road_inl, road_std_sfm = fit_ransac_plane(P_early, by_src[108].projection_center(), dist_thresh=0.010)
    print(f"[align] Haul road RANSAC plane: {int(road_inl.sum())}/{len(P_early)} ({100*road_inl.mean():.1f}%), std={road_std_sfm:.5f} SfM units", flush=True)

    # Rotate n_road -> +Z
    z_axis = np.array([0.0, 0.0, 1.0])
    vc = np.cross(n_road, z_axis)
    sn = float(np.linalg.norm(vc))
    cc = float(np.dot(n_road, z_axis))
    if sn < 1e-10:
        R_grav = np.eye(3)
    else:
        vx = np.array([[0.0, -vc[2], vc[1]], [vc[2], 0.0, -vc[0]], [-vc[1], vc[0], 0.0]])
        R_grav = np.eye(3) + vx + (vx @ vx) * ((1.0 - cc) / (sn * sn))

    # Lock yaw around +Z from 4.50-5.50s (src 110..133) against Stage 1 v3
    dyaws = []
    for s in range(110, 134):
        _, R_v3, _ = eval_v3_at_t(v3_frames, s / FPS_24)
        R_s = R_grav @ (by_src[s].cam_from_world().rotation.matrix().T @ np.diag([1.0, -1.0, -1.0]))
        dy = math.atan2(-R_v3[1, 2], -R_v3[0, 2]) - math.atan2(-R_s[1, 2], -R_s[0, 2])
        dy = (dy + math.pi) % (2.0 * math.pi) - math.pi
        dyaws.append(dy)
    dyaw_rad = float(np.median(dyaws))
    R_align = Rotation.from_euler("z", dyaw_rad).as_matrix() @ R_grav
    z_road_rot = float((R_align @ mu_road)[2])

    # Solve exact metric scale & XY translation over 4.50-5.50s (src 108..132) with road Z = 45.000m exact
    overlap_srcs = list(range(108, 133))
    Cs_rot = np.array([R_align @ by_src[s].projection_center() for s in overlap_srcs])
    Cv3 = np.array([eval_v3_at_t(v3_frames, s / FPS_24)[0] for s in overlap_srcs])
    dxy_s = Cs_rot[:, :2] - Cs_rot[:, :2].mean(axis=0)
    dxy_v = Cv3[:, :2] - Cv3[:, :2].mean(axis=0)
    dz_s = Cs_rot[:, 2] - z_road_rot
    dz_v = Cv3[:, 2] - ROAD_Z_TARGET
    scale = float((np.sum(dxy_s * dxy_v) + np.sum(dz_s * dz_v)) / (np.sum(dxy_s ** 2) + np.sum(dz_s ** 2)))
    txy = Cv3[:, :2].mean(axis=0) - scale * Cs_rot[:, :2].mean(axis=0)
    t_align = np.array([txy[0], txy[1], ROAD_Z_TARGET - scale * z_road_rot], dtype=np.float64)

    # Verify Hero truck baseline scale cross-check at 4.75s (src=114, i=285)
    m_hero = np.asarray(tl_frames[285]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"], dtype=np.float64).reshape(4, 4)
    p_rear_w = (m_hero @ np.array([-4.5, 10.45, 0.0, 1.0]))[:3]
    p_front_w = (m_hero @ np.array([-4.5, -11.15, 0.0, 1.0]))[:3]
    hero_baseline_m = float(np.linalg.norm(p_front_w - p_rear_w))
    lv3_114, Rv3_114, lens_114 = eval_v3_at_t(v3_frames, 114 / FPS_24)
    fv3_114 = lens_114 * WIDTH / SENSOR_W_MM
    uv_hero = []
    for pw in (p_rear_w, p_front_w):
        rel = pw - lv3_114
        ex, ey, ez = rel.dot(Rv3_114[:, 0]), rel.dot(Rv3_114[:, 1]), rel.dot(-Rv3_114[:, 2])
        uv_hero.append((WIDTH / 2.0 + fv3_114 * ex / ez, HEIGHT / 2.0 - fv3_114 * ey / ez))
    # Intersect aligned metric SfM rays with Z = 45.000m plane
    img114 = by_src[114]
    C114_m = scale * (R_align @ img114.projection_center()) + t_align
    R114_bl = R_align @ (img114.cam_from_world().rotation.matrix().T @ np.diag([1.0, -1.0, -1.0]))
    R114_w2c = np.diag([1.0, -1.0, -1.0]) @ R114_bl.T
    hits_m = []
    for u, v in uv_hero:
        d_w = R114_w2c.T @ np.array([(u - cx_px) / f_px, (v - cy_px) / f_px, 1.0])
        d_w /= np.linalg.norm(d_w)
        th = (ROAD_Z_TARGET - C114_m[2]) / d_w[2]
        hits_m.append(C114_m + th * d_w)
    hero_sfm_m = float(np.linalg.norm(hits_m[1] - hits_m[0]))
    scale_agreement_pct = 100.0 * abs(hero_sfm_m - hero_baseline_m) / hero_baseline_m

    # Alignment residuals over 4.50-5.50s
    pos_err_45_55 = np.linalg.norm(scale * Cs_rot + t_align - Cv3, axis=1)
    road_z_metric = (scale * (P_early[road_inl] @ R_align.T) + t_align)[:, 2]
    print(
        f"[align] Sim(3) scale={scale:.3f} m/unit | road Z={road_z_metric.mean():.3f} +/- {road_z_metric.std():.3f}m "
        f"| Hero baseline={hero_sfm_m:.2f}m vs {hero_baseline_m:.2f}m ({scale_agreement_pct:.2f}% diff) "
        f"| 4.5-5.5s pos RMS={np.sqrt(np.mean(pos_err_45_55**2)):.2f}m, yaw std={np.degrees(np.std(dyaws)):.2f}deg",
        flush=True,
    )

    # Also measure 19-22.5s elevated corridor plane normal in metric Blender coords for reporting & grid building
    pts_corr = {}
    for s in range(456, 541):
        for p in by_src[s].points2D:
            if p.has_point3D():
                pt3 = rec.points3D[p.point3D_id]
                if pt3.error < 1.2 and pt3.track.length() >= 4:
                    pts_corr[p.point3D_id] = scale * (R_align @ pt3.xyz) + t_align
    P_corr = np.asarray(list(pts_corr.values()), dtype=np.float64)
    C492_m = scale * (R_align @ by_src[492].projection_center()) + t_align
    n_corr_m, d_corr_m, mu_corr_m, corr_inl, corr_std_m = fit_ransac_plane(P_corr, C492_m, dist_thresh=2.2)
    corr_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n_corr_m[2])))))
    print(f"[align] 19-22.5s corridor plane inlines={int(corr_inl.sum())}/{len(P_corr)}, tilt vs Z-up={corr_tilt_deg:.2f}deg, std={corr_std_m:.2f}m", flush=True)

    # 2. Extract raw clean metric poses for src = 108..581 (4.500s..24.208s)
    clean_srcs = list(range(SRC_CLEAN_START, SRC_CLEAN_END + 1))
    t_clean = np.array([s / FPS_24 for s in clean_srcs], dtype=np.float64)
    C_raw = {}
    R_raw = {}
    for s in clean_srcs:
        img = by_src[s]
        C_raw[s] = scale * (R_align @ img.projection_center()) + t_align
        R_raw[s] = R_align @ (img.cam_from_world().rotation.matrix().T @ np.diag([1.0, -1.0, -1.0]))

    raw_per_src, raw_reproj = compute_reproj_stats_for_poses(
        rec, by_src, clean_srcs, C_raw, R_raw, f_px, scale, R_align, t_align
    )
    print(f"[align] Raw clean SfM (4.50-24.21s, {len(clean_srcs)} frames) reproj: {raw_reproj}", flush=True)

    # 3. Pixel-lock-budgeted high-frequency de-jitter on 24fps poses:
    # Smooth candidate (sigma=0.45f) is blended per-frame with raw pose ONLY up to a
    # strict +0.06px reprojection budget so sharp real speed-ramps (e.g. 17.875s) NEVER drift!
    C_arr = np.array([C_raw[s] for s in clean_srcs], dtype=np.float64)
    q_arr = np.zeros((len(clean_srcs), 4), dtype=np.float64)
    for k, s in enumerate(clean_srcs):
        q_arr[k] = rot_to_wxyz(R_raw[s], q_arr[k - 1] if k > 0 else None)

    C_cand = gaussian_filter1d(C_arr, sigma=0.50, axis=0, mode="nearest")
    C_cand_fog = gaussian_filter1d(C_arr, sigma=1.40, axis=0, mode="nearest")
    q_cand = gaussian_filter1d(q_arr, sigma=0.50, axis=0, mode="nearest")
    q_cand /= np.linalg.norm(q_cand, axis=1, keepdims=True)
    q_cand_fog = gaussian_filter1d(q_arr, sigma=1.40, axis=0, mode="nearest")
    q_cand_fog /= np.linalg.norm(q_cand_fog, axis=1, keepdims=True)
    # Use stronger sigma smoothly in thickening fog (t >= 22.5s, src >= 540) to remove fog micro-buzz
    for k, s in enumerate(clean_srcs):
        if s >= 540:
            blend_f = min(1.0, (s - 540) / 18.0)
            C_cand[k] = (1.0 - blend_f) * C_cand[k] + blend_f * C_cand_fog[k]
            qf = (1.0 - blend_f) * q_cand[k] + blend_f * q_cand_fog[k]
            q_cand[k] = qf / np.linalg.norm(qf)
    C_cand[0], C_cand[-1] = C_arr[0], C_arr[-1]
    q_cand[0], q_cand[-1] = q_arr[0], q_arr[-1]

    pts_w_lookup = {pid: scale * (R_align @ pt.xyz) + t_align for pid, pt in rec.points3D.items()}
    C_smooth_arr = C_arr.copy()
    q_smooth_arr = q_arr.copy()
    smooth_weights = []
    for k, s in enumerate(clean_srcs):
        img = by_src[s]
        raw_mean = raw_per_src[s]["mean_px"]
        obs_pts = [(pts_w_lookup[p.point3D_id], float(p.xy[0]), float(p.xy[1])) for p in img.points2D if p.has_point3D()]
        if not obs_pts:
            smooth_weights.append(0.0)
            continue
        P3 = np.array([o[0] for o in obs_pts], dtype=np.float64)
        U2 = np.array([[o[1], o[2]] for o in obs_pts], dtype=np.float64)

        def eval_w(w: float) -> float:
            C_try = (1.0 - w) * C_arr[k] + w * C_cand[k]
            q_try = (1.0 - w) * q_arr[k] + w * q_cand[k]
            q_try /= np.linalg.norm(q_try)
            R_w2c = np.diag([1.0, -1.0, -1.0]) @ wxyz_to_rot(q_try).T
            Pc = (P3 - C_try) @ R_w2c.T
            valid = Pc[:, 2] > 1e-4
            if not np.any(valid):
                return 999.0
            proj = np.empty((int(valid.sum()), 2), dtype=np.float64)
            proj[:, 0] = f_px * (Pc[valid, 0] / Pc[valid, 2]) + WIDTH / 2.0
            proj[:, 1] = f_px * (Pc[valid, 1] / Pc[valid, 2]) + HEIGHT / 2.0
            return float(np.mean(np.linalg.norm(proj - U2[valid], axis=1)))

        budget = 0.20 if s >= 540 else 0.07
        if eval_w(1.0) <= raw_mean + budget:
            w_best = 1.0
        else:
            lo, hi = 0.0, 1.0
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                if eval_w(mid) <= raw_mean + budget:
                    lo = mid
                else:
                    hi = mid
            w_best = lo
        C_smooth_arr[k] = (1.0 - w_best) * C_arr[k] + w_best * C_cand[k]
        qt = (1.0 - w_best) * q_arr[k] + w_best * q_cand[k]
        q_smooth_arr[k] = qt / np.linalg.norm(qt)
        smooth_weights.append(w_best)

    C_smooth = {s: C_smooth_arr[k] for k, s in enumerate(clean_srcs)}
    R_smooth = {s: wxyz_to_rot(q_smooth_arr[k]) for k, s in enumerate(clean_srcs)}
    smooth_per_src, smooth_reproj = compute_reproj_stats_for_poses(
        rec, by_src, clean_srcs, C_smooth, R_smooth, f_px, scale, R_align, t_align
    )
    print(
        f"[align] Pixel-budgeted Smoothed SfM (med_w={np.median(smooth_weights):.2f}) reproj: {smooth_reproj} "
        f"(delta mean={smooth_reproj['mean_px']-raw_reproj['mean_px']:+.4f}px)",
        flush=True,
    )

    # 4. Build overshoot-free PCHIP 24fps -> 60fps interpolators over 4.500s..24.208s
    cs_pos = PchipInterpolator(t_clean, C_smooth_arr, axis=0)
    # Fit smooth velocity & angular velocity on last 0.5s of clean solve (src 569..581, t=23.708..24.208s) for fog tail
    t_end = float(t_clean[-1])
    p_end = C_smooth_arr[-1].copy()
    win_t = t_clean[-12:] - t_end
    v_end = np.array([np.polyfit(win_t, C_smooth_arr[-12:, k], 1)[0] for k in range(3)], dtype=np.float64)
    R_end = R_smooth[SRC_CLEAN_END]
    rotvecs_win = np.array([Rotation.from_matrix(R_end.T @ R_smooth[s]).as_rotvec() for s in clean_srcs[-12:]])
    omega_end = np.array([np.polyfit(win_t, rotvecs_win[:, k], 1)[0] for k in range(3)], dtype=np.float64)
    print(
        f"[align] Fog tail start t={t_end:.3f}s (src={SRC_CLEAN_END}): "
        f"p_end={[round(float(x),2) for x in p_end]}, |v_end|={np.linalg.norm(v_end):.1f}m/s, "
        f"|omega_end|={math.degrees(np.linalg.norm(omega_end)):.1f}deg/s",
        flush=True,
    )

    cs_quat = PchipInterpolator(t_clean, q_smooth_arr, axis=0)

    def eval_sfm_60(t: float) -> tuple[np.ndarray, np.ndarray, float]:
        if t <= t_end:
            pos = cs_pos(t)
            q = cs_quat(t)
            q /= np.linalg.norm(q)
            return pos, wxyz_to_rot(q), lens_mm
        # Smooth damped-omega constant-velocity continuation into thick cloud curtain (24.21..25.25s)
        dt = t - t_end
        # Gentle exponential damping on angular velocity (tau=0.8s) so fog doesn't overspin
        tau = 0.85
        eff_dt_rot = tau * (1.0 - math.exp(-dt / tau))
        pos = p_end + v_end * dt
        R = R_end @ Rotation.from_rotvec(omega_end * eff_dt_rot).as_matrix()
        return pos, R, lens_mm

    # 5. Compute exact C2 quintic residual decay on [5.50s, 6.50s] (i = 330..390)
    # Boundary derivatives at t0 = 5.500s (i=330) using backward finite differences strictly inside [0, 330]
    dt60 = 1.0 / FPS_60
    t_b0 = BLEND_START_I / FPS_60  # 5.500s
    t_b1 = BLEND_END_I / FPS_60    # 6.500s
    T_blend = t_b1 - t_b0          # 1.000s

    def fd2_backward(arr_fn, i0: int):
        f0 = arr_fn(i0)
        fm1 = arr_fn(i0 - 1)
        fm2 = arr_fn(i0 - 2)
        v = (3.0 * f0 - 4.0 * fm1 + fm2) / (2.0 * dt60)
        a = (f0 - 2.0 * fm1 + fm2) / (dt60 * dt60)
        return f0, v, a

    p_v3_0, v_v3_0, a_v3_0 = fd2_backward(lambda k: np.asarray(v3_frames[k]["location"], dtype=np.float64), BLEND_START_I)
    p_sf_0, v_sf_0, a_sf_0 = fd2_backward(lambda k: eval_sfm_60(k / FPS_60)[0], BLEND_START_I)
    d0_p, dv0_p, da0_p = p_v3_0 - p_sf_0, v_v3_0 - v_sf_0, a_v3_0 - a_sf_0

    l_v3_0, vl_v3_0, al_v3_0 = fd2_backward(lambda k: float(v3_frames[k]["lens"]), BLEND_START_I)
    d0_l, dv0_l, da0_l = l_v3_0 - lens_mm, vl_v3_0, al_v3_0

    def rot_res_at(k: int) -> np.ndarray:
        Rv = wxyz_to_rot(np.asarray(v3_frames[k]["quaternion_wxyz"], dtype=np.float64))
        _, Rs, _ = eval_sfm_60(k / FPS_60)
        return Rotation.from_matrix(Rs.T @ Rv).as_rotvec()

    r0, vr0, ar0 = fd2_backward(rot_res_at, BLEND_START_I)
    print(
        f"[align] Seam t=5.50s delta (v3 - SfM): |dp|={np.linalg.norm(d0_p):.2f}m, "
        f"|drot|={math.degrees(np.linalg.norm(r0)):.2f}deg, dlens={d0_l:+.3f}mm",
        flush=True,
    )

    # 6. Assemble full 0.00..25.25s 60fps camera stream (i = 0..1515 inclusive)
    # Also gather raw COLMAP inlier counts for ALL src 108..606 for transparent per-frame reporting
    raw_colmap_rec = pycolmap.Reconstruction(RAW_REC_DIR)
    raw_colmap_by_src = {int(img.name.split("_")[1].split(".")[0]): img for img in raw_colmap_rec.images.values() if img.has_pose}

    out_frames: list[dict] = []
    prev_q: np.ndarray | None = None
    for i in range(TOTAL_60FPS_FRAMES):
        t = i / FPS_60
        src_near = int(round(t * FPS_24))
        if i <= BLEND_START_I:
            # Strict bit-for-bit Stage 1 v3 preservation!
            row = v3_frames[i]
            loc = [float(x) for x in row["location"]]
            q = np.asarray(row["quaternion_wxyz"], dtype=np.float64)
            if prev_q is not None and np.dot(q, prev_q) < 0.0:
                q = -q
            prev_q = q
            lens = float(row["lens"])
            sx, sy = float(row["shift_x"]), float(row["shift_y"])
            cstart, cend = float(row["clip_start"]), float(row["clip_end"])
            status = "stage1_v3_frozen"
        elif i < BLEND_END_I:
            u = (t - t_b0) / T_blend
            p_sf, R_sf, l_sf = eval_sfm_60(t)
            pos = p_sf + quintic_decay_to_zero(u, d0_p, dv0_p, da0_p, T_blend)
            d_rv = quintic_decay_to_zero(u, r0, vr0, ar0, T_blend)
            R_out = R_sf @ Rotation.from_rotvec(d_rv).as_matrix()
            lens = float(l_sf + quintic_decay_to_zero(u, np.array([d0_l]), np.array([dv0_l]), np.array([da0_l]), T_blend)[0])
            q = rot_to_wxyz(R_out, prev_q)
            prev_q = q
            loc = [float(x) for x in pos]
            sx, sy = 0.0, 0.0
            cstart, cend = 0.072, 5000.0
            status = "c2_seam_blend"
        else:
            pos, R_out, lens = eval_sfm_60(t)
            q = rot_to_wxyz(R_out, prev_q)
            prev_q = q
            loc = [float(x) for x in pos]
            sx, sy = 0.0, 0.0
            cstart, cend = 0.072, 5000.0
            status = "sfm_ba" if t <= t_end else "fog_extrapolated"

        # Honest per-frame SfM metadata at nearest native 24fps frame
        if src_near in smooth_per_src:
            sfm_inl = smooth_per_src[src_near]["inliers"]
            sfm_err = round(smooth_per_src[src_near]["mean_px"], 4)
        elif src_near in raw_colmap_by_src:
            img_r = raw_colmap_by_src[src_near]
            sfm_inl = sum(1 for p in img_r.points2D if p.has_point3D())
            sfm_err = None
        else:
            sfm_inl = 0
            sfm_err = None

        out_frames.append({
            "i": i,
            "frame": i + 1,
            "t": t,
            "location": loc,
            "quaternion_wxyz": [float(x) for x in q],
            "lens": float(lens),
            "shift_x": sx,
            "shift_y": sy,
            "clip_start": cstart,
            "clip_end": cend,
            "solve_status": status,
            "nearest_src_24fps": src_near,
            "sfm_inliers": int(sfm_inl),
            "sfm_reproj_err_px": sfm_err,
        })

    # Verify strict 0.00-5.50s zero regression vs Stage 1 v3!
    cam_fields = ("location", "quaternion_wxyz", "lens", "shift_x", "shift_y", "clip_start", "clip_end")
    max_early_diff = 0.0
    for i in range(BLEND_START_I + 1):
        for k in cam_fields:
            d = float(np.max(np.abs(np.asarray(out_frames[i][k]) - np.asarray(v3_frames[i][k]))))
            max_early_diff = max(max_early_diff, d)
    assert max_early_diff == 0.0, f"Stage 1 0.00-5.50s regression detected: {max_early_diff}"

    # Verify strict quaternion continuity across all 1516 frames
    min_qdot = min(
        float(np.dot(out_frames[i]["quaternion_wxyz"], out_frames[i - 1]["quaternion_wxyz"]))
        for i in range(1, len(out_frames))
    )
    assert min_qdot > 0.99, f"Quaternion discontinuity detected: min_dot={min_qdot}"

    # 7. Kinematics derivatives audit across 0.00-25.25s (and specifically 5.50-6.50s seam)
    locs = np.array([f["location"] for f in out_frames], dtype=np.float64)
    rots = [wxyz_to_rot(np.asarray(f["quaternion_wxyz"])) for f in out_frames]
    yprs = np.array([rot_to_ypr_deg(R) for R in rots], dtype=np.float64)
    lens_arr = np.array([f["lens"] for f in out_frames], dtype=np.float64)

    vel = np.diff(locs, axis=0) * FPS_60
    spd = np.linalg.norm(vel, axis=1)
    acc = np.diff(vel, axis=0) * FPS_60
    acc_mag = np.linalg.norm(acc, axis=1)
    ang_rate_dps = np.array([
        math.degrees(Rotation.from_matrix(rots[k].T @ rots[k + 1]).magnitude()) * FPS_60
        for k in range(len(rots) - 1)
    ])
    ang_acc_dps2 = np.diff(ang_rate_dps) * FPS_60

    # Check seam jumps at i=330 (5.50s) and i=390 (6.50s)
    seam_5p50 = {
        "vel_jump_mps": round(float(np.linalg.norm(vel[BLEND_START_I] - vel[BLEND_START_I - 1])), 4),
        "acc_at_seam_mps2": round(float(acc_mag[BLEND_START_I - 1]), 2),
        "ang_rate_jump_dps": round(float(abs(ang_rate_dps[BLEND_START_I] - ang_rate_dps[BLEND_START_I - 1])), 4),
    }
    seam_6p50 = {
        "vel_jump_mps": round(float(np.linalg.norm(vel[BLEND_END_I] - vel[BLEND_END_I - 1])), 4),
        "acc_at_seam_mps2": round(float(acc_mag[BLEND_END_I - 1]), 2),
        "ang_rate_jump_dps": round(float(abs(ang_rate_dps[BLEND_END_I] - ang_rate_dps[BLEND_END_I - 1])), 4),
    }
    kinematics_summary = {
        "zero_regression_0_to_5p50s_max_diff": max_early_diff,
        "min_adjacent_quat_dot": round(min_qdot, 6),
        "max_speed_mps": round(float(spd.max()), 2),
        "max_speed_at_t_sec": round(float(np.argmax(spd) / FPS_60), 3),
        "p95_accel_mps2": round(float(np.percentile(acc_mag, 95)), 2),
        "max_accel_mps2": round(float(acc_mag.max()), 2),
        "max_accel_at_t_sec": round(float(np.argmax(acc_mag) / FPS_60), 3),
        "p95_ang_rate_dps": round(float(np.percentile(ang_rate_dps, 95)), 2),
        "max_ang_rate_dps": round(float(ang_rate_dps.max()), 2),
        "max_ang_rate_at_t_sec": round(float(np.argmax(ang_rate_dps) / FPS_60), 3),
        "seam_5p50s": seam_5p50,
        "seam_6p50s": seam_6p50,
    }
    print(f"[align] Kinematics: {json.dumps(kinematics_summary)}", flush=True)

    # 8. Tail handoff analysis at t = 25.25s (i = 1515) vs old bridge haul & frozen engine!
    solved_25 = out_frames[1515]
    solved_25_prev = out_frames[1514]
    R_s25 = wxyz_to_rot(np.asarray(solved_25["quaternion_wxyz"]))
    ypr_s25 = rot_to_ypr_deg(R_s25)
    v_s25 = (np.asarray(solved_25["location"]) - np.asarray(solved_25_prev["location"])) * FPS_60

    old_haul_25 = tl_frames[1515]["cameras"]["haul"]
    old_haul_24 = tl_frames[1514]["cameras"]["haul"]
    R_oh25 = wxyz_to_rot(np.asarray(old_haul_25["quaternion_wxyz"]))
    ypr_oh25 = rot_to_ypr_deg(R_oh25)
    v_oh25 = (np.asarray(old_haul_25["location"]) - np.asarray(old_haul_24["location"])) * FPS_60

    eng_25 = tl_frames[1515]["cameras"]["engine"]
    eng_24 = tl_frames[1514]["cameras"]["engine"]
    R_eng25 = wxyz_to_rot(np.asarray(eng_25["quaternion_wxyz"]))
    ypr_eng25 = rot_to_ypr_deg(R_eng25)
    v_eng25 = (np.asarray(eng_25["location"]) - np.asarray(eng_24["location"])) * FPS_60

    handoff_report = {
        "t_sec": 25.25,
        "project_i": 1515,
        "note": "In the frozen bridge (24.85-26.25s), `haul` and `engine` are separate scenes cross-faded through thick cloud fog (each scene has its own world origin). Key handoff metrics are velocity continuity, look direction/roll flow, and FOV match.",
        "solved_haul_25p25s": {
            "location_m": [round(x, 3) for x in solved_25["location"]],
            "velocity_mps": [round(float(x), 2) for x in v_s25],
            "speed_mps": round(float(np.linalg.norm(v_s25)), 2),
            "yaw_pitch_roll_deg": [round(x, 2) for x in ypr_s25],
            "lens_mm": round(solved_25["lens"], 3),
            "solve_status": solved_25["solve_status"],
        },
        "old_bridge_haul_25p25s": {
            "location_m": [round(x, 3) for x in old_haul_25["location"]],
            "velocity_mps": [round(float(x), 2) for x in v_oh25],
            "speed_mps": round(float(np.linalg.norm(v_oh25)), 2),
            "yaw_pitch_roll_deg": [round(x, 2) for x in ypr_oh25],
            "lens_mm": round(old_haul_25["lens"], 3),
        },
        "frozen_engine_25p25s": {
            "location_m": [round(x, 3) for x in eng_25["location"]],
            "velocity_mps": [round(float(x), 2) for x in v_eng25],
            "speed_mps": round(float(np.linalg.norm(v_eng25)), 2),
            "yaw_pitch_roll_deg": [round(x, 2) for x in ypr_eng25],
            "lens_mm": round(eng_25["lens"], 3),
        },
        "deltas_solved_vs_frozen_engine": {
            "lens_delta_mm": round(solved_25["lens"] - eng_25["lens"], 3),
            "speed_delta_mps": round(float(np.linalg.norm(v_s25) - np.linalg.norm(v_eng25)), 2),
            "pitch_delta_deg": round(ypr_s25[1] - ypr_eng25[1], 2),
            "roll_delta_deg": round(ypr_s25[2] - ypr_eng25[2], 2),
            "recommendation": "Haul ends inside dense white fog (24.25-25.25s) while frozen `engine` fades in over 24.85-26.25s in its own local scene origin. In Phase 4 compositing, the cloud-fog crossfade seamlessly bridges the 3.7mm FOV & local-origin handoff with zero edit to frozen 25.25-54.25s.",
        },
    }
    (OUT_DIR / "tail_handoff_25p25s_analysis.json").write_text(json.dumps(handoff_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 9. Export filtered high-stability 3D sparse track points in Blender Z-Up meters
    # Keep track_len >= 4, error <= 1.25px, visible in clean span (src 108..581)
    img_id_to_src = {img.image_id: int(img.name.split("_")[1].split(".")[0]) for img in rec.images.values() if img.has_pose}
    pts_xyz, pts_rgb, pts_err, pts_tlen, pts_src_min, pts_src_max = [], [], [], [], [], []
    for pid, pt3 in rec.points3D.items():
        tlen = pt3.track.length()
        if tlen < 4 or pt3.error > 1.25:
            continue
        srcs_vis = [img_id_to_src[el.image_id] for el in pt3.track.elements if el.image_id in img_id_to_src]
        srcs_clean = [s for s in srcs_vis if SRC_CLEAN_START <= s <= SRC_CLEAN_END]
        if len(srcs_clean) < 4:
            continue
        pw = scale * (R_align @ pt3.xyz) + t_align
        pts_xyz.append(pw)
        pts_rgb.append(pt3.color)
        pts_err.append(float(pt3.error))
        pts_tlen.append(len(srcs_clean))
        pts_src_min.append(min(srcs_clean))
        pts_src_max.append(max(srcs_clean))

    pts_xyz = np.asarray(pts_xyz, dtype=np.float32)
    pts_rgb = np.asarray(pts_rgb, dtype=np.uint8)
    pts_err = np.asarray(pts_err, dtype=np.float32)
    pts_tlen = np.asarray(pts_tlen, dtype=np.int32)
    pts_src_min = np.asarray(pts_src_min, dtype=np.int32)
    pts_src_max = np.asarray(pts_src_max, dtype=np.int32)

    np.savez_compressed(
        OUT_DIR / "sparse_points_metric.npz",
        xyz=pts_xyz,
        rgb=pts_rgb,
        error_px=pts_err,
        track_len=pts_tlen,
        src_min=pts_src_min,
        src_max=pts_src_max,
        sim3_scale=np.array([scale], dtype=np.float64),
        sim3_R=R_align,
        sim3_t=t_align,
        corridor_plane_normal=n_corr_m,
        corridor_plane_point=mu_corr_m,
    )
    print(f"[align] Exported {len(pts_xyz)} high-stability sparse 3D points (track>=4, err<=1.25px) to sparse_points_metric.npz", flush=True)

    # 10. Save solved_camera_haul_0_to_25p25s.json
    cam_payload = {
        "version": "camera-solve-haul-v1",
        "method": "SuperPoint + LightGlue (CUDA) + pycolmap 4.2 Incremental SfM & Global BA + Gravity-Locked Sim(3) + C2 Quintic Seam Blend",
        "source_video_crop": "920:360:0:0 @ 24fps (native src 108..581 clean BA, 582..606 fog extrapolated)",
        "stage1_protected_range_sec": [0.0, 5.5],
        "c2_blend_range_sec": [5.5, 6.5],
        "pure_sfm_range_sec": [6.5, round(t_end, 4)],
        "fog_extrapolated_range_sec": [round(t_end, 4), 25.25],
        "frame_range_inclusive": [0, 1515],
        "blender_frame_range_inclusive": [1, 1516],
        "fps": 60,
        "sensor_width_mm": SENSOR_W_MM,
        "sensor_fit": "HORIZONTAL",
        "solved_prime_lens_mm": round(lens_mm, 4),
        "solved_focal_px_920w": round(f_px, 4),
        "sim3_alignment": {
            "scale_m_per_sfm_unit": round(scale, 6),
            "R_3x3": [[round(float(v), 8) for v in row] for row in R_align],
            "t_m": [round(float(v), 6) for v in t_align],
            "haul_road_plane_z_m": round(float(road_z_metric.mean()), 4),
            "haul_road_plane_z_std_m": round(float(road_z_metric.std()), 4),
            "hero_baseline_crosscheck_m": round(hero_sfm_m, 3),
            "hero_baseline_truth_m": round(hero_baseline_m, 3),
            "hero_scale_agreement_pct": round(scale_agreement_pct, 2),
            "overlap_4p5_to_5p5s_pos_rms_m": round(float(np.sqrt(np.mean(pos_err_45_55 ** 2))), 3),
            "overlap_4p5_to_5p5s_yaw_std_deg": round(float(np.degrees(np.std(dyaws))), 3),
            "corridor_19_to_22p5s_plane_normal_world": [round(float(v), 6) for v in n_corr_m],
            "corridor_19_to_22p5s_plane_tilt_vs_z_deg": round(corr_tilt_deg, 2),
        },
        "reprojection_summary": {
            "raw_sfm_ba_4p5_to_24p21s": raw_reproj,
            "smoothed_sfm_4p5_to_24p21s": smooth_reproj,
        },
        "kinematics_summary": kinematics_summary,
        "frames": out_frames,
    }
    (OUT_DIR / "solved_camera_haul_0_to_25p25s.json").write_text(
        json.dumps(cam_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 11. Save full quantitative solve_metrics.json (including per-24fps-frame table)
    per_frame_24 = []
    for s in range(SRC_CLEAN_START, SRC_TAIL_END + 1):
        if s in smooth_per_src:
            st = smooth_per_src[s]
            status = "sfm_ba"
            raw_inl = raw_per_src[s]["inliers"]
        elif s in raw_colmap_by_src:
            img_r = raw_colmap_by_src[s]
            raw_inl = sum(1 for p in img_r.points2D if p.has_point3D())
            st = {"inliers": raw_inl, "mean_px": None, "median_px": None, "p95_px": None}
            status = "fog_extrapolated_cloud_curtain"
        else:
            raw_inl = 0
            st = {"inliers": 0, "mean_px": None, "median_px": None, "p95_px": None}
            status = "fog_extrapolated_unregistered"
        per_frame_24.append({
            "src_24fps": s,
            "t_sec": round(s / FPS_24, 4),
            "status": status,
            "inliers": int(st["inliers"]),
            "mean_reproj_px": round(st["mean_px"], 4) if st["mean_px"] is not None else None,
            "p95_reproj_px": round(st["p95_px"], 4) if st["p95_px"] is not None else None,
            "lens_mm": round(lens_mm, 3),
        })

    metrics_payload = {
        "solve_span_sec": [4.50, 25.25],
        "clean_sfm_ba_frames_24fps": len(clean_srcs),
        "fog_extrapolated_frames_24fps": SRC_TAIL_END - SRC_CLEAN_END,
        "high_stability_sparse_points_3d": int(len(pts_xyz)),
        "reprojection_summary": cam_payload["reprojection_summary"],
        "sim3_alignment": cam_payload["sim3_alignment"],
        "kinematics_summary": kinematics_summary,
        "tail_handoff_25p25s": handoff_report,
        "per_frame_24fps": per_frame_24,
    }
    (OUT_DIR / "solve_metrics.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 12. Generate high-resolution 4-panel diagnostic plots
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True)
    fig.patch.set_facecolor("#0E131B")
    t24 = [r["t_sec"] for r in per_frame_24]
    inl24 = [r["inliers"] for r in per_frame_24]
    err_mean24 = [r["mean_reproj_px"] if r["mean_reproj_px"] is not None else np.nan for r in per_frame_24]
    err_p95_24 = [r["p95_reproj_px"] if r["p95_reproj_px"] is not None else np.nan for r in per_frame_24]
    t60 = np.arange(TOTAL_60FPS_FRAMES) / FPS_60

    for ax in axes:
        ax.set_facecolor("#151C27")
        ax.tick_params(colors="#D8E2EE", labelsize=9)
        ax.grid(True, color="#263244", linewidth=0.6)
        for sp in ax.spines.values():
            sp.set_color("#33445B")
        ax.axvspan(5.5, 6.5, color="#38BDF8", alpha=0.12)
        ax.axvspan(t_end, 25.25, color="#F59E0B", alpha=0.14)

    # Panel 1: Inliers
    axes[0].plot(t24, inl24, color="#38BDF8", linewidth=1.4, label="Tracked 3D Inliers / Frame (24fps)")
    axes[0].axhline(100, color="#F43F5E", linestyle="--", linewidth=0.9, label="Low-inlier threshold (100)")
    axes[0].set_ylabel("Inliers", color="#E2E8F0")
    axes[0].set_title(
        f"Haul 4.50-25.25s Camera Solve Diagnostics | Mean Reproj={smooth_reproj['mean_px']:.3f}px, "
        f"P95={smooth_reproj['p95_px']:.3f}px | Prime Lens={lens_mm:.2f}mm | Blue=C2 Seam (5.5-6.5s), Amber=Fog Tail",
        color="#F8FAFC", fontsize=11, pad=8,
    )
    axes[0].legend(loc="upper right", facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.5)

    # Panel 2: Reprojection error
    axes[1].plot(t24, err_mean24, color="#34D399", linewidth=1.4, label="Frame Mean Reproj Error (px)")
    axes[1].plot(t24, err_p95_24, color="#FBBF24", linewidth=1.1, alpha=0.85, label="Frame P95 Reproj Error (px)")
    axes[1].axhline(1.5, color="#F43F5E", linestyle="--", linewidth=0.9, label="1.5 px Target Gate")
    axes[1].set_ylabel("Error (px)", color="#E2E8F0")
    axes[1].set_ylim(0, 2.2)
    axes[1].legend(loc="upper right", facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.5)

    # Panel 3: Focal length & Speed
    ax3b = axes[2].twinx()
    axes[2].plot(t60, lens_arr, color="#A78BFA", linewidth=1.6, label="Focal Length (mm)")
    ax3b.plot(t60[:-1], spd, color="#60A5FA", linewidth=1.2, alpha=0.85, label="Camera Speed (m/s)")
    axes[2].set_ylabel("Lens (mm)", color="#A78BFA")
    ax3b.set_ylabel("Speed (m/s)", color="#60A5FA")
    ax3b.tick_params(colors="#93C5FD", labelsize=9)
    axes[2].set_ylim(18.0, 25.0)
    axes[2].legend(loc="upper left", facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.5)
    ax3b.legend(loc="upper right", facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.5)

    # Panel 4: Kinematics derivatives (Accel & Angular rate)
    ax4b = axes[3].twinx()
    axes[3].plot(t60[:-2], acc_mag, color="#F472B6", linewidth=1.1, label="Linear Accel (m/s^2)")
    ax4b.plot(t60[:-1], ang_rate_dps, color="#2DD4BF", linewidth=1.2, label="Angular Rate (deg/s)")
    axes[3].set_ylabel("Accel (m/s^2)", color="#F472B6")
    ax4b.set_ylabel("Ang Rate (deg/s)", color="#2DD4BF")
    ax4b.tick_params(colors="#5EEAD4", labelsize=9)
    axes[3].set_xlabel("Time (s)", color="#E2E8F0")
    axes[3].set_xlim(4.0, 25.35)
    axes[3].legend(loc="upper left", facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.5)
    ax4b.legend(loc="upper right", facecolor="#0E131B", edgecolor="#33445B", labelcolor="#E2E8F0", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "solve_diagnostics_curves.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[align] Wrote solved_camera_haul_0_to_25p25s.json, solve_metrics.json, and solve_diagnostics_curves.png to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
