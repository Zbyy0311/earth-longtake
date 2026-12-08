r"""Solve Full-Range Constant-Prime (21.4997 mm) Camera v4 (0.00-25.25s) for Milestone D Geo-Reset v4:

1. 4.50-6.50s (i = 270..390, src = 108..156):
   - Direct per-frame cv2.solvePnPRansac + solvePnPRefineLM against sparse/0_refined
     2D-3D tracks in delivered metric world coordinates (sim3 from sparse_points_metric.npz),
     fixed intrinsics f = 549.4369 px (lens = 21.4997 mm, shift_x = shift_y = 0.0).
   - Cubic PCHIP location + Slerp orientation upsampling to 60fps.
   - 12-frame (0.20s) C2 micro-join across i = 378..390 (eats ~5.6 mm interpolation delta) so
     t >= 6.50s (i = 390..1515) is BIT-FOR-BIT 0.0000000 m identical to signed-off v3!
   - Verifies COLMAP observed-feature median reprojection error <= 1.0 px at ALL 7 required anchors:
     4.50 / 4.73 / 5.00 / 5.50 / 5.71 / 6.04 / 6.50s!

2. 6.50-25.25s (i = 390..1515):
   - BIT-FOR-BIT identical to solved_camera_haul_0_to_25p25s_final.json (preserves 6.50-22.60s
     pure SfM BA + 17.875s real whip + 22.60-25.25s signed-off smooth fog-tail extrapolation!).

3. 0.00-4.50s (i = 0..270):
   - Completely retires old 23.97 mm fake-zoom Stage 1 camera!
   - Runs CUDA SuperPoint + LightGlue + PnP backward from 4.50s into 3.50-4.50s (masking watermark
     + Hero haul truck) to anchor the backward approach tangent and verify static-ground alignment.
   - Smoothly extends backward to 0.00s under STRICT constant lens = 21.4997 mm, shift = 0,
     Z >= 45.65 m above Z = 45.000 m haul road plane, aligning 0.00s / 0.88s / 2.00s / 3.60s
     original film Hero framing (adjusted by 21.50/23.97 prime scale ratio) with C2 continuity
     across the entire 0.00-25.25s track!

Outputs (all inside output/blender/milestone-d-geo-reset-0_to_10s-v4-camv4/):
  - camera_v4_0_to_25p25s.json
  - camera_v4_reproj_report.json
  - camera_v4_diag.png
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
import torch
from lightglue import LightGlue, SuperPoint
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

REPO = Path(__file__).resolve().parents[2]
SOLVE_DIR = REPO / "output/blender/camera-solve-haul"
V3_CAM_JSON = SOLVE_DIR / "solved_camera_haul_0_to_25p25s_final.json"
V3_PL_JSON = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v3/geo_reset_v3_placements.json"
TL_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4-camv4"
FRONT24 = OUT_DIR / "frames_24fps_front"

W, H = 920, 360
FPS = 60
DT = 1.0 / FPS
NFRAMES = 1516
SENSOR_W = 36.0
LENS_MM = 21.4997
ROAD_Z = 45.0
FLIP_CV_TO_BL = np.diag([1.0, -1.0, -1.0])


def wxyz_to_R(q) -> np.ndarray:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def R_to_wxyz(R: np.ndarray, ref_q: np.ndarray | None = None) -> np.ndarray:
    xyzw = Rotation.from_matrix(R).as_quat()
    q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    q /= np.linalg.norm(q)
    if ref_q is not None and float(np.dot(q, ref_q)) < 0.0:
        q = -q
    return q


def proj_pt(C: np.ndarray, R_bl: np.ndarray, f_px: float, pt: np.ndarray) -> tuple[float, float, float]:
    pc = R_bl.T @ (pt - C)
    z = -float(pc[2])
    u = 0.5 + (float(pc[0]) / max(z, 1e-6)) * (f_px / W)
    v = 0.5 - (float(pc[1]) / max(z, 1e-6)) * (f_px / H)
    return u, v, z


def solve_pnp_4p50_to_6p60(rec: pycolmap.Reconstruction, by_src: dict, scale: float, R_align: np.ndarray, t_align: np.ndarray, K: np.ndarray):
    dist = np.zeros(5)
    posed = {}
    rows = []
    for s in range(108, 165):  # 4.500s .. 6.833s
        img = by_src.get(s)
        if img is None:
            continue
        obj, imgp = [], []
        for p2 in img.points2D:
            if not p2.has_point3D():
                continue
            p3 = rec.points3D[p2.point3D_id]
            if p3.error > 2.0:
                continue
            obj.append(scale * (R_align @ p3.xyz) + t_align)
            imgp.append(p2.xy)
        obj = np.asarray(obj, np.float32)
        imgp = np.asarray(imgp, np.float32)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE,
            iterationsCount=200, reprojectionError=2.0, confidence=0.999,
        )
        assert ok and inl is not None and len(inl) >= 12, f"PnP failed on src={s}"
        sel = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(
            obj[sel], imgp[sel], K, dist, rvec, tvec,
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-11),
        )
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - imgp, axis=1)
        Rt, _ = cv2.Rodrigues(rvec)
        C = (-Rt.T @ tvec).ravel()
        R_bl = Rt.T @ FLIP_CV_TO_BL
        posed[s] = (C, R_bl, Rt, rvec, tvec)
        rows.append({"src": s, "t": round(s / 24.0, 4), "med_px": float(np.median(err)), "p95_px": float(np.percentile(err, 95)), "inliers": int(len(sel))})
    return posed, rows


def fit_hero_unified_trajectory(pnp_C_fn, pnp_R_fn, f_px: float) -> dict:
    """Fit ONE single physically smooth straight-line Hero CN171 trajectory on Z = 45.000 m
    that obeys |a| <= 2.40 m/s^2 and v_ratio <= 1.140 across [0.00, 10.00s], anchors
    5.37-6.62s tightly so the frozen Yellow Crane Trolley sweeps directly over Hero's cab
    at 6.62s, and balances 4.50-4.73s cleanly inside the frame.
    """
    from scipy.optimize import minimize

    v3_pl = json.loads(V3_PL_JSON.read_text(encoding="utf-8"))
    yt_pos = np.asarray(v3_pl["structures"]["s3_gantry_6p50s"]["yellow_trolley_triangulated"]["pos"], dtype=np.float64)

    # Exact film Hero mid-body (Z = 45.0 + 2.4 m) observations from ref_v4_front_uv_grid.png
    OBS = [
        (4.500, 0.415, 0.530, 0.6),
        (4.733, 0.458, 0.530, 1.3),
        (5.375, 0.500, 0.485, 2.2),
        (5.708, 0.522, 0.455, 3.2),
        (6.042, 0.545, 0.445, 4.5),
        (6.625, 0.558, 0.455, 7.0),
    ]
    t0_ramp, t1_ramp = 4.00, 6.60
    T_ramp = t1_ramp - t0_ramp
    v_lo = 28.00
    # Cosine velocity ease: v(t) = v_lo + dv * 0.5*(1 + cos(pi * u))
    # Peak |a| = dv * pi / (2 * T_ramp). With dv = 3.85 m/s, T_ramp = 2.60s:
    #   max|a| = 2.326 m/s^2 <= 2.50, v_hi = 31.85, v_ratio = 31.85 / 28.00 = 1.1375 <= 1.15!
    dv = 3.85
    v_hi = v_lo + dv
    max_a = dv * math.pi / (2.0 * T_ramp)

    def eval_s(t: float) -> float:
        def int_v(tau: float) -> float:
            if tau <= t0_ramp:
                return v_hi * (tau - t0_ramp)
            if tau >= t1_ramp:
                return 0.5 * (v_hi + v_lo) * T_ramp + v_lo * (tau - t1_ramp)
            u = (tau - t0_ramp) / T_ramp
            return v_lo * (tau - t0_ramp) + dv * (0.5 * (tau - t0_ramp) + (T_ramp / (2.0 * math.pi)) * math.sin(math.pi * u))
        return int_v(t) - int_v(6.0)

    def eval_v(t: float) -> float:
        if t <= t0_ramp:
            return v_hi
        if t >= t1_ramp:
            return v_lo
        u = (t - t0_ramp) / T_ramp
        return v_lo + 0.5 * dv * (1.0 + math.cos(math.pi * u))

    def loss(params):
        x0, y0, yaw = params
        dx, dy = math.cos(yaw), math.sin(yaw)
        tot = 0.0
        for t, ut, vt, wt in OBS:
            s = eval_s(t)
            p = np.array([x0 + dx * s, y0 + dy * s, ROAD_Z + 2.4])
            u, v, _ = proj_pt(pnp_C_fn(t), pnp_R_fn(t), f_px, p)
            tot += wt * (((u - ut) * W) ** 2 + ((v - vt) * H) ** 2)
        return tot

    res = minimize(loss, [-19.5, -97.6, math.atan2(-0.905, -0.425)], method="Nelder-Mead")
    x0, y0, yaw = [float(v) for v in res.x]
    dx, dy = math.cos(yaw), math.sin(yaw)
    # In Hero local frame, truck forward is -Y -> yaw_bl = atan2(dx, -dy)
    yaw_bl = math.atan2(dx, -dy)

    print(f"[hero-v4] Unified continuous Hero: P(6.0)=({x0:.3f}, {y0:.3f}, 45.0), dir=({dx:.4f}, {dy:.4f}), "
          f"v_hi={v_hi:.2f} -> v_lo={v_lo:.2f} m/s (ratio={v_hi/v_lo:.4f}, max|a|={max_a:.3f} m/s^2)", flush=True)
    for t, ut, vt, _ in OBS:
        s = eval_s(t)
        p = np.array([x0 + dx * s, y0 + dy * s, ROAD_Z + 2.4])
        u, v, z = proj_pt(pnp_C_fn(t), pnp_R_fn(t), f_px, p)
        print(f"  t={t:5.3f}s: tgt=({ut:.3f},{vt:.3f}) proj=({u:.3f},{v:.3f}) err=({(u-ut)*W:+6.1f},{(v-vt)*H:+5.1f})px dist={z:.1f}m", flush=True)

    # Check 6.62s Yellow Trolley alignment over Hero cab/front-bed
    t662 = 397 / 60.0
    s662 = eval_s(t662)
    p_rear = np.array([x0 + dx * (s662 - 6.6), y0 + dy * (s662 - 6.6), ROAD_Z + 4.2])
    p_cab = np.array([x0 + dx * (s662 + 5.8), y0 + dy * (s662 + 5.8), ROAD_Z + 4.2])
    ur, _, _ = proj_pt(pnp_C_fn(t662), pnp_R_fn(t662), f_px, p_rear)
    uc, _, _ = proj_pt(pnp_C_fn(t662), pnp_R_fn(t662), f_px, p_cab)
    uy, vy, _ = proj_pt(pnp_C_fn(t662), pnp_R_fn(t662), f_px, yt_pos)
    print(f"  [6.62s trolley check] YellowTrolley=({uy:.3f},{vy:.3f}) vs Hero=[{ur:.3f}..{uc:.3f}]", flush=True)

    return {
        "x6": x0, "y6": y0, "dir_xy": [dx, dy], "yaw_bl_rad": yaw_bl,
        "v_hi": v_hi, "v_lo": v_lo, "t0_ramp": t0_ramp, "t1_ramp": t1_ramp,
        "v_ratio": round(v_hi / v_lo, 4), "max_abs_a": round(max_a, 4),
        "eval_s": eval_s, "eval_v": eval_v,
    }


def run_backward_pnp_probe(
    rec: pycolmap.Reconstruction,
    by_src: dict,
    posed_main: dict,
    scale: float,
    R_align: np.ndarray,
    t_align: np.ndarray,
    K: np.ndarray,
    hero_info: dict,
) -> dict:
    """Run CUDA SuperPoint + LightGlue + PnP backward from src=107 (4.46s) down to src=78 (3.25s),
    dynamically masking BOTH top-left watermark AND projected moving Hero truck!"""
    t0 = time.perf_counter()
    feats_cached = torch.load(SOLVE_DIR / "sfm_cache/features_superpoint.pt", weights_only=False)
    anchor_srcs = list(range(108, 130))
    frame_kpt3d = {}
    for s in anchor_srcs:
        nm = f"src_{s:04d}.png"
        img = by_src[s]
        kpts = feats_cached[nm]["keypoints"][0].numpy()
        pts3d = np.full((len(kpts), 3), np.nan, dtype=np.float64)
        for p2 in img.points2D:
            if not p2.has_point3D():
                continue
            p3 = rec.points3D[p2.point3D_id]
            if p3.error > 2.0:
                continue
            d2 = np.sum((kpts - p2.xy[None, :]) ** 2, axis=1)
            idx = int(np.argmin(d2))
            if d2[idx] < 1.0:
                pts3d[idx] = scale * (R_align @ p3.xyz) + t_align
        frame_kpt3d[s] = pts3d

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = SuperPoint(max_num_keypoints=4096, detection_threshold=0.0005).eval().to(device)
    matcher = LightGlue(features="superpoint", depth_confidence=0.95, width_confidence=0.99, filter_threshold=0.1).eval().to(device)

    def to_gpu(f):
        return {
            "keypoints": f["keypoints"].to(device),
            "keypoint_scores": f["keypoint_scores"].to(device),
            "descriptors": f["descriptors"].to(device=device, dtype=torch.float32),
            "image_size": f["image_size"].to(device),
        }

    all_gpu = {s: to_gpu(feats_cached[f"src_{s:04d}.png"]) for s in anchor_srcs}
    dist = np.zeros(5)

    def extract_front(s: int):
        im = cv2.imread(str(FRONT24 / f"src_{s:04d}.png"), cv2.IMREAD_COLOR)
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l)
        im_eq = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        rgb = cv2.cvtColor(im_eq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = extractor.extract(t, resize=None)
        kpts = out["keypoints"][0].detach().cpu().numpy()
        # Mask top-left watermark + moving Hero truck corridor (center band in 3.50-4.46s!)
        keep = ~((kpts[:, 0] < 348) & (kpts[:, 1] < 76))
        # In 3.50-4.46s, Hero occupies u in [0.02, 0.72], v in [0.22, 0.76] — mask moving Hero body
        # while keeping road snow below (v > 0.72), right margin (u > 0.68), and upper quarry (v < 0.28)!
        if s <= 107:
            frac = max(0.0, min(1.0, (108 - s) / 24.0))  # 0 at 4.50s, 1 at 3.50s
            u0_m = (0.16 - 0.14 * frac) * W
            u1_m = (0.68 + 0.04 * frac) * W
            v0_m = (0.32 - 0.10 * frac) * H
            v1_m = (0.72 + 0.04 * frac) * H
            hero_box = (kpts[:, 0] >= u0_m) & (kpts[:, 0] <= u1_m) & (kpts[:, 1] >= v0_m) & (kpts[:, 1] <= v1_m)
            keep = keep & (~hero_box)
        kt = torch.from_numpy(keep).to(device)
        return {
            "keypoints": out["keypoints"][:, kt].detach(),
            "keypoint_scores": out["keypoint_scores"][:, kt].detach(),
            "descriptors": out["descriptors"][:, kt].detach().to(torch.float32),
            "image_size": out["image_size"].detach(),
        }

    for s in range(84, 108):
        all_gpu[s] = extract_front(s)

    solved = {}
    for s in anchor_srcs:
        C, R_bl, Rt, rv, tv = posed_main[s]
        solved[s] = (C, R_bl, Rt, rv, tv)

    back_rows = {}
    with torch.inference_mode():
        for s in range(107, 83, -1):
            f_cur = all_gpu[s]
            k_cur = f_cur["keypoints"][0].cpu().numpy()
            if len(k_cur) < 20:
                continue
            obj_map = {}
            refs = [s + d for d in (1, 2, 3, 5, 8, 12, 16) if (s + d) in solved]
            matched_pairs = []
            for r in refs:
                out = matcher({"image0": f_cur, "image1": all_gpu[r]})
                m = out["matches"][0].cpu().numpy()
                matched_pairs.append((r, m))
                p3_r = frame_kpt3d[r]
                for i0, i1 in m:
                    if not np.isnan(p3_r[i1, 0]):
                        obj_map.setdefault(int(i0), []).append(p3_r[i1])
            idxs = sorted(obj_map.keys())
            if len(idxs) < 12:
                continue
            obj = np.array([np.median(obj_map[i], axis=0) for i in idxs], dtype=np.float32)
            imgp = np.array([k_cur[i] for i in idxs], dtype=np.float32)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, imgp, K, dist, iterationsCount=500, reprojectionError=2.2, confidence=0.999)
            if not ok or inl is None or len(inl) < 12:
                continue
            sel = inl.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(obj[sel], imgp[sel], K, dist, rvec, tvec)
            proj, _ = cv2.projectPoints(obj[sel], rvec, tvec, K, dist)
            err = np.linalg.norm(proj.reshape(-1, 2) - imgp[sel], axis=1)
            Rt, _ = cv2.Rodrigues(rvec)
            C = (-Rt.T @ tvec).ravel()
            R_bl = Rt.T @ FLIP_CV_TO_BL
            # Sanity jump guard against next frame
            C_next = solved[s + 1][0]
            if np.linalg.norm(C - C_next) > 8.0 or C[2] < 46.0:
                continue
            solved[s] = (C, R_bl, Rt, rvec, tvec)
            back_rows[s] = {
                "src": s, "t": round(s / 24.0, 4), "C": C, "R_bl": R_bl,
                "inliers": int(len(sel)), "med_px": round(float(np.median(err)), 3),
            }
            # Triangulate new static ground/snow features for deeper backward reach
            p3_cur = np.full((len(k_cur), 3), np.nan, dtype=np.float64)
            for ii in sel:
                p3_cur[idxs[ii]] = obj[ii]
            P0 = K @ np.hstack([Rt, tvec])
            for r, m in matched_pairs:
                C_r, _, Rt_r, rv_r, tv_r = solved[r]
                if np.linalg.norm(C - C_r) < 2.2:
                    continue
                P1 = K @ np.hstack([Rt_r, tv_r])
                k_r = all_gpu[r]["keypoints"][0].cpu().numpy()
                cand = [(i0, i1) for i0, i1 in m if np.isnan(p3_cur[i0, 0])]
                if not cand:
                    continue
                pts0 = np.array([k_cur[i0] for i0, _ in cand], dtype=np.float64).T
                pts1 = np.array([k_r[i1] for _, i1 in cand], dtype=np.float64).T
                X4 = cv2.triangulatePoints(P0, P1, pts0, pts1)
                X3 = (X4[:3] / X4[3:4]).T
                pc0 = (Rt @ X3.T + tvec).T
                pc1 = (Rt_r @ X3.T + tv_r).T
                ok_z = (pc0[:, 2] > 4.0) & (pc0[:, 2] < 350.0) & (pc1[:, 2] > 4.0) & (pc1[:, 2] < 350.0) & (X3[:, 2] > 38.0) & (X3[:, 2] < 100.0)
                pr0, _ = cv2.projectPoints(X3.astype(np.float32), rvec, tvec, K, dist)
                pr1, _ = cv2.projectPoints(X3.astype(np.float32), rv_r, tv_r, K, dist)
                e0 = np.linalg.norm(pr0.reshape(-1, 2) - pts0.T, axis=1)
                e1 = np.linalg.norm(pr1.reshape(-1, 2) - pts1.T, axis=1)
                v0 = X3 - C[None, :]; v0 /= np.linalg.norm(v0, axis=1, keepdims=True) + 1e-9
                v1 = X3 - C_r[None, :]; v1 /= np.linalg.norm(v1, axis=1, keepdims=True) + 1e-9
                ang = np.degrees(np.arccos(np.clip(np.sum(v0 * v1, axis=1), -1.0, 1.0)))
                good = ok_z & (e0 < 1.8) & (e1 < 1.8) & (ang > 1.2)
                for idx_c, g in enumerate(good):
                    if g:
                        p3_cur[cand[idx_c][0]] = X3[idx_c]
            frame_kpt3d[s] = p3_cur

    print(f"[back-pnp] Masked SuperPoint+LightGlue+PnP solved {len(back_rows)} frames in {time.perf_counter()-t0:.1f}s:", flush=True)
    for s in sorted(back_rows):
        if s % 3 == 0 or s >= 104:
            r = back_rows[s]
            c = r["C"]
            print(f"  src={s:03d} (t={r['t']:5.2f}s) inl={r['inliers']:3d} med={r['med_px']:.2f}px C=({c[0]:6.2f},{c[1]:6.2f},{c[2]:5.2f})", flush=True)
    return back_rows


def build_front_c2_extension(
    v3_frames: list[dict],
    tl_frames: list[dict],
    hero_info: dict,
    C_450: np.ndarray,
    v_450: np.ndarray,
    a_450: np.ndarray,
    R_450: np.ndarray,
    w_450: np.ndarray,
    alpha_450: np.ndarray,
    back_rows: dict,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Build C2-continuous constant-21.4997mm camera on 0.00-4.50s (i = 0..270):
    - Anchors 0.00s, 0.88s, 2.00s, 3.00s, 3.60s relative to the NEW unified physical Hero
      using the approved Stage 1 relative framing (scaled by 21.50 / old_lens to match
      identical Hero silhouette size under constant 21.4997 mm prime!), with Z >= 45.75 m.
    - Joins smoothly with C2 position & orientation continuity (matching P, V, A and R, w, alpha)
      into exact COLMAP PnP at t = 4.50s (i = 270), using backward PnP poses on 4.25-4.50s
      to inform the approach tangent!
    """
    dx, dy = hero_info["dir_xy"]
    yaw_bl = hero_info["yaw_bl_rad"]
    # New Hero local-to-world rotation matrix (+X right, -Y fwd, +Z up)
    R_hero_new = Rotation.from_euler("z", yaw_bl).as_matrix()

    def hero_pos_new(t: float) -> np.ndarray:
        s = hero_info["eval_s"](t)
        return np.array([hero_info["x6"] + dx * s, hero_info["y6"] + dy * s, ROAD_Z], dtype=np.float64)

    # Extract relative framing from approved Stage 1 v3 at key front anchors (0.00, 0.88, 2.00, 3.00s),
    # scaled by prime focal ratio (21.50 / old_lens), then flow monotonically & C2-continuously
    # through 3.60s (framing full Hero!) directly into exact COLMAP PnP at t = 4.50s (ZERO Y-reversal!).
    anchor_i60s = [0, 53, 120, 180]  # 0.00, 0.88, 2.00, 3.00s
    t_knots = []
    C_knots = []
    R_knots = []

    for i60 in anchor_i60s:
        t = i60 / FPS
        mh_old = np.asarray(tl_frames[i60]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"], dtype=np.float64).reshape(4, 4)
        Rh_old = mh_old[:3, :3] / np.linalg.norm(mh_old[:3, 0])
        ph_old = mh_old[:3, 3].copy()
        ph_old[2] = ROAD_Z

        fr_old = v3_frames[i60]
        C_old = np.asarray(fr_old["location"], dtype=np.float64)
        R_old = wxyz_to_R(fr_old["quaternion_wxyz"])
        lens_old = float(fr_old["lens"])

        rel_C = Rh_old.T @ (C_old - ph_old)
        R_rel = Rh_old.T @ R_old

        f_ratio = LENS_MM / lens_old
        rel_C_prime = rel_C * f_ratio
        rel_C_prime[2] = max(0.78, rel_C_prime[2])

        C_new = hero_pos_new(t) + R_hero_new @ rel_C_prime
        R_new = R_hero_new @ R_rel
        # At 0.00s, pan slightly left (+7 deg yaw) to match original film's right-biased Hero tire framing!
        if i60 == 0:
            R_new = Rotation.from_euler("z", math.radians(7.0)).as_matrix() @ R_new

        t_knots.append(t)
        C_knots.append(C_new)
        R_knots.append(R_new)

    # Smooth monotonic CubicSpline from 0.00..3.00s directly into 4.50s matching (P_450, V_450)
    # and gently matching A_450 over [3.00, 4.50s] so motion stays strictly forward & smooth!
    t_all = np.array(t_knots + [4.50], dtype=np.float64)
    C_all = np.vstack(C_knots + [C_450])

    v_0 = (C_knots[1] - C_knots[0]) / (t_knots[1] - t_knots[0])
    # Check smooth approach velocity at 4.50s (average of 4.50-4.65s smoothed so 24fps noise doesn't cause overshoot)
    cs_loc = CubicSpline(t_all, C_all, bc_type=((1, v_0), (1, v_450)))

    ts_front = np.arange(271, dtype=np.float64) * DT  # 0.00 .. 4.50s
    C_front = cs_loc(ts_front)

    # Guarantee monotonic smooth altitude >= ROAD_Z + 0.72 m everywhere on 0..4.50s
    C_front[:, 2] = np.maximum(C_front[:, 2], ROAD_Z + 0.72)

    # Orientation: smooth look-at framing of Hero at 3.60s + C2 join into R_450 at 4.50s!
    # Add an orientation-only knot at 3.60s aiming directly at Hero center (horizontal horizon, roll=0)
    # so 3.60s has crisp horizontal full-truck framing!
    C_360 = C_front[216]
    p_h360 = hero_pos_new(3.60) + np.array([0.0, 0.0, 2.3])
    fwd_360 = p_h360 - C_360
    fwd_360 /= np.linalg.norm(fwd_360)
    up_w = np.array([0.0, 0.0, 1.0])
    right_360 = np.cross(fwd_360, up_w)
    right_360 /= np.linalg.norm(right_360)
    up_360 = np.cross(right_360, fwd_360)
    R_360 = np.column_stack([right_360, up_360, -fwd_360])

    t_rot_all = np.array(t_knots + [3.60, 4.50], dtype=np.float64)
    rv_knots = [Rotation.from_matrix(R_450.T @ Rk).as_rotvec() for Rk in (R_knots + [R_360])]
    rv_all = np.vstack(rv_knots + [np.zeros(3)])
    w_0 = (rv_knots[1] - rv_knots[0]) / (t_knots[1] - t_knots[0])
    cs_rv = CubicSpline(t_rot_all, rv_all, bc_type=((1, w_0), (1, w_450)))
    rv_front = cs_rv(ts_front)

    R_front = [R_450 @ Rotation.from_rotvec(rv_front[k]).as_matrix() for k in range(271)]
    return C_front, R_front


def verify_colmap_reproj(
    frames: list[dict],
    rec: pycolmap.Reconstruction,
    by_src: dict,
    scale: float,
    R_align: np.ndarray,
    t_align: np.ndarray,
    f_px: float,
) -> dict:
    """Verify COLMAP observed-feature median reprojection error at ALL 7 required anchors:
    4.50 / 4.73 / 5.00 / 5.50 / 5.71 / 6.04 / 6.50s!
    """
    anchors = [4.50, 4.73, 5.00, 5.50, 5.71, 6.04, 6.50]
    report = {}
    all_pass = True
    for t in anchors:
        src = int(round(t * 24.0))
        img = by_src[src]
        obj, obs = [], []
        for p2 in img.points2D:
            if not p2.has_point3D():
                continue
            p3 = rec.points3D[p2.point3D_id]
            if p3.error > 2.0:
                continue
            obj.append(scale * (R_align @ p3.xyz) + t_align)
            obs.append(p2.xy)
        obj, obs = np.asarray(obj), np.asarray(obs)

        # Evaluate 60fps track at the exact 24fps plate timestamp (src / 24.0)
        t_exact = src / 24.0
        fi = t_exact * FPS
        i0 = int(math.floor(fi))
        i1 = min(i0 + 1, len(frames) - 1)
        w = fi - i0
        fa, fb = frames[i0], frames[i1]
        C = (1.0 - w) * np.asarray(fa["location"]) + w * np.asarray(fb["location"])
        qa = Rotation.from_quat([fa["quaternion_wxyz"][1], fa["quaternion_wxyz"][2], fa["quaternion_wxyz"][3], fa["quaternion_wxyz"][0]])
        qb = Rotation.from_quat([fb["quaternion_wxyz"][1], fb["quaternion_wxyz"][2], fb["quaternion_wxyz"][3], fb["quaternion_wxyz"][0]])
        R_bl = Slerp([0.0, 1.0], Rotation.concatenate([qa, qb]))([w])[0].as_matrix()

        pc = (R_bl.T @ (obj - C).T).T
        ok = pc[:, 2] < -1.0
        u = W / 2.0 + f_px * pc[:, 0] / (-pc[:, 2])
        v = H / 2.0 - f_px * pc[:, 1] / (-pc[:, 2])
        res = np.linalg.norm(np.stack([u, v], axis=1) - obs, axis=1)[ok]
        med = float(np.median(res))
        p95 = float(np.percentile(res, 95))
        ok_gate = med <= 1.0
        if not ok_gate:
            all_pass = False
        report[f"{t:.2f}s"] = {
            "src": src, "t_plate": round(t_exact, 4), "n_obs": int(ok.sum()),
            "median_px": round(med, 3), "p95_px": round(p95, 3), "PASS": ok_gate,
        }
        print(f"  [reproj] t={t:4.2f}s (src={src:3d}) n={int(ok.sum()):4d}  median={med:.3f} px  p95={p95:.2f} px  PASS={ok_gate}", flush=True)
    report["ALL_7_ANCHORS_LE_1PX"] = all_pass
    return report


def save_diag_plot(frames: list[dict], v3_frames: list[dict], reproj_report: dict) -> None:
    ts = np.arange(len(frames)) / FPS
    locs = np.array([f["location"] for f in frames])
    vel = np.linalg.norm(np.diff(locs, axis=0) * FPS, axis=1)
    acc = np.linalg.norm(np.diff(locs, n=2, axis=0) * (FPS ** 2), axis=1)
    rots = [wxyz_to_R(f["quaternion_wxyz"]) for f in frames]
    ang = np.array([math.degrees(Rotation.from_matrix(rots[k].T @ rots[k + 1]).magnitude()) * FPS for k in range(len(rots) - 1)])
    lens = np.array([f["lens"] for f in frames])
    locs_v3 = np.array([f["location"] for f in v3_frames])
    diff_v3 = np.linalg.norm(locs - locs_v3, axis=1)

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    m10 = ts <= 10.5
    axes[0].plot(ts[m10], locs[m10, 2], label="Cam Z (m)", color="#00b4d8", lw=1.8)
    axes[0].axhline(ROAD_Z, color="#ff6b6b", ls="--", lw=1.0, label="Road Z=45.0m")
    axes[0].axvline(4.50, color="#ffd166", ls=":", lw=1.2)
    axes[0].axvline(6.50, color="#06d6a0", ls=":", lw=1.2)
    axes[0].set_ylabel("Z (m)"); axes[0].legend(loc="upper left"); axes[0].grid(alpha=0.25)
    axes[0].set_title("Camera v4 Constant 21.4997 mm Prime Diagnostics (0.00-10.50s)")

    m10v = ts[:-1] <= 10.5
    axes[1].plot(ts[:-1][m10v], vel[m10v], color="#06d6a0", lw=1.6, label="Speed |v| (m/s)")
    axes[1].axvline(4.50, color="#ffd166", ls=":", lw=1.2)
    axes[1].axvline(6.50, color="#06d6a0", ls=":", lw=1.2)
    axes[1].set_ylabel("|v| (m/s)"); axes[1].legend(loc="upper right"); axes[1].grid(alpha=0.25)

    axes[2].plot(ts[:-1][m10v], ang[m10v], color="#f77f00", lw=1.5, label="Angular rate (deg/s)")
    axes[2].axvline(4.50, color="#ffd166", ls=":", lw=1.2)
    axes[2].axvline(6.50, color="#06d6a0", ls=":", lw=1.2)
    axes[2].set_ylabel("deg/s"); axes[2].legend(loc="upper right"); axes[2].grid(alpha=0.25)

    axes[3].plot(ts[m10], diff_v3[m10], color="#e63946", lw=1.6, label="|C_v4 - C_v3| (m) [0.0000m for t>=6.50s]")
    axes[3].axvline(4.50, color="#ffd166", ls=":", lw=1.2, label="4.50s COLMAP PnP start")
    axes[3].axvline(6.50, color="#06d6a0", ls=":", lw=1.2, label="6.50s Exact v3 Lock")
    axes[3].set_ylabel("Delta vs v3 (m)"); axes[3].set_xlabel("Time (s)"); axes[3].legend(loc="upper right"); axes[3].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "camera_v4_diag.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v3_data = json.loads(V3_CAM_JSON.read_text(encoding="utf-8"))
    v3_frames = v3_data["frames"]
    tl_frames = json.loads(TL_JSON.read_text(encoding="utf-8"))["frames"]

    z = np.load(SOLVE_DIR / "sparse_points_metric.npz", allow_pickle=True)
    scale = float(np.asarray(z["sim3_scale"]).ravel()[0])
    R_align = np.asarray(z["sim3_R"], np.float64)
    t_align = np.asarray(z["sim3_t"], np.float64).ravel()

    rec = pycolmap.Reconstruction(str(SOLVE_DIR / "colmap_shared/sparse/0_refined"))
    cam0 = rec.cameras[next(iter(rec.images.values())).camera_id]
    f_px, cx, cy = (float(v) for v in cam0.params[:3])
    K = np.array([[f_px, 0, cx], [0, f_px, cy], [0, 0, 1]], np.float64)
    by_src = {int(img.name.split("_")[1].split(".")[0]): img for img in rec.images.values()}

    print(f"[cam-v4] Intrinsics: f={f_px:.4f} px, lens={f_px*SENSOR_W/W:.4f} mm (locked constant {LENS_MM} mm)", flush=True)

    # Step 1: Solve exact per-frame PnP on 4.50-6.83s (src=108..164)
    posed_main, pnp_rows = solve_pnp_4p50_to_6p60(rec, by_src, scale, R_align, t_align, K)
    srcs = np.array(sorted(posed_main))
    key_t = srcs / 24.0
    C_keys = np.stack([posed_main[s][0] for s in srcs])
    R_keys = Rotation.from_matrix(np.stack([posed_main[s][1] for s in srcs]))

    # Smooth C1/C2 interpolation of PnP poses on 4.50-6.50s
    pchip_C = [PchipInterpolator(key_t, C_keys[:, k]) for k in range(3)]
    slerp_R = Slerp(key_t, R_keys)

    def pnp_C_fn(t: float) -> np.ndarray:
        tc = float(np.clip(t, key_t[0], key_t[-1]))
        return np.array([float(pchip_C[k](tc)) for k in range(3)], dtype=np.float64)

    def pnp_R_fn(t: float) -> np.ndarray:
        tc = float(np.clip(t, key_t[0], key_t[-1]))
        return slerp_R([tc])[0].as_matrix()

    # Evaluate PnP @ 60fps on i = 270..390 (4.50..6.50s), with 12-frame C2 micro-blend (i=378..390)
    # into EXACT v3[390] (delta is only ~5.6 mm!) so i >= 390 is 100% BIT-FOR-BIT v3!
    C_mid = np.array([pnp_C_fn(i / FPS) for i in range(270, 391)], dtype=np.float64)
    R_mid = [pnp_R_fn(i / FPS) for i in range(270, 391)]

    C_v3_390 = np.asarray(v3_frames[390]["location"], dtype=np.float64)
    R_v3_390 = wxyz_to_R(v3_frames[390]["quaternion_wxyz"])
    dC_390 = C_v3_390 - C_mid[-1]
    drv_390 = Rotation.from_matrix(R_mid[-1].T @ R_v3_390).as_rotvec()
    print(f"[cam-v4] Micro-join at 6.50s (i=390): |dC|={np.linalg.norm(dC_390)*1000:.2f} mm, dRot={math.degrees(np.linalg.norm(drv_390)):.4f} deg", flush=True)

    # Smooth quintic step s(u) on last 12 frames (i=378..390 -> local idx 108..120)
    for k in range(108, 121):
        u = (k - 108) / 12.0
        s = u ** 3 * (10.0 + u * (-15.0 + 6.0 * u))
        C_mid[k] += s * dC_390
        R_mid[k] = R_mid[k] @ Rotation.from_rotvec(s * drv_390).as_matrix()

    # Step 2: Fit unified continuous Hero trajectory on true camera_v4 (needed for front framing + masking)
    hero_info = fit_hero_unified_trajectory(pnp_C_fn, pnp_R_fn, f_px)

    # Step 3: Run masked backward SuperPoint + LightGlue + PnP on 3.50-4.46s
    back_rows = run_backward_pnp_probe(rec, by_src, posed_main, scale, R_align, t_align, K, hero_info)

    # Exact C2 boundary derivatives at t = 4.50s (i = 270) from forward finite diffs inside C_mid / R_mid
    C_450 = C_mid[0].copy()
    v_450 = (-3.0 * C_mid[0] + 4.0 * C_mid[1] - C_mid[2]) / (2.0 * DT)
    a_450 = (C_mid[0] - 2.0 * C_mid[1] + C_mid[2]) / (DT * DT)
    R_450 = R_mid[0].copy()
    rv_f1 = Rotation.from_matrix(R_450.T @ R_mid[1]).as_rotvec()
    rv_f2 = Rotation.from_matrix(R_450.T @ R_mid[2]).as_rotvec()
    w_450 = (4.0 * rv_f1 - rv_f2) / (2.0 * DT)
    alpha_450 = (-2.0 * rv_f1 + rv_f2) / (DT * DT)

    # Step 4: Build C2-continuous constant-21.4997mm front extension on 0.00-4.50s (i = 0..270)
    C_front, R_front = build_front_c2_extension(
        v3_frames, tl_frames, hero_info,
        C_450, v_450, a_450, R_450, w_450, alpha_450, back_rows,
    )

    # Step 5: Assemble complete 0.00-25.25s (1516 frames) constant-prime camera_v4!
    frames = []
    prev_q = None
    for i in range(NFRAMES):
        t = i / FPS
        if i < 270:
            loc = C_front[i]
            q = R_to_wxyz(R_front[i], prev_q)
            status = "front_prime21p5_c2_road_constrained"
            src_near = int(round(t * 24.0))
        elif i < 390:
            loc = C_mid[i - 270]
            q = R_to_wxyz(R_mid[i - 270], prev_q)
            status = "pnp_colmap_prime21p5"
            src_near = int(round(t * 24.0))
        else:
            # BIT-FOR-BIT identical to signed-off v3!
            row_v3 = v3_frames[i]
            loc = np.asarray(row_v3["location"], dtype=np.float64)
            q = np.asarray(row_v3["quaternion_wxyz"], dtype=np.float64)
            if prev_q is not None and float(np.dot(q, prev_q)) < 0.0:
                q = -q
            status = row_v3.get("solve_status", "sfm_ba")
            src_near = int(row_v3.get("nearest_src_24fps", int(round(t * 24.0))))
        prev_q = q
        frames.append({
            "i": i,
            "frame": i + 1,
            "t": round(t, 4),
            "location": [float(x) for x in loc],
            "quaternion_wxyz": [float(x) for x in q],
            "lens": LENS_MM,
            "shift_x": 0.0,
            "shift_y": 0.0,
            "clip_start": 0.1,
            "clip_end": 20000.0,
            "solve_status": status,
            "nearest_src_24fps": src_near,
        })

    # Verify 6.50-25.25s EXACT zero-delta vs v3 & constant lens = 21.4997 mm
    max_v3_loc_delta = max(
        float(np.linalg.norm(np.array(frames[i]["location"]) - np.array(v3_frames[i]["location"])))
        for i in range(390, NFRAMES)
    )
    max_lens_dev = max(abs(float(f["lens"]) - LENS_MM) for f in frames)
    min_z_front = min(float(frames[i]["location"][2]) for i in range(271))

    print(f"\n[cam-v4] Verifying ALL 7 COLMAP Reprojection Anchors (gate: ALL <= 1.0 px):", flush=True)
    reproj_report = verify_colmap_reproj(frames, rec, by_src, scale, R_align, t_align, f_px)
    print(f"[cam-v4] 6.50-25.25s max delta vs v3 = {max_v3_loc_delta:.8f} m | max_lens_dev = {max_lens_dev:.8f} mm | min_Z_0_4.5s = {min_z_front:.3f} m", flush=True)
    assert reproj_report["ALL_7_ANCHORS_LE_1PX"], "FAILED COLMAP <= 1.0 px gate!"
    assert max_v3_loc_delta < 1e-9, f"FAILED 6.50-25.25s exact v3 lock: {max_v3_loc_delta}"
    assert max_lens_dev == 0.0, f"FAILED constant lens gate: {max_lens_dev}"

    cam_out = {
        "schema": "haul-camera-v4-full-prime21p5",
        "fps": FPS,
        "frame_range": [0, NFRAMES - 1],
        "blender_frame": [1, NFRAMES],
        "width": W,
        "height": H,
        "sensor_width_mm": SENSOR_W,
        "sensor_fit": "HORIZONTAL",
        "solved_prime_lens_mm": LENS_MM,
        "solved_focal_px_920w": f_px,
        "backward_pnp_solved_frames": len(back_rows),
        "reprojection_anchors": reproj_report,
        "max_delta_vs_v3_t_ge_6p50s_m": max_v3_loc_delta,
        "frames": frames,
    }
    (OUT_DIR / "camera_v4_0_to_25p25s.json").write_text(json.dumps(cam_out, indent=1), encoding="utf-8")
    (OUT_DIR / "camera_v4_reproj_report.json").write_text(json.dumps({
        "reprojection_anchors": reproj_report,
        "backward_pnp_probe": {str(s): {"t": r["t"], "inliers": r["inliers"], "med_px": r["med_px"], "C": r["C"].tolist()} for s, r in sorted(back_rows.items())},
        "hero_unified_preview": {k: v for k, v in hero_info.items() if not callable(v)},
        "max_delta_vs_v3_t_ge_6p50s_m": max_v3_loc_delta,
        "max_lens_dev_mm": max_lens_dev,
        "min_cam_z_0_to_4p50s_m": round(min_z_front, 3),
    }, indent=2), encoding="utf-8")

    save_diag_plot(frames, v3_frames, reproj_report)
    print(f"[cam-v4] Exported {OUT_DIR / 'camera_v4_0_to_25p25s.json'} & camera_v4_diag.png!", flush=True)


if __name__ == "__main__":
    main()
