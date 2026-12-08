"""Step 1 Stop-the-Line Camera, Ground-Plane & Film Truck Probe Audit (0.00-10.00s).

Measures mathematically:
1. Camera world pitch/roll/yaw/lens across 0.00s..10.00s (and checks 4.73s & 5.50-6.50s seam).
2. Exact Hero CN171 & Stage 1 Traffic screen projections at 0.00s, 0.88s, 3.60s, 4.73s.
3. RANSAC plane normal & elevation of sparse_points_metric.npz in:
   - Zone A (4.50-6.00s haul road)
   - Zone B (6.50s mine yard floor)
   - Zone C (9.08s midground flat bench, foreground terrace, and far pit floor)
4. Exact 3D probe CN171 bounding-box projections onto 6.50s and 9.08s film frames
   under BOTH world Z-up and local RANSAC plane normal, comparing pixel width, height,
   screen heading angle, and apparent viewing pitch against original film trucks!
5. Saves diagnostic overlay images & JSON report to output/blender/milestone-d-geo-reset-0_to_10s/audit_step1/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
CAM_JSON = REPO / "output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json"
NPZ_PATH = REPO / "output/blender/camera-solve-haul/sparse_points_metric.npz"
BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
STAGE1_CFG = REPO / "blender/scripts/stage1_calib_v3.json"
REF_DIR = REPO / "output/blender/milestone-d-lookdev-0_to_10s/ref_anchors"
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s/audit_step1"

W, H = 920.0, 360.0
SENSOR_W = 36.0
U_SCALE = 0.501676  # Hero CN171 metric scale factor

# Hero CN171 local bounding box (in local unscaled coordinates: -Y forward, +Z up, tires bottom at Z=0):
# Length: Y in [-13.28, +13.28] (26.56m -> scaled 13.32m)
# Width:  X in [-4.50, +4.50]   (9.00m  -> scaled 4.52m)
# Height: Z in [0.00, 8.60]     (8.60m  -> scaled 4.31m)
CN171_LOCAL_MIN = np.array([-4.50, -13.28, 0.00], dtype=np.float64)
CN171_LOCAL_MAX = np.array([+4.50, +13.28, 8.60], dtype=np.float64)


def wxyz_to_rot(q) -> np.ndarray:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def project_points(frame: dict, pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world 3D points to normalized (u, v) in [0,1]x[0,1] and optical-axis depth z_cam."""
    C = np.asarray(frame["location"], dtype=np.float64)
    R = wxyz_to_rot(np.asarray(frame["quaternion_wxyz"]))
    # Blender cam: +X right, +Y up, -Z forward. OpenCV cam: +X right, +Y down, +Z forward.
    R_w2c = np.diag([1.0, -1.0, -1.0]) @ R.T
    f_px = float(frame["lens"]) * W / SENSOR_W
    sx = float(frame.get("shift_x", 0.0))
    sy = float(frame.get("shift_y", 0.0))
    Pc = (pts_w - C) @ R_w2c.T
    z = Pc[:, 2]
    safe_z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    # Inverse of ray_at_uv:
    # dx = ((u - 0.5) + sx) * W / f_px  =>  u = 0.5 - sx + (Pc_x / z) * f_px / W
    # dy = -((v - 0.5) - sy * W/H) * H / f_px  and Pc_y = -cam_y => Pc_y/z = ((v - 0.5) - sy*W/H) * H / f_px
    # => v = 0.5 + sy * (W / H) + (Pc_y / z) * f_px / H
    u = 0.5 - sx + (Pc[:, 0] / safe_z) * (f_px / W)
    v = 0.5 + sy * (W / H) + (Pc[:, 1] / safe_z) * (f_px / H)
    return u, v, z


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


def intersect_plane(origin: np.ndarray, direction: np.ndarray, p0: np.ndarray, normal: np.ndarray) -> np.ndarray:
    denom = float(np.dot(direction, normal))
    t = float(np.dot(p0 - origin, normal)) / denom
    return origin + t * direction


def fit_ransac_plane(pts: np.ndarray, thresh: float = 1.5, iters: int = 800, seed: int = 42) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit plane n.x + d = 0 with n_z >= 0 via RANSAC + SVD refit on inliers."""
    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    if n_pts < 6:
        return np.array([0.0, 0.0, 1.0]), -45.0, np.ones(n_pts, dtype=bool)
    best_inl = np.zeros(n_pts, dtype=bool)
    best_cnt = 0
    for _ in range(iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        if n[2] < 0:
            n = -n
        d = -float(np.dot(n, p0))
        dist = np.abs(pts @ n + d)
        inl = dist <= thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
    # SVD refit on inliers
    P = pts[best_inl]
    centroid = P.mean(axis=0)
    _, _, vh = np.linalg.svd(P - centroid, full_matrices=False)
    n = vh[-1]
    if n[2] < 0:
        n = -n
    d = -float(np.dot(n, centroid))
    # Recompute inliers
    inl = np.abs(pts @ n + d) <= thresh
    return n, d, inl


def cam_angles_relative_to_up(frame: dict, up_ref: np.ndarray) -> dict:
    R = wxyz_to_rot(np.asarray(frame["quaternion_wxyz"]))
    right = R[:, 0]
    cam_up = R[:, 1]
    fwd = -R[:, 2]
    u = up_ref / np.linalg.norm(up_ref)
    pitch_deg = math.degrees(math.asin(np.clip(float(np.dot(fwd, u)), -1.0, 1.0)))
    # Horizon right vector perpendicular to fwd and u
    roll_deg = math.degrees(math.atan2(float(np.dot(right, u)), float(np.dot(cam_up, u))))
    yaw_deg = math.degrees(math.atan2(fwd[1], fwd[0]))
    return {"pitch_deg": pitch_deg, "roll_deg": roll_deg, "yaw_deg": yaw_deg, "fwd": fwd, "right": right, "up": cam_up}


def make_box_corners(p_center_bottom: np.ndarray, fwd_dir: np.ndarray, up_dir: np.ndarray, scale: float = U_SCALE) -> np.ndarray:
    """Return 8 corners of CN171 bounding box. Local -Y = fwd_dir, +Z = up_dir, +X = cross(up_dir, fwd_dir)?
    Wait: in Blender right-handed: +X cross +Y = +Z, and fwd = -Y, so +X = (-Y) cross (+Z) = fwd cross up!
    Wait check: (+1,0,0) = (0,-1,0) x (0,0,1)?
    (0,-1,0) x (0,0,1) = (-1, 0, 0) = -X!
    So +X = up x fwd (check: (0,0,1) x (0,-1,0) = (+1, 0, 0)! YES!)."""
    u = up_dir / np.linalg.norm(up_dir)
    f = fwd_dir - np.dot(fwd_dir, u) * u
    f /= np.linalg.norm(f)
    x_axis = np.cross(u, f)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = -f
    z_axis = u
    R_box = np.column_stack([x_axis, y_axis, z_axis])  # local -> world
    xs = [CN171_LOCAL_MIN[0], CN171_LOCAL_MAX[0]]
    ys = [CN171_LOCAL_MIN[1], CN171_LOCAL_MAX[1]]
    zs = [CN171_LOCAL_MIN[2], CN171_LOCAL_MAX[2]]
    corners_local = np.array([[x, y, z] for z in zs for y in ys for x in xs], dtype=np.float64) * scale
    return p_center_bottom[None, :] + corners_local @ R_box.T


def draw_wire_box(img: np.ndarray, u: np.ndarray, v: np.ndarray, color: tuple[int, int, int], label: str = "") -> None:
    """Draw 8-corner box (0..3 bottom, 4..7 top; within each: (x-,y-), (x+,y-), (x-,y+), (x+,y+)).
    Note: y- is FRONT cab, y+ is REAR dump bed."""
    edges = [
        (0, 1), (1, 3), (3, 2), (2, 0),  # bottom
        (4, 5), (5, 7), (7, 6), (6, 4),  # top
        (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
    ]
    pts = [(int(round(uu * img.shape[1])), int(round(vv * img.shape[0]))) for uu, vv in zip(u, v)]
    for a, b in edges:
        # Highlight front cab face (0,1,4,5) brighter
        c = (0, 255, 255) if (a in (0, 1, 4, 5) and b in (0, 1, 4, 5)) else color
        cv2.line(img, pts[a], pts[b], c, 2, cv2.LINE_AA)
    if label:
        cx = int(round(np.mean(u) * img.shape[1]))
        cy = int(round(np.min(v) * img.shape[0])) - 6
        cv2.putText(img, label, (max(4, cx - 40), max(16, cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def solve_horizontal_fwd_on_plane(frame: dict, p_ground: np.ndarray, plane_n: np.ndarray) -> np.ndarray:
    """Find the unit direction in the plane `plane_n` at `p_ground` whose screen projection points strictly RIGHT (+u, dv=0)."""
    # Take two orthonormal tangent vectors in the plane
    t1 = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(t1, plane_n)) > 0.9:
        t1 = np.array([0.0, 1.0, 0.0])
    t1 = t1 - np.dot(t1, plane_n) * plane_n
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(plane_n, t1)
    t2 /= np.linalg.norm(t2)

    # Jacobian of (u, v) w.r.t. small step along t1, t2
    eps = 0.5
    P = np.vstack([p_ground, p_ground + eps * t1, p_ground + eps * t2])
    u, v, _ = project_points(frame, P)
    du1, dv1 = (u[1] - u[0]) / eps, (v[1] - v[0]) / eps
    du2, dv2 = (u[2] - u[0]) / eps, (v[2] - v[0]) / eps
    # Want alpha * dv1 + beta * dv2 = 0 and alpha * du1 + beta * du2 > 0
    alpha, beta = dv2, -dv1
    if alpha * du1 + beta * du2 < 0:
        alpha, beta = -alpha, -beta
    fwd = alpha * t1 + beta * t2
    fwd /= np.linalg.norm(fwd)
    return fwd


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_frames = json.loads(CAM_JSON.read_text(encoding="utf-8"))["frames"]
    npz = np.load(NPZ_PATH)
    xyz = npz["xyz"].astype(np.float64)
    src_min = npz["src_min"]
    src_max = npz["src_max"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]
    s1_cfg = json.loads(STAGE1_CFG.read_text(encoding="utf-8"))

    report: dict = {"camera_anchors": {}, "ransac_planes": {}, "probe_trucks": {}}

    # 1. Camera parameters across 0..10s anchors
    print("=== 1. CAMERA WORLD ANGLES & INTRINSICS (0.00-10.00s) ===")
    anchors = [
        ("0p00s", 0, 0),
        ("0p88s", 53, 21),
        ("3p60s", 216, 86),
        ("4p73s", 284, 114),
        ("5p50s", 330, 132),
        ("6p00s", 360, 144),
        ("6p50s", 390, 156),
        ("7p50s", 450, 180),
        ("8p50s", 510, 204),
        ("9p08s", 545, 218),
        ("9p50s", 570, 228),
        ("10p00s", 600, 240),
    ]
    world_up = np.array([0.0, 0.0, 1.0])
    for tag, idx, src in anchors:
        fr = cam_frames[idx]
        ang = cam_angles_relative_to_up(fr, world_up)
        C = fr["location"]
        print(
            f"  {tag:6s} (i={idx:3d}, src={src:3d}): pos=({C[0]:7.2f},{C[1]:7.2f},{C[2]:6.2f}) "
            f"lens={fr['lens']:5.2f}mm shift=({fr['shift_x']:+.3f},{fr['shift_y']:+.3f}) "
            f"pitch={ang['pitch_deg']:+6.2f}deg roll={ang['roll_deg']:+6.2f}deg yaw={ang['yaw_deg']:+7.2f}deg"
        )
        report["camera_anchors"][tag] = {
            "i": idx,
            "src": src,
            "pos": [round(float(x), 3) for x in C],
            "lens": round(float(fr["lens"]), 3),
            "shift_x": round(float(fr["shift_x"]), 4),
            "shift_y": round(float(fr["shift_y"]), 4),
            "world_pitch_deg": round(ang["pitch_deg"], 2),
            "world_roll_deg": round(ang["roll_deg"], 2),
            "world_yaw_deg": round(ang["yaw_deg"], 2),
        }

    # 2. RANSAC Ground Plane Fitting on Sparse Point Cloud per Zone
    print("\n=== 2. SPARSE POINT-CLOUD RANSAC GROUND PLANE ANALYSIS ===")

    def analyze_zone(name: str, frame_idx: int, src: int, u_rng, v_rng, z_rng, d_rng, thresh=1.5):
        fr = cam_frames[frame_idx]
        vis = (src_min <= src + 15) & (src_max >= src - 15)
        P = xyz[vis]
        u, v, zc = project_points(fr, P)
        sel = (
            (zc >= d_rng[0]) & (zc <= d_rng[1])
            & (u >= u_rng[0]) & (u <= u_rng[1])
            & (v >= v_rng[0]) & (v <= v_rng[1])
            & (P[:, 2] >= z_rng[0]) & (P[:, 2] <= z_rng[1])
        )
        Ps = P[sel]
        n, d, inl = fit_ransac_plane(Ps, thresh=thresh)
        tilt_deg = math.degrees(math.acos(np.clip(n[2], -1.0, 1.0)))
        cam_rel = cam_angles_relative_to_up(fr, n)
        cam_w = cam_angles_relative_to_up(fr, world_up)
        P_in = Ps[inl]
        # Plane height at centroid
        c_pt = P_in.mean(axis=0) if len(P_in) else np.zeros(3)
        res = np.abs(P_in @ n + d) if len(P_in) else np.array([0.0])
        # Compute camera height perpendicular to plane
        C = np.asarray(fr["location"], dtype=np.float64)
        cam_h_plane = float(np.dot(C, n) + d)
        info = {
            "n_candidates": int(len(Ps)),
            "n_inliers": int(inl.sum()),
            "inlier_ratio": round(float(inl.mean()) if len(Ps) else 0.0, 3),
            "normal": [round(float(x), 4) for x in n],
            "d": round(float(d), 3),
            "tilt_vs_world_Z_deg": round(tilt_deg, 2),
            "centroid_xyz": [round(float(x), 2) for x in c_pt],
            "z_percentiles_10_50_90": [round(float(x), 2) for x in np.percentile(Ps[:, 2], [10, 50, 90])] if len(Ps) else [],
            "depth_percentiles_10_50_90": [round(float(x), 2) for x in np.percentile(zc[sel], [10, 50, 90])] if len(Ps) else [],
            "cam_height_above_plane_m": round(cam_h_plane, 2),
            "cam_pitch_vs_world_deg": round(cam_w["pitch_deg"], 2),
            "cam_pitch_vs_plane_deg": round(cam_rel["pitch_deg"], 2),
            "cam_roll_vs_world_deg": round(cam_w["roll_deg"], 2),
            "cam_roll_vs_plane_deg": round(cam_rel["roll_deg"], 2),
            "median_plane_err_m": round(float(np.median(res)), 3),
        }
        print(
            f"  [{name}] cand={info['n_candidates']} inl={info['n_inliers']} ({info['inlier_ratio']*100:.1f}%) "
            f"n={info['normal']} tilt_vs_Z={info['tilt_vs_world_Z_deg']:.2f}deg "
            f"Z_p10/50/90={info['z_percentiles_10_50_90']} depth_p50={info['depth_percentiles_10_50_90'][1] if info['depth_percentiles_10_50_90'] else 0:.1f}m\n"
            f"      cam_H_above_plane={info['cam_height_above_plane_m']:.1f}m | "
            f"pitch(world={info['cam_pitch_vs_world_deg']:+.2f}deg vs plane={info['cam_pitch_vs_plane_deg']:+.2f}deg) | "
            f"roll(world={info['cam_roll_vs_world_deg']:+.2f}deg vs plane={info['cam_roll_vs_plane_deg']:+.2f}deg)"
        )
        report["ransac_planes"][name] = info
        return n, d, Ps, inl

    n_473, d_473, _, _ = analyze_zone("ZoneA_4p73s_Road", 284, 114, (0.05, 0.95), (0.35, 0.95), (30, 65), (10, 120), thresh=1.2)
    n_650, d_650, _, _ = analyze_zone("ZoneB_6p50s_Yard", 390, 156, (0.05, 0.95), (0.25, 0.95), (25, 65), (25, 110), thresh=1.5)
    n_650_all, d_650_all, _, _ = analyze_zone("ZoneB_6p50s_AllZ", 390, 156, (0.05, 0.95), (0.25, 0.95), (10, 120), (20, 120), thresh=1.5)
    n_908_bench, d_908_bench, P908_b, inl908_b = analyze_zone("ZoneC_9p08s_MidBench", 545, 218, (0.20, 0.95), (0.45, 0.72), (100, 175), (45, 120), thresh=2.0)
    n_908_fg, d_908_fg, _, _ = analyze_zone("ZoneC_9p08s_FgTerrace", 545, 218, (0.05, 0.95), (0.68, 0.98), (110, 180), (25, 80), thresh=2.0)
    n_908_near_all, d_908_near_all, _, _ = analyze_zone("ZoneC_9p08s_AllNear", 545, 218, (0.05, 0.95), (0.42, 0.98), (100, 185), (25, 120), thresh=2.5)
    n_908_far, d_908_far, _, _ = analyze_zone("ZoneC_9p08s_FarPitFloor", 545, 218, (0.05, 0.95), (0.05, 0.42), (-10, 120), (120, 450), thresh=4.0)

    # 3. Check Stage 1 Hero & Traffic at 0.88s, 3.60s, 4.73s
    print("\n=== 3. STAGE 1 HERO & 0.88s DISTANT LEFT TRUCK AUDIT ===")
    for tag, idx in [("0p88s", 53), ("3p60s", 216), ("4p73s", 284)]:
        fr = cam_frames[idx]
        m = np.array(tl_frames[idx]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4)
        # Hero corners
        xs = [CN171_LOCAL_MIN[0], CN171_LOCAL_MAX[0]]
        ys = [CN171_LOCAL_MIN[1], CN171_LOCAL_MAX[1]]
        zs = [CN171_LOCAL_MIN[2], CN171_LOCAL_MAX[2]]
        cl = np.array([[x, y, z, 1.0] for z in zs for y in ys for x in xs], dtype=np.float64)
        cw = (m @ cl.T).T[:, :3]
        cw[:, 2] = cw[:, 2] - m[2, 3] + 45.0  # locked Z=45
        u, v, zc = project_points(fr, cw)
        # Wheel bottom line (front-left vs rear-left)
        du_w = (u[2] - u[0]) * W
        dv_w = (v[2] - v[0]) * H
        ang_w = math.degrees(math.atan2(dv_w, -du_w))
        print(
            f"  Hero@{tag}: u=[{u.min():.3f}..{u.max():.3f}] (w={u.max()-u.min():.3f}), "
            f"v=[{v.min():.3f}..{v.max():.3f}] (h={v.max()-v.min():.3f}), z_mid={zc.mean():.1f}m, wheel_tilt={ang_w:+.2f}deg"
        )

    # Inspect Traffic_DistLeft_0p88s current vs target at 0.88s (i=53)
    f088 = cam_frames[53]
    m53 = np.array(tl_frames[53]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4)
    # Current stage1_calib_v3: lane_x=-27.0, y=86.0 (in Hero local!)
    for label, lx, ly in [("Current(lx=-27,y=86)", -27.0, 86.0), ("ProbeA(lx=-18,y=50)", -18.0, 50.0), ("ProbeB(lx=-16,y=42)", -16.0, 42.0), ("ProbeC(lx=-15,y=36)", -15.0, 36.0)]:
        p0 = (m53 @ np.array([lx, ly, 0.0, 1.0]))[:3]
        p0[2] = 45.0
        # Truck facing Hero's forward (-Y local)
        R_h = m53[:3, :3]
        fwd_h = -R_h[:, 1]
        fwd_h /= np.linalg.norm(fwd_h)
        cw = make_box_corners(p0, fwd_h, world_up, U_SCALE)
        u, v, zc = project_points(f088, cw)
        print(
            f"  0p88s DistLeft {label:22s}: u=[{u.min():.3f}..{u.max():.3f}] (w={u.max()-u.min():.3f}), "
            f"v=[{v.min():.3f}..{v.max():.3f}] (h={v.max()-v.min():.3f}), depth={zc.mean():.1f}m"
        )

    # 4. Probe Trucks at 6.50s and 9.08s: World Z-up vs Local RANSAC Plane Normal
    print("\n=== 4. PROBE CN171 TRUCKS AT 6.50s AND 9.08s (WORLD Z-UP vs LOCAL RANSAC PLANE) ===")

    # Helper to test probe trucks and draw them directly onto ref images
    def run_probe_frame(tag: str, frame_idx: int, src: int, ref_png: Path, plane_n: np.ndarray, plane_d: float, truck_uvs: list[tuple[str, float, float]]):
        fr = cam_frames[frame_idx]
        img = cv2.imread(str(ref_png))
        if img is None:
            print(f"  [WARN] Missing ref image: {ref_png}")
            return
        # Plot sparse cloud inliers (green) vs rejected/high points (red) on a copy
        img_pts = img.copy()
        vis = (src_min <= src + 12) & (src_max >= src - 12)
        Pv = xyz[vis]
        up, vp, zp = project_points(fr, Pv)
        in_view = (zp > 4.0) & (up >= 0) & (up <= 1) & (vp >= 0) & (vp <= 1)
        Pv, up, vp, zp = Pv[in_view], up[in_view], vp[in_view], zp[in_view]
        signed_h = Pv @ plane_n + plane_d
        for uu, vv, sh in zip(up, vp, signed_h):
            px, py = int(round(uu * W)), int(round(vv * H))
            if abs(sh) <= 2.5:
                col = (0, 220, 60)   # green = on RANSAC ground plane
            elif sh > 2.5:
                col = (0, 60, 255)   # red = ABOVE ground plane (towers/cables/conveyors!)
            else:
                col = (255, 180, 0)  # blue-cyan = BELOW plane (deep far pit floor!)
            cv2.circle(img_pts, (px, py), 1, col, -1)

        img_world = img.copy()
        img_plane = img.copy()

        p_plane0 = -plane_d * plane_n  # point on plane
        # Compute plane z at each probe and compare world Z-up vs plane normal
        probes_out = []
        for tname, tu, tv in truck_uvs:
            C, d_w = ray_at_uv(fr, tu, tv)
            p_hit = intersect_plane(C, d_w, p_plane0, plane_n)

            # Mode A: World Z-up (truck sits horizontally in world XY at p_hit)
            fwd_w = solve_horizontal_fwd_on_plane(fr, p_hit, world_up)
            # World yaw (CN171 local -Y = fwd_w => local +Y = -fwd_w => yaw = atan2(local_y_x?))
            # Check: Rz(yaw) @ (0, -1, 0) = (sin(yaw), -cos(yaw), 0) = fwd_w
            yaw_w_deg = math.degrees(math.atan2(fwd_w[0], -fwd_w[1]))
            cw_w = make_box_corners(p_hit, fwd_w, world_up, U_SCALE)
            uw, vw, zw = project_points(fr, cw_w)
            draw_wire_box(img_world, uw, vw, (255, 255, 0), f"{tname} Z-up")

            # Mode B: Local RANSAC plane normal (truck sits flat on the fitted RANSAC plane!)
            fwd_p = solve_horizontal_fwd_on_plane(fr, p_hit, plane_n)
            cw_p = make_box_corners(p_hit, fwd_p, plane_n, U_SCALE)
            upb, vpb, zpb = project_points(fr, cw_p)
            draw_wire_box(img_plane, upb, vpb, (0, 255, 100), f"{tname} Plane")

            # Measure apparent aspect ratio (v-height / u-width in pixels) and top-roof vs side-wall pixel height
            w_px_w = (uw.max() - uw.min()) * W
            h_px_w = (vw.max() - vw.min()) * H
            # Side wall height = bottom_front (0) to top_front (4); roof height = top_front (4) to top_rear_far (5)
            side_h_w = abs(vw[0] - vw[4]) * H
            roof_h_w = abs(vw[4] - vw[5]) * H

            w_px_p = (upb.max() - upb.min()) * W
            h_px_p = (vpb.max() - vpb.min()) * H
            side_h_p = abs(vpb[0] - vpb[4]) * H
            roof_h_p = abs(vpb[4] - vpb[5]) * H

            rec = {
                "name": tname,
                "target_uv": [tu, tv],
                "p_hit_xyz": [round(float(x), 2) for x in p_hit],
                "depth_m": round(float(zw.mean()), 2),
                "world_Zup": {
                    "yaw_deg": round(yaw_w_deg, 2),
                    "fwd": [round(float(x), 4) for x in fwd_w],
                    "bbox_px_w": round(w_px_w, 1),
                    "bbox_px_h": round(h_px_w, 1),
                    "side_wall_px": round(side_h_w, 1),
                    "roof_depth_px": round(roof_h_w, 1),
                },
                "local_Plane": {
                    "fwd": [round(float(x), 4) for x in fwd_p],
                    "bbox_px_w": round(w_px_p, 1),
                    "bbox_px_h": round(h_px_p, 1),
                    "side_wall_px": round(side_h_p, 1),
                    "roof_depth_px": round(roof_h_p, 1),
                },
            }
            probes_out.append(rec)
            print(
                f"  {tag} {tname:12s} @({tu:.2f},{tv:.2f}) -> xyz={rec['p_hit_xyz']} d={rec['depth_m']:.1f}m | "
                f"Z-up: yaw={yaw_w_deg:+6.1f}deg box={w_px_w:.0f}x{h_px_w:.0f}px (side={side_h_w:.0f} roof={roof_h_w:.0f}) | "
                f"Plane: box={w_px_p:.0f}x{h_px_p:.0f}px (side={side_h_p:.0f} roof={roof_h_p:.0f})"
            )

        report["probe_trucks"][tag] = probes_out

        # Save 3-row stacked diagnostic strip: Top=Sparse Cloud Plane Classification, Mid=World Z-up Probe, Bot=Local Plane Probe
        def label_bar(im, txt):
            out = im.copy()
            cv2.rectangle(out, (0, 0), (540, 24), (15, 18, 22), -1)
            cv2.putText(out, txt, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            return out

        strip = np.vstack([
            label_bar(img_pts, f"{tag} SPARSE CLOUD: Green=Plane(|h|<=2.5m), Red=HighStructures(>2.5m), Blue=Below"),
            label_bar(img_world, f"{tag} PROBE CN171 (World Z-Up, Screen-Horizontal Heading)"),
            label_bar(img_plane, f"{tag} PROBE CN171 (Local RANSAC Plane Normal, Screen-Horizontal Heading)"),
        ])
        cv2.imwrite(str(OUT_DIR / f"probe_audit_{tag}.png"), strip)

    # Also test ONLY the bright snowy road-strip where the 2 trucks sit in 9.08s (excluding fg dark slag mound!)
    n_908_road, d_908_road, _, _ = analyze_zone("ZoneC_9p08s_RoadStripOnly", 545, 218, (0.30, 0.92), (0.50, 0.66), (120, 170), (50, 110), thresh=1.5)
    # Also check vertical pole line in 6.50s (u=0.47..0.53) and background towers in 9.08s to verify world +Z vertical!
    # Project a vertical 30m mast along world +Z at 6.50s (u=0.50, v=0.80) and 9.08s (u=0.50, v=0.58)
    for tag_v, idx_v, uv_v, p_n, p_d in [
        ("6p50s_VerticalZ", 390, (0.50, 0.80), n_650, d_650),
        ("9p08s_VerticalZ", 545, (0.50, 0.58), n_908_road, d_908_road),
    ]:
        fr_v = cam_frames[idx_v]
        C_v, d_v = ray_at_uv(fr_v, uv_v[0], uv_v[1])
        pb = intersect_plane(C_v, d_v, -p_d * p_n, p_n)
        pt_z = pb + np.array([0.0, 0.0, 30.0])
        pt_n = pb + 30.0 * p_n
        u_z, v_z, _ = project_points(fr_v, np.vstack([pb, pt_z, pt_n]))
        ang_z = math.degrees(math.atan2((u_z[1] - u_z[0]) * W, -(v_z[1] - v_z[0]) * H))
        ang_n = math.degrees(math.atan2((u_z[2] - u_z[0]) * W, -(v_z[2] - v_z[0]) * H))
        print(f"  [{tag_v}] screen tilt from vertical(0deg=straight up): world+Z={ang_z:+.2f}deg | planeNormal={ang_n:+.2f}deg")

    run_probe_frame(
        "6p50s", 390, 156, REF_DIR / "ref_6p50s_i0390_src0156.png", n_650, d_650,
        [("Truck_BL", 0.27, 0.80), ("Truck_Mid", 0.56, 0.50), ("Truck_FarR", 0.93, 0.58)],
    )
    run_probe_frame(
        "9p08s", 545, 218, REF_DIR / "ref_9p08s_i0545_src0218.png", n_908_road, d_908_road,
        [("Truck_L", 0.38, 0.57), ("Truck_R", 0.70, 0.61)],
    )

    # Also check Hero + DistLeft at 0.88s & Hero at 4.73s
    for tag, idx, ref_name in [("0p88s", 53, "ref_0p88s_i0053_src0021.png"), ("4p73s", 284, "ref_4p73s_i0284_src0114.png")]:
        fr = cam_frames[idx]
        img = cv2.imread(str(REF_DIR / ref_name))
        if img is None:
            continue
        m = np.array(tl_frames[idx]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4)
        xs = [CN171_LOCAL_MIN[0], CN171_LOCAL_MAX[0]]
        ys = [CN171_LOCAL_MIN[1], CN171_LOCAL_MAX[1]]
        zs = [CN171_LOCAL_MIN[2], CN171_LOCAL_MAX[2]]
        cl = np.array([[x, y, z, 1.0] for z in zs for y in ys for x in xs], dtype=np.float64)
        cw = (m @ cl.T).T[:, :3]
        cw[:, 2] = cw[:, 2] - m[2, 3] + 45.0
        u, v, _ = project_points(fr, cw)
        draw_wire_box(img, u, v, (0, 255, 255), "Hero_CN171")
        if tag == "0p88s":
            # Draw current vs candidate DistLeft
            R_h = m[:3, :3]
            fwd_h = -R_h[:, 1]
            fwd_h /= np.linalg.norm(fwd_h)
            for lbl, lx, ly, col in [
                ("Old(-27,86)", -27.0, 86.0, (0, 0, 255)),
                ("New(-17,46)", -17.0, 46.0, (0, 255, 0)),
            ]:
                p0 = (m @ np.array([lx, ly, 0.0, 1.0]))[:3]
                p0[2] = 45.0
                c2 = make_box_corners(p0, fwd_h, world_up, U_SCALE)
                u2, v2, _ = project_points(fr, c2)
                draw_wire_box(img, u2, v2, col, lbl)
        cv2.imwrite(str(OUT_DIR / f"probe_audit_{tag}.png"), img)

    (OUT_DIR / "step1_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Step 1 audit diagnostics to: {OUT_DIR}")


if __name__ == "__main__":
    main()
