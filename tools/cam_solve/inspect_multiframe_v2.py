"""Step 1 for geo-reset-v2:
1. Build one compact UV-gridded contact sheet of key multi-frame tracking moments
   (5.98s, 6.22s, 6.42s, 6.50s, 6.70s, 6.88s, 7.15s, 7.38s, 7.60s, 8.00s, 8.28s, 8.55s, 8.80s, 9.08s, 9.42s)
   from camera-solve-haul/frames_24fps/ so we can read exact (u, v) coordinates for multi-frame triangulation.
2. Compute where HeroHaulTruck_CN171_v3 & Stage 1 traffic land on 5.50s..7.00s if they continue smoothly
   (C1 constant velocity on Z=45.0m) without any t=6.00s visibility cut!
3. Analyze sparse_points_metric.npz 3D clusters across the 4 quarry benches:
   - Bench 0 (0-6.8s pit floor Z~45m)
   - Bench 1 (7.38s lower-mid terrace & steel structure)
   - Bench 2 (8.28s & 9.08s upper-mid terrace & 8.28s center boom)
   - Bench 3 (9.42s foreground high slag wall)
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
FRAMES24 = REPO / "output/blender/camera-solve-haul/frames_24fps"
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v2/diag_v2"

W, H = 920.0, 360.0
SENSOR_W = 36.0


def wxyz_to_rot(q) -> np.ndarray:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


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


def draw_uv_grid(img: np.ndarray, title: str) -> np.ndarray:
    out = cv2.resize(img, (640, 250), interpolation=cv2.INTER_AREA)
    h, w = out.shape[:2]
    for k in range(1, 10):
        x = int(round(w * k / 10.0))
        y = int(round(h * k / 10.0))
        col = (0, 220, 255) if k % 2 == 0 else (70, 140, 160)
        cv2.line(out, (x, 0), (x, h), col, 1)
        cv2.line(out, (0, y), (w, y), col, 1)
        if k % 2 == 0:
            cv2.putText(out, f"{k/10:.1f}", (x + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(out, f"{k/10:.1f}", (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, h - 22), (275, h), (12, 15, 20), -1)
    cv2.putText(out, title, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_frames = json.loads(CAM_JSON.read_text(encoding="utf-8"))["frames"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]
    s1_cfg = json.loads(STAGE1_CFG.read_text(encoding="utf-8"))
    npz = np.load(NPZ_PATH)
    xyz = npz["xyz"].astype(np.float64)
    src_min = npz["src_min"]
    src_max = npz["src_max"]

    # 1. Build 5x3 UV-gridded reference sheet (15 key multi-frame tracking moments)
    specs = [
        (5.98, 359), (6.22, 373), (6.42, 385),
        (6.50, 390), (6.62, 397), (6.70, 402),
        (6.88, 413), (7.15, 429), (7.38, 443),
        (7.60, 456), (8.00, 480), (8.28, 497),
        (8.55, 513), (8.80, 528), (9.42, 565),
    ]
    panels = []
    for t_s, i60 in specs:
        src = int(round(t_s * 24.0))
        im = cv2.imread(str(FRAMES24 / f"src_{src:04d}.png"))
        assert im is not None, f"Missing src_{src:04d}.png"
        panels.append(draw_uv_grid(im, f"t={t_s:05.2f}s  i={i60:03d}  src={src:03d}"))

    rows = [np.hstack(panels[r * 3:(r + 1) * 3]) for r in range(5)]
    sheet = np.vstack(rows)
    cv2.imwrite(str(OUT_DIR / "ref_multiframe_uv_grid.png"), sheet)
    print(f"[uv-sheet] Saved {OUT_DIR / 'ref_multiframe_uv_grid.png'} ({sheet.shape[1]}x{sheet.shape[0]})")

    # 2. Check Hero & Stage 1 Traffic continuous projection on t=5.50s..7.00s (NO cut at 6.00s!)
    print("\n=== HERO & STAGE1 TRAFFIC CONTINUOUS PROJECTION (5.50s..7.00s) ===")
    mats = [np.array(tl_frames[i]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4) for i in range(361)]
    p360 = mats[360][:3, 3].copy(); p360[2] = 45.0
    v360 = mats[360][:3, 3] - mats[359][:3, 3]; v360[2] = 0.0  # per 60fps frame
    print(f"  Hero @ 6.00s: pos={np.round(p360,2)}, vel_mps={np.round(v360*60,2)} (speed={np.linalg.norm(v360)*60:.2f} m/s)")

    # Build continuous positions for Hero + 4 Stage 1 traffic
    def hero_pos(i):
        if i <= 360:
            p = mats[i][:3, 3].copy(); p[2] = 45.0
            return p
        return p360 + v360 * (i - 360)

    traffic_defs = []
    for sp in s1_cfg["traffic"]:
        ri = int(sp["reference_frame_i"])
        rm = mats[ri]
        spd = float(sp["signed_road_speed_mps"])
        lx, ly = float(sp["lane_x_hero_local_m"]), float(sp["y_hero_local_at_reference_m"])
        if sp["name"] == "Traffic_DistLeft_0p88s":
            lx, ly = -22.5, 55.0
        p0 = (rm @ np.array([lx, ly, 0.0, 1.0]))[:3]; p0[2] = 45.0
        rvec = rm[:3, 1].copy(); rvec /= np.linalg.norm(rvec)
        traffic_defs.append((sp["name"], ri, p0, rvec, spd))

    for t_s, i60 in [(5.50, 330), (5.98, 359), (6.22, 373), (6.50, 390), (6.70, 402), (7.00, 420)]:
        fr = cam_frames[i60]
        pts_t = [hero_pos(i60)]
        names_t = ["Hero"]
        for nm, ri, p0, rvec, spd in traffic_defs:
            pts_t.append(p0 + (i60 - ri) * (spd / 60.0) * rvec)
            names_t.append(nm.replace("Traffic_", ""))
        u, v, z = project_points(fr, np.array(pts_t))
        vis_str = []
        for nm, uu, vv, zz, pt in zip(names_t, u, v, z, pts_t):
            if zz > 1.0 and -0.15 <= uu <= 1.15 and -0.15 <= vv <= 1.15:
                vis_str.append(f"{nm}:({uu:.2f},{vv:.2f},d={zz:.0f}m)")
        print(f"  t={t_s:4.2f}s (i={i60}): " + (", ".join(vis_str) if vis_str else "NONE"))

    # 3. Inspect sparse_points_metric.npz 3D bands across X & at 7.38s, 8.28s, 9.42s!
    print("\n=== SPARSE CLOUD 3D DISTRIBUTION AT 6.50s / 7.38s / 8.28s / 9.08s / 9.42s ===")
    for tag, i60, src in [("6p50s", 390, 156), ("7p38s", 443, 177), ("8p28s", 497, 199), ("9p08s", 545, 218), ("9p42s", 565, 226)]:
        fr = cam_frames[i60]
        vis = (src_min <= src + 8) & (src_max >= src - 8)
        P = xyz[vis]
        u, v, zc = project_points(fr, P)
        ok = (zc > 5.0) & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        P, u, v, zc = P[ok], u[ok], v[ok], zc[ok]
        print(f"  [{tag}] cam={np.round(fr['location'],1)} | visible pts={len(P)}")
        for v0, v1, lbl in [(0.0, 0.35, "Top   "), (0.35, 0.65, "Mid   "), (0.65, 1.00, "Bottom")]:
            m = (v >= v0) & (v < v1)
            if m.sum() >= 5:
                qs_z = np.percentile(P[m, 2], [10, 50, 90])
                qs_x = np.percentile(P[m, 0], [10, 50, 90])
                qs_d = np.percentile(zc[m], [10, 50, 90])
                print(f"      {lbl} (v={v0:.2f}-{v1:.2f}, n={m.sum():3d}): X_p50={qs_x[1]:6.1f}  Z_p10/50/90=[{qs_z[0]:5.1f},{qs_z[1]:5.1f},{qs_z[2]:5.1f}]  d_p10/50/90=[{qs_d[0]:5.1f},{qs_d[1]:5.1f},{qs_d[2]:5.1f}]")


if __name__ == "__main__":
    main()
