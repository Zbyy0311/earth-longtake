"""Multi-frame 3D ray triangulation and parallax residual audit for Zone 2A (6.00-11.50s)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
W, H = 920.0, 360.0
ASPECT = W / H
SENSOR_W = 36.0


def load_cameras():
    tl = json.loads((REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json").read_text(encoding="utf-8"))
    v3 = json.loads((REPO / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json").read_text(encoding="utf-8"))
    cams = {}
    for i in range(720):
        cams[i] = v3["frames"][i] if i < 360 else tl["frames"][i]["cameras"]["haul"]
    return cams, tl


def q_to_basis(q):
    w, x, y, z = q
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    return rot[:, 0], rot[:, 1], -rot[:, 2]


def cam_ray(cam, u, v):
    loc = np.array(cam["location"], dtype=np.float64)
    right, up, fwd = q_to_basis(cam["quaternion_wxyz"])
    focal = cam["lens"] / SENSOR_W
    cx = 0.5 - cam["shift_x"]
    cy = 0.5 + cam["shift_y"] * ASPECT
    ex = (u - cx) / focal
    ey = -(v - cy) / (focal * ASPECT)
    d = fwd + ex * right + ey * up
    d /= np.linalg.norm(d)
    return loc, d


def project(cam, pt):
    loc = np.array(cam["location"], dtype=np.float64)
    right, up, fwd = q_to_basis(cam["quaternion_wxyz"])
    rel = np.asarray(pt, dtype=np.float64) - loc
    ez = rel.dot(fwd)
    if ez <= 1e-4:
        return None
    ex = rel.dot(right)
    ey = rel.dot(up)
    focal = cam["lens"] / SENSOR_W
    cx = 0.5 - cam["shift_x"]
    cy = 0.5 + cam["shift_y"] * ASPECT
    u = cx + (ex / ez) * focal
    v = cy - (ey / ez) * focal * ASPECT
    return u, v, ez


def triangulate_rays(obs):
    """Least-squares 3D intersection of (origin, unit_dir) pairs."""
    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    for o, d in obs:
        p = np.eye(3) - np.outer(d, d)
        a_mat += p
        b_vec += p @ o
    return np.linalg.solve(a_mat, b_vec)


def ray_plane_z(o, d, z_val):
    t = (z_val - o[2]) / d[2]
    return t, o + t * d


def main():
    cams, tl = load_cameras()

    print("=== 1. Where does Stage 1 Hero Truck project at 5.50-9.25s? ===")
    for st, idx in [("5p50s", 330), ("6p00s", 360), ("6p50s", 390), ("7p00s", 420), ("7p50s", 450), ("8p50s", 510), ("9p08s", 545)]:
        hero = tl["frames"][idx]["subjects"]["haul__Hero"]["location"]
        p = project(cams[idx], [hero[0], hero[1], 45.0])
        print(f"  {st:6s} hero_world=({hero[0]:6.1f},{hero[1]:6.1f},45.0) -> uv=({p[0]:.3f}, {p[1]:.3f}) dist={p[2]:.1f}m")

    print("\n=== 2. Ray-to-Z=45m (Road Datum) & Z=65m for Key Landmarks ===")
    # Check 8.50s, 9.08s, 9.25s, 9.60s key features
    checks = {
        "LeftChevron_Apex (9.08 & 9.25)": [
            (545, 0.422, 0.375),
            (555, 0.402, 0.392),
        ],
        "LeftChevron_Mid (9.08 & 9.25)": [
            (545, 0.305, 0.670),
            (555, 0.275, 0.690),
        ],
        "LeftChevron_Base (9.08 & 9.25)": [
            (545, 0.170, 0.990),
            (555, 0.145, 0.990),
        ],
        "RightChevron_Top (9.08 & 9.25)": [
            (545, 0.720, 0.180),
            (555, 0.640, 0.160),
        ],
        "RightChevron_Mid (9.08 & 9.25)": [
            (545, 0.830, 0.560),
            (555, 0.735, 0.560),
        ],
        "HorizLeftBoom_Tip (8.50, 9.08, 9.25)": [
            (510, 0.490, 0.540),
            (545, 0.465, 0.515),
            (555, 0.445, 0.510),
        ],
        "MidTruck_Left (9.08 & 9.25)": [
            (545, 0.370, 0.565),
            (555, 0.415, 0.555),
        ],
        "MidTruck_Right (9.08 & 9.25)": [
            (545, 0.675, 0.585),
            (555, 0.630, 0.565),
        ],
        "PitMachine_TowerLeft_11s (10.60 & 11.00)": [
            (636, 0.565, 0.480),
            (660, 0.555, 0.540),
        ],
        "PitMachine_BodyCenter_11s (10.60 & 11.00)": [
            (636, 0.660, 0.520),
            (660, 0.675, 0.560),
        ],
    }

    for name, pts in checks.items():
        rays = [cam_ray(cams[i], u, v) for i, u, v in pts]
        p3d = triangulate_rays(rays)
        print(f"\n[{name}]")
        print(f"  Triangulated 3D = ({p3d[0]:.1f}, {p3d[1]:.1f}, {p3d[2]:.1f})")
        for i, u, v in pts:
            pr = project(cams[i], p3d)
            _, p45 = ray_plane_z(*cam_ray(cams[i], u, v), 45.0)
            _, p60 = ray_plane_z(*cam_ray(cams[i], u, v), 60.0)
            if pr is None:
                print(f"    i={i} ({i/60:.2f}s): obs=({u:.3f},{v:.3f}) proj=BEHIND_CAM | @Z45=({p45[0]:6.1f},{p45[1]:6.1f}) @Z60=({p60[0]:6.1f},{p60[1]:6.1f})")
            else:
                du = (pr[0] - u) * W
                dv = (pr[1] - v) * H
                err = math.hypot(du, dv)
                print(f"    i={i} ({i/60:.2f}s): obs=({u:.3f},{v:.3f}) proj=({pr[0]:.3f},{pr[1]:.3f}) err={err:5.1f}px (du={du:+5.1f},dv={dv:+5.1f}) | @Z45=({p45[0]:6.1f},{p45[1]:6.1f}) @Z60=({p60[0]:6.1f},{p60[1]:6.1f})")

    print("\n=== 3. Check 8.50s -> 9.08s -> 9.25s Parallax for Stationary Bench Points at Z=45m ===")
    # Take the 9.08s truck/road bench points on Z=45 and project them into 8.50s, 9.08s, 9.25s, 9.60s
    for label, u9, v9, z_est in [
        ("Bench_Left_Truck (9.08s u=0.37,v=0.56)", 0.37, 0.56, 45.0),
        ("Bench_Right_Truck (9.08s u=0.675,v=0.585)", 0.675, 0.585, 45.0),
        ("Bench_MidRoad_Center (9.08s u=0.52,v=0.55)", 0.52, 0.55, 45.0),
        ("SlagCrest_Left (9.08s u=0.15,v=0.72)", 0.15, 0.72, 62.0),
        ("SlagCrest_Mid (9.08s u=0.45,v=0.62)", 0.45, 0.62, 60.0),
        ("SlagCrest_Right (9.08s u=0.72,v=0.70)", 0.72, 0.70, 56.0),
        ("LeftConv_Apex (9.08s u=0.422,v=0.375 @Z75)", 0.422, 0.375, 75.0),
        ("LeftConv_Base (9.08s u=0.17,v=0.98 @Z58)", 0.17, 0.98, 58.0),
        ("RightConv_Top (9.08s u=0.72,v=0.18 @Z84)", 0.72, 0.18, 84.0),
        ("RightConv_Bot (9.08s u=0.92,v=0.95 @Z62)", 0.92, 0.95, 62.0),
    ]:
        o, d = cam_ray(cams[545], u9, v9)
        _, p3 = ray_plane_z(o, d, z_est)
        print(f"  {label} -> W=({p3[0]:6.1f},{p3[1]:6.1f},{p3[2]:5.1f}):")
        row = []
        for idx in (480, 510, 545, 555, 576):
            pr = project(cams[idx], p3)
            if pr is None:
                row.append(f"{idx/60:.2f}s:BEHIND")
            else:
                row.append(f"{idx/60:.2f}s:({pr[0]:+.2f},{pr[1]:+.2f})")
        print("    " + "  ".join(row))

    print("\n=== 4. Check 11.00s Pit Floor & Heavy Machine Rays ===")
    for label, u, v, z_est in [
        ("11s_SlagBand_Left (0.10, 0.72)", 0.10, 0.72, 48.0),
        ("11s_SlagBand_Mid (0.40, 0.68)", 0.40, 0.68, 46.0),
        ("11s_PitFloor_Center (0.55, 0.75)", 0.55, 0.75, 42.0),
        ("11s_PitFloor_BR_Truck (0.85, 0.90)", 0.85, 0.90, 42.0),
        ("11s_Machine_Base_L (0.54, 0.62)", 0.54, 0.62, 42.0),
        ("11s_Machine_Base_R (0.74, 0.62)", 0.74, 0.62, 42.0),
        ("11s_Machine_Top_L (0.55, 0.05)", 0.55, 0.05, 115.0),
        ("11s_Machine_Top_R (0.72, 0.18)", 0.72, 0.18, 95.0),
        ("11s_UpperLeft_Slope (0.15, 0.15)", 0.15, 0.15, 110.0),
    ]:
        o, d = cam_ray(cams[660], u, v)
        _, p3 = ray_plane_z(o, d, z_est)
        p102 = project(cams[612], p3)
        p106 = project(cams[636], p3)
        s102 = f"({p102[0]:+.2f},{p102[1]:+.2f})" if p102 else "BEHIND"
        s106 = f"({p106[0]:+.2f},{p106[1]:+.2f})" if p106 else "BEHIND"
        print(f"  {label:38s} -> W=({p3[0]:6.1f},{p3[1]:6.1f},{p3[2]:5.1f}) | @10.20s:{s102} @10.60s:{s106}")


if __name__ == "__main__":
    main()
