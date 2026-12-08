"""Solve exact 3D world coordinates for the 4 whitelisted Zone 2A v2 entities and ascending quarry benches
under the new C2 climbing camera, checking clearances and cross-frame isolation across 5.00-11.50s."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
CAM_JSON = REPO / "output/blender/milestone-c-zone2a-v2/calibrated_camera_zone2a_v2.json"
W, H = 920.0, 360.0
ASPECT = W / H
SENSOR_W = 36.0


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
    return cx + (ex / ez) * focal, cy - (ey / ez) * focal * ASPECT, ez


def pt_at_z(cam, u, v, z):
    o, d = cam_ray(cam, u, v)
    t = (z - o[2]) / d[2]
    return o + t * d, t


def pt_at_d(cam, u, v, d_val):
    o, d = cam_ray(cam, u, v)
    return o + d_val * d


def min_cam_dist(cams, p0, p1, i0=300, i1=700):
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    v = p1 - p0
    l2 = float(v.dot(v))
    best = (1e9, -1)
    for i in range(i0, i1 + 1):
        c = np.array(cams[i]["location"], dtype=np.float64)
        t = 0.0 if l2 < 1e-8 else float(np.clip((c - p0).dot(v) / l2, 0.0, 1.0))
        d = float(np.linalg.norm(c - (p0 + t * v)))
        if d < best[0]:
            best = (d, i)
    return best


def pit_sn(xy):
    dx, dy = xy[0] - 0.0, xy[1] - (-70.0)
    return dx * (-0.8315) + dy * 0.5555, dx * 0.5555 + dy * 0.8315


def road_uv(xy):
    dx, dy = xy[0] - 25.841, xy[1] - 11.743
    return dx * 0.948905 + dy * (-0.315562), dx * 0.315562 + dy * 0.948905


def main():
    cams = json.loads(CAM_JSON.read_text(encoding="utf-8"))["frames"]

    print("=== 1. Entity #1 (6.50s Overhead Cableway Gantry + Two Y-Fork Slings + Right Heavy Trolley) ===")
    # Red Y-fork #1 (far left in 6.50s): top (0.22,0.00) -> fork (0.12,0.62) -> left leg (0.01,0.96), right leg (0.17,0.96)
    # Red Y-fork #2 (mid left in 6.50s): top (0.39,0.00) -> fork (0.28,0.64) -> left leg (0.14,0.98), right leg (0.31,0.98)
    for name, u, v, d in [
        ("Y1_top",   0.22, 0.00, 44.0),
        ("Y1_fork",  0.12, 0.62, 44.0),
        ("Y1_legL",  0.01, 0.96, 44.0),
        ("Y1_legR",  0.17, 0.96, 44.0),
        ("Y2_top",   0.39, 0.00, 48.0),
        ("Y2_fork",  0.28, 0.64, 48.0),
        ("Y2_legL",  0.14, 0.98, 48.0),
        ("Y2_legR",  0.31, 0.98, 48.0),
        ("GantryR_Top", 0.60, 0.00, 26.0),
        ("GantryR_Cab", 0.80, 0.52, 24.0),
        ("GantryR_Bot", 0.92, 0.98, 23.0),
    ]:
        p = pt_at_d(cams[390], u, v, d)
        md, mi = min_cam_dist(cams, p, p, 300, 460)
        ur, vr = road_uv(p)
        print(f"  {name:12s}: W=({p[0]:6.1f},{p[1]:6.1f},{p[2]:5.1f}) road=({ur:5.1f},{vr:6.1f}) min_cam={md:5.1f}m @i={mi}")

    print("\n=== 2. Entity #2 (8.00-9.80s Work Bench Z=68m + Slag Dike Z=82m + Twin Hooded Chevron Conveyors) ===")
    Z_BENCH2 = 68.0
    for name, u, v, z in [
        ("Bench2_TruckL1 (9.08s)", 0.38, 0.56, Z_BENCH2),
        ("Bench2_TruckR1 (9.08s)", 0.68, 0.58, Z_BENCH2),
        ("Bench2_TruckR2 (9.08s)", 0.78, 0.65, Z_BENCH2),
        ("Bench2_FgLane (9.08s)",  0.60, 0.78, Z_BENCH2),
        ("Slag2_Left (9.08s)",     0.05, 0.70, 82.0),
        ("Slag2_MidL (9.08s)",     0.35, 0.62, 82.0),
        ("Slag2_MidR (9.08s)",     0.65, 0.68, 80.0),
        ("Slag2_Right (9.08s)",    0.92, 0.78, 78.0),
        ("LeftConv_Bot (9.08s)",   0.17, 0.99, 75.0),
        ("LeftConv_Apex (9.08s)",  0.415, 0.370, 99.0),
        ("LeftConv_Chute (9.08s)", 0.460, 0.485, 86.0),
        ("RightConv_Top (9.08s)",  0.715, 0.165, 108.0),
        ("RightConv_Bot (9.08s)",  0.960, 0.850, 78.0),
    ]:
        p, d = pt_at_z(cams[545], u, v, z)
        s, n = pit_sn(p)
        ur, vr = road_uv(p)
        md, mi = min_cam_dist(cams, p, p, 450, 620)
        p85 = project(cams[510], p)
        p925 = project(cams[555], p)
        p102 = project(cams[612], p)
        s85 = f"({p85[0]:+.2f},{p85[1]:+.2f})" if p85 else "BEH"
        s925 = f"({p925[0]:+.2f},{p925[1]:+.2f})" if p925 else "BEH"
        s102 = f"({p102[0]:+.2f},{p102[1]:+.2f})" if p102 else "BEH"
        print(f"  {name:23s}: W=({p[0]:6.1f},{p[1]:6.1f},{p[2]:5.1f}) d={d:5.1f}m s={s:5.1f} n={n:6.1f} ur={ur:6.1f} mc={md:4.1f}m | 8.5:{s85} 9.25:{s925} 10.2:{s102}")

    print("\n=== 3. Entity #3 (9.50-10.60s Heavy Crawler Rig + Snow-Topped Boom + Left Truss Arm on Z=98m Bench) ===")
    Z_BENCH3 = 98.0
    for name, u, v, z in [
        ("Rig3_BodyBase (10.20s)",  0.56, 0.72, Z_BENCH3),
        ("Rig3_BodyCenter (10.20s)",0.56, 0.48, 118.0),
        ("Rig3_BoomTop (10.20s)",   0.56, 0.14, 136.0),
        ("Rig3_BoomBot (10.20s)",   0.98, 0.84, 128.0),
        ("Rig3_LeftArmEnd (10.20s)",0.02, 0.42, 120.0),
    ]:
        p, d = pt_at_z(cams[612], u, v, z)
        s, n = pit_sn(p)
        md, mi = min_cam_dist(cams, p, p, 540, 680)
        p96 = project(cams[576], p)
        p110 = project(cams[660], p)
        s96 = f"({p96[0]:+.2f},{p96[1]:+.2f})" if p96 else "BEH"
        s110 = f"({p110[0]:+.2f},{p110[1]:+.2f})" if p110 else "BEH"
        print(f"  {name:25s}: W=({p[0]:6.1f},{p[1]:6.1f},{p[2]:5.1f}) d={d:5.1f}m s={s:5.1f} n={n:6.1f} mc={md:4.1f}m | 9.6:{s96} 11.0:{s110}")

    print("\n=== 4. Entity #4 (10.60-11.50s Pit-Floor Open Snow Terrace Z=132m + Heavy Twin-Drum Machine + Slag Band) ===")
    Z_PIT4 = 132.0
    for name, u, v, z in [
        ("Pit4_MachMastBase",   0.555, 0.61, Z_PIT4),
        ("Pit4_MachDrumR",      0.700, 0.61, Z_PIT4),
        ("Pit4_MachArmLeft",    0.040, 0.44, 152.0),
        ("Pit4_BR_Truck",       0.850, 0.90, Z_PIT4),
        ("Pit4_SlagBand_L",     0.050, 0.72, 139.0),
        ("Pit4_SlagBand_M",     0.380, 0.68, 138.0),
    ]:
        p, d = pt_at_z(cams[660], u, v, z)
        s, n = pit_sn(p)
        md, mi = min_cam_dist(cams, p, p, 580, 720)
        p102 = project(cams[612], p)
        p106 = project(cams[636], p)
        s102 = f"({p102[0]:+.2f},{p102[1]:+.2f})" if p102 else "BEH"
        s106 = f"({p106[0]:+.2f},{p106[1]:+.2f})" if p106 else "BEH"
        print(f"  {name:22s}: W=({p[0]:6.1f},{p[1]:6.1f},{p[2]:5.1f}) d={d:5.1f}m s={s:5.1f} n={n:6.1f} mc={md:4.1f}m | 10.2:{s102} 10.6:{s106}")


if __name__ == "__main__":
    main()
