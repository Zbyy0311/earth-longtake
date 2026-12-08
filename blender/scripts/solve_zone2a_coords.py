"""Compute exact ray-matched 3D world coordinates for Zone 2A terrain spines, conveyors, trucks,
and heavy structures, and verify camera distances and multi-frame projections before Blender build."""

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
    return {i: (v3["frames"][i] if i < 360 else tl["frames"][i]["cameras"]["haul"]) for i in range(720)}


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


def pt_at_dist(cam, u, v, dist):
    o, d = cam_ray(cam, u, v)
    return o + dist * d


def pt_at_z(cam, u, v, z):
    o, d = cam_ray(cam, u, v)
    t = (z - o[2]) / d[2]
    return o + t * d, t


def min_cam_dist(cams, p0, p1, i_start=300, i_end=700):
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    v = p1 - p0
    l2 = float(v.dot(v))
    best = (1e9, -1)
    for i in range(i_start, i_end + 1):
        c = np.array(cams[i]["location"], dtype=np.float64)
        t = 0.0 if l2 < 1e-8 else float(np.clip((c - p0).dot(v) / l2, 0.0, 1.0))
        d = float(np.linalg.norm(c - (p0 + t * v)))
        if d < best[0]:
            best = (d, i)
    return best


def main():
    cams = load_cameras()

    print("=== A. 6.50s & 7.50s Foreground Sweeping Gantry / Stays / Ramp ===")
    # 6.50s (i=390): cam=(-67.32, -79.89, 83.14)
    # Check points along rays at safe distances (18-45m)
    for label, idx, u0, v0, d0, u1, v1, d1 in [
        ("6.50s_StayL1", 390, 0.02, 0.94, 24.0, 0.22, 0.02, 24.0),
        ("6.50s_StayL2", 390, 0.18, 0.98, 30.0, 0.38, 0.02, 30.0),
        ("6.50s_StayC",  390, 0.44, 0.98, 36.0, 0.61, 0.02, 36.0),
        ("6.50s_GantryR_Boom", 390, 0.60, 0.02, 20.0, 0.92, 0.98, 19.0),
        ("7.50s_RampTruss", 450, 0.50, 0.52, 48.0, 0.69, 0.98, 28.0),
        ("7.50s_UpperRBoom", 450, 0.75, 0.02, 24.0, 0.98, 0.52, 20.0),
    ]:
        p0 = pt_at_dist(cams[idx], u0, v0, d0)
        p1 = pt_at_dist(cams[idx], u1, v1, d1)
        md, mi = min_cam_dist(cams, p0, p1, 300, 600)
        print(f"  {label:18s}: p0=({p0[0]:6.1f},{p0[1]:6.1f},{p0[2]:5.1f}) -> p1=({p1[0]:6.1f},{p1[1]:6.1f},{p1[2]:5.1f}) | min_cam={md:5.1f}m @i={mi} ({mi/60:.2f}s)")

    print("\n=== B. 9.08s & 9.25s Chevron (/ \\) Wide Hooded Conveyors & Slag Dike ===")
    # Evaluate Left / Conveyor at realistic quarry depth (70-95m from 9.08s cam):
    # Base hits Z=58m (top of slag dike) at (u=0.17, v=0.98), Apex at Z=74m at (u=0.415, v=0.370)
    # Wait: let's check both Z=58..75 and Z=52..68!
    for z_base, z_apex in [(52.0, 74.0), (55.0, 78.0), (58.0, 78.0)]:
        p_base, db = pt_at_z(cams[545], 0.170, 0.990, z_base)
        p_apex, da = pt_at_z(cams[545], 0.415, 0.370, z_apex)
        md, mi = min_cam_dist(cams, p_base, p_apex, 450, 620)
        pr925_b = project(cams[555], p_base)
        pr925_a = project(cams[555], p_apex)
        print(f"  Left/ Z={z_base:.0f}->{z_apex:.0f}: base=({p_base[0]:6.1f},{p_base[1]:6.1f},{p_base[2]:4.1f}) d={db:.0f}m | apex=({p_apex[0]:6.1f},{p_apex[1]:6.1f},{p_apex[2]:4.1f}) d={da:.0f}m | L={np.linalg.norm(p_apex-p_base):.1f}m | min_cam={md:.1f}m")
        print(f"     @9.25s: base=({pr925_b[0]:.3f},{pr925_b[1]:.3f}) apex=({pr925_a[0]:.3f},{pr925_a[1]:.3f})")

    for z_top, z_bot in [(82.0, 56.0), (84.0, 60.0), (78.0, 52.0)]:
        p_top, dt = pt_at_z(cams[545], 0.715, 0.165, z_top)
        p_bot, db = pt_at_z(cams[545], 0.960, 0.850, z_bot)
        md, mi = min_cam_dist(cams, p_top, p_bot, 450, 620)
        pr925_t = project(cams[555], p_top)
        pr925_b = project(cams[555], p_bot)
        print(f"  Right\\ Z={z_top:.0f}->{z_bot:.0f}: top=({p_top[0]:6.1f},{p_top[1]:6.1f},{p_top[2]:4.1f}) d={dt:.0f}m | bot=({p_bot[0]:6.1f},{p_bot[1]:6.1f},{p_bot[2]:4.1f}) d={db:.0f}m | L={np.linalg.norm(p_bot-p_top):.1f}m | min_cam={md:.1f}m")
        print(f"     @9.25s: top=({pr925_t[0]:.3f},{pr925_t[1]:.3f}) bot=({pr925_b[0]:.3f},{pr925_b[1]:.3f})")

    print("\n=== C. 8.50s / 9.08s Left Horizontal Boom ===")
    # Check horizontal boom at Z=64m from (u=0.00, v=0.35) to (u=0.46, v=0.52) at 9.08s
    hb0, d0 = pt_at_z(cams[545], 0.00, 0.37, 68.0)
    hb1, d1 = pt_at_z(cams[545], 0.46, 0.515, 62.0)
    md, mi = min_cam_dist(cams, hb0, hb1, 450, 620)
    print(f"  HorizBoom: ({hb0[0]:.1f},{hb0[1]:.1f},{hb0[2]:.1f}) -> ({hb1[0]:.1f},{hb1[1]:.1f},{hb1[2]:.1f}) min_cam={md:.1f}m @i={mi}")
    for idx in (510, 545, 555):
        a, b = project(cams[idx], hb0), project(cams[idx], hb1)
        print(f"    @{idx/60:.2f}s: p0={a[:2] if a else None} p1={b[:2] if b else None}")

    print("\n=== D. 9.08s Mid-Ground Work Bench Trucks (Z=45.0m) ===")
    for name, u, v in [
        ("BenchTruck_L1 (9.08s)", 0.375, 0.565),
        ("BenchTruck_R1 (9.08s)", 0.680, 0.585),
        ("BenchTruck_R2 (9.08s)", 0.785, 0.640),
        ("BenchTruck_FgC (9.08s)", 0.585, 0.740),
        ("BenchTruck_8p50_R1", 0.790, 0.660),
        ("BenchTruck_8p50_R2", 0.900, 0.800),
    ]:
        idx = 510 if "8p50" in name else 545
        pt, d = pt_at_z(cams[idx], u, v, 45.0)
        # Also check road-frame (ur, vr) to ensure strictly outside Stage 1 road if needed
        ur = (pt[0] - 25.841) * 0.948905 + (pt[1] - 11.743) * (-0.315562)
        vr = (pt[0] - 25.841) * 0.315562 + (pt[1] - 11.743) * 0.948905
        print(f"  {name:24s}: W=({pt[0]:6.1f},{pt[1]:6.1f},45.0) d={d:5.1f}m | road(ur={ur:6.1f}, vr={vr:6.1f})")

    print("\n=== E. 9.08s Slag Dike Spine (Z=58m) ===")
    for u, v in [(0.02, 0.72), (0.20, 0.68), (0.40, 0.62), (0.60, 0.68), (0.80, 0.76), (0.95, 0.82)]:
        pt, d = pt_at_z(cams[545], u, v, 58.0)
        ur = (pt[0] - 25.841) * 0.948905 + (pt[1] - 11.743) * (-0.315562)
        vr = (pt[0] - 25.841) * 0.315562 + (pt[1] - 11.743) * 0.948905
        print(f"  uv=({u:.2f},{v:.2f}) -> W=({pt[0]:6.1f},{pt[1]:6.1f},58.0) d={d:5.1f}m | ur={ur:6.1f}, vr={vr:6.1f}")

    print("\n=== F. 10.20s Sweeping Boom & 11.00s Heavy Machine + Pit Floor ===")
    # 10.20s (i=612): cam=(-266.64, -41.48, 103.00)
    b10_0 = pt_at_dist(cams[612], 0.55, 0.14, 38.0)
    b10_1 = pt_at_dist(cams[612], 0.98, 0.84, 24.0)
    md, mi = min_cam_dist(cams, b10_0, b10_1, 560, 680)
    print(f"  10.20s_Boom: ({b10_0[0]:.1f},{b10_0[1]:.1f},{b10_0[2]:.1f}) -> ({b10_1[0]:.1f},{b10_1[1]:.1f},{b10_1[2]:.1f}) | min_cam={md:.1f}m @i={mi}")
    # 11.00s (i=660): cam=(-379.12, 6.33, 108.42)
    # Heavy machine at Z_floor=41.0m
    m_base_l, dl = pt_at_z(cams[660], 0.555, 0.61, 41.0)
    m_base_r, dr = pt_at_z(cams[660], 0.720, 0.61, 41.0)
    m_arm_l, dal = pt_at_z(cams[660], 0.05, 0.42, 66.0)
    m_truck_br, dtbr = pt_at_z(cams[660], 0.85, 0.90, 41.0)
    print(f"  11.00s_Machine_MastBase: ({m_base_l[0]:.1f},{m_base_l[1]:.1f},41.0) d={dl:.1f}m")
    print(f"  11.00s_Machine_BodyR:    ({m_base_r[0]:.1f},{m_base_r[1]:.1f},41.0) d={dr:.1f}m")
    print(f"  11.00s_Machine_LeftArm:  ({m_arm_l[0]:.1f},{m_arm_l[1]:.1f},66.0) d={dal:.1f}m")
    print(f"  11.00s_BR_PitTruck:      ({m_truck_br[0]:.1f},{m_truck_br[1]:.1f},41.0) d={dtbr:.1f}m")
    # Check what Z gives top of mast at v=0.00 and top of twin body at v=0.18 at same XY!
    # Vertical line at m_base_l XY:
    for label, xy, zt in [("MastTop", m_base_l[:2], 125.0), ("BodyTop", m_base_r[:2], 96.0)]:
        pr = project(cams[660], [xy[0], xy[1], zt])
        md, mi = min_cam_dist(cams, [xy[0], xy[1], 41.0], [xy[0], xy[1], zt], 600, 720)
        print(f"    {label} Z={zt:.0f}m -> @11.00s uv=({pr[0]:.3f},{pr[1]:.3f}) | min_cam={md:.1f}m @i={mi}")

    print("\n=== G. 11.00s Foreground Diagonal Slag Band (Z=47m) ===")
    for u, v in [(0.02, 0.74), (0.20, 0.72), (0.38, 0.70), (0.44, 0.86)]:
        pt, d = pt_at_z(cams[660], u, v, 47.0)
        print(f"  uv=({u:.2f},{v:.2f}) -> W=({pt[0]:6.1f},{pt[1]:6.1f},47.0) d={d:5.1f}m")


if __name__ == "__main__":
    main()
