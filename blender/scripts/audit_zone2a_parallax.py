"""Exact 5-frame (8.75s-9.42s) parallax & FOE diagnostic under the frozen Zone 2A camera."""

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


def triangulate(obs):
    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    for o, d in obs:
        p = np.eye(3) - np.outer(d, d)
        a_mat += p
        b_vec += p @ o
    return np.linalg.solve(a_mat, b_vec)


def main():
    cams = load_cameras()

    print("=== Frozen Camera Pullback FOE (-velocity projected into camera) ===")
    for idx in (510, 525, 535, 545, 555, 565, 612, 660):
        c0 = np.array(cams[idx - 1]["location"])
        c1 = np.array(cams[idx + 1]["location"])
        vel = (c1 - c0) * 30.0
        # Pullback contraction center is in direction -vel
        foe = project(cams[idx], np.array(cams[idx]["location"]) - vel)
        speed = np.linalg.norm(vel)
        print(f"  t={idx/60:5.2f}s (i={idx}): speed={speed:5.1f}m/s vel=({vel[0]:+6.1f},{vel[1]:+6.1f},{vel[2]:+5.1f}) FOE_uv=({foe[0]:.3f}, {foe[1]:.3f})")

    # Tracked multi-frame observations from ref_track_85_95_grid.png (6 dense frames!)
    tracks = {
        "LeftChevron_Apex (8.75 -> 9.42s)": [
            (525, 0.370, 0.250),
            (535, 0.405, 0.335),
            (545, 0.415, 0.370),
            (555, 0.402, 0.390),
            (565, 0.390, 0.405),
        ],
        "LeftChevron_ChuteTip (8.75 -> 9.25s)": [
            (525, 0.475, 0.420),
            (535, 0.465, 0.465),
            (545, 0.460, 0.485),
            (555, 0.440, 0.495),
        ],
        "RightChevron_Apex (8.92 -> 9.42s)": [
            (535, 0.840, 0.055),
            (545, 0.715, 0.165),
            (555, 0.635, 0.155),
            (565, 0.585, 0.190),
        ],
        "RightChevron_LowerLight (9.08 -> 9.42s)": [
            (545, 0.960, 0.720),
            (555, 0.790, 0.840),
            (565, 0.705, 0.910),
        ],
        "MidRightTruck_OnBench (8.92 -> 9.42s)": [
            (535, 0.820, 0.660),
            (545, 0.690, 0.590),
            (555, 0.620, 0.560),
            (565, 0.570, 0.540),
        ],
        "MidLeftTruck_OnBench (8.92 -> 9.42s)": [
            (535, 0.300, 0.640),
            (545, 0.375, 0.565),
            (555, 0.415, 0.555),
            (565, 0.435, 0.545),
        ],
        "HorizLeftBoom_Tip (8.50 -> 9.25s)": [
            (510, 0.490, 0.540),
            (545, 0.465, 0.515),
            (555, 0.445, 0.510),
        ],
    }

    print("\n=== Multi-Frame Triangulation & Pixel Residuals (920x360) ===")
    summary = {}
    for name, pts in tracks.items():
        rays = [cam_ray(cams[i], u, v) for i, u, v in pts]
        p3d = triangulate(rays)
        errs = []
        rows = []
        for i, u, v in pts:
            pr = project(cams[i], p3d)
            if pr is None:
                errs.append(999.0)
                rows.append((i, u, v, None, 999.0, 0.0, 0.0))
            else:
                du = (pr[0] - u) * W
                dv = (pr[1] - v) * H
                e = math.hypot(du, dv)
                errs.append(e)
                rows.append((i, u, v, pr, e, du, dv))
        max_e = max(errs)
        rms_e = math.sqrt(sum(e * e for e in errs) / len(errs))
        print(f"\n[{name}] 3D=({p3d[0]:.1f}, {p3d[1]:.1f}, {p3d[2]:.1f}) | max_err={max_e:.1f}px rms={rms_e:.1f}px")
        for i, u, v, pr, e, du, dv in rows:
            if pr is None:
                print(f"  t={i/60:5.2f}s obs=({u:.3f},{v:.3f}) -> BEHIND CAMERA!")
            else:
                print(f"  t={i/60:5.2f}s obs=({u:.3f},{v:.3f}) proj=({pr[0]:.3f},{pr[1]:.3f}) dist={pr[2]:5.1f}m err={e:5.1f}px (du={du:+5.1f}, dv={dv:+5.1f})")
        summary[name] = {"p3d": p3d.tolist(), "max_err_px": round(max_e, 2), "rms_err_px": round(rms_e, 2)}

    # Also test: what if we constrain LeftChevron_Apex to be IN FRONT of camera (e.g. best-fit 3D point with z in [45, 110])?
    print("\n=== Constrained Positive-Depth Fit for LeftChevron_Apex (8.75-9.42s) ===")
    pts = tracks["LeftChevron_Apex (8.75 -> 9.42s)"]
    # Optimize over depth d along 9.08s ray!
    o545, d545 = cam_ray(cams[545], 0.415, 0.370)
    best = (1e9, None, None)
    for depth in np.linspace(15.0, 300.0, 286):
        p = o545 + depth * d545
        errs = []
        for i, u, v in pts:
            pr = project(cams[i], p)
            if pr is None:
                errs.append(999.0)
            else:
                errs.append(math.hypot((pr[0] - u) * W, (pr[1] - v) * H))
        mx = max(errs)
        if mx < best[0]:
            best = (mx, depth, p, errs)
    mx, depth, p, errs = best
    print(f"  Best along 9.08s ray: depth={depth:.1f}m, 3D=({p[0]:.1f},{p[1]:.1f},{p[2]:.1f}), max_err={mx:.1f}px")
    for (i, u, v), e in zip(pts, errs):
        pr = project(cams[i], p)
        print(f"    t={i/60:5.2f}s obs=({u:.3f},{v:.3f}) proj=({pr[0]:.3f},{pr[1]:.3f}) err={e:5.1f}px (du={(pr[0]-u)*W:+5.1f}, dv={(pr[1]-v)*H:+5.1f})")


if __name__ == "__main__":
    main()
