"""Compute camera frustum ray maps at all 10 anchors + clearance frames to place terrain and macro blockouts accurately in world space."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RECON_JSON = REPO / "output/blender/milestone-c-haul-terrain-layout/recon_haul_trajectory.json"
BRIDGE_TIMELINE = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"

ASPECT = 920.0 / 360.0  # 2.55556
SENSOR_W = 36.0


def cam_ray(anchor: dict, u: float, v: float):
    """Return origin, unit direction for top-down image coords u in [0,1], v in [0,1]."""
    loc = np.array(anchor["loc"], dtype=np.float64)
    r = np.array(anchor["right"], dtype=np.float64)
    up = np.array(anchor["up"], dtype=np.float64)
    fwd = np.array(anchor["fwd"], dtype=np.float64)
    focal = anchor["lens"] / SENSOR_W
    sx = anchor["shift_x"]
    sy = anchor["shift_y"]
    cx = 0.5 - sx
    cy = 0.5 + sy * ASPECT
    # u = eye_x * focal / (-eye_z) + cx  => eye_x / (-eye_z) = (u - cx) / focal
    # v = eye_y * (-focal*ASPECT) / (-eye_z) + cy => eye_y / (-eye_z) = -(v - cy) / (focal * ASPECT)
    ex = (u - cx) / focal
    ey = -(v - cy) / (focal * ASPECT)
    d = fwd + ex * r + ey * up
    d /= np.linalg.norm(d)
    return loc, d


def ray_at_z(loc, d, z_target):
    if abs(d[2]) < 1e-6:
        return None
    t = (z_target - loc[2]) / d[2]
    if t <= 0:
        return None
    p = loc + t * d
    return t, p


def main():
    recon = json.loads(RECON_JSON.read_text(encoding="utf-8"))
    timeline = json.loads(BRIDGE_TIMELINE.read_text(encoding="utf-8"))
    print("Hero road basis at i=0:")
    m0 = np.array(timeline["frames"][0]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4)
    m284 = np.array(timeline["frames"][284]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4)
    print("  Hero X-axis (world):", np.round(m0[:3, 0], 4))
    print("  Hero Y-axis (world):", np.round(m0[:3, 1], 4))
    print("  Hero Z-axis (world):", np.round(m0[:3, 2], 4))
    print("  Hero origin i=0:", np.round(m0[:3, 3], 3), "i=284:", np.round(m284[:3, 3], 3))

    for label, a in recon["anchors"].items():
        print(f"\n=== {label} (i={a['i']}, loc={a['loc']}, yaw={a['yaw_deg']}, pitch={a['pitch_deg']}, lens={a['lens']}) ===")
        for name, u, v in [
            ("TL (0.05,0.05)", 0.05, 0.05),
            ("TC (0.50,0.05)", 0.50, 0.05),
            ("TR (0.95,0.05)", 0.95, 0.05),
            ("ML (0.15,0.50)", 0.15, 0.50),
            ("CC (0.50,0.50)", 0.50, 0.50),
            ("MR (0.85,0.50)", 0.85, 0.50),
            ("BL (0.15,0.90)", 0.15, 0.90),
            ("BC (0.50,0.90)", 0.50, 0.90),
            ("BR (0.85,0.90)", 0.85, 0.90),
        ]:
            loc, d = cam_ray(a, u, v)
            hit45 = ray_at_z(loc, d, 45.0)
            hit20 = ray_at_z(loc, d, 20.0)
            p80 = loc + 80.0 * d
            p250 = loc + 250.0 * d
            s45 = f"t={hit45[0]:6.1f} ({hit45[1][0]:7.1f},{hit45[1][1]:7.1f},45)" if hit45 and hit45[0] < 4000 else "above/far"
            s20 = f"t={hit20[0]:6.1f} ({hit20[1][0]:7.1f},{hit20[1][1]:7.1f},20)" if hit20 and hit20[0] < 4000 else "above/far"
            print(f"  {name:14s} d=({d[0]:+.2f},{d[1]:+.2f},{d[2]:+.2f}) | @Z45: {s45:32s} | @80m:({p80[0]:7.1f},{p80[1]:6.1f},{p80[2]:5.1f}) | @250m:({p250[0]:7.1f},{p250[1]:6.1f},{p250[2]:5.1f})")


if __name__ == "__main__":
    main()
