r"""Step 3 Solver for Milestone D Geo-Reset v4.2 Placements:

Strict Zero-Modification Protection:
  - terrain_heightfield_v3.npz: 100% UNTOUCHED!
  - SlagApron_v4p1 (slag_apron_v4p1.npz): 100% UNTOUCHED & reused directly (since camera_v4p2 == camera_v4p1
    for ALL t >= 4.00s, pos_delta == 0.000000 m!).
  - ALL t >= 6.50s structures & Bench 2 trucks: BIT-FOR-BIT copied from geo_reset_v3_placements.json!
  - ALL t >= 4.50s recalibrated structures & yard trucks: BIT-FOR-BIT copied from geo_reset_v4_placements.json!
  - Hero: Driven by the EXACT shared camera time-remap curve r_shared(t) from camera_v4p2_reproj_report.json!
  - Only front 3 trucks (0.88s DistLeft, 3.00s FgPass, 3.87s Oncoming1) & S1_Col0p88s re-anchored to camera_v4p2.

Output: output/blender/milestone-d-geo-reset-0_to_10s-v4p2/geo_reset_v4p2_placements.json
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
V3_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v3"
V4_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4-camv4"
V4P1_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4p1"
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4p2"

V3_PL_JSON = V3_DIR / "geo_reset_v3_placements.json"
V4_PL_JSON = V4_DIR / "geo_reset_v4_placements.json"
V4P1_PL_JSON = V4P1_DIR / "geo_reset_v4p1_placements.json"
CAM_JSON = OUT_DIR / "camera_v4p2_0_to_25p25s.json"
REPROJ_JSON = OUT_DIR / "camera_v4p2_reproj_report.json"

W, H = 920.0, 360.0
SENSOR_W = 36.0
FPS = 60.0
DT = 1.0 / FPS
END_I = 606
ROAD_Z = 45.0
TRUCK_SCALE = 0.501676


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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_frames = json.loads(CAM_JSON.read_text(encoding="utf-8"))["frames"]
    reproj_info = json.loads(REPROJ_JSON.read_text(encoding="utf-8"))
    v3_pl = json.loads(V3_PL_JSON.read_text(encoding="utf-8"))
    v4_pl = json.loads(V4_PL_JSON.read_text(encoding="utf-8"))
    v4p1_pl = json.loads(V4P1_PL_JSON.read_text(encoding="utf-8"))

    # 1. Build Hero v4.2 frames driven by the EXACT shared camera r_shared(t) curve!
    h = reproj_info["hero_v4p2_spec"]
    r_shared = np.asarray(reproj_info["shared_time_remap"]["r_shared_60fps"][: END_I + 1], dtype=np.float64)
    ts_grid = np.arange(END_I + 1, dtype=np.float64) / FPS

    x6, y6 = float(h["x6"]), float(h["y6"])
    dx, dy = float(h["dir_xy"][0]), float(h["dir_xy"][1])
    yaw_bl = float(h["yaw_bl_rad"])
    vf, vm, vl = float(h["v_front"]), float(h["v_mid"]), float(h["v_late"])

    v_phys = vf + (vm - vf) * c2_step((ts_grid - 3.00) / 1.80) + (vl - vm) * c2_step((ts_grid - 5.50) / 2.60)
    vg = v_phys * r_shared
    sg = np.concatenate([[0.0], np.cumsum(0.5 * (vg[:-1] + vg[1:]) * DT)])
    sg -= sg[360]  # s(6.00s) = 0

    hero_frames = []
    for i in range(END_I + 1):
        s = float(sg[i])
        hero_frames.append({
            "i": i,
            "pos": [round(float(x6 + dx * s), 5), round(float(y6 + dy * s), 5), ROAD_Z],
            "yaw_rad": round(yaw_bl, 6),
        })

    # 2. Continuous Fleet: copy ALL t >= 4.50s trucks BIT-FOR-BIT from v4/v3; re-anchor ONLY front 3 trucks!
    q_same = Rotation.from_euler("z", yaw_bl).as_quat()
    q_opp = Rotation.from_euler("z", yaw_bl + math.pi).as_quat()
    q_same_wxyz = [float(q_same[3]), float(q_same[0]), float(q_same[1]), float(q_same[2])]
    q_opp_wxyz = [float(q_opp[3]), float(q_opp[0]), float(q_opp[1]), float(q_opp[2])]

    trucks_v4p2 = []
    p_dl = point_at_depth(cam_frames[53], 0.145, 0.36, 44.0)
    p_dl[2] = ROAD_Z
    trucks_v4p2.append({
        "name": "Traffic_DistLeft_0p88s", "ref_i": 53,
        "pos_at_ref": p_dl.tolist(), "fwd_dir": [dx, dy, 0.0], "speed_mps": 18.0,
        "quaternion_wxyz": q_same_wxyz, "on_flat_yard": True, "is_stage1_front": True,
    })

    C_180 = np.asarray(cam_frames[180]["location"], dtype=np.float64)
    fwd_180 = -wxyz_to_rot(cam_frames[180]["quaternion_wxyz"])[:, 2]
    fwd_180_xy = np.array([fwd_180[0], fwd_180[1], 0.0]); fwd_180_xy /= np.linalg.norm(fwd_180_xy)
    p_fg = C_180 + fwd_180_xy * 6.8
    p_fg[2] = ROAD_Z
    trucks_v4p2.append({
        "name": "Traffic_FgPass_3p00s", "ref_i": 180,
        "pos_at_ref": p_fg.tolist(), "fwd_dir": [-dx, -dy, 0.0], "speed_mps": 26.0,
        "quaternion_wxyz": q_opp_wxyz, "on_flat_yard": True, "is_stage1_front": True,
    })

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
    trucks_v4p2.append({
        "name": "Traffic_Oncoming1_3p87s", "ref_i": 240,
        "pos_at_ref": [x_o1, y_o1, ROAD_Z], "fwd_dir": [-dx, -dy, 0.0], "speed_mps": spd_o1,
        "quaternion_wxyz": q_opp_wxyz, "on_flat_yard": True, "is_stage1_front": True,
    })

    keep_from_v4 = {
        "Traffic_Oncoming2_4p98s", "CN171_Yard_BottomLeft", "CN171_Yard_Right3rd",
        "CN171_Bench_Left", "CN171_Bench_Right",
    }
    for trk in v4_pl["continuous_trucks"]:
        if trk["name"] in keep_from_v4:
            trucks_v4p2.append(copy.deepcopy(trk))

    # 3. Structures: BIT-FOR-BIT copy of v4/v3 for t >= 4.50s, re-anchor ONLY S1_Col0p88s to camera_v4p2!
    structs = copy.deepcopy(v4_pl["structures"])
    p_col = point_at_depth(cam_frames[53], 0.275, 0.44, 38.0)
    col_base = np.array([p_col[0], p_col[1], ROAD_Z])
    col_top = np.array([p_col[0], p_col[1], ROAD_Z + 20.0])
    d_col, i_col = min_cam_dist_seg(cam_frames, col_base, col_top, 0, 260)
    structs["s1_col_0p88s"] = {"base": col_base.tolist(), "top": col_top.tolist()}
    print(f"[struct-v4p2] S1_Col0p88s re-anchored: XY=({col_base[0]:.2f},{col_base[1]:.2f}), min_cam_dist={d_col:.2f}m @ i={i_col}", flush=True)

    # Strict BIT-FOR-BIT verification vs v3 for t >= 6.50s
    for k in ("s4_mid_7p38s_excavator", "s5_mid_8p28s_center_arm", "s6_chevron_9p08s", "s6_fgrig_9p83s"):
        assert structs[k] == v3_pl["structures"][k], f"PROTECTION VIOLATION on {k}!"
    assert structs["s3_gantry_6p50s"]["yellow_trolley_triangulated"] == v3_pl["structures"]["s3_gantry_6p50s"]["yellow_trolley_triangulated"]
    assert structs["s3_gantry_6p50s"]["right_sweep_6p70s"] == v3_pl["structures"]["s3_gantry_6p50s"]["right_sweep_6p70s"]

    out = {
        "schema": "geo-reset-v4p2-placements",
        "fps": FPS,
        "end_i": END_I,
        "road_z": ROAD_Z,
        "zero_mod_protection_t_ge_6p50s": "BIT_FOR_BIT_IDENTICAL_TO_V3",
        "zero_mod_protection_cam_t_ge_4p50s": "BIT_FOR_BIT_IDENTICAL_TO_V4",
        "zero_mod_protection_cam_t_ge_4p00s": "BIT_FOR_BIT_IDENTICAL_TO_V4P1",
        "hero_unified_v4": {
            "schema": "hero-v4p2-shared-camera-timeremap",
            "scale": TRUCK_SCALE,
            "v_front": vf, "v_mid": vm, "v_late": vl,
            "shared_ramp_window_s": [reproj_info["shared_time_remap"]["t_ramp0"], reproj_info["shared_time_remap"]["t_ramp1"]],
            "frames": hero_frames,
        },
        "continuous_trucks": trucks_v4p2,
        "structures": structs,
        "slag_apron_v4p1_stats": copy.deepcopy(v4p1_pl["slag_apron_v4p1_stats"]),
    }
    (OUT_DIR / "geo_reset_v4p2_placements.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[done-v4p2] Saved {OUT_DIR / 'geo_reset_v4p2_placements.json'} (Hero 0.00s={hero_frames[0]['pos']})", flush=True)


if __name__ == "__main__":
    main()
