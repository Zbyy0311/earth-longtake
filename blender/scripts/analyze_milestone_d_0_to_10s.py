"""Extract Milestone D 0-10s reference frames and analyze sparse_points_metric.npz + solved camera rays
to lock exact 3D placement of terrain, spoil ridge, cable-stayed gantry (5.0-7.5s), chevron conveyors (8.0-9.8s),
background towers, and midground CN171 fleet."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
VIDEO = Path(r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4")
CAM_JSON = REPO / "output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json"
NPZ_PATH = REPO / "output/blender/camera-solve-haul/sparse_points_metric.npz"
LANDMARKS_JSON = REPO / "output/blender/camera-solve-haul/landmarks_and_grids.json"
BRIDGE_JSON = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
OUT_DIR = REPO / "output/blender/milestone-d-lookdev-0_to_10s"
REF_DIR = OUT_DIR / "ref_anchors"

W, H = 920.0, 360.0
SENSOR_W = 36.0

# 6 core anchors + 4 layout inspection frames
ANCHOR_SPECS = [
    ("0p00s", 0),
    ("0p88s", 53),
    ("3p60s", 216),
    ("4p73s", 284),
    ("5p50s", 330),
    ("6p50s", 390),
    ("7p50s", 450),
    ("8p50s", 510),
    ("9p08s", 545),
    ("9p50s", 570),
]


def wxyz_to_rot(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def extract_ref_frames():
    REF_DIR.mkdir(parents=True, exist_ok=True)
    # Extract needed native 24fps frames using ffmpeg select filter in one fast pass
    src_map = {}
    for label, i in ANCHOR_SPECS:
        src = (i * 24 + 30) // 60
        src_map[label] = (i, src)

    for label, (i, src) in src_map.items():
        out_png = REF_DIR / f"ref_{label}_i{i:04d}_src{src:04d}.png"
        if not out_png.exists():
            # Fast accurate seek
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(VIDEO),
                "-vf", f"select=eq(n\\,{src}),crop=920:360:0:0",
                "-frames:v", "1", "-fps_mode", "passthrough",
                str(out_png),
            ]
            subprocess.run(cmd, check=True)
    print(f"[analyze] Extracted {len(src_map)} reference frames to {REF_DIR}", flush=True)
    return src_map


def make_contact_sheets(src_map):
    # Sheet 1: 6 core anchors (3x2 grid) with UV coordinate grid overlay on right side? No, keep clean + subtle UV ticks!
    core = ["0p00s", "0p88s", "3p60s", "4p73s", "6p50s", "9p08s"]
    tw, th = 460, 180
    sheet1 = Image.new("RGB", (tw * 2, th * 3), (12, 16, 22))
    draw1 = ImageDraw.Draw(sheet1)
    for idx, lbl in enumerate(core):
        i, src = src_map[lbl]
        im = Image.open(REF_DIR / f"ref_{lbl}_i{i:04d}_src{src:04d}.png").resize((tw, th), Image.Resampling.LANCZOS)
        cx, cy = (idx % 2) * tw, (idx // 2) * th
        sheet1.paste(im, (cx, cy))
        draw1.rectangle([cx + 4, cy + 4, cx + 175, cy + 22], fill=(0, 0, 0))
        draw1.text((cx + 8, cy + 7), f"{lbl}  i={i}  src={src}", fill=(255, 240, 140))
    sheet1.save(OUT_DIR / "ref_sheet_6core_anchors.png")

    # Sheet 2: 4.73s - 9.50s detailed layout progression with UV grid (0.1 steps) so we can read exact screen coords!
    prog = ["4p73s", "5p50s", "6p50s", "7p50s", "8p50s", "9p08s"]
    sheet2 = Image.new("RGB", (tw * 2, th * 3), (12, 16, 22))
    draw2 = ImageDraw.Draw(sheet2)
    for idx, lbl in enumerate(prog):
        i, src = src_map[lbl]
        im = Image.open(REF_DIR / f"ref_{lbl}_i{i:04d}_src{src:04d}.png").resize((tw, th), Image.Resampling.LANCZOS)
        cx, cy = (idx % 2) * tw, (idx // 2) * th
        sheet2.paste(im, (cx, cy))
        # Draw subtle 0.2 UV grid
        for g in (0.2, 0.4, 0.6, 0.8):
            gx = cx + int(g * tw)
            gy = cy + int(g * th)
            draw2.line([(gx, cy), (gx, cy + th)], fill=(80, 160, 220), width=1)
            draw2.line([(cx, gy), (cx + tw, gy)], fill=(80, 160, 220), width=1)
            draw2.text((gx + 2, cy + th - 12), f"u={g:.1f}", fill=(120, 220, 255))
            draw2.text((cx + 2, gy + 2), f"v={g:.1f}", fill=(120, 220, 255))
        draw2.rectangle([cx + 4, cy + 4, cx + 175, cy + 22], fill=(0, 0, 0))
        draw2.text((cx + 8, cy + 7), f"{lbl}  i={i}  src={src}", fill=(255, 240, 140))
    sheet2.save(OUT_DIR / "ref_sheet_4p73_to_9p08_uv.png")
    print("[analyze] Saved reference contact sheets.", flush=True)


def analyze_sparse_cloud():
    cam_data = json.loads(CAM_JSON.read_text(encoding="utf-8"))
    frames = cam_data["frames"]
    npz = np.load(NPZ_PATH)
    xyz = npz["xyz"].astype(np.float64)
    rgb = npz["rgb"].astype(np.float64) / 255.0
    src_min = npz["src_min"]
    src_max = npz["src_max"]
    tlen = npz["track_len"]
    lm = json.loads(LANDMARKS_JSON.read_text(encoding="utf-8"))
    tl = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]

    # Hero trajectory 0..6s (and extrapolated road axis)
    hero_locs = []
    for i in range(0, 361, 60):
        m = np.asarray(tl[i]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"]).reshape(4, 4)
        hero_locs.append((i / 60.0, m[:3, 3].tolist()))
    print("[analyze] Hero truck world pos (0..6s):", [(round(t, 2), [round(v, 2) for v in p]) for t, p in hero_locs])

    # Camera trajectory 0..10.5s
    print("[analyze] Camera trajectory 0..10.5s:")
    for t in [0.0, 0.88, 3.60, 4.73, 5.50, 6.50, 7.50, 8.50, 9.08, 9.50, 10.00]:
        i = int(round(t * 60))
        f = frames[i]
        R = wxyz_to_rot(np.asarray(f["quaternion_wxyz"]))
        fwd = -R[:, 2]
        print(f"  t={t:5.2f}s i={i:3d} loc={[round(x,1) for x in f['location']]} fwd={[round(x,2) for x in fwd]} lens={f['lens']:.2f}")

    # Filter sparse points visible up to 11.5s (src <= 276)
    mask_11 = src_min <= 276
    pts = xyz[mask_11]
    cols = rgb[mask_11]
    smin = src_min[mask_11]
    smax = src_max[mask_11]
    print(f"[analyze] Sparse points visible in 4.5-11.5s: {len(pts)} / {len(xyz)}")
    print(
        f"  X: [{pts[:,0].min():.1f}, {pts[:,0].max():.1f}] (p5..p95: {np.percentile(pts[:,0],5):.1f}..{np.percentile(pts[:,0],95):.1f})\n"
        f"  Y: [{pts[:,1].min():.1f}, {pts[:,1].max():.1f}] (p5..p95: {np.percentile(pts[:,1],5):.1f}..{np.percentile(pts[:,1],95):.1f})\n"
        f"  Z: [{pts[:,2].min():.1f}, {pts[:,2].max():.1f}] (p5..p95: {np.percentile(pts[:,2],5):.1f}..{np.percentile(pts[:,2],95):.1f})"
    )

    # For key frames (5.50, 6.50, 7.50, 8.50, 9.08, 9.50), project visible points and print 3D depth/height map in a 5x3 screen grid!
    screen_summary = {}
    for lbl, i in [("5p50s", 330), ("6p50s", 390), ("7p50s", 450), ("8p50s", 510), ("9p08s", 545), ("9p50s", 570)]:
        src = (i * 24 + 30) // 60
        f = frames[i]
        C = np.asarray(f["location"], dtype=np.float64)
        R = wxyz_to_rot(np.asarray(f["quaternion_wxyz"]))
        R_w2c = np.diag([1.0, -1.0, -1.0]) @ R.T
        f_px = float(f["lens"]) * W / SENSOR_W

        vis = (smin <= src + 8) & (smax >= src - 8)
        P = pts[vis]
        Pc = (P - C) @ R_w2c.T
        in_front = Pc[:, 2] > 3.0
        P = P[in_front]
        Pc = Pc[in_front]
        u = (f_px * (Pc[:, 0] / Pc[:, 2]) + W * 0.5) / W
        v = (f_px * (Pc[:, 1] / Pc[:, 2]) + H * 0.5) / H
        in_img = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        P, Pc, u, v = P[in_img], Pc[in_img], u[in_img], v[in_img]

        print(f"\n[analyze] Frame {lbl} (i={i}, src={src}, cam={C.round(1)}, vis_pts={len(P)}):")
        grid_info = []
        for rv_idx, (v0, v1) in enumerate([(0.0, 0.35), (0.35, 0.68), (0.68, 1.0)]):
            row_str = []
            for ru_idx, (u0, u1) in enumerate([(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.0)]):
                m = (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
                if m.sum() >= 5:
                    med = np.median(P[m], axis=0)
                    dep = float(np.median(Pc[m, 2]))
                    row_str.append(f"[{med[0]:6.1f},{med[1]:6.1f},{med[2]:5.1f} d={dep:4.0f} n={m.sum():3d}]")
                    grid_info.append({"u": [u0, u1], "v": [v0, v1], "med_xyz": med.round(2).tolist(), "med_depth": round(dep, 1), "n": int(m.sum())})
                else:
                    row_str.append(f"[   --- (n={m.sum():2d})               ]")
            print(f"  v={v0:.2f}-{v1:.2f}: " + " ".join(row_str))
        screen_summary[lbl] = {"cam": C.round(2).tolist(), "n_vis": int(len(P)), "grid": grid_info}

    # Also print landmarks
    print("\n[analyze] Solved 3D landmarks (0-12s):")
    for entry in lm.get("landmarks", []):
        if entry.get("t_sec", 99) <= 12.5:
            print(" ", entry)

    (OUT_DIR / "sparse_0_to_10s_analysis.json").write_text(
        json.dumps(screen_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main():
    src_map = extract_ref_frames()
    make_contact_sheets(src_map)
    analyze_sparse_cloud()


if __name__ == "__main__":
    main()
