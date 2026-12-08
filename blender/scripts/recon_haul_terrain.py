"""Reconnaissance for Milestone C Stage 2: haul camera trajectory (0-26.25s), anchors, and 10-anchor movie reference extraction."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
BRIDGE_TIMELINE = REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json"
V3_CAM_JSON = REPO / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json"
OUT_DIR = REPO / "output/blender/milestone-c-haul-terrain-layout"
REF_DIR = OUT_DIR / "ref_anchors"
ORIGINAL_MP4 = Path(
    r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4"
)

FPS = 60
SRC_FPS = 24
ANCHORS = [
    ("0p88s", 53),
    ("4p73s", 284),
    ("5p50s", 330),
    ("9p08s", 545),
    ("12p50s", 750),
    ("14p08s", 845),
    ("15p50s", 930),
    ("16p50s", 990),
    ("20p50s", 1230),
    ("24p50s", 1470),
]
EXTRA_CLEARANCE = [
    ("9p25s", 555),
    ("14p67s", 880),
    ("14p87s", 892),
    ("19p50s", 1170),
    ("22p00s", 1320),
    ("25p25s", 1514),
]


def quat_to_rot3(qw, qx, qy, qz):
    # Camera local axes in world: right=+X, up=+Y, forward=-Z
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    r00 = 1 - 2 * (yy + zz)
    r01 = 2 * (xy - wz)
    r02 = 2 * (xz + wy)
    r10 = 2 * (xy + wz)
    r11 = 1 - 2 * (xx + zz)
    r12 = 2 * (yz - wx)
    r20 = 2 * (xz - wy)
    r21 = 2 * (yz + wx)
    r22 = 1 - 2 * (xx + yy)
    right = (r00, r10, r20)
    up = (r01, r11, r21)
    fwd = (-r02, -r12, -r22)
    return right, up, fwd


def extract_movie_frame(src_idx: int, dst_png: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-v", "error",
        "-i", str(ORIGINAL_MP4),
        "-vf", f"select=eq(n\\,{src_idx}),crop=920:360:0:0",
        "-frames:v", "1",
        str(dst_png),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not dst_png.exists():
        raise RuntimeError(f"ffmpeg failed for src {src_idx}: {res.stderr}")


def stitch_grid(items: list[tuple[str, Path]], cols: int, out_png: Path, title: str) -> None:
    tile_w, tile_h = 460, 180
    hdr_h = 26
    pad = 8
    rows = math.ceil(len(items) / cols)
    canvas = Image.new("RGB", (cols * (tile_w + pad) + pad, rows * (tile_h + hdr_h + pad) + pad + 32), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(235, 240, 248))
    for idx, (label, path) in enumerate(items):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = 32 + pad + r * (tile_h + hdr_h + pad)
        draw.rectangle([x, y, x + tile_w, y + hdr_h], fill=(28, 32, 42))
        draw.text((x + 6, y + 6), label, fill=(130, 230, 255))
        im = Image.open(path).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + hdr_h))
    canvas.save(out_png)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    timeline = json.loads(BRIDGE_TIMELINE.read_text(encoding="utf-8"))
    v3_cam = json.loads(V3_CAM_JSON.read_text(encoding="utf-8"))
    frames = timeline["frames"]
    print(f"Total timeline frames: {len(frames)}, v3 cam frames: {len(v3_cam['frames'])}")

    haul_indices = [i for i, row in enumerate(frames) if "haul" in row.get("cameras", {})]
    print(f"Haul camera frame range: i={haul_indices[0]}..{haul_indices[-1]} (count={len(haul_indices)}, t={haul_indices[0]/60:.3f}s..{haul_indices[-1]/60:.3f}s)")

    # Check active scene cuts
    scene_ranges = {}
    for i, row in enumerate(frames):
        for s in row.get("cameras", {}):
            if s not in scene_ranges:
                scene_ranges[s] = [i, i]
            else:
                scene_ranges[s][1] = i
    print("Scene camera ranges:", {k: (v[0], v[1], round(v[0]/60, 3), round(v[1]/60, 3)) for k, v in scene_ranges.items()})

    # Check subjects in haul
    haul_subjects = set()
    for i in range(0, min(len(frames), 1580), 30):
        for k in frames[i].get("subjects", {}):
            if k.startswith("haul__"):
                haul_subjects.add(k)
    print(f"Haul subjects ({len(haul_subjects)}):", sorted(haul_subjects))

    # Dump key subject positions (Hero, megaWheelL/M/R, etc.)
    for name in sorted(haul_subjects):
        if any(tok in name for tok in ("Hero", "mega", "Wheel", "wheel", "Excav", "Conv", "Ped")):
            for sample_i in (0, 284, 545, 750, 845, 880, 930, 990, 1230, 1470):
                if name in frames[sample_i].get("subjects", {}):
                    subj = frames[sample_i]["subjects"][name]
                    loc = [round(v, 2) for v in subj["location"]]
                    print(f"  subj {name} @ i={sample_i} ({sample_i/60:.2f}s): loc={loc}")
                    if sample_i > 0 and "Hero" not in name:
                        break

    # Merged camera lookup
    def get_cam(i: int) -> dict:
        if i < len(v3_cam["frames"]):
            return v3_cam["frames"][i]
        return frames[i]["cameras"]["haul"]

    # Check seam continuity at i=359 -> 360
    c359 = get_cam(359)
    c360 = get_cam(360)
    b359 = frames[359]["cameras"]["haul"]
    seam_diff = max(abs(a - b) for a, b in zip(c359["location"], b359["location"]))
    print(f"Seam check i=359 v3 vs bridge loc maxDiff={seam_diff:.9f}")

    # Sample camera trajectory every 1.0s + all anchors + clearance frames
    report = {"haul_range": [haul_indices[0], haul_indices[-1]], "anchors": {}, "trajectory_1s": []}
    xs, ys, zs = [], [], []
    for i in range(0, 1575):
        if "haul" not in frames[i]["cameras"]:
            break
        c = get_cam(i)
        loc = c["location"]
        xs.append(loc[0]); ys.append(loc[1]); zs.append(loc[2])
        if i % 60 == 0 or i in (1514, 1515, 1574):
            r, u, f = quat_to_rot3(*c["quaternion_wxyz"])
            pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, f[2]))))
            yaw_deg = math.degrees(math.atan2(f[1], f[0]))
            report["trajectory_1s"].append({
                "i": i, "t": round(i / 60.0, 3),
                "loc": [round(v, 2) for v in loc],
                "fwd": [round(v, 3) for v in f],
                "yaw_deg": round(yaw_deg, 1),
                "pitch_deg": round(pitch_deg, 1),
                "lens": round(c["lens"], 2),
            })
    print(f"Camera bbox 0..26.25s: X=[{min(xs):.1f}, {max(xs):.1f}] Y=[{min(ys):.1f}, {max(ys):.1f}] Z=[{min(zs):.1f}, {max(zs):.1f}]")

    print("\n--- 1s Trajectory ---")
    for row in report["trajectory_1s"]:
        print(f"  t={row['t']:5.2f}s (i={row['i']:4d}) loc={row['loc']} fwd={row['fwd']} yaw={row['yaw_deg']:6.1f} pitch={row['pitch_deg']:5.1f} lens={row['lens']:5.1f}")

    print("\n--- Anchor & Clearance Camera States ---")
    anchor_tiles = []
    extra_tiles = []
    for group, tiles in ((ANCHORS, anchor_tiles), (EXTRA_CLEARANCE, extra_tiles)):
        for label, i in group:
            c = get_cam(i)
            r, u, f = quat_to_rot3(*c["quaternion_wxyz"])
            pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, f[2]))))
            yaw_deg = math.degrees(math.atan2(f[1], f[0]))
            src_idx = (i * SRC_FPS + FPS // 2) // FPS
            dst = REF_DIR / f"ref_{label}_i{i:04d}_src{src_idx:04d}.png"
            extract_movie_frame(src_idx, dst)
            tiles.append((f"{label} | i={i} (f{i+1}) | src={src_idx} ({src_idx/24:.2f}s)", dst))
            report["anchors"][label] = {
                "i": i, "blender_frame": i + 1, "t": round(i / 60.0, 4),
                "src_24fps": src_idx,
                "loc": [round(v, 3) for v in c["location"]],
                "fwd": [round(v, 4) for v in f],
                "right": [round(v, 4) for v in r],
                "up": [round(v, 4) for v in u],
                "yaw_deg": round(yaw_deg, 2),
                "pitch_deg": round(pitch_deg, 2),
                "lens": round(c["lens"], 2),
                "shift_x": round(c.get("shift_x", 0.0), 4),
                "shift_y": round(c.get("shift_y", 0.0), 4),
            }
            print(f"  {label:6s} i={i:4d} (src={src_idx:3d}) loc={[round(v,1) for v in c['location']]} yaw={yaw_deg:6.1f} pitch={pitch_deg:5.1f} lens={c['lens']:5.1f}")

    stitch_grid(anchor_tiles, 2, OUT_DIR / "ref_10anchors_contact.png", "ORIGINAL FILM 920x360 | 10 STAGE-2 ANCHOR FRAMES")
    stitch_grid(extra_tiles, 2, OUT_DIR / "ref_clearance_context.png", "ORIGINAL FILM 920x360 | EXTRA CLEARANCE & TRANSITION CONTEXT")
    (OUT_DIR / "recon_haul_trajectory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote recon data and contact sheets to {OUT_DIR}")


if __name__ == "__main__":
    main()
