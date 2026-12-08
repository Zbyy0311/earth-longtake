"""Extract native 24fps frames (4.50-25.25s, crop=920:360:0:0) and build static-scene
feature masks that suppress:
  1. Top-left fixed watermark/title overlay on every frame (x in [0, 348], y in [0, 74]).
  2. Moving Hero + Traffic haul trucks during 4.50-6.00s (projected from approved Stage 1 v3
     3D rig transforms + dilated margin) so SfM only locks onto static snow, tire tracks,
     crane masts, cables, and pit terrain.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "output" / "blender" / "camera-solve-haul"
FRAMES_DIR = OUT_DIR / "frames_24fps"
MASKS_DIR = OUT_DIR / "masks_24fps"

ORIGINAL_MP4 = Path(
    r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4"
)
V3_CAM_JSON = REPO_ROOT / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json"
BRIDGE_JSON = REPO_ROOT / "output/bridge/v2-full-cam-r7/layout_timeline.json"
STAGE1_CALIB_JSON = REPO_ROOT / "blender/scripts/stage1_calib_v3.json"

SRC_START = 108   # 108 / 24 = 4.500s
SRC_END = 610     # 610 / 24 = 25.417s (covers 25.25s = src 606 + 4-frame tail buffer)
WIDTH, HEIGHT = 920, 360
ASPECT = WIDTH / HEIGHT
SENSOR_W = 36.0
FPS_60 = 60.0
FPS_24 = 24.0

# Measured watermark box: red bar (28,16)-(31,59), text (40,17)-(317,57).
WATERMARK_RECT = (0, 0, 348, 76)  # (x0, y0, x1, y1)


def q_to_basis(q):
    w, x, y, z = q
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    return rot[:, 0], rot[:, 1], -rot[:, 2]


def project_pt(cam: dict, pt: np.ndarray) -> tuple[float, float] | None:
    loc = np.asarray(cam["location"], dtype=np.float64)
    right, up, fwd = q_to_basis(cam["quaternion_wxyz"])
    rel = pt - loc
    ez = float(rel.dot(fwd))
    if ez <= 0.2:
        return None
    ex = float(rel.dot(right))
    ey = float(rel.dot(up))
    focal = float(cam["lens"]) / SENSOR_W
    cx = 0.5 - float(cam.get("shift_x", 0.0))
    cy = 0.5 + float(cam.get("shift_y", 0.0)) * ASPECT
    u = cx + (ex / ez) * focal
    v = cy - (ey / ez) * focal * ASPECT
    return u * WIDTH, v * HEIGHT


def ensure_frames() -> list[Path]:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    expected = [FRAMES_DIR / f"src_{idx:04d}.png" for idx in range(SRC_START, SRC_END + 1)]
    if all(p.is_file() for p in expected):
        return expected
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-v", "warning",
        "-i", str(ORIGINAL_MP4),
        "-vf", f"select=between(n\\,{SRC_START}\\,{SRC_END}),crop={WIDTH}:{HEIGHT}:0:0",
        "-fps_mode", "passthrough",
        "-start_number", str(SRC_START),
        str(FRAMES_DIR / "src_%04d.png"),
    ]
    subprocess.run(cmd, check=True)
    return expected


def truck_local_bbox_corners(scale: float = 1.0) -> np.ndarray:
    # CN171 truck length ~26.56m (y in [-14.2, +14.2]), width ~10.6m (x in [-6.0, +6.0]), height ~9.5m (z in [-0.2, 10.5])
    xs = (-6.5 * scale, 6.5 * scale)
    ys = (-15.0 * scale, 15.0 * scale)
    zs = (-0.3 * scale, 10.8 * scale)
    pts = []
    for x in xs:
        for y in ys:
            for z in zs:
                pts.append((x, y, z))
    return np.asarray(pts, dtype=np.float64)


def build_masks(frame_paths: list[Path]) -> None:
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    v3_cam = json.loads(V3_CAM_JSON.read_text(encoding="utf-8"))["frames"]
    tl_frames = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["frames"]
    calib = json.loads(STAGE1_CALIB_JSON.read_text(encoding="utf-8"))
    road_z = float(calib["terrain_road_z_world_m"])
    traffic_scale = float(calib["traffic_uniform_scale"])
    traffic_specs = calib["traffic"]

    hero_corners = truck_local_bbox_corners(1.0)
    traffic_corners = truck_local_bbox_corners(traffic_scale)

    # Precompute traffic reference world bases
    traffic_refs = []
    for spec in traffic_specs:
        ref_i = int(spec["reference_frame_i"])
        m_ref = np.asarray(tl_frames[ref_i]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"], dtype=np.float64).reshape(4, 4)
        rot_ref = m_ref[:3, :3]
        road_dir = rot_ref @ np.array([0.0, 1.0, 0.0])
        road_dir = road_dir / np.linalg.norm(road_dir)
        p_local = np.array([float(spec["lane_x_hero_local_m"]), float(spec["y_hero_local_at_reference_m"]), 0.0, 1.0])
        p_world = (m_ref @ p_local)[:3]
        p_world[2] = road_z
        speed = float(spec["signed_road_speed_mps"])
        # Rotation: if speed > 0, rotated 180 deg around Z
        r_truck = rot_ref.copy()
        if speed > 0:
            r_truck = r_truck @ np.diag([-1.0, -1.0, 1.0])
        traffic_refs.append((ref_i, p_world, road_dir, speed, r_truck))

    preview_tiles = []
    for src_idx in range(SRC_START, SRC_END + 1):
        mask = Image.new("L", (WIDTH, HEIGHT), 255)
        draw = ImageDraw.Draw(mask)
        # 1. Top-left fixed watermark
        draw.rectangle(WATERMARK_RECT, fill=0)

        # 2. Moving trucks in 4.50-6.00s (src 108..144)
        t_sec = src_idx / FPS_24
        if t_sec <= 6.05:
            proj_i = min(len(v3_cam) - 1, max(0, int(round(t_sec * FPS_60))))
            cam = v3_cam[proj_i]
            m_hero = np.asarray(tl_frames[proj_i]["subjects"]["haul__Hero"]["matrix_world_blender_row_major"], dtype=np.float64).reshape(4, 4)

            # Collect all truck bounding rects in screen space
            all_trucks = [(m_hero[:3, :3], m_hero[:3, 3], hero_corners)]
            for ref_i, p_world, road_dir, speed, r_truck in traffic_refs:
                pos = p_world + ((proj_i - ref_i) * speed / FPS_60) * road_dir
                all_trucks.append((r_truck, pos, traffic_corners))

            pad_x, pad_y = 45.0, 40.0
            for r_mat, t_vec, corners in all_trucks:
                pts_w = corners @ r_mat.T + t_vec
                uvs = []
                for p in pts_w:
                    uv = project_pt(cam, p)
                    if uv is not None:
                        uvs.append(uv)
                if len(uvs) >= 2:
                    xs = [u[0] for u in uvs]
                    ys = [u[1] for u in uvs]
                    x0 = max(0, int(math.floor(min(xs) - pad_x)))
                    y0 = max(0, int(math.floor(min(ys) - pad_y)))
                    x1 = min(WIDTH - 1, int(math.ceil(max(xs) + pad_x)))
                    y1 = min(HEIGHT - 1, int(math.ceil(max(ys) + pad_y)))
                    if x1 > x0 and y1 > y0 and x0 < WIDTH and x1 > 0 and y0 < HEIGHT and y1 > 0:
                        draw.rectangle((x0, y0, x1, y1), fill=0)

            # Extra safety masks for oncoming/foreground moving trucks in 4.50-6.25s film
            if 108 <= src_idx <= 122:
                # Right oncoming truck passing behind/right of Hero
                draw.rectangle((580, 95, 920, 245), fill=0)
            if 122 <= src_idx <= 152:
                # Foreground lower-left truck entering bottom edge & Hero climbing slightly above v3 merge
                draw.rectangle((0, 285, 420, 360), fill=0)
                draw.rectangle((320, 140, 660, 290), fill=0)

            # Also mask 5.5-6.2s small distant hero truck in center if t > 5.95s
            if src_idx in (108, 114, 120, 126, 132, 138, 144, 218):
                im = Image.open(FRAMES_DIR / f"src_{src_idx:04d}.png").convert("RGB")
                m_arr = np.asarray(mask)
                im_arr = np.asarray(im).copy()
                # Tint masked region dark red for visual QA
                im_arr[m_arr == 0] = (im_arr[m_arr == 0].astype(np.float32) * 0.35 + np.array([140, 20, 20])).clip(0, 255).astype(np.uint8)
                preview_tiles.append((f"src={src_idx} (t={t_sec:.2f}s)", Image.fromarray(im_arr)))

        mask.save(MASKS_DIR / f"src_{src_idx:04d}.png")

    # Save visual mask preview sheet
    cols = 2
    rows = math.ceil(len(preview_tiles) / cols)
    tw, th, hh, pd = 460, 180, 24, 8
    canvas = Image.new("RGB", (cols * (tw + pd) + pd, rows * (th + hh + pd) + pd + 28), (16, 18, 24))
    dr = ImageDraw.Draw(canvas)
    dr.text((pd, 6), "STATIC-SCENE FEATURE MASKS (RED = MASKED WATERMARK + MOVING TRUCKS)", fill=(235, 240, 248))
    for k, (lbl, tile) in enumerate(preview_tiles):
        r, c = divmod(k, cols)
        x = pd + c * (tw + pd)
        y = 28 + pd + r * (th + hh + pd)
        dr.rectangle((x, y, x + tw, y + hh), fill=(28, 32, 42))
        dr.text((x + 6, y + 5), lbl, fill=(130, 230, 255))
        canvas.paste(tile.resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    canvas.save(OUT_DIR / "mask_preview_4p5_to_9s.png")
    print(f"Wrote {SRC_END - SRC_START + 1} masks to {MASKS_DIR} and preview to {OUT_DIR / 'mask_preview_4p5_to_9s.png'}")


if __name__ == "__main__":
    frames = ensure_frames()
    build_masks(frames)
