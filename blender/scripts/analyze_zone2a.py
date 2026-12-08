"""Extract Zone 2A reference frames, print camera trajectory, and build UV grid inspection sheet."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "output/blender/milestone-c-zone2a"
REF_DIR = OUT / "ref_anchors"
VID = Path(
    r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4"
)

ALL_ANCHORS = [
    ("5p50s", 330), ("6p00s", 360),
    ("6p50s", 390), ("7p00s", 420), ("7p50s", 450), ("8p00s", 480),
    ("8p50s", 510), ("9p08s", 545), ("9p25s", 555), ("9p60s", 576),
    ("10p20s", 612), ("10p60s", 636), ("11p00s", 660), ("11p50s", 690),
]
MAIN7 = [
    ("6p50s", 390), ("7p50s", 450), ("8p50s", 510), ("9p08s", 545),
    ("9p25s", 555), ("10p20s", 612), ("11p00s", 660),
]


def q_to_basis(q: list[float]):
    w, x, y, z = q
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    return rot[:, 0], rot[:, 1], -rot[:, 2]  # right, up, fwd


def cam_ray(cam: dict, u: float, v: float, aspect: float = 920.0 / 360.0, sensor_w: float = 36.0):
    loc = np.array(cam["location"], dtype=np.float64)
    right, up, fwd = q_to_basis(cam["quaternion_wxyz"])
    focal = cam["lens"] / sensor_w
    cx = 0.5 - cam["shift_x"]
    cy = 0.5 + cam["shift_y"] * aspect
    ex = (u - cx) / focal
    ey = -(v - cy) / (focal * aspect)
    d = fwd + ex * right + ey * up
    d /= np.linalg.norm(d)
    return loc, d


def main() -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    for stamp, idx in ALL_ANCHORS:
        src = (idx * 24 + 30) // 60
        dst = REF_DIR / f"ref_{stamp}_i{idx:04d}_src{src:04d}.png"
        if not dst.exists():
            cmd = [
                "ffmpeg", "-nostdin", "-y", "-hide_banner", "-v", "error",
                "-i", str(VID),
                "-vf", f"select=eq(n\\,{src}),crop=920:360:0:0",
                "-frames:v", "1", "-update", "1", str(dst),
            ]
            subprocess.run(cmd, check=True)

    # UV grid contact sheet for 5.50s + 7 main anchors (and a second sheet for extra transition frames)
    for sheet_name, frames in [
        ("ref_zone2a_uv_grid.png", [("5p50s", 330)] + MAIN7),
        ("ref_zone2a_extra_uv_grid.png", [("6p00s", 360), ("7p00s", 420), ("8p00s", 480), ("9p60s", 576), ("10p60s", 636), ("11p50s", 690)]),
    ]:
        w, h = 920, 360
        cols = 2
        rows = (len(frames) + cols - 1) // cols
        pad, hdr = 10, 28
        sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * (h + hdr) + (rows + 1) * pad), (18, 22, 28))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=16)
        sfont = ImageFont.load_default(size=12)
        for k, (stamp, idx) in enumerate(frames):
            src = (idx * 24 + 30) // 60
            im = Image.open(REF_DIR / f"ref_{stamp}_i{idx:04d}_src{src:04d}.png").convert("RGB")
            r, c = divmod(k, cols)
            x0 = pad + c * (w + pad)
            y0 = pad + r * (h + hdr + pad)
            draw.rectangle((x0, y0, x0 + w, y0 + hdr), fill=(32, 40, 52))
            draw.text((x0 + 8, y0 + 5), f"{stamp.replace('p', '.')}  (i={idx}, src={src})", font=font, fill=(240, 246, 252))
            sheet.paste(im, (x0, y0 + hdr))
            for i in range(1, 10):
                gx = x0 + int(w * i / 10)
                gy = y0 + hdr + int(h * i / 10)
                draw.line((gx, y0 + hdr, gx, y0 + hdr + h), fill=(255, 220, 40), width=1)
                draw.line((x0, gy, x0 + w, gy), fill=(255, 220, 40), width=1)
                draw.text((gx + 2, y0 + hdr + 2), f".{i}", font=sfont, fill=(255, 235, 90))
                draw.text((x0 + 2, gy + 2), f".{i}", font=sfont, fill=(255, 235, 90))
        sheet.save(OUT / sheet_name)
    print(f"Extracted {len(ALL_ANCHORS)} ref frames and saved UV grids to {OUT}")

    tl = json.loads((REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json").read_text(encoding="utf-8"))
    v3 = json.loads((REPO / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json").read_text(encoding="utf-8"))

    print("\n--- Camera Trajectory (5.50s - 11.50s) ---")
    for stamp, idx in ALL_ANCHORS:
        cam = v3["frames"][idx] if idx < 360 else tl["frames"][idx]["cameras"]["haul"]
        loc = np.array(cam["location"])
        right, up, fwd = q_to_basis(cam["quaternion_wxyz"])
        yaw = math.degrees(math.atan2(fwd[1], fwd[0]))
        pitch = math.degrees(math.asin(np.clip(fwd[2], -1, 1)))
        hero = tl["frames"][idx]["subjects"]["haul__Hero"]["location"]
        # Center ray Z=45 intersection
        _, dc = cam_ray(cam, 0.5, 0.5)
        if dc[2] < -1e-4:
            tc = (45.0 - loc[2]) / dc[2]
            pc = loc + tc * dc
            c_str = f"Z45@({pc[0]:6.1f},{pc[1]:6.1f}) d={tc:5.1f}m"
        else:
            c_str = "Z45@above"
        print(
            f"{stamp:6s} i={idx:4d} cam=({loc[0]:7.2f},{loc[1]:7.2f},{loc[2]:6.2f}) "
            f"fwd=({fwd[0]:+.3f},{fwd[1]:+.3f},{fwd[2]:+.3f}) yaw={yaw:+6.1f} pitch={pitch:+5.1f} "
            f"lens={cam['lens']:5.2f} sh=({cam['shift_x']:+.3f},{cam['shift_y']:+.3f}) | {c_str}"
        )


if __name__ == "__main__":
    main()
