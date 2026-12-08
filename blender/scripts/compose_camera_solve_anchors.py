"""Composite the 12 anchor Blender RGBA wireframe/grid/crosshair/3D-track overlays onto
the native 920x360 original film frames and emit:
  - Individual composited PNGs in `output/blender/camera-solve-haul/anchor_overlays_comp/`
  - High-resolution 12-anchor contact montage `anchor_12_wireframe_overlay_sheet.png`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "output/blender/camera-solve-haul"
FRAMES_24_DIR = OUT_DIR / "frames_24fps"
RAW_DIR = OUT_DIR / "anchor_overlays_raw"
COMP_DIR = OUT_DIR / "anchor_overlays_comp"
CAM_JSON = OUT_DIR / "solved_camera_haul_0_to_25p25s.json"

FPS = 60
SRC_FPS = 24
ANCHORS_12 = (
    ("4p73s", 284, "Main Haul Road + Hero CN171 (Z=45m)"),
    ("6p50s", 390, "End of C2 Seam Blend -> Pure SfM"),
    ("9p08s", 545, "9s Chevron Conveyor Apex & Pit Wall"),
    ("11p00s", 660, "11s Deep Mine Pit Floor & Terraces"),
    ("12p50s", 750, "12.5s Midground Bucket-Wheel Excavator"),
    ("14p08s", 845, "14.1s Excavator + Stepped Rotunda"),
    ("14p87s", 892, "14.9s Stepped Circular Rotunda"),
    ("15p50s", 930, "15.5s Close Pass Triple Bucket Wheel"),
    ("16p50s", 990, "16.5s Triple Bucket Wheel Orbit"),
    ("19p50s", 1170, "19.5s Elevated Corridor Entry"),
    ("20p50s", 1230, "20.5s Elevated Corridor Axis"),
    ("24p50s", 1470, "24.5s Thick Fog Tail (Extrapolated)"),
)


def _font(size: int, mono: bool = False):
    cands = (
        (r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf")
        if mono
        else (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf")
    )
    for p in cands:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def expected_src(proj_i: int) -> int:
    return (proj_i * SRC_FPS + FPS // 2) // FPS


def main() -> None:
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    cam_data = json.loads(CAM_JSON.read_text(encoding="utf-8"))
    cams = cam_data["frames"]
    reproj_sum = cam_data["reprojection_summary"]["smoothed_sfm_4p5_to_24p21s"]

    tiles = []
    for stamp, proj_i, desc in ANCHORS_12:
        src = expected_src(proj_i)
        bg = Image.open(FRAMES_24_DIR / f"src_{src:04d}.png").convert("RGBA")
        ov = Image.open(RAW_DIR / f"overlay_{stamp}_f{proj_i + 1:05d}.png").convert("RGBA")
        if ov.size != bg.size:
            ov = ov.resize(bg.size, Image.Resampling.LANCZOS)
        # Slightly soften overlay alpha (85%) so underlying film features remain clearly visible beneath bright grid lines
        r, g, b, a = ov.split()
        a = a.point(lambda px: int(px * 0.88))
        ov = Image.merge("RGBA", (r, g, b, a))
        comp = Image.alpha_composite(bg, ov).convert("RGB")
        comp.save(COMP_DIR / f"comp_{stamp}_f{proj_i + 1:05d}.png")

        cf = cams[proj_i]
        err_s = f"{cf['sfm_reproj_err_px']:.2f}px" if cf["sfm_reproj_err_px"] is not None else "fog-extrap"
        hdr = f"t={proj_i/FPS:5.2f}s (f{proj_i+1:04d}, src={src:03d}) | {desc} | inl={cf['sfm_inliers']} err={err_s} [{cf['solve_status']}]"
        tiles.append((hdr, comp))

    # Build 3 columns x 4 rows high-res sheet (each tile 640x250)
    cols, rows = 3, 4
    tw, th = 640, 250
    hh, pd, top_h = 28, 10, 58
    W = cols * (tw + pd) + pd
    H = top_h + rows * (th + hh + pd) + pd
    sheet = Image.new("RGB", (W, H), (14, 19, 27))
    dr = ImageDraw.Draw(sheet)
    dr.text(
        (pd, 8),
        f"Haul 4.50-25.25s Camera Solve (SuperPoint+LightGlue+pycolmap BA) | 12-Anchor Wireframe Grid + 3D Landmarks + Track Points",
        font=_font(20), fill=(242, 248, 255),
    )
    dr.text(
        (pd, 35),
        f"Mean Reproj={reproj_sum['mean_px']:.3f}px | P95={reproj_sum['p95_px']:.3f}px | Prime Lens={cam_data['solved_prime_lens_mm']:.2f}mm | "
        f"Grid Colors: Cyan=Z45 Road | Lime=9-12s Pit | Yellow=12-15s Exc/Rot | Magenta=15.5-18s Wheel | Mint=19-24s Corridor | Red=3D Tracks",
        font=_font(13, mono=True), fill=(158, 210, 235),
    )
    f_hdr = _font(11, mono=True)
    for k, (hdr, im) in enumerate(tiles):
        r, c = divmod(k, cols)
        x = pd + c * (tw + pd)
        y = top_h + pd + r * (th + hh + pd)
        dr.rectangle((x, y, x + tw, y + hh), fill=(26, 34, 46))
        dr.text((x + 6, y + 7), hdr, font=f_hdr, fill=(140, 235, 255))
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))

    out_sheet = OUT_DIR / "anchor_12_wireframe_overlay_sheet.png"
    sheet.save(out_sheet)
    print(f"[compose] Wrote 12 individual overlays to {COMP_DIR} and montage to {out_sheet}")


if __name__ == "__main__":
    main()
