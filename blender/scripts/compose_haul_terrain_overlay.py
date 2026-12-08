"""Compose 10-anchor transparent Workbench overlay sheet (anchors_10frame_workbench_overlay.png) + 14.67s/14.87s clearance overlay."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "output/blender/milestone-c-haul-terrain-layout"
REF_DIR = OUT_DIR / "ref_anchors"
WB_DIR = OUT_DIR / "wb_anchors"

FPS = 60
SRC_FPS = 24
ANCHORS_10 = [
    ("0p88s", 53, "0.88s | Z1 Wide Snowy Road + Left Mast"),
    ("4p73s", 284, "4.73s | Z1 Fg Sweep Gantry + Hero"),
    ("5p50s", 330, "5.50s | Z1 Twin Truss Towers Sweep"),
    ("9p08s", 545, "9.08s | Z2 V-Chevron + Upper-Left Closure"),
    ("12p50s", 750, "12.50s | Z3 Fg Deck + Mid Excavator"),
    ("14p08s", 845, "14.08s | Z3 Diag Snow Ridge + Pedestal + Exc"),
    ("15p50s", 930, "15.50s | Z3 Close Bucket-Wheel Pass"),
    ("16p50s", 990, "16.50s | Z3 Triple Bucket-Wheel Cluster"),
    ("20p50s", 1230, "20.50s | Z3 Corridor + Left Promontory"),
    ("24p50s", 1470, "24.50s | Z3 Distant Rim + Engine Pylon"),
]
EXTRA_2 = [
    ("14p67s", 880, "14.67s (f881) | Overhang Clearance Pass"),
    ("14p87s", 892, "14.87s (f893) | Overhang Clearance Pass"),
]


def composite_overlay(ref_path: Path, clay_path: Path) -> Image.Image:
    ref = Image.open(ref_path).convert("RGBA")
    clay = Image.open(clay_path).convert("RGBA")
    if clay.size != ref.size:
        clay = clay.resize(ref.size, Image.Resampling.LANCZOS)

    ref_arr = np.asarray(ref, dtype=np.float32)
    clay_arr = np.asarray(clay, dtype=np.float32)
    alpha = clay_arr[..., 3:4] / 255.0

    # Extract crisp edges from clay luminance + alpha boundary for cyan wireframe/silhouette lines
    gray = 0.299 * clay_arr[..., 0] + 0.587 * clay_arr[..., 1] + 0.114 * clay_arr[..., 2]
    gy, gx = np.gradient(gray)
    grad = np.hypot(gx, gy)
    edge = np.clip((grad - 7.0) / 18.0, 0.0, 1.0)[..., None] * alpha

    # Also detect sky-boundary (alpha edge) in bright magenta so any sky leak pops out immediately!
    ay, ax = np.gradient(alpha[..., 0])
    sky_edge = np.clip(np.hypot(ax, ay) * 2.5, 0.0, 1.0)[..., None]

    # Blend 48% clay + 52% original movie where geometry exists; tint uncovered sky slightly warm-red if any
    blend_w = 0.46 * alpha
    out = ref_arr[..., :3] * (1.0 - blend_w) + clay_arr[..., :3] * blend_w
    # Add crisp cyan structural contour lines
    cyan = np.array([40.0, 245.0, 255.0], dtype=np.float32)
    out = out * (1.0 - 0.72 * edge) + cyan * (0.72 * edge)
    # Highlight sky boundary edge in amber
    amber = np.array([255.0, 170.0, 40.0], dtype=np.float32)
    out = out * (1.0 - 0.85 * sky_edge) + amber * (0.85 * sky_edge)

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def stitch_sheet(items: list[tuple[str, int, str]], cols: int, out_png: Path, title: str, tile_w: int = 690, tile_h: int = 270) -> None:
    hdr_h = 26
    pad = 8
    rows = math.ceil(len(items) / cols)
    canvas = Image.new("RGB", (cols * (tile_w + pad) + pad, rows * (tile_h + hdr_h + pad) + pad + 34), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 9), title, fill=(235, 242, 252))
    for idx, (label, i, desc) in enumerate(items):
        src_idx = (i * SRC_FPS + FPS // 2) // FPS
        ref_p = REF_DIR / f"ref_{label}_i{i:04d}_src{src_idx:04d}.png"
        clay_p = WB_DIR / f"clay_{label}_i{i:04d}.png"
        comp = composite_overlay(ref_p, clay_p).resize((tile_w, tile_h), Image.Resampling.LANCZOS)

        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = 34 + pad + r * (tile_h + hdr_h + pad)
        draw.rectangle([x, y, x + tile_w, y + hdr_h], fill=(26, 31, 42))
        draw.text((x + 8, y + 6), f"{desc}  (i={i} / f{i+1})", fill=(120, 235, 255))
        canvas.paste(comp, (x, y + hdr_h))
    canvas.save(out_png)
    print(f"Wrote {out_png} ({canvas.size[0]}x{canvas.size[1]})")


def main() -> None:
    stitch_sheet(
        ANCHORS_10, 2,
        OUT_DIR / "anchors_10frame_workbench_overlay.png",
        "MILESTONE C STAGE 2 | 10-ANCHOR WORKBENCH TRANSPARENT CLAY + CYAN CONTOUR OVERLAY ON ORIGINAL FILM (920x360)",
        tile_w=644, tile_h=252,
    )
    stitch_sheet(
        EXTRA_2, 2,
        OUT_DIR / "clearance_14p67_14p87_overlay.png",
        "MILESTONE C STAGE 2 | 14.67s & 14.87s OVERHANG CLEARANCE OVERLAY",
        tile_w=644, tile_h=252,
    )


if __name__ == "__main__":
    main()
