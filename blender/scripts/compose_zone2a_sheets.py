"""Compose Zone 2A deliverables:
1. Core structures pure white-clay vs original film crop side-by-side proof sheet
2. 7-anchor solid Workbench top-bottom comparison sheet
3. 7-anchor translucent Workbench clay + cyan contour overlay sheet
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "output/blender/milestone-c-zone2a"
REF_DIR = OUT_DIR / "ref_anchors"
WB_DIR = OUT_DIR / "wb_anchors"
CLAY_DIR = OUT_DIR / "clay_proof"

FRAME_SIZE = (920, 360)
PROJECT_FPS = 60
SOURCE_FPS = 24

MAIN7 = (
    ("6p50s", 390, "FG sweeping stays, heavy right gantry & flat haul bench"),
    ("7p50s", 450, "FG inclined ramp truss, slag edge & rising left wall"),
    ("8p50s", 510, "Continuous dark slag dike + open flat bench + rear boom"),
    ("9p08s", 545, "Chevron / \\ hooded conveyors + slag dike + instanced CN171 fleet"),
    ("9p25s", 555, "Chevron / \\ conveyors + slag dike + continuous upper snow slope"),
    ("10p20s", 612, "Transfer rig sweeping boom & smooth descent to pit floor"),
    ("11p00s", 660, "Open snow pit floor + FG diagonal slag band + upper-R heavy machine"),
)

BG = (16, 20, 26)
LABEL_BG = (30, 39, 50)
MARGIN = 16
GUTTER = 12


def source_index(project_i: int) -> int:
    return (project_i * SOURCE_FPS + PROJECT_FPS // 2) // PROJECT_FPS


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_rgba(path: Path) -> Image.Image:
    return Image.open(path).convert("RGBA")


def overlay(reference: Image.Image, clay: Image.Image) -> Image.Image:
    orig = np.asarray(reference, dtype=np.float32)
    clay_rgba = np.asarray(clay, dtype=np.float32)
    clay_rgb = clay_rgba[..., :3]
    alpha = clay_rgba[..., 3] / 255.0
    luma = clay_rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    luma_edges = np.hypot(*np.gradient(luma))
    sil_edges = np.hypot(*np.gradient(alpha))
    edge = np.maximum(np.clip((luma_edges - 8.5) / 22.0, 0.0, 1.0) * alpha, sil_edges)
    clay_w = 0.40 * alpha[..., None]
    cyan_w = 0.78 * np.clip(edge, 0.0, 1.0)[..., None]
    mixed = orig * (1.0 - clay_w) + clay_rgb * clay_w
    cyan = np.array([46.0, 234.0, 255.0], dtype=np.float32)
    return Image.fromarray(np.rint(mixed * (1.0 - cyan_w) + cyan * cyan_w).astype(np.uint8))


def _font(size: int):
    for p in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\consola.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default(size=size)


def build_core_assets_clay_vs_film() -> None:
    """Side-by-side crops comparing isolated pure white-clay core structures directly against original film crops."""
    specs = [
        (
            "1. Chevron / \\ Wide Hooded Conveyors - Isolated Pure White Clay vs Original Film (9.08s)",
            REF_DIR / f"ref_9p08s_i0545_src{source_index(545):04d}.png",
            CLAY_DIR / "pureclay_9p08s_chevrons_isolated.png",
            (0.05, 0.05, 0.98, 1.00),
        ),
        (
            "2. Diagonal Slag Dike + Hooded Conveyors + GPU-Instanced CN171 Fleet - Pure Clay vs Film (9.08s)",
            REF_DIR / f"ref_9p08s_i0545_src{source_index(545):04d}.png",
            CLAY_DIR / "pureclay_9p08s_chevron_dike_fleet.png",
            (0.00, 0.20, 1.00, 1.00),
        ),
        (
            "3. Foreground Sweeping Stays & Heavy Right Gantry - Pure White Clay vs Original Film (6.50s)",
            REF_DIR / f"ref_6p50s_i0390_src{source_index(390):04d}.png",
            CLAY_DIR / "pureclay_6p50s_gantry_stays.png",
            (0.00, 0.00, 1.00, 1.00),
        ),
        (
            "4. Pit-Floor Upper-Right Heavy Machine & Foreground Slag Band - Pure Clay vs Film (11.00s)",
            REF_DIR / f"ref_11p00s_i0660_src{source_index(660):04d}.png",
            CLAY_DIR / "pureclay_11p00s_pit_machine_floor.png",
            (0.00, 0.00, 1.00, 1.00),
        ),
    ]

    crop_w, crop_h = 840, 340
    hdr_h, row_hdr = 66, 30
    total_w = 2 * MARGIN + 2 * crop_w + GUTTER
    total_h = hdr_h + len(specs) * (row_hdr + crop_h + GUTTER) + MARGIN
    sheet = Image.new("RGB", (total_w, total_h), BG)
    draw = ImageDraw.Draw(sheet)
    tfont = _font(22)
    sfont = _font(15)
    lfont = _font(15)

    draw.text((MARGIN, 10), "Milestone C | Zone 2A | Core Structures Pure White-Clay vs Original Film Crops", font=tfont, fill=(244, 248, 252))
    draw.text((MARGIN, 38), "Left: Original Film Crop  |  Right: Pure White-Clay Studio Workbench Mesh (zero legacy >11.50s clutter)", font=sfont, fill=(172, 194, 212))

    fw, fh = FRAME_SIZE
    for row, (title, ref_p, clay_p, (u0, v0, u1, v1)) in enumerate(specs):
        box = (int(u0 * fw), int(v0 * fh), int(u1 * fw), int(v1 * fh))
        ref_c = load_rgb(ref_p).crop(box).resize((crop_w, crop_h), Image.Resampling.LANCZOS)
        clay_c = load_rgb(clay_p).crop(box).resize((crop_w, crop_h), Image.Resampling.LANCZOS)
        y0 = hdr_h + row * (row_hdr + crop_h + GUTTER)
        draw.rectangle((MARGIN, y0, total_w - MARGIN - 1, y0 + row_hdr - 1), fill=LABEL_BG)
        draw.text((MARGIN + 10, y0 + 6), title, font=lfont, fill=(238, 245, 250))
        sheet.paste(ref_c, (MARGIN, y0 + row_hdr))
        sheet.paste(clay_c, (MARGIN + crop_w + GUTTER, y0 + row_hdr))

    out_path = OUT_DIR / "zone2a_core_assets_clay_vs_film.png"
    sheet.save(out_path)
    print(f"Wrote {out_path} ({total_w}x{total_h})")


def build_7anchor_sheets() -> None:
    fw, fh = FRAME_SIZE
    tfont = _font(24)
    sfont = _font(16)
    lfont = _font(15)
    mfont = _font(13)

    pairs = []
    for stamp, idx, desc in MAIN7:
        ref = load_rgb(REF_DIR / f"ref_{stamp}_i{idx:04d}_src{source_index(idx):04d}.png")
        solid = load_rgb(WB_DIR / f"solid_{stamp}_i{idx:04d}.png")
        clay = load_rgba(WB_DIR / f"clay_{stamp}_i{idx:04d}.png")
        pairs.append((stamp, idx, desc, ref, solid, overlay(ref, clay)))

    # Sheet A: Top-Bottom Solid Workbench Comparison (2 columns x 4 rows, 7 tiles)
    cols = 2
    rows = (len(pairs) + cols - 1) // cols
    hdr_h, tile_hdr, divider = 68, 32, 2
    tile_h = tile_hdr + 2 * fh + divider
    w_tb = 2 * MARGIN + cols * fw + (cols - 1) * GUTTER
    h_tb = hdr_h + rows * tile_h + (rows - 1) * GUTTER + MARGIN
    tb = Image.new("RGB", (w_tb, h_tb), BG)
    draw = ImageDraw.Draw(tb)
    draw.text((MARGIN, 10), "Milestone C | Zone 2A (6.50-11.00s) | 7-Anchor Solid Workbench Top/Bottom Comparison", font=tfont, fill=(244, 248, 252))
    draw.text((MARGIN, 40), "Top: Original Film  |  Bottom: Solid Workbench (Zone 2A continuous terrain + hooded conveyors + GPU-instanced CN171 fleet)", font=sfont, fill=(172, 194, 212))

    for k, (stamp, idx, desc, ref, solid, _) in enumerate(pairs):
        r, c = divmod(k, cols)
        x = MARGIN + c * (fw + GUTTER)
        y = hdr_h + r * (tile_h + GUTTER)
        draw.rectangle((x, y, x + fw - 1, y + tile_hdr - 1), fill=LABEL_BG)
        draw.text((x + 10, y + 7), f"{stamp.replace('p', '.')}  {desc}", font=lfont, fill=(238, 245, 250))
        draw.text((x + fw - 10, y + 16), f"Movie {source_index(idx):04d} / Blender {idx + 1:04d}", font=mfont, fill=(164, 199, 218), anchor="rm")
        tb.paste(ref, (x, y + tile_hdr))
        tb.paste(solid, (x, y + tile_hdr + fh + divider))

    p_tb = OUT_DIR / "zone2a_7anchors_top_bottom_compare.png"
    tb.save(p_tb)
    print(f"Wrote {p_tb} ({w_tb}x{h_tb})")

    # Sheet B: Translucent Overlay Sheet (2 columns x 4 rows, 7 tiles)
    tile_h_ov = tile_hdr + fh
    h_ov = hdr_h + rows * tile_h_ov + (rows - 1) * GUTTER + MARGIN
    ov = Image.new("RGB", (w_tb, h_ov), BG)
    draw = ImageDraw.Draw(ov)
    draw.text((MARGIN, 10), "Milestone C | Zone 2A (6.50-11.00s) | 7-Anchor Translucent Clay + Cyan Contour Overlay", font=tfont, fill=(244, 248, 252))
    draw.text((MARGIN, 40), "Original Film blended with 40% Workbench Clay + Cyan Silhouette/Edge Contours (Frozen Camera)", font=sfont, fill=(172, 194, 212))

    for k, (stamp, idx, desc, _, _, ov_img) in enumerate(pairs):
        r, c = divmod(k, cols)
        x = MARGIN + c * (fw + GUTTER)
        y = hdr_h + r * (tile_h_ov + GUTTER)
        draw.rectangle((x, y, x + fw - 1, y + tile_hdr - 1), fill=LABEL_BG)
        draw.text((x + 10, y + 7), f"{stamp.replace('p', '.')}  {desc}", font=lfont, fill=(238, 245, 250))
        draw.text((x + fw - 10, y + 16), f"Movie {source_index(idx):04d} / Blender {idx + 1:04d}", font=mfont, fill=(164, 199, 218), anchor="rm")
        ov.paste(ov_img, (x, y + tile_hdr))

    p_ov = OUT_DIR / "zone2a_7anchors_workbench_overlay.png"
    ov.save(p_ov)
    print(f"Wrote {p_ov} ({w_tb}x{h_ov})")


def main() -> None:
    build_core_assets_clay_vs_film()
    build_7anchor_sheets()


if __name__ == "__main__":
    main()
