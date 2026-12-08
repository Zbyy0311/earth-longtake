"""Compose all Zone 2A v2 visual comparison sheets:
1. 4-Entity Whitelist pure white-clay vs original film side-by-side proof sheet
2. 14-Frame evenly-spaced (5.00-11.50s, step 0.50s) solid Workbench top/bottom anti-stray-rod strip
3. 7-Anchor translucent Workbench clay + cyan contour overlay sheet
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "output/blender/milestone-c-zone2a-v2"
REF_DIR = OUT_DIR / "ref_frames"
STRIP_DIR = OUT_DIR / "wb_strip14"
ANCHOR_DIR = OUT_DIR / "wb_anchors"
CLAY_DIR = OUT_DIR / "clay_4entities"
VID = Path(
    r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4"
)

FRAME_SIZE = (920, 360)
PROJECT_FPS = 60
SOURCE_FPS = 24
BG = (16, 20, 26)
LABEL_BG = (30, 39, 50)
MARGIN = 16
GUTTER = 12

STRIP14 = tuple((f"{i/60:.2f}s".replace(".", "p"), i) for i in range(300, 691, 30))
MAIN7 = (
    ("6p50s", 390, "Entity #1: Overhead cable gantry, two Y-fork slings & right heavy crane"),
    ("7p50s", 450, "Transition past overhead gantry onto slag bench approach"),
    ("8p50s", 510, "Elongated dark slag dike + Z=70m flat work bench"),
    ("9p08s", 545, "Entity #2: Twin wide hooded / \\ chevron conveyors + GPU-instanced fleet"),
    ("9p25s", 555, "Entity #2: Stable FOE-centered contraction under C2 climb camera"),
    ("10p20s", 612, "Entity #3: Heavy crawler rig + snow-topped boom (clean bottom-left!)"),
    ("11p00s", 660, "Entity #4: Pit-floor twin-drum crusher machine + FG diagonal slag band"),
)


def source_index(project_i: int) -> int:
    return (project_i * SOURCE_FPS + PROJECT_FPS // 2) // PROJECT_FPS


def _font(size: int):
    for p in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\consola.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default(size=size)


def ensure_ref_frame(stamp: str, idx: int) -> Path:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    src = source_index(idx)
    dst = REF_DIR / f"ref_{stamp}_i{idx:04d}_src{src:04d}.png"
    if not dst.exists():
        cmd = [
            "ffmpeg", "-nostdin", "-y", "-hide_banner", "-v", "error",
            "-i", str(VID),
            "-vf", f"select=eq(n\\,{src}),crop=920:360:0:0",
            "-frames:v", "1", "-update", "1", str(dst),
        ]
        subprocess.run(cmd, check=True)
    return dst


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


def build_4entity_clay_sheet() -> None:
    specs = [
        (
            "Entity #1 (4.70-7.50s) | Overhead Cableway Gantry + Two Inverted-Y Slings + Right Heavy Crane (6.50s)",
            ensure_ref_frame("6p50s", 390),
            CLAY_DIR / "entity1_6p50s_yfork_gantry.png",
        ),
        (
            "Entity #2 (8.00-9.80s) | Elongated Slag Dike + Twin Wide Hooded / \\ Chevron Conveyors + CN171 Fleet (9.08s)",
            ensure_ref_frame("9p08s", 545),
            CLAY_DIR / "entity2_9p08s_chevron_dike.png",
        ),
        (
            "Entity #3 (9.50-10.60s) | Heavy Crawler Superstructure + Snow-Topped Boom + Clean Bottom-Left (10.20s)",
            ensure_ref_frame("10p20s", 612),
            CLAY_DIR / "entity3_10p20s_heavy_crawler.png",
        ),
        (
            "Entity #4 (10.60-11.50s) | Pit-Floor Twin-Drum Rotary Crusher Machine + FG Slag Band (11.00s)",
            ensure_ref_frame("11p00s", 660),
            CLAY_DIR / "entity4_11p00s_twin_drum_pit.png",
        ),
    ]
    fw, fh = FRAME_SIZE
    hdr_h, row_hdr = 68, 30
    total_w = 2 * MARGIN + 2 * fw + GUTTER
    total_h = hdr_h + len(specs) * (row_hdr + fh + GUTTER) + MARGIN
    sheet = Image.new("RGB", (total_w, total_h), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((MARGIN, 10), "Milestone C | Zone 2A v2 | Strict 4-Entity Whitelist Pure White-Clay vs Original Film", font=_font(23), fill=(244, 248, 252))
    draw.text((MARGIN, 40), "Left: Original Film  |  Right: Isolated Entity Pure White-Clay Studio Workbench (ZERO stray rods / ZERO >11.50s clutter)", font=_font(15), fill=(172, 194, 212))

    for row, (title, ref_p, clay_p) in enumerate(specs):
        y0 = hdr_h + row * (row_hdr + fh + GUTTER)
        draw.rectangle((MARGIN, y0, total_w - MARGIN - 1, y0 + row_hdr - 1), fill=LABEL_BG)
        draw.text((MARGIN + 10, y0 + 6), title, font=_font(15), fill=(238, 245, 250))
        sheet.paste(Image.open(ref_p).convert("RGB"), (MARGIN, y0 + row_hdr))
        sheet.paste(Image.open(clay_p).convert("RGB"), (MARGIN + fw + GUTTER, y0 + row_hdr))

    out = OUT_DIR / "zone2a_v2_4entities_clay_vs_film.png"
    sheet.save(out)
    print(f"Wrote {out} ({total_w}x{total_h})")


def build_14frame_strip() -> None:
    """14-frame (5.00s-11.50s, step 0.50s) pure solid Workbench top/bottom comparison strip (2 cols x 7 rows)."""
    # Scale each panel slightly to 736x288 so 2x7 sheet stays crisp, legible, and compact (~1520x4400)
    pw, ph = 736, 288
    cols = 2
    rows = 7
    hdr_h, tile_hdr, div = 68, 28, 2
    tile_h = tile_hdr + 2 * ph + div
    total_w = 2 * MARGIN + cols * pw + (cols - 1) * GUTTER
    total_h = hdr_h + rows * tile_h + (rows - 1) * GUTTER + MARGIN
    sheet = Image.new("RGB", (total_w, total_h), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((MARGIN, 10), "Milestone C | Zone 2A v2 | 14-Frame Dynamic Anti-Stray-Rod Audit Strip (5.00 - 11.50s, step 0.50s)", font=_font(22), fill=(244, 248, 252))
    draw.text((MARGIN, 40), "Top: Original Film  |  Bottom: Solid Workbench (New C2 Climb Camera + Strict 4-Entity Whitelist)", font=_font(15), fill=(172, 194, 212))

    for k, (stamp, idx) in enumerate(STRIP14):
        ref = Image.open(ensure_ref_frame(stamp, idx)).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        wb = Image.open(STRIP_DIR / f"solid_{stamp}_i{idx:04d}.png").convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        r, c = divmod(k, cols)
        x = MARGIN + c * (pw + GUTTER)
        y = hdr_h + r * (tile_h + GUTTER)
        draw.rectangle((x, y, x + pw - 1, y + tile_hdr - 1), fill=LABEL_BG)
        draw.text((x + 8, y + 5), f"t = {stamp.replace('p', '.')}  (i={idx:03d})", font=_font(14), fill=(238, 245, 250))
        draw.text((x + pw - 8, y + 14), f"Movie {source_index(idx):04d} / Blender {idx + 1:04d}", font=_font(12), fill=(164, 199, 218), anchor="rm")
        sheet.paste(ref, (x, y + tile_hdr))
        sheet.paste(wb, (x, y + tile_hdr + ph + div))

    out = OUT_DIR / "zone2a_v2_14frame_0p5s_strip.png"
    sheet.save(out)
    print(f"Wrote {out} ({total_w}x{total_h})")


def build_7anchor_overlay() -> None:
    fw, fh = FRAME_SIZE
    cols, rows = 2, 4
    hdr_h, tile_hdr = 68, 30
    tile_h = tile_hdr + fh
    total_w = 2 * MARGIN + cols * fw + (cols - 1) * GUTTER
    total_h = hdr_h + rows * tile_h + (rows - 1) * GUTTER + MARGIN
    sheet = Image.new("RGB", (total_w, total_h), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((MARGIN, 10), "Milestone C | Zone 2A v2 | 7-Anchor Translucent Clay + Cyan Contour Overlay (New C2 Climb Camera)", font=_font(23), fill=(244, 248, 252))
    draw.text((MARGIN, 40), "Original Film blended with 40% Workbench Clay + Cyan Contours (Strict 4-Entity Whitelist)", font=_font(15), fill=(172, 194, 212))

    for k, (stamp, idx, desc) in enumerate(MAIN7):
        ref = Image.open(ensure_ref_frame(stamp, idx)).convert("RGB")
        clay = Image.open(ANCHOR_DIR / f"clay_{stamp}_i{idx:04d}.png").convert("RGBA")
        ov = overlay(ref, clay)
        r, c = divmod(k, cols)
        x = MARGIN + c * (fw + GUTTER)
        y = hdr_h + r * (tile_h + GUTTER)
        draw.rectangle((x, y, x + fw - 1, y + tile_hdr - 1), fill=LABEL_BG)
        draw.text((x + 10, y + 6), f"{stamp.replace('p', '.')}  {desc}", font=_font(14), fill=(238, 245, 250))
        draw.text((x + fw - 10, y + 15), f"Movie {source_index(idx):04d} / Blender {idx + 1:04d}", font=_font(12), fill=(164, 199, 218), anchor="rm")
        sheet.paste(ov, (x, y + tile_hdr))

    out = OUT_DIR / "zone2a_v2_7anchors_overlay.png"
    sheet.save(out)
    print(f"Wrote {out} ({total_w}x{total_h})")


def main() -> None:
    build_4entity_clay_sheet()
    build_14frame_strip()
    build_7anchor_overlay()


if __name__ == "__main__":
    main()
