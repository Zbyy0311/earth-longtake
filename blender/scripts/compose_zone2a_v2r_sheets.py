"""Compose Milestone C Zone 2A v2r visual deliverables:
1. 5-Frame Full-Scene Before/After Comparison Sheet (7.50s / 9.08s / 9.25s / 9.50s / 10.20s):
   Top = Original Film | Middle = Zone 2A v2 | Bottom = Zone 2A v2r
2. Updated 14-Frame Evenly-Spaced Strip (5.00-11.50s, step 0.50s): Top = Original Film | Bottom = v2r
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
V2_DIR = REPO / "output/blender/milestone-c-zone2a-v2"
OUT_DIR = REPO / "output/blender/milestone-c-zone2a-v2r"
REF_DIR = V2_DIR / "ref_frames"
STRIP_DIR = OUT_DIR / "wb_strip14"
CMP5_DIR = OUT_DIR / "wb_compare5"
VID = Path(
    r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4"
)

PROJECT_FPS = 60
SOURCE_FPS = 24
BG = (16, 20, 26)
LABEL_BG = (30, 39, 50)
TAG_BG = (18, 26, 36)
MARGIN = 16
GUTTER = 12

STRIP14 = tuple((f"{i/60:.2f}s".replace(".", "p"), i) for i in range(300, 691, 30))
COMPARE5 = (
    ("7p50s", 450, "Fix #2: Left '/' conveyor slimmed & recessed (eliminates close-pass central blockage)"),
    ("9p08s", 545, "Fix #1: Entity3 delayed behind 9.08s cam -> 0.0% occlusion of right '\\' conveyor"),
    ("9p25s", 555, "Fix #1: Entity3 0.0% in 9.25s right half -> full chevron & trucks unobstructed"),
    ("9p50s", 570, "Fix #1: Natural right-corner entry timing at t >= 9.50s (no left-screen flooding)"),
    ("10p20s", 612, "Fix #3: Entity4 left boom lowered -> bottom v=[0.80,1.00] solid gray bar eliminated"),
)


def source_index(project_i: int) -> int:
    return (project_i * SOURCE_FPS + PROJECT_FPS // 2) // PROJECT_FPS


def _font(size: int, mono: bool = False):
    candidates = (
        (r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf")
        if mono
        else (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\consola.ttf")
    )
    for p in candidates:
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


def build_5frame_before_after() -> None:
    """5-frame full-scene comparison: 5 columns or 5 rows (Top=Original / Mid=v2 / Bot=v2r)."""
    # 5 stacked blocks laid out vertically at crisp 768x300 per sub-panel (or 2-col? Vertical 5-row or 5-col?)
    # Actually: 5 rows x 1 col (Top=Ref / Mid=v2 / Bot=v2r) at 920x360 is 952x5700 (very tall).
    # Better for side-by-side readability: each frame is ONE clean vertical triple-stack (Top=Original, Mid=v2, Bot=v2r),
    # arranged in a 3+2 grid (or 5 columns x 3 rows)! Wait: 5 columns x 3 rows at 512x200 each = 2640x740 -> super wide!
    # Best layout: 2 columns x 3 rows of triple-stacks (each triple-stack = Top: ORIGINAL / Mid: v2 / Bot: v2r at 768x300)!
    # Total size: 1580 x 3000 — every single frame crystal-clear and easy to compare Top/Mid/Bot!
    pw, ph = 768, 300
    cols = 2
    rows = 3
    hdr_h, tile_hdr, div = 72, 34, 2
    tile_h = tile_hdr + 3 * ph + 2 * div
    total_w = 2 * MARGIN + cols * pw + (cols - 1) * GUTTER
    total_h = hdr_h + rows * tile_h + (rows - 1) * GUTTER + MARGIN
    sheet = Image.new("RGB", (total_w, total_h), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (MARGIN, 10),
        "Milestone C | Zone 2A v2r | 5-Frame Full-Scene Occlusion Fix Comparison (Top: Original / Mid: v2 / Bot: v2r)",
        font=_font(21), fill=(244, 248, 252),
    )
    draw.text(
        (MARGIN, 42),
        "Frozen Camera calibrated_camera_zone2a_v2.json (maxDelta=0.0) | ALL 4 Whitelisted Entities Active Simultaneously",
        font=_font(15), fill=(172, 194, 212),
    )

    f_hdr = _font(14)
    f_meta = _font(12, mono=True)
    f_tag = _font(13, mono=True)

    for k, (stamp, idx, desc) in enumerate(COMPARE5):
        ref = Image.open(ensure_ref_frame(stamp, idx)).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        v2_p = V2_DIR / "wb_seq_5_to_11p50s_1k60" / f"f{idx + 1:05d}.png"
        v2_im = Image.open(v2_p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        v2r_p = CMP5_DIR / f"full_{stamp}_f{idx + 1:05d}.png"
        v2r_im = Image.open(v2r_p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)

        r, c = divmod(k, cols)
        x = MARGIN + c * (pw + GUTTER)
        y = hdr_h + r * (tile_h + GUTTER)
        draw.rectangle((x, y, x + pw - 1, y + tile_hdr - 1), fill=LABEL_BG)
        draw.text((x + 8, y + 4), f"t={idx / PROJECT_FPS:.2f}s (f{idx + 1:04d})  {desc}", font=f_hdr, fill=(240, 246, 252))
        draw.text((x + pw - 8, y + 20), f"i={idx:03d} | Movie {source_index(idx):04d}", font=f_meta, fill=(164, 199, 218), anchor="rm")

        panels = (
            ("TOP: ORIGINAL FILM", (255, 224, 130), ref),
            ("MID: ZONE 2A v2 (BEFORE)", (255, 148, 148), v2_im),
            ("BOT: ZONE 2A v2r (FIXED)", (130, 245, 170), v2r_im),
        )
        for p_i, (tag, color, im) in enumerate(panels):
            py = y + tile_hdr + p_i * (ph + div)
            sheet.paste(im, (x, py))
            draw.rectangle((x + 4, py + 4, x + 236, py + 24), fill=TAG_BG)
            draw.text((x + 10, py + 7), tag, font=f_tag, fill=color)

    out = OUT_DIR / "zone2a_v2r_5frame_before_after_compare.png"
    sheet.save(out)
    print(f"Wrote {out} ({total_w}x{total_h})")


def build_14frame_strip() -> None:
    """Updated 14-frame (5.00s-11.50s, step 0.50s) solid Workbench top/bottom strip (2 cols x 7 rows)."""
    pw, ph = 736, 288
    cols, rows = 2, 7
    hdr_h, tile_hdr, div = 68, 28, 2
    tile_h = tile_hdr + 2 * ph + div
    total_w = 2 * MARGIN + cols * pw + (cols - 1) * GUTTER
    total_h = hdr_h + rows * tile_h + (rows - 1) * GUTTER + MARGIN
    sheet = Image.new("RGB", (total_w, total_h), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (MARGIN, 10),
        "Milestone C | Zone 2A v2r | Updated 14-Frame Full-Scene Audit Strip (5.00 - 11.50s, step 0.50s)",
        font=_font(22), fill=(244, 248, 252),
    )
    draw.text(
        (MARGIN, 40),
        "Top: Original Film  |  Bottom: Solid Workbench v2r (Frozen C2 Camera + Strict 4-Entity Whitelist + Occlusion Fixes)",
        font=_font(15), fill=(172, 194, 212),
    )

    for k, (stamp, idx) in enumerate(STRIP14):
        ref = Image.open(ensure_ref_frame(stamp, idx)).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        wb = Image.open(STRIP_DIR / f"solid_{stamp}_i{idx:04d}.png").convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        r, c = divmod(k, cols)
        x = MARGIN + c * (pw + GUTTER)
        y = hdr_h + r * (tile_h + GUTTER)
        draw.rectangle((x, y, x + pw - 1, y + tile_hdr - 1), fill=LABEL_BG)
        draw.text((x + 8, y + 5), f"t = {idx / PROJECT_FPS:.2f}s  (i={idx:03d})", font=_font(14), fill=(238, 245, 250))
        draw.text((x + pw - 8, y + 14), f"Movie {source_index(idx):04d} / Blender f{idx + 1:04d}", font=_font(12, mono=True), fill=(164, 199, 218), anchor="rm")
        sheet.paste(ref, (x, y + tile_hdr))
        sheet.paste(wb, (x, y + tile_hdr + ph + div))

    out = OUT_DIR / "zone2a_v2r_14frame_0p5s_strip.png"
    sheet.save(out)
    print(f"Wrote {out} ({total_w}x{total_h})")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_5frame_before_after()
    build_14frame_strip()


if __name__ == "__main__":
    main()
