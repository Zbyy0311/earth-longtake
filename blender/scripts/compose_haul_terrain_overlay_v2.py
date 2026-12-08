"""Build the Stage 2 v2 anchor, clearance, and diagnostic sheets at native crop size."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


OUT_DIR = Path(__file__).resolve().parents[2] / "output/blender/milestone-c-haul-terrain-layout-v2"
REFERENCE_DIR = OUT_DIR / "ref_anchors"
WORKBENCH_DIR = OUT_DIR / "wb_anchors"
FRAME_SIZE = (920, 360)
PROJECT_FPS = 60
SOURCE_FPS = 24
ANCHORS = (
    ("0p88s", 53, "Haul convoy and lattice mast"),
    ("4p73s", 284, "Haul trucks and road gantry"),
    ("5p50s", 330, "Haul road and gantry sweep"),
    ("9p08s", 545, "Chevron conveyor galleries"),
    ("11p00s", 660, "Pit-floor crusher plant and convoy"),
    ("12p50s", 750, "Excavator, drum and foreground bridge"),
    ("14p08s", 845, "Snow ridge and rotary pedestal"),
    ("15p50s", 930, "Close bucket-wheel pass"),
    ("16p50s", 990, "Triple bucket-wheel cluster"),
    ("19p50s", 1170, "Elevated corridor entrance"),
    ("20p50s", 1230, "Causeway and flanking plants"),
    ("24p50s", 1470, "Distant engine pylon and snowy peaks"),
)
CLEARANCE_ANCHORS = (
    ("14p67s", 880, "Overhang and rotary pedestal"),
    ("14p87s", 892, "Overhang and rotary pedestal"),
)
DIAGNOSTIC_ANCHORS = (
    ("13p30s", 798, "Excavator and beacon mast"),
    ("22p00s", 1320, "Corridor and landmark silo"),
)

MARGIN = 16
GUTTER = 12
SHEET_HEADER = 68
TILE_HEADER = 34
PANEL_DIVIDER = 2
BACKGROUND = (17, 22, 29)
LABEL_BG = (31, 40, 51)


def source_index(project_index: int) -> int:
    return (project_index * SOURCE_FPS + PROJECT_FPS // 2) // PROJECT_FPS


def load_frame(path: Path, expected_mode: str) -> Image.Image:
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != FRAME_SIZE or image.mode != expected_mode:
            raise ValueError(
                f"Expected {FRAME_SIZE[0]}×{FRAME_SIZE[1]} {expected_mode} PNG for {path}, "
                f"found {image.size} {image.mode} {image.format}"
            )
        return image.copy()


def load_anchor(anchor: tuple[str, int, str], include_solid: bool) -> tuple[Image.Image, ...]:
    stamp, index, _ = anchor
    reference = load_frame(
        REFERENCE_DIR / f"ref_{stamp}_i{index:04d}_src{source_index(index):04d}.png", "RGB"
    )
    clay = load_frame(WORKBENCH_DIR / f"clay_{stamp}_i{index:04d}.png", "RGBA")
    if include_solid:
        solid = load_frame(WORKBENCH_DIR / f"solid_{stamp}_i{index:04d}.png", "RGB")
        return reference, clay, solid
    return reference, clay


def overlay(reference: Image.Image, clay: Image.Image) -> Image.Image:
    original_rgb = np.asarray(reference, dtype=np.float32)
    clay_rgba = np.asarray(clay, dtype=np.float32)
    clay_rgb = clay_rgba[..., :3]
    alpha = clay_rgba[..., 3] / 255.0
    luma = clay_rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    # Workbench lighting exposes internal hard edges; alpha adds the sky silhouette.
    luma_edges = np.hypot(*np.gradient(luma))
    silhouette = np.hypot(*np.gradient(alpha))
    edge = np.maximum(np.clip((luma_edges - 9.0) / 23.0, 0.0, 1.0) * alpha, silhouette)
    clay_weight = 0.40 * alpha[..., None]
    cyan_weight = 0.78 * np.clip(edge, 0.0, 1.0)[..., None]
    mixed = original_rgb * (1.0 - clay_weight) + clay_rgb * clay_weight
    cyan = np.array([46.0, 234.0, 255.0], dtype=np.float32)
    return Image.fromarray(np.rint(mixed * (1.0 - cyan_weight) + cyan * cyan_weight).astype(np.uint8))


def write_sheet(
    filename: str,
    title: str,
    legend: str,
    anchors: tuple[tuple[str, int, str], ...],
    panels: list[tuple[Image.Image, ...]],
    columns: int,
) -> None:
    frame_w, frame_h = FRAME_SIZE
    panel_count = len(panels[0])
    panel_stride = frame_h + PANEL_DIVIDER
    tile_h = TILE_HEADER + panel_count * panel_stride - PANEL_DIVIDER
    rows = (len(anchors) + columns - 1) // columns
    width = 2 * MARGIN + columns * frame_w + (columns - 1) * GUTTER
    height = SHEET_HEADER + rows * tile_h + (rows - 1) * GUTTER + MARGIN
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.load_default(size=24)
    label_font = ImageFont.load_default(size=17)
    meta_font = ImageFont.load_default(size=14)
    draw.text((MARGIN, 9), title, font=title_font, fill=(244, 248, 252))
    draw.text((MARGIN, 39), legend, font=label_font, fill=(170, 190, 207))

    for position, ((stamp, index, subject), tile_panels) in enumerate(zip(anchors, panels, strict=True)):
        row, col = divmod(position, columns)
        x = MARGIN + col * (frame_w + GUTTER)
        y = SHEET_HEADER + row * (tile_h + GUTTER)
        draw.rectangle((x, y, x + frame_w - 1, y + TILE_HEADER - 1), fill=LABEL_BG)
        draw.text((x + 10, y + 7), f"{stamp.replace('p', '.')}  {subject}", font=label_font, fill=(238, 245, 250))
        draw.text(
            (x + frame_w - 10, y + 16),
            f"Movie {source_index(index):04d}  /  Blender {index + 1:04d}",
            font=meta_font,
            fill=(164, 199, 218),
            anchor="rm",
        )
        for layer, panel in enumerate(tile_panels):
            sheet.paste(panel, (x, y + TILE_HEADER + layer * panel_stride))

    path = OUT_DIR / filename
    sheet.save(path)
    print(f"Wrote {path} ({width}x{height})")


def main() -> None:
    pairs = [load_anchor(anchor, include_solid=True) for anchor in ANCHORS]
    clearance = [load_anchor(anchor, include_solid=False) for anchor in CLEARANCE_ANCHORS]
    diagnostics = [load_anchor(anchor, include_solid=True) for anchor in DIAGNOSTIC_ANCHORS]
    write_sheet(
        "anchors_12frame_workbench_overlay.png",
        "Milestone C · Stage 2 v2 · 12-anchor overlay",
        "Original film with translucent Workbench clay and cyan contours",
        ANCHORS,
        [(overlay(reference, clay),) for reference, clay, _ in pairs],
        columns=3,
    )
    write_sheet(
        "anchors_12frame_top_bottom_compare.png",
        "Milestone C · Stage 2 v2 · 12-anchor comparison",
        "Original film above · Solid Workbench below",
        ANCHORS,
        [(reference, solid) for reference, _, solid in pairs],
        columns=3,
    )
    write_sheet(
        "clearance_14p67_14p87_overlay.png",
        "Milestone C · Stage 2 v2 · Overhang clearance",
        "Original film with translucent Workbench clay and cyan contours",
        CLEARANCE_ANCHORS,
        [(overlay(reference, clay),) for reference, clay in clearance],
        columns=2,
    )
    write_sheet(
        "diagnostic_13p30_22p00_compare.png",
        "Milestone C · Stage 2 v2 · Excavator and corridor",
        "Original film, solid Workbench and cyan overlay in descending order",
        DIAGNOSTIC_ANCHORS,
        [(reference, solid, overlay(reference, clay)) for reference, clay, solid in diagnostics],
        columns=2,
    )


if __name__ == "__main__":
    main()
