"""Generate the Zone 2A (6.50-11.00s) Original Film Elevation Tier & Slope Analysis Figure
and save the exact multi-frame parallax residual report JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "output/blender/milestone-c-zone2a"
REF_DIR = OUT / "ref_anchors"

W, H = 920, 360
ASPECT = W / H
SENSOR_W = 36.0

MAIN7 = [
    ("6p50s", 390, 156, "Main flat haul bench + upper-left quarry wall + right foreground heavy gantry"),
    ("7p50s", 450, 180, "Transition over foreground slag edge + inclined truss ramp + snow dust"),
    ("8p50s", 510, 204, "Foreground dark slag dike rising bottom-left + open flat road bench right + upper snow slope"),
    ("9p08s", 545, 218, "Diagonal dark slag berm + flat multi-lane work bench behind + chevron / \\ conveyors + closed upper slope"),
    ("9p25s", 555, 222, "Chevron / \\ conveyors + slag berm + horizontal trucks on bench + continuous terraced upper-left slope"),
    ("10p20s", 612, 245, "Descending over heavy transfer/crusher rig + sloped slag apron transitioning toward pit floor"),
    ("11p00s", 660, 264, "Open snowy pit floor + foreground diagonal dark slag band + upper-right heavy machine + soft rising snow rim"),
]


def load_cameras():
    tl = json.loads((REPO / "output/bridge/v2-full-cam-r7/layout_timeline.json").read_text(encoding="utf-8"))
    v3 = json.loads((REPO / "output/blender/milestone-c-stage1-layout-v3/calibrated_camera_v3_0_to_6s.json").read_text(encoding="utf-8"))
    return {i: (v3["frames"][i] if i < 360 else tl["frames"][i]["cameras"]["haul"]) for i in range(720)}


def q_to_basis(q):
    w, x, y, z = q
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    return rot[:, 0], rot[:, 1], -rot[:, 2]


def cam_ray(cam, u, v):
    loc = np.array(cam["location"], dtype=np.float64)
    right, up, fwd = q_to_basis(cam["quaternion_wxyz"])
    focal = cam["lens"] / SENSOR_W
    cx = 0.5 - cam["shift_x"]
    cy = 0.5 + cam["shift_y"] * ASPECT
    ex = (u - cx) / focal
    ey = -(v - cy) / (focal * ASPECT)
    d = fwd + ex * right + ey * up
    d /= np.linalg.norm(d)
    return loc, d


def project(cam, pt):
    loc = np.array(cam["location"], dtype=np.float64)
    right, up, fwd = q_to_basis(cam["quaternion_wxyz"])
    rel = np.asarray(pt, dtype=np.float64) - loc
    ez = rel.dot(fwd)
    if ez <= 1e-4:
        return None
    ex = rel.dot(right)
    ey = rel.dot(up)
    focal = cam["lens"] / SENSOR_W
    cx = 0.5 - cam["shift_x"]
    cy = 0.5 + cam["shift_y"] * ASPECT
    return cx + (ex / ez) * focal, cy - (ey / ez) * focal * ASPECT, ez


def triangulate(obs):
    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    for o, d in obs:
        p = np.eye(3) - np.outer(d, d)
        a_mat += p
        b_vec += p @ o
    return np.linalg.solve(a_mat, b_vec)


# Per-frame annotated elevation-tier polygons in normalized (u, v) coordinates
# directly traced from the 7 original film HD reference frames:
#   "high_slope": Upper-left & far continuous rising pit slope (Z ~ 55 -> 165m, sky-closing)
#   "flat_bench": Mid-ground low flat haul road & multi-lane work bench / pit floor (Z ~ 42-45m)
#   "fg_slag":    Foreground elevated dark slag berm / dike / rocky slope band (Z ~ 48-64m)
#   "structures": Key silhouette guides [(p0, p1, label), ...]
#   "arrows":     Slope-up direction arrows [(u0, v0, u1, v1, text), ...]
TIER_ANNOTATIONS = {
    "6p50s": {
        "high_slope": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.30), (0.65, 0.30), (0.35, 0.34), (0.0, 0.42)],
        "flat_bench": [(0.0, 0.42), (0.35, 0.34), (0.65, 0.30), (1.0, 0.30), (1.0, 1.0), (0.0, 1.0)],
        "fg_slag": [],
        "structures": [
            ((0.00, 0.96), (0.22, 0.00), "Stay L1"),
            ((0.18, 1.00), (0.38, 0.00), "Stay L2"),
            ((0.44, 1.00), (0.61, 0.00), "Stay C"),
            ((0.60, 0.00), (0.92, 1.00), "FG Heavy Gantry R"),
        ],
        "arrows": [
            (0.20, 0.30, 0.14, 0.08, "Pit wall UP"),
            (0.75, 0.24, 0.72, 0.06, "Back slope UP"),
            (0.35, 0.68, 0.58, 0.56, "Flat road Z=45m"),
        ],
    },
    "7p50s": {
        "high_slope": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.34), (0.55, 0.36), (0.25, 0.44), (0.0, 0.48)],
        "flat_bench": [(0.0, 0.48), (0.25, 0.44), (0.55, 0.36), (1.0, 0.34), (1.0, 0.78), (0.45, 0.76), (0.0, 0.80)],
        "fg_slag": [(0.0, 0.80), (0.45, 0.76), (1.0, 0.78), (1.0, 1.0), (0.0, 1.0)],
        "structures": [
            ((0.50, 0.52), (0.69, 1.00), "FG Ramp Truss"),
            ((0.75, 0.00), (1.00, 0.55), "Upper-R Boom"),
            ((0.35, 0.58), (0.38, 0.00), "Lattice Mast"),
        ],
        "arrows": [
            (0.15, 0.36, 0.08, 0.10, "Left pit wall UP"),
            (0.80, 0.25, 0.82, 0.07, "Far wall UP"),
            (0.20, 0.92, 0.25, 0.78, "FG berm crest"),
        ],
    },
    "8p50s": {
        "high_slope": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.42), (0.65, 0.44), (0.32, 0.42), (0.0, 0.38)],
        "flat_bench": [(0.0, 0.38), (0.32, 0.42), (0.65, 0.44), (1.0, 0.42), (1.0, 1.0), (0.72, 1.0), (0.52, 0.72), (0.35, 0.62), (0.0, 0.58)],
        "fg_slag": [(0.0, 0.58), (0.35, 0.62), (0.52, 0.72), (0.72, 1.0), (0.0, 1.0)],
        "structures": [
            ((0.00, 0.34), (0.49, 0.54), "Left Horiz Boom"),
        ],
        "arrows": [
            (0.18, 0.28, 0.10, 0.08, "Upper-L slope UP"),
            (0.75, 0.72, 0.92, 0.70, "Open flat bench Z=45m"),
            (0.28, 0.90, 0.22, 0.64, "Dark slag dike (+12-16m)"),
        ],
    },
    "9p08s": {
        "high_slope": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.44), (0.68, 0.46), (0.36, 0.44), (0.0, 0.40)],
        "flat_bench": [(0.0, 0.40), (0.36, 0.44), (0.68, 0.46), (1.0, 0.44), (1.0, 0.80), (0.80, 0.74), (0.58, 0.66), (0.38, 0.56), (0.18, 0.62), (0.0, 0.64)],
        "fg_slag": [(0.0, 0.64), (0.18, 0.62), (0.38, 0.56), (0.58, 0.66), (0.80, 0.74), (1.0, 0.80), (1.0, 1.0), (0.0, 1.0)],
        "structures": [
            ((0.17, 1.00), (0.415, 0.370), "Left / Hooded Conveyor"),
            ((0.715, 0.165), (0.98, 0.78), "Right \\ Hooded Conveyor"),
            ((0.00, 0.37), (0.46, 0.52), "Rear Horiz Boom"),
        ],
        "arrows": [
            (0.15, 0.32, 0.08, 0.08, "Terraced snow slope UP"),
            (0.55, 0.56, 0.76, 0.56, "Flat work bench + trucks"),
            (0.32, 0.88, 0.38, 0.62, "Long diagonal slag dike"),
        ],
    },
    "9p25s": {
        "high_slope": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.44), (0.66, 0.45), (0.35, 0.43), (0.0, 0.40)],
        "flat_bench": [(0.0, 0.40), (0.35, 0.43), (0.66, 0.45), (1.0, 0.44), (1.0, 0.82), (0.76, 0.74), (0.54, 0.66), (0.35, 0.58), (0.15, 0.64), (0.0, 0.66)],
        "fg_slag": [(0.0, 0.66), (0.15, 0.64), (0.35, 0.58), (0.54, 0.66), (0.76, 0.74), (1.0, 0.82), (1.0, 1.0), (0.0, 1.0)],
        "structures": [
            ((0.145, 1.00), (0.402, 0.390), "Left / Hooded Conveyor"),
            ((0.635, 0.155), (0.835, 1.00), "Right \\ Hooded Conveyor"),
        ],
        "arrows": [
            (0.15, 0.32, 0.08, 0.08, "Terraced snow slope UP"),
            (0.52, 0.56, 0.72, 0.56, "Flat bench + trucks"),
            (0.30, 0.90, 0.36, 0.64, "Long diagonal slag dike"),
        ],
    },
    "10p20s": {
        "high_slope": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.36), (0.65, 0.35), (0.30, 0.36), (0.0, 0.38)],
        "flat_bench": [(0.0, 0.38), (0.30, 0.36), (0.65, 0.35), (1.0, 0.36), (1.0, 0.76), (0.55, 0.74), (0.0, 0.70)],
        "fg_slag": [(0.0, 0.70), (0.55, 0.74), (1.0, 0.76), (1.0, 1.0), (0.0, 1.0)],
        "structures": [
            ((0.55, 0.10), (1.00, 0.88), "FG Snow-Topped Boom"),
            ((0.00, 0.42), (0.48, 0.52), "Left Truss Arm"),
        ],
        "arrows": [
            (0.15, 0.28, 0.10, 0.08, "Pit rim UP"),
            (0.25, 0.85, 0.65, 0.88, "Descending to pit floor"),
        ],
    },
    "11p00s": {
        "high_slope": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.42), (0.75, 0.44), (0.45, 0.42), (0.0, 0.44)],
        "flat_bench": [(0.0, 0.44), (0.45, 0.42), (0.75, 0.44), (1.0, 0.42), (1.0, 1.0), (0.30, 1.0), (0.46, 0.76), (0.48, 0.62), (0.0, 0.64)],
        "fg_slag": [(0.0, 0.64), (0.48, 0.62), (0.46, 0.76), (0.30, 1.0), (0.0, 1.0)],
        "structures": [
            ((0.55, 0.02), (0.56, 0.62), "Heavy Machine Mast"),
            ((0.60, 0.22), (0.74, 0.62), "Heavy Machine Twin Body"),
            ((0.02, 0.36), (0.52, 0.46), "Left Truss Boom"),
        ],
        "arrows": [
            (0.18, 0.32, 0.10, 0.08, "Soft rising snow ridge UP"),
            (0.82, 0.30, 0.88, 0.08, "Far snow rim UP"),
            (0.65, 0.78, 0.88, 0.88, "Open snow pit floor Z=42m"),
            (0.18, 0.88, 0.28, 0.68, "FG diagonal slag band"),
        ],
    },
}


def px(pt):
    return (int(round(pt[0] * W)), int(round(pt[1] * H)))


def draw_arrow(draw: ImageDraw.ImageDraw, p0, p1, color, width=3):
    x0, y0 = p0
    x1, y1 = p1
    draw.line((x0, y0, x1, y1), fill=color, width=width)
    ang = math.atan2(y1 - y0, x1 - x0)
    hl = 11
    for da in (-0.45, 0.45):
        hx = x1 - hl * math.cos(ang + da)
        hy = y1 - hl * math.sin(ang + da)
        draw.line((x1, y1, int(hx), int(hy)), fill=color, width=width)


def build_pseudo_elevation_panel(stamp: str) -> Image.Image:
    """Render a clean color-coded relative elevation/depth map directly from the annotated terrain tiers."""
    ann = TIER_ANNOTATIONS[stamp]
    # Build smooth elevation grid (0=low pit floor/bench, 0.5=foreground slag dike, 1.0=high rising rim)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / W
    v = yy / H

    # Rasterize tier masks using PIL
    def poly_mask(poly):
        m = Image.new("L", (W, H), 0)
        if len(poly) >= 3:
            ImageDraw.Draw(m).polygon([px(p) for p in poly], fill=255)
        return np.asarray(m, dtype=np.float32) / 255.0

    m_high = poly_mask(ann["high_slope"])
    m_bench = poly_mask(ann["flat_bench"])
    m_slag = poly_mask(ann["fg_slag"])

    # Compute continuous relative height in metres (Z_world: 40m to 160m)
    # Bench is 45m (42m at 11.00s); high_slope climbs smoothly upward from bench edge to top of frame;
    # fg_slag rises +10..18m in foreground above bench.
    base_z = 42.0 if stamp in ("10p20s", "11p00s") else 45.0
    z_map = np.full((H, W), base_z, dtype=np.float32)

    # Smooth distance upward inside high_slope
    slope_rise = np.clip((0.46 - v) / 0.46, 0.0, 1.0) ** 1.15
    left_boost = 1.0 + 0.25 * (1.0 - u)
    z_high = base_z + 105.0 * slope_rise * left_boost
    z_map = z_map * (1.0 - m_high) + z_high * m_high

    # Slag dike elevation (peaks near its upper-mid crest, +12..18m above bench)
    slag_h = 8.0 if stamp == "11p00s" else 16.0
    slag_profile = np.clip((v - 0.54) / 0.30, 0.0, 1.0) * (1.0 - 0.35 * np.clip((v - 0.80) / 0.20, 0.0, 1.0))
    z_slag = base_z + slag_h * (0.45 + 0.55 * slag_profile)
    z_map = z_map * (1.0 - m_slag) + z_slag * m_slag

    # Slight smooth blur for natural contour lines
    from PIL import ImageFilter
    z_norm = np.clip((z_map - 40.0) / 120.0, 0.0, 1.0)
    z_img = Image.fromarray((z_norm * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6))
    zn = np.asarray(z_img, dtype=np.float32) / 255.0
    z_smooth = 40.0 + zn * 120.0

    # Color palette:
    # Low flat bench (40-46m): cool deep cyan-blue
    # FG slag dike (48-65m): warm amber/orange-red (clearly distinguished by mask!)
    # High rising pit wall (48-160m): emerald -> yellow-green -> pale snow-white
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    # Base bench color
    rgb[..., 0] = 28.0 + 20.0 * (1.0 - v)
    rgb[..., 1] = 110.0 + 55.0 * (1.0 - v)
    rgb[..., 2] = 175.0 + 45.0 * (1.0 - v)

    # High slope gradient (teal-green -> bright yellow-green -> pale white at top)
    t = np.clip((z_smooth - base_z) / 110.0, 0.0, 1.0)
    hs_r = 45.0 + 195.0 * (t ** 0.85)
    hs_g = 155.0 + 92.0 * (t ** 0.7)
    hs_b = 95.0 + 125.0 * (t ** 1.4)
    rgb = rgb * (1.0 - m_high[..., None]) + np.stack([hs_r, hs_g, hs_b], axis=-1) * m_high[..., None]

    # Slag dike warm orange-red
    ts = np.clip((z_smooth - base_z) / 20.0, 0.0, 1.0)
    sg_r = 205.0 + 45.0 * ts
    sg_g = 82.0 + 72.0 * ts
    sg_b = 35.0 + 25.0 * ts
    rgb = rgb * (1.0 - m_slag[..., None]) + np.stack([sg_r, sg_g, sg_b], axis=-1) * m_slag[..., None]

    # Add elevation contour lines every 10m
    contour = np.abs(((z_smooth - 40.0) % 10.0) - 5.0) > 4.55
    rgb[contour] = rgb[contour] * 0.45 + 20.0

    panel = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(panel)
    sfont = ImageFont.load_default(size=12)
    # Draw structure guide lines
    for p0, p1, lbl in ann["structures"]:
        a, b = px(p0), px(p1)
        draw.line((a, b), fill=(255, 60, 220), width=4)
        mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
        draw.rectangle((mx - 4, my - 10, mx + len(lbl) * 7 + 4, my + 8), fill=(20, 12, 26))
        draw.text((mx, my - 8), lbl, font=sfont, fill=(255, 190, 250))

    # Draw tier Z labels
    draw.rectangle((8, H - 24, 340, H - 4), fill=(15, 20, 28))
    draw.text((14, H - 21), f"Estimated Z-tiers: Bench {base_z:.0f}m | Slag +{slag_h:.0f}m | Rim 55-155m", font=sfont, fill=(230, 240, 250))
    return panel


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cams = load_cameras()

    # 1. Build the 7-row Original Film Elevation Tier & Slope Analysis Figure
    margin, gutter, hdr_h, tile_h = 16, 12, 86, 30
    total_w = 2 * margin + 2 * W + gutter
    total_h = hdr_h + len(MAIN7) * (tile_h + H + gutter) + margin
    sheet = Image.new("RGB", (total_w, total_h), (15, 19, 25))
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.load_default(size=24)
    sub_font = ImageFont.load_default(size=15)
    lbl_font = ImageFont.load_default(size=15)
    sfont = ImageFont.load_default(size=12)

    draw.text((margin, 10), "Zone 2A (6.50-11.00s) Original Film Elevation Tier, Slope & Structure Deconstruction", font=title_font, fill=(244, 248, 252))
    draw.text((margin, 42), "No local MiDaS/DepthAnything weights installed -> Explicit 7-frame Elevation-Tier Masks + Slope Vectors + Relative Z Contours", font=sub_font, fill=(175, 196, 214))
    draw.text((margin, 63), "Legend:  [ORANGE] FG Elevated Slag Berm   [CYAN] Mid Low Flat Haul Bench / Pit Floor   [GREEN->WHITE] Upper-L & Far Rising Pit Slope   [MAGENTA] Key Structures", font=sfont, fill=(230, 222, 160))

    for row, (stamp, idx, src, desc) in enumerate(MAIN7):
        y0 = hdr_h + row * (tile_h + H + gutter)
        ref_path = REF_DIR / f"ref_{stamp}_i{idx:04d}_src{src:04d}.png"
        ref = Image.open(ref_path).convert("RGBA")
        ann = TIER_ANNOTATIONS[stamp]

        # Left panel: Original film + translucent elevation tier masks + slope arrows
        overlay_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay_layer)
        if ann["high_slope"]:
            od.polygon([px(p) for p in ann["high_slope"]], fill=(65, 215, 120, 62), outline=(110, 255, 155, 220))
        if ann["flat_bench"]:
            od.polygon([px(p) for p in ann["flat_bench"]], fill=(40, 175, 245, 52), outline=(80, 220, 255, 210))
        if ann["fg_slag"]:
            od.polygon([px(p) for p in ann["fg_slag"]], fill=(255, 105, 35, 72), outline=(255, 150, 60, 235))
        comp = Image.alpha_composite(ref, overlay_layer).convert("RGB")
        cd = ImageDraw.Draw(comp)
        for p0, p1, lbl in ann["structures"]:
            cd.line((px(p0), px(p1)), fill=(255, 70, 230), width=3)
        for u0, v0, u1, v1, text in ann["arrows"]:
            a, b = px((u0, v0)), px((u1, v1))
            draw_arrow(cd, a, b, (255, 245, 90), width=3)
            cd.rectangle((b[0] - 2, b[1] - 14, b[0] + len(text) * 7 + 4, b[1] + 2), fill=(18, 22, 30))
            cd.text((b[0] + 1, b[1] - 13), text, font=sfont, fill=(255, 248, 130))

        # Right panel: synthesized relative elevation & contour map
        elev_panel = build_pseudo_elevation_panel(stamp)

        # Row header bars
        cam = cams[idx]
        c_loc = cam["location"]
        for col, title_text in enumerate([
            f"{stamp.replace('p', '.')} (i={idx}, src={src}) | {desc}",
            f"Relative Elevation & Structure Guide | Frozen Cam=({c_loc[0]:.1f}, {c_loc[1]:.1f}, Z={c_loc[2]:.1f}m)",
        ]):
            x0 = margin + col * (W + gutter)
            draw.rectangle((x0, y0, x0 + W - 1, y0 + tile_h - 1), fill=(30, 39, 50))
            draw.text((x0 + 10, y0 + 7), title_text, font=lbl_font, fill=(236, 244, 250))

        sheet.paste(comp, (margin, y0 + tile_h))
        sheet.paste(elev_panel, (margin + W + gutter, y0 + tile_h))

    fig_path = OUT / "zone2a_elevation_slope_analysis.png"
    sheet.save(fig_path)
    print(f"Saved {fig_path} ({total_w}x{total_h})")

    # 2. Save formal multi-frame parallax residual report JSON
    foe_rows = []
    for idx in (510, 525, 535, 545, 555, 565):
        c0 = np.array(cams[idx - 1]["location"])
        c1 = np.array(cams[idx + 1]["location"])
        vel = (c1 - c0) * 30.0
        foe = project(cams[idx], np.array(cams[idx]["location"]) - vel)
        foe_rows.append({
            "project_i": idx,
            "t_sec": round(idx / 60.0, 3),
            "cam_speed_mps": round(float(np.linalg.norm(vel)), 2),
            "cam_vel_xyz_mps": [round(float(v), 2) for v in vel],
            "frozen_foe_uv": [round(float(foe[0]), 4), round(float(foe[1]), 4)],
        })

    tracks = {
        "LeftChevron_Apex_8p75_to_9p42s": [
            (525, 0.370, 0.250), (535, 0.405, 0.335), (545, 0.415, 0.370),
            (555, 0.402, 0.390), (565, 0.390, 0.405),
        ],
        "RightChevron_Apex_8p92_to_9p42s": [
            (535, 0.840, 0.055), (545, 0.715, 0.165), (555, 0.635, 0.155), (565, 0.585, 0.190),
        ],
        "MidRightBench_Truck_8p92_to_9p42s": [
            (535, 0.820, 0.660), (545, 0.690, 0.590), (555, 0.620, 0.560), (565, 0.570, 0.540),
        ],
    }

    tri_report = {}
    for name, pts in tracks.items():
        rays = [cam_ray(cams[i], u, v) for i, u, v in pts]
        p3d = triangulate(rays)
        per_frame = []
        max_err = 0.0
        behind = False
        for i, u, v in pts:
            pr = project(cams[i], p3d)
            if pr is None:
                behind = True
                per_frame.append({"t_sec": round(i / 60.0, 3), "obs_uv": [u, v], "status": "BEHIND_CAMERA"})
            else:
                du = (pr[0] - u) * W
                dv = (pr[1] - v) * H
                err = math.hypot(du, dv)
                max_err = max(max_err, err)
                per_frame.append({
                    "t_sec": round(i / 60.0, 3), "obs_uv": [u, v],
                    "proj_uv": [round(float(pr[0]), 4), round(float(pr[1]), 4)],
                    "err_px": round(err, 2), "du_px": round(du, 2), "dv_px": round(dv, 2),
                })

        # Best constrained positive-depth point along the 9.08s ray (depth 20..300m)
        o545, d545 = cam_ray(cams[545], pts[2][1] if len(pts) >= 5 else pts[1][1], pts[2][2] if len(pts) >= 5 else pts[1][2])
        best_max, best_depth, best_pt = 1e9, 0.0, None
        for depth in np.linspace(20.0, 300.0, 281):
            cand = o545 + depth * d545
            errs = []
            for i, u, v in pts:
                pr = project(cams[i], cand)
                errs.append(999.0 if pr is None else math.hypot((pr[0] - u) * W, (pr[1] - v) * H))
            if max(errs) < best_max:
                best_max, best_depth, best_pt = max(errs), float(depth), cand

        tri_report[name] = {
            "unconstrained_3d": [round(float(x), 2) for x in p3d],
            "unconstrained_behind_camera": behind,
            "unconstrained_max_err_px": None if behind else round(max_err, 2),
            "best_positive_depth_9p08s_ray_m": round(best_depth, 1),
            "best_positive_depth_3d": [round(float(x), 2) for x in best_pt],
            "best_positive_depth_max_err_px": round(best_max, 2),
            "exceeds_60px_redline": bool(behind or best_max > 60.0 or max_err > 60.0),
            "per_frame": per_frame,
        }

    report = {
        "zone": "Zone 2A (6.00-11.50s)",
        "raster": [W, H],
        "redline_threshold_px": 60.0,
        "frozen_camera_foe_8p50_to_9p42s": foe_rows,
        "observed_film_foe_uv_approx": [0.46, 0.47],
        "root_cause": (
            "Under the frozen 6.00-11.50s bridge camera, pitch is -23.1 deg while pullback ascent is only +5.1 deg "
            "(vz=+5.5 m/s at speed 62.1 m/s). Thus the frozen pullback FOE sits at v=-0.018 (above top frame border), "
            "forcing ALL stationary 3D features in the frame to drift UPWARD (decreasing v). In the original film, "
            "upper-half features (Left & Right chevron apexes) drift DOWNWARD toward v~0.47 while lower-half features "
            "(bench trucks) drift UPWARD toward v~0.47, proving the original camera pulls back nearly along its "
            "optical axis (higher ascent slope or shallower pitch). This creates >60 px multi-frame residuals across 8.75-9.42s."
        ),
        "landmarks": tri_report,
        "exceeds_60px_redline": any(v["exceeds_60px_redline"] for v in tri_report.values()),
        "camera_modified_in_this_round": False,
    }
    json_path = OUT / "zone2a_parallax_residual_audit.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {json_path}")
    for k, v in tri_report.items():
        print(f"  {k}: behind={v['unconstrained_behind_camera']} unconstr_max={v['unconstrained_max_err_px']}px best_pos_max={v['best_positive_depth_max_err_px']}px (>60px={v['exceeds_60px_redline']})")


if __name__ == "__main__":
    main()
