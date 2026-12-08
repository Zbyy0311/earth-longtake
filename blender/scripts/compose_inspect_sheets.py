"""
Assemble final labeled CN171 v3 inspection sheets:
  1. whitebox_4view.png           (Front / Side / Top / 3/4 Perspective)
  2. partcolor_and_wireframe.png  (Part-Color + Wireframe Topology side-by-side)
  3. side_3p60s_movie_overlay.png (3.60s Side Silhouette overlaid on Movie f0086 + annotated axle & height ratios)
  4. movie_camera_comparison.png  (0.00s / 0.88s / 1.76s / 3.60s original film and exact ANCHOR views)
  5. coupling_closeup_sheet.png   (Four OptiX close-ups and physical engagement measurements)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def get_font(size: int = 16):
    for p in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def build_grid(
    items: list[tuple[str, Path]],
    cols: int,
    tile_size: tuple[int, int],
    title: str,
    out_path: Path,
    subtitle: str = "",
) -> None:
    tw, th = tile_size
    rows = (len(items) + cols - 1) // cols
    top_h, hdr_h, pad = (58 if subtitle else 36), 26, 8
    canvas = Image.new("RGB", (cols * (tw + pad) + pad, top_h + rows * (th + hdr_h + pad) + pad), (12, 16, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, 8), title, fill=(240, 246, 252), font=get_font(17))
    if subtitle:
        draw.text((pad + 4, 31), subtitle, fill=(178, 209, 228), font=get_font(15))
    f_sub = get_font(13)
    for idx, (label, path) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = top_h + pad + r * (th + hdr_h + pad)
        draw.text((x0 + 6, y0 + 5), label, fill=(165, 225, 255), font=f_sub)
        with Image.open(path) as im:
            canvas.paste(im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (x0, y0 + hdr_h))
    canvas.save(out_path)
    print(f"[sheet] Saved {out_path}")


def extract_alpha_edges(rgba_arr: np.ndarray) -> np.ndarray:
    mask = rgba_arr[:, :, 3] > 128
    p = np.pad(mask, 1, mode="edge")
    eroded = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:] & p[1:-1, 1:-1]
    return mask & (~eroded)


def build_3p60s_overlay_sheet(data: dict, ref_dir: Path, out_path: Path) -> None:
    """Build 3-row 3.60s & Side-Elevation annotated proportion audit sheet."""
    m = data["metrics"]
    rv = data["raw_views"]

    ref_360 = Image.open(ref_dir / "ref_f0086_t3.58s.png").convert("RGB")
    ref_408 = Image.open(ref_dir / "ref_f0098_t4.08s.png").convert("RGB")
    truck_360_rgba = Image.open(rv["truck_3p60s_rgba"]).convert("RGBA").resize(ref_360.size, Image.Resampling.LANCZOS)
    side_ortho = Image.open(rv["whitebox"]["side"]).convert("RGB").resize((920, 517), Image.Resampling.LANCZOS)

    # f0086 and the silhouette use the same normalized raster coordinates.
    ref_np = np.asarray(ref_360, dtype=np.float32) / 255.0
    trk_np = np.asarray(truck_360_rgba, dtype=np.float32) / 255.0
    alpha = trk_np[:, :, 3:4]
    edges = extract_alpha_edges(np.asarray(truck_360_rgba, dtype=np.uint8))
    blended = ref_np * (1.0 - alpha * 0.42) + trk_np[:, :, :3] * (alpha * 0.42)
    blended[edges] = [0.10, 0.96, 1.0]
    ov_img = Image.fromarray(np.clip(blended * 255, 0, 255).astype(np.uint8))

    # Draw annotated dimension callouts directly on the crisp Orthographic Side view (920x517)!
    # In ortho_scale=28.5m centered at y_world=0.45, z_world=4.35, width=920px => scale = 920 / 28.5 = 32.2807 px/m!
    # Forward (-Y) is RIGHT (+u); Z is UP (-v)
    px_per_m = 920.0 / 28.5
    def world_yz_to_px(y_w: float, z_w: float) -> tuple[int, int]:
        u = 460.0 - (y_w - 0.45) * px_per_m
        v = 258.5 - (z_w - 4.35) * px_per_m
        return int(round(u)), int(round(v))

    sd = ImageDraw.Draw(side_ortho)
    f_ann = get_font(14)

    def dimension_label(text: str, x: float, y: int, color: tuple[int, int, int]) -> None:
        width = int(sd.textlength(text, font=f_ann)) + 14
        left = max(12, min(round(x - width / 2), side_ortho.width - width - 12))
        sd.rectangle((left, y, left + width, y + 22), fill=(16, 20, 28))
        sd.text((left + 7, y + 3), text, fill=color, font=f_ann)

    # 1. Annotate 1-2 Axle Clear Tire-Edge Gap (Axle 1 = -11.15, Axle 2 = -4.25, R = 1.33)
    x_a1_back, y_gnd = world_yz_to_px(-11.15 + 1.33, 0.0)
    x_a2_front, _ = world_yz_to_px(-4.25 - 1.33, 0.0)
    y_bar = y_gnd + 22
    sd.line([(x_a2_front, y_bar), (x_a1_back, y_bar)], fill=(255, 70, 70), width=4)
    sd.line([(x_a2_front, y_gnd - 8), (x_a2_front, y_bar + 6)], fill=(255, 70, 70), width=2)
    sd.line([(x_a1_back, y_gnd - 8), (x_a1_back, y_bar + 6)], fill=(255, 70, 70), width=2)
    dimension_label(
        f"1–2 clear gap  {m['axle_1_2_clear_gap_m']:.2f} m = {m['axle_1_2_gap_in_diameters']:.2f} × D  (1.50–1.70 × D)",
        (x_a2_front + x_a1_back) / 2, y_bar + 8, (255, 110, 110),
    )

    # 2. Annotate 3-4 Gooseneck Clear Gap (Axle 3 = -1.20, Axle 4 = +4.45)
    x_a3_back, _ = world_yz_to_px(-1.20 + 1.33, 0.0)
    x_a4_front, _ = world_yz_to_px(+4.45 - 1.33, 0.0)
    sd.line([(x_a4_front, y_bar), (x_a3_back, y_bar)], fill=(80, 235, 160), width=4)
    x_gap34 = (x_a4_front + x_a3_back) / 2
    sd.line([(x_gap34, y_bar), (x_gap34, y_bar + 36)], fill=(80, 235, 160), width=1)
    dimension_label(
        f"Gooseneck gap  {m['axle_3_4_gooseneck_clear_gap_m']:.2f} m ({m['axle_3_4_gap_in_diameters']:.2f} × D)",
        x_gap34, y_bar + 36, (110, 255, 180),
    )

    cab_height, canopy_height = m["cab_roof_height_m"], m["dump_canopy_height_m"]
    _, y_cab = world_yz_to_px(-8.0, cab_height)
    _, y_bed = world_yz_to_px(+2.0, canopy_height)
    x_cab_r, _ = world_yz_to_px(-12.8, cab_height)
    x_bed_l, _ = world_yz_to_px(+13.2, canopy_height)
    sd.line([(x_bed_l, y_bed), (x_cab_r + 12, y_bed)], fill=(255, 205, 65), width=2)
    sd.line([(470, y_cab), (x_cab_r + 12, y_cab)], fill=(70, 210, 255), width=2)
    sd.line([(x_cab_r + 8, y_bed), (x_cab_r + 8, y_cab)], fill=(255, 220, 90), width=3)
    lbl_h_x = min(x_cab_r - 360, 465)
    sd.rectangle([lbl_h_x, y_bed - 28, lbl_h_x + 442, y_bed - 6], fill=(16, 20, 28))
    sd.text(
        (lbl_h_x + 6, y_bed - 25),
        f"Canopy {canopy_height:.2f} m | Cab roof {cab_height:.2f} m | Ratio {m['cab_to_canopy_height_ratio']:.3f}",
        fill=(255, 220, 100),
        font=f_ann,
    )
    # Ground line Z=0
    sd.line([(20, y_gnd), (900, y_gnd)], fill=(200, 215, 230), width=1)

    # Compose clean 2-column sheet:
    # Top: f0086 silhouette overlay and the f0098 broadside reference.
    # Bottom full-width centered: Annotated Side Ortho Blueprint
    pad, hdr_h, top_h = 10, 26, 36
    W = 920 * 2 + pad * 3
    H = top_h + (360 + hdr_h) + pad + (517 + hdr_h) + pad * 2
    canvas = Image.new("RGB", (W, H), (12, 16, 22))
    cd = ImageDraw.Draw(canvas)
    cd.text(
        (pad + 4, 8),
        f"3.60s SIDE PROFILE & PROPORTION AUDIT | Wheel D={m['wheel_diameter_m']:.2f}m | 1-2 Gap={m['axle_1_2_gap_in_diameters']:.2f}x D | Cab/Canopy={m['cab_to_canopy_height_ratio']:.3f}",
        fill=(240, 246, 252),
        font=get_font(17),
    )
    f_sub = get_font(14)
    y1 = top_h + pad
    cd.text((pad + 4, y1), "3.60s ANCHOR SILHOUETTE OVER FILM f0086", fill=(130, 240, 255), font=f_sub)
    canvas.paste(ov_img, (pad, y1 + hdr_h))

    cd.text((pad * 2 + 920 + 4, y1), "ORIGINAL MOVIE FULL BROADSIDE REFERENCE (f0098 / t=4.083s)", fill=(255, 220, 140), font=f_sub)
    canvas.paste(ref_408, (pad * 2 + 920, y1 + hdr_h))

    y2 = y1 + hdr_h + 360 + pad
    x_side = (W - 920) // 2
    cd.text((x_side + 4, y2), "CN171 v3 SIDE ELEVATION  |  AXLE GAPS & ROOF HEIGHTS", fill=(165, 235, 200), font=f_sub)
    canvas.paste(side_ortho, (x_side, y2 + hdr_h))

    canvas.save(out_path)
    print(f"[sheet] Saved {out_path}")


def build_coupling_sheet(data: dict, out_dir: Path) -> None:
    coupling = data["coupling_audit"]
    stats = data["cycles_standalone_benchmark"]
    state = "PASS" if coupling["coupling_pass"] else "FAIL"

    def measurement(key):
        return f"{coupling[key]:.3f} m" if key in coupling else "unmeasured"

    summary = (
        f"Seat overlap {measurement('seating_overlap_m')}  |  "
        f"Vertical gap {measurement('seating_vertical_air_gap_m')}  |  "
        f"Spine overlap {measurement('gooseneck_trailer_spine_overlap_m')}  |  "
        f"Kingpin engaged {coupling.get('kingpin_engaged', 'unmeasured')}  |  "
        f"Lift anchored {coupling.get('lift_cylinders_anchored', 'unmeasured')}"
    )
    views = (
        ("side", "Side elevation · saddle, turntable and bolster seat"),
        ("34_front", "Front-right · pin lock, manifold and jumper lines"),
        ("34_rear", "Rear-right · knee splice and lift clevises"),
        ("top", "Top-right · twin-box girders and trunnion platform"),
    )
    items = []
    for key, label in views:
        shot = stats[f"coupling_{key}"]
        if shot["cutaway_sectioned_objects"]:
            label += "  |  Centerline section"
        elif shot["cutaway_hidden_objects"]:
            label += "  |  Inspection cutaway"
        items.append((label, Path(shot["preview_png"])))
    build_grid(
        items,
        cols=2,
        tile_size=(1024, 540),
        title=f"CN171 v3 COUPLING  |  {state}  |  CYCLES OPTIX 64 SPP",
        subtitle=summary,
        out_path=out_dir / "coupling_closeup_sheet.png",
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--ref-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out).resolve()
    ref_dir = Path(args.ref_dir).resolve()
    data = json.loads((out_dir / "asset_metrics.json").read_text(encoding="utf-8"))
    m = data["metrics"]
    d = m["dimensions_m"]
    rv = data["raw_views"]

    header_info = (
        f"{m['asset_name']} | {d['length_y']:.2f}m L x {d['width_x']:.2f}m W x {d['height_z']:.2f}m H | "
        f"D={m['wheel_diameter_m']:.2f}m | 1-2 Gap={m['axle_1_2_gap_in_diameters']:.2f}x D | "
        f"Z_min={data['topology_audit']['exact_lowest_vertex_z_m']:.4f}m | "
        f"Tris={m['unique_triangles']:,} uniq ({m['instanced_total_triangles']:,} inst)"
    )

    build_grid(
        [
            ("FRONT ORTHO (-Y -> +Y) | Cylindrical Crash Roller, Caged Lamps & +X Ladder", Path(rv["whitebox"]["front"])),
            ("RIGHT/CAMERA SIDE ORTHO (-X -> +X) | 1.59x Wheelbase Gap, Low Wedge Cab & Ribs", Path(rv["whitebox"]["side"])),
            ("TOP ORTHO (+Z -> -Z) | Exoskeleton, Radar/HVAC & Sculpted Ore Trough", Path(rv["whitebox"]["top"])),
            ("HERO FRONT-RIGHT 3/4 PERSPECTIVE | Cinema-Grade Whitebox Clay", Path(rv["whitebox"]["persp34"])),
        ],
        cols=2,
        tile_size=(960, 540),
        title=f"WHITEBOX 4-VIEW | {header_info}",
        out_path=out_dir / "whitebox_4view.png",
    )

    build_grid(
        [
            ("PART-COLOR: FRONT-RIGHT 3/4 (Blue=Cab, Cyan=Glass, Ochre=Bed, Slate=Chassis, Teal=Greebles)", Path(rv["part_color"]["persp34"])),
            ("WIREFRAME TOPOLOGY: FRONT-RIGHT 3/4", Path(rv["wireframe"]["persp34"])),
            ("PART-COLOR: SIDE ELEVATION (Elongated 1-2 Belly Bay, Coils & Gooseneck)", Path(rv["part_color"]["side"])),
            ("WIREFRAME TOPOLOGY: SIDE ELEVATION", Path(rv["wireframe"]["side"])),
            ("PART-COLOR: REAR-LEFT 3/4 (Ducktail Chute, Rear Ladder & +X Front Ladder)", Path(rv["part_color"]["rear34"])),
            ("WIREFRAME TOPOLOGY: REAR-LEFT 3/4", Path(rv["wireframe"]["rear34"])),
        ],
        cols=2,
        tile_size=(1280, 720),
        title=f"CN171 v3 PART COLOR & WIREFRAME | Degenerate faces {data['topology_audit']['degenerate_faces']} | Unique triangles {m['unique_triangles']:,}",
        out_path=out_dir / "partcolor_and_wireframe.png",
    )

    build_3p60s_overlay_sheet(data, ref_dir, out_dir / "side_3p60s_movie_overlay.png")
    build_coupling_sheet(data, out_dir)

    cam_pairs = [
        ("0.00s", "0.00s", "ref_f0000_t0.00s.png"),
        ("0.88s", "0.88s", "ref_f0021_t0.88s.png"),
        ("1.76s", "1.75s", "ref_f0042_t1.75s.png"),
        ("3.60s", "3.58s", "ref_f0086_t3.58s.png"),
    ]
    items = []
    for label, film_time, ref_name in cam_pairs:
        items.append((f"ORIGINAL FILM  {film_time}  |  920 × 360", ref_dir / ref_name))
        caption = f"CN171 v3  {label}  |  Exact ANCHOR camera"
        if label == "0.00s" and data["ladder_clearance_audit"]["frame_0p00s_anchor"]["ray_visible_ladder_samples"] == 0:
            caption += "  |  Phase-1 cam clips +X tire (u=1.06); see Cycles 0.00s"
        items.append((caption, Path(rv["movie_cam_sim"][label])))
    build_grid(
        items,
        cols=2,
        tile_size=(920, 360),
        title=f"4-CAMERA MOVIE COMPARISON | {header_info}",
        out_path=out_dir / "movie_camera_comparison.png",
    )


if __name__ == "__main__":
    main()
