"""Compose Milestone D deliverables:
  1. milestone_d_6anchors_cycles_compare.png (6 core anchors, Top=Original Film, Bottom=Cycles OptiX 64spp)
  2. milestone_d_9p08s_layered_breakdown.png (9.08s Original -> Clay -> Raw PBR -> Final Volume/Glare)
"""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "output/blender/milestone-d-lookdev-0_to_10s"
REF_DIR = OUT_DIR / "ref_anchors"
REN_DIR = OUT_DIR / "renders"
AUDIT_JSON = OUT_DIR / "milestone_d_audit_report.json"

CORE = [
    ("0p00s", 0, 1, 0),
    ("0p88s", 53, 54, 21),
    ("3p60s", 216, 217, 86),
    ("4p73s", 284, 285, 114),
    ("6p50s", 390, 391, 156),
    ("9p08s", 545, 546, 218),
]


def load_font(size: int):
    for p in (
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    by_anchor = {r["anchor"]: r for r in audit["anchor_renders"]}
    perf = audit["performance_summary"]
    safe = audit["safety_audits"]
    stats = audit["scene_stats"]

    f_title = load_font(22)
    f_sub = load_font(16)
    f_tag = load_font(14)

    # ------------------------------------------------------------------
    # Sheet 1: 6 Core Anchors (2 columns x 3 rows of Top=Orig / Bottom=Cycles pairs)
    # ------------------------------------------------------------------
    pw, ph = 820, 320
    pad = 18
    header_h = 64
    pair_hdr = 28
    pair_h = pair_hdr + ph * 2 + 6
    canvas_w = pad * 3 + pw * 2
    canvas_h = header_h + pad * 4 + pair_h * 3
    sheet = Image.new("RGB", (canvas_w, canvas_h), (12, 16, 23))
    draw = ImageDraw.Draw(sheet)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(18, 25, 36))
    draw.text(
        (pad, 10),
        "Milestone D (0.00-10.00s) Cycles OptiX 64spp + OIDN Lookdev Pilot  |  Top: Original Film  /  Bottom: Blender Cycles",
        fill=(242, 248, 255), font=f_title,
    )
    draw.text(
        (pad, 38),
        f"Mean Render: {perf['mean_anchor_render_sec']:.2f}s/frame  |  RTX 4060 Ti Peak VRAM: {perf['peak_vram_gib']:.2f} GiB (<=6.0 GiB)  |  "
        f"CN171 Instances: {stats['cn171_truck_instances']} (44 unique meshes)  |  GN Slag Rocks: ~{stats['est_gn_slag_rock_instances']:,}  |  "
        f"Wheel Err: {safe['wheel_contact_max_err_m']:.5f}m  |  BVH Clips: {safe['bvhtree_clip_count']}",
        fill=(148, 210, 255), font=f_sub,
    )

    for idx, (lbl, proj_i, bf, src) in enumerate(CORE):
        col = idx % 2
        row = idx // 2
        x0 = pad + col * (pw + pad)
        y0 = header_h + pad + row * (pair_h + pad)

        rinfo = by_anchor[lbl]
        ref_im = Image.open(REF_DIR / f"ref_{lbl}_i{proj_i:04d}_src{src:04d}.png").convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        ren_im = Image.open(REN_DIR / f"cycles_{lbl}_i{proj_i:04d}_f{bf:04d}.png").convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)

        draw.rectangle([x0, y0, x0 + pw, y0 + pair_hdr], fill=(24, 34, 48))
        draw.text(
            (x0 + 10, y0 + 5),
            f"Anchor {lbl.replace('p', '.')}  (i={proj_i}, f={bf}, src={src})   |   Cycles OptiX 64spp: {rinfo['wall_sec']:.2f}s  |  Peak VRAM: {rinfo['vram_peak_gib']:.2f} GiB",
            fill=(255, 232, 145), font=f_tag,
        )
        sheet.paste(ref_im, (x0, y0 + pair_hdr))
        sheet.paste(ren_im, (x0, y0 + pair_hdr + ph + 4))

        # Subtle badge tags
        draw.rectangle([x0 + 6, y0 + pair_hdr + 6, x0 + 135, y0 + pair_hdr + 26], fill=(10, 14, 20))
        draw.text((x0 + 12, y0 + pair_hdr + 8), "ORIGINAL FILM", fill=(210, 225, 240), font=f_tag)
        draw.rectangle([x0 + 6, y0 + pair_hdr + ph + 10, x0 + 215, y0 + pair_hdr + ph + 30], fill=(10, 14, 20))
        draw.text((x0 + 12, y0 + pair_hdr + ph + 12), "CYCLES OPTIX 64SPP + OIDN", fill=(110, 240, 185), font=f_tag)

    out1 = OUT_DIR / "milestone_d_6anchors_cycles_compare.png"
    sheet.save(out1)
    print(f"[compose] Saved {out1}", flush=True)

    # ------------------------------------------------------------------
    # Sheet 2: 9.08s 3-Stage Layered Breakdown (2x2: Original | Clay | Raw PBR | Final Volume/Glare)
    # ------------------------------------------------------------------
    bw, bh = 880, 344
    b_hdr = 60
    card_hdr = 30
    b_w = pad * 3 + bw * 2
    b_h = b_hdr + pad * 3 + (card_hdr + bh) * 2
    b_sheet = Image.new("RGB", (b_w, b_h), (12, 16, 23))
    b_draw = ImageDraw.Draw(b_sheet)

    b_draw.rectangle([0, 0, b_w, b_hdr], fill=(18, 25, 36))
    b_draw.text(
        (pad, 10),
        "Milestone D Anchor 9.08s (i=545, f=546)  —  Layered Lookdev Breakdown (Original -> Clay -> Raw PBR -> Final Volume/Glare)",
        fill=(242, 248, 255), font=f_title,
    )
    b_draw.text(
        (pad, 37),
        f"True Point-Cloud Terrain + ~{stats['est_gn_slag_rock_instances']:,} GN GPU-Instanced Basalt Slag Rocks + Hero Chevron Conveyors + {stats['bg_mining_tower_instances']} Bg Towers",
        fill=(148, 210, 255), font=f_sub,
    )

    bd = audit["breakdown_9p08s"]
    cards = [
        ("0. Original Film Reference (9.08s, src=218)", REF_DIR / "ref_9p08s_i0545_src0218.png", (215, 228, 242)),
        (f"1. Clay Whitebox Geometry ({bd['stage1_clay']['wall_sec']:.2f}s) — ~{stats['est_gn_slag_rock_instances']//1000}k Slag Rocks + Hero Trusses", Path(bd["stage1_clay"]["output_png"]), (255, 230, 145)),
        (f"2. Raw PBR Materials ({bd['stage2_raw_pbr']['wall_sec']:.2f}s) — Snow/Ice Ruts + Dark Basalt + Steel", Path(bd["stage2_raw_pbr"]["output_png"]), (130, 215, 255)),
        (f"3. Final Volumetric Snow-Fog + Glare + Cold Grade ({bd['stage3_final_lookdev']['wall_sec']:.2f}s)", Path(bd["stage3_final_lookdev"]["output_png"]), (110, 245, 185)),
    ]
    for idx, (title, img_p, tcol) in enumerate(cards):
        col = idx % 2
        row = idx // 2
        x0 = pad + col * (bw + pad)
        y0 = b_hdr + pad + row * (card_hdr + bh + pad)
        im = Image.open(img_p).convert("RGB").resize((bw, bh), Image.Resampling.LANCZOS)
        b_draw.rectangle([x0, y0, x0 + bw, y0 + card_hdr], fill=(24, 34, 48))
        b_draw.text((x0 + 10, y0 + 6), title, fill=tcol, font=f_tag)
        b_sheet.paste(im, (x0, y0 + card_hdr))

    out2 = OUT_DIR / "milestone_d_9p08s_layered_breakdown.png"
    b_sheet.save(out2)
    print(f"[compose] Saved {out2}", flush=True)


if __name__ == "__main__":
    main()
