"""
Compose 6-anchor transparent Workbench-over-original-movie comparison sheets
(0.00s / 0.88s / 1.76s / 2.73s / 3.60s / 4.73s) onto exact 920x360 movie frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ANCHORS = [
    ("0p00s", "0.00s (f0000) — Front Roller + +X Ladder"),
    ("0p88s", "0.88s (f0021) — Close Front-3/4 Loom"),
    ("1p76s", "1.76s (f0042) — Ultra-Close Flank Pass"),
    ("2p73s", "2.73s (f0066) — Side-3/4 Transition"),
    ("3p60s", "3.60s (f0086) — Takeoff Start Side View"),
    ("4p73s", "4.73s (f0114) — Takeoff Upper-Middle Framing"),
]


def load_font(size: int):
    for name in ("C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"):
        p = Path(name)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def compose_overlay_frame(ref_path: Path, wb_path: Path, alpha: float = 0.56) -> Image.Image:
    """Alpha-blend transparent Workbench clay+edge pass over original 920x360 movie + edge boost."""
    ref = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.float32)
    wb = np.asarray(Image.open(wb_path).convert("RGBA"), dtype=np.float32)
    if wb.shape[:2] != ref.shape[:2]:
        wb = np.asarray(Image.open(wb_path).convert("RGBA").resize((ref.shape[1], ref.shape[0]), Image.LANCZOS), dtype=np.float32)

    wb_rgb = wb[:, :, :3]
    wb_a = (wb[:, :, 3:4] / 255.0)

    # Detect crisp silhouette & internal luminance edges in Workbench render for wireframe-like clarity
    gray = 0.299 * wb_rgb[:, :, 0] + 0.587 * wb_rgb[:, :, 1] + 0.114 * wb_rgb[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    ga_x = np.abs(np.diff(wb_a[:, :, 0], axis=1, prepend=wb_a[:, :1, 0]))
    ga_y = np.abs(np.diff(wb_a[:, :, 0], axis=0, prepend=wb_a[:1, :, 0]))
    edge = np.clip((gx + gy) / 38.0 + (ga_x + ga_y) * 2.5, 0.0, 1.0)[:, :, None]

    # Blend semi-transparent clay + crisp bright edge lines onto original movie
    eff_a = np.clip(wb_a * alpha + edge * 0.55 * (wb_a > 0.05), 0.0, 0.92)
    # Slightly brighten edge lines for wire readability
    wire_rgb = np.clip(wb_rgb * (1.0 + 0.45 * edge), 0.0, 255.0)
    out = ref * (1.0 - eff_a) + wire_rgb * eff_a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="Output directory (milestone-c-stage1-layout)")
    p.add_argument("--tag", required=True, help="Tag name matching overlay_raw_<tag>")
    p.add_argument("--dest", required=True, help="Destination PNG path")
    p.add_argument("--alpha", type=float, default=0.52)
    args = p.parse_args()

    out_dir = Path(args.out).resolve()
    ref_dir = out_dir / "ref_anchors"
    wb_dir = out_dir / f"overlay_raw_{args.tag}"
    audit_path = out_dir / f"stage1_audit_{args.tag}.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

    W, H = 920, 360
    pad = 14
    header_h = 56
    label_h = 26
    cols = 2
    rows = 3
    cell_w = W
    cell_h = H + label_h
    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font_title = load_font(22)
    font_sub = load_font(15)
    font_lbl = load_font(15)

    title = f"MILESTONE C STAGE 1 | 6-ANCHOR WORKBENCH OVERLAY ON ORIGINAL FILM (920x360) | TAG: {args.tag}"
    draw.text((pad, 10), title, fill=(235, 244, 255), font=font_title)
    if audit:
        sub = (
            f"AllGates={audit.get('all_gates_pass')} | WheelSlip={audit.get('wheel_audit',{}).get('wheel_slip_pass')} | "
            f"ZeroReg6-54s={audit.get('frozen_6_to_54p25s_zero_regression',{}).get('zero_regression_pass')} | "
            f"Kinematics={audit.get('kinematics_0_to_6s',{}).get('kinematics_pass')} | "
            f"BVHClear={audit.get('bvhtree_camera_sweep_0_to_6s',{}).get('min_clearance_hero_world_m')}m"
        )
        draw.text((pad, 36), sub, fill=(130, 220, 255), font=font_sub)

    for idx, (key, desc) in enumerate(ANCHORS):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        comp = compose_overlay_frame(ref_dir / f"ref_{key}.png", wb_dir / f"wb_{key}.png", alpha=args.alpha)
        # Draw rule-of-thirds faint guide on 4.73s to inspect upper-middle band
        if key == "4p73s":
            d_img = ImageDraw.Draw(comp)
            for frac, col in ((1 / 3, (255, 220, 90)), (0.5, (120, 255, 160)), (2 / 3, (255, 120, 120))):
                yy = int(round(H * frac))
                for xx in range(0, W, 16):
                    d_img.line([(xx, yy), (min(W, xx + 8), yy)], fill=col, width=1)

        draw.rectangle([x0, y0, x0 + cell_w, y0 + label_h], fill=(26, 33, 44))
        extra = ""
        af = audit.get("anchor_framing", {}).get(key, {})
        if key == "0p00s" and af.get("left_ladder_uv"):
            lu = af["left_ladder_uv"].get("u_range")
            ru = af.get("front_roller_uv", {}).get("u_range")
            extra = f" | Roller u={ru} | +X Ladder u={lu}"
        elif af.get("hero_bbox_uv"):
            hv = af["hero_bbox_uv"].get("v_range")
            hu = af["hero_bbox_uv"].get("u_range")
            extra = f" | Hero u={hu} v={hv}"
        draw.text((x0 + 8, y0 + 5), desc + extra, fill=(220, 232, 245), font=font_lbl)
        canvas.paste(comp, (x0, y0 + label_h))

    dest = Path(args.dest).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    print(f"[compose] Saved {dest} ({canvas_w}x{canvas_h})")


if __name__ == "__main__":
    main()
