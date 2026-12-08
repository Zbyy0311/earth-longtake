"""
Pixel-level alignment quantifier, overlay generator, and 60fps comparison video builder
for Milestone B Pilot 1 (14.50-17.50s) and Pilot 2 (24.85-26.25s).

Computes per anchor frame:
  - Silhouette IoU & mismatch % (Three.js silhouette vs Blender Workbench silhouette)
  - Symmetric silhouette boundary distance (mean & p95 px)
  - Internal contour / occlusion edge alignment (Sobel edge precision/recall/F1 within <=1px & <=2px)
  - 3D->2D landmark reprojection error from Blender verification JSON
Generates:
  - Individual anchor overlay PNGs (Three.js film + Blender cyan edges + Red/Cyan whitebox edge diff)
  - Labeled contact sheet montage PNG
  - 60fps stacked comparison MP4 (Top: Three.js, Bottom: Blender Workbench)
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def load_alpha_mask(path: Path) -> np.ndarray:
    im = Image.open(path)
    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    # If image is RGB (no alpha channel) or fully opaque alpha, treat white (R>128) as foreground mask.
    if im.mode != "RGBA":
        return arr[:, :, 0] > 128
    alpha_min = int(arr[:, :, 3].min())
    if alpha_min < 128:
        return arr[:, :, 3] > 128
    # Fully opaque RGBA: if image is pure white silhouette filling 100% of frame, return all-True;
    # if it is a black/white subject mask (contains dark pixels), threshold luminance.
    if int(arr[:, :, 0].min()) < 64:
        return arr[:, :, 0] > 128
    return np.ones(arr.shape[:2], dtype=bool)


def sobel_mag(rgb: np.ndarray) -> np.ndarray:
    # Max Sobel magnitude across RGB channels (great for MeshNormalMaterial & Workbench shading!)
    p = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    mag = np.sqrt((gx * gx + gy * gy).sum(axis=2))
    return mag


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    """1-pixel inner/outer boundary of a boolean mask."""
    p = np.pad(mask, 1, mode="edge")
    eroded = (
        p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        & p[1:-1, 1:-1]
    )
    return mask & (~eroded)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius + 0.25:
                continue
            y0_src = max(0, -dy)
            y1_src = min(h, h - dy)
            x0_src = max(0, -dx)
            x1_src = min(w, w - dx)
            y0_dst = max(0, dy)
            y1_dst = min(h, h + dy)
            x0_dst = max(0, dx)
            x1_dst = min(w, w + dx)
            out[y0_dst:y1_dst, x0_dst:x1_dst] |= mask[y0_src:y1_src, x0_src:x1_src]
    return out


def chamfer_distance_stats(edge_a: np.ndarray, edge_b: np.ndarray, max_r: int = 8) -> dict:
    """Fast exact discrete Chamfer distance up to max_r pixels using morphological dilation shells."""
    cnt_a = int(edge_a.sum())
    cnt_b = int(edge_b.sum())
    if cnt_a == 0 and cnt_b == 0:
        return {"mean_px": 0.0, "p95_px": 0.0, "within_1px": 1.0, "within_2px": 1.0, "count_a": 0, "count_b": 0}
    if cnt_a == 0 or cnt_b == 0:
        return {"mean_px": float(max_r), "p95_px": float(max_r), "within_1px": 0.0, "within_2px": 0.0, "count_a": cnt_a, "count_b": cnt_b}

    def directed_dists(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        dists = np.full(src.shape, float(max_r), dtype=np.float32)
        remaining = src.copy()
        for r in range(0, max_r + 1):
            if not remaining.any():
                break
            hit = remaining & dilate_mask(dst, r)
            dists[hit] = float(r)
            remaining &= ~hit
        return dists[src]

    da = directed_dists(edge_a, edge_b)
    db = directed_dists(edge_b, edge_a)
    both = np.concatenate([da, db])
    return {
        "mean_px": round(float(both.mean()), 4),
        "p95_px": round(float(np.percentile(both, 95)), 4),
        "within_1px": round(float((both <= 1.0).mean()), 4),
        "within_2px": round(float((both <= 2.0).mean()), 4),
        "count_a": cnt_a,
        "count_b": cnt_b,
    }


def load_font(size: int = 14):
    for p in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_anchor_panel(
    bf: int,
    t_sec: float,
    three_film: np.ndarray,
    bl_wb: np.ndarray,
    edge_three: np.ndarray,
    edge_bl: np.ndarray,
    metrics: dict,
) -> Image.Image:
    """Create a 3-row visual inspection panel for one anchor frame (1024 wide):
       Row 1: Three.js v2-full-cam-r7 + Blender cyan edges overlay
       Row 2: Blender Workbench whitebox
       Row 3: Red (Three.js) vs Cyan (Blender) edge diff (White = exact overlap)
    """
    H, W, _ = three_film.shape

    # Row 1: Three.js film with crisp Blender cyan contour overlay
    ov1 = three_film.copy()
    bl_e = dilate_mask(edge_bl, 0)
    ov1[bl_e] = ov1[bl_e] * 0.25 + np.array([0.05, 0.95, 1.0], dtype=np.float32) * 0.75

    # Row 2: Blender Workbench whitebox
    ov2 = bl_wb.copy()

    # Row 3: Red/Cyan edge registration map on dark slate
    ov3 = np.full_like(three_film, np.array([0.04, 0.05, 0.07], dtype=np.float32))
    ov3[edge_three, 0] = 1.0
    ov3[edge_three, 1] = np.maximum(ov3[edge_three, 1], 0.15)
    ov3[edge_three, 2] = np.maximum(ov3[edge_three, 2], 0.15)
    ov3[edge_bl, 1] = 1.0
    ov3[edge_bl, 2] = 1.0
    both_e = edge_three & edge_bl
    ov3[both_e] = [1.0, 1.0, 1.0]

    header_h = 28
    sep_h = 2
    canvas_h = header_h + H * 3 + sep_h * 2
    canvas = Image.new("RGB", (W, canvas_h), (16, 22, 30))
    draw = ImageDraw.Draw(canvas)
    font = load_font(14)

    title = (
        f"f{bf:05d} (i={bf-1}, t={t_sec:.4f}s) | "
        f"Sil IoU={metrics['silhouette_iou']*100:.2f}% | "
        f"Bnd Mean={metrics['boundary_mean_px']:.2f}px (<=1px:{metrics['boundary_within_1px']*100:.1f}%) | "
        f"Edge<=2px={metrics['internal_edge_within_2px']*100:.1f}%"
    )
    if metrics.get("reproj_max_px") is not None:
        title += f" | ReprojMax={metrics['reproj_max_px']:.5f}px"
    draw.text((10, 6), title, fill=(232, 240, 248), font=font)

    def to_img(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    y = header_h
    for label, arr in [
        ("THREE.JS + BLENDER CYAN EDGES", ov1),
        ("BLENDER WORKBENCH WHITEBOX", ov2),
        ("EDGE DIFF: RED=THREE, CYAN=BLENDER, WHITE=EXACT MATCH", ov3),
    ]:
        im = to_img(arr)
        d2 = ImageDraw.Draw(im)
        d2.rectangle([6, 6, 460, 24], fill=(10, 14, 20))
        d2.text((10, 8), label, fill=(220, 235, 245), font=load_font(12))
        canvas.paste(im, (0, y))
        y += H + sep_h
    return canvas


def build_comparison_video(
    three_dir: Path,
    blender_dir: Path,
    start_bframe: int,
    end_bframe: int,
    fps: int,
    out_mp4: Path,
    title_top: str,
    title_bot: str,
) -> None:
    """Assemble stacked 1024x824 @ 60fps comparison MP4 via FFmpeg."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    font_file = "C\\:/Windows/Fonts/consola.ttf"

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")

    vf = (
        f"[0:v]pad=1024:424:0:24:#10161e,"
        f"drawtext=fontfile='{font_file}':text='{esc(title_top)} | frame=%{{eif\\:n+{start_bframe}\\:d}} t=%{{pts\\:flt\\:{(start_bframe-1)/fps:.6f}}}s':fontcolor=#e8eef5:fontsize=14:x=10:y=5[top];"
        f"[1:v]pad=1024:424:0:24:#10161e,"
        f"drawtext=fontfile='{font_file}':text='{esc(title_bot)}':fontcolor=#7ce8ff:fontsize=14:x=10:y=5[bot];"
        f"[top][bot]vstack=inputs=2[v]"
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
        "-framerate", str(fps),
        "-start_number", str(start_bframe),
        "-i", str(three_dir / "f%05d.png"),
        "-framerate", str(fps),
        "-start_number", str(start_bframe),
        "-i", str(blender_dir / "f%05d.png"),
        "-frames:v", str(end_bframe - start_bframe + 1),
        "-filter_complex", vf,
        "-map", "[v]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"[analyze] Wrote 60fps comparison video: {out_mp4}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--anchors", required=True, help="Comma-separated 1-based Blender frame numbers")
    p.add_argument("--three-film-dir", required=True)
    p.add_argument("--three-wb-dir", required=True)
    p.add_argument("--three-sil-dir", required=True)
    p.add_argument("--bl-wb-dir", required=True)
    p.add_argument("--bl-sil-dir", required=True)
    p.add_argument("--reproj-json")
    p.add_argument("--reproj-scene", default="haul")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--video-start", type=int)
    p.add_argument("--video-end", type=int)
    p.add_argument("--video-out")
    p.add_argument("--video-top-label", default="THREE.JS v2-full-cam-r7 (1024x400 @ 60fps)")
    p.add_argument("--video-bot-label", default="BLENDER 5.3 WORKBENCH WHITEBOX (1024x400 @ 60fps)")
    args = p.parse_args()

    out_dir = Path(args.out_dir).resolve()
    overlay_dir = out_dir / f"{args.name}_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    reproj_scene_stats = None
    if args.reproj_json and Path(args.reproj_json).exists():
        rdata = json.loads(Path(args.reproj_json).read_text(encoding="utf-8"))
        reproj_scene_stats = rdata.get("scenes", {}).get(args.reproj_scene)

    anchor_frames = [int(x.strip()) for x in args.anchors.split(",") if x.strip()]
    rows = []
    panels = []

    for bf in anchor_frames:
        fname = f"f{bf:05d}.png"
        t_sec = (bf - 1) / 60.0
        three_film = load_rgb(Path(args.three_film_dir) / fname)
        three_wb = load_rgb(Path(args.three_wb_dir) / fname)
        three_sil = load_alpha_mask(Path(args.three_sil_dir) / fname)
        bl_wb = load_rgb(Path(args.bl_wb_dir) / fname)
        bl_sil = load_alpha_mask(Path(args.bl_sil_dir) / fname)

        inter = int((three_sil & bl_sil).sum())
        union = int((three_sil | bl_sil).sum())
        iou = (inter / union) if union > 0 else 1.0
        mismatch_pct = float((three_sil ^ bl_sil).mean() * 100.0)

        bnd_three = binary_boundary(three_sil)
        bnd_bl = binary_boundary(bl_sil)
        bnd_stats = chamfer_distance_stats(bnd_three, bnd_bl, max_r=8)

        # Internal structural & occlusion edges (Sobel magnitude inside foreground)
        mag_three = sobel_mag(three_wb)
        mag_bl = sobel_mag(bl_wb)
        # Adaptive threshold based on 88th percentile within foreground so normal-map & workbench shading compare cleanly
        fg_union = three_sil | bl_sil
        thr_t = max(0.35, float(np.percentile(mag_three[fg_union], 86))) if fg_union.any() else 0.5
        thr_b = max(0.22, float(np.percentile(mag_bl[fg_union], 86))) if fg_union.any() else 0.35
        edge_three = (mag_three > thr_t) | bnd_three
        edge_bl = (mag_bl > thr_b) | bnd_bl
        edge_stats = chamfer_distance_stats(edge_three, edge_bl, max_r=8)

        row = {
            "pilot": args.name,
            "blender_frame": bf,
            "project_frame": bf - 1,
            "t_sec": round(t_sec, 4),
            "silhouette_iou": round(iou, 6),
            "fg_mismatch_pct": round(mismatch_pct, 4),
            "boundary_mean_px": bnd_stats["mean_px"],
            "boundary_p95_px": bnd_stats["p95_px"],
            "boundary_within_1px": bnd_stats["within_1px"],
            "boundary_within_2px": bnd_stats["within_2px"],
            "internal_edge_mean_px": edge_stats["mean_px"],
            "internal_edge_within_1px": edge_stats["within_1px"],
            "internal_edge_within_2px": edge_stats["within_2px"],
            "reproj_max_px": reproj_scene_stats["max_err_px"] if reproj_scene_stats else None,
        }
        rows.append(row)

        panel = make_anchor_panel(bf, t_sec, three_film, bl_wb, bnd_three | edge_three, bnd_bl | edge_bl, row)
        panel.save(overlay_dir / f"overlay_f{bf:05d}.png")
        panels.append((bf, t_sec, three_film, bl_wb, bnd_three | edge_three, bnd_bl | edge_bl, row))

    # Build compact 2-column montage of all anchor overlays (Three.js + Blender Cyan Edges | Red/Cyan Edge Diff)
    cols = 2
    r_cnt = (len(panels) + 1) // 2
    tile_w, tile_h = 512, 200
    hdr_h = 22
    pad = 6
    montage = Image.new(
        "RGB",
        (cols * (tile_w * 2 + pad) + pad, r_cnt * (tile_h + hdr_h + pad) + pad),
        (10, 14, 20),
    )
    mdraw = ImageDraw.Draw(montage)
    mfont = load_font(12)
    for idx, (bf, t_sec, three_film, bl_wb, et, eb, row) in enumerate(panels):
        rr = idx // cols
        cc = idx % cols
        x0 = pad + cc * (tile_w * 2 + pad)
        y0 = pad + rr * (tile_h + hdr_h + pad)
        mdraw.text(
            (x0 + 4, y0 + 4),
            f"f{bf} t={t_sec:.2f}s | IoU={row['silhouette_iou']*100:.2f}% | Bnd={row['boundary_mean_px']:.2f}px | <=1px:{row['boundary_within_1px']*100:.1f}%",
            fill=(230, 240, 248),
            font=mfont,
        )
        ov = three_film.copy()
        ov[eb] = ov[eb] * 0.25 + np.array([0.05, 0.95, 1.0], dtype=np.float32) * 0.75
        diff = np.full_like(three_film, np.array([0.04, 0.05, 0.07], dtype=np.float32))
        diff[et, 0] = 1.0
        diff[eb, 1] = 1.0
        diff[eb, 2] = 1.0
        diff[et & eb] = [1.0, 1.0, 1.0]
        im_l = Image.fromarray(np.clip(ov * 255, 0, 255).astype(np.uint8)).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        im_r = Image.fromarray(np.clip(diff * 255, 0, 255).astype(np.uint8)).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        montage.paste(im_l, (x0, y0 + hdr_h))
        montage.paste(im_r, (x0 + tile_w, y0 + hdr_h))

    montage_path = out_dir / f"{args.name}_anchor_montage.png"
    montage.save(montage_path)

    summary = {
        "pilot": args.name,
        "anchor_count": len(rows),
        "mean_silhouette_iou": round(float(np.mean([r["silhouette_iou"] for r in rows])), 6),
        "min_silhouette_iou": round(float(np.min([r["silhouette_iou"] for r in rows])), 6),
        "mean_fg_mismatch_pct": round(float(np.mean([r["fg_mismatch_pct"] for r in rows])), 4),
        "mean_boundary_px": round(float(np.mean([r["boundary_mean_px"] for r in rows])), 4),
        "max_boundary_p95_px": round(float(np.max([r["boundary_p95_px"] for r in rows])), 4),
        "mean_boundary_within_1px": round(float(np.mean([r["boundary_within_1px"] for r in rows])), 4),
        "mean_internal_edge_within_2px": round(float(np.mean([r["internal_edge_within_2px"] for r in rows])), 4),
        "blender_reproj_stats": reproj_scene_stats,
        "anchors": rows,
        "montage_png": str(montage_path),
    }

    (out_dir / f"{args.name}_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / f"{args.name}_metrics.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({k: v for k, v in summary.items() if k != "anchors"}, indent=2, ensure_ascii=False))

    if args.video_out and args.video_start and args.video_end:
        build_comparison_video(
            Path(args.three_film_dir),
            Path(args.bl_wb_dir),
            args.video_start,
            args.video_end,
            60,
            Path(args.video_out).resolve(),
            args.video_top_label,
            args.video_bot_label,
        )


if __name__ == "__main__":
    main()
