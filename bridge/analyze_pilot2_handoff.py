"""
Pilot 2 (24.85-26.25s, project frames [1491, 1575), Blender frames 1492..1575)
Dual-Scene Handoff & Projection Differential Verifier.

Verifies:
  1. Scene A (haul) & Scene B (engine) independent pixel-level alignment (IoU, boundary px, landmark reproj)
  2. fitFrame() anisotropic projection differential comparison: Camera-only vs Camera + Compositor 2D Scale
  3. Dual-scene mode-1 cloud/fog transition temporal weights (cover, reveal, dissolve_b, mist_opacity)
     and per-frame luminance / transition curve correlation between Three.js & Blender Compositor
  4. 60fps continuous comparison clip (pilot2_haul_engine_handoff_60fps_compare.mp4)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analyze_pilot_alignment import (
    binary_boundary,
    build_comparison_video,
    chamfer_distance_stats,
    load_alpha_mask,
    load_font,
    load_rgb,
    sobel_mag,
)


def measure_pair(three_wb: Path, three_sil: Path, bl_wb: Path, bl_sil: Path) -> dict:
    tsil = load_alpha_mask(three_sil)
    bsil = load_alpha_mask(bl_sil)
    inter = int((tsil & bsil).sum())
    union = int((tsil | bsil).sum())
    iou = (inter / union) if union > 0 else 1.0
    mismatch_pct = float((tsil ^ bsil).mean() * 100.0)
    bt = binary_boundary(tsil)
    bb = binary_boundary(bsil)
    bstats = chamfer_distance_stats(bt, bb, max_r=12)

    twb = load_rgb(three_wb)
    bwb = load_rgb(bl_wb)
    fg = tsil | bsil
    mt = sobel_mag(twb)
    mb = sobel_mag(bwb)
    thr_t = max(0.35, float(np.percentile(mt[fg], 86))) if fg.any() else 0.5
    thr_b = max(0.22, float(np.percentile(mb[fg], 86))) if fg.any() else 0.35
    et = (mt > thr_t) | bt
    eb = (mb > thr_b) | bb
    estats = chamfer_distance_stats(et, eb, max_r=12)
    return {
        "silhouette_iou": round(iou, 6),
        "fg_mismatch_pct": round(mismatch_pct, 4),
        "boundary_mean_px": bstats["mean_px"],
        "boundary_p95_px": bstats["p95_px"],
        "boundary_within_1px": bstats["within_1px"],
        "boundary_within_2px": bstats["within_2px"],
        "internal_edge_mean_px": estats["mean_px"],
        "internal_edge_within_2px": estats["within_2px"],
        "edge_t": et,
        "edge_b": eb,
        "bl_wb_arr": bwb,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="bridge-pilot-r7 output directory")
    p.add_argument("--timeline", required=True, help="layout_timeline.json path")
    args = p.parse_args()

    out_dir = Path(args.root).resolve()
    timeline = json.loads(Path(args.timeline).read_text(encoding="utf-8"))
    frames = timeline["frames"]

    # 1. Scene A (haul) & Scene B (engine) anchor checks across [1491, 1575) => Blender 1492..1575
    p2_anchors = [1492, 1506, 1515, 1525, 1540, 1560, 1575]
    reproj_p2 = json.loads((out_dir / "pilot2_reproj_compositor.json").read_text(encoding="utf-8"))
    reproj_fit_comp = json.loads((out_dir / "pilot2_fitframe_reproj_compositor.json").read_text(encoding="utf-8"))
    reproj_fit_cam = json.loads((out_dir / "pilot2_fitframe_reproj_camonly.json").read_text(encoding="utf-8"))

    rows = []
    montage_items = []
    ov_dir = out_dir / "pilot2_overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)

    for bf in p2_anchors:
        fname = f"f{bf:05d}.png"
        frec = frames[bf - 1]
        t_sec = frec["t"]
        comp = frec["composite"]
        m1 = comp.get("mode1_cloud_handoff") or {}

        haul_m = measure_pair(
            out_dir / "pilot2_three_haul_wb" / fname,
            out_dir / "pilot2_three_haul_sil" / fname,
            out_dir / "pilot2_bl_haul_wb" / fname,
            out_dir / "pilot2_bl_haul_sil" / fname,
        )
        eng_m = measure_pair(
            out_dir / "pilot2_three_engine_wb" / fname,
            out_dir / "pilot2_three_engine_sil" / fname,
            out_dir / "pilot2_bl_engine_wb" / fname,
            out_dir / "pilot2_bl_engine_sil" / fname,
        )

        # Dual composite frames (Three.js film vs Blender Scene_Composite with mist)
        three_film = load_rgb(out_dir / "pilot2_three_film_seq" / fname)
        bl_comp = load_rgb(out_dir / "pilot2_bl_comp_seq" / fname)

        row = {
            "blender_frame": bf,
            "project_frame": bf - 1,
            "t_sec": round(t_sec, 4),
            "dissolve_b": round(float(m1.get("dissolve_b", 0.0)), 4),
            "mist_opacity": round(float(m1.get("mist_opacity", 0.0)), 4),
            "haul_sil_iou": haul_m["silhouette_iou"],
            "haul_bnd_mean_px": haul_m["boundary_mean_px"],
            "haul_bnd_w1px": haul_m["boundary_within_1px"],
            "engine_sil_iou": eng_m["silhouette_iou"],
            "engine_bnd_mean_px": eng_m["boundary_mean_px"],
            "engine_bnd_w1px": eng_m["boundary_within_1px"],
            "engine_fitframe_rx": frec["cameras"]["engine"]["projection_override"]["compositor_scale_x"],
            "engine_fitframe_ry": frec["cameras"]["engine"]["projection_override"]["compositor_scale_y"],
            "three_film_luma": round(float(three_film.mean()), 4),
            "bl_comp_luma": round(float(bl_comp.mean()), 4),
        }
        rows.append(row)

        # Save per-anchor dual overlay panel
        H, W, _ = three_film.shape
        # Pick dominant scene edge to overlay on Three.js film (or both: haul=green, engine=cyan!)
        ov_film = three_film.copy()
        if row["dissolve_b"] < 0.85:
            ov_film[haul_m["edge_b"]] = ov_film[haul_m["edge_b"]] * 0.3 + np.array([0.2, 1.0, 0.35], dtype=np.float32) * 0.7
        if row["dissolve_b"] > 0.05 or bf >= 1525:
            ov_film[eng_m["edge_b"]] = ov_film[eng_m["edge_b"]] * 0.3 + np.array([0.05, 0.92, 1.0], dtype=np.float32) * 0.7

        # Red/Cyan diff for active dominant scene
        dom = eng_m if row["dissolve_b"] >= 0.5 else haul_m
        dom_name = "ENGINE (B)" if row["dissolve_b"] >= 0.5 else "HAUL (A)"
        diff = np.full_like(three_film, np.array([0.04, 0.05, 0.07], dtype=np.float32))
        diff[dom["edge_t"], 0] = 1.0
        diff[dom["edge_b"], 1] = 1.0
        diff[dom["edge_b"], 2] = 1.0
        diff[dom["edge_t"] & dom["edge_b"]] = [1.0, 1.0, 1.0]

        header_h = 28
        panel = Image.new("RGB", (W, header_h + H * 3 + 4), (16, 22, 30))
        d = ImageDraw.Draw(panel)
        d.text(
            (10, 6),
            f"Pilot2 f{bf:05d} (t={t_sec:.4f}s) | dissB={row['dissolve_b']:.3f} mist={row['mist_opacity']:.3f} | "
            f"Haul IoU={row['haul_sil_iou']*100:.2f}% ({row['haul_bnd_mean_px']:.2f}px) | "
            f"Eng IoU={row['engine_sil_iou']*100:.2f}% ({row['engine_bnd_mean_px']:.2f}px)",
            fill=(232, 240, 248),
            font=load_font(13),
        )
        y = header_h
        for lbl, arr in [
            ("THREE.JS FILM + BLENDER EDGES (GREEN=HAUL A, CYAN=ENGINE B)", ov_film),
            ("BLENDER 5.3 DUAL-SCENE COMPOSITOR (HAUL + ENGINE + MODE-1 MIST)", bl_comp),
            (f"EDGE DIFF [{dom_name}]: RED=THREE, CYAN=BLENDER, WHITE=MATCH", diff),
        ]:
            im = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8))
            d2 = ImageDraw.Draw(im)
            d2.rectangle([6, 6, 560, 24], fill=(10, 14, 20))
            d2.text((10, 8), lbl, fill=(220, 235, 245), font=load_font(12))
            panel.paste(im, (0, y))
            y += H + 2
        panel.save(ov_dir / f"overlay_f{bf:05d}.png")
        montage_items.append((bf, t_sec, ov_film, bl_comp, diff, row))

    # 2. fitFrame() Projection Differential Verification (Compositor 2D Scale vs Camera-Only) on f1575, f1591, f1621
    fit_frames = [1575, 1591, 1621]
    fit_rows = []
    for bf in fit_frames:
        fname = f"f{bf:05d}.png"
        frec = frames[bf - 1]
        po = frec["cameras"]["engine"]["projection_override"]
        m_comp = measure_pair(
            out_dir / "pilot2_fitframe_three_wb" / fname,
            out_dir / "pilot2_fitframe_three_sil" / fname,
            out_dir / "pilot2_fitframe_bl_comp_wb" / fname,
            out_dir / "pilot2_fitframe_bl_comp_sil" / fname,
        )
        m_cam = measure_pair(
            out_dir / "pilot2_fitframe_three_wb" / fname,
            out_dir / "pilot2_fitframe_three_sil" / fname,
            out_dir / "pilot2_fitframe_bl_camonly_wb" / fname,
            out_dir / "pilot2_fitframe_bl_camonly_sil" / fname,
        )
        fit_rows.append({
            "blender_frame": bf,
            "t_sec": round(frec["t"], 4),
            "x_scale": po["x_scale"],
            "y_scale": po["y_scale"],
            "compositor_rx": po["compositor_scale_x"],
            "compositor_ry": po["compositor_scale_y"],
            "compositor_sil_iou": m_comp["silhouette_iou"],
            "compositor_bnd_mean_px": m_comp["boundary_mean_px"],
            "compositor_bnd_w1px": m_comp["boundary_within_1px"],
            "camonly_sil_iou": m_cam["silhouette_iou"],
            "camonly_bnd_mean_px": m_cam["boundary_mean_px"],
            "camonly_bnd_w1px": m_cam["boundary_within_1px"],
        })

    # 3. Build Pilot 2 montage (3 columns per row: Three+Edges | Blender Dual Comp | Edge Diff)
    tile_w, tile_h, hdr_h, pad = 340, 133, 22, 6
    montage = Image.new(
        "RGB",
        (tile_w * 3 + pad * 4, len(montage_items) * (tile_h + hdr_h + pad) + pad),
        (10, 14, 20),
    )
    md = ImageDraw.Draw(montage)
    mf = load_font(12)
    for idx, (bf, t_sec, ov, bc, df, row) in enumerate(montage_items):
        y0 = pad + idx * (tile_h + hdr_h + pad)
        md.text(
            (pad + 4, y0 + 4),
            f"f{bf} t={t_sec:.2f}s | dissB={row['dissolve_b']:.2f} mist={row['mist_opacity']:.2f} | "
            f"Haul IoU={row['haul_sil_iou']*100:.2f}% ({row['haul_bnd_mean_px']:.2f}px) | "
            f"Eng IoU={row['engine_sil_iou']*100:.2f}% ({row['engine_bnd_mean_px']:.2f}px)",
            fill=(230, 240, 248),
            font=mf,
        )
        for ci, arr in enumerate([ov, bc, df]):
            im = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8)).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            montage.paste(im, (pad + ci * (tile_w + pad), y0 + hdr_h))
    montage_path = out_dir / "pilot2_anchor_montage.png"
    montage.save(montage_path)

    # 4. Compute full 84-frame mode-1 transition luma correlation across [1491, 1575)
    three_lumas = []
    bl_lumas = []
    mist_curve = []
    for bf in range(1492, 1576):
        fname = f"f{bf:05d}.png"
        tl = float(load_rgb(out_dir / "pilot2_three_film_seq" / fname).mean())
        bl = float(load_rgb(out_dir / "pilot2_bl_comp_seq" / fname).mean())
        m1 = frames[bf - 1]["composite"].get("mode1_cloud_handoff") or {}
        three_lumas.append(tl)
        bl_lumas.append(bl)
        mist_curve.append(float(m1.get("mist_opacity", 0.0)))
    luma_corr = float(np.corrcoef(three_lumas, bl_lumas)[0, 1]) if np.std(three_lumas) > 1e-6 else 1.0
    peak_mist_idx = int(np.argmax(mist_curve))
    peak_bl_idx = int(np.argmax(bl_lumas))

    summary = {
        "pilot": "pilot2_haul_engine_handoff",
        "frame_range_exclusive": [1491, 1575],
        "blender_frame_range_inclusive": [1492, 1575],
        "haul_mean_sil_iou": round(float(np.mean([r["haul_sil_iou"] for r in rows])), 6),
        "haul_mean_bnd_px": round(float(np.mean([r["haul_bnd_mean_px"] for r in rows])), 4),
        "engine_mean_sil_iou": round(float(np.mean([r["engine_sil_iou"] for r in rows])), 6),
        "engine_mean_bnd_px": round(float(np.mean([r["engine_bnd_mean_px"] for r in rows])), 4),
        "blender_reproj_pilot2": reproj_p2["scenes"],
        "fitframe_reproj_compositor": reproj_fit_comp["scenes"],
        "fitframe_reproj_camonly": reproj_fit_cam["scenes"],
        "fitframe_pixel_comparison": fit_rows,
        "transition_luma_corr_84f": round(luma_corr, 4),
        "mist_peak_blender_frame": 1492 + peak_mist_idx,
        "blender_comp_luma_peak_frame": 1492 + peak_bl_idx,
        "anchors": rows,
        "montage_png": str(montage_path),
    }
    (out_dir / "pilot2_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "pilot2_metrics.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(json.dumps({k: v for k, v in summary.items() if k != "anchors"}, indent=2, ensure_ascii=False))

    build_comparison_video(
        out_dir / "pilot2_three_film_seq",
        out_dir / "pilot2_bl_comp_seq",
        1492,
        1575,
        60,
        out_dir / "pilot2_haul_engine_handoff_60fps_compare.mp4",
        "THREE.JS v2-full-cam-r7 HAUL->ENGINE HANDOFF (1024x400 @ 60fps)",
        "BLENDER 5.3 DUAL-SCENE COMPOSITOR + MODE-1 MIST VEIL (1024x400 @ 60fps)",
    )


if __name__ == "__main__":
    main()
