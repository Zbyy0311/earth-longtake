"""Automated snow/fog-robust Camera Solve pipeline for 4.50-25.25s (native 24fps):
  1. SuperPoint (CUDA, RTX 4060 Ti) keypoint extraction with static-scene masks
     (top-left watermark + 4.50-6.00s moving trucks) and adaptive CLAHE on low-contrast fog.
  2. Multi-scale temporal LightGlue (CUDA) feature matching across deltas 1..44 frames.
  3. pycolmap 4.2 geometric verification + Incremental SfM + Global Bundle Adjustment.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from lightglue import LightGlue, SuperPoint

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "output" / "blender" / "camera-solve-haul"
FRAMES_DIR = OUT_DIR / "frames_24fps"
MASKS_DIR = OUT_DIR / "masks_24fps"
CACHE_DIR = OUT_DIR / "sfm_cache"

WIDTH, HEIGHT = 920, 360
SENSOR_W_MM = 36.0
# Initial focal guess ~22.5mm -> f_px = 22.5 * 920 / 36 = 575.0 px
INIT_FOCAL_PX = 575.0
TEMPORAL_DELTAS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 26, 34, 44)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera-mode", choices=("shared", "per_frame", "piecewise"), default="shared")
    p.add_argument("--chunk-size", type=int, default=60, help="Frames per camera group in piecewise mode")
    p.add_argument("--force-features", action="store_true")
    p.add_argument("--force-matches", action="store_true")
    p.add_argument("--out-subdir", default="colmap_shared")
    return p.parse_args()


def load_image_tensor(img_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)


def apply_clahe_bgr(img_bgr: np.ndarray, clip: float = 2.2) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def extract_features(frame_paths: list[Path], device: torch.device, force: bool) -> dict[str, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "features_superpoint.pt"
    if cache_path.is_file() and not force:
        print(f"[sfm] Loading cached SuperPoint features from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    t0 = time.perf_counter()
    extractor = SuperPoint(max_num_keypoints=4096, detection_threshold=0.0005).eval().to(device)
    feats_by_name: dict[str, dict] = {}
    clahe_count = 0
    kpt_counts = []

    with torch.inference_mode():
        for idx, img_path in enumerate(frame_paths):
            name = img_path.name
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            assert bgr is not None and bgr.shape[:2] == (HEIGHT, WIDTH), f"Bad frame: {img_path}"
            mask_path = MASKS_DIR / name
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.is_file() else np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)

            gray_std = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).std())
            tensor = load_image_tensor(bgr, device)
            out = extractor.extract(tensor, resize=None)

            kpts = out["keypoints"][0].detach().cpu().numpy()  # (N, 2)
            # Adaptive CLAHE fallback for low-contrast snow/fog frames
            if gray_std < 30.0 or len(kpts) < 600:
                bgr_eq = apply_clahe_bgr(bgr, clip=2.5 if gray_std < 20.0 else 1.8)
                out_eq = extractor.extract(load_image_tensor(bgr_eq, device), resize=None)
                if out_eq["keypoints"].shape[1] > out["keypoints"].shape[1]:
                    out = out_eq
                    kpts = out["keypoints"][0].detach().cpu().numpy()
                    clahe_count += 1

            # Filter keypoints with static-scene mask
            xs = np.clip(np.round(kpts[:, 0]).astype(np.int32), 0, WIDTH - 1)
            ys = np.clip(np.round(kpts[:, 1]).astype(np.int32), 0, HEIGHT - 1)
            keep = mask[ys, xs] > 128

            keep_t = torch.from_numpy(keep).to(device)
            feats_by_name[name] = {
                "keypoints": out["keypoints"][:, keep_t].detach().cpu().to(torch.float32),
                "keypoint_scores": out["keypoint_scores"][:, keep_t].detach().cpu().to(torch.float32),
                "descriptors": out["descriptors"][:, keep_t].detach().cpu().to(torch.float16),
                "image_size": out["image_size"].detach().cpu(),
                "gray_std": gray_std,
            }
            kpt_counts.append(int(keep.sum()))
            if (idx + 1) % 100 == 0 or idx + 1 == len(frame_paths):
                print(
                    f"[sfm] Extracted {idx + 1}/{len(frame_paths)} frames "
                    f"(latest={name}, kpts={kpt_counts[-1]}, clahe_used={clahe_count}, elapsed={time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    print(
        f"[sfm] SuperPoint done in {time.perf_counter()-t0:.1f}s: "
        f"min={min(kpt_counts)}, median={int(np.median(kpt_counts))}, max={max(kpt_counts)}, clahe={clahe_count}",
        flush=True,
    )
    torch.save(feats_by_name, cache_path)
    return feats_by_name


def match_pairs(
    frame_names: list[str],
    feats_by_name: dict[str, dict],
    device: torch.device,
    force: bool,
) -> list[tuple[str, str, np.ndarray]]:
    cache_path = CACHE_DIR / "matches_lightglue.pt"
    if cache_path.is_file() and not force:
        print(f"[sfm] Loading cached LightGlue matches from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    t0 = time.perf_counter()
    matcher = LightGlue(
        features="superpoint",
        depth_confidence=0.95,
        width_confidence=0.99,
        filter_threshold=0.1,
    ).eval().to(device)

    n = len(frame_names)
    pair_indices: list[tuple[int, int]] = []
    for i in range(n):
        for d in TEMPORAL_DELTAS:
            j = i + d
            if j < n:
                pair_indices.append((i, j))
    print(f"[sfm] Matching {len(pair_indices)} temporal pairs with LightGlue on {device}...", flush=True)

    # Pre-stage features on GPU (503 frames * ~2000 kpts * 256 fp16 ~= 500MB VRAM — easily fits in 8GB!)
    gpu_feats = {}
    for name in frame_names:
        f = feats_by_name[name]
        gpu_feats[name] = {
            "keypoints": f["keypoints"].to(device),
            "keypoint_scores": f["keypoint_scores"].to(device),
            "descriptors": f["descriptors"].to(device=device, dtype=torch.float32),
            "image_size": f["image_size"].to(device),
        }

    results: list[tuple[str, str, np.ndarray]] = []
    adj_match_counts = np.zeros(n - 1, dtype=np.int32)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for p_idx, (i, j) in enumerate(pair_indices):
            n0, n1 = frame_names[i], frame_names[j]
            f0, f1 = gpu_feats[n0], gpu_feats[n1]
            if f0["keypoints"].shape[1] < 15 or f1["keypoints"].shape[1] < 15:
                continue
            out = matcher({"image0": f0, "image1": f1})
            matches = out["matches"][0].detach().cpu().numpy().astype(np.uint32)
            if j == i + 1:
                adj_match_counts[i] = len(matches)
            if len(matches) >= 15:
                results.append((n0, n1, matches))
            if (p_idx + 1) % 1000 == 0 or p_idx + 1 == len(pair_indices):
                print(
                    f"[sfm] Matched {p_idx + 1}/{len(pair_indices)} pairs "
                    f"(kept={len(results)}, elapsed={time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    del gpu_feats
    torch.cuda.empty_cache()

    low_adj = [(frame_names[k], int(adj_match_counts[k])) for k in range(n - 1) if adj_match_counts[k] < 60]
    print(
        f"[sfm] LightGlue done in {time.perf_counter()-t0:.1f}s: {len(results)}/{len(pair_indices)} pairs kept; "
        f"adjacent matches min={adj_match_counts.min()}, p10={int(np.percentile(adj_match_counts, 10))}, "
        f"median={int(np.median(adj_match_counts))}, low(<60)={len(low_adj)}",
        flush=True,
    )
    if low_adj:
        print(f"[sfm] Low adjacent match pairs (<60): {low_adj[:15]} ... total {len(low_adj)}", flush=True)

    torch.save(results, cache_path)
    return results


def build_colmap_db_and_solve(
    frame_names: list[str],
    feats_by_name: dict[str, dict],
    matches_list: list[tuple[str, str, np.ndarray]],
    out_dir: Path,
    camera_mode: str,
    chunk_size: int,
) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "database.db"
    pairs_path = out_dir / "pairs.txt"
    sparse_dir = out_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    image_id_by_name: dict[str, int] = {}

    with pycolmap.Database.open(db_path) as db:
        cam_ids: dict[int, int] = {}

        def get_cam_id(frame_idx: int) -> int:
            if camera_mode == "shared":
                key = 0
            elif camera_mode == "per_frame":
                key = frame_idx
            else:
                key = frame_idx // max(1, chunk_size)
            if key not in cam_ids:
                cam = pycolmap.Camera(
                    model="SIMPLE_PINHOLE",
                    width=WIDTH,
                    height=HEIGHT,
                    params=[INIT_FOCAL_PX, WIDTH / 2.0, HEIGHT / 2.0],
                )
                cam_ids[key] = db.write_camera(cam)
            return cam_ids[key]

        for idx, name in enumerate(frame_names):
            cid = get_cam_id(idx)
            img = pycolmap.Image(name=name, camera_id=cid)
            iid = db.write_image(img)
            image_id_by_name[name] = iid
            kpts = feats_by_name[name]["keypoints"][0].numpy().astype(np.float32)
            # COLMAP pixel coordinate convention: (0.5, 0.5) is center of top-left pixel; SuperPoint uses 0-indexed pixel centers -> +0.5
            kpts_colmap = kpts + 0.5
            db.write_keypoints(iid, kpts_colmap)

        with pairs_path.open("w", encoding="utf-8") as fp:
            for n0, n1, m in matches_list:
                id0, id1 = image_id_by_name[n0], image_id_by_name[n1]
                db.write_matches(id0, id1, m)
                fp.write(f"{n0} {n1}\n")

    print(f"[sfm] Wrote COLMAP database ({len(frame_names)} images, {len(matches_list)} match pairs) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Geometric verification
    t_v = time.perf_counter()
    tvg_opts = pycolmap.TwoViewGeometryOptions()
    tvg_opts.min_num_inliers = 15
    tvg_opts.ransac.max_error = 2.5
    tvg_opts.ransac.confidence = 0.9999
    tvg_opts.ransac.max_num_trials = 10000
    tvg_opts.filter_stationary_matches = True
    pycolmap.verify_matches(db_path, pairs_path, tvg_opts)
    with pycolmap.Database.open(db_path) as db:
        n_verified = db.num_verified_image_pairs()
    print(f"[sfm] Geometric verification done in {time.perf_counter()-t_v:.1f}s: {n_verified} verified pairs", flush=True)

    # Incremental SfM + Bundle Adjustment
    t_m = time.perf_counter()
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = True
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    opts.ba_global_max_num_iterations = 60
    opts.ba_local_max_num_iterations = 30
    opts.ba_global_frames_ratio = 1.08
    opts.ba_global_points_ratio = 1.08
    opts.ba_global_frames_freq = 25
    opts.mapper.filter_max_reproj_error = 3.0
    opts.mapper.abs_pose_max_error = 6.0
    opts.mapper.abs_pose_min_num_inliers = 18
    opts.mapper.abs_pose_min_inlier_ratio = 0.15
    opts.mapper.ba_local_num_images = 12
    opts.mapper.init_min_num_inliers = 80
    opts.mapper.init_min_tri_angle = 4.0
    opts.mapper.min_focal_length_ratio = 0.35
    opts.mapper.max_focal_length_ratio = 3.0
    opts.min_model_size = 8
    opts.extract_colors = True

    recons = pycolmap.incremental_mapping(
        database_path=db_path,
        image_path=FRAMES_DIR,
        output_path=sparse_dir,
        options=opts,
    )
    print(f"[sfm] Incremental mapping finished in {time.perf_counter()-t_m:.1f}s -> {len(recons)} model(s)", flush=True)

    summary = {
        "camera_mode": camera_mode,
        "total_input_frames": len(frame_names),
        "verified_pairs": int(n_verified),
        "models": [],
    }
    for mid, rec in sorted(recons.items(), key=lambda kv: -kv[1].num_reg_images()):
        reg_names = sorted(img.name for img in rec.images.values() if img.has_pose)
        src_nums = [int(n.split("_")[1].split(".")[0]) for n in reg_names]
        # Compute per-image stats
        img_errs = []
        img_inliers = []
        for img in rec.images.values():
            if not img.has_pose:
                continue
            pts2d = [p for p in img.points2D if p.has_point3D()]
            img_inliers.append(len(pts2d))
            for p in pts2d:
                pt3 = rec.points3D[p.point3D_id]
                proj = img.project_point(pt3.xyz)
                if proj is not None:
                    e = float(np.linalg.norm(proj - p.xy))
                    img_errs.append(e)
        cams_info = []
        for cid, cam in sorted(rec.cameras.items()):
            f_px = float(cam.params[0])
            cams_info.append({
                "camera_id": int(cid),
                "model": str(cam.model),
                "f_px": round(f_px, 3),
                "lens_mm": round(f_px * SENSOR_W_MM / WIDTH, 3),
                "cx": round(float(cam.params[1]), 2),
                "cy": round(float(cam.params[2]), 2),
            })
        m_info = {
            "model_id": int(mid),
            "num_reg_images": int(rec.num_reg_images()),
            "num_points3D": int(rec.num_points3D()),
            "src_min": min(src_nums) if src_nums else None,
            "src_max": max(src_nums) if src_nums else None,
            "t_min_sec": round(min(src_nums) / 24.0, 3) if src_nums else None,
            "t_max_sec": round(max(src_nums) / 24.0, 3) if src_nums else None,
            "mean_reproj_err_px": round(float(np.mean(img_errs)), 4) if img_errs else None,
            "median_reproj_err_px": round(float(np.median(img_errs)), 4) if img_errs else None,
            "p95_reproj_err_px": round(float(np.percentile(img_errs, 95)), 4) if img_errs else None,
            "min_inliers": int(min(img_inliers)) if img_inliers else 0,
            "median_inliers": int(np.median(img_inliers)) if img_inliers else 0,
            "cameras": cams_info[:10],
            "num_cameras": len(cams_info),
        }
        summary["models"].append(m_info)
        print(
            f"  Model {mid}: reg={m_info['num_reg_images']}/{len(frame_names)} "
            f"src={m_info['src_min']}..{m_info['src_max']} ({m_info['t_min_sec']}s..{m_info['t_max_sec']}s) "
            f"pts3D={m_info['num_points3D']} reproj mean={m_info['mean_reproj_err_px']}px "
            f"p95={m_info['p95_reproj_err_px']}px inliers min={m_info['min_inliers']} med={m_info['median_inliers']} "
            f"lens={cams_info[0]['lens_mm']}mm (f={cams_info[0]['f_px']}px)",
            flush=True,
        )

    (out_dir / "colmap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame_paths = sorted(FRAMES_DIR.glob("src_*.png"))
    assert len(frame_paths) >= 498, f"Expected >=498 frames in {FRAMES_DIR}, found {len(frame_paths)}"
    frame_names = [p.name for p in frame_paths]
    print(f"[sfm] Starting SuperPoint + LightGlue + pycolmap ({args.camera_mode}) on {len(frame_names)} frames ({device})", flush=True)

    feats = extract_features(frame_paths, device, args.force_features)
    matches = match_pairs(frame_names, feats, device, args.force_matches)
    build_colmap_db_and_solve(
        frame_names=frame_names,
        feats_by_name=feats,
        matches_list=matches,
        out_dir=OUT_DIR / args.out_subdir,
        camera_mode=args.camera_mode,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
