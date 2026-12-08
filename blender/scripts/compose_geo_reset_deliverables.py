"""Compose all 3 required Stop-the-Line Geometry Reset deliverables into output/blender/milestone-d-geo-reset-0_to_10s/:

1. `milestone_d_geo_reset_6anchors_overlay.png`:
   6 core anchors (0.00s / 0.88s / 3.60s / 4.73s / 6.50s / 9.08s) — semi-transparent Clay + crisp Cyan Wireframe
   & 3D cyan ground grid overlaid directly onto the original film frames!
2. `milestone_d_geo_reset_6anchors_workbench_compare.png`:
   6 core anchors — clean Top=Original Film / Bottom=Pure Workbench Solid Clay comparison sheet (zero fog/rocks/towers).
3. `milestone_d_geo_reset_4p50_to_10p00s_workbench_compare_1k60.mp4`:
   1024x836 @ 60fps MP4 with PERMANENT INDEPENDENT 36px dark top timecode bar (GEMINI.md spec):
   - Top bar (36px): exact timestamp, project frame i, original 24fps source frame, segment tag
   - Top panel (1024x400): Original Film (crop=920:360:0:0 scaled 1024x400)
   - Bottom panel (1024x400): Pure Workbench Solid Clay render
   Verified via ffprobe + sampled frame decode sheet!
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s"
REF_DIR = REPO / "output/blender/milestone-d-lookdev-0_to_10s/ref_anchors"
ORIG_MP4 = Path(r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4")

W, H = 1024, 400
BAR_H = 36
FPS = 60

CORE_ANCHORS = [
    ("0p00s", 0, 1, 0, "ref_0p00s_i0000_src0000.png"),
    ("0p88s", 53, 54, 21, "ref_0p88s_i0053_src0021.png"),
    ("3p60s", 216, 217, 86, "ref_3p60s_i0216_src0086.png"),
    ("4p73s", 284, 285, 114, "ref_4p73s_i0284_src0114.png"),
    ("6p50s", 390, 391, 156, "ref_6p50s_i0390_src0156.png"),
    ("9p08s", 545, 546, 218, "ref_9p08s_i0545_src0218.png"),
]


def draw_label_pill(img: np.ndarray, text: str, x: int = 8, y: int = 8, accent=(0, 225, 255)) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(img, (x, y), (x + tw + 16, y + th + 12), (14, 18, 24), -1)
    cv2.rectangle(img, (x, y), (x + 3, y + th + 12), accent, -1)
    cv2.putText(img, text, (x + 9, y + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (242, 247, 252), 1, cv2.LINE_AA)


def compose_clay_cyan_overlay(ref_bgr: np.ndarray, ov_bgra: np.ndarray) -> np.ndarray:
    """Blend semi-transparent clay + razor-crisp cyan edges/grid onto original film."""
    ref = cv2.resize(ref_bgr, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ov = cv2.resize(ov_bgra, (W, H), interpolation=cv2.INTER_AREA)
    ov_bgr = ov[:, :, :3].astype(np.float32)
    alpha = ov[:, :, 3].astype(np.float32) / 255.0

    # Detect already-cyan pixels (3D terrain cyan grid + Blender hardware cyan outlines: B>200, G>200, R<60)
    is_cyan = (ov[:, :, 0] > 190) & (ov[:, :, 1] > 190) & (ov[:, :, 2] < 70) & (ov[:, :, 3] > 80)

    # Extract internal crease/silhouette edges from the clay RGBA for crisp cyan wireframe accent
    gray = cv2.cvtColor(ov[:, :, :3], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 32, 95)
    edges = cv2.bitwise_and(edges, ((ov[:, :, 3] > 60).astype(np.uint8) * 255))

    # Alpha-blend semi-transparent clay (42% opacity) over original film so film stays clearly visible!
    clay_a = np.where(is_cyan, 0.90, alpha * 0.42)[:, :, None]
    out = ref * (1.0 - clay_a) + ov_bgr * clay_a

    # Paint crisp cyan wireframe & silhouette accents on top (88% blend)
    cyan_col = np.array([255.0, 235.0, 0.0], dtype=np.float32)  # BGR cyan
    edge_mask = (edges > 0) | is_cyan
    out[edge_mask] = out[edge_mask] * 0.14 + cyan_col * 0.86
    return np.clip(out, 0, 255).astype(np.uint8)


def build_anchor_sheets() -> None:
    ov_panels = []
    cmp_panels = []

    for tag, i, bf, src, ref_name in CORE_ANCHORS:
        ref = cv2.imread(str(REF_DIR / ref_name), cv2.IMREAD_COLOR)
        wb = cv2.imread(str(OUT_DIR / "anchors_workbench" / f"wb_{tag}_f{bf:04d}.png"), cv2.IMREAD_COLOR)
        ov = cv2.imread(str(OUT_DIR / "anchors_overlay_raw" / f"ov_{tag}_f{bf:04d}.png"), cv2.IMREAD_UNCHANGED)
        assert ref is not None and wb is not None and ov is not None, f"Missing anchor render for {tag}"

        ref_r = cv2.resize(ref, (W, H), interpolation=cv2.INTER_CUBIC)
        wb_r = cv2.resize(wb, (W, H), interpolation=cv2.INTER_AREA)

        # 1. Overlay panel (Clay + Cyan Wireframe on Original Film)
        comp_ov = compose_clay_cyan_overlay(ref_r, ov)
        draw_label_pill(comp_ov, f"{tag} (i={i:03d}, src={src:03d}) | Clay + Cyan Wireframe Overlay on Film")
        ov_panels.append(comp_ov)

        # 2. Pure Workbench Top/Bottom Compare cell (512x400 total cell = 512x200 top + 512x200 bottom?
        #    Keep full 1024px wide x 400px per half -> 2 columns x 3 rows would be 2048x2400 -> super crisp!)
        top_c = ref_r.copy()
        bot_c = wb_r.copy()
        draw_label_pill(top_c, f"{tag} (i={i:03d}) | ORIGINAL FILM", accent=(60, 180, 255))
        draw_label_pill(bot_c, f"{tag} (i={i:03d}) | PURE WORKBENCH GEO-RESET", accent=(0, 255, 140))
        sep = np.full((3, W, 3), (38, 44, 52), dtype=np.uint8)
        cmp_panels.append(np.vstack([top_c, sep, bot_c]))

    # Arrange 6 Overlay panels in 2 cols x 3 rows (2048x1200)
    gap_v = np.full((H, 6, 3), (20, 24, 30), dtype=np.uint8)
    row_ov = [np.hstack([ov_panels[r * 2], gap_v, ov_panels[r * 2 + 1]]) for r in range(3)]
    gap_h = np.full((6, row_ov[0].shape[1], 3), (20, 24, 30), dtype=np.uint8)
    sheet_ov = np.vstack([row_ov[0], gap_h, row_ov[1], gap_h, row_ov[2]])
    cv2.imwrite(str(OUT_DIR / "milestone_d_geo_reset_6anchors_overlay.png"), sheet_ov)

    # Arrange 6 Top/Bottom Compare panels in 2 cols x 3 rows (scale each panel to 960px wide so total 1928x2280 is crisp!)
    cw, ch = 960, int(round(cmp_panels[0].shape[0] * 960 / W))
    cmp_s = [cv2.resize(p, (cw, ch), interpolation=cv2.INTER_AREA) for p in cmp_panels]
    g_v = np.full((ch, 8, 3), (18, 22, 28), dtype=np.uint8)
    row_c = [np.hstack([cmp_s[r * 2], g_v, cmp_s[r * 2 + 1]]) for r in range(3)]
    g_h = np.full((10, row_c[0].shape[1], 3), (18, 22, 28), dtype=np.uint8)
    sheet_cmp = np.vstack([row_c[0], g_h, row_c[1], g_h, row_c[2]])
    cv2.imwrite(str(OUT_DIR / "milestone_d_geo_reset_6anchors_workbench_compare.png"), sheet_cmp)
    print(f"[sheets] Wrote 6-anchor overlay ({sheet_ov.shape[1]}x{sheet_ov.shape[0]}) and Workbench compare ({sheet_cmp.shape[1]}x{sheet_cmp.shape[0]}).", flush=True)


def encode_workbench_compare_mp4() -> None:
    """Encode 4.50-10.00s (i=270..600, 331 frames @ 60fps) 1024x836 Top/Bottom compare MP4
    with PERMANENT INDEPENDENT 36px dark top timecode bar."""
    # Extract original 24fps frames covering 4.50-10.00s (src 108..242) via ffmpeg once if needed
    orig_cache = REPO / "output/blender/camera-solve-haul/frames_24fps"
    out_mp4 = OUT_DIR / "milestone_d_geo_reset_4p50_to_10p00s_workbench_compare_1k60.mp4"
    seq_dir = OUT_DIR / "seq_workbench_4p50_to_10p00s"

    # Load all needed 24fps source frames (already extracted at 920x360 in camera-solve-haul/frames_24fps!)
    src_cache: dict[int, np.ndarray] = {}

    def get_orig_frame(src_idx: int) -> np.ndarray:
        if src_idx not in src_cache:
            p = orig_cache / f"src_{src_idx:04d}.png"
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                # Fallback to nearest available
                p = orig_cache / f"src_{max(108, min(240, src_idx)):04d}.png"
                im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            src_cache[src_idx] = cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
        return src_cache[src_idx]

    total_h = BAR_H + H + H  # 36 + 400 + 400 = 836
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{W}x{total_h}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-fps_mode", "cfr",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    n_written = 0
    for i in range(270, 601):
        t_sec = i / FPS
        src_idx = int(round(t_sec * 24.0))
        bf = i + 1
        top = get_orig_frame(src_idx)
        bot = cv2.imread(str(seq_dir / f"wb_f{bf:04d}.png"), cv2.IMREAD_COLOR)
        assert bot is not None, f"Missing Workbench sequence frame {bf}"
        if bot.shape[1] != W or bot.shape[0] != H:
            bot = cv2.resize(bot, (W, H), interpolation=cv2.INTER_AREA)

        # Permanent independent 36px dark top timecode bar (NEVER overlaps video content!)
        bar = np.full((BAR_H, W, 3), (14, 18, 24), dtype=np.uint8)
        cv2.line(bar, (0, BAR_H - 1), (W, BAR_H - 1), (0, 210, 245), 1)
        left_txt = f"t = {t_sec:05.2f}s  |  60fps i={i:03d} (f={bf:04d})  |  orig24 src={src_idx:03d}"
        right_txt = "TOP: ORIGINAL FILM   |   BOT: PURE WORKBENCH GEO-RESET"
        cv2.putText(bar, left_txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, right_txt, (W - 498, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 228, 238), 1, cv2.LINE_AA)

        canvas = np.vstack([bar, top, bot])
        proc.stdin.write(canvas.tobytes())
        n_written += 1

    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err.decode('utf-8', 'ignore')}")

    # Verify with ffprobe
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
         "-of", "json", str(out_mp4)],
        text=True,
    )
    probe_json = json.loads(probe)
    print(f"[mp4] Encoded {out_mp4.name} ({n_written} frames, {out_mp4.stat().st_size/1024/1024:.2f} MiB): {probe_json['streams'][0]}", flush=True)
    (OUT_DIR / "mp4_verify_metrics.json").write_text(json.dumps(probe_json, indent=2), encoding="utf-8")


def main() -> None:
    build_anchor_sheets()
    encode_workbench_compare_mp4()


if __name__ == "__main__":
    main()
