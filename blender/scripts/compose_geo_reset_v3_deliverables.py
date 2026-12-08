"""Compose all 3 Milestone D Geo-Reset v3 deliverables into output/blender/milestone-d-geo-reset-0_to_10s-v3/:

1. `hero_steady_pace_kinematics_and_3frames_v3.png`:
   Top = Hero 4.50-7.50s velocity/acceleration/yaw-rate physical curves (from solve_geo_reset_v3.py);
   Bottom = 3-column 6.03s / 6.25s / 6.48s steady-pace tower-pass Original vs Pure Workbench comparison!
2. `milestone_d_geo_reset_v3_6frames_workbench_compare.png` AND `milestone_d_geo_reset_v3_6frames_overlay.png`:
   3x2 grid of ALL 6 late-segment verification timestamps:
   7.43s / 7.98s / 8.80s / 9.08s / 9.25s / 9.83s
   (Pure Solid Workbench Top/Bottom Compare + Semi-Transparent Clay/Cyan Wireframe Overlay with terrain ridge contours!)
3. `milestone_d_geo_reset_v3_4p50_to_10p00s_workbench_compare_1k60.mp4`:
   1024x836 @ 60fps CFR MP4 with permanent independent 36px dark top timecode bar + full-frame 331/331 decode verification!
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v3"
FRAMES24 = REPO / "output/blender/camera-solve-haul/frames_24fps"

W, H = 1024, 400
BAR_H = 36
FPS = 60

HERO_3 = [
    ("6p03s", 362, 363),
    ("6p25s", 375, 376),
    ("6p48s", 389, 390),
]

LATE_6 = [
    ("7p43s", 446, 447),
    ("7p98s", 479, 480),
    ("8p80s", 528, 529),
    ("9p08s", 545, 546),
    ("9p25s", 555, 556),
    ("9p83s", 590, 591),
]


def draw_pill(img: np.ndarray, text: str, x: int = 8, y: int = 8, accent=(0, 225, 255)) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.rectangle(img, (x, y), (x + tw + 14, y + th + 10), (14, 18, 24), -1)
    cv2.rectangle(img, (x, y), (x + 3, y + th + 10), accent, -1)
    cv2.putText(img, text, (x + 8, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (242, 247, 252), 1, cv2.LINE_AA)


def draw_ridge_curve(img: np.ndarray, uv_pts: list[list[float]], color=(40, 110, 255)) -> None:
    if len(uv_pts) < 2:
        return
    h, w = img.shape[:2]
    pts = np.array([[int(round(u * w)), int(round(v * h))] for u, v in uv_pts], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=False, color=(0, 0, 0), thickness=4, lineType=cv2.LINE_AA)
    cv2.polylines(img, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)


def compose_overlay(ref_bgr: np.ndarray, ov_bgra: np.ndarray) -> np.ndarray:
    ref = cv2.resize(ref_bgr, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ov = cv2.resize(ov_bgra, (W, H), interpolation=cv2.INTER_AREA)
    ov_bgr = ov[:, :, :3].astype(np.float32)
    alpha = ov[:, :, 3].astype(np.float32) / 255.0

    is_cyan = (ov[:, :, 0] > 190) & (ov[:, :, 1] > 190) & (ov[:, :, 2] < 70) & (ov[:, :, 3] > 80)
    gray = cv2.cvtColor(ov[:, :, :3], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 32, 95)
    edges = cv2.bitwise_and(edges, ((ov[:, :, 3] > 60).astype(np.uint8) * 255))

    clay_a = np.where(is_cyan, 0.88, alpha * 0.42)[:, :, None]
    out = ref * (1.0 - clay_a) + ov_bgr * clay_a
    cyan_col = np.array([255.0, 235.0, 0.0], dtype=np.float32)
    edge_mask = (edges > 0) | is_cyan
    out[edge_mask] = out[edge_mask] * 0.14 + cyan_col * 0.86
    return np.clip(out, 0, 255).astype(np.uint8)


def build_deliverable_1_hero_sheet() -> None:
    kin = cv2.imread(str(OUT_DIR / "hero_kinematics_4p50_to_7p50s.png"), cv2.IMREAD_COLOR)
    assert kin is not None, "Missing hero_kinematics_4p50_to_7p50s.png"

    pairs = []
    for tag, i60, bf in HERO_3:
        src = int(round((i60 / FPS) * 24.0))
        ref = cv2.imread(str(FRAMES24 / f"src_{src:04d}.png"), cv2.IMREAD_COLOR)
        wb = cv2.imread(str(OUT_DIR / "anchors_workbench" / f"wb_{tag}_f{bf:04d}.png"), cv2.IMREAD_COLOR)
        assert ref is not None and wb is not None, f"Missing Hero frame {tag}"
        ref_r = cv2.resize(ref, (W, H), interpolation=cv2.INTER_CUBIC)
        wb_r = cv2.resize(wb, (W, H), interpolation=cv2.INTER_AREA)
        draw_pill(ref_r, f"{tag} (i={i60}, src={src}) | ORIGINAL FILM", accent=(60, 180, 255))
        draw_pill(wb_r, f"{tag} (i={i60}) | WORKBENCH V3 (STEADY PACE)", accent=(0, 255, 140))
        sep = np.full((3, W, 3), (38, 44, 52), dtype=np.uint8)
        pair = np.vstack([ref_r, sep, wb_r])
        pairs.append(cv2.resize(pair, (640, 502), interpolation=cv2.INTER_AREA))

    gv = np.full((pairs[0].shape[0], 6, 3), (18, 22, 28), dtype=np.uint8)
    strip = np.hstack([pairs[0], gv, pairs[1], gv, pairs[2]])
    target_w = strip.shape[1]
    kin_h = int(round(kin.shape[0] * (target_w / kin.shape[1])))
    kin_r = cv2.resize(kin, (target_w, kin_h), interpolation=cv2.INTER_AREA)
    gh = np.full((8, target_w, 3), (18, 22, 28), dtype=np.uint8)
    combined = np.vstack([kin_r, gh, strip])
    out_p = OUT_DIR / "hero_steady_pace_kinematics_and_3frames_v3.png"
    cv2.imwrite(str(out_p), combined)
    print(f"[deliv1-v3] Saved {out_p.name} ({combined.shape[1]}x{combined.shape[0]})", flush=True)


def build_deliverable_2_late_6frames() -> None:
    ridges = json.loads((OUT_DIR / "terrain_ridge_polylines_v3.json").read_text(encoding="utf-8"))
    ov_cells = []
    cmp_cells = []

    for tag, i60, bf in LATE_6:
        src = int(round((i60 / FPS) * 24.0))
        ref = cv2.imread(str(FRAMES24 / f"src_{src:04d}.png"), cv2.IMREAD_COLOR)
        wb = cv2.imread(str(OUT_DIR / "anchors_workbench" / f"wb_{tag}_f{bf:04d}.png"), cv2.IMREAD_COLOR)
        ov = cv2.imread(str(OUT_DIR / "anchors6_overlay_raw" / f"ov_{tag}_f{bf:04d}.png"), cv2.IMREAD_UNCHANGED)
        assert ref is not None and wb is not None and ov is not None, f"Missing late frame {tag}"

        ref_r = cv2.resize(ref, (W, H), interpolation=cv2.INTER_CUBIC)
        wb_r = cv2.resize(wb, (W, H), interpolation=cv2.INTER_AREA)

        comp_ov = compose_overlay(ref_r, ov)
        if tag in ridges:
            draw_ridge_curve(comp_ov, ridges[tag], color=(0, 80, 255))
            draw_ridge_curve(wb_r, ridges[tag], color=(0, 80, 255))
        draw_pill(comp_ov, f"{tag} (i={i60}, src={src}) | Overlay + Ridge" if tag in ridges else f"{tag} (i={i60}, src={src}) | Clay+Cyan Overlay")
        ov_cells.append(cv2.resize(comp_ov, (768, 300), interpolation=cv2.INTER_AREA))

        top_c = ref_r.copy()
        bot_c = wb_r.copy()
        draw_pill(top_c, f"{tag} (i={i60}) | ORIGINAL FILM", accent=(60, 180, 255))
        draw_pill(bot_c, f"{tag} (i={i60}) | WORKBENCH V3" + (" + RIDGE" if tag in ridges else ""), accent=(0, 255, 140))
        sep = np.full((3, W, 3), (38, 44, 52), dtype=np.uint8)
        pair = np.vstack([top_c, sep, bot_c])
        cmp_cells.append(cv2.resize(pair, (768, 602), interpolation=cv2.INTER_AREA))

    def stack_2x3(cells: list[np.ndarray]) -> np.ndarray:
        ch = cells[0].shape[0]
        gv = np.full((ch, 6, 3), (18, 22, 28), dtype=np.uint8)
        r0 = np.hstack([cells[0], gv, cells[1], gv, cells[2]])
        r1 = np.hstack([cells[3], gv, cells[4], gv, cells[5]])
        gh = np.full((6, r0.shape[1], 3), (18, 22, 28), dtype=np.uint8)
        return np.vstack([r0, gh, r1])

    sh_ov = stack_2x3(ov_cells)
    sh_cmp = stack_2x3(cmp_cells)
    cv2.imwrite(str(OUT_DIR / "milestone_d_geo_reset_v3_6frames_overlay.png"), sh_ov)
    cv2.imwrite(str(OUT_DIR / "milestone_d_geo_reset_v3_6frames_workbench_compare.png"), sh_cmp)
    print(f"[deliv2-v3] Saved 6-frame overlay ({sh_ov.shape[1]}x{sh_ov.shape[0]}) & Workbench compare ({sh_cmp.shape[1]}x{sh_cmp.shape[0]})", flush=True)


def build_deliverable_3_mp4() -> None:
    out_mp4 = OUT_DIR / "milestone_d_geo_reset_v3_4p50_to_10p00s_workbench_compare_1k60.mp4"
    seq_dir = OUT_DIR / "seq_workbench_4p50_to_10p00s"
    src_cache: dict[int, np.ndarray] = {}

    def get_orig(src_idx: int) -> np.ndarray:
        if src_idx not in src_cache:
            p = FRAMES24 / f"src_{max(108, min(240, src_idx)):04d}.png"
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            src_cache[src_idx] = cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
        return src_cache[src_idx]

    total_h = BAR_H + H + H  # 836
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

    for i in range(270, 601):
        t_sec = i / FPS
        src_idx = int(round(t_sec * 24.0))
        bf = i + 1
        top = get_orig(src_idx)
        bot = cv2.imread(str(seq_dir / f"wb_f{bf:04d}.png"), cv2.IMREAD_COLOR)
        assert bot is not None, f"Missing sequence frame {bf}"
        if bot.shape[1] != W or bot.shape[0] != H:
            bot = cv2.resize(bot, (W, H), interpolation=cv2.INTER_AREA)

        bar = np.full((BAR_H, W, 3), (14, 18, 24), dtype=np.uint8)
        cv2.line(bar, (0, BAR_H - 1), (W, BAR_H - 1), (0, 210, 245), 1)
        left_txt = f"t = {t_sec:05.2f}s  |  60fps i={i:03d} (f={bf:04d})  |  orig24 src={src_idx:03d}"
        right_txt = "TOP: ORIGINAL FILM   |   BOT: WORKBENCH GEO-RESET V3"
        cv2.putText(bar, left_txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, right_txt, (W - 498, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 228, 238), 1, cv2.LINE_AA)
        proc.stdin.write(np.vstack([bar, top, bot]).tobytes())

    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode('utf-8', 'ignore')}")

    cap = cv2.VideoCapture(str(out_mp4))
    n_dec = 0
    min_mean = 1e9
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        n_dec += 1
        m = float(fr.mean())
        if m < min_mean:
            min_mean = m
    cap.release()
    assert n_dec == 331, f"Expected 331 decoded frames, got {n_dec}"

    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
         "-of", "json", str(out_mp4)],
        text=True,
    ))
    verify = {
        "stream": probe["streams"][0],
        "decoded_frames": n_dec,
        "min_frame_luma_mean": round(min_mean, 2),
        "file_mib": round(out_mp4.stat().st_size / 1024 / 1024, 2),
        "PASS": (n_dec == 331 and min_mean > 40.0),
    }
    (OUT_DIR / "mp4_v3_full_decode_verify.json").write_text(json.dumps(verify, indent=2), encoding="utf-8")
    print(f"[deliv3-v3] Verified {out_mp4.name}: {verify}", flush=True)


def main() -> None:
    build_deliverable_1_hero_sheet()
    build_deliverable_2_late_6frames()
    build_deliverable_3_mp4()


if __name__ == "__main__":
    main()
