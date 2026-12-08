r"""Compose Milestone D Geo-Reset v4.1 Deliverables into output/blender/milestone-d-geo-reset-0_to_10s-v4p1/:

1. 12-Anchor Full-Coverage Sheets (0.00 / 0.88 / 3.60 / 4.50 / 4.73 / 5.71 / 6.04 / 6.62 / 7.43 / 8.80 / 9.25 / 9.83s):
   - `milestone_d_geo_reset_v4p1_12frames_overlay.png`
   - `milestone_d_geo_reset_v4p1_12frames_workbench_compare.png`
2. 5-Frame SlagApron_v4p1 Verification Sheet (7.43 / 7.98 / 8.80 / 9.08 / 9.25s — Original vs v4 vs v4.1):
   - `slag_apron_v4p1_5frames_verify.png`
3. Standalone Locked-Camera Hero A/B Visual Sheet (4.50s & 4.73s — Original vs v4 Hero vs v4.1 Hero, Camera 100% Locked):
   - `hero_locked_cam_ab_visual.png`
4. Full 0.00-10.00s 1K60 Pure Workbench Top/Bottom Compare MP4 (unless --sheets-only):
   - `milestone_d_geo_reset_v4p1_0p00_to_10p00s_workbench_compare_1k60.mp4`
   - 1024x836 @ 60fps CFR with permanent independent 36px dark top timecode bar + 601/601 decode verify!
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
V4_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4-camv4"
OUT_DIR = REPO / "output/blender/milestone-d-geo-reset-0_to_10s-v4p1"
FRONT24 = V4_DIR / "frames_24fps_front"
MAIN24 = REPO / "output/blender/camera-solve-haul/frames_24fps"

W, H = 1024, 400
BAR_H = 36
FPS = 60

ANCHORS_12 = [
    ("0p00s",   0,   1),
    ("0p88s",  53,  54),
    ("3p60s", 216, 217),
    ("4p50s", 270, 271),
    ("4p73s", 284, 285),
    ("5p71s", 343, 344),
    ("6p04s", 362, 363),
    ("6p62s", 397, 398),
    ("7p43s", 446, 447),
    ("8p80s", 528, 529),
    ("9p25s", 555, 556),
    ("9p83s", 590, 591),
]

SLAG_5 = [
    ("7p43s", 446, 447),
    ("7p98s", 479, 480),
    ("8p80s", 528, 529),
    ("9p08s", 545, 546),
    ("9p25s", 555, 556),
]


def load_orig_src(src_idx: int) -> np.ndarray:
    src_c = max(0, min(240, src_idx))
    p = FRONT24 / f"src_{src_c:04d}.png"
    if not p.is_file():
        p = MAIN24 / f"src_{src_c:04d}.png"
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    assert im is not None, f"Missing original 24fps frame src_{src_c:04d}.png"
    return im


def draw_pill(img: np.ndarray, text: str, x: int = 8, y: int = 8, accent=(0, 225, 255)) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.rectangle(img, (x, y), (x + tw + 14, y + th + 10), (14, 18, 24), -1)
    cv2.rectangle(img, (x, y), (x + 3, y + th + 10), accent, -1)
    cv2.putText(img, text, (x + 8, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (242, 247, 252), 1, cv2.LINE_AA)


def compose_overlay(ref_bgr: np.ndarray, ov_bgra: np.ndarray) -> np.ndarray:
    ref = cv2.resize(ref_bgr, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ov = cv2.resize(ov_bgra, (W, H), interpolation=cv2.INTER_AREA)
    ov_bgr = ov[:, :, :3].astype(np.float32)
    alpha = ov[:, :, 3].astype(np.float32) / 255.0

    is_cyan = (ov[:, :, 0] > 190) & (ov[:, :, 1] > 190) & (ov[:, :, 2] < 70) & (ov[:, :, 3] > 80)
    gray = cv2.cvtColor(ov[:, :, :3], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 32, 95)
    edges = cv2.bitwise_and(edges, ((ov[:, :, 3] > 60).astype(np.uint8) * 255))

    clay_a = np.where(is_cyan, 0.85, alpha * 0.42)[:, :, None]
    out = ref * (1.0 - clay_a) + ov_bgr * clay_a
    cyan_col = np.array([255.0, 235.0, 0.0], dtype=np.float32)
    edge_mask = (edges > 0) | is_cyan
    out[edge_mask] = out[edge_mask] * 0.14 + cyan_col * 0.86
    return np.clip(out, 0, 255).astype(np.uint8)


def build_sheets() -> None:
    ov_cells, cmp_cells = [], []
    for tag, i60, bf in ANCHORS_12:
        src = int(round((i60 / FPS) * 24.0))
        ref = cv2.resize(load_orig_src(src), (W, H), interpolation=cv2.INTER_CUBIC)
        wb = cv2.imread(str(OUT_DIR / "anchors12_workbench" / f"wb_{tag}_f{bf:04d}.png"), cv2.IMREAD_COLOR)
        ov = cv2.imread(str(OUT_DIR / "anchors12_overlay_raw" / f"ov_{tag}_f{bf:04d}.png"), cv2.IMREAD_UNCHANGED)
        assert wb is not None and ov is not None, f"Missing anchor render {tag}"
        wb_r = cv2.resize(wb, (W, H), interpolation=cv2.INTER_AREA)

        comp_ov = compose_overlay(ref, ov)
        zone = "SLAG+FROZEN >=6.5s" if i60 >= 390 else ("COLMAP PnP LOCKED" if i60 >= 270 else "V4.1 SMOOTH+BACKPNP")
        draw_pill(comp_ov, f"{tag} (i={i60}, src={src}) | {zone}")
        ov_cells.append(cv2.resize(comp_ov, (640, 250), interpolation=cv2.INTER_AREA))

        top_c, bot_c = ref.copy(), wb_r.copy()
        draw_pill(top_c, f"{tag} (i={i60}, src={src}) | ORIGINAL FILM", accent=(60, 180, 255))
        draw_pill(bot_c, f"{tag} | WORKBENCH V4.1 ({zone})", accent=(0, 255, 140))
        sep = np.full((3, W, 3), (38, 44, 52), dtype=np.uint8)
        cmp_cells.append(cv2.resize(np.vstack([top_c, sep, bot_c]), (640, 502), interpolation=cv2.INTER_AREA))

    def stack_4x3(cells: list[np.ndarray]) -> np.ndarray:
        ch = cells[0].shape[0]
        gv = np.full((ch, 6, 3), (18, 22, 28), dtype=np.uint8)
        rows = [np.hstack([cells[r * 3], gv, cells[r * 3 + 1], gv, cells[r * 3 + 2]]) for r in range(4)]
        gh = np.full((6, rows[0].shape[1], 3), (18, 22, 28), dtype=np.uint8)
        out = rows[0]
        for row in rows[1:]:
            out = np.vstack([out, gh, row])
        return out

    sh_ov, sh_cmp = stack_4x3(ov_cells), stack_4x3(cmp_cells)
    cv2.imwrite(str(OUT_DIR / "milestone_d_geo_reset_v4p1_12frames_overlay.png"), sh_ov)
    cv2.imwrite(str(OUT_DIR / "milestone_d_geo_reset_v4p1_12frames_workbench_compare.png"), sh_cmp)

    # 5-frame SlagApron_v4p1 A/B sheet: Original Film | v4 (v3 terrain only) | v4.1 (v3 + SlagApron_v4p1)
    slag_rows = []
    cw, ch = 560, 219
    for tag, i60, bf in SLAG_5:
        src = int(round((i60 / FPS) * 24.0))
        ref = cv2.resize(load_orig_src(src), (cw, ch), interpolation=cv2.INTER_AREA)
        v4_wb = cv2.imread(str(V4_DIR / "seq_workbench_0p00_to_10p00s" / f"wb_f{bf:04d}.png"), cv2.IMREAD_COLOR)
        v4p1_wb = cv2.imread(str(OUT_DIR / "anchors12_workbench" / f"wb_{tag}_f{bf:04d}.png"), cv2.IMREAD_COLOR)
        v4_r = cv2.resize(v4_wb, (cw, ch), interpolation=cv2.INTER_AREA)
        v4p1_r = cv2.resize(v4p1_wb, (cw, ch), interpolation=cv2.INTER_AREA)
        draw_pill(ref, f"{tag} | ORIGINAL FILM", accent=(60, 180, 255))
        draw_pill(v4_r, f"{tag} | v4 (v3 flat terrain)", accent=(180, 180, 180))
        draw_pill(v4p1_r, f"{tag} | v4.1 (+SlagApron_v4p1)", accent=(0, 255, 140))
        gv = np.full((ch, 4, 3), (18, 22, 28), dtype=np.uint8)
        slag_rows.append(np.hstack([ref, gv, v4_r, gv, v4p1_r]))
    gh = np.full((4, slag_rows[0].shape[1], 3), (18, 22, 28), dtype=np.uint8)
    slag_sheet = slag_rows[0]
    for r in slag_rows[1:]:
        slag_sheet = np.vstack([slag_sheet, gh, r])
    cv2.imwrite(str(OUT_DIR / "slag_apron_v4p1_5frames_verify.png"), slag_sheet)

    # Standalone Locked-Camera Hero A/B visual proof (4.50s & 4.73s: Original | A: v4 Hero | B: v4.1 Hero)
    ab_rows = []
    for tag, i60, bf, note_a, note_b in [
        ("4p50s", 270, 271, "A: v4 Hero (err 228.4px)", "B: v4.1 Hero (err 2.8px, CAM LOCKED)"),
        ("4p73s", 284, 285, "A: v4 Hero (err 53.8px)",  "B: v4.1 Hero (err 0.8px, CAM LOCKED)"),
    ]:
        src = int(round((i60 / FPS) * 24.0))
        ref = cv2.resize(load_orig_src(src), (cw, ch), interpolation=cv2.INTER_AREA)
        v4_r = cv2.resize(cv2.imread(str(V4_DIR / "seq_workbench_0p00_to_10p00s" / f"wb_f{bf:04d}.png")), (cw, ch), interpolation=cv2.INTER_AREA)
        v4p1_r = cv2.resize(cv2.imread(str(OUT_DIR / "anchors12_workbench" / f"wb_{tag}_f{bf:04d}.png")), (cw, ch), interpolation=cv2.INTER_AREA)
        draw_pill(ref, f"{tag} | ORIGINAL FILM", accent=(60, 180, 255))
        draw_pill(v4_r, f"{tag} | {note_a}", accent=(80, 120, 255))
        draw_pill(v4p1_r, f"{tag} | {note_b}", accent=(0, 255, 140))
        gv = np.full((ch, 4, 3), (18, 22, 28), dtype=np.uint8)
        ab_rows.append(np.hstack([ref, gv, v4_r, gv, v4p1_r]))
    ab_sheet = np.vstack([ab_rows[0], np.full((4, ab_rows[0].shape[1], 3), (18, 22, 28), dtype=np.uint8), ab_rows[1]])
    cv2.imwrite(str(OUT_DIR / "hero_locked_cam_ab_visual.png"), ab_sheet)
    print(f"[sheets-v4p1] Saved 12-anchor overlay/compare, 5-frame SlagApron verify & Locked-Cam Hero A/B visual!", flush=True)


def build_mp4() -> None:
    out_mp4 = OUT_DIR / "milestone_d_geo_reset_v4p1_0p00_to_10p00s_workbench_compare_1k60.mp4"
    seq_dir = OUT_DIR / "seq_workbench_0p00_to_10p00s"
    src_cache: dict[int, np.ndarray] = {}

    def get_orig(src_idx: int) -> np.ndarray:
        if src_idx not in src_cache:
            src_cache[src_idx] = cv2.resize(load_orig_src(src_idx), (W, H), interpolation=cv2.INTER_CUBIC)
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

    for i in range(0, 601):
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
        right_txt = "TOP: ORIGINAL FILM  |  BOT: WORKBENCH V4.1 (+SlagApron)"
        cv2.putText(bar, left_txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, right_txt, (W - 515, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 228, 238), 1, cv2.LINE_AA)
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
    assert n_dec == 601, f"Expected 601 decoded frames, got {n_dec}"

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
        "PASS": (n_dec == 601 and min_mean > 20.0),
    }
    (OUT_DIR / "mp4_v4p1_full_decode_verify.json").write_text(json.dumps(verify, indent=2), encoding="utf-8")
    print(f"[mp4-v4p1] Verified {out_mp4.name}: {verify}", flush=True)


def main() -> None:
    build_sheets()
    if "--sheets-only" not in sys.argv:
        build_mp4()


if __name__ == "__main__":
    main()
