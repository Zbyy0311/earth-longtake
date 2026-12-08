"""Encode and verify the Zone 2A 5.00-11.50s (390 frames @ 60fps = 6.500000s) 1K60
Top-Original-Film / Bottom-Blender-Workbench comparison MP4."""

from __future__ import annotations

import argparse
from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

from encode_haul_terrain_mp4 import (
    DEFAULT_ORIGINAL,
    FONT_FILE,
    decode_video,
    expected_source_frame,
    ffmpeg_filter_path,
    read_png_dimensions,
    resolve_executable,
    run_command,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "output/blender/milestone-c-zone2a"
SEQ_DIR = OUT_DIR / "wb_seq_5_to_11p50s_1k60"
MP4_NAME = "zone2a_5p00_to_11p50s_workbench_compare_1k60.mp4"
SHEET_NAME = "zone2a_mp4_decode_verify_sheet.png"
METRICS_NAME = "zone2a_mp4_verify_metrics.json"

FPS = 60
SOURCE_FPS = 24
WIDTH, HALF_HEIGHT = 1024, 400
SOURCE_CROP = "920:360:0:0"
START_PROJECT_I = 300               # 5.000000s (Blender frame 301)
FRAME_COUNT = 390                   # 6.500000s -> i in [300, 690) (5.00s - 11.50s)
DURATION = Decimal("6.500000")
# 7 Zone 2A anchors + 5.50s in global project indices
ANCHOR_PROJECT_INDICES = (330, 390, 450, 510, 545, 555, 612, 660)
MIN_ENCODE_PAIRING_PSNR_DB = 28.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--ffprobe", type=Path)
    return parser.parse_args()


def validate_sequence(sequence_dir: Path) -> int:
    start_f = START_PROJECT_I + 1
    end_f = START_PROJECT_I + FRAME_COUNT
    expected = {f"f{n:05d}.png" for n in range(start_f, end_f + 1)}
    actual = {p.name for p in sequence_dir.glob("f*.png")}
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Expected {FRAME_COUNT} frames f{start_f:05d}..f{end_f:05d}; missing={missing[:6]} extra={extra[:6]}")
    for name in (f"f{start_f:05d}.png", f"f{(start_f + end_f)//2:05d}.png", f"f{end_f:05d}.png"):
        dims = read_png_dimensions(sequence_dir / name)
        if dims != (WIDTH, HALF_HEIGHT):
            raise ValueError(f"{name} has size {dims}, expected {(WIDTH, HALF_HEIGHT)}")
    return len(expected)


def source_image_filters() -> str:
    return f"crop={SOURCE_CROP},scale={WIDTH}:{HALF_HEIGHT}:flags=lanczos,format=yuv420p,setsar=1"


def source_frame_timing_slice() -> str:
    # Exact same global 24->60 nearest-frame cadence as full 0-25.25s encode, then sliced to [300, 690)!
    return (
        f"settb=1/{FPS},setpts='max(0,ceil((N-0.5)*{FPS}/{SOURCE_FPS}))',"
        f"fps={FPS}:round=near:start_time=0,"
        f"trim=start_frame={START_PROJECT_I}:end_frame={START_PROJECT_I + FRAME_COUNT},"
        "setpts=PTS-STARTPTS"
    )


def encode_video(ffmpeg: str, original: Path, sequence_dir: Path, mp4: Path) -> None:
    filters = (
        f"[0:v]{source_image_filters()},{source_frame_timing_slice()}[top];"
        "[1:v]setpts=PTS-STARTPTS,format=yuv420p,setsar=1[bottom];"
        "[top][bottom]vstack=inputs=2:shortest=1,setsar=1[compare]"
    )
    run_command(
        [
            ffmpeg, "-nostdin", "-y", "-hide_banner", "-xerror", "-v", "warning",
            "-i", str(original),
            "-framerate", str(FPS), "-start_number", str(START_PROJECT_I + 1),
            "-i", str(sequence_dir / "f%05d.png"),
            "-filter_complex", filters, "-map", "[compare]", "-an",
            "-fps_mode", "cfr", "-r", f"{FPS}/1", "-frames:v", str(FRAME_COUNT),
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-video_track_timescale", "60000", "-movflags", "+faststart", str(mp4),
        ],
        label="Zone 2A 5.00-11.50s 1K60 comparison encode",
    )


def probe_video(ffprobe: str, mp4: Path):
    result = run_command(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_frames", "-show_streams", "-show_format",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,sample_aspect_ratio,time_base:format=duration:frame=best_effort_timestamp",
            "-of", "json", str(mp4),
        ],
        label="Zone 2A MP4 probe",
    )
    probe = json.loads(result.stdout)
    return probe["streams"][0], probe["format"], probe["frames"]


def select_expr(indices: tuple[int, ...]) -> str:
    return "select='" + "+".join(f"eq(n,{i})" for i in indices) + "'"


def verify_source_frame_pairing(ffmpeg: str, mp4: Path, original: Path) -> list[dict]:
    """Verify ONLY that the top panel of the MP4 decoded the exact expected original-film frame index
    (NOT a measure of visual similarity between Blender and film!)."""
    local_indices = tuple(i - START_PROJECT_I for i in ANCHOR_PROJECT_INDICES)
    native_indices = tuple(expected_source_frame(i) for i in ANCHOR_PROJECT_INDICES)
    pair_timing = f"settb=1/{FPS},setpts=N"
    filters = (
        f"[0:v]{select_expr(local_indices)},crop={WIDTH}:{HALF_HEIGHT}:0:0,format=yuv420p,{pair_timing}[top];"
        f"[1:v]{select_expr(native_indices)},{source_image_filters()},{pair_timing}[native];"
        "[top][native]psnr=stats_file=-:shortest=1:repeatlast=0[pair]"
    )
    result = run_command(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-xerror", "-v", "error",
            "-i", str(mp4), "-i", str(original),
            "-filter_complex", filters, "-map", "[pair]", "-fps_mode", "passthrough",
            "-frames:v", str(len(ANCHOR_PROJECT_INDICES)), "-f", "null", "-",
        ],
        label="Zone 2A top-panel timecode pairing check",
    )
    rows = re.findall(r"^n:(\d+)\b.*?\bpsnr_avg:(\S+)", result.stdout, re.MULTILINE)
    checks = []
    for proj_i, loc_i, native, (_, val) in zip(ANCHOR_PROJECT_INDICES, local_indices, native_indices, rows):
        psnr = float(val)
        checks.append({
            "mp4_local_frame_index": loc_i,
            "project_i": proj_i,
            "t_sec": round(proj_i / FPS, 4),
            "blender_frame": proj_i + 1,
            "expected_movie_src_frame": native,
            "top_panel_timecode_encode_psnr_db": psnr if math.isfinite(psnr) else val,
            "timecode_pairing_pass": psnr >= MIN_ENCODE_PAIRING_PSNR_DB,
        })
    return checks


def create_decode_sheet(ffmpeg: str, mp4: Path, sheet: Path, pairings: list[dict]) -> None:
    local_indices = tuple(r["mp4_local_frame_index"] for r in pairings)
    font = f"fontfile='{ffmpeg_filter_path(FONT_FILE)}':" if FONT_FILE.is_file() else ""
    filters = [
        select_expr(local_indices),
        "scale=512:400:flags=lanczos",
        "pad=512:426:0:26:color=0x101722",
    ]
    for tile, r in enumerate(pairings):
        lbl = f"{r['t_sec']:.2f}s  Blender {r['blender_frame']:04d}  Movie {r['expected_movie_src_frame']:03d}"
        filters.append(f"drawtext={font}text='{lbl}':x=8:y=5:fontsize=15:fontcolor=0xE8F4FF:enable='eq(n,{tile})'")
    filters.append(f"tile=4x2:nb_frames={len(pairings)}:margin=12:padding=12:color=0x0E1218")
    run_command(
        [
            ffmpeg, "-nostdin", "-y", "-hide_banner", "-xerror", "-v", "error",
            "-i", str(mp4), "-vf", ",".join(filters), "-frames:v", "1", "-update", "1", str(sheet),
        ],
        label="Zone 2A MP4 decode sheet",
    )


def main() -> None:
    args = parse_args()
    seq_count = validate_sequence(SEQ_DIR)
    original = args.original.expanduser().resolve(strict=True)
    ffmpeg = resolve_executable(args.ffmpeg, "ffmpeg")
    ffprobe = resolve_executable(args.ffprobe, "ffprobe", Path(ffmpeg).parent)
    final_mp4 = OUT_DIR / MP4_NAME
    final_sheet = OUT_DIR / SHEET_NAME

    with TemporaryDirectory(prefix=".encode-z2a-", dir=OUT_DIR) as staging:
        stage = Path(staging)
        mp4, sheet, mpath = stage / MP4_NAME, stage / SHEET_NAME, stage / METRICS_NAME
        encode_video(ffmpeg, original, SEQ_DIR, mp4)
        stream, container, frames = probe_video(ffprobe, mp4)
        decode = decode_video(ffmpeg, mp4)
        decode_ok = decode.returncode == 0 and not decode.stderr.strip()
        time_base = Fraction(stream["time_base"])
        pairings = verify_source_frame_pairing(ffmpeg, mp4, original)
        checks = {
            "codec_h264": stream.get("codec_name") == "h264",
            "pix_fmt_yuv420p": stream.get("pix_fmt") == "yuv420p",
            "dimensions_1024x800": (stream.get("width"), stream.get("height")) == (WIDTH, 2 * HALF_HEIGHT),
            "square_pixels": stream.get("sample_aspect_ratio") == "1:1",
            "frame_rate_60_1": stream.get("r_frame_rate") == stream.get("avg_frame_rate") == f"{FPS}/1",
            "frame_count_390": len(frames) == int(stream.get("nb_frames", 0)) == FRAME_COUNT,
            "duration_6p50s": Decimal(stream.get("duration", "NaN")) == Decimal(container.get("duration", "NaN")) == DURATION,
            "exact_60hz_timestamps": len(frames) == FRAME_COUNT and all(
                int(f["best_effort_timestamp"]) * time_base == Fraction(i, FPS) for i, f in enumerate(frames)
            ),
            "full_decode_xerror": decode_ok,
            "top_panel_timecode_pairing": all(r["timecode_pairing_pass"] for r in pairings),
        }
        metrics = {
            "mp4_path": str(final_mp4),
            "verify_sheet": str(final_sheet),
            "time_window_sec": [5.0, 11.5],
            "sequence_frame_count": seq_count,
            "stream": stream,
            "decoded_frame_count": len(frames),
            "full_decode_zero_errors": decode_ok,
            "note_on_psnr": "Top-panel PSNR verifies ONLY exact original-film timecode pairing & H.264 encode integrity, NOT Blender-vs-film visual similarity.",
            "timecode_pairing_checks": pairings,
            "checks": checks,
            "mp4_verify_pass": all(checks.values()),
            "file_size_bytes": mp4.stat().st_size,
        }
        print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
        if not metrics["mp4_verify_pass"]:
            raise RuntimeError(f"Zone 2A MP4 verification failed: {checks}")
        create_decode_sheet(ffmpeg, mp4, sheet, pairings)
        mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        mp4.replace(final_mp4)
        sheet.replace(final_sheet)
        mpath.replace(OUT_DIR / METRICS_NAME)


if __name__ == "__main__":
    main()
