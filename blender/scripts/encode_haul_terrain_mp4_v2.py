"""Encode and verify the 1,515-frame Stage 2 v2 movie/Workbench comparison."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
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
OUT_DIR = REPO_ROOT / "output/blender/milestone-c-haul-terrain-layout-v2"
SEQUENCE_DIR = OUT_DIR / "wb_seq_1k60"
MP4_NAME = "haul_0_to_25p25s_workbench_compare_v2_1k60.mp4"
SHEET_NAME = "mp4_decode_verify_sheet.png"
METRICS_NAME = "mp4_verify_metrics.json"

FPS = 60
SOURCE_FPS = 24
WIDTH, HALF_HEIGHT = 1024, 400
SOURCE_CROP = "920:360:0:0"
FRAME_COUNT = 1515
DURATION = Decimal("25.250000")
ANCHOR_INDICES = (53, 284, 330, 545, 660, 750, 845, 930, 990, 1170, 1230, 1470)
MIN_PSNR_DB = 28.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--ffprobe", type=Path)
    return parser.parse_args()


def validate_sequence(sequence_dir: Path) -> int:
    expected = {f"f{number:05d}.png" for number in range(1, FRAME_COUNT + 1)}
    actual = {path.name for path in sequence_dir.glob("f*.png")}
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"{sequence_dir} must contain {FRAME_COUNT} contiguous 1-based PNG frames. "
            f"Missing {len(missing)} {missing[:8]}, extra {len(extra)} {extra[:8]}."
        )
    for name in sorted(expected):
        path = sequence_dir / name
        dimensions = read_png_dimensions(path)
        if dimensions != (WIDTH, HALF_HEIGHT):
            raise ValueError(f"{path} is {dimensions}, expected {(WIDTH, HALF_HEIGHT)}")
    return len(expected)


def source_frame_timing() -> str:
    # Native frame N first becomes nearest at ceil((N - 1/2) * 60 / 24).
    # A 1/60 time base preserves this boundary before the fps filter holds it.
    return (
        f"settb=1/{FPS},setpts='max(0,ceil((N-0.5)*{FPS}/{SOURCE_FPS}))',"
        f"fps={FPS}:round=near:start_time=0"
    )


def source_image_filters() -> str:
    return f"crop={SOURCE_CROP},scale={WIDTH}:{HALF_HEIGHT}:flags=lanczos,format=yuv420p,setsar=1"


def encode_video(ffmpeg: str, original: Path, sequence_dir: Path, mp4: Path) -> None:
    filters = (
        f"[0:v]{source_image_filters()},{source_frame_timing()}[top];"
        "[1:v]setpts=PTS-STARTPTS,format=yuv420p,setsar=1[bottom];"
        "[top][bottom]vstack=inputs=2:shortest=1,setsar=1[compare]"
    )
    run_command(
        [
            ffmpeg, "-nostdin", "-y", "-hide_banner", "-xerror", "-v", "warning",
            "-i", str(original),
            "-framerate", str(FPS), "-start_number", "1", "-i", str(sequence_dir / "f%05d.png"),
            "-filter_complex", filters, "-map", "[compare]", "-an",
            "-fps_mode", "cfr", "-r", f"{FPS}/1", "-frames:v", str(FRAME_COUNT),
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-video_track_timescale", "60000", "-movflags", "+faststart", str(mp4),
        ],
        label="Stage 2 v2 comparison encode",
    )


def probe_video(ffprobe: str, mp4: Path) -> tuple[dict, dict, list]:
    result = run_command(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_frames", "-show_streams", "-show_format",
            "-show_entries",
            (
                "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,"
                "nb_frames,duration,sample_aspect_ratio,time_base:"
                "format=duration:frame=best_effort_timestamp"
            ),
            "-of", "json", str(mp4),
        ],
        label="MP4 stream and decoded timestamp probe",
    )
    probe = json.loads(result.stdout)
    return probe["streams"][0], probe["format"], probe["frames"]


def select_filter(indices: tuple[int, ...]) -> str:
    expression = "+".join(f"eq(n,{index})" for index in indices)
    return f"select='{expression}'"


def measure_pairings(ffmpeg: str, mp4: Path, original: Path) -> list[dict]:
    native_indices = tuple(expected_source_frame(index) for index in ANCHOR_INDICES)
    pair_timing = f"settb=1/{FPS},setpts=N"
    filters = (
        f"[0:v]{select_filter(ANCHOR_INDICES)},crop={WIDTH}:{HALF_HEIGHT}:0:0,"
        f"format=yuv420p,{pair_timing}[top];"
        f"[1:v]{select_filter(native_indices)},{source_image_filters()},{pair_timing}[native];"
        "[top][native]psnr=stats_file=-:shortest=1:repeatlast=0[pair]"
    )
    result = run_command(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-xerror", "-v", "error",
            "-i", str(mp4), "-i", str(original),
            "-filter_complex", filters, "-map", "[pair]", "-fps_mode", "passthrough",
            "-frames:v", str(len(ANCHOR_INDICES)), "-f", "null", "-",
        ],
        label="12-anchor PSNR",
    )
    rows = re.findall(r"^n:(\d+)\b.*?\bpsnr_avg:(\S+)", result.stdout, re.MULTILINE)
    expected_row_numbers = list(range(1, len(ANCHOR_INDICES) + 1))
    if [int(number) for number, _ in rows] != expected_row_numbers:
        raise RuntimeError(f"Expected 12 ordered PSNR samples, got {len(rows)}: {result.stdout}")

    checks = []
    for index, native, (_, value) in zip(ANCHOR_INDICES, native_indices, rows):
        psnr = float(value)
        checks.append({
            "output_frame_number": index + 1,
            "project_frame_zero_based": index,
            "project_time_seconds": round(index / FPS, 6),
            "workbench_frame": f"f{index + 1:05d}.png",
            "expected_original_frame_zero_based": native,
            "top_vs_expected_original_psnr_db": psnr if math.isfinite(psnr) else value,
            "pairing_pass": psnr >= MIN_PSNR_DB,
        })
    return checks


def create_decode_sheet(ffmpeg: str, mp4: Path, sheet: Path, pairings: list[dict]) -> None:
    font = f"fontfile='{ffmpeg_filter_path(FONT_FILE)}':" if FONT_FILE.is_file() else ""
    filters = [
        select_filter(ANCHOR_INDICES),
        "scale=512:400:flags=lanczos",
        "pad=512:427:0:27:color=0x101722",
    ]
    for tile, row in enumerate(pairings):
        label = (
            f"{row['project_time_seconds']:.2f}s   "
            f"Blender {row['output_frame_number']:04d}   "
            f"Movie {row['expected_original_frame_zero_based']:03d}   "
            f"PSNR {row['top_vs_expected_original_psnr_db']} dB"
        )
        filters.append(
            f"drawtext={font}text='{label}':x=8:y=6:fontsize=15:"
            f"fontcolor=0xE8F4FF:enable='eq(n,{tile})'"
        )
    filters.append(f"tile=4x3:nb_frames={len(ANCHOR_INDICES)}:margin=12:padding=12:color=0x0E1218")
    run_command(
        [
            ffmpeg, "-nostdin", "-y", "-hide_banner", "-xerror", "-v", "error", "-i", str(mp4),
            "-vf", ",".join(filters), "-frames:v", "1", "-update", "1", str(sheet),
        ],
        label="12-anchor MP4 decode sheet",
    )


def main() -> None:
    args = parse_args()
    sequence_count = validate_sequence(SEQUENCE_DIR)
    original = args.original.expanduser().resolve(strict=True)
    ffmpeg = resolve_executable(args.ffmpeg, "ffmpeg")
    ffprobe = resolve_executable(args.ffprobe, "ffprobe", Path(ffmpeg).parent)
    final_mp4 = OUT_DIR / MP4_NAME
    final_sheet = OUT_DIR / SHEET_NAME

    with TemporaryDirectory(prefix=".encode-v2-", dir=OUT_DIR) as staging:
        stage = Path(staging)
        mp4, sheet, metrics_path = stage / MP4_NAME, stage / SHEET_NAME, stage / METRICS_NAME
        encode_video(ffmpeg, original, SEQUENCE_DIR, mp4)
        stream, container, frames = probe_video(ffprobe, mp4)
        decode = decode_video(ffmpeg, mp4)
        decode_ok = decode.returncode == 0 and not decode.stderr.strip()
        time_base = Fraction(stream["time_base"])
        pairings = measure_pairings(ffmpeg, mp4, original)
        checks = {
            "codec_h264": stream.get("codec_name") == "h264",
            "pix_fmt_yuv420p": stream.get("pix_fmt") == "yuv420p",
            "dimensions_1024x800": (stream.get("width"), stream.get("height")) == (WIDTH, 2 * HALF_HEIGHT),
            "square_pixels": stream.get("sample_aspect_ratio") == "1:1",
            "frame_rate_60_1": stream.get("r_frame_rate") == stream.get("avg_frame_rate") == f"{FPS}/1",
            "frame_count_1515": len(frames) == int(stream.get("nb_frames", 0)) == FRAME_COUNT,
            "duration_25p25s": Decimal(stream.get("duration", "NaN")) == Decimal(container.get("duration", "NaN")) == DURATION,
            "exact_60hz_display_timestamps": len(frames) == FRAME_COUNT and all(
                "best_effort_timestamp" in frame
                and int(frame["best_effort_timestamp"]) * time_base == Fraction(i, FPS)
                for i, frame in enumerate(frames)
            ),
            "full_decode_xerror": decode_ok,
            "sample_pairings": all(row["pairing_pass"] for row in pairings),
        }
        metrics = {
            "mp4_path": str(final_mp4),
            "verify_sheet": str(final_sheet),
            "source_movie": str(original),
            "sequence_frame_count": sequence_count,
            "stream": stream,
            "container_duration": container.get("duration"),
            "decoded_frame_count": len(frames),
            "full_decode_zero_errors": decode_ok,
            "full_decode_stderr": decode.stderr.strip(),
            "minimum_pairing_psnr_db": MIN_PSNR_DB,
            "pairing_checks": pairings,
            "checks": checks,
            "mp4_verify_pass": all(checks.values()),
            "file_size_bytes": mp4.stat().st_size,
        }
        print(json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
        if not metrics["mp4_verify_pass"]:
            raise RuntimeError(f"MP4 verification failed: {[name for name, passed in checks.items() if not passed]}")

        create_decode_sheet(ffmpeg, mp4, sheet, pairings)
        metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        mp4.replace(final_mp4)
        sheet.replace(final_sheet)
        metrics_path.replace(OUT_DIR / METRICS_NAME)


if __name__ == "__main__":
    main()
