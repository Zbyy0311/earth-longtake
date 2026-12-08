"""Encode and verify the Zone 2A v2r 5.00-11.50s (390 frames @ 60fps = 6.500000s) 1K60
Top-Original-Film / Bottom-Blender-Workbench comparison MP4 WITH mandatory permanent
independent top timecode bar (1024x836: 36px dark header + 400px Original + 400px Blender)."""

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
OUT_DIR = REPO_ROOT / "output/blender/milestone-c-zone2a-v2r"
SEQ_DIR = OUT_DIR / "wb_seq_5_to_11p50s_1k60"
MP4_NAME = "zone2a_v2r_5p00_to_11p50s_workbench_compare_1k60.mp4"
SHEET_NAME = "zone2a_v2r_mp4_decode_verify_sheet.png"
METRICS_NAME = "zone2a_v2r_mp4_verify_metrics.json"

STAGE_TAG = "Zone 2A v2r"
FPS = 60
SOURCE_FPS = 24
WIDTH, HALF_HEIGHT = 1024, 400
TOP_BAR_HEIGHT = 36                  # Even height -> 1024 x 836 (100% H.264 yuv420p compatible, zero overlap)
TOTAL_HEIGHT = TOP_BAR_HEIGHT + 2 * HALF_HEIGHT
SOURCE_CROP = "920:360:0:0"
START_PROJECT_I = 300
FRAME_COUNT = 390
DURATION = Decimal("6.500000")
ANCHOR_PROJECT_INDICES = (300, 450, 510, 545, 555, 570, 612, 660)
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
    return (
        f"settb=1/{FPS},setpts='max(0,ceil((N-0.5)*{FPS}/{SOURCE_FPS}))',"
        f"fps={FPS}:round=near:start_time=0,"
        f"trim=start_frame={START_PROJECT_I}:end_frame={START_PROJECT_I + FRAME_COUNT},"
        "setpts=PTS-STARTPTS"
    )


def top_timecode_bar_filter() -> str:
    """Independent 36px dark header bar above the stacked 1024x800 panels (zero occlusion!).
    Displays per-frame synchronized:
      t=XX.XXs | fXXXX | TOP: ORIGINAL | BOTTOM: BLENDER (Zone 2A v2r)
    using exact integer-centisecond rounding of i/60 where i = START_PROJECT_I + n, frame = i + 1."""
    font_path = Path(r"C:\Windows\Fonts\consolab.ttf")
    if not font_path.is_file():
        font_path = FONT_FILE
    font_opt = f"fontfile='{ffmpeg_filter_path(font_path)}':" if font_path.is_file() else ""
    # Exact rounded centiseconds c = floor(((n + START_PROJECT_I) * 100 + 30) / 60)
    cs_expr = f"floor(((n+{START_PROJECT_I})*100+30)/60)"
    sec_expr = f"floor({cs_expr}/100)"
    frac_expr = f"mod({cs_expr},100)"
    frame_expr = f"n+{START_PROJECT_I + 1}"
    text_expr = (
        f"t=%{{eif\\:{sec_expr}\\:d\\:2}}.%{{eif\\:{frac_expr}\\:d\\:2}}s"
        f"  |  f%{{eif\\:{frame_expr}\\:d\\:4}}"
        f"  |  TOP\\: ORIGINAL | BOTTOM\\: BLENDER ({STAGE_TAG})"
    )
    return (
        f"pad={WIDTH}:{TOTAL_HEIGHT}:0:{TOP_BAR_HEIGHT}:color=0x0E131B,"
        f"drawbox=x=0:y={TOP_BAR_HEIGHT - 1}:w={WIDTH}:h=1:color=0x2E4057:t=fill,"
        f"drawtext={font_opt}text='{text_expr}':x=16:y=8:fontsize=19:fontcolor=0xFFFFFF"
    )


def encode_video(ffmpeg: str, original: Path, sequence_dir: Path, mp4: Path) -> None:
    filters = (
        f"[0:v]{source_image_filters()},{source_frame_timing_slice()}[top];"
        "[1:v]setpts=PTS-STARTPTS,format=yuv420p,setsar=1[bottom];"
        f"[top][bottom]vstack=inputs=2:shortest=1,{top_timecode_bar_filter()},format=yuv420p,setsar=1[compare]"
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
        label="Zone 2A v2r 5.00-11.50s 1K60 comparison encode with top timecode bar",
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
        label="Zone 2A v2r MP4 probe",
    )
    probe = json.loads(result.stdout)
    return probe["streams"][0], probe["format"], probe["frames"]


def select_expr(indices: tuple[int, ...]) -> str:
    return "select='" + "+".join(f"eq(n,{i})" for i in indices) + "'"


def verify_source_frame_pairing(ffmpeg: str, mp4: Path, original: Path) -> list[dict]:
    """Verify exact original-film panel pairing by cropping below the 36px top bar (y=TOP_BAR_HEIGHT)."""
    local_indices = tuple(i - START_PROJECT_I for i in ANCHOR_PROJECT_INDICES)
    native_indices = tuple(expected_source_frame(i) for i in ANCHOR_PROJECT_INDICES)
    pair_timing = f"settb=1/{FPS},setpts=N"
    filters = (
        f"[0:v]{select_expr(local_indices)},crop={WIDTH}:{HALF_HEIGHT}:0:{TOP_BAR_HEIGHT},format=yuv420p,{pair_timing}[top];"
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
        label="Zone 2A v2r top-panel timecode pairing check (y=36)",
    )
    rows = re.findall(r"^n:(\d+)\b.*?\bpsnr_avg:(\S+)", result.stdout, re.MULTILINE)
    checks = []
    for proj_i, loc_i, native, (_, val) in zip(ANCHOR_PROJECT_INDICES, local_indices, native_indices, rows):
        psnr = float(val)
        checks.append({
            "mp4_local_frame_index": loc_i,
            "project_i": proj_i,
            "t_sec": round(proj_i / FPS, 4),
            "expected_bar_timecode": f"t={proj_i / FPS:05.2f}s",
            "blender_frame": proj_i + 1,
            "expected_movie_src_frame": native,
            "top_panel_timecode_encode_psnr_db": psnr if math.isfinite(psnr) else val,
            "timecode_pairing_pass": psnr >= MIN_ENCODE_PAIRING_PSNR_DB,
        })
    return checks


def create_decode_sheet(ffmpeg: str, mp4: Path, sheet: Path, pairings: list[dict]) -> None:
    """Render decoded MP4 tiles preserving the MP4's native built-in 36px top timecode bar untouched,
    adding a bottom audit caption strip so bar synchronization is directly verifiable visually."""
    local_indices = tuple(r["mp4_local_frame_index"] for r in pairings)
    font = f"fontfile='{ffmpeg_filter_path(FONT_FILE)}':" if FONT_FILE.is_file() else ""
    tile_w, tile_h = 640, round(640 * TOTAL_HEIGHT / WIDTH)  # 640 x 522 (crisp readable native top bar!)
    cap_h = 26
    filters = [
        select_expr(local_indices),
        f"scale={tile_w}:{tile_h}:flags=lanczos",
        f"pad={tile_w}:{tile_h + cap_h}:0:0:color=0x16202C",
    ]
    for tile, r in enumerate(pairings):
        lbl = f"EXPECTED\\: {r['expected_bar_timecode']} | f{r['blender_frame']:04d} | Movie src={r['expected_movie_src_frame']:03d} | PSNR={r['top_panel_timecode_encode_psnr_db']:.2f}dB"
        filters.append(
            f"drawtext={font}text='{lbl}':x=10:y={tile_h + 6}:fontsize=13:fontcolor=0x9CE6B8:enable='eq(n,{tile})'"
        )
    filters.append(f"tile=4x2:nb_frames={len(pairings)}:margin=14:padding=14:color=0x0B0F15")
    run_command(
        [
            ffmpeg, "-nostdin", "-y", "-hide_banner", "-xerror", "-v", "error",
            "-i", str(mp4), "-vf", ",".join(filters), "-frames:v", "1", "-update", "1", str(sheet),
        ],
        label="Zone 2A v2r MP4 decode verify sheet",
    )


def main() -> None:
    args = parse_args()
    seq_count = validate_sequence(SEQ_DIR)
    original = args.original.expanduser().resolve(strict=True)
    ffmpeg = resolve_executable(args.ffmpeg, "ffmpeg")
    ffprobe = resolve_executable(args.ffprobe, "ffprobe", Path(ffmpeg).parent)
    final_mp4 = OUT_DIR / MP4_NAME
    final_sheet = OUT_DIR / SHEET_NAME

    with TemporaryDirectory(prefix=".encode-z2av2r-", dir=OUT_DIR) as staging:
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
            "dimensions_1024x836_with_36px_top_bar": (stream.get("width"), stream.get("height")) == (WIDTH, TOTAL_HEIGHT),
            "even_dimensions": (stream.get("width", 1) % 2 == 0) and (stream.get("height", 1) % 2 == 0),
            "square_pixels": stream.get("sample_aspect_ratio") == "1:1",
            "frame_rate_60_1": stream.get("r_frame_rate") == stream.get("avg_frame_rate") == f"{FPS}/1",
            "frame_count_390": len(frames) == int(stream.get("nb_frames", 0)) == FRAME_COUNT,
            "duration_6p50s": Decimal(stream.get("duration", "NaN")) == Decimal(container.get("duration", "NaN")) == DURATION,
            "exact_60hz_timestamps": len(frames) == FRAME_COUNT and all(
                int(f["best_effort_timestamp"]) * time_base == Fraction(i, FPS) for i, f in enumerate(frames)
            ),
            "full_decode_xerror": decode_ok,
            "top_panel_timecode_pairing_below_bar": all(r["timecode_pairing_pass"] for r in pairings),
        }
        metrics = {
            "mp4_path": str(final_mp4),
            "verify_sheet": str(final_sheet),
            "stage_tag": STAGE_TAG,
            "top_bar_height_px": TOP_BAR_HEIGHT,
            "time_window_sec": [5.0, 11.5],
            "sequence_frame_count": seq_count,
            "stream": stream,
            "decoded_frame_count": len(frames),
            "full_decode_zero_errors": decode_ok,
            "note_on_psnr": "Top-panel PSNR crops y=36..435 (below the independent 36px top timecode bar) to verify zero occlusion & exact film frame sync.",
            "timecode_pairing_checks": pairings,
            "checks": checks,
            "mp4_verify_pass": all(checks.values()),
            "file_size_bytes": mp4.stat().st_size,
        }
        print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
        if not metrics["mp4_verify_pass"]:
            raise RuntimeError(f"Zone 2A v2r MP4 verification failed: {checks}")
        create_decode_sheet(ffmpeg, mp4, sheet, pairings)
        mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        mp4.replace(final_mp4)
        sheet.replace(final_sheet)
        mpath.replace(OUT_DIR / METRICS_NAME)


if __name__ == "__main__":
    main()
