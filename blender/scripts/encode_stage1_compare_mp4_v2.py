"""Encode and verify the Milestone C Stage 1 Layout v2 comparison clip."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "blender" / "milestone-c-stage1-layout-v2"
DEFAULT_SEQUENCE_NAME = "wb_seq_1k60"
DEFAULT_MP4_NAME = "stage1_0_to_6s_workbench_compare_v2_1k60.mp4"
DEFAULT_ORIGINAL = Path(
    r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4"
)

WIDTH = 1024
TOP_HEIGHT = 400
OUTPUT_HEIGHT = 800
FPS = 60
SOURCE_FPS = 24
FRAME_COUNT = 360
SOURCE_CROP = "920:360:0:0"
PAIRING_OUTPUT_FRAME_NUMBERS = (1, 54, 107, 178, 187, 217, 233, 285, 300, 360)
MIN_PAIRING_PSNR_DB = 28.0
FONT_FILE = Path(r"C:\Windows\Fonts\consola.ttf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Encode the 0.00-6.00s 1024x800 Stage 1 v2 comparison and verify "
            "its frame pairing and decoded output."
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--seq-dir",
        type=Path,
        default=None,
        help="Workbench frame directory (default: <out>/wb_seq_1k60)",
    )
    parser.add_argument(
        "--mp4-out",
        type=Path,
        default=None,
        help=f"Comparison MP4 path (default: <out>/{DEFAULT_MP4_NAME})",
    )
    parser.add_argument(
        "--original",
        type=Path,
        default=DEFAULT_ORIGINAL,
        help="Original movie MP4 used by the v1 encoder",
    )
    parser.add_argument("--ffmpeg", type=Path, default=None, help="Explicit ffmpeg.exe path")
    parser.add_argument("--ffprobe", type=Path, default=None, help="Explicit ffprobe.exe path")
    return parser.parse_args()


def absolute(path: Path) -> Path:
    return path.expanduser().resolve()


def resolve_executable(explicit: Path | None, name: str, sibling_dir: Path | None = None) -> str:
    if explicit is not None:
        candidate = absolute(explicit)
        if not candidate.is_file():
            raise FileNotFoundError(f"{name} executable does not exist: {candidate}")
        return str(candidate)

    found = shutil.which(name)
    if found:
        return found

    if sibling_dir is not None:
        sibling = sibling_dir / f"{name}.exe"
        if sibling.is_file():
            return str(sibling)

    raise FileNotFoundError(
        f"Could not find {name}. Add it to PATH or pass --{name} with its full path."
    )


def run_command(command: list[str], *, label: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit code {result.returncode}\n"
            f"Command: {subprocess.list2cmdline(command)}\n"
            f"{result.stderr.strip()}"
        )
    return result


def expected_source_frame(output_frame_index: int) -> int:
    """Map t=i/60 to the nearest zero-based 24 fps source frame."""
    return (output_frame_index * SOURCE_FPS + FPS // 2) // FPS


def read_png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as image_file:
        header = image_file.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Not a valid PNG header: {path}")
    return struct.unpack(">II", header[16:24])


def validate_sequence(sequence_dir: Path) -> list[Path]:
    if not sequence_dir.is_dir():
        raise FileNotFoundError(f"Missing Workbench sequence directory: {sequence_dir}")

    expected_names = [f"f{frame_number:05d}.png" for frame_number in range(1, FRAME_COUNT + 1)]
    actual_names = sorted(path.name for path in sequence_dir.glob("f*.png"))
    if actual_names != expected_names:
        actual_set = set(actual_names)
        expected_set = set(expected_names)
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        details = []
        if missing:
            details.append(f"missing {len(missing)} frame(s), first: {missing[:8]}")
        if extra:
            details.append(f"unexpected {len(extra)} f*.png file(s), first: {extra[:8]}")
        raise ValueError(
            f"Expected exactly 360 contiguous frames f00001.png..f00360.png in "
            f"{sequence_dir}; " + "; ".join(details)
        )

    paths = [sequence_dir / name for name in expected_names]
    for path in paths:
        dimensions = read_png_dimensions(path)
        if dimensions != (WIDTH, TOP_HEIGHT):
            raise ValueError(
                f"Expected {WIDTH}x{TOP_HEIGHT} PNG, found {dimensions[0]}x{dimensions[1]}: {path}"
            )
    return paths


def make_encode_filter() -> str:
    return (
        # Retimestamp each decoded source frame to the first 60 fps sample that
        # rounds to it. This avoids fps-filter frame holds drifting by one frame.
        "[0:v]setpts=ceil(max(0\\,N*2.5-1.25))/(60*TB),"
        f"crop={SOURCE_CROP},"
        "fps=60:round=near:start_time=0,"
        "trim=start_frame=0:end_frame=360,setpts=PTS-STARTPTS,"
        "scale=1024:400:flags=lanczos,setsar=1[top];"
        "[1:v]setpts=PTS-STARTPTS,setsar=1[bottom];"
        "[top][bottom]vstack=inputs=2,setsar=1[v]"
    )


def encode_video(ffmpeg: str, original: Path, sequence_dir: Path, mp4_out: Path) -> None:
    filter_complex = make_encode_filter()
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-v",
        "warning",
        "-i",
        str(original),
        "-framerate",
        str(FPS),
        "-start_number",
        "1",
        "-i",
        str(sequence_dir / "f%05d.png"),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-an",
        "-r",
        f"{FPS}/1",
        "-frames:v",
        str(FRAME_COUNT),
        "-t",
        "6",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4_out),
    ]
    print("[encode] Creating the clean 1024x800 v2 comparison", flush=True)
    run_command(command, label="FFmpeg encode")


def probe_video(ffprobe: str, mp4_out: Path) -> dict:
    command = [
        ffprobe,
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,duration,sample_aspect_ratio",
        "-of",
        "json",
        str(mp4_out),
    ]
    result = run_command(command, label="ffprobe")
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise RuntimeError(f"ffprobe found no video stream in {mp4_out}")
    return streams[0]


def decode_video(ffmpeg: str, mp4_out: Path) -> subprocess.CompletedProcess[str]:
    command = [
        ffmpeg,
        "-hide_banner",
        "-xerror",
        "-v",
        "error",
        "-i",
        str(mp4_out),
        "-map",
        "0:v:0",
        "-f",
        "null",
        "-",
    ]
    return run_command(command, label="full decode", check=False)


def measure_pairing_psnr(
    ffmpeg: str,
    mp4_out: Path,
    original: Path,
    output_frame_index: int,
    source_frame_index: int,
) -> float:
    filter_complex = (
        f"[0:v]select=eq(n\\,{output_frame_index}),"
        "crop=1024:400:0:0,format=yuv420p,setpts=PTS-STARTPTS[top];"
        f"[1:v]select=eq(n\\,{source_frame_index}),"
        f"crop={SOURCE_CROP},scale=1024:400:flags=lanczos,"
        "format=yuv420p,setpts=PTS-STARTPTS[reference];"
        "[top][reference]psnr=shortest=1[pair]"
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-v",
        "info",
        "-i",
        str(mp4_out),
        "-i",
        str(original),
        "-filter_complex",
        filter_complex,
        "-map",
        "[pair]",
        "-frames:v",
        "1",
        "-f",
        "null",
        "-",
    ]
    result = run_command(command, label=f"pairing check for output frame {output_frame_index + 1}")
    matches = re.findall(r"average:([+-]?(?:\d+(?:\.\d*)?|\.\d+|inf|nan))", result.stderr, re.IGNORECASE)
    if not matches:
        raise RuntimeError(
            f"FFmpeg did not report PSNR for output frame {output_frame_index + 1}\n"
            f"{result.stderr.strip()}"
        )
    return float(matches[-1])


def verify_sample_pairings(ffmpeg: str, mp4_out: Path, original: Path) -> list[dict]:
    checks = []
    for output_frame_number in PAIRING_OUTPUT_FRAME_NUMBERS:
        output_index = output_frame_number - 1
        source_index = expected_source_frame(output_index)
        psnr_db = measure_pairing_psnr(ffmpeg, mp4_out, original, output_index, source_index)
        checks.append(
            {
                "output_frame_number": output_frame_number,
                "project_time_seconds": round(output_index / FPS, 6),
                "workbench_frame": f"f{output_frame_number:05d}.png",
                "expected_original_frame_zero_based": source_index,
                "expected_original_frame_one_based": source_index + 1,
                "top_vs_expected_original_psnr_db": "inf" if math.isinf(psnr_db) else round(psnr_db, 3),
                "pairing_pass": psnr_db >= MIN_PAIRING_PSNR_DB,
            }
        )
    return checks


def ffmpeg_filter_path(path: Path) -> str:
    return path.resolve().as_posix().replace(":", r"\:")


def make_decode_sheet_filter() -> str:
    output_indices = [frame_number - 1 for frame_number in PAIRING_OUTPUT_FRAME_NUMBERS]
    source_indices = [expected_source_frame(index) for index in output_indices]
    select_expression = "+".join(f"eq(n\\,{index})" for index in output_indices)
    pieces = [
        f"[0:v]select='{select_expression}',scale=512:400:flags=lanczos,"
        "drawbox=x=0:y=0:w=512:h=24:color=0x0B1018:t=fill"
    ]
    font_option = f"fontfile='{ffmpeg_filter_path(FONT_FILE)}':" if FONT_FILE.is_file() else ""
    for tile_index, (frame_number, source_index) in enumerate(
        zip(PAIRING_OUTPUT_FRAME_NUMBERS, source_indices)
    ):
        label = f"OUT f{frame_number:03d}  SRC {source_index:03d}  WB f{frame_number:05d}"
        pieces[0] += (
            f",drawtext={font_option}text='{label}':x=8:y=4:fontsize=14:fontcolor=0xE8F4FF:"
            f"enable='eq(n\\,{tile_index})'"
        )
    pieces[0] += ",tile=5x2:nb_frames=10:margin=12:padding=12:color=0x0E1218[sheet]"
    return ";".join(pieces)


def create_decode_sheet(ffmpeg: str, mp4_out: Path, sheet_path: Path) -> None:
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        str(mp4_out),
        "-filter_complex",
        make_decode_sheet_filter(),
        "-map",
        "[sheet]",
        "-frames:v",
        "1",
        "-update",
        "1",
        str(sheet_path),
    ]
    run_command(command, label="decoded contact sheet")


def main() -> int:
    args = parse_args()
    out_dir = absolute(args.out)
    sequence_dir = absolute(args.seq_dir) if args.seq_dir else out_dir / DEFAULT_SEQUENCE_NAME
    mp4_out = absolute(args.mp4_out) if args.mp4_out else out_dir / DEFAULT_MP4_NAME
    original = absolute(args.original)
    verify_sheet = out_dir / "mp4_decode_verify_sheet_v2.png"
    metrics_path = out_dir / "mp4_verify_metrics_v2.json"

    if not original.is_file():
        raise FileNotFoundError(f"Missing original movie MP4: {original}")
    if mp4_out == original:
        raise ValueError("The comparison MP4 output path cannot overwrite the original movie")

    sequence_paths = validate_sequence(sequence_dir)
    ffmpeg = resolve_executable(args.ffmpeg, "ffmpeg")
    ffprobe = resolve_executable(args.ffprobe, "ffprobe", Path(ffmpeg).parent)

    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_out.parent.mkdir(parents=True, exist_ok=True)
    encode_video(ffmpeg, original, sequence_dir, mp4_out)

    stream = probe_video(ffprobe, mp4_out)
    decode_result = decode_video(ffmpeg, mp4_out)
    decode_ok = decode_result.returncode == 0 and not decode_result.stderr.strip()
    decode_frame_count = int(stream.get("nb_read_frames", "0"))

    pairing_checks = verify_sample_pairings(ffmpeg, mp4_out, original)
    create_decode_sheet(ffmpeg, mp4_out, verify_sheet)

    duration = float(stream.get("duration", "nan"))
    pass_checks = {
        "codec_h264": stream.get("codec_name") == "h264",
        "pix_fmt_yuv420p": stream.get("pix_fmt") == "yuv420p",
        "dimensions_1024x800": int(stream.get("width", 0)) == WIDTH
        and int(stream.get("height", 0)) == OUTPUT_HEIGHT,
        "square_pixels": stream.get("sample_aspect_ratio") == "1:1",
        "frame_rate_60_1": stream.get("r_frame_rate") == "60/1"
        and stream.get("avg_frame_rate") == "60/1",
        "frame_count_360": decode_frame_count == FRAME_COUNT,
        "duration_6_seconds": math.isfinite(duration) and abs(duration - 6.0) < 0.0001,
        "full_decode_xerror": decode_ok,
        "sample_pairings": all(check["pairing_pass"] for check in pairing_checks),
    }
    metrics = {
        "mp4_path": str(mp4_out),
        "sequence_dir": str(sequence_dir),
        "original_path": str(original),
        "sequence_frame_count": len(sequence_paths),
        "source_mapping": "round((output_frame_index / 60) * 24), zero-based source frame",
        "stream": stream,
        "decoded_frame_count": decode_frame_count,
        "full_decode_zero_errors": decode_ok,
        "decode_stderr": decode_result.stderr.strip(),
        "pairing_checks": pairing_checks,
        "pairing_min_psnr_db": MIN_PAIRING_PSNR_DB,
        "verify_sheet": str(verify_sheet),
        "checks": pass_checks,
        "mp4_verify_pass": all(pass_checks.values()),
        "file_size_bytes": mp4_out.stat().st_size,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    if not metrics["mp4_verify_pass"]:
        raise RuntimeError(f"MP4 verification failed. See {metrics_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"[error] {error}", file=sys.stderr)
        raise
