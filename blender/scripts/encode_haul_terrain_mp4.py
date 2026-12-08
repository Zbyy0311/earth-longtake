"""Encode and verify Milestone C Stage 2 full 0.00-25.25s 1K60 Top-Movie / Bottom-Workbench comparison MP4."""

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
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "blender" / "milestone-c-haul-terrain-layout"
DEFAULT_SEQUENCE_NAME = "wb_seq_1k60"
DEFAULT_MP4_NAME = "haul_0_to_25p25s_workbench_compare_1k60.mp4"
DEFAULT_ORIGINAL = Path(
    r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4"
)

WIDTH = 1024
TOP_HEIGHT = 400
OUTPUT_HEIGHT = 800
FPS = 60
SOURCE_FPS = 24
FRAME_COUNT = 1515               # 25.250000s @ 60fps
DURATION_SEC = FRAME_COUNT / FPS # 25.25
SOURCE_CROP = "920:360:0:0"
# 10 Stage-2 anchors (1-based frame numbers)
PAIRING_OUTPUT_FRAME_NUMBERS = (54, 285, 331, 546, 751, 846, 931, 991, 1231, 1471)
MIN_PAIRING_PSNR_DB = 28.0
FONT_FILE = Path(r"C:\Windows\Fonts\consola.ttf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seq-dir", type=Path, default=None)
    parser.add_argument("--mp4-out", type=Path, default=None)
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--ffmpeg", type=Path, default=None)
    parser.add_argument("--ffprobe", type=Path, default=None)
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
    raise FileNotFoundError(f"Could not find {name} on PATH")


def run_command(command: list[str], *, label: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if check and result.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit code {result.returncode}\n"
            f"Command: {subprocess.list2cmdline(command)}\n{result.stderr.strip()}"
        )
    return result


def expected_source_frame(output_frame_index: int) -> int:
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
        missing = sorted(set(expected_names) - set(actual_names))
        extra = sorted(set(actual_names) - set(expected_names))
        raise ValueError(f"Expected {FRAME_COUNT} contiguous frames; missing={missing[:8]}, extra={extra[:8]}")
    paths = [sequence_dir / name for name in expected_names]
    for path in (paths[0], paths[len(paths) // 2], paths[-1]):
        dimensions = read_png_dimensions(path)
        if dimensions != (WIDTH, TOP_HEIGHT):
            raise ValueError(f"Expected {WIDTH}x{TOP_HEIGHT} PNG, found {dimensions}: {path}")
    return paths


def make_encode_filter() -> str:
    return (
        "[0:v]setpts=ceil(max(0\\,N*2.5-1.25))/(60*TB),"
        f"crop={SOURCE_CROP},"
        "fps=60:round=near:start_time=0,"
        f"trim=start_frame=0:end_frame={FRAME_COUNT},setpts=PTS-STARTPTS,"
        "scale=1024:400:flags=lanczos,setsar=1[top];"
        "[1:v]setpts=PTS-STARTPTS,setsar=1[bottom];"
        "[top][bottom]vstack=inputs=2,setsar=1[v]"
    )


def encode_video(ffmpeg: str, original: Path, sequence_dir: Path, mp4_out: Path) -> None:
    command = [
        ffmpeg, "-y", "-hide_banner", "-v", "warning",
        "-i", str(original),
        "-framerate", str(FPS),
        "-start_number", "1",
        "-i", str(sequence_dir / "f%05d.png"),
        "-filter_complex", make_encode_filter(),
        "-map", "[v]",
        "-an",
        "-r", f"{FPS}/1",
        "-frames:v", str(FRAME_COUNT),
        "-t", f"{DURATION_SEC:.6f}",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(mp4_out),
    ]
    print(f"[encode] Encoding {FRAME_COUNT}-frame ({DURATION_SEC:.2f}s) 1024x800@60fps comparison MP4...", flush=True)
    run_command(command, label="FFmpeg encode")


def probe_video(ffprobe: str, mp4_out: Path) -> dict:
    command = [
        ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,duration,sample_aspect_ratio",
        "-of", "json", str(mp4_out),
    ]
    result = run_command(command, label="ffprobe")
    return json.loads(result.stdout)["streams"][0]


def decode_video(ffmpeg: str, mp4_out: Path) -> subprocess.CompletedProcess[str]:
    return run_command(
        [ffmpeg, "-hide_banner", "-xerror", "-v", "error", "-i", str(mp4_out), "-map", "0:v:0", "-f", "null", "-"],
        label="full decode", check=False,
    )


def measure_pairing_psnr(ffmpeg: str, mp4_out: Path, original: Path, out_idx: int, src_idx: int) -> float:
    fc = (
        f"[0:v]select=eq(n\\,{out_idx}),crop=1024:400:0:0,format=yuv420p,setpts=PTS-STARTPTS[top];"
        f"[1:v]select=eq(n\\,{src_idx}),crop={SOURCE_CROP},scale=1024:400:flags=lanczos,format=yuv420p,setpts=PTS-STARTPTS[reference];"
        "[top][reference]psnr=shortest=1[pair]"
    )
    res = run_command(
        [ffmpeg, "-hide_banner", "-v", "info", "-i", str(mp4_out), "-i", str(original),
         "-filter_complex", fc, "-map", "[pair]", "-frames:v", "1", "-f", "null", "-"],
        label=f"pairing PSNR f{out_idx+1}",
    )
    matches = re.findall(r"average:([+-]?(?:\d+(?:\.\d*)?|\.\d+|inf|nan))", res.stderr, re.IGNORECASE)
    return float(matches[-1])


def verify_sample_pairings(ffmpeg: str, mp4_out: Path, original: Path) -> list[dict]:
    checks = []
    for frame_num in PAIRING_OUTPUT_FRAME_NUMBERS:
        out_idx = frame_num - 1
        src_idx = expected_source_frame(out_idx)
        psnr_db = measure_pairing_psnr(ffmpeg, mp4_out, original, out_idx, src_idx)
        checks.append({
            "output_frame_number": frame_num,
            "project_time_seconds": round(out_idx / FPS, 6),
            "workbench_frame": f"f{frame_num:05d}.png",
            "expected_original_frame_zero_based": src_idx,
            "top_vs_expected_original_psnr_db": "inf" if math.isinf(psnr_db) else round(psnr_db, 3),
            "pairing_pass": psnr_db >= MIN_PAIRING_PSNR_DB,
        })
    return checks


def ffmpeg_filter_path(path: Path) -> str:
    return path.resolve().as_posix().replace(":", r"\:")


def create_decode_sheet(ffmpeg: str, mp4_out: Path, sheet_path: Path) -> None:
    out_indices = [fn - 1 for fn in PAIRING_OUTPUT_FRAME_NUMBERS]
    src_indices = [expected_source_frame(idx) for idx in out_indices]
    sel = "+".join(f"eq(n\\,{idx})" for idx in out_indices)
    font_opt = f"fontfile='{ffmpeg_filter_path(FONT_FILE)}':" if FONT_FILE.is_file() else ""
    filt = f"[0:v]select='{sel}',scale=512:400:flags=lanczos,drawbox=x=0:y=0:w=512:h=24:color=0x0B1018:t=fill"
    for tile_idx, (fn, src_i) in enumerate(zip(PAIRING_OUTPUT_FRAME_NUMBERS, src_indices)):
        label = f"t={(fn-1)/FPS:.2f}s  OUT f{fn:04d}  SRC {src_i:03d}"
        filt += f",drawtext={font_opt}text='{label}':x=8:y=4:fontsize=14:fontcolor=0xE8F4FF:enable='eq(n\\,{tile_idx})'"
    filt += ",tile=5x2:nb_frames=10:margin=12:padding=12:color=0x0E1218[sheet]"
    run_command(
        [ffmpeg, "-y", "-hide_banner", "-v", "error", "-i", str(mp4_out),
         "-filter_complex", filt, "-map", "[sheet]", "-frames:v", "1", "-update", "1", str(sheet_path)],
        label="decoded verify sheet",
    )


def main() -> int:
    args = parse_args()
    out_dir = absolute(args.out)
    sequence_dir = absolute(args.seq_dir) if args.seq_dir else out_dir / DEFAULT_SEQUENCE_NAME
    mp4_out = absolute(args.mp4_out) if args.mp4_out else out_dir / DEFAULT_MP4_NAME
    original = absolute(args.original)
    verify_sheet = out_dir / "mp4_decode_verify_sheet.png"
    metrics_path = out_dir / "mp4_verify_metrics.json"

    sequence_paths = validate_sequence(sequence_dir)
    ffmpeg = resolve_executable(args.ffmpeg, "ffmpeg")
    ffprobe = resolve_executable(args.ffprobe, "ffprobe", Path(ffmpeg).parent)

    out_dir.mkdir(parents=True, exist_ok=True)
    encode_video(ffmpeg, original, sequence_dir, mp4_out)

    stream = probe_video(ffprobe, mp4_out)
    decode_res = decode_video(ffmpeg, mp4_out)
    decode_ok = decode_res.returncode == 0 and not decode_res.stderr.strip()
    decode_frame_count = int(stream.get("nb_read_frames", "0"))
    pairing_checks = verify_sample_pairings(ffmpeg, mp4_out, original)
    create_decode_sheet(ffmpeg, mp4_out, verify_sheet)

    duration = float(stream.get("duration", "nan"))
    checks = {
        "codec_h264": stream.get("codec_name") == "h264",
        "pix_fmt_yuv420p": stream.get("pix_fmt") == "yuv420p",
        "dimensions_1024x800": int(stream.get("width", 0)) == WIDTH and int(stream.get("height", 0)) == OUTPUT_HEIGHT,
        "square_pixels": stream.get("sample_aspect_ratio") == "1:1",
        "frame_rate_60_1": stream.get("r_frame_rate") == "60/1" and stream.get("avg_frame_rate") == "60/1",
        "frame_count_1515": decode_frame_count == FRAME_COUNT,
        "duration_25p25s": math.isfinite(duration) and abs(duration - DURATION_SEC) < 0.0005,
        "full_decode_xerror": decode_ok,
        "sample_pairings": all(c["pairing_pass"] for c in pairing_checks),
    }
    metrics = {
        "mp4_path": str(mp4_out),
        "sequence_frame_count": len(sequence_paths),
        "stream": stream,
        "decoded_frame_count": decode_frame_count,
        "full_decode_zero_errors": decode_ok,
        "pairing_checks": pairing_checks,
        "verify_sheet": str(verify_sheet),
        "checks": checks,
        "mp4_verify_pass": all(checks.values()),
        "file_size_bytes": mp4_out.stat().st_size,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    if not metrics["mp4_verify_pass"]:
        raise RuntimeError(f"MP4 verification failed! See {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
