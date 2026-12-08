"""Encode and verify the Milestone C Stage 1 Layout v3 1K60 comparison MP4."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import encode_stage1_compare_mp4_v2 as v2_enc

REPO_ROOT = SCRIPTS.parents[1]
OUT_DIR = REPO_ROOT / "output" / "blender" / "milestone-c-stage1-layout-v3"


def main() -> int:
    out_dir = OUT_DIR.resolve()
    sequence_dir = out_dir / "wb_seq_1k60"
    mp4_out = out_dir / "stage1_0_to_6s_workbench_compare_v3_1k60.mp4"
    verify_sheet = out_dir / "mp4_decode_verify_sheet_v3.png"
    metrics_path = out_dir / "mp4_verify_metrics_v3.json"
    original = v2_enc.DEFAULT_ORIGINAL.resolve()

    sequence_paths = v2_enc.validate_sequence(sequence_dir)
    ffmpeg = v2_enc.resolve_executable(None, "ffmpeg")
    ffprobe = v2_enc.resolve_executable(None, "ffprobe", Path(ffmpeg).parent)

    v2_enc.encode_video(ffmpeg, original, sequence_dir, mp4_out)
    stream = v2_enc.probe_video(ffprobe, mp4_out)
    decode_result = v2_enc.decode_video(ffmpeg, mp4_out)
    decode_ok = decode_result.returncode == 0 and not decode_result.stderr.strip()
    decode_frame_count = int(stream.get("nb_read_frames", "0"))

    pairing_checks = v2_enc.verify_sample_pairings(ffmpeg, mp4_out, original)
    v2_enc.create_decode_sheet(ffmpeg, mp4_out, verify_sheet)

    duration = float(stream.get("duration", "nan"))
    pass_checks = {
        "codec_h264": stream.get("codec_name") == "h264",
        "pix_fmt_yuv420p": stream.get("pix_fmt") == "yuv420p",
        "dimensions_1024x800": int(stream.get("width", 0)) == v2_enc.WIDTH
        and int(stream.get("height", 0)) == v2_enc.OUTPUT_HEIGHT,
        "square_pixels": stream.get("sample_aspect_ratio") == "1:1",
        "frame_rate_60_1": stream.get("r_frame_rate") == "60/1"
        and stream.get("avg_frame_rate") == "60/1",
        "frame_count_360": decode_frame_count == v2_enc.FRAME_COUNT,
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
        "pairing_min_psnr_db": v2_enc.MIN_PAIRING_PSNR_DB,
        "verify_sheet": str(verify_sheet),
        "checks": pass_checks,
        "mp4_verify_pass": all(pass_checks.values()),
        "file_size_bytes": mp4_out.stat().st_size,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[encode-v3] mp4_verify_pass={metrics['mp4_verify_pass']} size={metrics['file_size_bytes']:,} bytes", flush=True)
    if not metrics["mp4_verify_pass"]:
        raise RuntimeError(f"MP4 verification failed. See {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
