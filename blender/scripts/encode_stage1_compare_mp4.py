"""
Encode 0.00-6.00s 1K60 (1024x800 @ 60fps) Top-Movie / Bottom-Blender Workbench
comparison MP4, run ffprobe + full decode check, and build a decoded QA contact sheet.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ORIGINAL_MP4 = Path(
    r"E:\workspace\downloadworker\downloads\Claude纯代码建模《流浪地球》长镜头 使用 Claude Opus 5.5 和 Claude Fable 5.2 制作_#v [7713306290029645094].mp4"
)
OUT_DIR = Path(r"e:\workspace\blender\earth-longtake\output\blender\milestone-c-stage1-layout")
SEQ_DIR = OUT_DIR / "wb_seq_1k60"
MP4_OUT = OUT_DIR / "stage1_0_to_6s_workbench_compare_1k60.mp4"
VERIFY_SHEET = OUT_DIR / "mp4_decode_verify_sheet.png"
VERIFY_JSON = OUT_DIR / "mp4_verify_metrics.json"


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def main() -> None:
    pngs = sorted(SEQ_DIR.glob("f*.png"))
    assert len(pngs) == 360, f"Expected 360 Workbench PNG frames in {SEQ_DIR}, found {len(pngs)}"
    assert ORIGINAL_MP4.exists(), f"Missing original movie MP4: {ORIGINAL_MP4}"

    # Encode 1024x800 @ 60fps: Top = Original film (crop=920:360:0:0 -> 1024x400 @ 60fps), Bottom = Workbench 1024x400
    filter_complex = (
        "[0:v]crop=920:360:0:0,fps=60,trim=start_frame=0:end_frame=360,setpts=PTS-STARTPTS,"
        "scale=1024:400:flags=lanczos[top];"
        "[1:v]setpts=PTS-STARTPTS,"
        "drawbox=x=0:y=0:w=1024:h=2:color=0x111822:t=fill,"
        "drawtext=fontfile='C\\:/Windows/Fonts/consolab.ttf':"
        "text='BLENDER 5.3 WORKBENCH | HeroHaulTruck_CN171_v3 + Calib 0-6s Cam | t=%{pts\\:flt}s | f%{frame_num}':"
        "start_number=1:x=12:y=374:fontsize=16:fontcolor=0xE8F4FF:box=1:boxcolor=0x0B1018@0.68:boxborderw=4[bot];"
        "[top][bot]vstack=inputs=2[v]"
    )

    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-i", str(ORIGINAL_MP4),
        "-framerate", "60", "-start_number", "1", "-i", str(SEQ_DIR / "f%05d.png"),
        "-filter_complex", filter_complex,
        "-map", "[v]",
        "-r", "60",
        "-frames:v", "360",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(MP4_OUT),
    ]
    print("[encode] Running FFmpeg 1K60 stacked encode...", flush=True)
    res = run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg encode failed:\n{res.stderr}")

    # 1. ffprobe exact metadata verification
    probe = run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-of", "json", str(MP4_OUT),
    ])
    stream = json.loads(probe.stdout)["streams"][0]

    # 2. Full decode verification (zero corrupt frames / decode errors)
    dec = run(["ffmpeg", "-v", "error", "-i", str(MP4_OUT), "-f", "null", "-"], check=False)
    decode_ok = (dec.returncode == 0 and dec.stderr.strip() == "")

    # 3. Extract 6 decoded frames directly from the encoded MP4 for visual sync QA
    qa_dir = OUT_DIR / "mp4_decode_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    check_frames = [
        (0, "0.00s (f001)"),
        (53, "0.88s (f054)"),
        (106, "1.76s (f107)"),
        (216, "3.60s (f217)"),
        (284, "4.73s (f285)"),
        (330, "5.50s (f331)"),
    ]
    extracted = []
    for fidx, lbl in check_frames:
        dst = qa_dir / f"dec_f{fidx:03d}.png"
        run([
            "ffmpeg", "-y", "-v", "error", "-i", str(MP4_OUT),
            "-vf", f"select=eq(n\\,{fidx})", "-frames:v", "1", str(dst),
        ])
        extracted.append((lbl, dst))

    # Build 2x3 decoded QA sheet (each tile 512x400 so full sheet is crisp 1580x880)
    tw, th = 512, 400
    pad = 12
    hdr = 42
    lbl_h = 22
    cols, rows = 3, 2
    sheet = Image.new("RGB", (pad + cols * (tw + pad), hdr + pad + rows * (th + lbl_h + pad)), (14, 18, 24))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 16)
        font_sm = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 14)
    except Exception:
        font = font_sm = ImageFont.load_default()

    draw.text(
        (pad, 10),
        f"MP4 DECODE VERIFY | {MP4_OUT.name} | {stream['width']}x{stream['height']} @ {stream['r_frame_rate']} fps | frames={stream['nb_frames']} | decode_ok={decode_ok}",
        fill=(225, 240, 255),
        font=font,
    )
    for idx, (lbl, img_path) in enumerate(extracted):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = hdr + pad + r * (th + lbl_h + pad)
        draw.rectangle([x0, y0, x0 + tw, y0 + lbl_h], fill=(24, 32, 42))
        draw.text((x0 + 6, y0 + 3), lbl, fill=(140, 225, 255), font=font_sm)
        im = Image.open(img_path).convert("RGB").resize((tw, th), Image.LANCZOS)
        sheet.paste(im, (x0, y0 + lbl_h))
    sheet.save(VERIFY_SHEET)

    metrics = {
        "mp4_path": str(MP4_OUT),
        "file_size_bytes": MP4_OUT.stat().st_size,
        "stream": stream,
        "full_decode_zero_errors": decode_ok,
        "decode_stderr": dec.stderr.strip(),
        "verify_sheet": str(VERIFY_SHEET),
        "mp4_verify_pass": (
            decode_ok
            and int(stream["width"]) == 1024
            and int(stream["height"]) == 800
            and stream["r_frame_rate"] == "60/1"
            and int(stream["nb_frames"]) == 360
        ),
    }
    VERIFY_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    assert metrics["mp4_verify_pass"], "MP4 verification failed!"


if __name__ == "__main__":
    main()
