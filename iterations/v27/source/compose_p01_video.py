"""Compose 1024x856 comparison frames: header timecode + 2019 plate (top) + V27 render (bottom)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import sys

ROOT = Path(r"E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1")
SRC = ROOT / "v27-scratch" / "p01_video_frames"
OUT = ROOT / "v27-scratch" / "p01_video_compose"
PLATE = [
    Path(r"E:\workspace\blender\earth-longtake\output\blender\milestone-d-geo-reset-0_to_10s-v4-camv4\frames_24fps_front"),
    Path(r"E:\workspace\blender\earth-longtake\output\blender\camera-solve-haul\frames_24fps"),
    Path(r"E:\workspace\blender\earth-longtake\output\blender\visual-replica-v3-0_to_54s\plate_frames_24fps"),
]
W, H = 1024, 400
HDR = 56
TOTAL = 1621

F_CN = r"C:\Windows\Fonts\msyh.ttc"
F_CNB = r"C:\Windows\Fonts\msyhbd.ttc"
F_MONO = r"C:\Windows\Fonts\consola.ttf"
f_time = ImageFont.truetype(F_MONO, 30)
f_sub = ImageFont.truetype(F_MONO, 17)
f_lab = ImageFont.truetype(F_CN, 19)
f_lab_b = ImageFont.truetype(F_CNB, 20)

plate_cache = {}


def plate_at(n: int) -> Image.Image:
    for d in PLATE:
        p = d / f"src_{n:04d}.png"
        if p.exists():
            im = Image.open(p).convert("RGB")
            return im.resize((W, H), Image.LANCZOS)
    # nearest available
    for off in range(1, 12):
        for cand in (n - off, n + off):
            for d in PLATE:
                p = d / f"src_{cand:04d}.png"
                if p.exists():
                    return Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)
    raise FileNotFoundError(n)


def frame_path(f: int) -> Path:
    return SRC / f"f_{f:04d}.jpg"


OUT.mkdir(parents=True, exist_ok=True)
missing = []
for k in range(TOTAL):
    f = 1 + 2 * k
    t = (f - 1) / 60.0
    n = int(round(t * 24.0))
    dst = OUT / f"c_{k:04d}.jpg"
    if dst.exists():
        continue
    fp = frame_path(f)
    if not fp.exists():
        missing.append(f)
        if len(missing) > 40:
            print("TOO_MANY_MISSING", missing[:5], file=sys.stderr)
            sys.exit(2)
        continue
    canvas = Image.new("RGB", (W, HDR + 2 * H), (11, 11, 11))
    canvas.paste(plate_at(n), (0, HDR))
    rnd = Image.open(fp).convert("RGB").resize((W, H), Image.LANCZOS)
    canvas.paste(rnd, (0, HDR + H))

    d = ImageDraw.Draw(canvas)
    # header
    d.text((16, 10), f"{int(t // 60):02d}:{t % 60:06.3f}", font=f_time, fill=(255, 255, 255))
    d.text((16, HDR - 26), "playback time", font=f_sub, fill=(140, 140, 140))
    d.text((250, 16), f"n={n:04d}", font=f_sub, fill=(150, 210, 255))
    d.text((250, 34), f"blender f={f:04d}", font=f_sub, fill=(150, 210, 255))
    d.text((W - 300, 16), "2019 ORIGINAL  /  V27 REPLICA", font=f_sub, fill=(190, 190, 190))
    d.text((W - 300, 34), "1024x400  30 fps  side: stacked", font=f_sub, fill=(120, 120, 120))
    # panel labels
    for y0, txt, font in ((HDR, "2019 原片", f_lab_b), (HDR + H, "V27 复刻（f841–1080 用 P0-1 新相机）", f_lab)):
        tw = d.textlength(txt, font=font)
        d.rectangle([8, y0 + H - 34, 8 + tw + 16, y0 + H - 6], fill=(0, 0, 0))
        d.text((16, y0 + H - 32), txt, font=font, fill=(255, 214, 90))
    canvas.save(dst, quality=93, subsampling=1)
    if k % 200 == 0:
        print("COMPOSED", k, f, flush=True)

print("COMPOSE_DONE", TOTAL, "missing", len(missing))
