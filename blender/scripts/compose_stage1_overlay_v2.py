"""Compose Stage 1 v2 Workbench anchor overlays and traffic comparisons.

Uses FFmpeg for PNG decoding, alpha compositing, text, resizing, and sheet
assembly so it also runs with Blender's bundled Python (no Pillow required).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


WIDTH = 920
HEIGHT = 360
ANCHORS = (
    ("0p00s", "0.00s", 1, "Front roller + left ladder"),
    ("0p88s", "0.88s", 54, "Near-front three-quarter"),
    ("1p76s", "1.76s", 107, "Low front three-quarter"),
    ("2p73s", "2.73s", 165, "Side three-quarter transition"),
    ("3p60s", "3.60s", 217, "Takeoff start, side view"),
    ("4p73s", "4.73s", 285, "Takeoff upper-middle framing"),
)
TRAFFIC_FRAMES = (
    ("3p87s", "3.87s", 233),
    ("4p98s", "4.98s", 300),
)
FFMPEG_CANDIDATES = (
    Path(r"E:\software\iphonemirror\tools\ffmpeg\ffmpeg.exe"),
)
FONT_FILE = r"C\:/Windows/Fonts/arial.ttf"
FONT_BOLD_FILE = r"C\:/Windows/Fonts/arialbd.ttf"
BG_COLOR = "0x0f141c"
BAR_COLOR = "0x1b2431"
LABEL_COLOR = "0x243140"
WIRE_COLOR = "0x54e6f2"


def default_out_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "output" / "blender" / "milestone-c-stage1-layout-v2"


def resolve_ffmpeg(configured: Path | None) -> Path:
    if configured is not None:
        executable = configured.expanduser().resolve()
        if executable.is_file():
            return executable
        raise FileNotFoundError(f"FFmpeg executable does not exist: {executable}")
    on_path = shutil.which("ffmpeg")
    if on_path:
        return Path(on_path)
    for candidate in FFMPEG_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("FFmpeg was not found on PATH; pass --ffmpeg <path-to-ffmpeg.exe>")


def png_info(path: Path) -> tuple[int, int, bool]:
    """Read PNG dimensions and alpha-channel presence from its chunk headers."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing PNG: {path}")
    with path.open("rb") as stream:
        signature = stream.read(8)
        if signature != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Expected a PNG file: {path}")
        first = stream.read(25)
        if len(first) != 25 or first[4:8] != b"IHDR":
            raise ValueError(f"PNG is missing a valid IHDR chunk: {path}")
        width, height = struct.unpack(">II", first[8:16])
        color_type = first[17]
        has_alpha = color_type in (4, 6)
        while True:
            raw_length = stream.read(4)
            if not raw_length:
                break
            if len(raw_length) != 4:
                raise ValueError(f"Truncated PNG chunk header: {path}")
            length = struct.unpack(">I", raw_length)[0]
            chunk_type = stream.read(4)
            if len(chunk_type) != 4:
                raise ValueError(f"Truncated PNG chunk type: {path}")
            if chunk_type == b"tRNS":
                has_alpha = True
            if chunk_type == b"IDAT" or chunk_type == b"IEND":
                break
            stream.seek(length + 4, 1)  # chunk data + CRC
        return width, height, has_alpha


def require_exact_png(path: Path, *, label: str) -> None:
    width, height, _ = png_info(path)
    if (width, height) != (WIDTH, HEIGHT):
        raise ValueError(f"{label} must be exactly {WIDTH}x{HEIGHT}; got {width}x{height}: {path}")


def load_audit(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "stage1_v2_audit_metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 v2 audit metrics: {path}")
    try:
        audit = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid audit JSON in {path}: {exc}") from exc
    if not isinstance(audit, dict):
        raise ValueError(f"Audit root must be a JSON object: {path}")
    framing = audit.get("anchor_framing")
    if not isinstance(framing, dict):
        raise ValueError(f"Audit is missing object field 'anchor_framing': {path}")

    required = {
        "0p00s": ("u_left", "u_right", "v_bottom"),
        "0p88s": (
            "u_left", "u_right", "v_bottom", "v_front_wheel_bottom", "v_rear_wheel_bottom", "delta_v_wheels"
        ),
        "1p76s": (
            "u_left", "u_right", "v_bottom", "v_front_wheel_bottom", "v_rear_wheel_bottom", "delta_v_wheels"
        ),
        "4p73s": ("v_center_topdown",),
    }
    for key, fields in required.items():
        entry = framing.get(key)
        if not isinstance(entry, dict):
            raise ValueError(f"Audit anchor_framing is missing object '{key}': {path}")
        missing = [field for field in fields if field not in entry]
        if missing:
            raise ValueError(f"Audit anchor_framing[{key!r}] is missing {', '.join(missing)}: {path}")
    return audit


def metric_text(value: Any) -> str:
    """Keep the JSON audit value intact rather than rounding it for display."""
    if isinstance(value, float):
        return repr(value)
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    return str(value)


def format_count(value: Any) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float) and value.is_integer():
        return f"{int(value):,}"
    return metric_text(value)


def ff_text(value: str) -> str:
    """Escape text for FFmpeg's drawtext filter option parser."""
    safe = value.encode("ascii", errors="replace").decode("ascii")
    for char in ("\\", "'", ":", ",", "%", "[", "]"):
        safe = safe.replace(char, "\\" + char)
    return f"'{safe}'"


def drawtext(text: str, *, x: int, y: int, size: int, color: str, bold: bool = False) -> str:
    font = FONT_BOLD_FILE if bold else FONT_FILE
    return (
        f"drawtext=fontfile='{font}':text={ff_text(text)}:x={x}:y={y}:fontsize={size}:"
        f"fontcolor={color}:fix_bounds=true"
    )


def fitted_size(text: str, base_size: int, max_width: int) -> int:
    if not text:
        return base_size
    # Arial averages about 0.55 em per ASCII character; keep a little margin.
    return max(9, min(base_size, int(max_width / (len(text) * 0.58))))


def run_ffmpeg(ffmpeg: Path, args: list[str], *, label: str) -> None:
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", *args]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise RuntimeError(f"FFmpeg failed while {label}:\n{detail}")


def check_output_size(path: Path, expected: tuple[int, int]) -> None:
    actual = png_info(path)[:2]
    if actual != expected:
        raise RuntimeError(f"Composed PNG has unexpected dimensions: expected {expected}, got {actual}: {path}")


def anchor_details(key: str, framing: dict[str, Any]) -> str:
    entry = framing[key]
    if key in ("0p00s", "0p88s", "1p76s"):
        values = (
            f"u_left={metric_text(entry['u_left'])}  "
            f"u_right={metric_text(entry['u_right'])}  "
            f"v_bottom={metric_text(entry['v_bottom'])}"
        )
        if key in ("0p88s", "1p76s"):
            values += f"  delta_v_wheels={metric_text(entry['delta_v_wheels'])}"
        return values
    if key == "4p73s":
        return f"v_center_topdown={metric_text(entry['v_center_topdown'])}"
    return "Transparent Workbench clay + cyan wire over reference"


def resolve_anchor_pass(out_dir: Path, filename: str) -> Path:
    # The top-level location is the final contract.  The nested anchor_run
    # location lets this composer use the project's already-rendered staging
    # pair before the final build copies all six frames to the top level.
    candidates = (
        out_dir / "overlay_raw" / filename,
        out_dir / "calibration_work" / "anchor_run" / "overlay_raw" / filename,
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


def compose_anchor_panel(
    ffmpeg: Path,
    out_dir: Path,
    temp_dir: Path,
    key: str,
    time_label: str,
    frame: int,
    description: str,
    audit: dict[str, Any],
    clay_opacity: float,
) -> Path:
    ref_path = out_dir / "ref_anchors" / f"ref_{key}.png"
    clay_path = resolve_anchor_pass(out_dir, f"wb_{key}.png")
    wire_path = resolve_anchor_pass(out_dir, f"wire_{key}.png")
    require_exact_png(ref_path, label=f"anchor reference {key}")
    require_exact_png(clay_path, label=f"transparent Workbench clay pass {key}")

    cmd = ["-i", str(ref_path), "-i", str(clay_path)]
    wire_info = png_info(wire_path) if wire_path.is_file() else None
    has_transparent_wire = bool(wire_info and wire_info[2])
    clay_filter = (
        f"[1:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1,format=rgba,split=2[clayblend][clayedge]"
        if not has_transparent_wire
        else f"[1:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1,format=rgba[clayblend]"
    )
    graph = [
        f"[0:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1,format=rgba[ref]",
        clay_filter,
        f"[clayblend]colorchannelmixer=aa={clay_opacity:.6f}[clay]",
        "[ref][clay]overlay=shortest=1:format=rgb[base]",
    ]

    if has_transparent_wire:
        require_exact_png(wire_path, label=f"transparent Workbench wire pass {key}")
        cmd.extend(("-i", str(wire_path)))
        graph.extend(
            (
                f"[2:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1,format=rgba,alphaextract[wirealpha]",
                f"color=c={WIRE_COLOR}:s={WIDTH}x{HEIGHT}:r=1,format=rgb24[wirecolor]",
                "[wirecolor][wirealpha]alphamerge[wirecyan]",
                "[base][wirecyan]overlay=shortest=1:format=rgb[over]",
            )
        )
    else:
        if wire_path.is_file():
            print(f"[compose] {key}: {wire_path.name} has no transparent alpha; deriving edge/detail pass from clay")
        else:
            print(f"[compose] {key}: no wire pass found; deriving edge/detail pass from clay")
        graph.extend(
            (
                "[clayedge]format=rgb24,edgedetect=low=0.08:high=0.20:mode=wires,format=gray[wirealpha]",
                f"color=c={WIRE_COLOR}:s={WIDTH}x{HEIGHT}:r=1,format=rgb24[wirecolor]",
                "[wirecolor][wirealpha]alphamerge[wirecyan]",
                "[base][wirecyan]overlay=shortest=1:format=rgb[over]",
            )
        )

    title = f"{time_label} | Blender frame {frame} | {description}"
    detail = anchor_details(key, audit["anchor_framing"])
    graph.append(
        "[over]pad=920:410:0:50:color=" + BAR_COLOR + ","
        + drawtext(title, x=8, y=5, size=fitted_size(title, 16, WIDTH - 16), color="0xe5eef8", bold=True)
        + ","
        + drawtext(detail, x=8, y=28, size=fitted_size(detail, 13, WIDTH - 16), color="0x70dedc")
        + "[panel]"
    )

    destination = temp_dir / f"anchor_{key}.png"
    args = [*cmd, "-filter_complex", ";".join(graph), "-map", "[panel]", "-frames:v", "1", "-pix_fmt", "rgb24", str(destination)]
    run_ffmpeg(ffmpeg, args, label=f"composing anchor {key}")
    check_output_size(destination, (WIDTH, 410))
    return destination


def grid_filter(input_count: int, card_width: int, card_height: int, cols: int, gap: int) -> tuple[str, int, int]:
    rows = math.ceil(input_count / cols)
    positions = []
    for index in range(input_count):
        row, col = divmod(index, cols)
        positions.append(f"{col * (card_width + gap)}_{row * (card_height + gap)}")
    graph = f"xstack=inputs={input_count}:layout={'|'.join(positions)}:fill={BG_COLOR}:shortest=1"
    width = cols * card_width + max(0, cols - 1) * gap
    height = rows * card_height + max(0, rows - 1) * gap
    return graph, width, height


def compose_anchor_sheet(ffmpeg: Path, out_dir: Path, temp_dir: Path, audit: dict[str, Any], clay_opacity: float) -> Path:
    panels = [
        compose_anchor_panel(ffmpeg, out_dir, temp_dir, key, time_label, frame, description, audit, clay_opacity)
        for key, time_label, frame, description in ANCHORS
    ]
    cols = 2
    gap = 18
    top_h = 68
    xstack, tile_width, tile_height = grid_filter(len(panels), WIDTH, 410, cols, gap)
    canvas_width = 18 + tile_width + 18
    canvas_height = top_h + 18 + tile_height + 18
    page_title = "STAGE 1 V2 | SIX ANCHORS | WORKBENCH CLAY + WIRE OVER EXACT REFERENCES (920x360)"
    subtitle = "Normalized image coordinates | v increases from the top edge"
    graph = [
        "".join(f"[{index}:v]" for index in range(len(panels))) + xstack + "[tiles]",
        f"[tiles]pad={canvas_width}:{canvas_height}:18:{top_h}:color={BG_COLOR},"
        + drawtext(page_title, x=18, y=7, size=fitted_size(page_title, 21, canvas_width - 36), color="0xebf3fc", bold=True)
        + ","
        + drawtext(subtitle, x=18, y=40, size=14, color="0x87cbde")
        + ",format=rgb24[out]",
    ]
    args = [item for panel in panels for item in ("-i", str(panel))]
    destination = out_dir / "anchors_6frame_workbench_overlay_v2.png"
    args.extend(("-filter_complex", ";".join(graph), "-map", "[out]", "-frames:v", "1", "-pix_fmt", "rgb24", str(destination)))
    run_ffmpeg(ffmpeg, args, label="assembling the six-anchor sheet")
    check_output_size(destination, (canvas_width, canvas_height))
    print(f"[compose] Saved {destination} ({canvas_width}x{canvas_height})")
    return destination


def resolve_traffic_ref(out_dir: Path, key: str) -> Path | None:
    candidates = (out_dir / "ref_anchors" / f"ref_{key}.png", out_dir / f"ref_{key}.png")
    return next((path for path in candidates if path.is_file()), None)


def compose_traffic_panel(
    ffmpeg: Path,
    temp_dir: Path,
    key: str,
    time_label: str,
    frame: int,
    ref_path: Path,
    wb_path: Path,
    audit: dict[str, Any],
) -> tuple[Path, tuple[int, int]]:
    require_exact_png(ref_path, label=f"traffic reference {key}")
    source_size = png_info(wb_path)[:2]
    title = f"{time_label} | Blender frame {frame} | sequence time {(frame - 1) / 60:.4f}s"
    traffic_record = (
        audit.get("traffic_visibility", {})
        .get("render_id_pixels", {})
        .get(str(frame), {})
    )
    facts = []
    if "visible_traffic_count" in traffic_record:
        facts.append(f"Traffic visible: {format_count(traffic_record['visible_traffic_count'])}")
    if "junction_band_visible_pixels" in traffic_record:
        facts.append(f"Junction band visible: {format_count(traffic_record['junction_band_visible_pixels'])} px")
    if "cab_pixels_left_of_hero_bed" in traffic_record:
        facts.append(f"Cab left of bed: {format_count(traffic_record['cab_pixels_left_of_hero_bed'])} px")
    if "bed_pixels_occluded_by_hero" in traffic_record:
        facts.append(f"Bed occluded by Hero: {format_count(traffic_record['bed_pixels_occluded_by_hero'])} px")
    detail = " | ".join(facts) if facts else "No traffic visibility sample recorded in audit."
    original_label = "ORIGINAL REFERENCE | 920x360"
    workbench_label = f"ACTUAL FULL WORKBENCH | f{frame:05d} | {source_size[0]}x{source_size[1]} -> 920x360"
    graph = [
        f"[0:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1,format=rgb24,pad=920:383:0:23:color={LABEL_COLOR},"
        + drawtext(original_label, x=8, y=3, size=13, color="0xafdcf8")
        + "[original]",
        f"[1:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1,format=rgb24,pad=920:383:0:23:color={LABEL_COLOR},"
        + drawtext(workbench_label, x=8, y=3, size=fitted_size(workbench_label, 13, WIDTH - 16), color="0xafdcf8")
        + "[workbench]",
        "[original][workbench]vstack=inputs=2:shortest=1[pair]",
        f"[pair]pad=920:816:0:50:color={BAR_COLOR},"
        + drawtext(title, x=8, y=4, size=15, color="0xe5eef8", bold=True)
        + ","
        + drawtext(detail, x=8, y=27, size=fitted_size(detail, 12, WIDTH - 16), color="0x70dedc")
        + "[card]",
    ]
    destination = temp_dir / f"traffic_{key}.png"
    args = [
        "-i", str(ref_path), "-i", str(wb_path),
        "-filter_complex", ";".join(graph), "-map", "[card]", "-frames:v", "1", "-pix_fmt", "rgb24", str(destination),
    ]
    run_ffmpeg(ffmpeg, args, label=f"composing traffic comparison {key}")
    check_output_size(destination, (WIDTH, 816))
    return destination, source_size


def compose_traffic_sheet(ffmpeg: Path, out_dir: Path, temp_dir: Path, audit: dict[str, Any]) -> Path:
    seq_dir = out_dir / "wb_seq_1k60"
    panels: list[Path] = []
    for key, time_label, frame in TRAFFIC_FRAMES:
        ref_path = resolve_traffic_ref(out_dir, key)
        wb_path = seq_dir / f"f{frame:05d}.png"
        if ref_path is None:
            raise FileNotFoundError(f"Missing required traffic reference {key}: {out_dir / 'ref_anchors' / f'ref_{key}.png'}")
        if not wb_path.is_file():
            raise FileNotFoundError(f"Missing required Workbench frame: {wb_path}")
        panel, _ = compose_traffic_panel(ffmpeg, temp_dir, key, time_label, frame, ref_path, wb_path, audit)
        panels.append(panel)

    if len(panels) < 2:
        raise RuntimeError("Both required traffic comparisons (3.87s and 4.98s) must be present")

    cols = 2
    gap = 18
    top_h = 66
    xstack, tile_width, tile_height = grid_filter(len(panels), WIDTH, 816, cols, gap)
    canvas_width = 18 + tile_width + 18
    canvas_height = top_h + 18 + tile_height + 18
    page_title = "TRAFFIC FRAMES | ORIGINAL REFERENCE ABOVE, ACTUAL FULL WORKBENCH BELOW (920x360)"
    subtitle = "Workbench uses the full-film Blender frame and is resized to the exact reference crop."
    graph = [
        "".join(f"[{index}:v]" for index in range(len(panels))) + xstack + "[tiles]",
        f"[tiles]pad={canvas_width}:{canvas_height}:18:{top_h}:color={BG_COLOR},"
        + drawtext(page_title, x=18, y=7, size=fitted_size(page_title, 20, canvas_width - 36), color="0xebf3fc", bold=True)
        + ","
        + drawtext(subtitle, x=18, y=39, size=14, color="0x87cbde")
        + ",format=rgb24[out]",
    ]
    args = [item for panel in panels for item in ("-i", str(panel))]
    destination = out_dir / "traffic_3p87s_4p98s_compare.png"
    args.extend(("-filter_complex", ";".join(graph), "-map", "[out]", "-frames:v", "1", "-pix_fmt", "rgb24", str(destination)))
    run_ffmpeg(ffmpeg, args, label="assembling the traffic comparison sheet")
    check_output_size(destination, (canvas_width, canvas_height))
    print(f"[compose] Saved {destination} ({canvas_width}x{canvas_height})")
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=default_out_dir(), help="Stage 1 v2 output directory")
    parser.add_argument("--ffmpeg", type=Path, help="FFmpeg executable; defaults to PATH or the local tools path")
    parser.add_argument("--clay-opacity", type=float, default=0.27, help="Clay layer opacity from 0 to 1 (default: 0.27)")
    # When called by Blender, sys.argv may contain Blender's own switches in
    # front of the Python script arguments.  Parse only the portion after this
    # script path; this also works as a normal Python CLI entry point.
    script_index = next(
        (index for index, item in enumerate(sys.argv) if Path(item).name == Path(__file__).name),
        None,
    )
    argv = sys.argv[script_index + 1 :] if script_index is not None else sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.clay_opacity <= 1.0:
        raise SystemExit("--clay-opacity must be between 0 and 1")
    out_dir = args.out.resolve()
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {out_dir}")
    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    audit = load_audit(out_dir)

    # Keep all intermediate contact sheets inside this output folder and remove
    # them automatically once the two final PNGs have been assembled.
    with tempfile.TemporaryDirectory(prefix="compose-stage1-v2-", dir=out_dir) as temp_name:
        temp_dir = Path(temp_name)
        compose_anchor_sheet(ffmpeg, out_dir, temp_dir, audit, args.clay_opacity)
        compose_traffic_sheet(ffmpeg, out_dir, temp_dir, audit)


if __name__ == "__main__":
    main()
