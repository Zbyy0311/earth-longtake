"""Compose the visible Stage 3 anchor residuals and diagnostic plots."""
import argparse
import csv
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def draw_reference_point(draw, x, y):
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ff4440", outline="black", width=2)


def draw_segment_line(draw, start, end, color, diagnostic=False, width=3):
    """Draw a solid physical segment or dashed diagnostic silhouette span."""
    if not diagnostic:
        draw.line((start, end), fill="#101419", width=width + 3)
        draw.line((start, end), fill=color, width=width)
        return

    dx, dy = end[0] - start[0], end[1] - start[1]
    length = (dx * dx + dy * dy) ** .5
    if length < 1e-6:
        return
    draw_length, gap = 7.0, 4.0
    cursor = 0.0
    while cursor < length:
        stop = min(length, cursor + draw_length)
        a = (start[0] + dx * cursor / length, start[1] + dy * cursor / length)
        b = (start[0] + dx * stop / length, start[1] + dy * stop / length)
        draw.line((a, b), fill="#101419", width=width + 3)
        draw.line((a, b), fill=color, width=width)
        cursor = stop + gap


def marker_index(frame):
    return {mark["id"]: mark for mark in frame["markers"] if mark.get("id") is not None}


def segment_caption(segment, reference, projected):
    label = segment.get("label") or segment.get("id") or "segment"
    ref_length = ((reference[1][0] - reference[0][0]) ** 2
                  + (reference[1][1] - reference[0][1]) ** 2) ** .5
    if projected is not None and ref_length > 1e-6:
        projected_length = ((projected[1][0] - projected[0][0]) ** 2
                            + (projected[1][1] - projected[0][1]) ** 2) ** .5
        ratio = projected_length / ref_length
        ref_angle = math.degrees(math.atan2(
            reference[1][1] - reference[0][1], reference[1][0] - reference[0][0]))
        projected_angle = math.degrees(math.atan2(
            projected[1][1] - projected[0][1], projected[1][0] - projected[0][0]))
        angle_error = (projected_angle - ref_angle + 180.0) % 360.0 - 180.0
        label += f"  {projected_length:.0f}/{ref_length:.0f} px  {ratio:.2f}x  angle {angle_error:+.1f} deg"
    else:
        label += f"  --/{ref_length:.0f} px  projection unavailable"
    return label


def draw_projected_segments(draw, frame, phase):
    """Add optional endpoint-segment evidence without changing legacy markers."""
    marks = marker_index(frame)
    captions = []
    for segment in frame.get("segments", []):
        endpoints = segment.get("endpoints", [])
        if len(endpoints) != 2 or any(marker_id not in marks for marker_id in endpoints):
            raise ValueError(f"Segment {segment.get('id', '<unnamed>')} must reference two marker ids in this frame")
        first, second = (marks[marker_id] for marker_id in endpoints)
        reference = ((first["x"], first["y"]), (second["x"], second["y"]))
        diagnostic = bool(segment.get("diagnosticOnly"))
        draw_segment_line(draw, *reference, "#ff4440", diagnostic=diagnostic)

        first_projection, second_projection = first.get(phase, {}), second.get(phase, {})
        projected = None
        if all("x" in mark and "y" in mark for mark in (first_projection, second_projection)):
            projected = tuple((mark["x"] - .5, mark["y"] - .5)
                              for mark in (first_projection, second_projection))
            draw_segment_line(draw, *projected, "#43ff73", diagnostic=diagnostic)
        captions.append((segment_caption(segment, reference, projected), diagnostic))
    return captions


def append_segment_key(image, captions):
    if not captions:
        return image
    rows = (len(captions) + 1) // 2
    page = Image.new("RGB", (image.width, image.height + 33 + 18 * rows), "#121820")
    page.paste(image, (0, 0))
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=13)
    draw.text((12, image.height + 5), "Red: reference   Green: projection   Yellow: point offset",
              font=font, fill="#e9eef2")
    draw.text((12, image.height + 21), "Projected/reference length   |   Signed angle error   |   Dashed: screen outline",
              font=font, fill="#c4cdd6")
    for index, (label, diagnostic) in enumerate(captions):
        x = 12 + (index % 2) * (image.width // 2)
        y = image.height + 37 + (index // 2) * 18
        draw.text((x, y), label, font=font, fill="#f1be72" if diagnostic else "#d3f2d8")
    return page


def annotation_frame(reference, wire, frame, phase):
    image = Image.open(reference).convert("RGBA")
    overlay = Image.open(wire).convert("RGBA")
    if image.size != (920, 360) or overlay.size != image.size:
        raise ValueError(f"Expected coextensive 920×360 images for {wire}")
    result = Image.alpha_composite(image, overlay).convert("RGB")
    draw = ImageDraw.Draw(result)
    captions = draw_projected_segments(draw, frame, phase)
    for mark in frame["markers"]:
        actual = (mark["x"], mark["y"])
        projected = mark[phase]
        if "x" in projected:
            estimate = (projected["x"] - .5, projected["y"] - .5)
            draw.line((actual, estimate), fill="#101010", width=5)
            draw.line((actual, estimate), fill="#ffd33b", width=2)
            if projected["projectionState"] == "inside":
                x, y = estimate
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#43ff73", outline="black", width=2)
        x, y = actual
        draw_reference_point(draw, x, y)
        dx, dy = mark.get("labelOffset", [10, 8])
        label = mark["label"]
        if "distPx" in projected:
            label += f' {projected["distPx"]:.0f}px'
        draw.text((x + dx, y + dy), label, font=ImageFont.load_default(size=13), fill="white",
                  stroke_width=2, stroke_fill="#101419")
    return append_segment_key(result, captions)


def create_reference_stills(args, data):
    red = args.evidence / "reference-red"
    red.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=13)
    thumbnail_w, thumbnail_h, margin, header = 460, 180, 6, 20
    columns = 4
    rows = (len(data["frames"]) + columns - 1) // columns
    montage = Image.new("RGB", (columns * (thumbnail_w + margin), rows * (thumbnail_h + header + margin)), "#121820")
    caption = ImageDraw.Draw(montage)
    for i, frame in enumerate(data["frames"]):
        plate = Image.open(args.reference_root / frame["sourceImage"]).convert("RGB")
        draw = ImageDraw.Draw(plate)
        marks = marker_index(frame)
        for segment in frame.get("segments", []):
            endpoints = segment.get("endpoints", [])
            if len(endpoints) != 2 or any(marker_id not in marks for marker_id in endpoints):
                raise ValueError(f"Segment {segment.get('id', '<unnamed>')} must reference two marker ids in this frame")
            first, second = (marks[marker_id] for marker_id in endpoints)
            reference = ((first["x"], first["y"]), (second["x"], second["y"]))
            draw_segment_line(draw, *reference, "#ff4440", diagnostic=bool(segment.get("diagnosticOnly")), width=2)
            midpoint = ((reference[0][0] + reference[1][0]) * .5 + 4,
                        (reference[0][1] + reference[1][1]) * .5 + 4)
            label = ("DIAG · " if segment.get("diagnosticOnly") else "") + (segment.get("label") or segment.get("id") or "segment")
            draw.text(midpoint, label, font=font, fill="#ff554e", stroke_width=2, stroke_fill="black")
        for j, mark in enumerate(frame["markers"], 1):
            x, y = mark["x"], mark["y"]
            draw_reference_point(draw, x, y)
            dx, dy = mark.get("labelOffset", [10, 8])
            draw.text((min(902, max(3, x + dx)), min(340, max(2, y + dy))), str(j), font=font,
                      fill="#ff4440", stroke_width=1, stroke_fill="black")
        plate.save(red / frame["overlayName"])
        x = i % columns * (thumbnail_w + margin)
        y = i // columns * (thumbnail_h + header + margin)
        caption.text((x + 4, y + 1), f'{frame["requestedTimeSeconds"]:.2f}s  /  f{frame["nativeFrame"]}',
                     font=font, fill="#ff554e")
        montage.paste(plate.resize((thumbnail_w, thumbnail_h), Image.Resampling.LANCZOS), (x, y + header))
    montage.save(red / f'landmarks-{data["version"]}-montage.jpg', quality=92)


def create_stills(args, data):
    for phase in ("before", "after"):
        (args.evidence / ("overlay-" + phase)).mkdir(exist_ok=True)
    pairs = args.evidence / "overlay-before-after"
    pairs.mkdir(exist_ok=True)
    for index, frame in enumerate(data["frames"]):
        time = frame["nativeTimeSeconds"]
        stamped = f"{time:07.4f}".replace(".", "_")
        still = f"t{stamped}-{index:03d}.png"
        name = frame["overlayName"]
        source = args.reference_root / frame["sourceImage"]
        annotated = {}
        for phase, folder in (("before", args.before), ("after", args.after)):
            image = annotation_frame(source, folder / still, frame, phase)
            image.save(args.evidence / ("overlay-" + phase) / name)
            annotated[phase] = image
        after_top = annotated["before"].height + 30
        page = Image.new("RGB", (920, annotated["after"].height + after_top + 32), "#121820")
        draw = ImageDraw.Draw(page)
        font = ImageFont.load_default(size=15)
        info = f'request {frame["requestedTimeSeconds"]:.2f}s  |  native frame {frame["nativeFrame"]}  |  seek {time:.5f}s'
        before_label, after_label = data.get("layoutLabels", (
            "V14 locked camera + " + ("V14 whiteboxes" if data.get("version") == "v15" else "V13 whiteboxes"),
            "V14 locked camera + " + ("V15 whiteboxes" if data.get("version") == "v15" else "calibrated whiteboxes"),
        ))
        draw.text((12, 7), before_label + "   " + info, font=font, fill="white")
        draw.text((12, after_top + 7), after_label + "   " + info, font=font, fill="white")
        page.paste(annotated["before"], (0, 30))
        page.paste(annotated["after"], (0, after_top + 30))
        page.save(pairs / name)


def chart(fig, axes, data, fields, focus=None, markers=None):
    colors = ["#b33941", "#bd800b", "#626f7d", "#146a8a"]
    for ax, (title, units, traces) in zip(axes.flat, fields, strict=True):
        series = traces(data)
        for j, (name, times, values) in enumerate(series):
            ax.plot(times, values, label=name, color=colors[3 * j if len(series) == 2 else j],
                    linewidth=1.8 if j in (0, len(series) - 1) else 1.2,
                    linestyle="--" if j in (1, 2) and len(series) > 2 else "-")
        if focus is not None:
            ax.axvline(focus, color="#1b252d", linewidth=1, alpha=.65, linestyle=":")
        for t in markers or []:
            ax.axvline(t, color="#93a1af", linewidth=.6, alpha=.55, linestyle=":")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set(xlabel="Film time (s)", ylabel=units)
        ax.grid(alpha=.23)
        ax.legend(loc="best", frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.set_layout_engine("constrained")


def camera(data, key, rate=False):
    return [
        (case[:3], [row["time"] for row in data[case]], [
            row["rates"][key] if rate else row["camera"][key] for row in data[case]
        ]) for case in ("C13_G13", "C14_G14")
    ]


def point(data, name, cases):
    traces = []
    for case in cases:
        rows = data[case]
        values = [row["landmarks"][name].get("y", float("nan")) for row in rows]
        # Lines end at the image edge. The CSV retains out-of-frame projections.
        values = [v if 0 <= v <= 360 else float("nan") for v in values]
        traces.append((case, [row["time"] for row in rows], values))
    return traces


def create_charts(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    handoff = json.loads((path / "handoff-b-four-way.json").read_text(encoding="utf-8"))
    keys = ["C13_G13", "C14_G13", "C13_G14", "C14_G14"]
    data = {case: [row for row in handoff["samples"] if row["case"] == case] for case in keys}
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), dpi=145)
    fields = [
        ("Camera altitude Y", "m", lambda d: camera(d, "worldY")),
        ("Vertical camera velocity", "m/s", lambda d: camera(d, "worldY", True)),
        ("Pitch", "degrees", lambda d: camera(d, "pitch")),
        ("Pitch rate", "degrees/s", lambda d: camera(d, "pitch", True)),
        ("Far bridge coping", "screen v (px)", lambda d: point(d, "stage3FarBridgeCoping", [keys[0], keys[-1]])),
        ("Foreground eave bend", "screen v (px)", lambda d: point(d, "stage3ForeEaveBend", keys)),
    ]
    chart(fig, axes, data, fields, focus=handoff["focusTime"])
    fig.suptitle("Stage 3 handoff | C = camera, G = whitebox layout | screen v increases downward", fontsize=14)
    fig.savefig(path / "handoff-b-curves.png")
    plt.close(fig)

    def motion_version(version):
        with (path / f"motion-{version}-60fps.csv").open(encoding="utf-8-sig", newline="") as source:
            return list(csv.DictReader(source))

    motion = {version: motion_version(version) for version in ("v13", "v14")}

    def trace(data, field):
        return [(v, [float(r["time_s"]) for r in rows], [float(r[field]) for r in rows])
                for v, rows in data.items()]

    fig, axes = plt.subplots(3, 2, figsize=(13, 9), dpi=145)
    fields = [
        ("Lateral speed in quarry axes", "m/s", lambda d: trace(d, "site_lateral_mps")),
        ("Vertical world speed", "m/s", lambda d: trace(d, "world_y_m_per_s")),
        ("Pitch rate", "degrees/s", lambda d: trace(d, "pitch_deg_per_s")),
        ("Yaw rate", "degrees/s", lambda d: trace(d, "yaw_deg_per_s")),
        ("Roll rate", "degrees/s", lambda d: trace(d, "roll_deg_per_s")),
        ("FOV rate", "degrees/s", lambda d: trace(d, "fov_deg_per_s")),
    ]
    chart(fig, axes, motion, fields, markers=[14, 19, 20.5])
    fig.suptitle("Stage 3 camera kinematics | 60 fps", fontsize=14)
    fig.savefig(path / "motion-v13-v14.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.evidence / "reprojection.json").read_text(encoding="utf-8"))
    create_stills(args, data)
    if data.get("version") == "v15" or data.get("layoutLabels"):
        create_reference_stills(args, data)
    elif (args.evidence / "handoff-b-four-way.json").exists():
        create_charts(args.evidence)


if __name__ == "__main__":
    main()
