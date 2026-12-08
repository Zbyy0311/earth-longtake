#!/usr/bin/env python3
"""Multi-frame landmark ray triangulation and metric-scale feasibility report.

The tool deliberately treats image observations as measurements, not as scene
instructions. It supports manually-authored endpoint segments and the project's
existing `anchors[].markers[]` point format. A camera CSV exported by
check-film-motion.mjs is accepted directly; JSON camera samples are accepted as
well. Pixel coordinates use the 920x360 crop and pixel-center convention.

Example:
  python scripts/check-haul-triangulation.py \
    --observations scripts/haul-v2-triangulation-landmarks.json \
    --cameras output/v2-cam-proto/full-film-motion.csv \
    --out output/haul-triangulation-v2

For metric-size checks, each segment needs a known `lengthMeters` and a
`metricSource`. Those values are model/reference measurements, not estimates
made by this script. With unknown target motion, cross-frame triangulation is
reported as non-identifiable instead of silently treating the target as static.

Explicit paired-observation schema:
  {"dimensionsPx":{"width":920,"height":360},"nativeTimeline":{"fps":24},
   "segments":[{"id":"belt","label":"left belt",
     "endpoints":[{"id":"lower"},{"id":"upper"}],
     "lengthMeters":120,"metricSource":"proxy CAD length",
     "observations":[{"nativeFrame":222,
       "endpoints":{"lower":[120,290],"upper":[360,140]}}]}]}
The coordinate arrays are integer pixel indices; x/y centers are shifted by
0.5 pixels by default. If `moving` is true, provide `motionByFrame` poses keyed
by native frame (or time string), each with `position` and optional quaternion.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


EPS = 1.0e-10


@dataclass
class Camera:
    time: float
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]  # x, y, z, w
    projection: tuple[float, ...]  # Three.js column-major projection matrix
    near: float | None = None
    frame: int | None = None


@dataclass
class Ray:
    frame: int | None
    time: float
    pixel: tuple[float, float]
    origin: tuple[float, float, float]
    direction: tuple[float, float, float]
    camera: Camera
    uncertainty_px: float | None = None


def vadd(a, b): return tuple(x + y for x, y in zip(a, b))
def vsub(a, b): return tuple(x - y for x, y in zip(a, b))
def vmul(a, s): return tuple(x * s for x in a)
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(a): return math.sqrt(max(0.0, dot(a, a)))


def normalize(a):
    length = norm(a)
    if length < EPS:
        raise ValueError("Cannot normalize a zero-length vector")
    return vmul(a, 1.0 / length)


def qnormalize(q):
    length = math.sqrt(sum(x * x for x in q))
    if length < EPS:
        raise ValueError("Camera quaternion has zero length")
    return tuple(x / length for x in q)


def qrotate(q, v):
    # Optimized quaternion-vector rotation (x,y,z,w).
    x, y, z, w = q
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return (
        v[0] + w * tx + y * tz - z * ty,
        v[1] + w * ty + z * tx - x * tz,
        v[2] + w * tz + x * ty - y * tx,
    )


def qconjugate(q): return (-q[0], -q[1], -q[2], q[3])


def q_slerp(a, b, t):
    a, b = qnormalize(a), qnormalize(b)
    cosine = sum(x * y for x, y in zip(a, b))
    if cosine < 0.0:
        b = tuple(-x for x in b)
        cosine = -cosine
    if cosine > 0.9995:
        return qnormalize(tuple(x + t * (y - x) for x, y in zip(a, b)))
    theta = math.acos(max(-1.0, min(1.0, cosine)))
    sine = math.sin(theta)
    wa = math.sin((1.0 - t) * theta) / sine
    wb = math.sin(t * theta) / sine
    return tuple(wa * x + wb * y for x, y in zip(a, b))


def matrix_quaternion_from_view(view):
    """Recover camera-to-world rotation from a rigid Three.js view matrix."""
    if len(view) != 16:
        raise ValueError("view matrix must contain 16 column-major values")
    # The view's rotation is world-to-camera. Transpose it for camera-to-world.
    m00, m01, m02 = view[0], view[4], view[8]
    m10, m11, m12 = view[1], view[5], view[9]
    m20, m21, m22 = view[2], view[6], view[10]
    # Convert the camera-to-world 3x3 (transpose of the view rotation).
    r00, r01, r02 = m00, m10, m20
    r10, r11, r12 = m01, m11, m21
    r20, r21, r22 = m02, m12, m22
    trace = r00 + r11 + r22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = ((r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s)
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(max(EPS, 1.0 + r00 - r11 - r22)) * 2.0
        q = (0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s)
    elif r11 > r22:
        s = math.sqrt(max(EPS, 1.0 + r11 - r00 - r22)) * 2.0
        q = ((r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s)
    else:
        s = math.sqrt(max(EPS, 1.0 + r22 - r00 - r11)) * 2.0
        q = ((r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s)
    return qnormalize(q)


def view_position(view):
    # For rigid camera matrices, camera position = -R^T * translation.
    return (
        -(view[0] * view[12] + view[1] * view[13] + view[2] * view[14]),
        -(view[4] * view[12] + view[5] * view[13] + view[6] * view[14]),
        -(view[8] * view[12] + view[9] * view[13] + view[10] * view[14]),
    )


def parse_camera(raw: dict[str, Any], fallback_time: float | None = None) -> Camera:
    time = raw.get("t", raw.get("time", raw.get("timeSeconds", fallback_time)))
    if time is None:
        fps = float(raw.get("fps", 60.0))
        time = float(raw.get("frame", 0)) / fps
    time = float(time)

    view = raw.get("view")
    if view is None and all(f"view{i}" in raw for i in range(16)):
        view = [float(raw[f"view{i}"]) for i in range(16)]
    if isinstance(view, dict): view = view.get("elements")
    position = raw.get("p", raw.get("position"))
    if position is None and all(k in raw for k in ("x", "y", "z")):
        position = [raw["x"], raw["y"], raw["z"]]
    quaternion = raw.get("q", raw.get("quaternion"))
    if quaternion is None and all(k in raw for k in ("qx", "qy", "qz", "qw")):
        quaternion = [raw["qx"], raw["qy"], raw["qz"], raw["qw"]]
    if isinstance(quaternion, dict): quaternion = [quaternion[k] for k in ("x", "y", "z", "w")]
    if view is not None:
        view = [float(x) for x in view]
        # export-haul-calibration-camera.mjs writes p/q and view together. p/q
        # may be local to a parent; the rigid view matrix is world-to-camera.
        position = view_position(view)
        quaternion = matrix_quaternion_from_view(view)
    if position is None or quaternion is None:
        raise ValueError("Camera sample requires position and quaternion, or a rigid view matrix")

    projection = raw.get("projection")
    if isinstance(projection, dict): projection = projection.get("elements")
    if projection is None and all(f"projection{i}" in raw for i in range(16)):
        projection = [float(raw[f"projection{i}"]) for i in range(16)]
    if projection is None:
        # Fallback perspective matrix from vertical FOV and aspect.
        fov = raw.get("fov")
        aspect = raw.get("aspect")
        if fov is None or aspect is None:
            raise ValueError("Camera sample requires a projection matrix, or both fov and aspect")
        fy = 1.0 / math.tan(math.radians(float(fov)) / 2.0)
        near = float(raw.get("near", 0.1))
        far = float(raw.get("far", 2000.0))
        projection = [0.0] * 16
        projection[0], projection[5] = fy / float(aspect), fy
        projection[10], projection[11] = (far + near) / (near - far), -1.0
        projection[14] = 2.0 * far * near / (near - far)
    projection = tuple(float(x) for x in projection)
    if len(projection) != 16 or abs(projection[0]) < EPS or abs(projection[5]) < EPS:
        raise ValueError("Perspective projection must have 16 values and nonzero x/y scales")
    frame = raw.get("frame")
    return Camera(time, tuple(float(x) for x in position), qnormalize(tuple(float(x) for x in quaternion)), projection,
                  float(raw["near"]) if raw.get("near") not in (None, "") else None,
                  int(frame) if frame not in (None, "") else None)


def read_cameras(path: Path, branch: str | None):
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if branch:
            rows = [r for r in rows if r.get("branch", branch) == branch]
        cameras = []
        for r in rows:
            if r.get("t", "") == "": continue
            cameras.append(parse_camera(r))
        meta = {"sourceFormat": "check-film-motion CSV", "branchFilter": branch}
        return sorted(cameras, key=lambda c: c.time), meta
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    raw_samples = data.get("samples", data.get("cameras", data.get("frames"))) if isinstance(data, dict) else data
    if raw_samples is None and isinstance(data, dict) and all(str(key).isdigit() for key in data):
        raw_samples = {key: {"t": int(key) / 24, **sample} for key, sample in data.items()}
    if isinstance(raw_samples, dict):
        converted = []
        for key, sample in raw_samples.items():
            if not isinstance(sample, dict):
                continue
            entry = dict(sample)
            entry.setdefault("frame", int(key) if str(key).lstrip("-+").isdigit() else None)
            converted.append(entry)
        raw_samples = converted
    if not isinstance(raw_samples, list):
        raise ValueError("Camera JSON must be a list or contain samples/cameras/frames")
    cameras = [parse_camera(row) for row in raw_samples]
    meta = dict(data.get("metadata", {})) if isinstance(data, dict) else {}
    meta.setdefault("sourceFormat", "frame-keyed camera sample object" if isinstance(data, dict) and not any(k in data for k in ("samples", "cameras", "frames")) else "camera sample array")
    meta.setdefault("sampleCount", len(cameras))
    return sorted(cameras, key=lambda c: c.time), meta


def camera_at(cameras: list[Camera], time: float) -> Camera:
    if not cameras:
        raise ValueError("No camera samples available")
    lo, hi = 0, len(cameras) - 1
    if time < cameras[0].time - 1e-9 or time > cameras[-1].time + 1e-9:
        raise ValueError(f"Observation time {time:.6f}s is outside camera sample range [{cameras[0].time:.6f}, {cameras[-1].time:.6f}]")
    if time <= cameras[0].time + 1e-9: return cameras[0]
    if time >= cameras[-1].time - 1e-9: return cameras[-1]
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if cameras[mid].time <= time: lo = mid
        else: hi = mid
    a, b = cameras[lo], cameras[hi]
    if abs(time - a.time) < 1e-9: return a
    if abs(time - b.time) < 1e-9: return b
    alpha = (time - a.time) / (b.time - a.time)
    position = tuple(x + alpha * (y - x) for x, y in zip(a.position, b.position))
    projection = tuple(x + alpha * (y - x) for x, y in zip(a.projection, b.projection))
    near = None if a.near is None or b.near is None else a.near + alpha * (b.near - a.near)
    return Camera(time, position, q_slerp(a.quaternion, b.quaternion, alpha), projection, near, None)


def pixel_ray(camera: Camera, x: float, y: float, width: int, height: int, pixel_center: float):
    px, py = x + pixel_center, y + pixel_center
    ndc_x = 2.0 * px / width - 1.0
    ndc_y = 1.0 - 2.0 * py / height
    p = camera.projection
    local = normalize(((ndc_x + p[8]) / p[0], (ndc_y + p[9]) / p[5], -1.0))
    direction = normalize(qrotate(camera.quaternion, local))
    return Ray(camera.frame, camera.time, (px, py), camera.position, direction, camera)


def solve_linear(a, b):
    """Small dense Gaussian solve; returns None for rank-deficient systems."""
    n = len(b)
    m = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < EPS: return None
        m[col], m[pivot] = m[pivot], m[col]
        scale = m[col][col]
        m[col] = [x / scale for x in m[col]]
        for row in range(n):
            if row == col: continue
            factor = m[row][col]
            if abs(factor) < EPS: continue
            m[row] = [x - factor * y for x, y in zip(m[row], m[col])]
    return tuple(m[i][-1] for i in range(n))


def closest_rays(a: Ray, b: Ray):
    u, v, w = a.direction, b.direction, vsub(a.origin, b.origin)
    uv, uw, vw = dot(u, v), dot(u, w), dot(v, w)
    denom = 1.0 - uv * uv
    if abs(denom) < EPS:
        return {"status": "parallel", "depthA": None, "depthB": None, "separationM": None, "behind": None}
    depth_a = (uv * vw - uw) / denom
    depth_b = (vw - uv * uw) / denom
    pa, pb = vadd(a.origin, vmul(u, depth_a)), vadd(b.origin, vmul(v, depth_b))
    return {"status": "closest_line_approach", "depthA": depth_a, "depthB": depth_b,
            "separationM": norm(vsub(pa, pb)), "midpoint": vmul(vadd(pa, pb), 0.5),
            "behind": depth_a <= 0.0 or depth_b <= 0.0}


def fit_point(rays: list[Ray]):
    # Minimize sum ||(I-dd^T)(X-p)||^2 over all observed lines.
    m = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for ray in rays:
        d, p = ray.direction, ray.origin
        sigma = max(1.0, ray.uncertainty_px or 1.0)
        weight = 1.0 / (sigma * sigma)
        proj = [[(1.0 if i == j else 0.0) - d[i] * d[j] for j in range(3)] for i in range(3)]
        for i in range(3):
            rhs[i] += weight * sum(proj[i][j] * p[j] for j in range(3))
            for j in range(3): m[i][j] += weight * proj[i][j]
    return solve_linear(m, rhs)


def reprojection_residuals(point, rays, segment, width, height, use_uncertainty=False):
    residuals = []
    for ray in rays:
        pose = motion_pose(segment, ray.frame, ray.time)
        if pose is None: return None
        translation, rotation, scale = pose
        scaled_point = tuple(point[i] * scale[i] for i in range(3))
        world_point = vadd(translation, qrotate(rotation, scaled_point))
        projected = project(ray.camera, world_point, width, height)
        if projected is None: return None
        scale_weight = 1.0 / max(1.0, ray.uncertainty_px or 1.0) if use_uncertainty else 1.0
        residuals.extend(((projected[0][0] - ray.pixel[0]) * scale_weight,
                          (projected[0][1] - ray.pixel[1]) * scale_weight))
    return residuals


def refine_point_reprojection(seed, rays, segment, width, height):
    """Gauss-Newton refine the line-fit seed against pixel reprojection error."""
    if seed is None or len(rays) < 2: return seed
    point = tuple(seed)
    residual = reprojection_residuals(point, rays, segment, width, height, use_uncertainty=True)
    if residual is None: return point
    cost = dot(residual, residual)
    damping = 1.0e-6
    for _ in range(50):
        jacobian = [[0.0] * 3 for _ in residual]
        for axis in range(3):
            step = max(1.0e-3, abs(point[axis]) * 1.0e-6)
            shifted = list(point)
            shifted[axis] += step
            shifted_residual = reprojection_residuals(tuple(shifted), rays, segment, width, height, use_uncertainty=True)
            if shifted_residual is None: return point
            for row in range(len(residual)):
                jacobian[row][axis] = (shifted_residual[row] - residual[row]) / step
        normal = [[0.0] * 3 for _ in range(3)]
        gradient = [0.0] * 3
        for row, value in zip(jacobian, residual):
            for i in range(3):
                gradient[i] += row[i] * value
                for j in range(3): normal[i][j] += row[i] * row[j]
        for i in range(3): normal[i][i] += damping * max(1.0, normal[i][i])
        delta = solve_linear(normal, [-g for g in gradient])
        if delta is None: break
        if norm(delta) < 1.0e-5: break
        accepted = False
        alpha = 1.0
        for _ in range(12):
            candidate = vadd(point, vmul(delta, alpha))
            candidate_residual = reprojection_residuals(candidate, rays, segment, width, height, use_uncertainty=True)
            candidate_cost = dot(candidate_residual, candidate_residual) if candidate_residual is not None else math.inf
            if candidate_cost < cost:
                point, residual, cost = candidate, candidate_residual, candidate_cost
                damping = max(1.0e-10, damping * 0.3)
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            damping *= 10.0
            if damping > 1.0e8: break
    return point


def direction_angles(direction):
    d = normalize(direction)
    return math.atan2(d[2], d[0]), math.asin(max(-1.0, min(1.0, d[1])))


def fixed_segment_points(params, length):
    mx, my, mz, yaw, pitch = params
    axis = (math.cos(pitch) * math.cos(yaw), math.sin(pitch), math.cos(pitch) * math.sin(yaw))
    midpoint = (mx, my, mz)
    half = length * 0.5
    return vsub(midpoint, vmul(axis, half)), vadd(midpoint, vmul(axis, half))


def fixed_segment_residuals(params, length, rows, segment, cameras, width, height, weighted,
                            require_front=True, pixel_center=0.5, max_depth_m=None):
    local_a, local_b = fixed_segment_points(params, length)
    residuals, depths, per_frame = [], [], []
    for row in rows:
        camera = camera_at(cameras, row["time"])
        pose = motion_pose(segment, row["frame"], row["time"])
        if pose is None: return None
        translation, rotation, scale = pose
        world_points = [
            vadd(translation, qrotate(rotation, tuple(local_a[k] * scale[k] for k in range(3)))),
            vadd(translation, qrotate(rotation, tuple(local_b[k] * scale[k] for k in range(3)))),
        ]
        observed = [(p[0] + pixel_center, p[1] + pixel_center) for p in row["points"]]
        predicted, frame_depths = [], []
        for i, point in enumerate(world_points):
            projected = project(camera, point, width, height)
            if projected is None: return None
            xy, depth = projected
            if require_front and depth <= max(camera.near or 0.0, 0.0) + 1.0e-6: return None
            if max_depth_m is not None and depth > max_depth_m: return None
            predicted.append(xy)
            frame_depths.append(depth)
            depths.append(depth)
            sigma_values = row.get("endpointUncertaintyPx") or []
            sigma = sigma_values[i] if i < len(sigma_values) else None
            if sigma is None:
                val = observed[i]
                sigma = val.get("uncertaintyPx") if isinstance(val, dict) else None
            divisor = max(1.0, float(sigma or 1.0)) if weighted else 1.0
            residuals.extend(((xy[0] - observed[i][0]) / divisor,
                              (xy[1] - observed[i][1]) / divisor))
        obs_length = norm(vec_segment(observed[0], observed[1]))
        pred_length = norm(vec_segment(predicted[0], predicted[1]))
        obs_angle = segment_angle(observed[0], observed[1])
        pred_angle = segment_angle(predicted[0], predicted[1])
        per_frame.append({"frame": row["frame"], "timeSeconds": row["time"],
                          "observedLengthPx": obs_length, "fixedLengthProjectedPx": pred_length,
                          "observedToFixedLengthScreenRatio": obs_length / pred_length if pred_length > EPS else None,
                          "screenLengthDeviationPercent": (obs_length / pred_length - 1.0) * 100.0 if pred_length > EPS else None,
                          "observedTiltDeg": obs_angle, "fixedLengthTiltDeg": pred_angle,
                          "tiltErrorDeg": angle_delta(obs_angle, pred_angle),
                          "depthA_m": frame_depths[0], "depthB_m": frame_depths[1],
                          "nearPlaneM": camera.near})
    return residuals, depths, per_frame


def params_from_endpoints(a, b):
    midpoint = vmul(vadd(a, b), 0.5)
    yaw, pitch = direction_angles(vsub(b, a))
    return [midpoint[0], midpoint[1], midpoint[2], yaw, pitch]


def camera_world_point_at_pixel(camera, pixel, depth, width, height, pixel_center=0.5):
    px, py = pixel[0] + pixel_center, pixel[1] + pixel_center
    ndc_x, ndc_y = 2.0 * px / width - 1.0, 1.0 - 2.0 * py / height
    p = camera.projection
    local = ((ndc_x + p[8]) / p[0] * depth,
             (ndc_y + p[9]) / p[5] * depth, -depth)
    return vadd(camera.position, qrotate(camera.quaternion, local))


def world_to_asset_point(world_point, segment, frame, time):
    pose = motion_pose(segment, frame, time)
    if pose is None: return None
    translation, rotation, scale = pose
    unscaled = qrotate(qconjugate(rotation), vsub(world_point, translation))
    return tuple(unscaled[i] / scale[i] for i in range(3))


def fit_fixed_length_positive(segment, cameras, width, height, pixel_center=0.5, max_depth_m=2000.0):
    """Multi-start weighted fit of one static rigid segment with exact source length and positive depth."""
    length, rows = segment.get("lengthMeters"), segment["rows"]
    if not length or len(segment["endpointIds"]) != 2 or not rows:
        return {"status": "not_applicable", "reason": "requires a two-endpoint segment and source-spec length"}
    length = float(length)
    endpoint_ids = segment["endpointIds"]
    seeds, seed_sources = [], []
    seed_a = segment.get("unconstrainedPointSeeds", {}).get(segment["endpointIds"][0])
    seed_b = segment.get("unconstrainedPointSeeds", {}).get(segment["endpointIds"][1])
    if seed_a and seed_b:
        seeds.append(params_from_endpoints(seed_a, seed_b))
        seed_sources.append("unconstrained_endpoint_fit")
    initial_points = segment.get("candidateInitialPoints", {})
    initial_keys = segment.get("initialFitEndpointKeys") or endpoint_ids
    init_a = initial_points.get(initial_keys[0]) if len(initial_keys) > 0 else None
    init_b = initial_points.get(initial_keys[1]) if len(initial_keys) > 1 else None
    if init_a is not None and init_b is not None:
        seeds.append(params_from_endpoints(init_a, init_b))
        seed_sources.append("candidate_fit_file_initial_guess_only")
    multipliers = (.45, .70, 1.0, 1.45, 2.2, 3.4, 5.2)
    for row in rows:
        camera = camera_at(cameras, row["time"])
        pose = motion_pose(segment, row["frame"], row["time"])
        if pose is None: continue
        _, _, scale = pose
        effective_length = length * math.sqrt(sum(v*v for v in scale) / 3.0)
        observed_length = norm(vec_segment(row["points"][0], row["points"][1]))
        if observed_length < 1.0: continue
        depth0 = max((camera.near or .1) * 2.0, effective_length * camera.projection[5] * height * .5 / observed_length)
        center_px = ((row["points"][0][0] + row["points"][1][0]) * .5,
                     (row["points"][0][1] + row["points"][1][1]) * .5)
        for multiplier in multipliers:
            depth = depth0 * multiplier
            world_a = camera_world_point_at_pixel(camera, row["points"][0], depth, width, height, pixel_center)
            world_b = camera_world_point_at_pixel(camera, row["points"][1], depth, width, height, pixel_center)
            center = camera_world_point_at_pixel(camera, center_px, depth, width, height, pixel_center)
            local_a = world_to_asset_point(world_a, segment, row["frame"], row["time"])
            local_b = world_to_asset_point(world_b, segment, row["frame"], row["time"])
            local_center = world_to_asset_point(center, segment, row["frame"], row["time"])
            if local_a is None or local_b is None or local_center is None: continue
            yaw, pitch = direction_angles(vsub(local_b, local_a))
            seeds.append([*local_center, yaw, pitch])
            seed_sources.append(f"positive_backprojection_{multiplier:.2f}x_frame_{row['frame']}")
            if len(seeds) >= 36: break
        if len(seeds) >= 36: break

    attempts, best = [], None
    for seed_index, seed in enumerate(seeds):
        state = list(seed)
        current = fixed_segment_residuals(state, length, rows, segment, cameras, width, height, weighted=True, pixel_center=pixel_center, max_depth_m=max_depth_m)
        if current is None: continue
        residual, depths, per_frame = current
        cost, damping = dot(residual, residual), 1.0e-4
        iterations = 0
        for iterations in range(80):
            jacobian = [[0.0] * 5 for _ in residual]
            valid = True
            for axis in range(5):
                step = 1.0e-4 if axis >= 3 else max(1.0e-4, abs(state[axis]) * 1.0e-6)
                shifted = list(state); shifted[axis] += step
                shifted_result = fixed_segment_residuals(shifted, length, rows, segment, cameras, width, height, weighted=True, pixel_center=pixel_center, max_depth_m=max_depth_m)
                if shifted_result is None:
                    valid = False; break
                for ri, value in enumerate(residual): jacobian[ri][axis] = (shifted_result[0][ri] - value) / step
            if not valid: break
            normal, gradient = [[0.0] * 5 for _ in range(5)], [0.0] * 5
            for jr, value in zip(jacobian, residual):
                for i in range(5):
                    gradient[i] += jr[i] * value
                    for j in range(5): normal[i][j] += jr[i] * jr[j]
            for i in range(5): normal[i][i] += damping * max(1.0, normal[i][i])
            delta = solve_linear(normal, [-g for g in gradient])
            if delta is None or norm(delta) < 1.0e-5: break
            accepted, alpha = False, 1.0
            for _ in range(16):
                candidate = [state[i] + alpha * delta[i] for i in range(5)]
                candidate[3] = (candidate[3] + math.pi) % (2.0 * math.pi) - math.pi
                candidate[4] = max(-math.pi*.499, min(math.pi*.499, candidate[4]))
                result = fixed_segment_residuals(candidate, length, rows, segment, cameras, width, height, weighted=True, pixel_center=pixel_center, max_depth_m=max_depth_m)
                new_cost = dot(result[0], result[0]) if result is not None else math.inf
                if new_cost < cost:
                    state, residual, depths, per_frame = candidate, result[0], result[1], result[2]
                    cost = new_cost; damping = max(1.0e-8, damping*.35); accepted = True; break
                alpha *= .5
            if not accepted:
                damping *= 10.0
                if damping > 1.0e8: break
        raw = fixed_segment_residuals(state, length, rows, segment, cameras, width, height, weighted=False, pixel_center=pixel_center, max_depth_m=max_depth_m)
        if raw is None: continue
        raw_residual, positive_depths, per_frame = raw
        endpoint_errors = [math.hypot(raw_residual[i], raw_residual[i+1]) for i in range(0,len(raw_residual),2)]
        maximum_depth = max(positive_depths)
        candidate = {
            "status": "positive_depth_solution_depth_limit_active" if maximum_depth >= max_depth_m * .999 else "positive_depth_solution",
            "depthLimitActive": maximum_depth >= max_depth_m * .999,
            "initialization": seed_sources[seed_index],
            "multiStartCount": len(seeds), "iterations": iterations, "sourceSpecLengthM": length,
            "maxAllowedDepthM": max_depth_m, "maximumDepthM": maximum_depth,
            "fittedEndpointsLocalM": [list(p) for p in fixed_segment_points(state, length)],
            "fittedMidpointLocalM": state[:3], "fittedDirectionYawPitchRad": state[3:5],
            "allObservationsInFrontOfNearPlane": True, "minimumDepthM": min(positive_depths),
            "rmsEndpointReprojectionPx": math.sqrt(sum(e*e for e in endpoint_errors)/len(endpoint_errors)) if endpoint_errors else None,
            "medianEndpointReprojectionPx": statistics.median(endpoint_errors) if endpoint_errors else None,
            "maxEndpointReprojectionPx": max(endpoint_errors) if endpoint_errors else None,
            "weightedRmsCoordinateResidualSigma": math.sqrt(cost/max(1,len(residual))),
            "perFrame": per_frame,
            "uncertaintyPolicy": "Reprojection coordinate residuals weighted by 1/sigmaPx; source-confidence labels remain explicit.",
        }
        attempts.append({"initialization":seed_sources[seed_index],"weightedRmsCoordinateResidualSigma":candidate["weightedRmsCoordinateResidualSigma"]})
        if best is None or candidate["weightedRmsCoordinateResidualSigma"] < best["weightedRmsCoordinateResidualSigma"]: best=candidate
    if best is None:
        return {"status":"no_positive_depth_solution","sourceSpecLengthM":length,"multiStartCount":len(seeds),
                "validPositiveDepthStarts":0,"attempts":attempts,
                "note":"No multi-start solution kept both endpoints in front of the camera near plane; unconstrained diagnostics remain separate."}
    best["validPositiveDepthStarts"] = len(attempts)
    best["attempts"] = attempts
    return best


def fixed_point_residuals(point, rows, segment, cameras, width, height, weighted,
                          require_front=True, pixel_center=0.5, max_depth_m=None):
    residuals, depths, per_frame = [], [], []
    for row in rows:
        camera = camera_at(cameras, row["time"])
        pose = motion_pose(segment, row["frame"], row["time"])
        if pose is None: return None
        translation, rotation, scale = pose
        local = tuple(point[i] * scale[i] for i in range(3))
        world = vadd(translation, qrotate(rotation, local))
        projected = project(camera, world, width, height)
        if projected is None: return None
        xy, depth = projected
        if require_front and depth <= max(camera.near or 0.0, 0.0) + 1.0e-6: return None
        if max_depth_m is not None and depth > max_depth_m: return None
        raw_target = row["points"][0]
        target = (raw_target[0] + pixel_center, raw_target[1] + pixel_center)
        sigma_values = row.get("endpointUncertaintyPx") or []
        sigma = sigma_values[0] if sigma_values else (target.get("uncertaintyPx") if isinstance(target, dict) else None)
        divisor = max(1.0, float(sigma or 1.0)) if weighted else 1.0
        residuals.extend(((xy[0] - target[0]) / divisor, (xy[1] - target[1]) / divisor))
        depths.append(depth)
        error = math.hypot(xy[0] - target[0], xy[1] - target[1])
        per_frame.append({"frame": row["frame"], "timeSeconds": row["time"],
                          "residualPx": error, "depthM": depth, "nearPlaneM": camera.near})
    return residuals, depths, per_frame


def fit_fixed_point_positive(segment, cameras, width, height, pixel_center=0.5, max_depth_m=2000.0):
    """Multi-start fixed physical point fit constrained in front of every near plane."""
    rows = segment["rows"]
    if len(segment["endpointIds"]) != 1 or len(rows) < 2:
        return {"status": "single_frame_insufficient_for_depth" if rows else "not_applicable",
                "observationCount": len(rows), "multiStartCount": 0}
    endpoint_id = segment["endpointIds"][0]
    seeds, sources = [], []
    seed = segment.get("unconstrainedPointSeeds", {}).get(endpoint_id)
    if seed:
        seeds.append(list(seed)); sources.append("unconstrained_point_fit")
    init_key = segment.get("initialFitEndpointKeys", [endpoint_id])[0]
    candidate_seed = segment.get("candidateInitialPoints", {}).get(init_key)
    if candidate_seed is not None:
        seeds.append(list(candidate_seed)); sources.append("candidate_fit_file_initial_guess_only")
    for row in rows:
        camera = camera_at(cameras, row["time"])
        point_pixel = row["points"][0]
        # Absolute point depth is not supplied by a screen mark. Search
        # logarithmically across plausible scene depths and fit all frames.
        for depth in (8.0, 16.0, 30.0, 55.0, 90.0, 140.0, 220.0, 350.0, 550.0, 850.0, 1300.0, 1900.0):
            world = camera_world_point_at_pixel(camera, point_pixel, depth, width, height, pixel_center)
            local = world_to_asset_point(world, segment, row["frame"], row["time"])
            if local is not None:
                seeds.append(list(local)); sources.append(f"positive_backprojection_{depth:.0f}m_frame_{row['frame']}")
            if len(seeds) >= 40: break
        if len(seeds) >= 40: break
    attempts, best = [], None
    for seed_i, seed_point in enumerate(seeds):
        state = list(seed_point)
        current = fixed_point_residuals(state, rows, segment, cameras, width, height, weighted=True, pixel_center=pixel_center, max_depth_m=max_depth_m)
        if current is None: continue
        residual, depths, per_frame = current
        cost, damping, iterations = dot(residual,residual), 1e-4, 0
        for iterations in range(80):
            jac = [[0.0]*3 for _ in residual]
            valid = True
            for axis in range(3):
                step=max(1e-4,abs(state[axis])*1e-6)
                shifted=list(state); shifted[axis]+=step
                result=fixed_point_residuals(shifted,rows,segment,cameras,width,height,weighted=True,pixel_center=pixel_center,max_depth_m=max_depth_m)
                if result is None: valid=False; break
                for ri,value in enumerate(residual): jac[ri][axis]=(result[0][ri]-value)/step
            if not valid: break
            normal=[[0.0]*3 for _ in range(3)]; gradient=[0.0]*3
            for jr,value in zip(jac,residual):
                for i in range(3):
                    gradient[i]+=jr[i]*value
                    for j in range(3): normal[i][j]+=jr[i]*jr[j]
            for i in range(3): normal[i][i]+=damping*max(1.0,normal[i][i])
            delta=solve_linear(normal,[-g for g in gradient])
            if delta is None or norm(delta)<1e-5: break
            accepted=False; alpha=1.0
            for _ in range(16):
                candidate=vadd(state,vmul(delta,alpha))
                result=fixed_point_residuals(candidate,rows,segment,cameras,width,height,weighted=True,pixel_center=pixel_center,max_depth_m=max_depth_m)
                new_cost=dot(result[0],result[0]) if result is not None else math.inf
                if new_cost<cost:
                    state,residual,depths,per_frame=candidate,result[0],result[1],result[2]
                    cost=new_cost; damping=max(1e-8,damping*.35); accepted=True; break
                alpha*=.5
            if not accepted:
                damping*=10
                if damping>1e8: break
        raw=fixed_point_residuals(state,rows,segment,cameras,width,height,weighted=False,pixel_center=pixel_center,max_depth_m=max_depth_m)
        if raw is None: continue
        errors=[raw[2][i]['residualPx'] for i in range(len(raw[2]))]
        maximum_depth=max(raw[1])
        candidate_report={"status":"positive_depth_solution_depth_limit_active" if maximum_depth>=max_depth_m*.999 else "positive_depth_solution",
          "depthLimitActive":maximum_depth>=max_depth_m*.999,"initialization":sources[seed_i],
          "multiStartCount":len(seeds),"iterations":iterations,"fittedPointLocalM":state,
          "allObservationsInFrontOfNearPlane":True,"minimumDepthM":min(raw[1]),
          "maximumDepthM":maximum_depth,"maxAllowedDepthM":max_depth_m,
          "rmsReprojectionPx":math.sqrt(sum(e*e for e in errors)/len(errors)),
          "medianReprojectionPx":statistics.median(errors),"maxReprojectionPx":max(errors),
          "weightedRmsCoordinateResidualSigma":math.sqrt(cost/max(1,len(residual))),"perFrame":raw[2]}
        attempts.append({"initialization":sources[seed_i],"weightedRmsCoordinateResidualSigma":candidate_report['weightedRmsCoordinateResidualSigma']})
        if best is None or candidate_report['weightedRmsCoordinateResidualSigma']<best['weightedRmsCoordinateResidualSigma']: best=candidate_report
    if best is None:
        return {"status":"no_positive_depth_solution","multiStartCount":len(seeds),"validPositiveDepthStarts":0,"attempts":attempts}
    best['validPositiveDepthStarts']=len(attempts); best['attempts']=attempts
    return best


def camera_coordinates(camera: Camera, world_point):
    return qrotate(qconjugate(camera.quaternion), vsub(world_point, camera.position))


def project(camera: Camera, world_point, width: int, height: int):
    x, y, z = camera_coordinates(camera, world_point)
    # Keep a signed camera-space depth so the unconstrained theoretical fit can
    # still report an image residual for points behind the camera. Such a fit is
    # explicitly marked as physically invalid by its negative ray depth.
    if abs(z) < EPS: return None
    p = camera.projection
    ndc_x = p[0] * x / -z - p[8]
    ndc_y = p[5] * y / -z - p[9]
    return ((ndc_x + 1.0) * 0.5 * width, (1.0 - ndc_y) * 0.5 * height), -z


def vec_segment(a, b): return (b[0] - a[0], b[1] - a[1])
def segment_angle(a, b): return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
def angle_delta(a, b): return (a - b + 180.0) % 360.0 - 180.0


def observation_time(row, source_fps):
    for key in ("timeSeconds", "nativeTimeSeconds", "requestedTimeSeconds", "time", "t"):
        if row.get(key) is not None: return float(row[key])
    if row.get("frame") is not None: return float(row["frame"]) / source_fps
    if row.get("nativeFrame") is not None: return float(row["nativeFrame"]) / source_fps
    raise ValueError("Each observation needs a timeSeconds/nativeFrame/frame value")


def point_xy(value):
    if isinstance(value, dict): return float(value["x"]), float(value["y"])
    return float(value[0]), float(value[1])


def normalize_data(data):
    """Normalize explicit segments and the project's legacy anchor format."""
    width = int(data.get("dimensionsPx", {}).get("width", 920))
    height = int(data.get("dimensionsPx", {}).get("height", 360))
    source_fps = float(data.get("nativeTimeline", {}).get("fps", data.get("fps", 24)))
    segments = []
    if data.get("segments"):
        for raw in data["segments"]:
            endpoints = raw.get("endpoints", [])
            if isinstance(endpoints, dict):
                endpoint_names = list(endpoints.keys())
                endpoint_ids = [endpoints[k].get("id", k) if isinstance(endpoints[k], dict) else k for k in endpoint_names]
            else:
                endpoint_names = [str(e.get("id", f"endpoint{i}")) for i, e in enumerate(endpoints)]
                endpoint_ids = endpoint_names[:]
            if len(endpoint_names) not in (1, 2):
                raise ValueError(f"Segment {raw.get('id')} must define one tracked point or one two-endpoint segment")
            rows = []
            for obs in raw.get("observations", []):
                frame = obs.get("frame", obs.get("nativeFrame"))
                t = observation_time(obs, source_fps)
                points = obs.get("points", obs.get("endpoints"))
                if isinstance(points, dict):
                    values = [points.get(name, points.get(endpoint_ids[i])) for i, name in enumerate(endpoint_names)]
                elif isinstance(points, list): values = points
                else:
                    values = [obs.get("a", obs.get("start")), obs.get("b", obs.get("end"))]
                if len(values) != len(endpoint_names) or any(v is None for v in values): continue
                raw_uncertainty = obs.get("uncertaintyPx")
                uncertainties = []
                for i, value in enumerate(values):
                    if isinstance(raw_uncertainty, dict):
                        uncertainty = raw_uncertainty.get(endpoint_names[i], raw_uncertainty.get(endpoint_ids[i]))
                    elif isinstance(raw_uncertainty, list):
                        uncertainty = raw_uncertainty[i] if i < len(raw_uncertainty) else None
                    else:
                        uncertainty = raw_uncertainty
                    if uncertainty is None and isinstance(value, dict): uncertainty = value.get("uncertaintyPx")
                    uncertainties.append(float(uncertainty) if uncertainty is not None else None)
                rows.append({"frame": int(frame) if frame is not None else None, "time": t,
                             "points": [point_xy(v) for v in values],
                             "uncertaintyPx": raw_uncertainty,
                             "endpointUncertaintyPx": uncertainties,
                             "source": obs.get("sourceImage")})
            segments.append({"id": str(raw.get("id", "segment")), "label": raw.get("label", raw.get("id", "segment")),
                             "endpointIds": endpoint_ids, "lengthMeters": raw.get("lengthMeters"),
                             "metricSource": raw.get("metricSource"), "metricProvenance": raw.get("metricProvenance"),
                             "originalFilmMeasured": raw.get("originalFilmMeasured"),
                             "moving": bool(raw.get("moving", False)),
                             "analysisMode": raw.get("analysisMode", "physical_track"),
                             "confidence": raw.get("confidence"),
                             "crossFramePhysicalMatch": raw.get("crossFramePhysicalMatch"),
                             "solverEligibility": raw.get("solverEligibility", "eligible"),
                             "initialFitEndpointKeys": raw.get("initialFitEndpointKeys"),
                             "motionByFrame": raw.get("motionByFrame"), "rows": rows})
        return width, height, source_fps, segments

    # Existing haul-v2-stage12-landmarks.json stores points in anchors[].markers[].
    # Each marker is triangulated independently. Optional segmentPairs can bind
    # two marker IDs into a physical metric segment without duplicating pixels.
    points: dict[str, dict[str, Any]] = {}
    for anchor in data.get("anchors", []):
        t = observation_time(anchor, source_fps)
        frame = anchor.get("nativeFrame", anchor.get("frame"))
        for marker in anchor.get("markers", []):
            marker_id = str(marker.get("id", "marker"))
            entry = points.setdefault(marker_id, {"id": marker_id, "label": marker.get("label", marker_id), "rows": [], "moving": False})
            proxy = marker.get("proxy") or {}
            entry["moving"] = entry["moving"] or bool(marker.get("moving")) or marker.get("featureType") == "object_surface_sample" or proxy.get("object") == "stage2OreTruck"
            entry["rows"].append({"frame": int(frame) if frame is not None else None, "time": t,
                                  "points": [point_xy(marker)], "uncertaintyPx": marker.get("uncertaintyPx"),
                                  "source": anchor.get("sourceImage")})
    for marker_id, entry in points.items():
        segments.append({"id": marker_id, "label": entry["label"], "endpointIds": [marker_id],
                         "lengthMeters": None, "metricSource": None, "moving": entry["moving"],
                         "analysisMode": "physical_track", "confidence": None, "crossFramePhysicalMatch": True,
                         "solverEligibility": "eligible",
                         "motionByFrame": None, "rows": entry["rows"]})
    for pair in data.get("segmentPairs", []):
        ids = pair.get("endpointIds", [])
        by_frame = {}
        for marker_id in ids:
            entry = points.get(str(marker_id))
            if not entry: continue
            for row in entry["rows"]: by_frame.setdefault(round(row["time"], 6), {})[str(marker_id)] = row
        joined = []
        for t, observations in sorted(by_frame.items()):
            if all(str(marker_id) in observations for marker_id in ids):
                a, b = [observations[str(marker_id)] for marker_id in ids]
                joined.append({"frame": a["frame"], "time": t, "points": [a["points"][0], b["points"][0]],
                               "uncertaintyPx": None})
        segments.append({"id": pair.get("id", "segment-pair"), "label": pair.get("label", pair.get("id", "segment-pair")),
                         "endpointIds": list(ids), "lengthMeters": pair.get("lengthMeters"),
                         "metricSource": pair.get("metricSource"),
                         "moving": bool(pair.get("moving", False)) or any(points.get(str(marker_id), {}).get("moving", False) for marker_id in ids),
                         "analysisMode": pair.get("analysisMode", "physical_track"),
                         "confidence": pair.get("confidence"),
                         "crossFramePhysicalMatch": pair.get("crossFramePhysicalMatch"),
                         "solverEligibility": pair.get("solverEligibility", "eligible"),
                         "motionByFrame": pair.get("motionByFrame"), "rows": joined})
    return width, height, source_fps, segments


def motion_pose(segment, frame, time):
    """Optional per-frame object-to-world pose; unknown motion is not guessed."""
    poses = segment.get("motionByFrame")
    if not poses: return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0)
    key = str(frame) if frame is not None else f"{time:.6f}"
    pose = poses.get(key, poses.get(str(round(time, 6))))
    if pose is None:
        return None
    translation = tuple(float(v) for v in pose.get("position", pose.get("translation", [0, 0, 0])))
    rotation = pose.get("quaternion", pose.get("rotation", [0, 0, 0, 1]))
    if isinstance(rotation, dict): rotation = [rotation[k] for k in ("x", "y", "z", "w")]
    scale = pose.get("scale", 1.0)
    if isinstance(scale, (int, float)): scale = [scale, scale, scale]
    scale = tuple(float(v) for v in scale)
    if len(scale) != 3 or min(abs(v) for v in scale) < EPS:
        raise ValueError(f"Invalid motion scale for segment {segment['id']}")
    return translation, qnormalize(tuple(float(v) for v in rotation)), scale


def build_rays(segment, endpoint_index, cameras, width, height, pixel_center, branch):
    rays, skipped = [], []
    for row in segment["rows"]:
        if segment.get("moving") and not segment.get("motionByFrame"):
            skipped.append({"time": row["time"], "reason": "moving_target_without_motion_track"})
            continue
        try:
            camera = camera_at(cameras, row["time"])
        except Exception as exc:
            skipped.append({"time": row["time"], "reason": str(exc)})
            continue
        pose = motion_pose(segment, row["frame"], row["time"])
        if pose is None:
            skipped.append({"time": row["time"], "reason": "missing_motion_pose"})
            continue
        translation, rotation, scale = pose
        # Convert camera pose into asset-local coordinates to remove a known
        # object translation/rotation before intersecting observations.
        unscaled_origin = qrotate(qconjugate(rotation), vsub(camera.position, translation))
        local_origin = tuple(unscaled_origin[i] / scale[i] for i in range(3))
        raw_ray = pixel_ray(camera, *row["points"][endpoint_index], width, height, pixel_center)
        unscaled_direction = qrotate(qconjugate(rotation), raw_ray.direction)
        local_direction = tuple(unscaled_direction[i] / scale[i] for i in range(3))
        uncertainties = row.get("endpointUncertaintyPx")
        uncertainty = uncertainties[endpoint_index] if uncertainties and endpoint_index < len(uncertainties) else row.get("uncertaintyPx")
        if isinstance(uncertainty, (dict, list)): uncertainty = None
        rays.append(Ray(row["frame"], row["time"], raw_ray.pixel, local_origin, normalize(local_direction), camera,
                        float(uncertainty) if uncertainty is not None else None))
    return rays, skipped


def pairwise_rows(segment, endpoint, rays):
    result = []
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            hit = closest_rays(rays[i], rays[j])
            result.append({"segmentId": segment["id"], "endpoint": endpoint,
                           "frameA": rays[i].frame, "timeA": rays[i].time,
                           "frameB": rays[j].frame, "timeB": rays[j].time,
                           "depthCoordinateFrame": "asset_local_meters" if segment.get("moving") and segment.get("motionByFrame") else "world_meters",
                           **{k: hit.get(k) for k in ("status", "depthA", "depthB", "separationM", "behind")}})
    return result


def analyze_point(segment, endpoint_index, endpoint_id, rays, width, height, pixel_center, near_threshold):
    seed = fit_point(rays) if len(rays) >= 2 else None
    point = refine_point_reprojection(seed, rays, segment, width, height)
    residuals, depths = [], []
    if point is not None:
        for ray in rays:
            pose = motion_pose(segment, ray.frame, ray.time)
            if pose is None: continue
            translation, rotation, scale = pose
            scaled_point = tuple(point[i] * scale[i] for i in range(3))
            world_point = vadd(translation, qrotate(rotation, scaled_point))
            projection = project(ray.camera, world_point, width, height)
            signed_depth = dot(vsub(point, ray.origin), ray.direction)
            depths.append(signed_depth)
            if projection is not None:
                dx, dy = projection[0][0] - ray.pixel[0], projection[0][1] - ray.pixel[1]
                residuals.append(math.hypot(dx, dy))
    pairs = pairwise_rows(segment, endpoint_id, rays)
    valid_pairs = [p for p in pairs if p["status"] == "closest_line_approach"]
    front_pairs = [p for p in valid_pairs if not p["behind"]]
    closest_depths = [min(p["depthA"], p["depthB"]) for p in valid_pairs]
    nearest_median = statistics.median(closest_depths) if closest_depths else None
    return {
        "endpointId": endpoint_id,
        "observationCount": len(rays),
        "triangulation": "solved" if point is not None else ("single_ray_only" if len(rays) == 1 else "underdetermined"),
        "pointLocalMeters": list(point) if point is not None else None,
        "lineFitSeedLocalMeters": list(seed) if seed is not None else None,
        "pairCount": len(valid_pairs),
        "frontPairCount": len(front_pairs),
        "behindPairCount": sum(1 for p in valid_pairs if p["behind"]),
        "nearestPairDepthMedianM": nearest_median,
        "nearestPairDepthMinM": min(closest_depths) if closest_depths else None,
        "positivePairDepthMinM": min((depth for depth in closest_depths if depth > 0.0), default=None),
        "nearThresholdViolationCount": sum(1 for depth in closest_depths if 0.0 < depth < near_threshold),
        "signedRayDepthMinM": min(depths) if depths else None,
        "signedRayDepthMaxM": max(depths) if depths else None,
        "minTheoreticalReprojectionResidualPx": math.sqrt(sum(x * x for x in residuals) / len(residuals)) if residuals else None,
        "bestSingleObservationResidualPx": min(residuals) if residuals else None,
        "rmsReprojectionResidualPx": math.sqrt(sum(x * x for x in residuals) / len(residuals)) if residuals else None,
        "medianReprojectionResidualPx": statistics.median(residuals) if residuals else None,
        "reprojectionResidualsPx": residuals,
        "pairwise": pairs,
    }


def analyze_segment(segment, cameras, width, height, pixel_center, near_threshold, max_depth_m):
    endpoint_ids = segment["endpointIds"]
    point_results = []
    point_rays = []
    skipped_by_endpoint = []
    fit_allowed = (segment.get("solverEligibility", "eligible") in ("eligible", "fit")
                   and segment.get("crossFramePhysicalMatch") is not False
                   and segment.get("analysisMode") not in ("screen_outline_only", "single_frame_only"))
    for i, endpoint_id in enumerate(endpoint_ids):
        if fit_allowed:
            rays, skipped = build_rays(segment, i, cameras, width, height, pixel_center, None)
            point_rays.append(rays)
            skipped_by_endpoint.append(skipped)
            point_results.append(analyze_point(segment, i, endpoint_id, rays, width, height, pixel_center, near_threshold))
        else:
            point_rays.append([])
            skipped_by_endpoint.append([{"reason": "excluded_from_3d_fit_by_landmark_policy"}])
            point_results.append({"endpointId": endpoint_id, "observationCount": len(segment["rows"]),
                                  "triangulation": "skipped_by_landmark_policy", "pointLocalMeters": None,
                                  "pairCount": 0, "frontPairCount": 0, "behindPairCount": 0,
                                  "pairwise": [], "reprojectionResidualsPx": []})

    is_pair = len(endpoint_ids) == 2
    fit_a = point_results[0].get("pointLocalMeters") if point_results else None
    fit_b = point_results[1].get("pointLocalMeters") if is_pair and len(point_results) > 1 else None
    fit_length = norm(vsub(fit_b, fit_a)) if fit_a is not None and fit_b is not None else None
    length_m = float(segment["lengthMeters"]) if segment.get("lengthMeters") is not None else None
    length_ratio = (fit_length / length_m) if fit_length is not None and length_m and length_m > 0 else None
    fixed_positive_fit = {"status": "not_applicable"}
    fixed_positive_point_fit = {"status": "not_applicable"}
    if is_pair and length_m is not None and fit_allowed:
        segment["unconstrainedPointSeeds"] = {
            endpoint_ids[0]: fit_a,
            endpoint_ids[1]: fit_b,
        }
        fixed_positive_fit = fit_fixed_length_positive(segment, cameras, width, height, pixel_center, max_depth_m)
    elif not is_pair and fit_allowed and len(point_results) == 1:
        point_seed = point_results[0].get("pointLocalMeters")
        if point_seed is not None:
            segment["unconstrainedPointSeeds"] = {endpoint_ids[0]: point_seed}
        fixed_positive_point_fit = fit_fixed_point_positive(segment, cameras, width, height, pixel_center, max_depth_m)
    geometry = []
    if is_pair:
        midpoint = vmul(vadd(fit_a, fit_b), 0.5) if fit_a is not None and fit_b is not None else None
        axis = normalize(vsub(fit_b, fit_a)) if fit_length and fit_length > EPS else None
        for row in segment["rows"]:
            observed_a, observed_b = row["points"]
            observed_len = norm(vec_segment(observed_a, observed_b))
            observed_angle = segment_angle(observed_a, observed_b)
            fitted_len = expected_len = expected_angle = None
            camera = camera_at(cameras, row["time"])
            pose = motion_pose(segment, row["frame"], row["time"])
            if pose is not None and fit_a is not None and fit_b is not None:
                translation, rotation, scale = pose
                actual_a = vadd(translation, qrotate(rotation, tuple(fit_a[k] * scale[k] for k in range(3))))
                actual_b = vadd(translation, qrotate(rotation, tuple(fit_b[k] * scale[k] for k in range(3))))
                proj_a = project(camera, actual_a, width, height)
                proj_b = project(camera, actual_b, width, height)
                if proj_a and proj_b:
                    fitted_len = norm(vec_segment(proj_a[0], proj_b[0]))
                if length_m is not None and axis is not None and midpoint is not None:
                    na = vadd(midpoint, vmul(axis, -length_m * 0.5))
                    nb = vadd(midpoint, vmul(axis, length_m * 0.5))
                    na = vadd(translation, qrotate(rotation, tuple(na[k] * scale[k] for k in range(3))))
                    nb = vadd(translation, qrotate(rotation, tuple(nb[k] * scale[k] for k in range(3))))
                    pna, pnb = project(camera, na, width, height), project(camera, nb, width, height)
                    if pna and pnb:
                        expected_len = norm(vec_segment(pna[0], pnb[0]))
                        expected_angle = segment_angle(pna[0], pnb[0])
            geometry.append({
                "frame": row["frame"], "timeSeconds": row["time"],
                "observedLengthPx": observed_len,
                "fitLengthPx": fitted_len,
                "nominalLengthPxAt1to1": expected_len,
                "observedToNominalScreenLengthRatio": observed_len / expected_len if expected_len and expected_len > EPS else None,
                "nominalLengthDeviationPercent": (observed_len / expected_len - 1.0) * 100.0 if expected_len and expected_len > EPS else None,
                "observedTiltDeg": observed_angle,
                "predictedTiltDeg": expected_angle,
                "tiltErrorDeg": angle_delta(observed_angle, expected_angle) if expected_angle is not None else None,
                "triangulationStatus": "solved" if fit_a is not None and fit_b is not None else
                                       ("excluded_by_policy" if not fit_allowed else "insufficient_frames_or_geometry"),
            })

    residuals = [value for p in point_results for value in p.get("reprojectionResidualsPx", [])]
    endpoint_rms = [p["rmsReprojectionResidualPx"] for p in point_results if p.get("rmsReprojectionResidualPx") is not None]
    all_pairs = [pair for p in point_results for pair in p["pairwise"]]
    behind = [pair for pair in all_pairs if pair.get("behind")]
    fit_median_residual = statistics.median(residuals) if residuals else None
    moving_unknown = segment.get("moving") and not segment.get("motionByFrame")
    return {
        "id": segment["id"], "label": segment["label"], "endpointIds": endpoint_ids,
        "analysisMode": segment.get("analysisMode"), "confidence": segment.get("confidence"),
        "crossFramePhysicalMatch": segment.get("crossFramePhysicalMatch"),
        "solverEligibility": segment.get("solverEligibility"), "fitAllowed": fit_allowed,
        "observationCount": len(segment["rows"]),
        "metricLengthMeters": length_m, "metricSource": segment.get("metricSource"),
        "metricProvenance": segment.get("metricProvenance"),
        "originalFilmMeasured": segment.get("originalFilmMeasured"),
        "triangulatedLengthMeters": fit_length,
        "inferredScaleRatioToMetric": length_ratio,
        "scaleDeviationPercent": (length_ratio - 1.0) * 100.0 if length_ratio is not None else None,
        "minTheoreticalReprojectionResidualPx": math.sqrt(sum(x * x for x in residuals) / len(residuals)) if residuals else None,
        "medianEndpointRmsReprojectionResidualPx": statistics.median(endpoint_rms) if endpoint_rms else None,
        "allPairCount": len(all_pairs), "behindPairCount": len(behind),
        "frontPairCount": sum(1 for pair in all_pairs if pair.get("status") == "closest_line_approach" and not pair.get("behind")),
        "scaleCheckStatus": "diagnostic_only" if not fit_allowed else
                            ("unknown_motion_non_identifiable" if moving_unknown else
                            ("point_triangulation_only" if not is_pair else
                             ("single_frame_insufficient_for_depth" if any(p["triangulation"] == "single_ray_only" for p in point_results) else
                              ("needs_metric_length" if length_m is None else
                               ("metric_source_missing" if not segment.get("metricSource") else "whitebox_spec_compared"))))),
        "metricInterpretation": "The fixed length is a whitebox/source-model specification; the original film has no measured physical endpoint distance. The screen-size comparison projects that source length at the fitted midpoint/orientation." if length_m is not None else "No metric length supplied; screen-size-versus-real-scale is not identifiable.",
        "unconstrainedFitDepthFrame": "asset_local_meters" if segment.get("moving") and segment.get("motionByFrame") else "world_meters",
        "positiveDepthFixedLengthFit": fixed_positive_fit,
        "positiveDepthFixedPointFit": fixed_positive_point_fit,
        "endpoints": point_results,
        "screenLengthAndTiltByFrame": geometry,
        "skippedObservations": skipped_by_endpoint,
    }


def csv_rows(results):
    rows = []
    for segment in results:
        for endpoint in segment["endpoints"]:
            for pair in endpoint["pairwise"]:
                rows.append(pair)
    return rows


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows: writer.writerow(row)


def build_parser():
    parser = argparse.ArgumentParser(description="多帧地标双端点三角测量与真实尺寸可行性体检")
    parser.add_argument("--observations", required=True, type=Path, help="人工地标 JSON（支持 anchors markers 或 segments）")
    parser.add_argument("--cameras", required=True, type=Path, help="check-film-motion CSV，或含矩阵/位姿的相机 JSON")
    parser.add_argument("--initial-fit", type=Path, help="Optional fitted 3D points used only as multi-start seeds, never as constraints")
    parser.add_argument("--out", required=True, type=Path, help="输出目录")
    parser.add_argument("--branch", default="haul", help="CSV 场景分支，默认 haul")
    parser.add_argument("--pixel-center", type=float, default=0.5, help="坐标是否加像素中心偏移，默认 0.5")
    parser.add_argument("--near-depth-m", type=float, default=0.05, help="前方深度健康阈值（米）")
    parser.add_argument("--max-depth-m", type=float, default=2000.0, help="正深度拟合的合理最远目标深度（米），默认2000")
    parser.add_argument("--start", type=float, default=None, help="只分析起始时间（秒）")
    parser.add_argument("--end", type=float, default=None, help="只分析结束时间（秒）")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    data = json.loads(args.observations.read_text(encoding="utf-8-sig"))
    width, height, source_fps, segments = normalize_data(data)
    cameras, camera_meta = read_cameras(args.cameras, args.branch)
    initial_fit_data = None
    if args.initial_fit:
        initial_fit_data = json.loads(args.initial_fit.read_text(encoding="utf-8-sig"))
        point_map = {}
        point_map.update(initial_fit_data.get("earlyPoints", {}))
        point_map.update(initial_fit_data.get("latePoints", {}))
        for segment in segments:
            keys = segment.get("initialFitEndpointKeys", segment.get("endpointIds", []))
            segment["initialFitEndpointKeys"] = keys
            segment["candidateInitialPoints"] = {key: point_map[key] for key in keys if key in point_map}
    if args.start is not None or args.end is not None:
        lo = args.start if args.start is not None else -math.inf
        hi = args.end if args.end is not None else math.inf
        for segment in segments:
            segment["rows"] = [r for r in segment["rows"] if lo <= r["time"] <= hi]
    results = [analyze_segment(s, cameras, width, height, args.pixel_center, args.near_depth_m, args.max_depth_m) for s in segments]
    args.out.mkdir(parents=True, exist_ok=True)
    total_pairs = sum(r["allPairCount"] for r in results)
    behind_pairs = sum(r["behindPairCount"] for r in results)
    solved_segments = sum(1 for r in results if all(p["triangulation"] == "solved" for p in r["endpoints"]))
    report = {
        "tool": "check-haul-triangulation.py", "version": 1,
        "inputs": {"observations": str(args.observations.resolve()), "cameras": str(args.cameras.resolve()),
                   "cameraSource": camera_meta, "branch": args.branch,
                   "initialFitSeedOnly": str(args.initial_fit.resolve()) if args.initial_fit else None,
                   "initialFitUsePolicy": "Initial fitted points are additional optimizer starts only; they are not observations, priors, or constraints." if args.initial_fit else None},
        "coordinateConvention": {"dimensionsPx": {"width": width, "height": height},
                                  "origin": "top-left", "pixelCenterOffset": args.pixel_center,
                                  "cameraProjection": "Three.js perspective projection; camera samples linearly/spherically interpolated at original landmark timestamps.",
                                  "fitMethod": "Unconstrained signed-depth ray fit is retained. A separate multi-start exact-length rigid segment or fixed point fit requires all observations in front of the camera near plane and within --max-depth-m; pixel reprojection residuals are weighted by manually supplied sigmaPx."},
        "summary": {"segmentCount": len(results), "solvedSegmentCount": solved_segments,
                    "pairwiseRayCount": total_pairs, "behindPairCount": behind_pairs,
                    "behindPairFraction": behind_pairs / total_pairs if total_pairs else None,
                    "nearDepthThresholdM": args.near_depth_m, "positiveFitMaxDepthM": args.max_depth_m,
                    "sourceLandmarkFps": source_fps,
                    "interpretation": "Pair rows report closest points on the infinite lines through each observed ray, because signed negative depth must remain measurable. SeparationM distinguishes a true intersection from skew lines; behind means at least one signed line parameter is <= 0. This is geometric evidence, not by itself proof of which camera parameter is wrong."},
        "segments": results,
        "diagnosticOnly": data.get("diagnosticOnly", []),
    }
    json_path = args.out / "triangulation-report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pairs = csv_rows(results)
    pair_fields = ["segmentId", "endpoint", "frameA", "timeA", "frameB", "timeB", "depthCoordinateFrame", "status", "depthA", "depthB", "separationM", "behind"]
    write_csv(args.out / "pairwise-ray-closest-approach.csv", pairs, pair_fields)
    geom = [g | {"segmentId": r["id"], "label": r["label"], "metricLengthMeters": r["metricLengthMeters"],
                  "metricSource": r["metricSource"], "triangulatedLengthMeters": r["triangulatedLengthMeters"],
                  "inferredScaleRatioToMetric": r["inferredScaleRatioToMetric"]}
            for r in results for g in r["screenLengthAndTiltByFrame"]]
    geom_fields = ["segmentId", "label", "frame", "timeSeconds", "metricLengthMeters", "metricSource", "triangulatedLengthMeters",
                   "inferredScaleRatioToMetric", "observedLengthPx", "fitLengthPx", "nominalLengthPxAt1to1",
                   "observedToNominalScreenLengthRatio", "nominalLengthDeviationPercent", "observedTiltDeg", "predictedTiltDeg", "tiltErrorDeg"]
    write_csv(args.out / "segment-length-tilt.csv", geom, geom_fields)
    print(f"Triangulation report: {json_path}")
    print(f"Segments={len(results)} solved={solved_segments} pairwise rays={total_pairs} behind={behind_pairs}")
    for item in results:
        print(f"  {item['id']}: endpoints={len(item['endpoints'])} observations={item['observationCount']} "
              f"behind={item['behindPairCount']}/{item['allPairCount']} "
              f"minResidualPx={item['minTheoreticalReprojectionResidualPx']} scale={item['scaleCheckStatus']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
