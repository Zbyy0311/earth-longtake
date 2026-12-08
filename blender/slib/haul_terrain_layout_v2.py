"""Stage 2 v2 quarry surface, steel blockouts, and geometry checks in Blender Z-Up metres."""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from .haul_terrain_layout import (
    PIT_EN,
    PIT_ES,
    PIT_ORIGIN,
    ROAD_EX,
    ROAD_EY,
    ROAD_ORIGIN,
    ROAD_Z_WORLD,
    _add_beam_between,
    _add_box,
    _add_cyl_z,
    _add_vertical_truss_tower,
    _new_block_obj,
    _road_to_world,
    make_material,
    smootherstep,
    smoothstep,
)


@dataclass(frozen=True)
class ConvoyPad:
    x: float
    y: float
    yaw: float
    length: float = 13.5
    width: float = 4.8
    z: float = 45.0


EARLY_CONVOY = (
    ConvoyPad(-19.0, -76.0, 68.0),
    ConvoyPad(-26.0, -122.0, -108.0),
    ConvoyPad(-50.0, -85.0, -108.0),
    ConvoyPad(-59.0, -137.0, -108.0),
    ConvoyPad(-70.0, -107.0, -108.0),
    ConvoyPad(-86.0, -126.0, 72.0),
    ConvoyPad(-94.0, -154.0, -108.0),
)
PIT_FLOOR_CONVOY = (
    ConvoyPad(-268.0, 18.2, -60.0),
    ConvoyPad(-284.4, -3.1, -60.0),
    ConvoyPad(-288.2, -25.1, -60.0),
    ConvoyPad(-305.6, -46.0, -60.0),
    ConvoyPad(-309.6, -71.5, -60.0),
    ConvoyPad(-324.9, -87.0, -60.0),
)
CONVOY_PADS = EARLY_CONVOY + PIT_FLOOR_CONVOY


@dataclass(frozen=True)
class BucketWheel:
    center: tuple[float, float, float]
    radius: float
    thickness: float
    axle_deg: float = -38.0

    @property
    def axle(self) -> Vector:
        angle = math.radians(self.axle_deg)
        return Vector((math.cos(angle), math.sin(angle), 0.0))

    @property
    def horizontal_radius_axis(self) -> Vector:
        axle = self.axle
        return Vector((-axle.y, axle.x, 0.0))


TRIPLE_WHEELS = (
    BucketWheel((-888.0, 274.0, 86.0), 26.0, 8.0),
    BucketWheel((-918.0, 248.0, 87.5), 26.5, 8.4),
    BucketWheel((-948.0, 222.0, 88.5), 26.0, 8.0),
)
CORRIDOR_DECK = (
    (-1060.0, 395.0, 62.0),
    (-1235.0, 560.0, 74.0),
    (-1340.0, 655.0, 88.0),
    (-1515.0, 780.0, 118.0),
    (-1720.0, 935.0, 146.0),
    (-1920.0, 1085.0, 174.0),
)
# The deck terminates at the last contract station. The quarry and flank plants continue uphill.
CANYON_AXIS = (*CORRIDOR_DECK, (-2120.0, 1235.0, 202.0), (-2240.0, 1325.0, 219.0))
QUARRY_CANYON_AXIS = (*CANYON_AXIS, (-2500.0, 1508.0, 245.0), (-2770.0, 1695.0, 265.0),
                     (-3130.0, 1946.0, 290.0))
EXCAVATOR_BASE = (-512.0, 18.0, 44.0)
EXCAVATOR_PIVOT = (-513.047, 13.996, 50.0)
EXCAVATOR_WHEEL = BucketWheel((-516.346, 77.242, 75.0), 15.0, 5.4, -26.0)
ROTARY_CENTER = (-804.0, 140.0)
SNOW_RIDGE = ((-745.0, 225.0), (-798.0, 174.0), (-852.0, 128.0))
UP = Vector((0.0, 0.0, 1.0))


def quarry_benches(relief, step, sharpness=0.86):
    """Keep each tread level over the first 86% of its altitude interval."""
    treads, riser = np.divmod(np.maximum(relief, 0.0), step)
    return step * (treads + smoothstep(sharpness, 1.0, riser / step))


def _oriented_offsets(x, y, cx, cy, yaw):
    sine, cosine = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    dx, dy = x - cx, y - cy
    return cosine * dx + sine * dy, -sine * dx + cosine * dy


def _flat_pad(z, x, y, cx, cy, half_width, half_length, datum, feather, yaw=0.0):
    across, along = _oriented_offsets(x, y, cx, cy, yaw)
    overshoot = np.maximum(np.abs(across) - half_width, np.abs(along) - half_length)
    return z + (datum - z) * (1.0 - smoothstep(0.0, feather, overshoot))


def _axis_profile(x, y, knots):
    """Nearest x/y point on a finite polyline with a linearly interpolated elevation."""
    nearest_sq = np.full(x.shape, np.inf)
    level = np.empty(x.shape)
    for start, end in zip(knots, knots[1:]):
        dx, dy = end[0] - start[0], end[1] - start[1]
        along = np.clip(((x - start[0]) * dx + (y - start[1]) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        distance_sq = (x - start[0] - along * dx) ** 2 + (y - start[1] - along * dy) ** 2
        closer = distance_sq < nearest_sq
        level[closer] = (start[2] + along * (end[2] - start[2]))[closer]
        nearest_sq[closer] = distance_sq[closer]
    return np.sqrt(nearest_sq), level


def _ridge_signal(s, n):
    """Directional ridged octaves with localized fracture lines."""
    warp = 0.38 * np.sin(0.010 * s - 0.016 * n)
    major = 1.0 - np.abs(np.sin(0.015 * s + 0.021 * n + warp))
    cross = 1.0 - np.abs(np.sin(0.036 * s - 0.027 * n + 0.9 * major))
    clefts = 1.0 - np.abs(np.sin(0.097 * s + 0.053 * n + 0.6 * cross))
    return 0.62 * major**1.7 + 0.27 * cross**1.4 + 0.11 * clefts


def _alpine_relief(s, n, signal):
    outer = np.maximum(smoothstep(420.0, 1120.0, np.abs(n)), smoothstep(-240.0, -680.0, s))
    distal = np.maximum.reduce((
        smoothstep(530.0, 1250.0, s),
        smoothstep(-180.0, -500.0, s),
        smoothstep(660.0, 1120.0, np.abs(n)),
    ))
    long_ridges = 1.0 - np.abs(np.sin(0.0048 * s + 0.0065 * n))
    broken_ridges = 1.0 - np.abs(np.sin(0.0091 * s - 0.0072 * n + 0.65 * long_ridges))
    mountain = outer * ((205.0 + 128.0 * signal) * (1.0 - distal)
                        + distal * (184.0 + 50.0 * long_ridges + 26.0 * broken_ridges))
    for cs, cn, half_s, half_n, peak, yaw in (
        (-560, -1110, 255, 484, 300, -15),
        (-548, -450, 286, 495, 341, 12),
        (-602, 212, 268, 415, 309, -19),
        (-533, 814, 308, 515, 328, 15),
        (1130, -780, 580, 485, 375, 31),
        (1370, 590, 600, 423, 415, -26),
        (1760, -915, 620, 490, 405, -31),
        (2020, 755, 595, 493, 465, 20),
        (2370, -995, 650, 540, 480, -27),
        (2420, 492, 508, 320, 335, -23),
        (2640, 908, 696, 455, 500, 23),
        (2720, -780, 660, 450, 417, 32),
    ):
        a, b = _oriented_offsets(s, n, cs, cn, yaw)
        along = np.abs(a) / half_s
        radius = 0.74 * along + 0.26 * np.maximum(0.0, along - 0.35) + np.abs(b) / half_n
        fracture = 0.08 * (long_ridges - 0.5) + 0.046 * (broken_ridges - 0.5)
        face = np.maximum(0.0, 1.0 - radius + np.minimum(radius, 1.0) * fracture)
        mountain = np.maximum(mountain, peak * face)
    return mountain


def _left_promontory_strength(s, n):
    # The angled toe approaches the valley from the left and loses height toward the deck.
    toe = -88.0 + 0.115 * (s - 1680.0)
    along = smoothstep(1480.0, 1640.0, s) * (1.0 - smoothstep(1755.0, 1895.0, s))
    return along * smoothstep(toe, toe + 145.0, n)


def _rounded_grid_risers(z):
    """Round riser crests over adjacent vertices while preserving the flat tread interiors."""
    along = z.copy()
    along[1:-1] = 0.18 * (z[:-2] + z[2:]) + 0.64 * z[1:-1]
    across = along.copy()
    across[:, 1:-1] = 0.18 * (along[:, :-2] + along[:, 2:]) + 0.64 * along[:, 1:-1]
    return across


def evaluate_terrain_height(x, y, *, soften_grid_risers=False):
    """One ground surface. Terrace masks and pad elevations are expressed in world space."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    s = (x - PIT_ORIGIN[0]) * PIT_ES[0] + (y - PIT_ORIGIN[1]) * PIT_ES[1]
    n = (x - PIT_ORIGIN[0]) * PIT_EN[0] + (y - PIT_ORIGIN[1]) * PIT_EN[1]
    ur = (x - ROAD_ORIGIN[0]) * ROAD_EX[0] + (y - ROAD_ORIGIN[1]) * ROAD_EX[1]
    vr = (x - ROAD_ORIGIN[0]) * ROAD_EY[0] + (y - ROAD_ORIGIN[1]) * ROAD_EY[1]
    fracture = _ridge_signal(s, n)
    canyon_distance, canyon_deck = _axis_profile(x, y, QUARRY_CANYON_AXIS)
    wide_valley = smoothstep(1350.0, 1620.0, s)

    # The lower bowl, early road embankments and opposing quarry faces.
    z = 45.0 - 5.0 * smoothstep(410.0, 560.0, s) + 47.0 * smoothstep(1100.0, 2350.0, s)
    early_rim = np.maximum.reduce((
        104.0 * smoothstep(38.0, 280.0, ur) * (1.0 - smoothstep(420.0, 900.0, s)),
        42.0 * smoothstep(-36.0, -155.0, ur) * smoothstep(-90.0, 45.0, vr),
        80.0 * smoothstep(128.0, 320.0, vr) * (1.0 - smoothstep(245.0, 550.0, s)),
        114.0 * smoothstep(40.0, 285.0, n) * (1.0 - smoothstep(540.0, 1000.0, s)),
        123.0 * smoothstep(-30.0, -310.0, s),
    ))
    quarry_flanks = (
        118.0 * smoothstep(40.0, 350.0, n)
        + 103.0 * smoothstep(-260.0, -520.0, n)
    ) * smoothstep(290.0, 590.0, s) * (1.0 - smoothstep(1510.0, 1950.0, s))
    relief = np.maximum(early_rim, quarry_flanks) * (0.93 + 0.12 * fracture)
    z += quarry_benches(relief, 10.0)
    mountain_setback = 1.0 - wide_valley * (1.0 - smoothstep(175.0, 435.0, canyon_distance))
    z += _alpine_relief(s, n, fracture) * mountain_setback

    # Low angular spoil banks, with galleries crossing over and flat haul pads set into the treads.
    for cx, cy, half_w, half_l, yaw, height in (
        (-78, -64, 27, 62, -61, 18),
        (-111, -155, 23, 47, -30, 12),
        (-232, -27, 17, 48, 25, 19),
        (-278, -125, 31, 65, -56, 22),
        (-332, -46, 22, 42, 18, 16),
        (-624, 95, 28, 67, 27, 19),
        (-672, 80, 23, 54, -25, 15),
    ):
        dw, dl = _oriented_offsets(x, y, cx, cy, yaw)
        crest = height * np.maximum(0.0, 1.0 - 0.78 * np.abs(dw) / half_w - 0.75 * np.abs(dl) / half_l)
        z += quarry_benches(crest * (0.91 + 0.17 * fracture), 3.5, 0.84)

    ridge_distance, ridge_height = _axis_profile(x, y, tuple(
        (*xy, height) for xy, height in zip(SNOW_RIDGE, (33.0, 49.0, 39.0))
    ))
    extension = np.maximum(0.0, np.maximum(y - 227.0, 126.0 - y))
    ridge_crest = np.maximum(0.0, 1.0 - (ridge_distance + 0.28 * extension) / 57.0)
    z += quarry_benches(ridge_height * ridge_crest * (0.94 + 0.11 * fracture), 8.2, 0.86)
    if soften_grid_risers:
        z = _rounded_grid_risers(z)
    z = _flat_pad(z, x, y, *EXCAVATOR_BASE[:2], 26.0, 23.0, EXCAVATOR_BASE[2], 19.0)
    rotary_r = np.hypot(x - ROTARY_CENTER[0], y - ROTARY_CENTER[1])
    rotary_flat = 1.0 - smoothstep(42.0, 49.0, rotary_r)
    z -= np.maximum(z - 44.0, 0.0) * rotary_flat

    # Level low excavation terrace, with a shallow raised ore lip at each cutting face.
    dig_distance, dig_floor = _axis_profile(x, y, (
        (*TRIPLE_WHEELS[0].center[:2], 58.0),
        (*TRIPLE_WHEELS[1].center[:2], 59.5),
        (*TRIPLE_WHEELS[2].center[:2], 61.0),
    ))
    left_cut = smoothstep(-224.0, -172.0, n) * smoothstep(900.0, 971.0, s) * (
        1.0 - smoothstep(1050.0, 1120.0, s)
    )
    z += (dig_floor - z) * (1.0 - smoothstep(29.0, 47.0 + 45.0 * left_cut, dig_distance))
    cutting_face = np.zeros(z.shape, dtype=np.float64)
    for wheel in TRIPLE_WHEELS:
        wx, wy, wz = wheel.center
        axial, radial = _oriented_offsets(x, y, wx, wy, wheel.axle_deg)
        edge = np.maximum(np.abs(axial) - 4.2, np.abs(radial) - 0.55 * wheel.radius)
        lip_z = wz - wheel.radius + 0.115 * (2.0 * wheel.radius)
        cutting_face = np.maximum(
            cutting_face, np.maximum(0.0, lip_z - z) * (1.0 - smoothstep(0.0, 7.5, edge)),
        )
    z += cutting_face

    # The canyon's entrance shares a bench with the wheel cut. Spread the approach risers across
    # a longer diagonal apron. The wider downstream section sets the high rock faces farther back.
    approach = left_cut * smoothstep(33.0, 65.0, dig_distance)
    canyon_weight = 1.0 - smoothstep(95.0 + 26.0 * wide_valley,
                                     182.0 + 42.0 * approach + 94.0 * wide_valley, canyon_distance)
    shoulder_relief = (110.0 + 36.0 * fracture) * (1.0 - 0.39 * approach - 0.39 * wide_valley) * smoothstep(
        95.0 + 12.0 * approach + 36.0 * wide_valley,
        180.0 + 52.0 * approach + 79.0 * wide_valley,
        canyon_distance,
    )
    shoulders = quarry_benches(shoulder_relief, 12.5, 0.88)
    shoulders += approach * (quarry_benches(shoulder_relief, 7.5, 0.65) - shoulders)
    canyon_floor = canyon_deck - 22.0
    z += (canyon_floor + shoulders - z) * canyon_weight

    promontory = quarry_benches(115.0 * _left_promontory_strength(s, n) * (0.96 + 0.10 * fracture), 10.5, 0.84)
    z += np.maximum(canyon_floor + promontory - z, 0.0) * smoothstep(0.0, 9.0, promontory)

    for pad in CONVOY_PADS:
        z = _flat_pad(z, x, y, pad.x, pad.y, pad.width * 0.5 + 3.3,
                      pad.length * 0.5 + 3.3, pad.z, 6.0, pad.yaw)

    road_width = (1.0 - smootherstep(27.0, 44.0, -ur)) * (1.0 - smootherstep(31.0, 48.0, ur))
    road_length = (1.0 - smootherstep(195.0, 225.0, -vr)) * (1.0 - smootherstep(105.0, 138.0, vr))
    return z + (ROAD_Z_WORLD - z) * road_width * road_length


def _axis_grid(segments):
    chunks = [
        np.linspace(start, end, math.ceil((end - start) / pitch), endpoint=False)
        for start, end, pitch in segments
    ]
    return np.concatenate((*chunks, [segments[-1][1]]))


def build_terrain_grid_axes():
    return (
        _axis_grid(((-680, -220, 12.0), (-220, 350, 1.75), (350, 685, 1.9), (685, 1045, 1.0),
                    (1045, 1450, 1.9), (1450, 1950, 2.1), (1950, 2380, 4.0),
                    (2380, 2980, 7.0), (2980, 3550, 13.0))),
        _axis_grid(((-1550, -760, 13.0), (-760, -380, 6.0), (-380, -322, 1.95),
                    (-322, -145, 1.10), (-145, 160, 1.95), (160, 430, 4.5),
                    (430, 790, 8.0), (790, 1550, 13.0))),
    )


def _trim_airborne_terrain(x, y, z, s, n, cam_xyz):
    """Grade down the immediate airborne corridor where it meets a rim crest."""
    if cam_xyz is None:
        return
    for cx, cy, cz in cam_xyz[210::12]:
        dx, dy = cx - PIT_ORIGIN[0], cy - PIT_ORIGIN[1]
        cs = dx * PIT_ES[0] + dy * PIT_ES[1]
        cn = dx * PIT_EN[0] + dy * PIT_EN[1]
        a, b = s.searchsorted((cs - 40.0, cs + 40.0))
        c, d = n.searchsorted((cn - 40.0, cn + 40.0))
        region = np.s_[a:b, c:d]
        delta = np.hypot(x[region] - cx, y[region] - cy)
        cap = max(ROAD_Z_WORLD, cz - 15.0)
        excess = np.maximum(0.0, z[region] - cap)
        z[region] -= excess * (1.0 - smoothstep(15.0, 39.0, delta))


def _terrain_display_colors(x, y, z, ss, nn_grid, s, n):
    # Per-vertex tone follows the slope continuously through the riser instead of
    # assigning alternating dark and light materials to adjacent grid polygons.
    dz_ds, dz_dn = np.gradient(z, s, n)
    steepness = np.hypot(dz_ds, dz_dn)
    fracture = _ridge_signal(ss, nn_grid)
    tone = (0.78 - 0.24 * smoothstep(0.23, 1.8, steepness)) * (0.95 + 0.08 * fracture)
    tone -= 0.38 * _left_promontory_strength(ss, nn_grid) ** 0.75
    tone += 0.11 * smoothstep(245.0, 418.0, z) * (1.0 - 0.65 * smoothstep(0.55, 2.0, steepness))

    u = (x - ROAD_ORIGIN[0]) * ROAD_EX[0] + (y - ROAD_ORIGIN[1]) * ROAD_EX[1]
    v = (x - ROAD_ORIGIN[0]) * ROAD_EY[0] + (y - ROAD_ORIGIN[1]) * ROAD_EY[1]
    haul_ruts = np.full(z.shape, np.inf)
    for lane in (-15.5, 0.0, 17.0):
        for side in (-4.0, 4.0):
            ruts = np.abs(u - lane - side - 0.42 * np.sin(v * 0.024))
            np.minimum(haul_ruts, ruts, out=haul_ruts)
    tone -= 0.075 * (1.0 - smoothstep(0.1, 2.25, haul_ruts)) * smoothstep(-153.0, -105.0, v) * (
        1.0 - smoothstep(88.0, 127.0, v)
    )
    return tone


def set_display_colors(mesh, gray):
    """Use a linear neutral Workbench vertex color on all mesh points."""
    color = mesh.color_attributes.new(name="WorkbenchGrayscale", type="FLOAT_COLOR", domain="POINT")
    rgba = np.ones((len(mesh.vertices), 4), dtype=np.float32)
    rgba[:, :3] = np.broadcast_to(np.asarray(gray).reshape(-1, 1), rgba[:, :3].shape)
    color.data.foreach_set("color", rgba.ravel())
    mesh.color_attributes.active_color = color


def build_unified_terrain_mesh(collection, cam_xyz=None):
    """Build a continuous rectangular graph of upward-facing quads."""
    s, n = build_terrain_grid_axes()
    ns, nn = len(s), len(n)
    ss, nn_grid = np.meshgrid(s, n, indexing="ij")
    x = PIT_ORIGIN[0] + ss * PIT_ES[0] + nn_grid * PIT_EN[0]
    y = PIT_ORIGIN[1] + ss * PIT_ES[1] + nn_grid * PIT_EN[1]
    z = evaluate_terrain_height(x, y, soften_grid_risers=True)
    _trim_airborne_terrain(x, y, z, s, n, cam_xyz)

    verts = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(np.float32)
    indices = np.arange(ns * nn, dtype=np.int32).reshape(ns, nn)
    quads = np.column_stack((
        indices[:-1, :-1].ravel(), indices[:-1, 1:].ravel(),
        indices[1:, 1:].ravel(), indices[1:, :-1].ravel(),
    ))
    name = "Haul_UnifiedPitTerrain"
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(4 * len(quads))
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(quads) * 4, 4, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(len(quads), 4, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), dtype=bool))

    mesh.materials.append(make_material("Mat_HaulV2_Snow", (0.74, 0.74, 0.74, 1.0)))
    set_display_colors(mesh, _terrain_display_colors(x, y, z, ss, nn_grid, s, n).ravel())
    mesh.update(calc_edges=True)
    changed_by_validation = mesh.validate(verbose=False)
    written_indices = np.empty(quads.size, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", written_indices)
    # Matching every quad of the matrix verifies shared edges and the absence of disconnected tiles.
    connected = bool(
        not changed_by_validation
        and np.array_equal(written_indices, quads.ravel())
        and len(mesh.edges) == ns * (nn - 1) + nn * (ns - 1)
    )
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.color = (0.69, 0.69, 0.69, 1.0)
    return obj, {
        "mesh_name": name,
        "grid_s_count": ns,
        "grid_n_count": nn,
        "vertex_count": len(verts),
        "quad_count": len(quads),
        "triangle_count": 2 * len(quads),
        "z_min_m": float(z.min()),
        "z_max_m": float(z.max()),
        "near_mid_corridor_max_ds_m": float(np.diff(s)[(s[:-1] >= -220) & (s[1:] <= 1950)].max()),
        "near_mid_corridor_max_dn_m": float(np.diff(n)[(n[:-1] >= -380) & (n[1:] <= 160)].max()),
        "near_mid_corridor_s_range_m": [-220, 1950],
        "near_mid_corridor_n_range_m": [-380, 160],
        "bench_tread_fraction": 0.86,
        "smooth_shading": True,
        "display_color_domain": "POINT",
        "single_connected_sheet": connected,
    }


def _finish(collection, name, bm, gray):
    color = (gray, gray, gray, 1.0)
    obj = _new_block_obj(name, bm, collection, make_material(f"Mat_{name}", color), color)
    set_display_colors(obj.data, gray)
    return obj


def _horizontal_frame(p0, p1):
    forward = Vector((p1[0] - p0[0], p1[1] - p0[1], 0.0)).normalized()
    left = forward.cross(UP)
    yaw = math.degrees(math.atan2(left.y, left.x))
    return forward, left, yaw


def _footing(height_at_xy, center, width, length, yaw=0.0, embed=1.5):
    rz = Matrix.Rotation(math.radians(yaw), 3, "Z")
    corners = (
        Vector((center[0], center[1], 0.0)) + rz @ Vector((i * width / 2, j * length / 2, 0.0))
        for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1), (0, 0))
    )
    return min(height_at_xy(corner.x, corner.y) for corner in corners) - embed


def _tower(bm, height_at_xy, center, top, width, length, yaw, chord, bay_height=6.0):
    base = _footing(height_at_xy, center, width + chord, length + chord, yaw)
    if top - base >= 1.0:
        _add_vertical_truss_tower(bm, center[0], center[1], base, top, width, length, yaw, chord,
                                  max(1, math.ceil((top - base) / bay_height)))


def _profile_shell(bm, center, basis_u, basis_v, axis, profile, segments=48, aspect=1.0):
    """Closed section swept around an axis. Profile vertices carry radial and axial distances."""
    rings = []
    for radius, height in profile:
        ring = [
            bm.verts.new(center + axis * height + radius * (
                basis_u * math.cos(angle) + basis_v * (math.sin(angle) * aspect)
            ))
            for angle in (math.tau * index / segments for index in range(segments))
        ]
        rings.append(ring)
    for (radius_a, z_a), (radius_b, z_b), a, b in zip(profile, (*profile[1:], profile[0]),
                                                    rings, (*rings[1:], rings[0])):
        for k in range(segments):
            j = (k + 1) % segments
            face = bm.faces.new((a[k], a[j], b[j], b[k]))
            face.smooth = z_a != z_b and radius_a == radius_b


def _annulus(bm, x, y, outer, inner, bottom, top, segments=48):
    _profile_shell(bm, Vector((x, y, 0.0)), Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), UP,
                   ((outer, bottom), (outer, top), (inner, top), (inner, bottom)), segments)


def _cylinder_between(bm, p0, p1, radius, segments=16):
    direction = p1 - p0
    transform = Matrix.Translation((p0 + p1) * 0.5) @ direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius, radius2=radius,
                          depth=direction.length, matrix=transform)


def _box_truss(bm, p0, p1, width, height, bay_length, hood=True, walkway=True):
    """A four-chord box truss with cross frames and open faces."""
    p0, p1 = Vector(p0), Vector(p1)
    _, side, _ = _horizontal_frame(p0, p1)
    lateral = side * (width / 2.0 - min(0.32, width * 0.08))
    vertical = UP * (height / 2.0 - min(0.25, height * 0.08))
    offsets = (lateral + vertical, -lateral + vertical, -lateral - vertical, lateral - vertical)
    chord = min(width, height) * 0.10
    for offset in offsets:
        _add_beam_between(bm, p0 + offset, p1 + offset, chord, chord)
    bays = max(1, math.ceil((p1 - p0).length / bay_length))
    for k in range(bays + 1):
        a = p0.lerp(p1, k / bays)
        for j in range(4):
            _add_beam_between(bm, a + offsets[j], a + offsets[(j + 1) % 4], chord * 0.72, chord * 0.72)
        if k == bays:
            continue
        b = p0.lerp(p1, (k + 1) / bays)
        for top, bottom in ((0, 3), (1, 2), (2, 3), (0, 1)):
            ia, ib = (top, bottom) if k % 2 == 0 else (bottom, top)
            _add_beam_between(bm, a + offsets[ia], b + offsets[ib], chord * 0.65, chord * 0.65)
    if hood:
        cover = UP * (height * 0.46)
        _add_beam_between(bm, p0 + cover, p1 + cover, width, chord * 0.66)
    if walkway:
        for sign in (-1, 1):
            floor = sign * side * width * 0.39 - UP * (height * 0.44)
            _add_beam_between(bm, p0 + floor, p1 + floor, width * 0.22, chord * 0.65)
            rail = floor + sign * side * width * 0.095 + UP * min(1.15, height * 0.29)
            _add_beam_between(bm, p0 + rail, p1 + rail, chord * 0.27, chord * 0.27)
            for k in range(bays + 1):
                p = p0.lerp(p1, k / bays)
                _add_beam_between(bm, p + rail, p + rail - UP * min(1.15, height * 0.29), chord * 0.27, chord * 0.27)


def _trestle(bm, height_at_xy, start, end, width, height, supports, bay_length=8.0):
    p0, p1 = Vector(start), Vector(end)
    _, _, yaw = _horizontal_frame(p0, p1)
    _box_truss(bm, p0, p1, width, height, bay_length)
    for fraction in supports:
        p = p0.lerp(p1, fraction)
        _tower(bm, height_at_xy, p, p.z - height * 0.35, width * 0.89, width * 0.74, yaw, width * 0.105)


def _build_road_steel(collection, height_at_xy):
    yaw = math.degrees(math.atan2(ROAD_EX[1], ROAD_EX[0]))
    masts = bmesh.new()
    for u, v, width, height in ((-7.6, 14.5, 0.90, 15.0), (-21.5, 22.0, 1.6, 18.0),
                                 (-21.5, 58.0, 1.8, 21.0), (24.0, 28.0, 1.8, 20.0)):
        _tower(masts, height_at_xy, _road_to_world(u, v), ROAD_Z_WORLD + height, width, width, yaw, 0.18, 3.0)
    sweep = bmesh.new()
    for start, end, width, height in (
        ((-17.2, -50.8, 43.5), (-11.8, -60.2, 66.0), 0.70, 0.78),
        ((-17.2, -50.8, 44.5), (-11.8, -60.2, 57.5), 0.30, 0.30),
        ((-26.8, -66.5, 43.5), (-21.2, -73.0, 61.5), 0.65, 0.75),
    ):
        _add_beam_between(sweep, Vector(start), Vector(end), width, height)
    for x, y, w, h in ((4.5, -70.0, 0.95, 64.0), (-21.2, -73.0, 1.25, 72.5), (-24.8, -79.5, 0.85, 73.0)):
        _tower(sweep, height_at_xy, (x, y), h, w, w, yaw, 0.18, 3.6)
    return (
        _finish(collection, "Block_Z1_LeftGantryMasts", masts, 0.37),
        _finish(collection, "Block_Z1_FgSweepGantry_4p73_5p50", sweep, 0.42),
    )


def _build_chevrons(collection, height_at_xy):
    bm = bmesh.new()
    for start, end, width, height, supports in (
        ((-118, -36, 47), (-78, -94, 65), 4.8, 4.0, (0.18, 0.46, 0.78)),
        ((-78, -94, 65), (-22, -134, 70), 4.6, 3.8, (0.40, 0.74, 1.0)),
        ((-132, -150, 48), (-104, -118, 82), 5.0, 4.4, (0.18, 0.47, 0.72)),
        ((-104, -118, 82), (-40, -148, 84), 4.8, 4.0, (0.3, 0.66, 1.0)),
    ):
        _trestle(bm, height_at_xy, start, end, width, height, supports)
    for x, y, z, w, yaw in ((-78, -94, 65, 7.2, -33), (-104, -118, 82, 8.3, -36), (-40, -148, 84, 6.0, -60)):
        _tower(bm, height_at_xy, (x, y), z + 1.7, w, w * 0.9, yaw, 0.7)
        _add_box(bm, (x, y, z + 1.9), (w * 1.3, w, 4.8), yaw)
        _add_box(bm, (x, y, z + 4.8), (w * 1.5, w * 1.08, 1.0), yaw)
    return _finish(collection, "Block_Z2_VChevronConveyors_9s", bm, 0.34)


def _build_pit_floor_complex(collection, height_at_xy):
    bm = bmesh.new()
    for x, y, z, w, l, yaw in ((-238, -84, 94, 13, 14, -24), (-268, -96, 78, 11, 15, -37),
                               (-233, -69, 83, 8, 11, -24)):
        _tower(bm, height_at_xy, (x, y), z - 7.5, w, l, yaw, 0.83, 5.8)
        for h, shrink in ((z - 11.5, 1.22), (z - 5.5, 1.04), (z - 1.1, 0.75)):
            _add_box(bm, (x, y, h), (w * shrink, l * shrink, 4.0), yaw)
        _add_cyl_z(bm, (x + 0.23 * w, y), z - 4.0, z + 0.7, w * 0.11, 12)
        _add_cyl_z(bm, (x - 0.23 * w, y), z - 4.0, z + 1.3, w * 0.09, 12)
    for start, end, width, height in (
        ((-250, 32, 54), (-316, -98, 52), 5.8, 3.7),
        ((-316, -98, 52), (-325, -127, 52), 5.2, 3.2),
        ((-238, -84, 76), (-271, -46, 60), 4.2, 3.4),
        ((-271, -46, 60), (-327, -21, 58), 4.0, 3.2),
    ):
        _trestle(bm, height_at_xy, start, end, width, height, (0.08, 0.35, 0.65, 0.92), 10.0)
    for x, y, w, l, h in ((-242, -42, 26, 15, 12), (-290, -111, 26, 13, 13), (-219, -28, 17, 23, 11)):
        z = _footing(height_at_xy, (x, y), w, l, -27)
        _add_box(bm, (x, y, z + h / 2), (w, l, h), -27)
        _add_box(bm, (x, y, z + h), (w * 1.04, l * 1.08, 1.1), -27)
    return _finish(collection, "Block_Z2_PitFloorComplex_11s", bm, 0.31)


def _build_convoy(collection):
    objects = []
    for index, pad in enumerate(CONVOY_PADS):
        bm = bmesh.new()
        w, length = pad.width, pad.length
        _add_box(bm, (0.0, 0.0, 1.48), (w * 0.84, length * 0.91, 0.84))
        _add_box(bm, (0.0, length * 0.33, 2.5), (w * 0.76, length * 0.28, 2.6))
        _add_box(bm, (0.0, -length * 0.13, 2.45), (w * 0.91, length * 0.61, 1.72))
        for sign in (-1, 1):
            _add_box(bm, (sign * w * 0.445, -length * 0.15, 3.55), (0.26, length * 0.63, 0.62))
            for y in (-length * 0.32, -length * 0.10, length * 0.34):
                center = Vector((sign * w * 0.39, y, 0.95))
                _cylinder_between(bm, center - Vector((0.44, 0, 0)), center + Vector((0.44, 0, 0)), 0.95, 16)
                _cylinder_between(bm, center, center + Vector((sign * 0.51, 0, 0)), 0.39, 12)
        qualifier = "Early" if index < len(EARLY_CONVOY) else "PitFloor"
        obj = _finish(collection, f"Block_Z2_Convoy{qualifier}_{index + 1:02d}", bm, 0.33)
        obj.location = (pad.x, pad.y, pad.z)
        obj.rotation_euler.z = math.radians(pad.yaw)
        obj["convoy_pad_index"] = index
        objects.append(obj)
    return objects


def _add_wheel(bm, spec, buckets=24):
    center = Vector(spec.center)
    radial_axis, axle = spec.horizontal_radius_axis, spec.axle
    radius, thickness = spec.radius, spec.thickness
    for sign in (-1, 1):
        half = thickness * 0.32
        rim = ((radius * 0.88, sign * half - 0.45), (radius * 0.88, sign * half + 0.45),
               (radius * 0.79, sign * half + 0.45), (radius * 0.79, sign * half - 0.45))
        _profile_shell(bm, center, radial_axis, UP, axle, rim, buckets * 2)
    _cylinder_between(bm, center - axle * thickness * 0.77, center + axle * thickness * 0.77, radius * 0.20, 24)

    for index in range(buckets):
        theta = math.tau * index / buckets
        radial = math.cos(theta) * radial_axis + math.sin(theta) * UP
        tangent = -math.sin(theta) * radial_axis + math.cos(theta) * UP
        rim_point = center + radial * (radius * 0.82)
        if index % 2 == 0:
            for sign in (-1, 1):
                side = sign * thickness * 0.32 * axle
                _add_beam_between(bm, center + radial * (radius * 0.14) + side, rim_point + side,
                                  thickness * 0.15, radius * 0.059)
        _add_beam_between(bm, rim_point - axle * thickness * 0.43, rim_point + axle * thickness * 0.43,
                          radius * 0.070, radius * 0.070)
        # Leave each scoop open at the tangent-facing mouth.
        tip = center + radial * (radius * 0.985)
        back = rim_point - tangent * (radius * 0.069)
        cutting = tip - tangent * (radius * 0.042)
        _add_beam_between(bm, cutting - axle * thickness * 0.48, cutting + axle * thickness * 0.48,
                          radius * 0.025, radius * 0.042)
        for sign in (-1, 1):
            side = axle * thickness * 0.46 * sign
            _add_beam_between(bm, back + side, tip + side, radius * 0.043, radius * 0.056)
            _add_beam_between(bm, rim_point + side + tangent * radius * 0.05, tip + side,
                              radius * 0.038, radius * 0.027)


def _build_excavator(collection):
    bm = bmesh.new()
    x, y, z = EXCAVATOR_BASE
    yaw = 3.0
    for sign in (-1, 1):
        cx = x + sign * 10.5
        _add_box(bm, (cx, y, z + 2.8), (7.4, 25.0, 4.1), yaw)
        for j in range(-6, 7):
            _add_box(bm, (cx, y + j * 1.84, z + 0.44), (8.0, 1.75, 0.88), yaw)
        _add_box(bm, (cx, y, z + 4.85), (8.0, 24.8, 0.78), yaw)
    _add_box(bm, (x, y, z + 4.4), (21.5, 20.8, 2.6), yaw)
    _annulus(bm, x, y, 10.4, 7.8, z + 5.0, z + 8.15, 32)
    _add_box(bm, (x, y, z + 8.65), (16.2, 20.3, 2.9), yaw)

    pivot = Vector(EXCAVATOR_PIVOT)
    wheel = Vector(EXCAVATOR_WHEEL.center)
    rear = Vector((-511.5, -40.0, 80.5))
    tower_tops = []
    for tx, ty, top in ((-513.9, 13.8, 115.5), (-501.0, 16.0, 122.5)):
        _add_vertical_truss_tower(bm, tx, ty, z + 8.0, top, 4.8, 7.4, yaw, 0.89, 9)
        tower_tops.append(Vector((tx, ty, top - 1.0)))
        for target in (wheel, rear):
            _add_beam_between(bm, tower_tops[-1], target + UP * 1.0, 0.46, 0.46)
            _add_beam_between(bm, tower_tops[-1] - UP * 3.8,
                              tower_tops[-1].lerp(target, 0.70) - UP * 2.4, 0.33, 0.33)
    _box_truss(bm, *tower_tops, 3.4, 3.2, 4.0, hood=False, walkway=False)
    _box_truss(bm, pivot, wheel, 8.8, 5.8, 7.0, hood=False)
    _box_truss(bm, pivot + UP * 2.0, rear, 8.2, 5.2, 7.5, hood=False)
    _add_box(bm, tuple(rear - UP * 1.1), (12.8, 14.4, 10.5), yaw)
    _add_wheel(bm, EXCAVATOR_WHEEL, 20)
    _add_wheel(bm, BucketWheel(tuple(rear + Vector((-5.2, -6.0, 0.0))), 5.9, 2.7, -26.0), 16)
    return _finish(collection, "Block_Z3_HeroExcavator_12p50_14p08s", bm, 0.29)


def _build_foreground_bridge(collection, height_at_xy):
    deck = bmesh.new()
    start, end = Vector((-582.0, 100.0, 79.0)), Vector((-604.0, 12.0, 79.0))
    _, side, yaw = _horizontal_frame(start, end)
    for offset in (-6.5, 6.5):
        shift = offset * side
        _box_truss(deck, start + shift, end + shift, 2.95, 7.2, 8.0, hood=False, walkway=False)
    # Parallel truss chords, open cross-girders and a narrow raised walkway on each edge.
    for f in np.linspace(0.0, 1.0, 15):
        pt = start.lerp(end, float(f))
        for z in (-3.1, 3.1):
            off = UP * z
            _add_beam_between(deck, pt - 7.9 * side + off, pt + 7.9 * side + off, 1.5, 0.9)
        _add_beam_between(deck, pt - 7.2 * side - UP * 2.7, pt + 7.2 * side + UP * 2.8, 0.66, 0.63)
    for sign in (-1, 1):
        offset = 8.5 * sign * side + UP * 3.35
        _add_beam_between(deck, start + offset, end + offset, 3.3, 0.62)
        _add_beam_between(deck, start + offset + UP * 1.12, end + offset + UP * 1.12, 0.16, 0.22)
    for frac in (0.05, 0.34, 0.66, 0.94):
        point = start.lerp(end, frac)
        _tower(deck, height_at_xy, point, point.z - 3.1, 14.4, 4.8, yaw, 1.16)

    housing = bmesh.new()
    center = Vector((-574.0, 108.0, 83.0))
    axle = Vector((-0.33, -0.944, 0.0)).normalized()
    for offset, radius in ((-9.0, 10.5), (7.0, 9.3)):
        c = center + offset * axle
        _cylinder_between(housing, c - 6.4 * axle, c + 6.4 * axle, radius, 32)
        for rib in (-5.8, -2.9, 0.0, 2.9, 5.8):
            _cylinder_between(housing, c + (rib - 0.42) * axle, c + (rib + 0.42) * axle, radius + 1.15, 32)
        _cylinder_between(housing, c - 8.0 * axle, c + 8.0 * axle, radius * 0.41, 20)
        _tower(housing, height_at_xy, c, c.z - 6.2, 9.5, 10.5, -19, 1.0)
    _box_truss(housing, center + Vector((-4.0, -4.0, -5.5)), Vector((-568.0, 72.0, 62.0)),
               9.1, 4.5, 6.0, hood=True)
    mast_xy = (-587.867, 124.654)
    _tower(housing, height_at_xy, mast_xy, 56.5, 2.0, 2.0, -21, 0.24, 3.8)
    _add_cyl_z(housing, mast_xy, 56.1, 57.0, 0.58, 16)
    return (
        _finish(collection, "Block_Z3_FgBridgeDeck_12p50s", deck, 0.29),
        _finish(collection, "Block_Z3_FgRotaryDrive_12p50s", housing, 0.32),
    )


def _build_rotary_pedestal(collection, height_at_xy):
    bm = bmesh.new()
    x, y = ROTARY_CENTER
    base = _footing(height_at_xy, (x, y), 61.0, 61.0, embed=3.0)
    for outer, inner, z0, z1 in (
        (41.0, 33.8, base, 49.0),
        (34.8, 27.1, 47.0, 58.0),
        (28.2, 20.6, 56.4, 66.7),
        (21.7, 14.5, 64.6, 75.1),
        (15.3, 10.2, 73.0, 84.6),
    ):
        _annulus(bm, x, y, outer, outer - 1.5, z0, z1)
        _annulus(bm, x, y, outer + 0.34, inner, z0 + 0.25, z0 + 1.5)
        _annulus(bm, x, y, outer + 0.42, outer - 2.1, z1 - 0.59, z1 + 0.16)
        _annulus(bm, x, y, inner + 0.8, inner, z0 + 1.5, z0 + 2.7)
        for j in range(24):
            theta = math.tau * j / 24
            radial = Vector((math.cos(theta), math.sin(theta), 0.0))
            mid = Vector((x, y, 0.0)) + radial * (outer + 0.6)
            _add_box(bm, (mid.x, mid.y, (z0 + z1) * 0.5), (2.9, 0.95, z1 - z0), math.degrees(theta))
            outside = Vector((x, y, z0 + 1.0)) + radial * (outer + 2.35)
            _add_beam_between(bm, outside, Vector((mid.x, mid.y, z1 - 0.7)), 0.68, 0.76)
    _add_cyl_z(bm, (x, y), base, 81.0, 8.4, 48)
    _annulus(bm, x, y, 12.0, 8.5, 83.0, 86.3)
    return _finish(collection, "Block_Z3_RotaryPedestal_14s", bm, 0.41)


def _catmull_rom(knots, subdivisions):
    controls = tuple(Vector(v) for v in knots)
    for i, (b, c) in enumerate(zip(controls, controls[1:])):
        a = controls[max(0, i - 1)]
        d = controls[min(i + 2, len(controls) - 1)]
        for j in range(subdivisions):
            t = j / subdivisions
            yield 0.5 * (
                2.0 * b + (-a + c) * t
                + (2.0 * a - 5.0 * b + 4.0 * c - d) * t**2
                + (-a + 3.0 * b - 3.0 * c + d) * t**3
            )
    yield controls[-1]


def _swept_box(bm, spine, width, below, above):
    """Join unduplicated sections along the hull instead of overlapping chord slabs."""
    sections = []
    for i, p in enumerate(spine):
        _, side, _ = _horizontal_frame(spine[max(0, i - 1)], spine[min(i + 1, len(spine) - 1)])
        sections.append(tuple(bm.verts.new(p + side * u + UP * z) for u, z in (
            (-width / 2, -below), (width / 2, -below), (width / 2, above), (-width / 2, above),
        )))
    for a, b in zip(sections, sections[1:]):
        for k in range(4):
            j = (k + 1) % 4
            bm.faces.new((a[k], a[j], b[j], b[k]))
    bm.faces.new(tuple(reversed(sections[0])))
    bm.faces.new(sections[-1])


def _build_overhang(collection, height_at_xy):
    hull = bmesh.new()
    knots = (
        (-804, 154, 114.5), (-805, 140, 113.5), (-818, 126, 113.0),
        (-841, 129, 112.0), (-866, 155, 110.3), (-872, 170, 110.1),
        (-857, 183, 112.7), (-849, 193, 112.0), (-842, 224, 112.0),
        (-835, 244, 112.0), (-836, 251, 117.0), (-833, 259, 119.0),
        (-838, 265.5, 112.8),
    )
    spine = tuple(_catmull_rom(knots, 3))
    _swept_box(hull, spine, 4.2, 1.68, 2.75)
    strakes = ([], [])
    for i, p in enumerate(spine):
        _, side, _ = _horizontal_frame(spine[max(0, i - 1)], spine[min(i + 1, len(spine) - 1)])
        for sign, strake in zip((-1, 1), strakes):
            strake.append(p + sign * side * 1.18 - UP * 1.73)
        if i % 2 == 0:
            _add_beam_between(hull, p - side * 2.16 - UP * 1.78, p + side * 2.16 - UP * 1.78, 0.43, 0.68)
    for strake in strakes:
        _swept_box(hull, strake, 0.62, 0.61, 0.31)
    bearing = Vector((-818.0, 73.0, 113.8))
    _box_truss(hull, bearing, Vector(knots[0]), 4.5, 3.7, 7.5, hood=True, walkway=False)
    support = bmesh.new()
    _tower(support, height_at_xy, bearing, bearing.z - 1.5, 6.1, 6.4, 21.0, 0.83)
    _add_box(support, tuple(bearing - UP * 1.5), (8.0, 7.6, 2.4), 21.0)
    return (
        _finish(collection, "Block_Z3_UpperOverhang_14p67_14p87s", hull, 0.27),
        _finish(collection, "Block_Z3_OverhangAbutment", support, 0.32),
    )


def _build_triple_wheels(collection, height_at_xy):
    wheels = bmesh.new()
    yokes = bmesh.new()
    bridge = bmesh.new()
    stations = []
    for spec in TRIPLE_WHEELS:
        _add_wheel(wheels, spec)
        center = Vector(spec.center)
        top = Vector((center.x, center.y, 112.0))
        stations.append(top)
        behind = center + spec.axle * (1.10 * spec.thickness)
        radial = spec.horizontal_radius_axis
        half_yoke = radial * (0.62 * spec.radius)
        _cylinder_between(wheels, center - spec.axle * spec.thickness * 0.53, behind, 4.6, 20)
        _box_truss(yokes, behind - half_yoke, behind + half_yoke, 4.2, 3.4, 8.0, hood=False, walkway=False)
        for sign in (-1, 1):
            point = behind + sign * half_yoke
            _tower(yokes, height_at_xy, point, top.z - 2.0, 5.2, 6.1, spec.axle_deg, 0.87, 7.0)
            knee = Vector((point.x, point.y, top.z - 2.0))
            _add_beam_between(yokes, knee, Vector((center.x, center.y, top.z - 1.2)), 1.7, 1.6)
    start, end = stations[0] + Vector((7, 6, 0)), stations[-1] - Vector((7, 6, 0))
    _box_truss(bridge, start, end, 11.4, 6.7, 8.0, hood=True)
    _, side, _ = _horizontal_frame(start, end)
    for sign in (-1, 1):
        offset = sign * side * 4.4 - UP * 1.8
        _add_beam_between(bridge, start + offset, end + offset, 2.2, 3.7)
    for start, end, supports in (
        ((-937, 213, 92), (-963, 211, 90), (0.85,)),
        ((-963, 211, 90), (-1006, 250, 80), (0.38, 0.78)),
        ((-1006, 250, 80), (-985, 290, 74), (0.22, 0.67)),
        ((-985, 290, 74), (-1080, 390, 78), (0.16, 0.49, 0.80, 1.0)),
    ):
        _trestle(bridge, height_at_xy, start, end, 7.1, 5.0, supports)
    return (
        _finish(collection, "Block_Z3_TripleBucketWheels_15p5_16p5s", wheels, 0.28),
        _finish(collection, "Block_Z3_BucketWheelYokes", yokes, 0.45),
        _finish(collection, "Block_Z3_BucketWheelBridgeAndTransfer", bridge, 0.39),
    )


def _stations(path, spacing):
    for i, (start, end) in enumerate(zip(path, path[1:])):
        a, b = Vector(start), Vector(end)
        forward, side, yaw = _horizontal_frame(a, b)
        length = Vector((b.x - a.x, b.y - a.y)).length
        count = math.ceil(length / spacing)
        for k in range(count):
            yield i, a.lerp(b, (k + 0.44) / count), forward, side, yaw


def _build_corridor_deck(collection, height_at_xy):
    bm = bmesh.new()
    path = tuple(Vector(p) for p in CORRIDOR_DECK)
    _swept_box(bm, path, 50.0, 2.45, 0.0)
    for a, b in zip(path, path[1:]):
        _, side, _ = _horizontal_frame(a, b)
        for off in (-20.0, -8.0, 8.0, 20.0):
            shift = side * off - UP * 4.1
            _add_beam_between(bm, a + shift, b + shift, 4.6, 4.9)
        for sign in (-1, 1):
            rail = sign * side * 24.1 + UP * 1.20
            _add_beam_between(bm, a + rail, b + rail, 1.38, 2.40)
            for lateral in (5.4, 7.4, 9.4):
                pipe = sign * side * lateral + UP * (3.0 + 0.60 * (lateral == 7.4))
                _cylinder_between(bm, a + pipe, b + pipe, 0.74, 12)
    for _, p, forward, side, yaw in _stations(CORRIDOR_DECK, 42.0):
        for sign in (-1, 1):
            pier = p + side * sign * 18.5
            bottom = _footing(height_at_xy, pier, 5.8, 6.0, yaw)
            top = p.z - 4.1
            _add_box(bm, (pier.x, pier.y, (bottom + top) * 0.5), (5.8, 6.0, top - bottom), yaw)
            _add_box(bm, (pier.x, pier.y, top), (8.2, 7.8, 2.0), yaw)
            for off in (5.2, 9.8):
                post = p + side * sign * off
                _add_beam_between(bm, post, post + UP * 3.7, 0.74, 0.74)
            rack = p + UP * 2.1 + side * sign * 7.5
            _add_beam_between(bm, rack - side * 3.15, rack + side * 3.15, 1.2, 0.68)
        _add_beam_between(bm, p - side * 23 - UP * 4.5, p + side * 23 - UP * 4.5, 3.2, 3.8)
        if round(p.x) % 2 == 0:
            joint = p + forward * 3.0
            _add_beam_between(bm, joint - side * 24, joint + side * 24, 0.45, 0.23)

    for i, p, _, side, yaw in _stations(CORRIDOR_DECK, 132.0):
        portal_z = 16.4 + 0.52 * i
        for sign in (-1, 1):
            post = p + sign * side * 22.35
            _add_vertical_truss_tower(bm, post.x, post.y, p.z - 0.8, p.z + portal_z, 2.4, 3.0, yaw, 0.62, 4)
        header = p + UP * portal_z
        _box_truss(bm, header - side * 23.1, header + side * 23.1, 3.8, 3.0, 7.7, hood=True, walkway=False)

    p = Vector((-1920.0, 1085.0, 187.0))
    _, side, _ = _horizontal_frame(path[3], path[4])
    _trestle(bm, height_at_xy, p - 60.5 * side, p + 60.5 * side,
             8.5, 5.0, (0.02, 0.13, 0.89, 0.98), 10.2)
    return _finish(collection, "Block_Z3_ElevatedCorridor_18_23s", bm, 0.40)


def _build_corridor_foreground_crossing(collection, height_at_xy):
    bm = bmesh.new()
    # Level deck perpendicular to the 20.50s sightline across the lower part of frame.
    center = Vector((-1542.2, 799.2, 138.8))
    cross = Vector((0.431, 0.902, 0.0)).normalized()
    left, right = center + 113.0 * cross, center - 113.0 * cross
    _trestle(bm, height_at_xy, left, right, 11.8, 5.6, (0.04, 0.14, 0.34, 0.68, 0.86, 0.96), 12.0)
    _add_beam_between(bm, left + UP * 2.85, right + UP * 2.85, 11.8, 1.28)
    _, side, _ = _horizontal_frame(left, right)
    for sign in (-1, 1):
        shift = sign * side * 5.65 + UP * 3.25
        _add_beam_between(bm, left + shift, right + shift, 0.64, 1.55)
    return _finish(collection, "Block_Z3_CanyonCrossing_20p50s", bm, 0.33)


def _hall(bm, height_at_xy, point, yaw, width, length, top, wide_valley):
    width *= 1.0 + 0.33 * wide_valley
    length *= 1.0 + 0.18 * wide_valley
    base = _footing(height_at_xy, point, width, length, yaw)
    height = max(12.0, top - base) * (1.0 - 0.40 * wide_valley)
    levels = (0.0, (1.0 - wide_valley) / 3.0 + 0.56 * wide_valley,
              (1.0 - wide_valley) * (2.0 / 3.0) + 0.81 * wide_valley, 1.0)
    for layer, (lower, upper) in enumerate(zip(levels, levels[1:])):
        z0, z1 = base + height * lower, base + height * upper
        scale = 1.0 - (0.18 + 0.05 * wide_valley) * layer
        _add_box(bm, (point.x, point.y, (z0 + z1) * 0.5), (width * scale, length * scale, z1 - z0), yaw)
        _add_box(bm, (point.x, point.y, z1 - 0.85), (width * scale + 1.7, length * scale + 1.9, 2.2), yaw)
    return base + height


def _build_canyon_flanks(collection, height_at_xy):
    objects = []
    for sign, label, color in ((1, "Left", 0.31), (-1, "Right", 0.39)):
        bm = bmesh.new()
        last_rack = None
        for station, (_, p, forward, side, yaw) in enumerate(_stations(CANYON_AXIS, 67.0)):
            s = (p.x - PIT_ORIGIN[0]) * PIT_ES[0] + (p.y - PIT_ORIGIN[1]) * PIT_ES[1]
            wide_valley = float(smoothstep(1350.0, 1580.0, s))
            inner = p + sign * side * (68.0 + 4.0 * (station % 3) + 22.0 * wide_valley)
            outer = p + sign * side * (110.0 + 8.0 * (station % 2) + 29.0 * wide_valley)
            outer += forward * (11.0 - 5.0 * (station % 4))
            inner_top = _hall(bm, height_at_xy, inner, yaw, 22, 49, p.z + 36 + 6 * (station % 4), wide_valley)
            _hall(bm, height_at_xy, outer, yaw, 29, 46, p.z + 43 + 6 * ((station + 2) % 4), wide_valley)

            wall = p + sign * side * 56.3
            base = _footing(height_at_xy, wall, 3.0, 46.0, yaw)
            for tier in range(3):
                q = wall + sign * side * 3.1 * tier + UP * (base - wall.z + 3.5 + 3.1 * tier)
                _add_box(bm, tuple(q), (4.15, 51.0 - 3.7 * tier, 7.3), yaw)
            for side_of_bay in (-1, 1):
                fin = wall + side_of_bay * forward * 18.0
                _add_box(bm, (fin.x, fin.y, base + 4.6), (7.9, 2.7, 9.2), yaw)

            rack = p + sign * side * 62.5 + UP * 15.5
            if last_rack is not None:
                _box_truss(bm, last_rack, rack, 3.95, 3.1, 10.0, hood=False)
            last_rack = rack
            _tower(bm, height_at_xy, rack, rack.z, 4.0, 4.7, yaw, 0.45)
            if station % 2 == (sign == 1):
                silo = outer + sign * side * 19.0 - forward * 17.0
                floor = height_at_xy(silo.x, silo.y) - 2.2
                top = max(p.z + 57.0 - 15.0 * wide_valley, floor + 32.0 - 7.0 * wide_valley)
                _add_cyl_z(bm, (silo.x, silo.y), floor, top - 3.0, 12.5, 24)
                _add_cyl_z(bm, (silo.x, silo.y), top - 3.1, top, 9.6, 24)
                _annulus(bm, silo.x, silo.y, 13.8, 11.9, top - 8.0, top - 6.35, 24)
                _box_truss(bm, inner + UP * (inner_top - inner.z - 4.0), Vector((silo.x, silo.y, top - 8.0)),
                           4.7, 3.5, 9.0)
            if station % 3 == 1:
                crane = inner + forward * 16.0
                crane_top = inner_top + 15.0 - 4.0 * wide_valley
                _tower(bm, height_at_xy, crane, crane_top, 4.2, 4.8, yaw, 0.42)
                tip = Vector((crane.x, crane.y, crane_top)) + 28.0 * forward + 13.0 * sign * side
                _box_truss(bm, Vector((crane.x, crane.y, crane_top)), tip, 2.2, 2.6, 7.0, hood=False, walkway=False)
        if sign < 0:
            xy = (-1785, 846)
            z0 = height_at_xy(*xy) - 3.0
            _add_cyl_z(bm, xy, z0, 211.0, 25.0, 32)
            _add_cyl_z(bm, xy, 210.0, 235.0, 16.0, 32)
            _annulus(bm, *xy, 26.5, 23.7, 204.0, 206.0, 32)
            _tower(bm, height_at_xy, (-1764, 842), 253.0, 5.9, 6.0, -33, 0.68, 10.0)
        objects.append(_finish(collection, f"Block_Z3_CanyonFlankingPlants_18_23s_{label}", bm, color))
    return objects


def _build_distant_pylon(collection, height_at_xy):
    bm = bmesh.new()
    # A narrow waist at camera altitude and wide shoulders high above the crossing.
    center = Vector((-2082.91, 1276.08, 0.0))
    floor = _footing(height_at_xy, center, 141.0, 120.0, embed=9.0)
    profile = (
        (130.0, floor), (130.0, 182.0), (98.0, 182.0), (88.0, 202.0),
        (65.0, 202.0), (25.0, 235.0), (15.0, 260.0), (15.0, 307.0),
        (29.0, 346.0), (47.0, 376.0), (66.0, 410.0), (99.0, 445.0),
        (104.0, 459.0), (85.0, 459.0), (72.0, 486.0), (64.0, 486.0),
        (62.0, 537.0), (48.0, 560.0), (44.0, 620.0), (31.0, 641.0),
        (28.0, 692.0), (17.0, 719.0), (7.5, 743.0), (3.0, 743.0), (3.0, floor),
    )
    _profile_shell(bm, center, Vector((0.82, -0.57, 0.0)), Vector((0.57, 0.82, 0.0)),
                   UP, profile, segments=24, aspect=0.89)
    for index in range(12):
        angle = index * 30.0
        radial = Vector((math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0.0))
        sill = center + radial * 11.0
        _add_box(bm, (sill.x, sill.y, 286.0), (6.4, 6.0, 98.0), angle)
        arm_bottom = center + radial * 45.0 + UP * 374.0
        arm_top = center + radial * 89.0 + UP * 453.0
        _add_beam_between(bm, arm_bottom, arm_top, 7.8, 9.6)
    return _finish(collection, "Block_Z3_DistantEnginePylon_24p50s", bm, 0.35)


def build_macro_blockouts(collection, height_at_xy):
    """Build fixed layouts and expose separate BVH targets for each side of the canyon."""
    return [
        *_build_road_steel(collection, height_at_xy),
        _build_chevrons(collection, height_at_xy),
        _build_pit_floor_complex(collection, height_at_xy),
        *_build_convoy(collection),
        _build_excavator(collection),
        *_build_foreground_bridge(collection, height_at_xy),
        _build_rotary_pedestal(collection, height_at_xy),
        *_build_overhang(collection, height_at_xy),
        *_build_triple_wheels(collection, height_at_xy),
        _build_corridor_deck(collection, height_at_xy),
        _build_corridor_foreground_crossing(collection, height_at_xy),
        *_build_canyon_flanks(collection, height_at_xy),
        _build_distant_pylon(collection, height_at_xy),
    ]


EXCAVATOR_OBSERVATIONS = {
    "wheel_left": ((0.345, 0.270), (0.370, 0.320), (0.380, 0.345)),
    "tower_mid": ((0.595, 0.220), (0.615, 0.300), (0.535, 0.330)),
    "pivot_base": ((0.575, 0.450), (0.535, 0.505), (0.495, 0.510)),
    "left_drum": ((0.210, 0.630), (0.355, 0.600), (0.370, 0.600)),
}
EXCAVATOR_FRAME_INDICES = (750, 798, 845)


def _camera_axes(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.array([
        (1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)),
        (2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)),
        (2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)),
    ])


def _independent_faces(normals, count):
    indices = np.array(list(itertools.combinations(range(len(normals)), count)), dtype=np.int64)
    matrices = normals[indices]
    independent = np.linalg.matrix_rank(matrices, tol=1e-10) == count
    return indices[independent], matrices[independent]


def _polytope_vertices(normals, offsets):
    indices, matrices = _independent_faces(normals, 3)
    vertices = np.linalg.solve(matrices, offsets[indices, None])[..., 0]
    feasible = np.all(vertices @ normals.T <= offsets + 1e-7, axis=1)
    if not np.any(feasible):
        raise ValueError("The excavator depth/height constraints have no feasible vertices")
    return vertices[feasible]


def _bounded_linear_fit(rows, constants, normals, offsets, faces):
    # In R3 the constrained quadratic minimizer is the unconstrained fit or lies
    # on the intersection of up to three independent active faces.
    hessian_inv = np.linalg.inv(rows.T @ rows)
    unconstrained = -hessian_inv @ (rows.T @ constants)
    if np.all(normals @ unconstrained <= offsets):
        return unconstrained
    best = None
    best_cost = math.inf
    for indices, matrices in faces:
        dual = matrices @ hessian_inv
        multipliers = np.linalg.solve(
            dual @ np.swapaxes(matrices, 1, 2),
            (matrices @ unconstrained - offsets[indices])[..., None],
        )
        candidates = unconstrained - (np.swapaxes(dual, 1, 2) @ multipliers)[..., 0]
        feasible = candidates[np.all(candidates @ normals.T <= offsets + 1e-8, axis=1)]
        if len(feasible):
            costs = np.sum(np.square(feasible @ rows.T + constants), axis=1)
            index = int(np.argmin(costs))
            if costs[index] < best_cost:
                best, best_cost = feasible[index], float(costs[index])
    if best is None:
        raise RuntimeError("Could not find a feasible linear least-squares fit")
    return best


def _bounded_pixel_fit(numerators, constants, forwards, depth_offsets,
                       depth_limits=(0.1, 450.0), z_limits=(40.0, 105.0),
                       rms_tolerance=0.00001):
    minimum_depth, maximum_depth = depth_limits
    normals = np.vstack((forwards, -forwards, (0, 0, 1), (0, 0, -1)))
    offsets = np.r_[maximum_depth - depth_offsets, depth_offsets - minimum_depth, z_limits[1], -z_limits[0]]
    faces = [_independent_faces(normals, count) for count in (1, 2, 3)]
    vertices = _polytope_vertices(normals, offsets)
    pixel_rows = numerators.reshape(-1, 3)
    pixel_constants = constants.ravel()
    row_forwards = np.repeat(forwards, 2, axis=0)
    row_depth_offsets = np.repeat(depth_offsets, 2)

    def residuals(point):
        return (numerators @ point + constants) / (forwards @ point + depth_offsets)[:, None]

    def refine(point):
        point = point.copy()
        point[2] = np.clip(point[2], *z_limits)
        residual = residuals(point)
        cost = float(np.sum(residual**2))
        for _ in range(80):
            depth = forwards @ point + depth_offsets
            jacobian = ((numerators - residual[..., None] * forwards[:, None, :]) /
                        depth[:, None, None]).reshape(-1, 3)
            linearized = _bounded_linear_fit(
                jacobian, residual.ravel() - jacobian @ point, normals, offsets, faces,
            )
            step = linearized - point
            for power in range(30):
                trial = point + (0.5**power) * step
                trial[2] = np.clip(trial[2], *z_limits)
                trial_residual = residuals(trial)
                trial_cost = float(np.sum(trial_residual**2))
                if trial_cost < cost:
                    break
            else:
                break
            improvement = cost - trial_cost
            point, residual, cost = trial, trial_residual, trial_cost
            if improvement < 1e-9:
                break
        return point, cost

    center = vertices.mean(axis=0)
    weights = np.repeat(forwards @ center + depth_offsets, 2)
    point, cost = refine(_bounded_linear_fit(
        pixel_rows / weights[:, None], pixel_constants / weights, normals, offsets, faces,
    ))

    # An improving point has |residual_j| <= sqrt(cost) for every image coordinate.
    # Positive depth makes each of those pixel limits a linear half-space.
    radius = math.sqrt(cost) + 1e-8
    search_normals = np.vstack((
        normals, pixel_rows - radius * row_forwards, -pixel_rows - radius * row_forwards,
    ))
    search_offsets = np.r_[
        offsets, radius * row_depth_offsets - pixel_constants,
        radius * row_depth_offsets + pixel_constants,
    ]
    vertices = _polytope_vertices(search_normals, search_offsets)
    root_lower = np.maximum(vertices.min(axis=0) - 1e-7, (-np.inf, -np.inf, z_limits[0]))
    root_upper = np.minimum(vertices.max(axis=0) + 1e-7, (np.inf, np.inf, z_limits[1]))
    forwards_positive = np.maximum(forwards, 0)
    forwards_negative = np.minimum(forwards, 0)
    split_weights = np.max(np.abs(forwards), axis=0)

    def lower_bound(lo, hi):
        d_lo = np.maximum(minimum_depth, forwards_positive @ lo + forwards_negative @ hi + depth_offsets)
        d_hi = np.minimum(maximum_depth, forwards_positive @ hi + forwards_negative @ lo + depth_offsets)
        if np.any(d_lo > d_hi + 1e-8):
            return math.inf, None
        d_hi = np.maximum(d_lo, d_hi)

        # With each denominator replaced by its box maximum, the weighted
        # linear fit is a lower bound. A convex quadratic's supporting plane
        # gives a valid box minimum bound even before coordinate descent converges.
        weights = np.repeat(d_hi, 2)
        rows = pixel_rows / weights[:, None]
        weighted_constants = pixel_constants / weights
        hessian = rows.T @ rows
        linear = rows.T @ weighted_constants
        trial = np.clip(np.linalg.solve(hessian, -linear), lo, hi)
        for _ in range(4):
            for axis in range(3):
                gradient = hessian[axis] @ trial + linear[axis]
                trial[axis] = np.clip(trial[axis] - gradient / hessian[axis, axis], lo[axis], hi[axis])
        gradient = 2 * (hessian @ trial + linear)
        minimizing_corner = np.where(gradient >= 0, lo, hi)
        weighted_bound = np.sum((rows @ trial + weighted_constants)**2) + gradient @ (minimizing_corner - trial)

        # An independent tighter bound on small boxes: d² <= (d_lo+d_hi)d - d_lo*d_hi.
        # For any lambda, ||numerator||²/t >= 2*lambda·numerator - ||lambda||²*t.
        # Use the incumbent clamped to this box to pick the dual lambda.
        anchor = np.clip(point, lo, hi)
        depth = np.clip(forwards @ anchor + depth_offsets, d_lo, d_hi)
        t = (d_lo + d_hi) * depth - d_lo * d_hi
        multipliers = (numerators @ anchor + constants) / t[:, None]
        squared = np.sum(multipliers**2, axis=1)
        slope = (2 * np.einsum("ik,ikj->j", multipliers, numerators)
                 - (squared * (d_lo + d_hi)) @ forwards)
        intercept = (2 * np.sum(multipliers * constants)
                     - squared @ ((d_lo + d_hi) * depth_offsets - d_lo*d_hi))
        secant_bound = intercept + slope @ np.where(slope >= 0, lo, hi)
        return max(0.0, float(max(weighted_bound, secant_bound)) - 1e-6), trial

    queue = []
    serial = itertools.count()
    evaluated = 0

    def visit(lo, hi):
        nonlocal point, cost, evaluated
        bound, trial = lower_bound(lo, hi)
        evaluated += 1
        if trial is not None and bound < cost:
            if np.all(normals @ trial <= offsets + 1e-8):
                candidate_cost = float(np.sum(residuals(trial)**2))
                if candidate_cost < cost - 1e-7:
                    point, cost = refine(trial)
            if bound < cost:
                heapq.heappush(queue, (bound, next(serial), lo, hi))

    visit(root_lower, root_upper)
    while queue and math.sqrt(cost / 3) - math.sqrt(queue[0][0] / 3) > rms_tolerance:
        if evaluated >= 100000:
            break
        _, _, lo, hi = heapq.heappop(queue)
        axis = int(np.argmax((hi - lo) * split_weights))
        midpoint = 0.5 * (lo[axis] + hi[axis])
        left_hi, right_lo = hi.copy(), lo.copy()
        left_hi[axis] = right_lo[axis] = midpoint
        visit(lo, left_hi)
        visit(right_lo, hi)

    rms_upper = math.sqrt(cost / 3)
    rms_lower = min(rms_upper, math.sqrt(queue[0][0] / 3)) if queue else rms_upper
    return point, residuals(point), {
        "rms_lower_bound_px": rms_lower,
        "rms_upper_bound_px": rms_upper,
        "optimality_gap_rms_px": rms_upper - rms_lower,
        "optimum_certified_within_px": rms_tolerance,
        "bounded_optimum_certified": rms_upper - rms_lower <= rms_tolerance,
        "search_boxes_evaluated": evaluated,
    }


def _vertical_reprojection_alternatives(vertical_rows, forwards, positions, point, pitch_deg):
    relative = point - positions
    z_shift = np.einsum("ij,ij->i", vertical_rows, relative) / vertical_rows[:, 2]
    heights = positions[:, 2] + z_shift

    # A pitch change rotates the projection equation about the horizontal
    # camera-right axis, preserving the rail translation, yaw and roll.
    right = np.cross(forwards, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right, axis=1)[:, None]
    parallel = np.sum(vertical_rows * right, axis=1)[:, None] * right
    alpha = np.sum(parallel * relative, axis=1)
    beta = np.sum((vertical_rows - parallel) * relative, axis=1)
    gamma = np.sum(np.cross(right, vertical_rows) * relative, axis=1)
    phase = np.arctan2(gamma, beta)
    arc = np.arccos(np.clip(-alpha / np.hypot(beta, gamma), -1.0, 1.0))
    options = (np.stack((phase+arc, phase-arc), axis=1) + np.pi) % (2*np.pi) - np.pi
    pitch_change = options[np.arange(len(positions)), np.argmin(np.abs(options), axis=1)]
    return heights, pitch_deg + np.degrees(pitch_change)


def excavator_3frame_diagnostic(merged_cam, sensor_width_mm, render_aspect):
    """Fit each fixed landmark to the 920×360 observations with positive camera-axis depth."""
    indices = EXCAVATOR_FRAME_INDICES
    camera_rows = [merged_cam[i]["cam"] for i in indices]
    positions = np.array([camera["location"] for camera in camera_rows], dtype=np.float64)
    axes = np.array([_camera_axes(camera["quaternion_wxyz"]) for camera in camera_rows])
    forwards = -axes[:, :, 2]
    depth_offsets = -np.sum(forwards * positions, axis=1)
    dims = np.array((920.0, 360.0))
    focal = np.array([camera["lens"] for camera in camera_rows]) / sensor_width_mm
    principal = dims * np.array([
        (0.5 - camera["shift_x"], 0.5 + render_aspect * camera["shift_y"])
        for camera in camera_rows
    ])
    scaled_axes = np.stack((axes[:, :, 0], -render_aspect * axes[:, :, 1]), axis=1)
    scaled_axes *= focal[:, None, None] * dims[None, :, None]
    pitch_deg = np.degrees(np.arctan2(forwards[:, 2], np.linalg.norm(forwards[:, :2], axis=1)))

    landmarks = {}
    for name, obs in EXCAVATOR_OBSERVATIONS.items():
        observed = np.array(obs)
        numerators = scaled_axes + (principal - observed*dims)[..., None] * forwards[:, None, :]
        constants = -np.einsum("ikj,ij->ik", numerators, positions)
        point, errors, certificate = _bounded_pixel_fit(numerators, constants, forwards, depth_offsets)
        projected = observed + errors/dims
        depth = forwards @ point + depth_offsets
        errs = np.linalg.norm(errors, axis=1)
        heights, pitches = _vertical_reprojection_alternatives(numerators[:, 1], forwards, positions, point, pitch_deg)
        landmarks[name] = {
            "bounded_optimum_xyz_m": point.tolist(),
            "rms_px": float(np.sqrt(np.mean(errs**2))),
            "max_err_px": float(np.max(errs)),
            "exceeds_60px_redline": bool(np.max(errs) > 60.0),
            "solver_certificate": certificate,
            "required_camera_delta_z_for_observed_v_m": float(heights[-1] - heights[0]),
            "required_camera_delta_pitch_for_observed_v_deg": float(pitches[-1] - pitches[0]),
            "frames": [
                {
                    "i": i, "t_sec": i/60,
                    "obs_u": o[0], "obs_v": o[1], "proj_u": float(p[0]), "proj_v": float(p[1]),
                    "du_px": float(e[0]), "dv_px": float(e[1]), "err_px": float(err),
                    "camera_axis_depth_m": float(d),
                    "required_camera_z_for_observed_v_m": float(height),
                    "required_camera_pitch_for_observed_v_deg": float(pitch),
                }
                for i, o, p, e, err, d, height, pitch in zip(
                    indices, obs, projected, errors, errs, depth, heights, pitches,
                )
            ],
        }

    translation = positions[-1] - positions[0]
    horizontal = float(np.linalg.norm(translation[:2]))
    return {
        "diagnostic_complete": all(row["solver_certificate"]["bounded_optimum_certified"] for row in landmarks.values()),
        "reference_raster_px": [920, 360],
        "frozen_camera_render_aspect": render_aspect,
        "frame_indices": list(indices),
        "world_z_range_m": [40.0, 105.0],
        "camera_axis_depth_range_m": [0.1, 450.0],
        "maximum_pixel_error_redline_px": 60.0,
        "landmarks": landmarks,
        "exceeds_60px_redline": all(row["exceeds_60px_redline"] for row in landmarks.values()),
        "camera_discrepancy": {
            "actual_camera_positions_xyz_m": positions.tolist(),
            "actual_delta_position_xyz_m": translation.tolist(),
            "actual_delta_position_length_m": float(np.linalg.norm(translation)),
            "actual_horizontal_travel_m": horizontal,
            "actual_delta_z_m": float(translation[2]),
            "actual_climb_deg": math.degrees(math.atan2(translation[2], horizontal)),
            "actual_pitch_deg": pitch_deg.tolist(),
            "actual_delta_pitch_deg": float(pitch_deg[-1] - pitch_deg[0]),
            "climb_along_initial_sightline_for_same_horizontal_travel_m": horizontal * math.tan(math.radians(-pitch_deg[0])),
            "counterfactual_scope": "Each pose alternative matches the observed v. The actual fit uses the frozen camera and both image coordinates.",
        },
    }


def audit_triple_bucket_wheel_exposure(height_at_xy):
    measures = []
    for number, wheel in enumerate(TRIPLE_WHEELS, start=1):
        center = Vector(wheel.center)
        radial = wheel.horizontal_radius_axis
        points = [center + fraction * wheel.radius * radial for fraction in (-0.5, 0, 0.5)]
        ground = [height_at_xy(point.x, point.y) for point in points]
        max_ground = max(ground)
        full_height = 2.0 * wheel.radius
        above_ground = center.z + wheel.radius - max_ground
        ratio = above_ground / full_height
        measures.append({
            "wheel": number,
            "project_i": 990,
            "center_xyz_m": list(wheel.center),
            "radius_m": wheel.radius,
            "axle_deg": wheel.axle_deg,
            "wheel_top_z_m": center.z + wheel.radius,
            "wheel_bottom_z_m": center.z - wheel.radius,
            "vertical_ray_samples": [
                {"x_m": p.x, "y_m": p.y, "terrain_z_m": z}
                for p, z in zip(points, ground)
            ],
            "terrain_max_z_m": max_ground,
            "exposed_height_m": above_ground,
            "exposure_ratio": ratio,
            "below_terrain_ratio": 1.0 - ratio,
            "ge_75pct_pass": ratio >= 0.75,
        })
    return {
        "project_i": 990,
        "sample_radius_fractions_along_wheel_plane": [-0.5, 0.0, 0.5],
        "minimum_exposure_ratio": 0.75,
        "minimum_polish_exposure_ratio": 0.78,
        "wheels": measures,
        "all_wheels_ge_75pct_pass": all(row["ge_75pct_pass"] for row in measures),
        "all_wheels_ge_78pct_pass": all(row["exposure_ratio"] >= 0.78 for row in measures),
    }


def audit_convoy_flat_benches(blockout_objects, height_at_xy):
    slots = {obj["convoy_pad_index"]: obj for obj in blockout_objects if "convoy_pad_index" in obj}
    measures = []
    for index, obj in sorted(slots.items()):
        vertices = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
        obj.data.vertices.foreach_get("co", vertices.ravel())
        minimum, maximum = vertices.min(axis=0), vertices.max(axis=0)
        transform = obj.matrix_world
        us = np.linspace(minimum[0], maximum[0], 9)
        vs = np.linspace(minimum[1], maximum[1], 23)
        footprint = [transform @ Vector((u, v, 0.0)) for u in us for v in vs]
        ground = np.array([height_at_xy(point.x, point.y) for point in footprint]).reshape(len(us), len(vs))
        du, dv = np.gradient(ground, us, vs, edge_order=2)
        step_rake = max(float(np.abs(np.diff(ground, axis=0) / np.diff(us)[:, None]).max()),
                        float(np.abs(np.diff(ground, axis=1) / np.diff(vs)[None, :]).max()))
        max_slope = math.degrees(math.atan(max(float(np.hypot(du, dv).max()), step_rake)))
        bottom_z = (transform @ Vector((0.0, 0.0, float(minimum[2])))).z
        contact_error = float(np.abs(bottom_z - ground).max())
        world_up = transform.to_quaternion() @ UP
        tilt = math.degrees(math.atan2(math.hypot(world_up.x, world_up.y), world_up.z))
        measures.append({
            "name": obj.name,
            "anchor_family": "6.50–10.00s" if index < len(EARLY_CONVOY) else "11.00s",
            "center_xy_m": [obj.location.x, obj.location.y],
            "sample_count": len(footprint),
            "terrain_z_min_m": float(ground.min()),
            "terrain_z_max_m": float(ground.max()),
            "max_footprint_slope_deg": max_slope,
            "chassis_tilt_deg": tilt,
            "mesh_bottom_z_m": bottom_z,
            "maximum_bottom_gap_m": contact_error,
            "flat_bench_pass": max_slope < 2.0 and tilt < 0.001 and contact_error <= 0.005,
        })
    return {
        "expected_vehicle_count": len(CONVOY_PADS),
        "vehicle_count": len(measures),
        "maximum_allowed_slope_exclusive_deg": 2.0,
        "maximum_allowed_bottom_gap_m": 0.005,
        "global_max_footprint_slope_deg": max((row["max_footprint_slope_deg"] for row in measures), default=None),
        "global_max_bottom_gap_m": max((row["maximum_bottom_gap_m"] for row in measures), default=None),
        "vehicles": measures,
        "all_convoy_flat_pass": len(measures) == len(CONVOY_PADS) and all(row["flat_bench_pass"] for row in measures),
    }


def _project_homogeneous(points, camera, sensor_width, aspect):
    axes = _camera_axes(camera["quaternion_wxyz"])
    local = (points - camera["location"]) @ axes
    depth = -local[:, 2]
    focal = camera["lens"] / sensor_width
    u = focal * local[:, 0] + (0.5 - camera["shift_x"]) * depth
    v = -focal * aspect * local[:, 1] + (0.5 + aspect * camera["shift_y"]) * depth
    return np.column_stack((u, v, depth))


def _frustum_section(triangle, normals, offsets):
    polygon = triangle
    for normal, offset in zip(normals, offsets):
        distances = polygon @ normal - offset
        if np.all(distances >= 0):
            continue
        if np.all(distances < 0):
            return None
        clipped = []
        for index, (previous, current) in enumerate(zip(np.roll(distances, 1), distances)):
            a, b = polygon[index - 1], polygon[index]
            if (previous < 0) != (current < 0):
                clipped.append(a + previous / (previous - current) * (b - a))
            if current >= 0:
                clipped.append(b)
        polygon = np.array(clipped)
    return polygon[:, :2] / polygon[:, 2:3]


def _projected_bounds(points, triangles, camera, sensor_width, aspect):
    hom = _project_homogeneous(points, camera, sensor_width, aspect)
    normals = np.array(((1, 0, 0), (-1, 0, 1), (0, 1, 0), (0, -1, 1), (0, 0, 1), (0, 0, -1)))
    offsets = np.array((0.0, 0.0, 0.0, 0.0, camera["clip_start"], -camera["clip_end"]))
    signed = (hom @ normals.T - offsets)[triangles]
    visible = np.all(signed >= 0, axis=(1, 2))
    ends = hom[triangles[visible].ravel()]
    projected = [ends[:, :2] / ends[:, 2:3]] if ends.size else []
    partial = ~visible & ~np.any(np.all(signed < 0, axis=1), axis=1)
    for index in np.flatnonzero(partial):
        clipped = _frustum_section(hom[triangles[index]], normals, offsets)
        if clipped is not None:
            projected.append(clipped)
    if not projected:
        return None
    uv = np.clip(np.concatenate(projected), 0.0, 1.0)
    return {
        "u_min": float(uv[:, 0].min()),
        "u_max": float(uv[:, 0].max()),
        "v_min": float(uv[:, 1].min()),
        "v_max": float(uv[:, 1].max()),
    }


def audit_macro_projections(merged_cam, sensor_width_mm, render_aspect, blockout_objects):
    checks = {
        "Block_Z2_VChevronConveyors_9s": (545,),
        "Block_Z2_PitFloorComplex_11s": (660,),
        "Block_Z3_HeroExcavator_12p50_14p08s": EXCAVATOR_FRAME_INDICES,
        "Block_Z3_FgBridgeDeck_12p50s": (750,),
        "Block_Z3_FgRotaryDrive_12p50s": (750, 798),
        "Block_Z3_RotaryPedestal_14s": (845, 880, 892),
        "Block_Z3_UpperOverhang_14p67_14p87s": (845, 880, 892),
        "Block_Z3_OverhangAbutment": (845, 880, 892),
        "Block_Z3_TripleBucketWheels_15p5_16p5s": (930, 990),
        "Block_Z3_ElevatedCorridor_18_23s": (1170, 1230, 1320),
        "Block_Z3_CanyonCrossing_20p50s": (1230,),
        "Block_Z3_CanyonFlankingPlants_18_23s_Left": (1170, 1230, 1320),
        "Block_Z3_CanyonFlankingPlants_18_23s_Right": (1170, 1230, 1320),
        "Block_Z3_DistantEnginePylon_24p50s": (1470,),
    }
    measured = {}
    for obj in blockout_objects:
        if obj.name not in checks:
            continue
        vertices = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
        obj.data.vertices.foreach_get("co", vertices.ravel())
        transform = np.asarray(obj.matrix_world)
        points = vertices @ transform[:3, :3].T + transform[:3, 3]
        obj.data.calc_loop_triangles()
        triangles = np.empty((len(obj.data.loop_triangles), 3), dtype=np.int32)
        obj.data.loop_triangles.foreach_get("vertices", triangles.ravel())
        measured[obj.name] = {
            str(index): _projected_bounds(points, triangles, merged_cam[index]["cam"], sensor_width_mm, render_aspect)
            for index in checks[obj.name]
        }
    landmarks = {
        750: {"main_wheel_hub": EXCAVATOR_WHEEL.center, "excavator_pivot": EXCAVATOR_PIVOT},
        798: {"beacon_at_drum_shoulder": (-587.867, 124.654, 57.0)},
        990: {f"bucket_wheel_{i}_hub": wheel.center for i, wheel in enumerate(TRIPLE_WHEELS, 1)},
    }
    projected_landmarks = {}
    for index, row in landmarks.items():
        points = _project_homogeneous(np.array(list(row.values())), merged_cam[index]["cam"],
                                      sensor_width_mm, render_aspect)
        projected_landmarks[str(index)] = {
            name: {"u": float(u / depth), "v": float(v / depth), "camera_axis_depth_m": float(depth)}
            for name, (u, v, depth) in zip(row, points)
        }
    return {
        "screen_origin": "top_left",
        "projection_envelopes_include_occluded_geometry": True,
        "frustum_clipped_geometry_uv": measured,
        "projected_landmarks": projected_landmarks,
    }
