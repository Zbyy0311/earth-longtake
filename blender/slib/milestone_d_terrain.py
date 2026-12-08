"""Clean Ground-Filtered Point-Cloud Mine Pit Terrain for Milestone D Geo-Reset (0.00-10.00s).

Replaces the unfiltered bumpy terrain & 92k GN rock scatter with:
- Ground-filtered heightfield fitted from sparse_points_metric.npz AFTER stripping
  overhead structures (gantry towers, stay cables, yellow crane trolley, chevron conveyors)
  via progressive morphological lower-envelope + iterative local-plane outlier rejection.
- Strict Z = 45.000m flat Stage 1 haul road corridor (0.00-6.00s wheel contact <= 0.005m)
  and wide flat 6.50s snowy yard.
- Clean wide flat midground bench at 9.08s with ONLY a low diagonal bottom-left slag berm
  (<= 2.2m gentle mound; ZERO twin 45-deg cones, ZERO invented black square pit).
- Pure fast Workbench clay/solid mesh (no Cycles shaders, no GN scatter).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import bpy
import numpy as np

ROAD_Z = 45.0
ROAD_ORIGIN_XY = np.array([25.84, 11.74], dtype=np.float64)
ROAD_DIR_XY = np.array([-5.5316, -16.6267], dtype=np.float64)
ROAD_DIR_XY /= np.linalg.norm(ROAD_DIR_XY)
ROAD_RIGHT_XY = np.array([-ROAD_DIR_XY[1], ROAD_DIR_XY[0]], dtype=np.float64)


def load_filtered_heightfield(filtered_npz_path: Path) -> dict:
    """Load pre-filtered ground heightfield produced by filter_terrain_and_solve_geo_reset.py."""
    data = np.load(filtered_npz_path)
    xs = data["xs"].astype(np.float64)
    ys = data["ys"].astype(np.float64)
    Z = data["Z"].astype(np.float64)
    road_lock = data["road_lock"].astype(np.float64)
    berm_w = (data["slag_tint"] if "slag_tint" in data else data["berm_w"]).astype(np.float64)
    nx, ny = len(xs), len(ys)
    step_x = float(xs[1] - xs[0])
    step_y = float(ys[1] - ys[0])
    x0, y0 = float(xs[0]), float(ys[0])

    gx, gy = np.gradient(Z, step_x, step_y)
    n_len = np.sqrt(gx * gx + gy * gy + 1.0)
    NX, NY, NZ = -gx / n_len, -gy / n_len, 1.0 / n_len

    def height_at(x: float, y: float) -> float:
        ux = (x - x0) / step_x
        uy = (y - y0) / step_y
        i0 = int(np.clip(math.floor(ux), 0, nx - 2))
        j0 = int(np.clip(math.floor(uy), 0, ny - 2))
        ax = float(np.clip(ux - i0, 0.0, 1.0))
        ay = float(np.clip(uy - j0, 0.0, 1.0))
        return float(
            Z[i0, j0] * (1.0 - ax) * (1.0 - ay)
            + Z[i0 + 1, j0] * ax * (1.0 - ay)
            + Z[i0, j0 + 1] * (1.0 - ax) * ay
            + Z[i0 + 1, j0 + 1] * ax * ay
        )

    def normal_at(x: float, y: float) -> np.ndarray:
        ux = (x - x0) / step_x
        uy = (y - y0) / step_y
        i0 = int(np.clip(math.floor(ux), 0, nx - 2))
        j0 = int(np.clip(math.floor(uy), 0, ny - 2))
        v = np.array([NX[i0, j0], NY[i0, j0], NZ[i0, j0]], dtype=np.float64)
        return v / np.linalg.norm(v)

    n_bench = (data["n_b2"] if "n_b2" in data else data["n_bench"]).astype(np.float64)
    d_bench = float(data["d_bench"][0]) if "d_bench" in data else 0.0
    return {
        "xs": xs,
        "ys": ys,
        "Z": Z,
        "road_lock": road_lock,
        "berm_w": berm_w,
        "height_at": height_at,
        "normal_at": normal_at,
        "n_bench": n_bench,
        "d_bench": d_bench,
    }


def build_geo_reset_terrain(
    scene: bpy.types.Scene,
    filtered_npz_path: Path,
    collection: bpy.types.Collection,
) -> dict:
    """Build clean Workbench clay terrain mesh from ground-filtered heightfield.
    Zero GN rock scatter, zero black square pits, zero unfiltered structure cones."""
    hf = load_filtered_heightfield(filtered_npz_path)
    xs, ys, Z = hf["xs"], hf["ys"], hf["Z"]
    berm_w = hf["berm_w"]
    nx, ny = len(xs), len(ys)

    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    verts = np.column_stack([XX.ravel(), YY.ravel(), Z.ravel()]).astype(np.float32)

    # Vectorized quad face index grid
    ii, jj = np.meshgrid(np.arange(nx - 1, dtype=np.int32), np.arange(ny - 1, dtype=np.int32), indexing="ij")
    v00 = (ii * ny + jj).ravel()
    v10 = ((ii + 1) * ny + jj).ravel()
    v11 = ((ii + 1) * ny + (jj + 1)).ravel()
    v01 = (ii * ny + (jj + 1)).ravel()
    faces = np.column_stack([v00, v10, v11, v01])

    me = bpy.data.meshes.new("GeoReset_FilteredTerrain_Mesh")
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(len(faces) * 4)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, len(faces) * 4, 4, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(faces), 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    me.update(calc_edges=True)

    # Clean subtle Workbench vertex color (light snow-gray road/bench vs medium slate low berm)
    col_attr = me.color_attributes.new(name="TerrainClay", type="BYTE_COLOR", domain="POINT")
    bw = berm_w.ravel()
    # Flat snowy road & bench = clean pale neutral gray (0.76, 0.78, 0.81), gentle low berm = darker slate (0.44, 0.46, 0.49)
    rgba = np.empty((len(verts), 4), dtype=np.float32)
    rgba[:, 0] = 0.76 * (1.0 - bw) + 0.44 * bw
    rgba[:, 1] = 0.78 * (1.0 - bw) + 0.46 * bw
    rgba[:, 2] = 0.81 * (1.0 - bw) + 0.49 * bw
    rgba[:, 3] = 1.0
    col_attr.data.foreach_set("color", rgba.ravel())

    obj = bpy.data.objects.new("GeoReset_FilteredTerrain", me)
    obj.color = (0.76, 0.78, 0.81, 1.0)
    collection.objects.link(obj)

    # Far horizon flat snow skirt (extends pit floor smoothly to 1200m so sky never leaks under far rim)
    skirt_me = bpy.data.meshes.new("GeoReset_FarHorizonSkirt_Mesh")
    s_verts = [
        (-1200.0, -1200.0, 42.0), (1200.0, -1200.0, 42.0),
        (1200.0, 1200.0, 42.0), (-1200.0, 1200.0, 42.0),
    ]
    skirt_me.from_pydata(s_verts, [], [(0, 1, 2, 3)])
    skirt_me.update()
    skirt_obj = bpy.data.objects.new("GeoReset_FarHorizonSkirt", skirt_me)
    skirt_obj.color = (0.78, 0.80, 0.83, 1.0)
    collection.objects.link(skirt_obj)

    print(
        f"[terrain] Built clean ground-filtered Workbench terrain: {nx}x{ny} ({len(faces):,} quads), "
        f"Z range [{Z.min():.1f}m, {Z.max():.1f}m], ZERO GN rocks, ZERO black pit!",
        flush=True,
    )
    return {
        "terrain_obj": obj,
        "skirt_obj": skirt_obj,
        "height_at": hf["height_at"],
        "normal_at": hf["normal_at"],
        "n_bench": hf["n_bench"],
    }
