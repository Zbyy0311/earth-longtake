"""
Pure-NumPy batch geometry builder for Blender 5.3+ (blender/slib/mesh_builder.py).

Design goals:
  - Zero slow bpy.ops.mesh / bmesh-per-primitive loops: builds vertices & faces in NumPy
    and uploads directly into bpy.types.Mesh via foreach_set().
  - Strictly outward CCW winding on every primitive (including X-mirrored pairs!).
  - Supports industrial bevels, multi-section lofts, 2D side-profile extrusions,
    3D beam/tube spans, lathe solids (tires/hubs), and shared-datablock instancing.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Iterable, Sequence

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


def _rot_matrix_xyz(rot_euler: Sequence[float]) -> np.ndarray:
    rx, ry, rz = rot_euler
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _orthonormal_frame_from_z(z_axis: np.ndarray) -> np.ndarray:
    z = z_axis / (np.linalg.norm(z_axis) + 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x) + 1e-12
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _chamfer_outline(points: np.ndarray, chamfer: float) -> np.ndarray:
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1, keepdims=True)
    offsets = edges * np.minimum(chamfer / lengths, 0.3)
    return np.stack((points - np.roll(offsets, 1, axis=0), points + offsets), axis=1).reshape(-1, 2)


def _rounded_rectangle(hx: float, hy: float, chamfer: float, z: float = 0.0) -> np.ndarray:
    corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    return np.column_stack((_chamfer_outline(corners, chamfer), np.full(8, z)))


@lru_cache(maxsize=8)
def _rounded_box_template(
    segments: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    """Connect planar faces, quarter-round edges, and spherical corner patches."""
    corners = np.array([
        [x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)
    ])
    weights = [
        (x, y, segments - x - y)
        for x in range(segments + 1)
        for y in range(segments + 1 - x)
    ]
    weight_indices = {weight: index for index, weight in enumerate(weights)}
    corner_indices = {tuple(signs): index for index, signs in enumerate(corners)}
    signs = np.repeat(corners, len(weights), axis=0)
    octant = np.sin(np.asarray(weights) * (math.pi / (2 * segments)))
    octant /= np.linalg.norm(octant, axis=1, keepdims=True)
    normals = np.tile(octant, (len(corners), 1)) * signs
    faces = []

    def vertex(corner: Sequence[int], weight: Sequence[int]) -> int:
        return corner_indices[tuple(corner)] * len(weights) + weight_indices[tuple(weight)]

    for axis in range(3):
        along, across = (axis + 1) % 3, (axis + 2) % 3
        weight = [0, 0, 0]
        weight[axis] = segments
        for sign in (-1, 1):
            face = []
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                corner = [0, 0, 0]
                corner[axis], corner[along], corner[across] = sign, u, v
                face.append(vertex(corner, weight))
            faces.append(tuple(face if sign > 0 else reversed(face)))

        for u in (-1, 1):
            for v in (-1, 1):
                end = [0, 0, 0]
                end[along], end[across] = u, v
                strip = []
                for step in range(segments + 1):
                    weight = [0, 0, 0]
                    weight[along], weight[across] = segments - step, step
                    end[axis] = -1
                    head = vertex(end, weight)
                    end[axis] = 1
                    strip.append((head, vertex(end, weight)))
                for (a, b), (c, d) in zip(strip, strip[1:]):
                    faces.append((a, b, d, c) if u * v < 0 else (c, d, b, a))

    for corner in corners:
        reverse = np.prod(corner) < 0
        for i in range(segments):
            for j in range(segments - i):
                k = segments - i - j
                a = vertex(corner, (i, j, k))
                b = vertex(corner, (i + 1, j, k - 1))
                c = vertex(corner, (i, j + 1, k - 1))
                faces.append((a, c, b) if reverse else (a, b, c))
                if k > 1:
                    d = vertex(corner, (i + 1, j + 1, k - 2))
                    faces.append((b, c, d) if reverse else (b, d, c))
    return signs, normals, faces


class MeshBuilder:
    """Accumulates polygonal geometry in NumPy and builds a clean Blender Mesh."""

    def __init__(self) -> None:
        self._verts_chunks: list[np.ndarray] = []
        self._faces: list[tuple[int, ...]] = []
        self._mat_indices: list[int] = []
        self._smooth_flags: list[bool] = []
        self._custom_normals: list[tuple[int, np.ndarray]] = []
        self._vcount: int = 0

    @property
    def vertex_count(self) -> int:
        return self._vcount

    @property
    def polygon_count(self) -> int:
        return len(self._faces)

    def add_raw(
        self,
        verts: np.ndarray,
        faces: Sequence[Sequence[int]],
        mat_idx: int = 0,
        smooth: bool = False,
        mirror_x: bool = False,
    ) -> None:
        v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
        if v.shape[0] == 0 or len(faces) == 0:
            return
        base = self._vcount
        self._verts_chunks.append(v)
        self._vcount += v.shape[0]
        for f in faces:
            self._faces.append(tuple(base + int(idx) for idx in f))
            self._mat_indices.append(int(mat_idx))
            self._smooth_flags.append(bool(smooth))

        if mirror_x:
            vm = v.copy()
            vm[:, 0] = -vm[:, 0]
            base_m = self._vcount
            self._verts_chunks.append(vm)
            self._vcount += vm.shape[0]
            for f in faces:
                # Reverse winding so reflection keeps strictly outward CCW normals
                self._faces.append(tuple(base_m + int(idx) for idx in reversed(f)))
                self._mat_indices.append(int(mat_idx))
                self._smooth_flags.append(bool(smooth))

    def add_box(
        self,
        center: Sequence[float],
        size: Sequence[float],
        rot_euler: Sequence[float] = (0.0, 0.0, 0.0),
        mat_idx: int = 0,
        mirror_x: bool = False,
    ) -> None:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        v = np.array(
            [
                [-hx, -hy, -hz],
                [+hx, -hy, -hz],
                [+hx, +hy, -hz],
                [-hx, +hy, -hz],
                [-hx, -hy, +hz],
                [+hx, -hy, +hz],
                [+hx, +hy, +hz],
                [-hx, +hy, +hz],
            ],
            dtype=np.float64,
        )
        if any(abs(a) > 1e-9 for a in rot_euler):
            v = v @ _rot_matrix_xyz(rot_euler).T
        v += np.asarray(center, dtype=np.float64)
        # Outward CCW quad faces
        faces = [
            (0, 3, 2, 1),  # -Z bottom
            (4, 5, 6, 7),  # +Z top
            (0, 1, 5, 4),  # -Y front
            (2, 3, 7, 6),  # +Y back
            (0, 4, 7, 3),  # -X right
            (1, 2, 6, 5),  # +X left
        ]
        self.add_raw(v, faces, mat_idx=mat_idx, smooth=False, mirror_x=mirror_x)

    def add_beveled_box(
        self,
        center: Sequence[float],
        size: Sequence[float],
        bevel: float = 0.08,
        rot_euler: Sequence[float] = (0.0, 0.0, 0.0),
        mat_idx: int = 0,
        mirror_x: bool = False,
    ) -> None:
        """Octagonal-beveled industrial block (chamfered along Z & XY corners via 3-tier loft)."""
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        b = min(bevel, hx * 0.45, hy * 0.45, hz * 0.45)
        if b < 1e-4:
            self.add_box(center, size, rot_euler=rot_euler, mat_idx=mat_idx, mirror_x=mirror_x)
            return

        def oct_ring(rx: float, ry: float, ch: float, z: float) -> np.ndarray:
            return np.array(
                [
                    [-rx + ch, -ry, z],
                    [+rx - ch, -ry, z],
                    [+rx, -ry + ch, z],
                    [+rx, +ry - ch, z],
                    [+rx - ch, +ry, z],
                    [-rx + ch, +ry, z],
                    [-rx, +ry - ch, z],
                    [-rx, -ry + ch, z],
                ],
                dtype=np.float64,
            )

        sections = [
            oct_ring(hx - b, hy - b, b * 0.65, -hz),
            oct_ring(hx, hy, b, -hz + b),
            oct_ring(hx, hy, b, +hz - b),
            oct_ring(hx - b, hy - b, b * 0.65, +hz),
        ]
        R = _rot_matrix_xyz(rot_euler) if any(abs(a) > 1e-9 for a in rot_euler) else None
        c = np.asarray(center, dtype=np.float64)
        transformed = []
        for s in sections:
            pts = (s @ R.T) if R is not None else s.copy()
            pts += c
            transformed.append(pts)
        self.add_loft(transformed, closed_caps=True, mat_idx=mat_idx, smooth=False, mirror_x=mirror_x)

    def add_multi_beveled_box(
        self,
        center: Sequence[float],
        size: Sequence[float],
        bevel: float = 0.08,
        segments: int = 2,
        rot_euler: Sequence[float] = (0.0, 0.0, 0.0),
        mat_idx: int = 0,
        mirror_x: bool = False,
    ) -> None:
        """Round all 12 edges while keeping the six broad steel faces planar."""
        half_size = np.asarray(size, dtype=np.float64) * 0.5
        if np.any(half_size <= 0.0) or segments < 1:
            raise ValueError("Beveled box requires positive dimensions and at least one bevel segment")
        radius = min(bevel, float(half_size.min()) * 0.9)
        if radius <= 0.0:
            self.add_box(center, size, rot_euler=rot_euler, mat_idx=mat_idx, mirror_x=mirror_x)
            return
        frame = _rot_matrix_xyz(rot_euler)
        self._add_rounded_box(center, half_size, radius, segments, frame, mat_idx, mirror_x)

    def _add_rounded_box(
        self,
        center: Sequence[float],
        half_size: np.ndarray,
        radius: float,
        segments: int,
        frame: np.ndarray,
        mat_idx: int,
        mirror_x: bool,
    ) -> None:
        signs, normals, faces = _rounded_box_template(segments)
        vertices = (signs * (half_size - radius) + normals * radius) @ frame.T + center
        normal_vectors = normals @ frame.T
        base = self.vertex_count
        self.add_raw(vertices, faces, mat_idx=mat_idx, smooth=True, mirror_x=mirror_x)
        self._custom_normals.append((base, normal_vectors))
        if mirror_x:
            self._custom_normals.append((base + len(vertices), normal_vectors * [-1, 1, 1]))

    def add_recessed_hatch(
        self,
        center: Sequence[float],
        size: Sequence[float],
        normal: Sequence[float] = (1.0, 0.0, 0.0),
        depth: float = 0.095,
        mat_idx: int = 0,
        seam_mat_idx: int | None = None,
        hardware_mat_idx: int | None = None,
        mirror_x: bool = False,
    ) -> None:
        """Add a raised flange with a recessed lid, dark well, and flush D latch."""
        width, height = size
        if min(width, height, depth) <= 0.0 or np.linalg.norm(normal) < 1e-8:
            raise ValueError("Hatch requires positive dimensions and a surface normal")
        frame = _orthonormal_frame_from_z(np.asarray(normal, dtype=np.float64))
        center = np.asarray(center, dtype=np.float64)
        seam_mat = mat_idx if seam_mat_idx is None else seam_mat_idx
        hardware = mat_idx if hardware_mat_idx is None else hardware_mat_idx
        short_side = min(width, height)
        lip = min(short_side * 0.115, depth * 0.9)
        seam = min(0.022, lip * 0.34)
        edge = min(lip * 0.20, depth * 0.12)
        hx, hy = width * 0.5, height * 0.5
        cut = min(short_side * 0.09, 0.085)

        def point(x: float, y: float, z: float) -> np.ndarray:
            return center + frame @ [x, y, z]

        def plate_profile(profile: Sequence[tuple[float, float, float, float]]) -> None:
            sections = [_rounded_rectangle(x, y, chamfer, z) @ frame.T + center for x, y, chamfer, z in profile]
            self._add_closed_profile(sections, mat_idx, mirror_x=mirror_x)

        ix, iy = hx - lip, hy - lip
        plate_profile([
            (hx - edge, hy - edge, cut, -0.13 * depth),
            (hx, hy, cut, 0.05 * depth),
            (hx, hy, cut, depth - edge),
            (hx - edge, hy - edge, cut, depth),
            (ix + edge, iy + edge, cut * 0.7, depth),
            (ix, iy, cut * 0.7, depth - edge),
            (ix, iy, cut * 0.7, -0.13 * depth),
        ])
        # The black backing sits behind the opening and also under the perimeter seam.
        self._add_rounded_box(
            point(0, 0, 0.12 * depth), np.array([ix + edge, iy + edge, depth * 0.11]),
            edge * 0.55, 2, frame, seam_mat, mirror_x,
        )
        lx, ly = ix - seam, iy - seam
        px, py = lx * 0.38, ly * 0.34
        pocket_cut = min(px, py) * 0.35
        lid_face = depth * 0.82
        plate_profile([
            (lx - edge, ly - edge, cut * 0.70, depth * 0.22),
            (lx, ly, cut * 0.70, depth * 0.38),
            (lx, ly, cut * 0.70, lid_face - edge),
            (lx - edge, ly - edge, cut * 0.70, lid_face),
            (px + edge, py + edge, pocket_cut, lid_face),
            (px, py, pocket_cut, lid_face - edge),
            (px, py, pocket_cut, depth * 0.22),
        ])
        self._add_rounded_box(
            point(0, 0, 0.32 * depth), np.array([px + edge, py + edge, depth * 0.10]),
            edge * 0.45, 2, frame, seam_mat, mirror_x,
        )
        latch_r = min(depth * 0.10, py * 0.11)
        latch_z = depth * 0.63
        handle = [point(px * 0.68 * math.cos(t), -py * 0.32 + py * 0.91 * math.sin(t), latch_z)
                  for t in np.linspace(0, math.pi, 17)]
        self.add_curved_tube(handle, latch_r, radial_segments=8, mat_idx=hardware, mirror_x=mirror_x)
        self.add_tube_span(handle[0], handle[-1], latch_r * 0.91, segments=12, mat_idx=hardware, mirror_x=mirror_x)
        for sign in (-1, 1):
            self.add_tube_span(point(sign * px * 0.68, -py * 0.32, depth * 0.36),
                               point(sign * px * 0.68, -py * 0.32, latch_z), latch_r * 1.6,
                               segments=12, mat_idx=hardware, mirror_x=mirror_x)

        hinge_r = min(lip * 0.55, short_side * 0.067)
        hinge_length = ly * 0.37
        hinge_x = -ix - lip * 0.10
        hinge_z = depth + hinge_r * 0.40
        for y in (-ly * 0.57, ly * 0.57):
            self.add_tube_span(point(hinge_x, y - hinge_length * 0.6, hinge_z),
                               point(hinge_x, y + hinge_length * 0.6, hinge_z), hinge_r * 0.58,
                               segments=18, mat_idx=hardware, mirror_x=mirror_x)
            for start, end in [(-0.5, -0.19), (-0.17, 0.17), (0.19, 0.5)]:
                barrel_mat = hardware if start == -0.17 else mat_idx
                self.add_tube_span(point(hinge_x, y + start * hinge_length, hinge_z),
                                   point(hinge_x, y + end * hinge_length, hinge_z), hinge_r,
                                   segments=20, mat_idx=barrel_mat, mirror_x=mirror_x)
            self._add_rounded_box(point(hinge_x + lip * 0.56, y, depth * 0.85),
                                  np.array([lip * 0.78, hinge_length * 0.19, hinge_r * 0.39]),
                                  hinge_r * 0.19, 2, frame, hardware, mirror_x)

        head_r = lip * 0.20
        fasteners = [(x, sign * (hy - lip * 0.50)) for x in (-hx * 0.71, 0.0, hx * 0.71) for sign in (-1, 1)]
        fasteners.extend((sign * (hx - lip * 0.50), 0.0) for sign in (-1, 1))
        for x, y in fasteners:
            self._add_axial_fastener(point(x, y, depth), frame[:, 2], head_r, hardware, mirror_x)

    def _add_closed_profile(
        self,
        sections: Sequence[np.ndarray],
        mat_idx: int,
        smooth: bool = False,
        mirror_x: bool = False,
    ) -> None:
        """Join loops around a closed profile without duplicating the seam ring."""
        ring_size = len(sections[0])
        ring_count = len(sections)
        faces = []
        for i in range(ring_count):
            a = i * ring_size
            b = ((i + 1) % ring_count) * ring_size
            for j in range(ring_size):
                k = (j + 1) % ring_size
                faces.append((a + j, a + k, b + k, b + j))
        self.add_raw(np.vstack(sections), faces, mat_idx=mat_idx, smooth=smooth, mirror_x=mirror_x)

    def _add_axial_fastener(
        self,
        center: np.ndarray,
        normal: np.ndarray,
        radius: float,
        mat_idx: int,
        mirror_x: bool,
    ) -> None:
        frame = _orthonormal_frame_from_z(normal)
        for segments, profile in ((16, ((1.10, -0.11), (1.27, 0.0), (1.27, 0.16), (1.10, 0.25))),
                                  (6, ((1.0, 0.20), (1.0, 0.65), (0.87, 0.80)))):
            angles = np.linspace(0.0, 2 * math.pi, segments, endpoint=False)
            circle = np.column_stack((np.cos(angles), np.sin(angles)))
            rings = [np.column_stack((circle * r * radius, np.full(segments, d * radius))) @ frame.T + center
                     for r, d in profile]
            self.add_loft(rings, mat_idx=mat_idx, mirror_x=mirror_x)

    def add_pipe_clamp(
        self,
        center: Sequence[float],
        axis: Sequence[float],
        radius: float,
        width: float = 0.095,
        mount_normal: Sequence[float] = (0.0, 0.0, 1.0),
        mat_idx: int = 0,
        hardware_mat_idx: int | None = None,
        mirror_x: bool = False,
    ) -> None:
        """Form a flanged P-clamp, saddle and captive bolts around a real pipe."""
        center = np.asarray(center, dtype=np.float64)
        direction = np.asarray(axis, dtype=np.float64)
        if min(radius, width) <= 0.0 or np.linalg.norm(direction) < 1e-8:
            raise ValueError("Pipe clamp requires a positive size and an axial direction")
        direction = direction / np.linalg.norm(direction)
        up = np.asarray(mount_normal, dtype=np.float64)
        up = up - np.dot(up, direction) * direction
        if np.linalg.norm(up) < 1e-8:
            up = _orthonormal_frame_from_z(direction)[:, 1]
        up /= np.linalg.norm(up)
        across = np.cross(up, direction)
        frame = np.column_stack((across, up, direction))
        hardware = mat_idx if hardware_mat_idx is None else hardware_mat_idx
        stock = max(0.007, min(radius * 0.2, width * 0.22))
        cross_section = _rounded_rectangle(stock * 0.5, width * 0.5, stock * 0.21)

        for start, stop, segments in ((-24.0, 204.0, 36), (202.0, 338.0, 22)):
            angle = np.radians(np.linspace(start, stop, segments + 1))
            radial = np.outer(np.cos(angle), across) + np.outer(np.sin(angle), up)
            sections = center + radial[:, None, :] * (radius + cross_section[:, 0:1] + stock * 0.34)
            sections += cross_section[:, 1:2] * direction
            self.add_loft(sections, mat_idx=mat_idx, smooth=False, mirror_x=mirror_x)

        for sign in (-1, 1):
            foot_center = center + across * sign * (radius + width * 0.28) - up * (radius + stock * 0.85)
            self._add_rounded_box(foot_center, np.array([width * 0.74, stock, width * 0.55]),
                                  stock * 0.46, 2, frame, mat_idx, mirror_x)
            shoulder = center + across * sign * radius * 0.89 - up * radius * 0.37
            self.add_beam_span(shoulder, foot_center, width * 0.69, stock * 1.6,
                               mat_idx=mat_idx, mirror_x=mirror_x)
            bolt_center = foot_center + across * sign * width * 0.18 + up * stock
            self._add_axial_fastener(bolt_center, up, min(stock * 1.25, width * 0.18), hardware, mirror_x)

    def add_d_shackle(
        self,
        center: Sequence[float],
        pin_axis: Sequence[float] = (1.0, 0.0, 0.0),
        direction: Sequence[float] = (0.0, 0.0, -1.0),
        radius: float = 0.18,
        length: float = 0.38,
        rod_radius: float = 0.042,
        mat_idx: int = 0,
        pin_mat_idx: int | None = None,
        mirror_x: bool = False,
    ) -> None:
        """Forge a round bow down from the pin center, with drilled eyes and a retained pin."""
        center = np.asarray(center, dtype=np.float64)
        across = np.asarray(pin_axis, dtype=np.float64)
        if not 0 < rod_radius < min(radius, length) * 0.5 or np.linalg.norm(across) < 1e-8:
            raise ValueError("Shackle requires a pin axis and a bow larger than its stock")
        across = across / np.linalg.norm(across)
        ahead = np.asarray(direction, dtype=np.float64)
        ahead = ahead - np.dot(ahead, across) * across
        if np.linalg.norm(ahead) < 1e-8:
            raise ValueError("Shackle bow direction must be independent of its pin axis")
        ahead /= np.linalg.norm(ahead)
        depth_axis = np.cross(across, ahead)
        pin_mat = mat_idx if pin_mat_idx is None else pin_mat_idx
        walk = np.linspace(0.0, math.pi, 31)
        curve = (center + np.outer(radius * np.cos(walk), across)
                 + np.outer(rod_radius * 1.12 + (length - rod_radius * 1.12) * np.sin(walk), ahead))
        self.add_curved_tube(curve, rod_radius, radial_segments=14, mat_idx=mat_idx, mirror_x=mirror_x)

        eye_outer = rod_radius * 1.55
        pin_r = rod_radius * 0.68
        eye_width = rod_radius * 0.88
        theta = np.linspace(0.0, 2 * math.pi, 24, endpoint=False)
        circle = np.outer(np.cos(theta), ahead) + np.outer(np.sin(theta), depth_axis)
        for sign in (-1, 1):
            eye_center = center + across * sign * radius
            shape = [
                (eye_outer * 0.90, -eye_width), (eye_outer, -eye_width * 0.72),
                (eye_outer, eye_width * 0.72), (eye_outer * 0.90, eye_width),
                (pin_r * 1.04, eye_width), (pin_r * 1.04, -eye_width),
            ]
            rings = [eye_center + circle * r + across * x for r, x in shape]
            self._add_closed_profile(rings, mat_idx, smooth=True, mirror_x=mirror_x)
        half_pin = radius + eye_width * 1.15
        self.add_tube_span(center - across * half_pin, center + across * half_pin,
                           pin_r, segments=20, mat_idx=pin_mat, mirror_x=mirror_x)
        self._add_axial_fastener(center + across * half_pin, across, pin_r * 1.21, pin_mat, mirror_x)
        self._add_axial_fastener(center - across * half_pin, -across, pin_r * 1.21, pin_mat, mirror_x)

    def add_loft(
        self,
        sections: Sequence[np.ndarray],
        closed_caps: bool = True,
        mat_idx: int = 0,
        smooth: bool = False,
        mirror_x: bool = False,
    ) -> None:
        """
        Loft a closed ring across N sections (each shape (M, 3), M >= 3).
        Automatically enforces strictly outward normals using signed volume test.
        """
        sec_arr = [np.asarray(s, dtype=np.float64).reshape(-1, 3) for s in sections]
        n_sec = len(sec_arr)
        m = sec_arr[0].shape[0]
        if n_sec < 2 or m < 3:
            return
        verts = np.vstack(sec_arr)
        faces: list[tuple[int, ...]] = []
        for s in range(n_sec - 1):
            a = s * m
            b = (s + 1) * m
            for j in range(m):
                k = (j + 1) % m
                faces.append((a + j, a + k, b + k, b + j))

        if closed_caps:
            # Cap start (reversed) and cap end
            faces.append(tuple(reversed(range(0, m))))
            last = (n_sec - 1) * m
            faces.append(tuple(range(last, last + m)))

        # Verify signed volume > 0 (outward CCW); if negative, flip all faces
        if closed_caps:
            vol6 = 0.0
            origin = verts.mean(axis=0)
            vp = verts - origin
            for f in faces:
                v0 = vp[f[0]]
                for t in range(1, len(f) - 1):
                    vol6 += float(np.dot(v0, np.cross(vp[f[t]], vp[f[t + 1]])))
            if vol6 < 0.0:
                faces = [tuple(reversed(f)) for f in faces]

        self.add_raw(verts, faces, mat_idx=mat_idx, smooth=smooth, mirror_x=mirror_x)

    def add_extruded_yz(
        self,
        profile_yz: Sequence[Sequence[float]],
        x_center: float,
        thickness: float,
        mat_idx: int = 0,
        mirror_x: bool = False,
    ) -> None:
        """Extrude a 2D (Y, Z) polygon along X centered at x_center with width=thickness."""
        pts = np.asarray(profile_yz, dtype=np.float64).reshape(-1, 2)
        x0 = x_center - thickness * 0.5
        x1 = x_center + thickness * 0.5
        s0 = np.column_stack([np.full(len(pts), x0), pts[:, 0], pts[:, 1]])
        s1 = np.column_stack([np.full(len(pts), x1), pts[:, 0], pts[:, 1]])
        self.add_loft([s0, s1], closed_caps=True, mat_idx=mat_idx, smooth=False, mirror_x=mirror_x)

    def add_extruded_xz(
        self,
        profile_xz: Sequence[Sequence[float]],
        y_center: float,
        thickness: float,
        mat_idx: int = 0,
        mirror_x: bool = False,
    ) -> None:
        """Extrude a 2D (X, Z) cross-section polygon along Y."""
        pts = np.asarray(profile_xz, dtype=np.float64).reshape(-1, 2)
        y0 = y_center - thickness * 0.5
        y1 = y_center + thickness * 0.5
        s0 = np.column_stack([pts[:, 0], np.full(len(pts), y0), pts[:, 1]])
        s1 = np.column_stack([pts[:, 0], np.full(len(pts), y1), pts[:, 1]])
        self.add_loft([s0, s1], closed_caps=True, mat_idx=mat_idx, smooth=False, mirror_x=mirror_x)

    def add_cylinder(
        self,
        center: Sequence[float],
        radius_bottom: float,
        radius_top: float,
        height: float,
        segments: int = 24,
        axis: str = "Z",
        caps: bool = True,
        mat_idx: int = 0,
        smooth: bool = True,
        mirror_x: bool = False,
    ) -> None:
        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        hh = height * 0.5
        r0 = np.column_stack([ca * radius_bottom, sa * radius_bottom, np.full(segments, -hh)])
        r1 = np.column_stack([ca * radius_top, sa * radius_top, np.full(segments, +hh)])

        if axis == "X":
            R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
        elif axis == "Y":
            R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
        else:
            R = np.eye(3, dtype=np.float64)

        c = np.asarray(center, dtype=np.float64)
        s0 = r0 @ R.T + c
        s1 = r1 @ R.T + c
        self.add_loft([s0, s1], closed_caps=caps, mat_idx=mat_idx, smooth=smooth, mirror_x=mirror_x)

    def add_tube_span(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        radius: float,
        segments: int = 12,
        caps: bool = True,
        mat_idx: int = 0,
        smooth: bool = True,
        mirror_x: bool = False,
    ) -> None:
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return
        F = _orthonormal_frame_from_z(d)
        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        ring = np.column_stack([np.cos(angles) * radius, np.sin(angles) * radius, np.zeros(segments)])
        s0 = ring @ F.T + a
        s1 = ring @ F.T + b
        self.add_loft([s0, s1], closed_caps=caps, mat_idx=mat_idx, smooth=smooth, mirror_x=mirror_x)

    def add_beam_span(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        width: float,
        depth: float,
        mat_idx: int = 0,
        mirror_x: bool = False,
    ) -> None:
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return
        F = _orthonormal_frame_from_z(d)
        hw, hd = width * 0.5, depth * 0.5
        ring = np.array([[-hw, -hd, 0], [+hw, -hd, 0], [+hw, +hd, 0], [-hw, +hd, 0]], dtype=np.float64)
        s0 = ring @ F.T + a
        s1 = ring @ F.T + b
        self.add_loft([s0, s1], closed_caps=True, mat_idx=mat_idx, smooth=False, mirror_x=mirror_x)

    def add_i_beam_span(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        width: float,
        depth: float,
        flange_axis: Sequence[float] = (1.0, 0.0, 0.0),
        mat_idx: int = 0,
        mirror_x: bool = False,
    ) -> None:
        """Extrude a rolled I section with chamfered toes and web-to-flange roots."""
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        if length < 1e-6:
            return
        if min(width, depth) <= 0.0:
            raise ValueError("I-beam requires a positive cross section")
        along = (b - a) / length
        across = np.asarray(flange_axis, dtype=np.float64)
        across = across - np.dot(across, along) * along
        if np.linalg.norm(across) < 1e-8:
            across = _orthonormal_frame_from_z(along)[:, 0]
        across /= np.linalg.norm(across)
        web_axis = np.cross(along, across)
        w, d = width * 0.5, depth * 0.5
        web, root = w * 0.31, d * 0.69
        section = np.array([
            [-w, -d], [w, -d], [w, -root], [web, -root], [web, root], [w, root],
            [w, d], [-w, d], [-w, root], [-web, root], [-web, -root], [-w, -root],
        ])
        section = _chamfer_outline(section, min(width, depth) * 0.049)
        ring = np.outer(section[:, 0], across) + np.outer(section[:, 1], web_axis)
        self.add_loft([ring + a, ring + b], mat_idx=mat_idx, mirror_x=mirror_x)

    def add_open_web_truss(
        self,
        lower_start: Sequence[float],
        lower_end: Sequence[float],
        upper_start: Sequence[float],
        upper_end: Sequence[float],
        bays: int = 3,
        width: float = 0.25,
        depth: float = 0.22,
        mat_idx: int = 0,
        gusset_mat_idx: int | None = None,
        mirror_x: bool = False,
    ) -> None:
        """Build a Warren truss with diagonals, posts, and bolted fishplates."""
        if bays < 1 or min(width, depth) <= 0.0:
            raise ValueError("Truss requires at least one bay and a positive member section")
        low = np.linspace(lower_start, lower_end, bays + 1)
        high = np.linspace(upper_start, upper_end, bays + 1)
        along = high[-1] - high[0]
        gap = (high - low).mean(axis=0)
        normal = np.cross(along, gap)
        if np.linalg.norm(normal) < 1e-8:
            raise ValueError("Truss chords must define a nonzero plane")
        along /= np.linalg.norm(along)
        normal /= np.linalg.norm(normal)
        plate_mat = mat_idx if gusset_mat_idx is None else gusset_mat_idx

        def beam(a: np.ndarray, b: np.ndarray, scale: float) -> None:
            self.add_i_beam_span(a, b, width * scale, depth * scale, normal, mat_idx, mirror_x)

        for chord in (low, high):
            beam(chord[0], chord[-1], 1.0)
        for i in range(bays):
            a, b = (low, high) if i % 2 == 0 else (high, low)
            beam(a[i], b[i + 1], 0.82)
        for a, b in zip(low, high):
            beam(a, b, 0.64)

        plate_run = min(depth * 0.90, np.linalg.norm(high[1] - high[0]) * 0.24)
        for chord, opposite in ((low, high), (high, low)):
            for node, other in zip(chord, opposite):
                toward = other - node
                plate_reach = min(depth * 1.60, np.linalg.norm(toward) * 0.34)
                if plate_reach < 1e-6:
                    continue
                toward /= np.linalg.norm(toward)
                polygon = np.array([
                    [-plate_run, -plate_reach * 0.26], [plate_run, -plate_reach * 0.26],
                    [plate_run * 0.52, plate_reach * 0.94], [0.0, plate_reach],
                    [-plate_run * 0.52, plate_reach * 0.94],
                ])
                thickness = width * 0.13
                for sign in (-1, 1):
                    outside = normal * sign
                    outer = node + outside * (width * 0.5 + thickness * 0.72)
                    section_list = []
                    for scale, offset in ((0.94, -thickness), (1.0, -thickness * 0.78),
                                          (1.0, -thickness * 0.22), (0.94, 0.0)):
                        outline = _chamfer_outline(polygon * scale, plate_run * 0.12)
                        section_list.append(outer + outside * offset
                                            + np.outer(outline[:, 0], along)
                                            + np.outer(outline[:, 1], toward))
                    self.add_loft(section_list, mat_idx=plate_mat, mirror_x=mirror_x)
                    for side in (-1, 1):
                        for frac in (0.05, 0.57):
                            bolt = outer + along * side * plate_run * (0.57 - frac * 0.34) + toward * plate_reach * frac
                            self._add_axial_fastener(bolt, outside, min(width * 0.081, plate_run * 0.10),
                                                   plate_mat, mirror_x)

    def add_lathe(
        self,
        profile_ra: Sequence[Sequence[float]],
        segments: int = 36,
        axis: str = "X",
        center: Sequence[float] = (0.0, 0.0, 0.0),
        mat_idx: int = 0,
        smooth: bool = True,
        mirror_x: bool = False,
        closed_caps: bool = True,
    ) -> None:
        """Revolve a 2D (radius, axial_offset) profile around X, Y, or Z axis."""
        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        if axis == "X":
            R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
        elif axis == "Y":
            R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
        else:
            R = np.eye(3, dtype=np.float64)
        c = np.asarray(center, dtype=np.float64)
        sections = []
        for r, ax in profile_ra:
            rr = max(float(r), 1e-4)
            ring = np.column_stack([ca * rr, sa * rr, np.full(segments, float(ax))])
            sections.append(ring @ R.T + c)
        self.add_loft(sections, closed_caps=closed_caps, mat_idx=mat_idx, smooth=smooth, mirror_x=mirror_x)

    def add_curved_tube(
        self,
        points: Sequence[Sequence[float]],
        radius: float,
        radial_segments: int = 12,
        corrugated_amp: float = 0.0,
        corrugated_freq: float = 1.0,
        caps: bool = True,
        mat_idx: int = 0,
        smooth: bool = True,
        mirror_x: bool = False,
    ) -> None:
        """Sweep a circular (optionally corrugated) tube along a 3D polyline using parallel transport."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        if n < 2:
            return
        angles = np.linspace(0.0, 2.0 * math.pi, radial_segments, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)

        sections = []
        prev_t = None
        prev_u = None
        for idx in range(n):
            if idx == 0:
                t = pts[1] - pts[0]
            elif idx == n - 1:
                t = pts[-1] - pts[-2]
            else:
                t = pts[idx + 1] - pts[idx - 1]
            t = t / (np.linalg.norm(t) + 1e-12)
            if prev_t is None:
                F = _orthonormal_frame_from_z(t)
                u, v = F[:, 0], F[:, 1]
            else:
                # Parallel transport frame to prevent twisting
                u = prev_u - np.dot(prev_u, t) * t
                un = np.linalg.norm(u)
                if un < 1e-6:
                    F = _orthonormal_frame_from_z(t)
                    u, v = F[:, 0], F[:, 1]
                else:
                    u /= un
                    v = np.cross(t, u)
            prev_t, prev_u = t, u
            r_eff = radius
            if corrugated_amp > 0.0:
                r_eff = radius + corrugated_amp * math.sin(idx * corrugated_freq * math.pi)
            ring = pts[idx] + np.outer(ca * r_eff, u) + np.outer(sa * r_eff, v)
            sections.append(ring)
        self.add_loft(sections, closed_caps=caps, mat_idx=mat_idx, smooth=smooth, mirror_x=mirror_x)

    def add_coil_spring(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        coil_radius: float,
        wire_radius: float,
        turns: int = 7,
        steps_per_turn: int = 12,
        radial_segments: int = 8,
        mat_idx: int = 0,
        mirror_x: bool = False,
    ) -> None:
        """Build a true 3D helical suspension coil spring spanning p0 -> p1."""
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-4:
            return
        F = _orthonormal_frame_from_z(d)
        total_steps = turns * steps_per_turn + 1
        ts = np.linspace(0.0, 1.0, total_steps)
        ang = ts * turns * 2.0 * math.pi
        local = np.column_stack([np.cos(ang) * coil_radius, np.sin(ang) * coil_radius, ts * length])
        world_pts = local @ F.T + a
        self.add_curved_tube(
            world_pts,
            radius=wire_radius,
            radial_segments=radial_segments,
            caps=True,
            mat_idx=mat_idx,
            smooth=True,
            mirror_x=mirror_x,
        )

    def add_bolt_line(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        count: int,
        radius: float = 0.032,
        height: float = 0.035,
        axis: str = "X",
        mat_idx: int = 0,
        mirror_x: bool = False,
    ) -> None:
        """Add an industrial line of hexagonal bolt heads + washers along p0 -> p1."""
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        for k in range(count):
            u = k / max(1, count - 1) if count > 1 else 0.5
            pt = a * (1.0 - u) + b * u
            self.add_cylinder(pt, radius, radius * 0.92, height, segments=6, axis=axis, mat_idx=mat_idx, smooth=False, mirror_x=mirror_x)

    def build_mesh(
        self,
        name: str,
        materials: Sequence[bpy.types.Material] | None = None,
        sharp_angle_deg: float = 35.0,
    ) -> bpy.types.Mesh:
        mesh = bpy.data.meshes.new(name)
        if not self._verts_chunks or not self._faces:
            return mesh

        verts = np.vstack(self._verts_chunks).astype(np.float32)
        n_verts = verts.shape[0]
        n_polys = len(self._faces)

        loop_totals = np.fromiter((len(f) for f in self._faces), dtype=np.int32, count=n_polys)
        loop_starts = np.empty(n_polys, dtype=np.int32)
        loop_starts[0] = 0
        if n_polys > 1:
            np.cumsum(loop_totals[:-1], out=loop_starts[1:])
        total_loops = int(loop_totals.sum())

        loop_verts = np.empty(total_loops, dtype=np.int32)
        cursor = 0
        for f in self._faces:
            lf = len(f)
            loop_verts[cursor : cursor + lf] = f
            cursor += lf

        mesh.vertices.add(n_verts)
        mesh.vertices.foreach_set("co", verts.ravel())

        mesh.loops.add(total_loops)
        mesh.loops.foreach_set("vertex_index", loop_verts)

        mesh.polygons.add(n_polys)
        mesh.polygons.foreach_set("loop_start", loop_starts)
        mesh.polygons.foreach_set("loop_total", loop_totals)
        mesh.polygons.foreach_set("material_index", np.asarray(self._mat_indices, dtype=np.int32))
        mesh.polygons.foreach_set("use_smooth", np.asarray(self._smooth_flags, dtype=bool))

        mesh.update(calc_edges=True)
        mesh.validate(verbose=False)

        # Mark hard-surface creases (>= sharp_angle_deg) and flat-adjacent edges sharp
        # so smooth cylinders/lathes/bevels never bleed normals across >= 35 deg corners.
        if sharp_angle_deg > 0.0 and len(mesh.edges) > 0:
            sharp_rad = math.radians(sharp_angle_deg)
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                bm.faces.ensure_lookup_table()
                sharp_indices = [
                    e.index
                    for e in bm.edges
                    if len(e.link_faces) == 2
                    and (
                        not e.link_faces[0].smooth
                        or not e.link_faces[1].smooth
                        or e.calc_face_angle(0.0) >= sharp_rad
                    )
                ]
            finally:
                bm.free()
            if sharp_indices:
                edge_sharp = np.zeros(len(mesh.edges), dtype=bool)
                edge_sharp[sharp_indices] = True
                mesh.edges.foreach_set("use_edge_sharp", edge_sharp)
                mesh.update()

        # Apply analytical custom normals ONLY to loops belonging to primitives that
        # explicitly registered them (e.g. add_multi_beveled_box), preserving exact
        # flat and angle-split corner normals everywhere else.
        if self._custom_normals and len(mesh.vertices) == n_verts:
            cur_loops = len(mesh.loops)
            corner_normals = np.empty(cur_loops * 3, dtype=np.float32)
            mesh.corner_normals.foreach_get("vector", corner_normals)
            corner_normals = corner_normals.reshape(-1, 3)

            cur_loop_verts = np.empty(cur_loops, dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", cur_loop_verts)

            has_custom = np.zeros(n_verts, dtype=bool)
            custom_v = np.zeros((n_verts, 3), dtype=np.float32)
            for start, vectors in self._custom_normals:
                end = start + len(vectors)
                has_custom[start:end] = True
                custom_v[start:end] = vectors

            mask = has_custom[cur_loop_verts]
            if np.any(mask):
                corner_normals[mask] = custom_v[cur_loop_verts[mask]]
                mesh.normals_split_custom_set(corner_normals)

        if materials:
            for mat in materials:
                mesh.materials.append(mat)
        return mesh

    def build_object(
        self,
        name: str,
        collection: bpy.types.Collection | None = None,
        parent: bpy.types.Object | None = None,
        materials: Sequence[bpy.types.Material] | None = None,
        viewport_color: tuple[float, float, float, float] | None = None,
    ) -> bpy.types.Object:
        mesh = self.build_mesh(f"{name}_Mesh", materials=materials)
        obj = bpy.data.objects.new(name, mesh)
        if viewport_color is not None:
            obj.color = viewport_color
        target_col = collection or bpy.context.scene.collection
        target_col.objects.link(obj)
        if parent is not None:
            obj.parent = parent
        return obj


def instantiate_mesh(
    mesh: bpy.types.Mesh,
    name: str,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_euler: Sequence[float] = (0.0, 0.0, 0.0),
    scale: Sequence[float] = (1.0, 1.0, 1.0),
    collection: bpy.types.Collection | None = None,
    parent: bpy.types.Object | None = None,
    viewport_color: tuple[float, float, float, float] | None = None,
) -> bpy.types.Object:
    """Create a lightweight object sharing an existing Mesh datablock (GPU instancing friendly)."""
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(rotation_euler, "XYZ")
    obj.scale = Vector(scale)
    if viewport_color is not None:
        obj.color = viewport_color
    target_col = collection or bpy.context.scene.collection
    target_col.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj
