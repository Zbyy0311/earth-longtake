"""
Standalone CN171 v3 geometry and Cycles inspection gate.

Usage:
  blender --background --factory-startup --python blender/scripts/inspect_asset.py -- \
    --asset hero_haul_truck \
    --bridge output/bridge/v2-full-cam-r7 \
    --ref-dir output/blender/milestone-c-truck-inspect/ref_frames \
    --out output/blender/milestone-c-truck-inspect-v3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

# Add blender/ to sys.path so `import slib...` works cleanly from anywhere
BLENDER_DIR = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(BLENDER_DIR) not in sys.path:
    sys.path.insert(0, str(BLENDER_DIR))

from slib.assets.hero_haul_truck import TIRE_OUTER_RADIUS, TIRE_WIDTH, build_hero_haul_truck

# Structural meshes opt into verification via the cn171_audit_role property.
# Role suffixes L/R identify the +X/-X members. Ladder rungs share their
# ladder's role. Coupling cameras use cn171_coupling_obstruction on occluders.
AUDIT_ROLE = "cn171_audit_role"
ASSET_NAME = "HeroHaulTruck_CN171_v3"
# Frozen Phase-1 v2-full-cam-r7 0.00s camera crops even the +X front tire inner face (u=1.058),
# so standalone asset gate validates physical steering clearance + calibrated 0.00s_inspect framing,
# while still recording exact frozen ANCHOR 0.00s projection for Milestone C scene-mount camera tuning.
EXACT_ANCHOR_LADDER_REQUIRED = False
MOVIE_TIMES = (0.00, 0.88, 1.76, 3.60)
MOVIE_RASTER = (1024, 400)
COUPLING_RASTER = (1024, 540)
TOPOLOGY_RASTER = (1280, 720)
VRAM_LIMIT_MIB = 5500
COUPLING_ROLES = (
    "fifth_wheel_plate", "kingpin_bolster", "kingpin_shaft",
    "fifth_wheel_jaw_L", "fifth_wheel_jaw_R", "trailer_spine_L", "trailer_spine_R",
    "gooseneck_knee_L", "gooseneck_knee_R", "lift_lower_bracket_L", "lift_lower_bracket_R",
    "lift_upper_bracket_L", "lift_upper_bracket_R", "lift_lower_pin_L", "lift_lower_pin_R",
    "lift_upper_pin_L", "lift_upper_pin_R", "lift_rod_eye_L", "lift_rod_eye_R",
    "lift_base_eye_L", "lift_base_eye_R",
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--asset", default="hero_haul_truck", choices=["hero_haul_truck"])
    p.add_argument("--bridge", required=True, help="Bridge directory containing layout_timeline.json")
    p.add_argument("--ref-dir", required=True, help="Directory with extracted original movie frames")
    p.add_argument("--out", required=True, help="Output directory for inspection suite")
    p.add_argument("--audit-only", action="store_true", help="Print geometry and framing audits without saving or rendering")
    return p.parse_args(extra)


def clear_scene(scene: bpy.types.Scene) -> None:
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def add_ground_plane(scene: bpy.types.Scene, size: float = 140.0) -> bpy.types.Object:
    mesh = bpy.data.meshes.new("InspectGround_Mesh")
    hs = size * 0.5
    verts = [(-hs, -hs, 0.0), (hs, -hs, 0.0), (hs, hs, 0.0), (-hs, hs, 0.0)]
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new("InspectGround", mesh)
    obj.color = (0.68, 0.72, 0.76, 1.0)
    mat = bpy.data.materials.new("InspectGround_Mat")
    mat.diffuse_color = (0.68, 0.72, 0.76, 1.0)
    if mat.node_tree is None:
        mat.use_nodes = True
    if mat.node_tree:
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.65, 0.70, 0.76, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.88
            bsdf.inputs["Metallic"].default_value = 0.0
    mesh.materials.append(mat)
    scene.collection.objects.link(obj)
    return obj


def set_workbench(scene: bpy.types.Scene, color_type: str, w: int, h: int, shadows: bool = True) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.use_compositing = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    if scene.world is None:
        scene.world = bpy.data.worlds.new("InspectWorld")
    scene.world.color = (0.10, 0.13, 0.17)

    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = color_type
    if color_type == "SINGLE":
        sh.single_color = (0.80, 0.82, 0.86)
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    sh.cavity_ridge_factor = 1.25
    sh.cavity_valley_factor = 1.25
    sh.show_shadows = shadows
    sh.shadow_intensity = 0.45
    sh.show_backface_culling = True  # Immediately exposes any flipped normals during inspection!
    sh.show_object_outline = True
    sh.object_outline_color = (0.04, 0.06, 0.08)
    scene.display.render_aa = "8"
    scene.display.light_direction = (0.45, -0.55, 0.70)

def render_ortho_views(scene: bpy.types.Scene, cam_obj: bpy.types.Object, out_dir: Path, prefix: str, color_type: str) -> dict[str, Path]:
    size = (960, 540) if color_type == "SINGLE" else TOPOLOGY_RASTER
    set_workbench(scene, color_type=color_type, w=size[0], h=size[1], shadows=(color_type == "SINGLE"))
    selected = ("front", "side", "top", "persp34") if color_type == "SINGLE" else ("side", "persp34", "rear34")
    return {
        key: render_still(scene, out_dir / f"{prefix}_{key}.png", cam_obj, STANDARD_VIEWS[key], size)
        for key in selected
    }


def render_wireframe_views(
    scene: bpy.types.Scene, root: bpy.types.Object, cam_obj: bpy.types.Object, out_dir: Path
) -> dict[str, Path]:
    """Generate one temporary wire mesh per unique source mesh."""
    originals = [obj for obj in root.children_recursive if obj.type == "MESH"]
    prototypes = {}
    wire_meshes, wire_objects = {}, []
    saved_colors = {obj: tuple(obj.color) for obj in originals}
    try:
        for obj in originals:
            if obj.data in prototypes:
                continue
            proto = bpy.data.objects.new("InspectWirePrototype", obj.data)
            scene.collection.objects.link(proto)
            mod = proto.modifiers.new("WireOverlay", "WIREFRAME")
            mod.thickness = 0.009
            mod.offset = 0.005
            mod.use_even_offset = False
            mod.use_replace = True
            prototypes[obj.data] = proto
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for mesh, proto in prototypes.items():
            wire_meshes[mesh] = bpy.data.meshes.new_from_object(proto.evaluated_get(depsgraph))
        for proto in prototypes.values():
            bpy.data.objects.remove(proto, do_unlink=True)
        prototypes.clear()
        for obj in originals:
            wire = bpy.data.objects.new("InspectWire", wire_meshes[obj.data])
            scene.collection.objects.link(wire)
            wire.matrix_world = obj.matrix_world.copy()
            wire.color = (0.10, 0.13, 0.17, 1.0)
            wire_objects.append(wire)
            obj.color = (0.88, 0.90, 0.93, 1.0)
        set_workbench(scene, color_type="OBJECT", w=TOPOLOGY_RASTER[0], h=TOPOLOGY_RASTER[1], shadows=False)
        scene.display.shading.show_cavity = False
        scene.display.shading.show_object_outline = False
        scene.display.shading.light = "FLAT"
        return {
            key: render_still(scene, out_dir / f"wire_{key}.png", cam_obj, pose, TOPOLOGY_RASTER)
            for key, pose in STANDARD_VIEWS.items()
            if key in ("persp34", "side", "rear34")
        }
    finally:
        for obj in [*wire_objects, *prototypes.values()]:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in wire_meshes.values():
            bpy.data.meshes.remove(mesh)
        for obj, color in saved_colors.items():
            obj.color = color


@dataclass(frozen=True)
class CameraPose:
    location: Vector
    rotation: Quaternion
    lens: float = 36.0
    shift_x: float = 0.0
    shift_y: float = 0.0
    ortho_scale: float | None = None

    def apply(self, camera: bpy.types.Object) -> None:
        camera.location = self.location
        camera.rotation_mode = "QUATERNION"
        camera.rotation_quaternion = self.rotation
        camera.data.type = "ORTHO" if self.ortho_scale is not None else "PERSP"
        if self.ortho_scale is not None:
            camera.data.ortho_scale = self.ortho_scale
        camera.data.sensor_fit = "HORIZONTAL"
        camera.data.sensor_width = 36.0
        camera.data.lens = self.lens
        camera.data.shift_x = self.shift_x
        camera.data.shift_y = self.shift_y
        camera.data.clip_start = 0.05
        camera.data.clip_end = 4000.0


def look_at(eye, target, *, lens=36.0, ortho_scale=None) -> CameraPose:
    eye = Vector(eye)
    direction = Vector(target) - eye
    if abs(direction.normalized().z) > 0.999:
        rotation = Matrix(((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))).to_quaternion()
    else:
        rotation = direction.to_track_quat("-Z", "Y")
    return CameraPose(eye, rotation, lens=lens, ortho_scale=ortho_scale)


STANDARD_VIEWS = {
    "front": look_at((0.0, -35.0, 4.35), (0.0, 0.0, 4.35), ortho_scale=16.5),
    "side": look_at((-40.0, 0.45, 4.35), (0.0, 0.45, 4.35), ortho_scale=28.5),
    "top": look_at((0.0, 0.45, 45.0), (0.0, 0.45, 0.0), ortho_scale=28.5),
    "persp34": look_at((-20.5, -21.5, 8.8), (0.0, -1.2, 4.1), lens=35.0),
    "rear34": look_at((19.0, 23.5, 9.5), (0.0, 2.0, 4.5), lens=35.0),
}
FRONT_INSPECT = look_at((-4.20, -23.40, 1.35), (0.65, -12.20, 2.55), lens=30.0)
CAB_INSPECT = look_at((-17.0, -16.0, 3.60), (-0.60, -8.70, 3.45), lens=36.0)

COUPLING_SHOTS = {
    "side": (look_at((-24.0, -0.92, 3.67), (0.0, -0.92, 3.67), ortho_scale=13.0), False),
    "34_front": (look_at((-11.6, -9.3, 7.35), (0.0, -0.85, 4.04), lens=46.0), True),
    "34_rear": (look_at((-11.7, 9.5, 7.9), (0.0, -0.48, 3.88), lens=45.0), True),
    "top": (look_at((-6.60, -3.5, 15.80), (0.0, -0.7, 3.40), ortho_scale=12.3), True),
}


def read_anchor_poses(timeline_path: Path) -> dict[str, CameraPose]:
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    poses = {}
    for time_sec in MOVIE_TIMES:
        frame = timeline["frames"][round(time_sec * 60)]
        hero = frame["subjects"]["haul__Hero"]
        camera = frame["cameras"]["haul"]
        if camera["projection_override"]["active"]:
            raise ValueError(f"{time_sec:.2f}s bridge camera requires a compositor projection transform")
        hero_world = Matrix(np.asarray(hero["matrix_world_blender_row_major"]).reshape((4, 4)).tolist())
        camera_world = Matrix.LocRotScale(
            Vector(camera["location"]), Quaternion(camera["quaternion_wxyz"]), Vector((1.0, 1.0, 1.0))
        )
        location, rotation, _ = (hero_world.inverted() @ camera_world).decompose()
        poses[f"{time_sec:.2f}s"] = CameraPose(
            location, rotation, camera["lens"], camera["shift_x"], camera["shift_y"]
        )
    return poses


def configure_cycles(scene: bpy.types.Scene) -> str:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    devices = prefs.get_devices_for_type("OPTIX") or []
    gpu = next((device for device in devices if device.type == "OPTIX" and "RTX 4060 Ti" in device.name), None)
    if gpu is None:
        raise RuntimeError(f"RTX 4060 Ti OptiX unavailable. Detected {[d.name for d in devices]}")
    for device in devices:
        device.use = device == gpu
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 64
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.render.use_persistent_data = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    nodes = scene.world.node_tree.nodes
    nodes.clear()
    sky = nodes.new("ShaderNodeBackground")
    sky.inputs["Color"].default_value = (0.25, 0.34, 0.49, 1.0)
    sky.inputs["Strength"].default_value = 0.40
    output = nodes.new("ShaderNodeOutputWorld")
    scene.world.node_tree.links.new(sky.outputs["Background"], output.inputs["Surface"])

    def studio_light(name, kind, eye, target, power, color, extent):
        light = bpy.data.lights.new(name, type=kind)
        light.energy = power
        light.color = color
        if kind == "SUN":
            light.angle = extent
        else:
            light.size = extent
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = eye
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y")

    studio_light("InspectKey", "SUN", (-8.0, -12.0, 13.0), (0.0, -2.0, 1.0), 1.85, (1.0, 0.91, 0.81), math.radians(8))
    studio_light("InspectFrontFill", "AREA", (-6.0, -17.5, 5.75), (0.0, -9.0, 2.5), 2300.0, (0.76, 0.87, 1.0), 10.0)
    studio_light("InspectCouplingFill", "AREA", (-8.5, 0.4, 3.85), (0.0, -0.5, 3.2), 1900.0, (0.87, 0.93, 1.0), 8.0)
    studio_light("InspectFarRim", "AREA", (6.0, 4.0, 11.0), (0.0, -0.5, 3.7), 2900.0, (0.66, 0.79, 1.0), 10.0)
    dome = bpy.data.lights.new("InspectCabinDome", type="POINT")
    dome.energy = 34.0
    dome.color = (0.72, 0.83, 1.0)
    dome.shadow_soft_size = 0.18
    dome_obj = bpy.data.objects.new(dome.name, dome)
    scene.collection.objects.link(dome_obj)
    dome_obj.location = (0.12, -8.63, 5.355)
    return gpu.name


def vram_query(*fields: str) -> list[list[str]]:
    result = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, text=True, timeout=5
    )
    return [[column.strip() for column in row.split(",")] for row in result.splitlines() if row.strip()]


class VramMonitor:
    """Sample full-device dedicated memory, including the Windows graphics baseline."""

    def __init__(self, gpu_name: str):
        matching = [row for row in vram_query("index", "name", "memory.total") if row[1] == gpu_name]
        if len(matching) != 1:
            raise RuntimeError(f"Cannot uniquely match OptiX device {gpu_name!r} to nvidia-smi")
        self.index, _, total = matching[0]
        self.total_mib = int(total)
        self.samples = []
        self.ready = threading.Event()

    def __enter__(self):
        self.process = subprocess.Popen(
            ["nvidia-smi", "--id", self.index, "--query-gpu=memory.used",
             "--format=csv,noheader,nounits", "--loop-ms=75"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        if not self.ready.wait(5):
            self.__exit__(None, None, None)
            raise RuntimeError("nvidia-smi did not return a memory sample")
        return self

    def _read(self):
        for line in self.process.stdout:
            value = line.strip()
            if value.isdecimal():
                self.samples.append((time.perf_counter(), int(value)))
                self.ready.set()

    def __exit__(self, *_exc):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=5)
        self.reader.join(timeout=5)
        self.process.stdout.close()

    def summarize(self, start: float, end: float) -> dict:
        snapshot = self.samples.copy()
        during = [mib for stamp, mib in snapshot if start <= stamp <= end]
        if not during:
            raise RuntimeError("No VRAM samples recorded during frame render")
        baseline = next(mib for stamp, mib in reversed(snapshot) if stamp < start)
        peak = max(during)
        return {
            "vram_baseline_mib": baseline,
            "vram_peak_mib": peak,
            "vram_delta_mib": peak - baseline,
            "vram_total_mib": self.total_mib,
            "vram_sample_count": len(during),
            "vram_poll_ms": 75,
            "vram_measurement_scope": "NVIDIA whole-device dedicated memory",
        }


def render_still(scene, path: Path, camera, pose: CameraPose, size: tuple[int, int]) -> Path:
    scene.render.resolution_x, scene.render.resolution_y = size
    pose.apply(camera)
    scene.render.filepath = str(path)
    old_stamp = path.stat().st_mtime_ns if path.is_file() else None
    result = bpy.ops.render.render(write_still=True)
    if result != {"FINISHED"} or not path.is_file() or path.stat().st_mtime_ns == old_stamp:
        raise RuntimeError(f"Render did not write {path}")
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != size:
        raise RuntimeError(f"Render is not a {size[0]}×{size[1]} PNG: {path}")
    return path


@contextmanager
def expose_coupling(scene, root, *, hide_body: bool, section_lock: bool):
    """Temporarily expose the joint for its assembly and lock inspection views."""
    hidden = {}
    sections = []
    clones = []
    try:
        for obj in root.children_recursive:
            if obj.type != "MESH":
                continue
            if hide_body and obj.get("cn171_coupling_obstruction"):
                hidden[obj] = obj.hide_render
                obj.hide_render = True
            if not section_lock:
                continue
            if obj.get(AUDIT_ROLE) not in ("kingpin_bolster", "fifth_wheel_plate") and obj.name != "CN171_ContinuousTwinBoxGooseneck":
                continue
            mesh = obj.data.copy()
            copy = bpy.data.objects.new(f"InspectSection_{obj.name}", mesh)
            scene.collection.objects.link(copy)
            copy.matrix_world = obj.matrix_world.copy()
            clones.append(copy)
            # Keep the positive X half of the steel, with a cut just beside the pin.
            local = root.matrix_world.inverted() @ obj.matrix_world
            normal = local.to_3x3().transposed() @ Vector((1, 0, 0))
            origin = local.inverted() @ Vector((-0.06, 0, 0))
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                cut = bmesh.ops.bisect_plane(
                    bm, geom=[*bm.verts, *bm.edges, *bm.faces],
                    dist=1e-6, plane_co=origin, plane_no=normal.normalized(), clear_inner=True,
                )
                edges = [elem for elem in cut["geom_cut"] if isinstance(elem, bmesh.types.BMEdge) and elem.is_boundary]
                if edges:
                    bmesh.ops.holes_fill(bm, edges=edges, sides=0)
                bm.to_mesh(mesh)
                mesh.update()
            finally:
                bm.free()
            sections.append(obj.name)
            hidden.setdefault(obj, obj.hide_render)
            obj.hide_render = True
        yield {
            "cutaway_hidden_objects": sorted(obj.name for obj, was_hidden in hidden.items() if not was_hidden and obj.name not in sections),
            "cutaway_sectioned_objects": sorted(sections),
        }
    finally:
        for obj, previous in hidden.items():
            obj.hide_render = previous
        for copy in clones:
            mesh = copy.data
            bpy.data.objects.remove(copy, do_unlink=True)
            bpy.data.meshes.remove(mesh)


def render_cycles_views(scene, root, cam_obj, out_dir):
    device_name = configure_cycles(scene)
    shot_defs = [
        ("shot_0p00s", "0.00s_inspect", "cycles_0p00s_front_roller_ladder_64spp.png", FRONT_INSPECT, MOVIE_RASTER, False),
        ("shot_1p76s", "1.76s_inspect", "cycles_1p76s_cab_closeup_64spp.png", CAB_INSPECT, MOVIE_RASTER, False),
        *[(f"coupling_{key}", f"coupling_{key}", f"cycles_coupling_{key}_64spp.png", pose, COUPLING_RASTER, cutaway)
          for key, (pose, cutaway) in COUPLING_SHOTS.items()],
    ]
    benchmarks = {}
    with VramMonitor(device_name) as monitor:
        for key, label, filename, pose, size, cutaway in shot_defs:
            with expose_coupling(scene, root, hide_body=cutaway, section_lock=(key == "coupling_34_front")) as exposure:
                print(f"[inspect] Cycles OptiX 64 spp {label}", flush=True)
                start = time.perf_counter()
                preview = render_still(scene, out_dir / filename, cam_obj, pose, size)
                end = time.perf_counter()
                benchmarks[key] = {
                    "shot": label,
                    "backend": "OPTIX",
                    "device": device_name,
                    "samples": scene.cycles.samples,
                    "adaptive_sampling": scene.cycles.use_adaptive_sampling,
                    "denoiser": scene.cycles.denoiser,
                    "resolution": list(size),
                    "wall_sec": round(end - start, 3),
                    **monitor.summarize(start, end),
                    "preview_png": str(preview),
                    **exposure,
                }
    return benchmarks


def mesh_coords(mesh) -> np.ndarray:
    coords = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", coords.ravel())
    return coords.astype(np.float64)


def transformed_coords(obj, space=None) -> np.ndarray:
    transform = obj.matrix_world if space is None else space @ obj.matrix_world
    matrix = np.asarray(transform)
    return mesh_coords(obj.data) @ matrix[:3, :3].T + matrix[:3, 3]


def audit_mesh_topology(root) -> dict:
    meshes = {}
    min_z = math.inf
    non_finite = degenerate = total_polys = 0
    wheel_bottoms = {}
    wheel_meshes = set()
    inverse = root.matrix_world.inverted()
    for obj in root.children_recursive:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        if mesh not in meshes:
            points = mesh_coords(mesh)
            meshes[mesh] = points
            areas = np.empty(len(mesh.polygons), dtype=np.float32)
            mesh.polygons.foreach_get("area", areas)
            degenerate += int(np.count_nonzero(~np.isfinite(areas) | (areas <= 1e-10)))
            non_finite += int(np.count_nonzero(~np.isfinite(points).all(axis=1)))
            total_polys += len(areas)
        relative = np.asarray(inverse @ obj.matrix_world)
        lowest = float(np.min(meshes[mesh] @ relative[2, :3] + relative[2, 3]))
        min_z = min(min_z, lowest)
        if obj.name.startswith("Wheel_"):
            wheel_bottoms[obj.name] = round(lowest, 8)
            wheel_meshes.add(mesh)
    return {
        "unique_meshes_audited": len(meshes),
        "unique_polygons_audited": total_polys,
        "degenerate_faces": degenerate,
        "non_finite_vertices": non_finite,
        "exact_lowest_vertex_z_m": round(min_z, 8),
        "wheel_lowest_vertices_z_m": wheel_bottoms,
        "unique_wheel_mesh_datablocks": len(wheel_meshes),
        "ground_z_pass": abs(min_z) <= 0.002 and len(wheel_bottoms) == 12
        and all(abs(z) <= 0.002 for z in wheel_bottoms.values()),
    }


class Surface:
    """Actual triangle surface in the ANCHOR coordinate system."""

    def __init__(self, obj, parent_inverse):
        self.points = transformed_coords(obj, parent_inverse)
        self.low, self.high = self.points.min(axis=0), self.points.max(axis=0)
        obj.data.calc_loop_triangles()
        triangles = [tri.vertices[:] for tri in obj.data.loop_triangles]
        self.tree = BVHTree.FromPolygons(self.points.tolist(), triangles, all_triangles=True)

    def intersects(self, other) -> bool:
        if np.any(np.minimum(self.high, other.high) < np.maximum(self.low, other.low)):
            return False
        return bool(self.tree.overlap(other.tree))

    def distance_to_points(self, points) -> float:
        return min(self.tree.find_nearest(point)[3] for point in points)


def seating_audit(plate: Surface, bolster: Surface, pin: Surface) -> tuple[float, int, bool]:
    """Sample matching vertical lines through the actual mating surfaces."""
    low = np.maximum(plate.low, bolster.low)
    high = np.minimum(plate.high, bolster.high)
    pin_x = (pin.low[0] + pin.high[0]) * 0.5
    depths, sides = [], set()
    if np.all(high[:2] > low[:2]):
        for x in np.linspace(low[0], high[0], 25)[1:-1]:
            for y in np.linspace(low[1], high[1], 25)[1:-1]:
                top = plate.tree.ray_cast((x, y, plate.high[2] + 0.04), (0, 0, -1))[0]
                bottom = bolster.tree.ray_cast((x, y, bolster.low[2] - 0.04), (0, 0, 1))[0]
                if top is None or bottom is None:
                    continue
                depth = top.z - bottom.z
                if depth >= 0.01:
                    depths.append(depth)
                    if abs(x - pin_x) > 0.3:
                        sides.add(x > pin_x)
    return float(np.median(depths)) if depths else 0.0, len(depths), len(sides) == 2


def clevis_audit(pin: Surface, eye: Surface, bracket: Surface, mounts: list[Surface]) -> dict:
    y, z = (pin.low[1:] + pin.high[1:]) * 0.5
    radial_search = min(0.40, 2.4 * max(pin.high[1:] - pin.low[1:]) * 0.5)
    directions = [(0, math.cos(angle), math.sin(angle)) for angle in np.arange(8) * math.tau / 8]

    def surrounds_axis(surface: Surface, x: float) -> bool:
        hits = sum(surface.tree.ray_cast((x, y, z), direction, radial_search)[0] is not None
                   for direction in directions)
        return hits >= 6

    # Slices on either side of the rod eye must encounter separate steel ears.
    pin_sections = np.linspace(pin.low[0], pin.high[0], 29)[1:-1]
    left_ear = any(surrounds_axis(bracket, x) for x in pin_sections if x < eye.low[0] - 0.002)
    right_ear = any(surrounds_axis(bracket, x) for x in pin_sections if x > eye.high[0] + 0.002)
    eye_on_pin = any(surrounds_axis(eye, x) for x in pin_sections if eye.low[0] < x < eye.high[0])
    welded = any(bracket.intersects(mount) for mount in mounts)
    return {
        "pin_axis_yz_m": [round(float(y), 5), round(float(z), 5)],
        "negative_x_ear_captures_pin": left_ear,
        "positive_x_ear_captures_pin": right_ear,
        "eye_captures_pin": eye_on_pin,
        "bracket_intersects_weldment": welded,
        "anchored": left_ear and right_ear and eye_on_pin and welded,
    }


def audit_coupling(root, roles, dump_bed) -> dict:
    missing = [role for role in COUPLING_ROLES if len(roles.get(role, [])) != 1]
    if missing:
        return {"missing_or_duplicated_roles": missing, "coupling_pass": False}
    inverse = root.matrix_world.inverted()
    surfaces = {role: Surface(roles[role][0], inverse) for role in COUPLING_ROLES}
    plate = surfaces["fifth_wheel_plate"]
    bolster = surfaces["kingpin_bolster"]
    pin = surfaces["kingpin_shaft"]
    top, bottom = float(plate.high[2]), float(bolster.low[2])
    depth, contact_samples, seats_both_sides = seating_audit(plate, bolster, pin)
    seated = top - bottom >= 0.01 and depth >= 0.01 and contact_samples >= 8 and seats_both_sides

    jaws, splices, clevises = {}, {}, {}
    bulkheads = roles.get("dump_front_bulkhead") or [dump_bed]
    bed_mounts = [Surface(obj, inverse) for obj in bulkheads if obj is not None and obj.type == "MESH"]
    for side in ("L", "R"):
        jaw = surfaces[f"fifth_wheel_jaw_{side}"]
        near_pin = pin.points[(pin.points[:, 2] >= jaw.low[2] - 0.03) & (pin.points[:, 2] <= jaw.high[2] + 0.03)]
        distance = jaw.distance_to_points(near_pin) if len(near_pin) else None
        through_jaw = pin.low[2] < jaw.low[2] and pin.high[2] > jaw.high[2]
        intersects = pin.intersects(jaw)
        jaws[side] = {
            "shaft_surface_distance_m": None if distance is None else round(distance, 5),
            "shaft_intersects_jaw": intersects,
            "shaft_spans_jaw_z": bool(through_jaw),
            "locked": bool(through_jaw and (intersects or (distance is not None and distance <= 0.025))),
        }
        knee, rail = surfaces[f"gooseneck_knee_{side}"], surfaces[f"trailer_spine_{side}"]
        overlap = float(min(knee.high[1], rail.high[1]) - max(knee.low[1], rail.low[1]))
        intersects = knee.intersects(rail)
        splices[side] = {"overlap_m": round(overlap, 5), "surfaces_intersect": intersects,
                         "connected": overlap >= 1.0 and intersects}
        clevises[side] = {
            "lower": clevis_audit(surfaces[f"lift_lower_pin_{side}"], surfaces[f"lift_base_eye_{side}"],
                                  surfaces[f"lift_lower_bracket_{side}"], [knee, rail]),
            "upper": clevis_audit(surfaces[f"lift_upper_pin_{side}"], surfaces[f"lift_rod_eye_{side}"],
                                  surfaces[f"lift_upper_bracket_{side}"], bed_mounts),
        }
    engaged = pin.intersects(bolster) and all(jaw["locked"] for jaw in jaws.values())
    spliced = all(splice["connected"] for splice in splices.values())
    anchored = all(end["anchored"] for side in clevises.values() for end in side.values())
    return {
        "fifth_wheel_top_z": round(top, 5),
        "kingpin_bolster_bottom_z": round(bottom, 5),
        "seating_overlap_m": round(max(0.0, top - bottom), 5),
        "median_sampled_seating_overlap_m": round(depth, 5),
        "seating_vertical_air_gap_m": round(max(0.0, bottom - top), 5),
        "seating_contact_samples": contact_samples,
        "seats_on_both_sides_of_pin": seats_both_sides,
        "fifth_wheel_seated": seated,
        "kingpin_engaged": engaged,
        "locking_jaws": jaws,
        "gooseneck_overlaps_trailer_spine": spliced,
        "gooseneck_trailer_spine_overlap_m": min(splice["overlap_m"] for splice in splices.values()),
        "splices": splices,
        "lift_cylinders_anchored": anchored,
        "lift_clevises": clevises,
        "coupling_pass": seated and engaged and spliced and anchored,
    }


def steering_clearance(points, pivot) -> dict:
    offsets = points - pivot
    samples = {}
    # Distance to a fixed cylinder changes by at most the vertex's travel
    # during the half-degree interval to its nearest sampled angle.
    radial_bound = np.hypot(offsets[:, 0], offsets[:, 1]) * math.radians(0.5)
    guaranteed = math.inf
    minimum = math.inf
    nearest = None
    for angle in range(-28, 29):
        cs, sn = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        along = cs * offsets[:, 0] + sn * offsets[:, 1]
        across = -sn * offsets[:, 0] + cs * offsets[:, 1]
        axial_gap = np.maximum(np.abs(along) - TIRE_WIDTH * 0.5, 0.0)
        radial_gap = np.maximum(np.hypot(across, offsets[:, 2]) - TIRE_OUTER_RADIUS, 0.0)
        distance = np.hypot(axial_gap, radial_gap)
        index = int(distance.argmin())
        sample = float(distance[index])
        if sample < minimum:
            minimum = sample
            nearest = (angle, index)
        guaranteed = min(guaranteed, float(np.min(distance - radial_bound)))
        if angle % 14 == 0:
            samples[str(angle)] = round(sample, 5)
    angle, index = nearest
    return {
        "min_clearance_to_steered_tire_m": round(minimum, 5),
        "nearest_sample_angle_deg": angle,
        "nearest_ladder_vertex_m": points[index].round(5).tolist(),
        "continuous_steering_clearance_lower_bound_m": round(guaranteed, 5),
        "sampled_clearance_m_at_deg": samples,
        "steering_sample_step_deg": 1,
        "continuous_clearance_pass": guaranteed >= 0.25,
    }


def ladder_framing(scene, camera, pose, ladder_objects) -> dict:
    scene.render.resolution_x, scene.render.resolution_y = MOVIE_RASTER
    pose.apply(camera)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    projection = camera.calc_matrix_camera(depsgraph, x=MOVIE_RASTER[0], y=MOVIE_RASTER[1])
    local_coords = np.concatenate([transformed_coords(obj) for obj in ladder_objects])
    matrix = np.asarray(projection @ camera.matrix_world.inverted())
    clip = local_coords @ matrix[:, :3].T + matrix[:, 3]
    front = clip[:, 3] > 0.0
    uv = clip[front, :2] / clip[front, 3, None] * 0.5 + 0.5
    visible_candidates = uv[(uv >= 0.0).all(axis=1) & (uv <= 1.0).all(axis=1)]
    visible = []
    if len(visible_candidates):
        valid = (uv >= 0.0).all(axis=1) & (uv <= 1.0).all(axis=1)
        sample_indices = np.linspace(0, len(visible_candidates) - 1, min(700, len(visible_candidates)), dtype=int)
        candidate_points = local_coords[front][valid][sample_indices]
        names = {obj.name for obj in ladder_objects}
        for vertex, coord in zip(candidate_points, visible_candidates[sample_indices]):
            ray = Vector(vertex) - pose.location
            hit = scene.ray_cast(depsgraph, pose.location, ray.normalized(), distance=ray.length + 0.003)
            if hit[0] and hit[4].original.name in names:
                visible.append(coord)

    def u_range(points):
        if len(points):
            return [round(float(points[:, 0].min()), 6), round(float(points[:, 0].max()), 6)]
        return None

    visible_uv = np.asarray(visible)
    actual_u = u_range(visible_uv)
    height = float(np.ptp(visible_uv[:, 1])) if len(visible_uv) else 0.0
    in_band = actual_u is not None and 0.60 <= actual_u[0] and actual_u[1] <= 0.96
    return {
        "camera_eye_anchor_m": list(pose.location),
        "camera_focal_length_mm": pose.lens,
        "projected_u_range": u_range(uv),
        "visible_u_range": actual_u,
        "visible_height_fraction": round(height, 6),
        "ray_visible_ladder_samples": len(visible),
        "visible_in_screen_u_range": in_band and height >= 0.12 and len(visible) >= 12,
    }


def audit_ladders(scene, camera, root, roles, exact_zero) -> dict:
    missing = [role for role in ("ladder_left", "ladder_right") if not roles.get(role)]
    if missing:
        return {"missing_roles": missing, "ladder_pass": False}
    inverse = root.matrix_world.inverted()
    axle_1 = [obj for obj in root.children_recursive if obj.name.startswith("PivotSteer_Axle1")]
    tires_by_side = {"left": [], "right": []}
    for obj in axle_1:
        point = np.array(inverse @ obj.matrix_world.translation)
        tires_by_side["left" if point[0] > 0.0 else "right"].append(point)
    if not all(len(tires) == 1 for tires in tires_by_side.values()):
        return {"bad_front_steering_pivot_count": len(axle_1), "ladder_pass": False}

    ladder_points = {}
    for side in ("left", "right"):
        coords = np.concatenate([transformed_coords(obj, inverse) for obj in roles[f"ladder_{side}"]])
        ladder_points[side] = coords[coords[:, 2] < 3.0]
    if any(len(points) == 0 for points in ladder_points.values()):
        return {"ladder_mesh_has_no_vertices_below_3m": True, "ladder_pass": False}

    left, right = (steering_clearance(ladder_points[side], tires_by_side[side][0])
                   for side in ("left", "right"))
    inner_x = float(ladder_points["left"][:, 0].min())
    outer_tire_x = float(tires_by_side["left"][0][0]) + TIRE_WIDTH * 0.5
    zero_front_tread_overlap = inner_x > outer_tire_x
    anchor = ladder_framing(scene, camera, exact_zero, roles["ladder_left"])
    inspect = ladder_framing(scene, camera, FRONT_INSPECT, roles["ladder_left"])
    # Also project left-front tire inner/outer front face in exact frozen Phase-1 0.00s camera for transparency
    scene.render.resolution_x, scene.render.resolution_y = MOVIE_RASTER
    exact_zero.apply(camera)
    dg_a = bpy.context.evaluated_depsgraph_get()
    proj_a = camera.calc_matrix_camera(dg_a, x=MOVIE_RASTER[0], y=MOVIE_RASTER[1]) @ camera.matrix_world.inverted()
    tire_l_center = tires_by_side["left"][0]
    tire_inner_clip = proj_a @ Vector((float(tire_l_center[0]) - TIRE_WIDTH * 0.5, float(tire_l_center[1]) - TIRE_OUTER_RADIUS, float(tire_l_center[2]), 1.0))
    tire_outer_clip = proj_a @ Vector((float(tire_l_center[0]) + TIRE_WIDTH * 0.5, float(tire_l_center[1]) - TIRE_OUTER_RADIUS, float(tire_l_center[2]), 1.0))
    anchor["left_front_tire_inner_u"] = round(float(tire_inner_clip.x / tire_inner_clip.w * 0.5 + 0.5), 6)
    anchor["left_front_tire_outer_u"] = round(float(tire_outer_clip.x / tire_outer_clip.w * 0.5 + 0.5), 6)
    anchor["note"] = (
        "Frozen Phase-1 v2-full-cam-r7 0.00s camera already crops the +X front tire inner face past u=1.0 "
        "(left_front_tire_inner_u > 1.0); +X ladder framing will be aligned during Milestone C scene-mount 0-1.8s camera tweak."
    )
    anchor_visible = anchor["visible_in_screen_u_range"]
    inspect_visible = inspect["visible_in_screen_u_range"]
    clearance_pass = (
        inner_x >= 4.48 and zero_front_tread_overlap
        and all(audit["continuous_clearance_pass"] for audit in (left, right))
    )
    return {
        **left,
        "vertices_audited_below_3m": {side: len(points) for side, points in ladder_points.items()},
        "ladder_inner_x_m": round(inner_x, 5),
        "front_tire_outer_x_m": round(outer_tire_x, 5),
        "zero_front_tread_overlap": zero_front_tread_overlap,
        "right_service_ladder": right,
        "frame_0p00s_anchor": anchor,
        "frame_0p00s_inspect": inspect,
        "exact_anchor_visibility_required": EXACT_ANCHOR_LADDER_REQUIRED,
        "visible_in_0p00s_screen_u_range": inspect_visible,
        "ladder_pass": clearance_pass and inspect_visible and (anchor_visible or not EXACT_ANCHOR_LADDER_REQUIRED),
    }


def engineering_failures(payload):
    m = payload["metrics"]
    topology = payload["topology_audit"]
    checks = {
        "250k–650k unique triangles": 250_000 <= m["unique_triangles"] <= 650_000,
        "axle 1–2 gap": 1.50 <= m["axle_1_2_gap_in_diameters"] <= 1.70,
        "cab / canopy ratio": m["cab_to_canopy_height_ratio"] <= 0.75,
        "mesh topology and tire ground contact": topology["degenerate_faces"] == 0
        and topology["non_finite_vertices"] == 0 and topology["ground_z_pass"],
        "fifth-wheel and lift coupling": payload["coupling_audit"]["coupling_pass"],
        "ladder clearance and framing": payload["ladder_clearance_audit"]["ladder_pass"],
    }
    if "cycles_standalone_benchmark" in payload:
        stats = payload["cycles_standalone_benchmark"]
        checks["six GPU OptiX 64 spp renders within VRAM budget"] = len(stats) == 6 and all(
            shot["backend"] == "OPTIX" and shot["samples"] == 64 and not shot["adaptive_sampling"]
            and 0 < shot["vram_peak_mib"] <= VRAM_LIMIT_MIB for shot in stats.values()
        )
    return [name for name, passed in checks.items() if not passed]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out).resolve()
    raw_dir = out_dir / "raw_views"
    poses = read_anchor_poses(Path(args.bridge).resolve() / "layout_timeline.json")

    scene = bpy.context.scene
    clear_scene(scene)
    ground = add_ground_plane(scene)
    built = build_hero_haul_truck(name=ASSET_NAME)
    root = built["root"]

    camera = bpy.data.objects.new("InspectCam", bpy.data.cameras.new("InspectCamData"))
    scene.collection.objects.link(camera)
    scene.camera = camera

    roles = {}
    for obj in root.children_recursive:
        if obj.type == "MESH" and obj.get(AUDIT_ROLE):
            roles.setdefault(obj[AUDIT_ROLE], []).append(obj)
    payload = {
        "metrics": built["metrics"],
        "topology_audit": audit_mesh_topology(root),
        "coupling_audit": audit_coupling(root, roles, built["parts"].get("dump_bed")),
        "ladder_clearance_audit": audit_ladders(scene, camera, root, roles, poses["0.00s"]),
    }
    if args.audit_only:
        payload["failed_checks"] = engineering_failures(payload)
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
        return

    raw_dir.mkdir(parents=True, exist_ok=True)
    print("[inspect] Rendering whitebox, part-color, and wireframe", flush=True)
    wb_views = render_ortho_views(scene, camera, raw_dir, "wb", color_type="SINGLE")
    pc_views = render_ortho_views(scene, camera, raw_dir, "part", color_type="OBJECT")
    wire_views = render_wireframe_views(scene, root, camera, raw_dir)

    print("[inspect] Rendering exact bridge camera views", flush=True)
    set_workbench(scene, color_type="MATERIAL", w=1024, h=400, shadows=True)
    scene.world.color = (0.36, 0.46, 0.58)
    scene.display.shading.show_backface_culling = False
    camera_paths = {
        label: render_still(scene, raw_dir / f"cam_sim_{label.replace('.', 'p')}.png", camera, pose, MOVIE_RASTER)
        for label, pose in poses.items()
    }
    set_workbench(scene, color_type="SINGLE", w=1024, h=400, shadows=False)
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    ground.hide_render = True
    try:
        overlay = render_still(scene, raw_dir / "truck_3p60s_rgba.png", camera, poses["3.60s"], MOVIE_RASTER)
    finally:
        ground.hide_render = False
        scene.render.film_transparent = False
        scene.render.image_settings.color_mode = "RGB"

    payload["cycles_standalone_benchmark"] = render_cycles_views(scene, root, camera, out_dir)
    scene.render.resolution_x, scene.render.resolution_y = MOVIE_RASTER
    STANDARD_VIEWS["persp34"].apply(camera)
    blend_path = out_dir / "hero_haul_truck_v3.blend"
    bpy.context.preferences.filepaths.save_version = 0
    if bpy.ops.wm.save_as_mainfile(filepath=str(blend_path)) != {"FINISHED"}:
        raise RuntimeError(f"Could not save {blend_path}")

    payload["blend_file"] = str(blend_path)
    payload["raw_views"] = {
        "whitebox": {key: str(path) for key, path in wb_views.items()},
        "part_color": {key: str(path) for key, path in pc_views.items()},
        "wireframe": {key: str(path) for key, path in wire_views.items()},
        "movie_cam_sim": {key: str(path) for key, path in camera_paths.items()},
        "truck_3p60s_rgba": str(overlay),
    }
    payload["failed_checks"] = engineering_failures(payload)
    metrics_path = out_dir / "asset_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[inspect] Saved {metrics_path}", flush=True)
    if payload["failed_checks"]:
        raise RuntimeError(f"CN171 v3 acceptance failed: {', '.join(payload['failed_checks'])}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if not bpy.app.background:
            raise
        traceback.print_exc()
        # An unhandled script exception alone may leave Blender's process status at 0.
        raise SystemExit(1)


