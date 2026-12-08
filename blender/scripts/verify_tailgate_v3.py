"""Verify CN171 v3 heavy armored rear tailgate geometry, clearances, and render Rear 3/4 + Top-Down QA sheet."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
for folder in (SCRIPTS, SCRIPTS.parent):
    sys.path.insert(0, str(folder))

from slib.assets.hero_haul_truck import MAT_ORE_LOAD, build_hero_haul_truck

OUT_DIR = REPO / "output" / "blender" / "milestone-c-stage1-layout-v3"


def reset_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "CN171_v3_Tailgate_QA"
    return scene


def setup_studio_cycles(scene: bpy.types.Scene) -> None:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type in ("OPTIX", "CUDA")
    scene.cycles.device = "GPU"
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    world = bpy.data.worlds.new("TailgateQAWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.14, 0.17, 0.21, 1.0)
        bg.inputs[1].default_value = 0.85

    # Ground plane at Z = 0
    bpy.ops.mesh.primitive_plane_add(size=120.0, location=(0.0, 2.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "QA_Ground"
    gmat = bpy.data.materials.new("QA_GroundMat")
    gmat.use_nodes = True
    bsdf = gmat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.20, 0.22, 0.25, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.78
    ground.data.materials.append(gmat)

    # Key, rim, and rear fill area lights to highlight tailgate bevels, hinges, latches & ribs
    light_specs = [
        ("KeyLight", (14.0, 24.0, 16.0), (0.0, 12.0, 6.2), 14000.0, 8.0, (1.0, 0.96, 0.90)),
        ("FillLight", (-16.0, 18.0, 11.0), (0.0, 12.0, 6.2), 7500.0, 10.0, (0.76, 0.86, 1.0)),
        ("TopLight", (0.0, 8.0, 26.0), (0.0, 7.0, 6.0), 11000.0, 14.0, (0.94, 0.96, 1.0)),
    ]
    for name, loc, target, energy, size, color in light_specs:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        scene.collection.objects.link(lobj)
        lobj.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def point_camera(cam_obj: bpy.types.Object, loc, target, lens_mm: float) -> None:
    cam_obj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.lens = lens_mm
    cam_obj.data.clip_start = 0.1
    cam_obj.data.clip_end = 500.0


def run_geometry_audits(built: dict) -> dict:
    root = built["root"]
    parts = built["parts"]
    bed = parts["dump_bed"]
    rear_ladder = parts["ladder_rear"]

    # 1. Degenerate faces & sharp edges across all unique meshes
    unique_meshes = {o.data for o in root.children_recursive if o.type == "MESH" and o.data}
    degen_faces = 0
    total_edges = 0
    sharp_edges = 0
    for mesh in unique_meshes:
        for p in mesh.polygons:
            if p.area <= 1e-10:
                degen_faces += 1
        total_edges += len(mesh.edges)
        attr = mesh.attributes.get("sharp_edge")
        if attr is not None:
            vals = np.empty(len(mesh.edges), dtype=np.bool_)
            attr.data.foreach_get("value", vals)
            sharp_edges += int(vals.sum())

    # 2. Ore load max Y vs tailgate inner wall Y = +12.78 m
    bed_mesh = bed.data
    ore_v_indices = set()
    for p in bed_mesh.polygons:
        if p.material_index == MAT_ORE_LOAD:
            ore_v_indices.update(p.vertices)
    ore_ys = [bed_mesh.vertices[vi].co.y for vi in ore_v_indices]
    max_ore_y = max(ore_ys) if ore_ys else -math.inf
    tailgate_inner_y = 12.78
    ore_clearance_m = tailgate_inner_y - max_ore_y

    # 3. Rear ladder rung clearance vs tailgate armor face & adjacent vertical ribs
    # Ladder sits in bay between X = -1.82 (half-width 0.14 -> -1.68) and X = -0.38 (half-width 0.14 -> -0.52)
    rear_rungs = [o for o in parts["ladder_rungs"] if o.name.startswith("LadderRear_")]
    rung_min_y = math.inf
    rung_min_x = math.inf
    rung_max_x = -math.inf
    for r in rear_rungs:
        for v in r.data.vertices:
            wp = r.matrix_world @ v.co
            rung_min_y = min(rung_min_y, float(wp.y))
            rung_min_x = min(rung_min_x, float(wp.x))
            rung_max_x = max(rung_max_x, float(wp.x))
    # Tailgate armor outer face in the bay X in [-1.45, -0.75] is at Y = 13.30 (armor panel inlay)
    # Horizontal mid beam at Z = 6.46 reaches Y = 13.40; rungs sit at Y = 13.576 - 0.057 = 13.519
    ladder_y_clearance_m = rung_min_y - 13.40
    rib_left_clearance_m = rung_min_x - (-1.68)
    rib_right_clearance_m = (-0.52) - rung_max_x

    # 4. Zero light-leak gap raycast test from Y = +15.0 straight forward (-Y) across entire rear cavity
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bed_tree = BVHTree.FromObject(bed, depsgraph)
    rays_total = 0
    rays_sealed = 0
    leaks = []
    for z in np.linspace(5.58, 7.90, 20):
        # Inner cavity half-width at z (at Y=13.15: wb_i=2.728 at z=5.51, wm_i=3.74 at z=6.54, wt_i=3.88 at z=7.98)
        if z <= 6.54:
            u = (z - 5.51) / (6.54 - 5.51)
            hw = (2.728 + u * (3.74 - 2.728)) - 0.08
        else:
            u = (z - 6.54) / (7.98 - 6.54)
            hw = (3.74 + u * (3.88 - 3.74)) - 0.08
        for x in np.linspace(-hw, +hw, 25):
            rays_total += 1
            hit, _, _, dist = bed_tree.ray_cast(Vector((float(x), 15.0, float(z))), Vector((0.0, -1.0, 0.0)), 4.0)
            # Hit must occur on the tailgate (Y >= 12.70, i.e., dist <= 2.30 m)
            if hit is not None and hit.y >= 12.70:
                rays_sealed += 1
            else:
                leaks.append([round(float(x), 3), round(float(z), 3), None if hit is None else round(float(hit.y), 3)])

    # 5. Ladder-to-bed BVH overlap check on rungs only (mounting brackets intentionally weld to tailgate)
    rung_overlap_count = 0
    for r in rear_rungs:
        r_tree = BVHTree.FromObject(r, depsgraph)
        if r_tree.overlap(bed_tree):
            rung_overlap_count += 1

    m = built["metrics"]
    result = {
        "metrics": m,
        "degenerate_faces": degen_faces,
        "total_edges": total_edges,
        "sharp_edges": sharp_edges,
        "max_ore_y_m": round(float(max_ore_y), 4),
        "tailgate_inner_y_m": tailgate_inner_y,
        "ore_to_tailgate_clearance_m": round(float(ore_clearance_m), 4),
        "rear_ladder_rung_min_y_m": round(float(rung_min_y), 4),
        "rear_ladder_to_tailgate_y_clearance_m": round(float(ladder_y_clearance_m), 4),
        "rear_ladder_to_left_rib_x_clearance_m": round(float(rib_left_clearance_m), 4),
        "rear_ladder_to_right_rib_x_clearance_m": round(float(rib_right_clearance_m), 4),
        "rear_ladder_rung_bvh_overlaps": rung_overlap_count,
        "light_leak_rays_total": rays_total,
        "light_leak_rays_sealed": rays_sealed,
        "light_leak_count": len(leaks),
        "sample_leaks": leaks[:8],
        "hard_metrics_pass": bool(
            m["unique_mesh_datablocks"] == 44
            and abs(m["ground_contact_z_m"]) <= 1e-4
            and abs(m["axle_1_2_gap_in_diameters"] - 1.594) <= 0.005
            and abs(m["cab_to_canopy_height_ratio"] - 0.7162) <= 0.002
            and degen_faces == 0
            and ore_clearance_m >= 0.20
            and ladder_y_clearance_m >= 0.08
            and rib_left_clearance_m >= 0.15
            and rib_right_clearance_m >= 0.15
            and rung_overlap_count == 0
            and len(leaks) == 0
        ),
    }
    return result


def compose_sheet(img_a: Path, img_b: Path, out_path: Path, audit: dict) -> None:
    m = audit["metrics"]
    title = (
        f"HERO CN171 V3 ARMORED TAILGATE QA (CYCLES 64 SPP) | "
        f"44 Datablocks | {m['unique_triangles']:,} Unique Tris | "
        f"Light-Leak: {audit['light_leak_count']}/{audit['light_leak_rays_total']} | "
        f"Ore Clear: {audit['ore_to_tailgate_clearance_m']:.3f}m | "
        f"Ladder Clear: {audit['rear_ladder_to_tailgate_y_clearance_m']:.3f}m | "
        f"Z_min: {m['ground_contact_z_m']:.5f}m"
    )
    font = r"C\:/Windows/Fonts/arialbd.ttf"
    def esc(s: str) -> str:
        for c in ("\\", "'", ":", ",", "%", "[", "]"):
            s = s.replace(c, "\\" + c)
        return f"'{s}'"
    fg = (
        f"[0:v]pad=1280:836:0:36:color=0x16202c,"
        f"drawtext=fontfile='{font}':text={esc('REAR 3/4 CLOSEUP | ARMORED TAILGATE, HINGES, LATCH HOOKS & EXTERIOR LADDER')}:x=16:y=9:fontsize=18:fontcolor=0xe8f3ff[a];"
        f"[1:v]pad=1280:836:0:36:color=0x16202c,"
        f"drawtext=fontfile='{font}':text={esc('TOP-DOWN / REAR-3/4 OVERVIEW | FULL TROUGH SEAL & ORE CLEARANCE')}:x=16:y=9:fontsize=18:fontcolor=0xe8f3ff[b];"
        f"[a][b]hstack=inputs=2[row];"
        f"[row]pad=2560:892:0:56:color=0x0d131b,"
        f"drawtext=fontfile='{font}':text={esc(title)}:x=20:y=16:fontsize=20:fontcolor=0x78e6df[out]"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(img_a), "-i", str(img_b),
         "-filter_complex", fg, "-map", "[out]", "-frames:v", "1", str(out_path)],
        check=True,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scene = reset_scene()
    built = build_hero_haul_truck(name="HeroHaulTruck_CN171_v3", collection=scene.collection)
    audit = run_geometry_audits(built)
    (OUT_DIR / "tailgate_qa_metrics_v3.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "sample_leaks"}, indent=2), flush=True)
    if not audit["hard_metrics_pass"]:
        raise SystemExit("Tailgate hard geometry audit FAILED! Check tailgate_qa_metrics_v3.json")

    setup_studio_cycles(scene)
    cam_data = bpy.data.cameras.new("QACam")
    cam_obj = bpy.data.objects.new("QACam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    t0 = time.perf_counter()
    # View 1: Rear 3/4 closeup highlighting tailgate closure, ribs, top hinges, bottom hooks, rear ladder & reflectors
    rear34 = OUT_DIR / "_tmp_tailgate_rear34.png"
    point_camera(cam_obj, loc=(-11.5, 22.8, 7.8), target=(0.2, 12.2, 6.2), lens_mm=50.0)
    scene.render.filepath = str(rear34)
    bpy.ops.render.render(write_still=True)

    # View 2: High rear-biased top-down view showing full closed dump trough, ore load clearance & top hinges
    topdown = OUT_DIR / "_tmp_tailgate_top.png"
    point_camera(cam_obj, loc=(-10.5, 20.5, 22.5), target=(0.0, 5.5, 5.8), lens_mm=42.0)
    scene.render.filepath = str(topdown)
    bpy.ops.render.render(write_still=True)

    out_sheet = OUT_DIR / "tailgate_rear34_top_verify_v3.png"
    compose_sheet(rear34, topdown, out_sheet, audit)
    rear34.unlink(missing_ok=True)
    topdown.unlink(missing_ok=True)
    print(f"[tailgate-qa] Rendered & composed {out_sheet} in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
