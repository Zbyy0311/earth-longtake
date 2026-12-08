"""
Step 1 verification: re-audit HeroHaulTruck_CN171_v3 after >=35 deg hard-surface
sharp-edge normal splitting (zero geometric/topological regression) and render
0.00s & 1.76s Cycles OptiX 64 spp close-ups to verify dark blotches are gone.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bpy

SCRIPTS_DIR = Path(__file__).resolve().parent
BLENDER_DIR = SCRIPTS_DIR.parent
sys.dont_write_bytecode = True
for p in (str(BLENDER_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import inspect_asset as ia
from slib.assets.hero_haul_truck import build_hero_haul_truck


def main() -> None:
    repo = BLENDER_DIR.parent
    bridge_dir = repo / "output" / "bridge" / "v2-full-cam-r7"
    out_dir = repo / "output" / "blender" / "milestone-c-stage1-layout"
    out_dir.mkdir(parents=True, exist_ok=True)

    poses = ia.read_anchor_poses(bridge_dir / "layout_timeline.json")

    scene = bpy.context.scene
    ia.clear_scene(scene)
    ia.add_ground_plane(scene)
    t0 = time.perf_counter()
    built = build_hero_haul_truck(name=ia.ASSET_NAME)
    build_sec = round(time.perf_counter() - t0, 3)
    root = built["root"]

    camera = bpy.data.objects.new("InspectCam", bpy.data.cameras.new("InspectCamData"))
    scene.collection.objects.link(camera)
    scene.camera = camera

    roles: dict[str, list[bpy.types.Object]] = {}
    sharp_edge_total = 0
    total_edges = 0
    seen_meshes = set()
    for obj in root.children_recursive:
        if obj.type != "MESH":
            continue
        if obj.get(ia.AUDIT_ROLE):
            roles.setdefault(obj[ia.AUDIT_ROLE], []).append(obj)
        if obj.data not in seen_meshes:
            seen_meshes.add(obj.data)
            m = obj.data
            total_edges += len(m.edges)
            sharp_edge_total += sum(1 for e in m.edges if e.use_edge_sharp)

    topology = ia.audit_mesh_topology(root)
    coupling = ia.audit_coupling(root, roles, built["parts"].get("dump_bed"))
    ladder = ia.audit_ladders(scene, camera, root, roles, poses["0.00s"])

    # Render Cycles OptiX 64 spp close-ups for 0.00s and 1.76s
    device_name = ia.configure_cycles(scene)
    shots = [
        ("shot_0p00s", "0.00s_normals_fixed", "cycles_0p00s_normals_fixed_64spp.png", ia.FRONT_INSPECT),
        ("shot_1p76s", "1.76s_normals_fixed", "cycles_1p76s_normals_fixed_64spp.png", ia.CAB_INSPECT),
    ]
    cycles_stats = {}
    with ia.VramMonitor(device_name) as monitor:
        for key, label, fname, pose in shots:
            print(f"[normals] Rendering Cycles OptiX 64 spp {label} -> {fname}", flush=True)
            s = time.perf_counter()
            out_png = ia.render_still(scene, out_dir / fname, camera, pose, ia.MOVIE_RASTER)
            e = time.perf_counter()
            cycles_stats[key] = {
                "shot": label,
                "backend": "OPTIX",
                "device": device_name,
                "samples": scene.cycles.samples,
                "wall_sec": round(e - s, 3),
                **monitor.summarize(s, e),
                "preview_png": str(out_png),
            }

    payload = {
        "build_wall_sec": build_sec,
        "sharp_edge_angle_deg": 35.0,
        "unique_edges_total": total_edges,
        "unique_sharp_edges_marked": sharp_edge_total,
        "metrics": built["metrics"],
        "topology_audit": topology,
        "coupling_audit": {
            "coupling_pass": coupling["coupling_pass"],
            "seating_overlap_m": coupling["seating_overlap_m"],
            "seating_vertical_air_gap_m": coupling["seating_vertical_air_gap_m"],
            "kingpin_engaged": coupling["kingpin_engaged"],
            "gooseneck_overlaps_trailer_spine": coupling["gooseneck_overlaps_trailer_spine"],
            "lift_cylinders_anchored": coupling["lift_cylinders_anchored"],
        },
        "ladder_clearance_audit": {
            "ladder_pass": ladder["ladder_pass"],
            "ladder_inner_x_m": ladder["ladder_inner_x_m"],
            "min_clearance_to_steered_tire_m": ladder["min_clearance_to_steered_tire_m"],
            "continuous_steering_clearance_lower_bound_m": ladder["continuous_steering_clearance_lower_bound_m"],
        },
        "cycles_verification": cycles_stats,
    }
    audit_path = out_dir / "normals_audit.json"
    audit_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[normals] Audit summary:", json.dumps(payload, indent=2, ensure_ascii=False), flush=True)

    # Hard assertions against signed-off v3 baseline
    m = built["metrics"]
    assert m["unique_triangles"] == 567094, f"Unique tris changed: {m['unique_triangles']}"
    assert topology["degenerate_faces"] == 0
    assert topology["non_finite_vertices"] == 0
    assert topology["ground_z_pass"]
    assert coupling["coupling_pass"]
    assert ladder["ladder_pass"]
    print("[normals] ALL ZERO-REGRESSION ASSERTIONS PASSED!", flush=True)


if __name__ == "__main__":
    main()
