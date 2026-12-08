"""Hero-grade industrial structures for Milestone D (4.50-10.00s):
  1. 5.0-7.5s High-altitude Cable-Stayed Gantry (lattice steel towers, Y-fork cables,
     4.73s foreground stay-cable wipe, overhead crane track beam + animated yellow trolley head)
  2. 8.0-9.8s Left & Right Chevron ("八字") Wide Hooded Ore Conveyors + A-Frame Pylon +
     9.08s Foreground Crusher/Loading Hopper
  3. 7.5-10.0s GPU-Instanced Background Mining Truss Towers, Cable Webs & Bench Work Lights
Built with MeshBuilder to match HeroHaulTruck_CN171_v3 industrial detail standards.
"""

from __future__ import annotations

import math
from typing import Callable

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from slib.mesh_builder import MeshBuilder, _orthonormal_frame_from_z, instantiate_mesh

# Shared material palette indices
MAT_STEEL_DARK = 0
MAT_STEEL_WEATHERED = 1
MAT_STEEL_LIGHT = 2
MAT_CRANE_YELLOW = 3
MAT_SAFETY_ORANGE = 4
MAT_CONCRETE = 5
MAT_CABLE_STEEL = 6
MAT_ORE_DARK = 7
MAT_EMIT_AMBER = 8
MAT_EMIT_RED = 9
MAT_EMIT_WHITE = 10
MAT_EMIT_GREEN = 11


def build_industrial_materials() -> list[bpy.types.Material]:
    """Create Cycles PBR material palette for Milestone D industrial structures."""
    specs = [
        ("MD_SteelDark", (0.095, 0.112, 0.132, 1.0), 0.72, 0.48, None, 0.0),
        ("MD_SteelWeathered", (0.19, 0.22, 0.255, 1.0), 0.62, 0.56, None, 0.0),
        ("MD_SteelLightFrost", (0.44, 0.49, 0.54, 1.0), 0.48, 0.52, None, 0.0),
        ("MD_CraneYellow", (0.58, 0.36, 0.028, 1.0), 0.30, 0.46, None, 0.0),
        ("MD_SafetyOrange", (0.72, 0.22, 0.030, 1.0), 0.20, 0.50, None, 0.0),
        ("MD_ConcreteFrozen", (0.26, 0.30, 0.35, 1.0), 0.04, 0.85, None, 0.0),
        ("MD_CableSteel", (0.24, 0.29, 0.35, 1.0), 0.82, 0.36, None, 0.0),
        ("MD_CrushedOre", (0.030, 0.036, 0.044, 1.0), 0.05, 0.90, None, 0.0),
        ("MD_EmitAmber", (1.00, 0.60, 0.10, 1.0), 0.0, 0.15, (1.00, 0.56, 0.08, 1.0), 26.0),
        ("MD_EmitRed", (1.00, 0.10, 0.05, 1.0), 0.0, 0.15, (1.00, 0.09, 0.04, 1.0), 22.0),
        ("MD_EmitColdWhite", (0.82, 0.92, 1.00, 1.0), 0.0, 0.15, (0.80, 0.92, 1.00, 1.0), 30.0),
        ("MD_EmitGreen", (0.14, 0.95, 0.42, 1.0), 0.0, 0.15, (0.12, 0.92, 0.40, 1.0), 18.0),
    ]
    mats: list[bpy.types.Material] = []
    for idx, (name, base, metal, rough, emit, estr) in enumerate(specs):
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.diffuse_color = base
        if mat.node_tree is None:
            mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Base Color"].default_value = base
            bsdf.inputs["Metallic"].default_value = metal
            bsdf.inputs["Roughness"].default_value = rough
            if emit is not None and "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = emit
                bsdf.inputs["Emission Strength"].default_value = estr
            # Add procedural frost/wear weathering on steel & painted crane yellow
            if idx in (MAT_STEEL_DARK, MAT_STEEL_WEATHERED, MAT_STEEL_LIGHT, MAT_CRANE_YELLOW) and nt.nodes.get("MD_WearNoise") is None:
                tc = nt.nodes.new("ShaderNodeTexCoord")
                noise = nt.nodes.new("ShaderNodeTexNoise")
                noise.name = "MD_WearNoise"
                noise.inputs["Scale"].default_value = 0.65
                noise.inputs["Detail"].default_value = 5.0
                nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
                ramp = nt.nodes.new("ShaderNodeValToRGB")
                ramp.color_ramp.elements[0].color = (base[0] * 0.68, base[1] * 0.70, base[2] * 0.74, 1.0)
                ramp.color_ramp.elements[1].color = (min(1.0, base[0] * 1.28 + 0.04), min(1.0, base[1] * 1.30 + 0.05), min(1.0, base[2] * 1.35 + 0.06), 1.0)
                nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
                nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
                mr = nt.nodes.new("ShaderNodeMapRange")
                mr.inputs["To Min"].default_value = max(0.18, rough - 0.14)
                mr.inputs["To Max"].default_value = min(0.95, rough + 0.18)
                nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
                nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
                bump = nt.nodes.new("ShaderNodeBump")
                bump.inputs["Strength"].default_value = 0.18
                bump.inputs["Distance"].default_value = 0.02
                nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
                nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        mats.append(mat)
    return mats


def _add_lattice_tower_to_builder(
    mb: MeshBuilder,
    base: np.ndarray,
    height: float,
    w_bot: float = 2.6,
    w_top: float = 1.6,
    bays: int = 14,
    with_beacons: bool = False,
    with_crossarm: bool = True,
) -> np.ndarray:
    """Build a detailed 4-leg industrial lattice steel tower with concrete plinth, X-bracing,
    cable saddle headframe, and optional vertical warning beacon stack. Returns tower top center."""
    bx, by, bz = float(base[0]), float(base[1]), float(base[2])
    # Concrete anchor plinth embedded 3m into terrain
    mb.add_beveled_box(
        center=(bx, by, bz - 0.6),
        size=(w_bot + 1.4, w_bot + 1.4, 3.6),
        bevel=0.18,
        mat_idx=MAT_CONCRETE,
    )

    zs = np.linspace(bz + 1.1, bz + height, bays + 1)
    ws = np.linspace(w_bot * 0.5, w_top * 0.5, bays + 1)
    signs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]

    # 4 corner main columns (rolled steel beams)
    for sx, sy in signs:
        p0 = np.array([bx + sx * ws[0], by + sy * ws[0], zs[0]])
        p1 = np.array([bx + sx * ws[-1], by + sy * ws[-1], zs[-1]])
        mb.add_beam_span(p0, p1, 0.24, 0.24, mat_idx=MAT_STEEL_WEATHERED)

    # Horizontal girts + alternating X-diagonals on all 4 faces
    for k in range(bays):
        z0, z1 = zs[k], zs[k + 1]
        w0, w1 = ws[k], ws[k + 1]
        c0 = [np.array([bx + sx * w0, by + sy * w0, z0]) for sx, sy in signs]
        c1 = [np.array([bx + sx * w1, by + sy * w1, z1]) for sx, sy in signs]
        for face in range(4):
            f2 = (face + 1) % 4
            # Horizontal strut
            mb.add_beam_span(c1[face], c1[f2], 0.13, 0.13, mat_idx=MAT_STEEL_DARK)
            # X-bracing diagonals
            mb.add_beam_span(c0[face], c1[f2], 0.11, 0.11, mat_idx=MAT_STEEL_LIGHT)
            mb.add_beam_span(c0[f2], c1[face], 0.11, 0.11, mat_idx=MAT_STEEL_LIGHT)

    # Headframe cable saddle & cross-arm at top
    top_c = np.array([bx, by, bz + height])
    mb.add_beveled_box(
        center=(bx, by, bz + height + 0.5),
        size=(w_top + 1.0, w_top + 1.0, 1.2),
        bevel=0.12,
        mat_idx=MAT_STEEL_DARK,
    )
    if with_crossarm:
        arm_span = w_top * 3.4
        mb.add_i_beam_span(
            top_c + np.array([-arm_span, 0.0, 0.3]),
            top_c + np.array([+arm_span, 0.0, 0.3]),
            0.35, 0.55, flange_axis=(0.0, 1.0, 0.0), mat_idx=MAT_STEEL_WEATHERED,
        )
        # Diagonal knee braces under cross-arm
        mb.add_beam_span(top_c + np.array([-arm_span * 0.75, 0.0, 0.1]), top_c + np.array([-w_top * 0.5, 0.0, -3.5]), 0.16, 0.16, mat_idx=MAT_STEEL_DARK)
        mb.add_beam_span(top_c + np.array([+arm_span * 0.75, 0.0, 0.1]), top_c + np.array([+w_top * 0.5, 0.0, -3.5]), 0.16, 0.16, mat_idx=MAT_STEEL_DARK)

    # Top red aviation warning beacon
    mb.add_cylinder((bx, by, bz + height + 2.0), 0.10, 0.08, 1.8, segments=8, mat_idx=MAT_STEEL_DARK)
    mb.add_cylinder((bx, by, bz + height + 3.0), 0.28, 0.28, 0.45, segments=10, mat_idx=MAT_EMIT_RED)

    # Optional vertical stack of green/red/amber industrial beacons (matches 6.50s center tower!)
    if with_beacons:
        for bk in range(2, bays - 1, 2):
            zb = zs[bk]
            wb = ws[bk] + 0.32
            b_mat = MAT_EMIT_GREEN if bk < bays // 2 else (MAT_EMIT_RED if bk % 4 == 0 else MAT_EMIT_AMBER)
            mb.add_box((bx - wb, by, zb), (0.35, 0.35, 0.55), mat_idx=MAT_STEEL_DARK)
            mb.add_cylinder((bx - wb - 0.15, by, zb), 0.20, 0.20, 0.42, segments=10, mat_idx=b_mat)

    return top_c


def build_gantry_system(
    collection: bpy.types.Collection,
    placements: dict,
    height_at: Callable[[float, float], float],
    mats: list[bpy.types.Material],
) -> dict:
    """Build 5.0-7.5s High-Altitude Cable-Stayed Gantry, 4.73s foreground cable wipe,
    overhead diagonal crane track beam, and animated heavy yellow trolley head."""
    g_cfg = placements["gantry_5_to_7p5s"]
    mb_static = MeshBuilder()

    # 1. 4 Hero Lattice Towers
    tower_tops = {}
    for idx, tw in enumerate(g_cfg["towers"]):
        b = np.asarray(tw["base"], dtype=np.float64)
        b[2] = height_at(b[0], b[1])
        h = float(tw["top"][2]) - b[2]
        h = max(46.0, min(68.0, h))
        top_c = _add_lattice_tower_to_builder(
            mb_static, b, h,
            w_bot=2.8 if idx == 0 else 2.4,
            w_top=1.7 if idx == 0 else 1.5,
            bays=14,
            with_beacons=(idx == 0),
            with_crossarm=True,
        )
        tower_tops[tw["name"]] = top_c

    # Connect tower tops with high-altitude stay cables & catenary spans
    t_names = list(tower_tops.keys())
    for a_idx in range(len(t_names)):
        for b_idx in range(a_idx + 1, len(t_names)):
            pa, pb = tower_tops[t_names[a_idx]], tower_tops[t_names[b_idx]]
            if np.linalg.norm(pa - pb) < 120.0:
                mb_static.add_tube_span(pa, pb, 0.085, segments=8, mat_idx=MAT_CABLE_STEEL)

    # 2. Y-Forked Suspension Stay Cables (prominent on left half of 6.50s!)
    for yf in g_cfg["y_forks"]:
        p_top = np.asarray(yf["top"], dtype=np.float64)
        p_junc = np.asarray(yf["junc"], dtype=np.float64)
        p_b1 = np.asarray(yf["bot1"], dtype=np.float64)
        p_b2 = np.asarray(yf["bot2"], dtype=np.float64)
        p_b1[2] = height_at(p_b1[0], p_b1[1]) - 0.5
        p_b2[2] = height_at(p_b2[0], p_b2[1]) - 0.5
        # Extend upper cable high up toward gantry sky anchor
        d_up = p_top - p_junc
        d_up /= np.linalg.norm(d_up) + 1e-9
        p_sky = p_junc + d_up * 55.0

        mb_static.add_tube_span(p_sky, p_junc, 0.13, segments=10, mat_idx=MAT_STEEL_LIGHT)
        mb_static.add_tube_span(p_junc, p_b1, 0.11, segments=10, mat_idx=MAT_STEEL_LIGHT)
        mb_static.add_tube_span(p_junc, p_b2, 0.11, segments=10, mat_idx=MAT_STEEL_LIGHT)
        # Junction clevis housing + glowing red warning marker
        mb_static.add_beveled_box(p_junc, (0.65, 0.65, 0.95), bevel=0.08, mat_idx=MAT_STEEL_DARK)
        mb_static.add_cylinder(p_junc + np.array([0.0, 0.0, 0.65]), 0.18, 0.18, 0.35, segments=10, mat_idx=MAT_EMIT_RED)
        # Concrete ground anchor blocks
        mb_static.add_beveled_box(p_b1 + np.array([0, 0, 0.8]), (2.2, 2.2, 2.2), bevel=0.15, mat_idx=MAT_CONCRETE)
        mb_static.add_beveled_box(p_b2 + np.array([0, 0, 0.8]), (2.2, 2.2, 2.2), bevel=0.15, mat_idx=MAT_CONCRETE)

        # Industrial orange/amber safety banner clamped along lower-left leg (matches 6.50s u=0.06, v=0.80!)
        if yf.get("has_sign"):
            s_a = p_junc * 0.48 + p_b1 * 0.52
            s_b = p_junc * 0.25 + p_b1 * 0.75
            mb_static.add_beam_span(s_a, s_b, 0.75, 0.14, mat_idx=MAT_SAFETY_ORANGE)
            mb_static.add_beam_span(s_a + np.array([0, 0, 0.45]), s_b + np.array([0, 0, 0.45]), 0.22, 0.18, mat_idx=MAT_CRANE_YELLOW)

    # 3. 4.73s Foreground Diagonal Structural Stay-Cable Wipe (min cam dist ~5.0m, zero clip!)
    wc = g_cfg["wipe_cable_4p73s"]
    w_bot = np.asarray(wc["bot"], dtype=np.float64)
    w_top = np.asarray(wc["top"], dtype=np.float64)
    w_bot[2] = height_at(w_bot[0], w_bot[1]) - 0.5
    mb_static.add_tube_span(w_bot, w_top, 0.20, segments=12, mat_idx=MAT_STEEL_LIGHT)
    # Parallel twin tension wire slightly offset
    mb_static.add_tube_span(w_bot + np.array([0.55, 0.0, 0.0]), w_top + np.array([0.55, 0.0, 0.0]), 0.08, segments=8, mat_idx=MAT_CABLE_STEEL)
    # Turnbuckle clamp collars along the diagonal strut
    for frac in (0.28, 0.52, 0.74):
        pc = w_bot * (1.0 - frac) + w_top * frac
        mb_static.add_cylinder(pc, 0.34, 0.34, 1.1, segments=10, mat_idx=MAT_STEEL_DARK)

    # 4. Overhead Diagonal Crane Track Beam (6.50s right side!)
    tb = g_cfg["overhead_trolley_beam"]
    b_start = np.asarray(tb["start"], dtype=np.float64)
    b_end = np.asarray(tb["end"], dtype=np.float64)
    b_dir = (b_end - b_start) / np.linalg.norm(b_end - b_start)
    # Local side vector horizontal
    b_side = np.cross(b_dir, np.array([0.0, 0.0, 1.0]))
    b_side /= np.linalg.norm(b_side) + 1e-9
    b_up = np.cross(b_side, b_dir)

    # Twin heavy box-girder rails + open-web truss sides
    rail_off = 1.35
    for sgn in (-1.0, 1.0):
        r0 = b_start + b_side * (sgn * rail_off)
        r1 = b_end + b_side * (sgn * rail_off)
        mb_static.add_open_web_truss(
            r0 - b_up * 0.9, r1 - b_up * 0.9,
            r0 + b_up * 0.9, r1 + b_up * 0.9,
            bays=24, width=0.34, depth=0.28,
            mat_idx=MAT_STEEL_DARK, gusset_mat_idx=MAT_STEEL_WEATHERED,
        )
    # Cross-ties along track beam
    n_ties = 28
    for tk in range(n_ties + 1):
        p_mid = b_start + (b_end - b_start) * (tk / n_ties)
        mb_static.add_beam_span(
            p_mid - b_side * (rail_off + 0.3) + b_up * 0.9,
            p_mid + b_side * (rail_off + 0.3) + b_up * 0.9,
            0.24, 0.24, mat_idx=MAT_STEEL_WEATHERED,
        )
    # Plant sturdy steel end-piers at beam ends down to terrain (far from camera path)
    for ep in (b_start, b_end):
        eg = np.array([ep[0], ep[1], height_at(ep[0], ep[1]) - 1.5])
        if ep[2] - eg[2] > 3.0:
            mb_static.add_beam_span(eg, ep, 0.95, 0.95, mat_idx=MAT_STEEL_DARK)

    static_obj = mb_static.build_object("MD_Gantry_StaticStructure", collection=collection, materials=mats)

    # 5. Hero Animated Heavy Yellow Crane Trolley Head (6.50s right close-pass with physical Motion Blur!)
    mb_trol = MeshBuilder()
    # Sleeker armored yellow bogie & drive house (3.0m wide x 2.2m tall x 5.4m long along rail)
    mb_trol.add_beveled_box((0.0, 0.45, 0.0), (3.0, 2.2, 5.4), bevel=0.20, mat_idx=MAT_CRANE_YELLOW)
    mb_trol.add_beveled_box((0.0, -0.65, 0.0), (3.4, 1.0, 6.2), bevel=0.12, mat_idx=MAT_STEEL_DARK)
    mb_trol.add_beveled_box((0.0, 1.35, 0.0), (3.15, 0.35, 5.2), bevel=0.05, mat_idx=MAT_SAFETY_ORANGE)
    mb_trol.add_cylinder((0.0, -1.45, 0.0), 0.80, 0.80, 2.5, segments=16, axis="X", mat_idx=MAT_STEEL_WEATHERED)
    mb_trol.add_beveled_box((0.0, -2.45, 0.0), (1.9, 1.2, 2.4), bevel=0.14, mat_idx=MAT_CRANE_YELLOW)
    for rz in np.linspace(-2.0, 2.0, 6):
        mb_trol.add_box((1.56, 0.45, rz), (0.15, 1.3, 0.22), mat_idx=MAT_STEEL_DARK, mirror_x=True)
    # Twin horizontal warm-amber headlight bars matching 6.50s twin glowing amber streaks!
    for end_z in (-2.78, +2.78):
        mb_trol.add_box((-0.92, 0.65, end_z), (0.85, 0.34, 0.14), mat_idx=MAT_EMIT_AMBER)
        mb_trol.add_box((+0.92, 0.65, end_z), (0.85, 0.34, 0.14), mat_idx=MAT_EMIT_AMBER)
    for side_x in (-1.58, +1.58):
        mb_trol.add_box((side_x, 0.72, -1.35), (0.15, 0.34, 1.5), mat_idx=MAT_EMIT_AMBER)
        mb_trol.add_box((side_x, 0.72, +1.35), (0.15, 0.34, 1.5), mat_idx=MAT_EMIT_AMBER)

    trolley_obj = mb_trol.build_object("MD_Gantry_YellowTrolley", collection=collection, materials=mats)
    R_trol = np.column_stack([b_side, b_up, b_dir])
    if np.linalg.det(R_trol) < 0:
        R_trol[:, 0] *= -1.0
    m_rot = Matrix(R_trol.tolist()).to_4x4()
    trolley_obj.rotation_mode = "QUATERNION"
    trolley_obj.rotation_quaternion = m_rot.to_quaternion()

    # Slide trolley rapidly at 34 m/s along b_dir so it hits exact 6.50s (f=391) lock with crisp streaking Motion Blur!
    p_650 = np.asarray(tb["trolley_at_6p50s"], dtype=np.float64)
    v_trol = 34.0
    for f_i in (1, 391, 601):
        dt_s = (f_i - 391) / 60.0
        pos_f = p_650 + b_dir * (v_trol * dt_s)
        trolley_obj.location = tuple(pos_f)
        trolley_obj.keyframe_insert(data_path="location", frame=f_i)
    if trolley_obj.animation_data and trolley_obj.animation_data.action:
        for layer in trolley_obj.animation_data.action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    for fc in cb.fcurves:
                        for kp in fc.keyframe_points:
                            kp.interpolation = "LINEAR"

    # Controlled warm-amber point lights (glow halo without blowing out the yellow hull!)
    for l_idx, l_off in enumerate([(0.0, 0.8, -3.1), (0.0, 0.8, +3.1)]):
        ld = bpy.data.lights.new(f"MD_TrolleyLight_{l_idx}", type="POINT")
        ld.energy = 11000.0
        ld.color = (1.0, 0.56, 0.12)
        ld.shadow_soft_size = 1.0
        lo = bpy.data.objects.new(f"MD_TrolleyLight_{l_idx}", ld)
        lo.parent = trolley_obj
        lo.location = l_off
        collection.objects.link(lo)

    return {"static_obj": static_obj, "trolley_obj": trolley_obj}


def _add_hooded_conveyor_span(
    mb: MeshBuilder,
    p0: np.ndarray,
    p1: np.ndarray,
    width: float,
    hood_h: float,
    height_at: Callable[[float, float], float],
    with_orange_band: bool = False,
    with_apex_house: bool = True,
) -> None:
    """Build a hero-grade industrial hooded ore conveyor: Warren side trusses, corrugated steel
    arch wind hood with stiffening ribs, side catwalk with handrails, A-frame ground bents,
    and drive head transfer house."""
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 2.0:
        return
    u_dir = d / L
    side = np.cross(u_dir, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(side) < 1e-6:
        side = np.array([1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, u_dir)

    hw = width * 0.5
    bays = max(6, int(round(L / 2.8)))

    # 1. Twin Warren open-web side trusses carrying the belt gallery
    for sgn in (-1.0, 1.0):
        s_off = side * (sgn * hw)
        mb.add_open_web_truss(
            p0 + s_off - up * 1.1, p1 + s_off - up * 1.1,
            p0 + s_off + up * 0.4, p1 + s_off + up * 0.4,
            bays=bays, width=0.22, depth=0.20,
            mat_idx=MAT_STEEL_DARK, gusset_mat_idx=MAT_STEEL_WEATHERED,
        )

    # 2. Bottom deck plates & corrugated semi-cylindrical arched wind hood (10-segment arch)
    arch_segs = 10
    ang = np.linspace(0.0, math.pi, arch_segs + 1)
    # Build closed thin-shell arch ring (outer + inner profile)
    n_ribs = max(8, int(round(L / 2.2)))
    sections_hood = []
    for k in range(n_ribs + 1):
        frac = k / n_ribs
        pc = p0 + d * frac
        # Slight corrugation modulation along length
        r_mod = 1.0 + (0.035 if k % 2 == 0 else -0.02)
        ring = []
        for a in ang:
            pt = pc + side * (math.cos(a) * hw * 1.06 * r_mod) + up * (0.35 + math.sin(a) * hood_h * r_mod)
            ring.append(pt)
        # Close bottom edge back across deck
        ring.append(pc - side * (hw * 1.06) - up * 0.15)
        ring.append(pc + side * (hw * 1.06) - up * 0.15)
        sections_hood.append(np.asarray(ring, dtype=np.float64))
    mb.add_loft(sections_hood, closed_caps=True, mat_idx=MAT_STEEL_LIGHT, smooth=False)

    # External stiffening arch ribs + optional industrial orange warning panels
    for k in range(1, n_ribs):
        frac = k / n_ribs
        pc = p0 + d * frac
        rib_mat = MAT_SAFETY_ORANGE if (with_orange_band and 0.65 <= frac <= 0.88) else MAT_STEEL_WEATHERED
        pts_rib = [pc + side * (math.cos(a) * (hw + 0.16)) + up * (0.35 + math.sin(a) * (hood_h + 0.16)) for a in ang]
        for j in range(len(pts_rib) - 1):
            mb.add_beam_span(pts_rib[j], pts_rib[j + 1], 0.16, 0.18, mat_idx=rib_mat)

    # 3. Side maintenance catwalk + handrail stanchions along +side
    cw_off = side * (hw + 0.72)
    mb.add_beam_span(p0 + cw_off - up * 0.15, p1 + cw_off - up * 0.15, 0.95, 0.14, mat_idx=MAT_STEEL_DARK)
    # Top & mid handrails
    hr_off = side * (hw + 1.15)
    mb.add_tube_span(p0 + hr_off + up * 1.05, p1 + hr_off + up * 1.05, 0.045, segments=6, mat_idx=MAT_STEEL_LIGHT)
    mb.add_tube_span(p0 + hr_off + up * 0.55, p1 + hr_off + up * 0.55, 0.035, segments=6, mat_idx=MAT_STEEL_LIGHT)
    for k in range(bays + 1):
        pc = p0 + d * (k / bays) + hr_off
        mb.add_beam_span(pc - up * 0.15, pc + up * 1.08, 0.07, 0.07, mat_idx=MAT_STEEL_DARK)

    # 4. Grounded A-frame support bents planted cleanly into terrain (every ~12m)
    n_bents = max(2, int(round(L / 13.0)))
    for bk in range(1, n_bents):
        frac = bk / n_bents
        pc = p0 + d * frac - up * 1.1
        gz = height_at(pc[0], pc[1]) - 2.0
        drop = pc[2] - gz
        if drop > 2.0:
            splay = min(5.5, hw + drop * 0.16)
            foot_L = np.array([pc[0] - side[0] * splay, pc[1] - side[1] * splay, gz])
            foot_R = np.array([pc[0] + side[0] * splay, pc[1] + side[1] * splay, gz])
            top_L = pc - side * hw
            top_R = pc + side * hw
            mb.add_beam_span(foot_L, top_L, 0.36, 0.36, mat_idx=MAT_STEEL_DARK)
            mb.add_beam_span(foot_R, top_R, 0.36, 0.36, mat_idx=MAT_STEEL_DARK)
            # Mid horizontal tie + X-brace
            mid_L = 0.5 * (foot_L + top_L)
            mid_R = 0.5 * (foot_R + top_R)
            mb.add_beam_span(mid_L, mid_R, 0.22, 0.22, mat_idx=MAT_STEEL_WEATHERED)
            mb.add_beam_span(mid_L, top_R, 0.16, 0.16, mat_idx=MAT_STEEL_WEATHERED)
            mb.add_beam_span(mid_R, top_L, 0.16, 0.16, mat_idx=MAT_STEEL_WEATHERED)

    # 5. Transfer drive head house + red industrial warning beacon at p1 (apex)
    if with_apex_house:
        mb.add_beveled_box(p1 + up * 0.8, (width + 1.4, width + 1.4, hood_h + 2.2), bevel=0.18, mat_idx=MAT_STEEL_DARK)
        mb.add_cylinder(p1 + np.array([0.0, 0.0, hood_h + 2.8]), 0.32, 0.32, 0.55, segments=10, mat_idx=MAT_EMIT_RED)


def build_chevron_conveyors(
    collection: bpy.types.Collection,
    placements: dict,
    height_at: Callable[[float, float], float],
    mats: list[bpy.types.Material],
) -> dict:
    """Build 8.0-9.8s Left & Right Chevron ("八字") Wide Hooded Ore Conveyors, tall right A-frame
    gantry pylon, and 9.08s foreground heavy ore crusher/loading hopper."""
    c_cfg = placements["chevron_conveyors_8_to_9p8s"]
    mb = MeshBuilder()

    # 1. Left Chevron Conveyor (climbing from lower-left up to LM_02_9s_ChevronConveyorApex)
    lc = c_cfg["left_conveyor"]
    pL0 = np.asarray(lc["p_bot"], dtype=np.float64)
    pL1 = np.asarray(lc["p_apex"], dtype=np.float64)
    # Keep slightly elevated above terrain ridge so its crisp metallic silhouette stands clean!
    pL0[2] = max(pL0[2], height_at(pL0[0], pL0[1]) + 3.2)
    pL1[2] = max(pL1[2], height_at(pL1[0], pL1[1]) + 5.5)
    # Extend lower end 12m back into lower-left foreground edge
    dL = (pL1 - pL0) / np.linalg.norm(pL1 - pL0)
    pL0_ext = pL0 - dL * 14.0
    _add_hooded_conveyor_span(mb, pL0_ext, pL1, width=1.65, hood_h=1.05, height_at=height_at, with_orange_band=False, with_apex_house=True)

    # 2. Right Chevron Wide Hooded Conveyor + Giant Cable-Stayed A-Frame Head Pylon
    rc = c_cfg["right_conveyor"]
    pR_top = np.asarray(rc["p_top"], dtype=np.float64)
    pR_bot = np.asarray(rc["p_bot"], dtype=np.float64)
    pR_inner = np.asarray(rc["p_inner_foot"], dtype=np.float64)

    pR_top_g = np.array([pR_top[0], pR_top[1], height_at(pR_top[0], pR_top[1])])
    pR_inner_g = np.array([pR_inner[0], pR_inner[1], height_at(pR_inner[0], pR_inner[1])])
    # Tall right chevron A-frame tower rising ~28m above the ridge (iconic 9.08s right-half peak!)
    a_peak = pR_top_g + np.array([0.0, 0.0, 32.0])
    _add_lattice_tower_to_builder(mb, pR_top_g, 32.0, w_bot=3.4, w_top=2.0, bays=10, with_beacons=True, with_crossarm=True)
    # Giant A-frame diagonal gantry boom legs forming the chevron ("八字")!
    mb.add_open_web_truss(
        pR_inner_g + np.array([0, 0, 1.5]), a_peak + np.array([0, 0, -2.5]),
        pR_inner_g + np.array([0, 0, 4.2]), a_peak,
        bays=12, width=0.35, depth=0.30, mat_idx=MAT_STEEL_LIGHT, gusset_mat_idx=MAT_STEEL_WEATHERED,
    )
    # Heavy stay cables fanning from a_peak to left apex & right lower conveyor
    mb.add_tube_span(a_peak, pL1 + np.array([0, 0, 1.5]), 0.12, segments=8, mat_idx=MAT_CABLE_STEEL)
    pR_bot_elev = np.array([pR_bot[0], pR_bot[1], max(pR_bot[2], height_at(pR_bot[0], pR_bot[1]) + 4.0)])
    pR_conv_start = pR_top_g + np.array([0.0, 0.0, 16.0])
    dR = (pR_bot_elev - pR_conv_start) / np.linalg.norm(pR_bot_elev - pR_conv_start)
    pR_bot_ext = pR_bot_elev + dR * 12.0
    _add_hooded_conveyor_span(mb, pR_conv_start, pR_bot_ext, width=2.35, hood_h=1.35, height_at=height_at, with_orange_band=True, with_apex_house=False)
    # Suspension cables from a_peak holding up the right wide conveyor gallery
    for frac in (0.30, 0.62, 0.90):
        pc = pR_conv_start * (1.0 - frac) + pR_bot_ext * frac + np.array([0, 0, 1.8])
        mb.add_tube_span(a_peak, pc, 0.11, segments=8, mat_idx=MAT_CABLE_STEEL)

    # 3. 9.08s Foreground Heavy Crusher / Ore-Loading Hopper (bottom-right u=0.60..0.92, v=0.80..1.00)
    hp = np.asarray(c_cfg["foreground_hopper_9p08s"], dtype=np.float64)
    hp[2] = height_at(hp[0], hp[1])
    # Orient hopper long axis roughly parallel to camera right (~along Y/X diagonal)
    yaw_h = math.radians(108.0)
    mb_hop = MeshBuilder()
    # Heavy steel crib base & flared armored bunker walls (16m long x 7.5m wide x 5.0m tall)
    mb_hop.add_beveled_box((0.0, 0.0, 1.4), (16.2, 7.6, 3.6), bevel=0.22, mat_idx=MAT_STEEL_WEATHERED)
    # Rim walls around open ore pit top
    mb_hop.add_beveled_box((0.0, -3.5, 3.8), (16.4, 0.75, 2.2), bevel=0.10, mat_idx=MAT_STEEL_LIGHT)
    mb_hop.add_beveled_box((0.0, +3.5, 3.8), (16.4, 0.75, 2.2), bevel=0.10, mat_idx=MAT_STEEL_LIGHT)
    mb_hop.add_beveled_box((-7.8, 0.0, 3.8), (0.85, 7.6, 2.2), bevel=0.10, mat_idx=MAT_STEEL_LIGHT)
    mb_hop.add_beveled_box((+7.8, 0.0, 3.8), (0.85, 7.6, 2.2), bevel=0.10, mat_idx=MAT_STEEL_LIGHT)
    # External vertical I-beam stiffener ribs around perimeter
    for rx in np.linspace(-7.0, 7.0, 8):
        mb_hop.add_box((rx, -3.95, 2.6), (0.35, 0.45, 4.4), mat_idx=MAT_STEEL_DARK)
        mb_hop.add_box((rx, +3.95, 2.6), (0.35, 0.45, 4.4), mat_idx=MAT_STEEL_DARK)
    # Heaped dark crushed iron-ore fill inside hopper (faceted multi-ridge mound)
    ore_bot = np.array([[-7.2, -3.0, 2.6], [7.2, -3.0, 2.6], [7.2, 3.0, 2.6], [-7.2, 3.0, 2.6]])
    ore_mid = np.array([[-6.0, -2.1, 4.2], [6.0, -2.1, 4.2], [6.0, 2.1, 4.2], [-6.0, 2.1, 4.2]])
    ore_top = np.array([[-3.8, -0.7, 5.1], [3.8, -0.7, 5.1], [3.8, 0.7, 5.1], [-3.8, 0.7, 5.1]])
    mb_hop.add_loft([ore_bot, ore_mid, ore_top], closed_caps=True, mat_idx=MAT_ORE_DARK, smooth=False)
    # Discharge chute / crusher control cabin at one end + glowing amber beacons
    mb_hop.add_beveled_box((+6.2, -4.6, 4.6), (3.8, 2.4, 3.0), bevel=0.14, mat_idx=MAT_STEEL_DARK)
    mb_hop.add_box((+6.2, -5.85, 4.8), (2.4, 0.15, 0.85), mat_idx=MAT_EMIT_AMBER)
    mb_hop.add_cylinder((-7.6, -3.6, 5.3), 0.24, 0.24, 0.45, segments=10, mat_idx=MAT_EMIT_RED)

    conv_obj = mb.build_object("MD_ChevronConveyors_Hero", collection=collection, materials=mats)
    hop_obj = mb_hop.build_object("MD_ForegroundOreHopper_9p08s", collection=collection, materials=mats)
    hop_obj.location = tuple(hp)
    hop_obj.rotation_euler = (0.0, 0.0, yaw_h)

    # Subtle localized red/amber beacon point lights (crisp halo without flooding slag rocks orange!)
    for lname, lpos, lcol, lener in [
        ("MD_ConvApex_RedLight", pL1 + np.array([0, 0, 4.5]), (1.0, 0.12, 0.06), 6500.0),
        ("MD_RightAFrame_AmberLight", a_peak + np.array([0, 0, 2.0]), (1.0, 0.58, 0.14), 8500.0),
    ]:
        ld = bpy.data.lights.new(lname, type="POINT")
        ld.energy = lener
        ld.color = lcol
        ld.shadow_soft_size = 1.5
        lo = bpy.data.objects.new(lname, ld)
        lo.location = tuple(lpos)
        collection.objects.link(lo)

    return {"conveyors_obj": conv_obj, "hopper_obj": hop_obj}


def build_background_industrial_density(
    collection: bpy.types.Collection,
    placements: dict,
    height_at: Callable[[float, float], float],
    mats: list[bpy.types.Material],
) -> dict:
    """Populate 7.5-10.0s far pit walls & snowy floor with GPU-instanced arrays of mining truss
    towers, overhead stay-cable webs, and terraced bench work lights (dense industrial depth, minimal VRAM)."""
    # 1. Build 1 reusable high-detail prototype mesh for distant mining truss tower (unit height = 65m)
    mb_proto = MeshBuilder()
    _add_lattice_tower_to_builder(
        mb_proto, np.array([0.0, 0.0, 0.0]), height=65.0,
        w_bot=3.4, w_top=1.8, bays=13, with_beacons=True, with_crossarm=True,
    )
    proto_mesh = mb_proto.build_mesh("MD_BgMiningTower_ProtoMesh", materials=mats)

    # Gather solved background tower bases + expand into a dense terraced industrial skyline
    rng = np.random.default_rng(908)
    tower_specs = list(placements["background_truss_towers"])
    # Add 24 extra terraced bench towers across the deep snowy pit floor & far rim visible in 6.5-9.8s
    extra_xy = [
        (38, -110), (22, -165), (5, -210), (-15, -255), (-38, -295), (-65, -320),
        (55, -145), (35, -200), (15, -260), (-12, -310),
        (-60, -195), (-85, -225), (-110, -250), (-135, -220),
        (12, -55), (-18, -32), (-52, -45), (-92, -35), (-130, -35),
        (48, -75), (28, -135), (-45, -165), (-78, -155), (-118, -175),
    ]
    for ex, ey in extra_xy:
        gz = height_at(float(ex), float(ey))
        tower_specs.append({"base": [float(ex), float(ey), gz], "height": float(rng.uniform(55.0, 82.0))})

    inst_objs = []
    top_pts = []
    for k, sp in enumerate(tower_specs):
        b = np.asarray(sp["base"], dtype=np.float64)
        b[2] = height_at(b[0], b[1])
        h_scale = float(sp["height"]) / 65.0
        obj = instantiate_mesh(
            proto_mesh, f"MD_BgTower_{k:02d}", collection=collection,
            location=tuple(b),
            rotation_euler=(0.0, 0.0, float(rng.uniform(0.0, math.tau))),
            scale=(h_scale * 0.95, h_scale * 0.95, h_scale),
        )
        inst_objs.append(obj)
        top_pts.append(b + np.array([0.0, 0.0, float(sp["height"])]))

    # 2. Overhead Stay-Cable Web connecting adjacent distant towers + sloped guy wires to pit walls
    mb_web = MeshBuilder()
    top_arr = np.asarray(top_pts, dtype=np.float64)
    for i in range(len(top_arr)):
        dists = np.linalg.norm(top_arr - top_arr[i], axis=1)
        order = np.argsort(dists)
        # Connect each tower to 2 nearest neighbors within 130m
        connected = 0
        for j in order[1:]:
            if dists[j] > 135.0:
                break
            if j > i:
                mb_web.add_tube_span(top_arr[i], top_arr[j], 0.10, segments=6, mat_idx=MAT_CABLE_STEEL)
                connected += 1
                if connected >= 2:
                    break
        # Add 2 sloped guy-wires from tower top down to pit terrain (adds authentic ski-lift/cable-mine silhouette!)
        for ang_deg in (35.0, 215.0):
            ang = math.radians(ang_deg + i * 27.0)
            gx = top_arr[i, 0] + math.cos(ang) * 48.0
            gy = top_arr[i, 1] + math.sin(ang) * 48.0
            gz = height_at(gx, gy) - 1.0
            mb_web.add_tube_span(top_arr[i], np.array([gx, gy, gz]), 0.09, segments=6, mat_idx=MAT_CABLE_STEEL)

    # 3. Terraced Bench Work-Light Poles & Emissive Work-Light Clusters (4.73s upper yard + 7.5-9.8s pit floor)
    lamp_xy = [
        # Upper snowy yard visible at 4.73s (red & warm work lamps)
        (16.0, -52.0), (14.0, -72.0), (18.0, -90.0), (8.0, -108.0), (24.0, -40.0),
        # 6.50s - 9.08s distant pit benches
        (25.0, -125.0), (10.0, -160.0), (-8.0, -195.0), (-26.0, -230.0),
        (-48.0, -180.0), (-72.0, -165.0), (-98.0, -145.0), (-118.0, -125.0),
        (-55.0, -68.0), (-88.0, -58.0), (-125.0, -55.0),
        (36.0, -88.0), (20.0, -220.0), (-5.0, -275.0),
    ]
    for lk, (lx, ly) in enumerate(lamp_xy):
        lz = height_at(lx, ly)
        pole_h = 11.0 if lk < 5 else 15.0
        mb_web.add_cylinder((lx, ly, lz + pole_h * 0.5), 0.22, 0.14, pole_h, segments=8, mat_idx=MAT_STEEL_DARK)
        l_mat = MAT_EMIT_RED if (lk % 3 == 0) else (MAT_EMIT_AMBER if lk % 3 == 1 else MAT_EMIT_WHITE)
        mb_web.add_box((lx, ly, lz + pole_h + 0.5), (1.3, 0.7, 0.9), mat_idx=l_mat)

    web_obj = mb_web.build_object("MD_BgCableWebs_And_BenchLamps", collection=collection, materials=mats)
    print(f"[industrial] Built {len(inst_objs)} GPU-instanced background towers + cable webs + {len(lamp_xy)} bench lamps", flush=True)
    return {"bg_tower_instances": len(inst_objs), "web_obj": web_obj}
