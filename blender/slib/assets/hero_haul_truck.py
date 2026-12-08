"""Standalone CN171 v3 hero asset, calibrated against The Wandering Earth (2019).

ANCHOR local coordinates are in meters: -Y forward, +Z up, -X vehicle right.
The tractor, running gear, trailer coupling and dump bed share that datum.
"""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Vector

from slib.mesh_builder import MeshBuilder, instantiate_mesh


# ---------------------------------------------------------------------------
# Movie-calibrated dimensions (meters, ANCHOR local space)
# ---------------------------------------------------------------------------
TIRE_OUTER_RADIUS = 1.330        # Outer tread radius => Diameter D = 2.66 m
TIRE_BODY_RADIUS = 1.255         # Tire carcass outer radius before lugs
TIRE_WIDTH = 1.440               # Wide mining tire
TRACK_HALF_X = 3.560             # Tire center X => outer tire face at +-4.28 m
CAB_ROOF_Z = 5.98
DUMP_CANOPY_Z = 8.35
KINGPIN_Y = -2.65
SIDE_TAGS = (("R", -1.0), ("L", 1.0))

# 6 axles: [Axle1 Front] --6.90m (clear 4.24m = 1.59*D)-- [Tractor Tandem x2] --5.65m gooseneck-- [Trailer Tri-Axle x3]
AXLES_Y = (
    ("Axle1_FrontSteer", -11.15, True),
    ("Axle2_TractorMid", -4.25, False),
    ("Axle3_TractorRear", -1.20, False),
    ("Axle4_TrailerFront", +4.45, False),
    ("Axle5_TrailerMid", +7.45, False),
    ("Axle6_TrailerRear", +10.45, False),
)

# Material slot indices
MAT_CAB_ARMOR = 0
MAT_DUMP_STEEL = 1
MAT_CHASSIS_DARK = 2
MAT_TRIM_LIGHT = 3
MAT_TIRE_RUBBER = 4
MAT_RIM_STEEL = 5
MAT_GLASS_TRANSPARENT = 6
MAT_HEADLAMP = 7
MAT_AMBER_BEACON = 8
MAT_RED_TAILLAMP = 9
MAT_CYAN_ACCENT = 10
MAT_ORE_LOAD = 11
MAT_HOSE_RUBBER = 12
MAT_CHROME_ROD = 13
MAT_COCKPIT_DARK = 14
MAT_CONSOLE_GLOW = 15
MAT_CAST_STEEL = 16
MAT_MACHINED_STEEL = 17
MAT_SEAM = 18
MAT_SERVICE_HANDLE = 19
MAT_MIRROR = 20
MAT_CABIN_DOME = 21


def _make_material_palette() -> list[bpy.types.Material]:
    specs = [
        ("CN171_CabArmor", (0.145, 0.184, 0.216, 1.0), 0.42, 0.51, 0.0, None, 0.0),
        ("CN171_DumpSteel", (0.25, 0.205, 0.145, 1.0), 0.43, 0.63, 0.0, None, 0.0),
        ("CN171_ChassisDark", (0.085, 0.102, 0.115, 1.0), 0.65, 0.53, 0.0, None, 0.0),
        ("CN171_TrimLight", (0.35, 0.39, 0.43, 1.0), 0.63, 0.48, 0.0, None, 0.0),
        ("CN171_TireRubber", (0.038, 0.043, 0.049, 1.0), 0.02, 0.80, 0.0, None, 0.0),
        ("CN171_RimSteel", (0.38, 0.42, 0.46, 1.0), 0.72, 0.42, 0.0, None, 0.0),
        # Real transparent armored glass for windshield & side windows
        ("CN171_GlassTransparent", (0.80, 0.89, 0.92, 0.35), 0.0, 0.038, 0.97, None, 0.0),
        ("CN171_HeadlampEmissive", (0.94, 0.97, 1.00, 1.0), 0.0, 0.15, 0.0, (0.92, 0.97, 1.00, 1.0), 4.5),
        ("CN171_AmberBeacon", (1.00, 0.66, 0.16, 1.0), 0.0, 0.18, 0.0, (1.00, 0.64, 0.14, 1.0), 5.0),
        ("CN171_RedTailLamp", (0.96, 0.16, 0.07, 1.0), 0.0, 0.18, 0.0, (0.96, 0.15, 0.06, 1.0), 6.5),
        ("CN171_CyanHubAccent", (0.19, 0.51, 0.61, 1.0), 0.1, 0.24, 0.0, (0.17, 0.62, 0.76, 1.0), 1.0),
        ("CN171_OreLoad", (0.20, 0.22, 0.25, 1.0), 0.05, 0.92, 0.0, None, 0.0),
        ("CN171_HoseRubber", (0.08, 0.09, 0.10, 1.0), 0.15, 0.76, 0.0, None, 0.0),
        ("CN171_ChromeRod", (0.82, 0.86, 0.90, 1.0), 0.95, 0.14, 0.0, None, 0.0),
        ("CN171_CockpitDark", (0.05, 0.06, 0.08, 1.0), 0.25, 0.78, 0.0, None, 0.0),
        ("CN171_ConsoleGlow", (0.20, 0.78, 0.96, 1.0), 0.0, 0.2, 0.0, (0.95, 0.62, 0.20, 1.0), 2.5),
        ("CN171_CastSteel", (0.16, 0.18, 0.19, 1.0), 0.76, 0.47, 0.0, None, 0.0),
        ("CN171_MachinedSteel", (0.43, 0.45, 0.45, 1.0), 0.86, 0.31, 0.0, None, 0.0),
        ("CN171_Seam", (0.025, 0.028, 0.030, 1.0), 0.18, 0.74, 0.0, None, 0.0),
        ("CN171_ServiceHandle", (0.46, 0.25, 0.061, 1.0), 0.44, 0.54, 0.0, None, 0.0),
        ("CN171_Mirror", (0.62, 0.67, 0.71, 1.0), 1.0, 0.11, 0.0, None, 0.0),
        ("CN171_CabinDome", (0.66, 0.75, 0.79, 1.0), 0.0, 0.24, 0.0, (0.68, 0.77, 0.82, 1.0), 2.6),
    ]
    mats = []
    for index, (name, base_col, metal, rough, trans, emit_col, emit_str) in enumerate(specs):
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.diffuse_color = base_col
        if mat.node_tree is None:
            mat.use_nodes = True
        if mat.node_tree:
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf:
                bsdf.inputs["Base Color"].default_value = base_col
                bsdf.inputs["Metallic"].default_value = metal
                bsdf.inputs["Roughness"].default_value = rough
                if trans > 0.0 and "Transmission Weight" in bsdf.inputs:
                    bsdf.inputs["Transmission Weight"].default_value = trans
                    bsdf.inputs["IOR"].default_value = 1.43
                if emit_col is not None and "Emission Color" in bsdf.inputs:
                    bsdf.inputs["Emission Color"].default_value = emit_col
                    bsdf.inputs["Emission Strength"].default_value = emit_str
                if index in (MAT_CAB_ARMOR, MAT_DUMP_STEEL, MAT_CHASSIS_DARK, MAT_TIRE_RUBBER, MAT_CAST_STEEL):
                    _add_surface_grain(mat.node_tree, bsdf, base_col, rough, index == MAT_TIRE_RUBBER)
        mats.append(mat)
    return mats


def _add_surface_grain(tree, bsdf, color, roughness, rubber):
    """Vary the response of mill-scale steel and molded rubber in meter space."""
    if tree.nodes.get("Surface mottling") is not None:
        return
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    mottling = tree.nodes.new("ShaderNodeTexNoise")
    mottling.name = "Surface mottling"
    mottling.inputs["Scale"].default_value = 4.5 if rubber else 2.4
    mottling.inputs["Detail"].default_value = 3.0
    tree.links.new(coordinates.outputs["Object"], mottling.inputs["Vector"])
    tint = tree.nodes.new("ShaderNodeValToRGB")
    tint.color_ramp.elements[0].color = (*[c * 0.70 for c in color[:3]], 1.0)
    tint.color_ramp.elements[1].color = (*[c * 1.19 for c in color[:3]], 1.0)
    tree.links.new(mottling.outputs["Fac"], tint.inputs["Fac"])
    tree.links.new(tint.outputs["Color"], bsdf.inputs["Base Color"])

    variation = tree.nodes.new("ShaderNodeMapRange")
    variation.inputs["To Min"].default_value = roughness - 0.10
    variation.inputs["To Max"].default_value = roughness + 0.12
    tree.links.new(mottling.outputs["Fac"], variation.inputs["Value"])
    tree.links.new(variation.outputs["Result"], bsdf.inputs["Roughness"])
    grain = tree.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 145.0 if rubber else 108.0
    grain.inputs["Detail"].default_value = 1.6
    tree.links.new(coordinates.outputs["Object"], grain.inputs["Vector"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.24 if rubber else 0.16
    bump.inputs["Distance"].default_value = 0.006 if rubber else 0.004
    tree.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def _part(builder, name, collection, parent, materials, color, role=None, *, coupling=False):
    obj = builder.build_object(name, collection=collection, parent=parent, materials=materials, viewport_color=color)
    if role:
        obj["cn171_audit_role"] = role
    if coupling:
        obj["cn171_coupling"] = True
    return obj


def _annulus(mb, profile, center, *, axis="X", segments=32, mat_idx=MAT_CAST_STEEL, mirror_x=False):
    """Revolve a closed (radius, offset) profile with shared seam vertices."""
    profile = np.asarray(profile, dtype=np.float64)
    following = np.roll(profile, -1, axis=0)
    if np.sum(profile[:, 0] * following[:, 1] - profile[:, 1] * following[:, 0]) < 0.0:
        profile = profile[::-1]
    angles = np.arange(segments) * (math.tau / segments)
    radial = profile[:, 0, None, None] * np.stack((np.cos(angles), np.sin(angles)), axis=-1)[None, :, :]
    axial = np.broadcast_to(profile[:, 1, None], radial.shape[:2])
    verts = np.stack((axial, radial[:, :, 0], radial[:, :, 1]), axis=-1).reshape(-1, 3)
    verts = verts[:, {"X": (0, 1, 2), "Y": (2, 0, 1), "Z": (1, 2, 0)}[axis]] + np.asarray(center)
    ring_count = len(profile)
    faces = []
    for i in range(ring_count):
        a, b = i * segments, ((i + 1) % ring_count) * segments
        for j in range(segments):
            k = (j + 1) % segments
            faces.append((a + j, a + k, b + k, b + j))
    mb.add_raw(verts, faces, mat_idx=mat_idx, smooth=True, mirror_x=mirror_x)


def _fastener(mb, center, radius, *, axis="X", mat_idx=MAT_MACHINED_STEEL, mirror_x=False):
    """A chamfered hex head seated on a flanged washer."""
    mb.add_lathe(
        [(radius * 0.98, -radius * 0.42), (radius, -radius * 0.26),
         (radius, radius * 0.35), (radius * 0.83, radius * 0.52)],
        axis=axis, center=center, segments=6, mat_idx=mat_idx, smooth=False, mirror_x=mirror_x,
    )
    mb.add_lathe(
        [(radius * 1.27, -radius * 0.66), (radius * 1.33, -radius * 0.54),
         (radius * 1.33, -radius * 0.39), (radius * 1.20, -radius * 0.29)],
        axis=axis, center=center, segments=12, mat_idx=MAT_CAST_STEEL, smooth=False, mirror_x=mirror_x,
    )


def _cast_plan(mb, xy, bottom, top, bevel, mat_idx):
    """Extrude a cast planform with two distinct machined edge bands."""
    outline = np.asarray(xy, dtype=np.float64)
    center = outline.mean(axis=0)
    sections = []
    for z, shrink in ((bottom, bevel), (bottom + bevel * 0.35, bevel * 0.28), (bottom + bevel, 0.0),
                      (top - bevel, 0.0), (top - bevel * 0.35, bevel * 0.28), (top, bevel)):
        ring = center + (outline - center) * (1.0 - shrink)
        sections.append(np.column_stack((ring, np.full(len(ring), z))))
    mb.add_loft(sections, mat_idx=mat_idx)


def _arc_xy(start_deg, end_deg, radius, segments):
    angle = np.radians(np.linspace(start_deg, end_deg, segments + 1))
    return np.column_stack((radius * np.cos(angle), KINGPIN_Y + radius * np.sin(angle)))


def _build_fifth_wheel(root, collection, materials):
    parts = {}
    color = (0.30, 0.50, 0.68, 1.0)
    deck = MeshBuilder()
    deck.add_multi_beveled_box((0.0, -2.625, 3.02), (4.90, 4.75, 0.32), bevel=0.044, mat_idx=MAT_CAST_STEEL)
    for y in (-4.87, -3.96, -3.05, -2.14, -1.23, -0.39):
        deck.add_multi_beveled_box((2.155, y, 2.885), (0.58, 0.18, 0.16), bevel=0.028, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
        deck.add_extruded_xz([(1.59, 2.30), (1.90, 2.36), (2.39, 2.92), (1.59, 2.92)],
                             y_center=y, thickness=0.13, mat_idx=MAT_CAST_STEEL, mirror_x=True)
        for x in (1.84, 2.27):
            _fastener(deck, (x, y, 3.184), 0.051, axis="Z", mirror_x=True)
    # Lead-in skid ramps dive toward the tractor's rear crossmember.
    ramp = [(-0.80, 3.08), (+0.35, 2.76), (+0.35, 2.91), (-0.80, 3.24)]
    deck.add_extruded_yz(ramp, x_center=1.48, thickness=0.58, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    for x in (1.25, 1.72):
        deck.add_beam_span((x, -0.76, 3.235), (x, 0.30, 2.925), 0.075, 0.045,
                           mat_idx=MAT_MACHINED_STEEL, mirror_x=True)
    parts["saddle_deck"] = _part(deck, "CN171_TractorRearSaddle", collection, root, materials, color, coupling=True)

    pivots = MeshBuilder()
    for _, sign in SIDE_TAGS:
        x = sign * 1.42
        pivots.add_multi_beveled_box((x, KINGPIN_Y, 3.126), (0.86, 0.82, 0.16), bevel=0.037, mat_idx=MAT_CAST_STEEL)
        pivots.add_extruded_yz([(-3.02, 3.10), (-2.29, 3.10), (-2.39, 3.44), (-2.55, 3.52),
                               (-2.78, 3.52), (-2.91, 3.44)], x_center=x, thickness=0.54, mat_idx=MAT_CHASSIS_DARK)
        pivots.add_lathe([(0.124, -0.373), (0.14, -0.334), (0.14, 0.334), (0.124, 0.373)], axis="X",
                         center=(x, KINGPIN_Y, 3.37), segments=40, mat_idx=MAT_MACHINED_STEEL)
        for end in (x - 0.292, x + 0.292):
            _annulus(pivots, [(0.136, -0.046), (0.212, -0.046), (0.221, -0.029),
                             (0.221, 0.029), (0.212, 0.046), (0.136, 0.046)],
                     (end, KINGPIN_Y, 3.37), segments=32)
            for az in (0.8, 2.4, 4.0, 5.6):
                _fastener(pivots, (end, KINGPIN_Y + 0.185 * math.cos(az), 3.37 + 0.185 * math.sin(az)), 0.027)
        for dx in (-0.32, 0.32):
            for dy in (-0.31, 0.31):
                _fastener(pivots, (x + dx, KINGPIN_Y + dy, 3.21), 0.044, axis="Z")
    parts["trunnions"] = _part(pivots, "CN171_FifthWheelTrunnions", collection, root, materials, color, coupling=True)

    plate = MeshBuilder()
    # Leave the rear throat open down to the kingpin receiver. Viewed from +Y,
    # its flared cast horns lead to the round pocket and the two forged jaws.
    outside = _arc_xy(64, -244, 1.68, 80)
    pocket = _arc_xy(160, 380, 0.365, 28)
    profile = np.vstack((outside, [(-0.47, -1.43), (-0.32, -2.15)], pocket,
                         [(0.32, -2.15), (0.47, -1.43)]))
    _cast_plan(plate, profile, 3.34, 3.615, 0.036, MAT_CAST_STEEL)
    # The machined bearing pads stop short of each other. Their slots expose
    # the 25 mm-deep grease channel below the seating surface.
    pad_angles = np.linspace(133.0, 407.0, 19)
    for start, end in zip(pad_angles[:-1], pad_angles[1:]):
        outer = _arc_xy(start + 0.55, end - 0.55, 1.46, 5)
        inner = _arc_xy(end - 0.82, start + 0.82, 0.55, 5)
        _cast_plan(plate, np.vstack((outer, inner)), 3.608, 3.640, 0.007, MAT_MACHINED_STEEL)
    for deg in np.linspace(138.0, 405.0, 22):
        az = math.radians(deg)
        # Side-facing heads sit in individual cast bosses at the perimeter.
        base = np.array((1.635 * math.cos(az), KINGPIN_Y + 1.635 * math.sin(az), 3.479))
        outward = np.array((math.cos(az), math.sin(az), 0.0))
        plate.add_tube_span(base, base + outward * 0.060, 0.065, segments=18, mat_idx=MAT_CAST_STEEL)
        plate.add_tube_span(base + outward * 0.052, base + outward * 0.084, 0.045, segments=6,
                            mat_idx=MAT_MACHINED_STEEL, smooth=False)
    parts["fifth_wheel"] = _part(plate, "CN171_FifthWheelTurntable", collection, root, materials, color,
                                  "fifth_wheel_plate", coupling=True)

    for label, sign in SIDE_TAGS:
        jaws = MeshBuilder()
        angle = 0.0 if sign > 0 else 180.0
        jaw_outline = np.vstack((_arc_xy(angle - 76, angle + 76, 0.465, 23),
                                 _arc_xy(angle + 76, angle - 76, 0.195, 23)))
        _cast_plan(jaws, jaw_outline, 3.245, 3.505, 0.022, MAT_MACHINED_STEEL)
        jaws.add_multi_beveled_box((0.48 * sign, KINGPIN_Y - 0.115, 3.375), (0.30, 0.26, 0.20),
                                  bevel=0.041, mat_idx=MAT_CAST_STEEL)
        jaws.add_cylinder((0.51 * sign, KINGPIN_Y - 0.13, 3.385), 0.081, 0.077, 0.292, segments=28, mat_idx=MAT_MACHINED_STEEL)
        parts[f"jaw_{label}"] = _part(jaws, f"CN171_FifthWheelJaw_{label}", collection, root, materials, color,
                                      f"fifth_wheel_jaw_{label}", coupling=True)
    lever = MeshBuilder()
    lever.add_curved_tube([(-0.56, -2.90, 3.375), (-1.03, -3.01, 3.38), (-1.78, -3.06, 3.36),
                           (-2.19, -3.06, 3.38), (-2.56, -2.96, 3.41), (-2.70, -2.78, 3.455)],
                          0.032, radial_segments=16, mat_idx=MAT_MACHINED_STEEL)
    lever.add_tube_span((-2.70, -2.79, 3.455), (-2.73, -2.60, 3.47), 0.049, segments=20, mat_idx=MAT_SERVICE_HANDLE)
    lever.add_multi_beveled_box((-1.93, -3.05, 3.256), (0.19, 0.22, 0.29), bevel=0.029, mat_idx=MAT_CAST_STEEL)
    parts["fifth_wheel_release"] = _part(lever, "CN171_FifthWheelManualRelease", collection, root, materials, color, coupling=True)
    return parts


def _box_girder(mb, stations, sign, mat_idx):
    """Loft a continuously changing rounded box section in the longitudinal direction."""
    rings = []
    for y, x, z_bottom, z_top, width in stations:
        mid = (z_bottom + z_top) * 0.5
        radius = min(width, z_top - z_bottom) * 0.10
        inner_x, inner_z = width * 0.5 - radius, (z_top - z_bottom) * 0.5 - radius
        corners = []
        for sx, sz, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            for angle in (start, start + 45, start + 90):
                a = math.radians(angle)
                corners.append((sign * (x + sx * inner_x + radius * math.cos(a)), y,
                                mid + sz * inner_z + radius * math.sin(a)))
        rings.append(np.asarray(corners))
    mb.add_loft(rings, mat_idx=mat_idx)


def _build_trailer_spine(root, collection, materials):
    parts = {}
    color = (0.44, 0.58, 0.70, 1.0)
    for label, sign in SIDE_TAGS:
        rail = MeshBuilder()
        for z, width, height, material in ((2.48, 0.30, 0.92, MAT_CHASSIS_DARK), (2.98, 0.72, 0.14, MAT_CAST_STEEL),
                                            (1.98, 0.72, 0.14, MAT_CAST_STEEL)):
            rail.add_multi_beveled_box((sign * 1.56, 6.75, z), (width, 10.10, height), bevel=0.018, mat_idx=material)
        for y in (2.32, 3.44, 4.45, 5.55, 6.44, 7.45, 8.58, 9.38, 10.45, 11.53):
            for x in (1.39, 1.73):
                rail.add_multi_beveled_box((sign * x, y, 2.48), (0.25, 0.10, 0.90), bevel=0.018, mat_idx=MAT_CAST_STEEL)
                for z in (2.11, 2.83):
                    _fastener(rail, (sign * (x + 0.14), y, z), 0.039)
        parts[f"trailer_rail_{label}"] = _part(rail, f"CN171_TrailerSpine_{label}", collection, root, materials, color,
                                               f"trailer_spine_{label}", coupling=True)
    cross = MeshBuilder()
    for y in (3.82, 4.45, 5.95, 7.45, 8.95, 10.45, 11.65):
        cross.add_multi_beveled_box((0.0, y, 2.48), (3.55, 0.50, 0.74), bevel=0.054, mat_idx=MAT_CHASSIS_DARK)
        for x in (-1.25, 1.25):
            cross.add_multi_beveled_box((x, y - 0.261, 2.48), (0.54, 0.07, 0.48), bevel=0.025, mat_idx=MAT_CAST_STEEL)
            for dx in (-0.164, 0.164):
                for z in (2.33, 2.62):
                    _fastener(cross, (x + dx, y - 0.309, z), 0.037, axis="Y")
    cross.add_cylinder((0.0, 11.65, 3.05), 0.26, 0.26, 3.85, segments=32, axis="X", mat_idx=MAT_CAST_STEEL)
    parts["trailer_crossmembers"] = _part(cross, "CN171_TrailerCrossmembers", collection, root, materials, color, coupling=True)
    return parts


def _build_gooseneck(root, collection, materials):
    parts = _build_trailer_spine(root, collection, materials)
    color = (0.45, 0.66, 0.73, 1.0)
    bolster = MeshBuilder()
    bolster.add_multi_beveled_box((0.0, -2.60, 3.696), (3.84, 2.90, 0.192), bevel=0.047, mat_idx=MAT_MACHINED_STEEL)
    bolster.add_multi_beveled_box((0.0, -2.63, 4.005), (3.48, 2.53, 0.59), bevel=0.082, mat_idx=MAT_CAST_STEEL)
    for y in (-3.79, -3.25, -2.65, -2.05, -1.47):
        bolster.add_multi_beveled_box((1.75, y, 3.989), (0.18, 0.16, 0.45), bevel=0.022, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
        for z in (3.915, 4.115):
            _fastener(bolster, (1.85, y, z), 0.042, mirror_x=True)
    parts["kingpin_bolster"] = _part(bolster, "CN171_UpperCouplerSkidAndBolster", collection, root, materials, color,
                                      "kingpin_bolster", coupling=True)
    kingpin = MeshBuilder()
    kingpin.add_lathe([
        (0.194, -0.350), (0.230, -0.335), (0.240, -0.309), (0.240, -0.249),
        (0.218, -0.228), (0.213, -0.191), (0.213, 0.016), (0.237, 0.040),
        (0.240, 0.280), (0.228, 0.312), (0.202, 0.350),
    ], center=(0.0, KINGPIN_Y, 3.51), axis="Z", segments=56, mat_idx=MAT_MACHINED_STEEL)
    _annulus(kingpin, [(0.224, -0.064), (0.312, -0.064), (0.332, -0.04), (0.332, 0.04),
                      (0.312, 0.064), (0.224, 0.064)], (0.0, KINGPIN_Y, 3.695), axis="Z", segments=48)
    parts["kingpin"] = _part(kingpin, "CN171_ForgedKingpin", collection, root, materials, color, "kingpin_shaft", coupling=True)

    gooseneck_sections = [(-3.97, 1.32, 3.761, 4.25, 0.81), (-2.78, 1.32, 3.79, 4.38, 0.84),
                          (-1.48, 1.32, 3.76, 4.49, 0.87), (-0.40, 1.35, 3.76, 4.42, 0.86),
                          (0.39, 1.42, 3.28, 4.06, 0.84), (0.96, 1.53, 2.90, 3.48, 0.84),
                          (1.31, 1.56, 2.69, 3.111, 0.83), (2.03, 1.56, 2.38, 3.11, 0.86),
                          (2.69, 1.56, 2.12, 3.30, 0.87), (3.65, 1.56, 2.05, 3.58, 0.87),
                          (4.20, 1.56, 2.05, 3.57, 0.85)]
    neck = MeshBuilder()
    for label, sign in SIDE_TAGS:
        _box_girder(neck, gooseneck_sections, sign, MAT_CAST_STEEL)
        for a, b in zip(gooseneck_sections[:-1], gooseneck_sections[1:]):
            for height in (2, 3):
                edge_a = (sign * (a[1] + a[4] * 0.44), a[0], a[height])
                edge_b = (sign * (b[1] + b[4] * 0.44), b[0], b[height])
                neck.add_beam_span(edge_a, edge_b, 0.120, 0.082, mat_idx=MAT_MACHINED_STEEL)
        for y, x, z0, z1, w in gooseneck_sections[1:-1]:
            neck.add_multi_beveled_box((sign * (x + w * 0.52), y, (z0 + z1) * 0.5),
                                      (0.16, 0.13, (z1 - z0) * 0.87), bevel=0.025, mat_idx=MAT_CHASSIS_DARK)
            for z in (z0 + 0.145, z1 - 0.12):
                _fastener(neck, (sign * (x + w * 0.61), y, z), 0.041)
        knee = MeshBuilder()
        _box_girder(knee, [(0.80, 1.50, 2.77, 3.34, 0.62), (1.65, 1.55, 2.27, 3.08, 0.71),
                          (2.60, 1.56, 2.02, 3.12, 0.79), (3.60, 1.56, 2.04, 3.33, 0.80),
                          (4.20, 1.56, 2.07, 3.25, 0.71)], sign, MAT_CHASSIS_DARK)
        knee.add_extruded_yz([(1.03, 2.95), (2.28, 2.05), (3.98, 2.10), (4.14, 2.99),
                              (3.44, 3.47), (2.63, 3.27)], x_center=sign * 2.005, thickness=0.12, mat_idx=MAT_CAST_STEEL)
        for y, z in ((1.50, 2.81), (1.82, 2.67), (2.15, 2.45), (2.48, 2.36), (2.82, 2.34),
                     (3.18, 2.35), (3.55, 2.38), (3.85, 2.51), (2.70, 3.09), (3.06, 3.16), (3.44, 3.24), (3.80, 3.12)):
            _fastener(knee, (sign * 2.083, y, z), 0.052)
        parts[f"gooseneck_knee_{label}"] = _part(knee, f"CN171_GooseneckKnee_{label}", collection, root, materials, color,
                                                 f"gooseneck_knee_{label}", coupling=True)
    for y, z in ((-3.40, 4.05), (-2.05, 4.14), (-0.49, 4.05), (0.63, 3.51), (2.72, 2.94), (3.94, 3.16)):
        neck.add_multi_beveled_box((0.0, y, z), (2.90, 0.33, 0.38), bevel=0.045, mat_idx=MAT_CHASSIS_DARK)
        for x in (-0.90, 0.90):
            neck.add_multi_beveled_box((x, y, z + 0.184), (0.45, 0.51, 0.13), bevel=0.03, mat_idx=MAT_CAST_STEEL)
            for dx in (-0.12, 0.12):
                _fastener(neck, (x + dx, y, z + 0.26), 0.042, axis="Z")
    parts["gooseneck"] = _part(neck, "CN171_ContinuousTwinBoxGooseneck", collection, root, materials, color, coupling=True)
    return parts


def _build_lift_cylinders(root, bulkhead, collection, materials):
    parts = {}
    color = (0.64, 0.64, 0.32, 1.0)
    cylinders = MeshBuilder()
    for label, sign in SIDE_TAGS:
        lower = np.array((sign * 1.50, 1.65, 3.276))
        upper = np.array((sign * 1.68, 0.18, 6.60))
        for name, pin_center, parent, eye_name in (("lower", lower, root, "base"), ("upper", upper, bulkhead, "rod")):
            x, y, z = pin_center
            bracket = MeshBuilder()
            if name == "lower":
                bracket.add_multi_beveled_box((x, y + 0.04, z - 0.34), (1.04, 0.78, 0.20), bevel=0.043, mat_idx=MAT_CAST_STEEL)
            else:
                bracket.add_multi_beveled_box((x, y + 0.407, z), (0.95, 0.24, 0.56), bevel=0.049, mat_idx=MAT_CAST_STEEL)
            for d in (-0.335, 0.335):
                ear_x = x + d
                _annulus(bracket, [(0.110, -0.073), (0.207, -0.073), (0.225, -0.051), (0.225, 0.051),
                                   (0.207, 0.073), (0.110, 0.073)], (ear_x, y, z), segments=36)
                if name == "lower":
                    bracket.add_multi_beveled_box((ear_x, y + 0.02, z - 0.215), (0.146, 0.36, 0.175),
                                                  bevel=0.024, mat_idx=MAT_CAST_STEEL)
                else:
                    bracket.add_multi_beveled_box((ear_x, y + 0.238, z), (0.146, 0.242, 0.34),
                                                  bevel=0.026, mat_idx=MAT_CAST_STEEL)
                for k in (-1.0, 1.0):
                    _fastener(bracket, (x + d, y + k * 0.266 if name == "lower" else y + 0.301,
                                         z - 0.224 if name == "lower" else z + k * 0.191), 0.046,
                              axis="Z" if name == "lower" else "Y")
            parts[f"lift_{name}_bracket_{label}"] = _part(bracket, f"CN171_Lift{name.title()}ClevisPocket_{label}",
                                                            collection, parent, materials, color, f"lift_{name}_bracket_{label}", coupling=True)
            pin = MeshBuilder()
            pin.add_lathe([(0.124, -0.468), (0.157, -0.451), (0.157, -0.418), (0.109, -0.404),
                           (0.109, 0.403), (0.151, 0.418), (0.151, 0.444), (0.126, 0.462)],
                          center=pin_center, axis="X", segments=40, mat_idx=MAT_MACHINED_STEEL)
            parts[f"lift_{name}_pin_{label}"] = _part(pin, f"CN171_Lift{name.title()}CrossPin_{label}", collection,
                                                        parent, materials, color, f"lift_{name}_pin_{label}", coupling=True)
            eye = MeshBuilder()
            _annulus(eye, [(0.109, -0.123), (0.154, -0.123), (0.176, -0.099), (0.176, 0.099),
                           (0.154, 0.123), (0.109, 0.123)], pin_center, segments=44, mat_idx=MAT_CAST_STEEL)
            parts[f"lift_{eye_name}_eye_{label}"] = _part(eye, f"CN171_Lift{eye_name.title()}Eye_{label}", collection,
                                                           parent, materials, color, f"lift_{eye_name}_eye_{label}", coupling=True)

        travel = upper - lower
        direction = travel / np.linalg.norm(travel)
        stages = ((0.038, 0.49, 0.248, MAT_CHASSIS_DARK), (0.47, 0.77, 0.189, MAT_MACHINED_STEEL),
                  (0.75, 0.968, 0.126, MAT_CHROME_ROD))
        for start, end, radius, material in stages:
            a, b = lower + travel * start, lower + travel * end
            cylinders.add_tube_span(a, b, radius, segments=48, mat_idx=material)
            cylinders.add_tube_span(a, a + direction * 0.11, radius * 1.08, segments=40, mat_idx=MAT_CAST_STEEL)
            cylinders.add_tube_span(b - direction * 0.12, b + direction * 0.025, radius * 1.11, segments=44, mat_idx=MAT_MACHINED_STEEL)
            cylinders.add_tube_span(b + direction * 0.018, b + direction * 0.058, radius * 1.035, segments=40, mat_idx=MAT_SEAM)
        cylinders.add_tube_span(lower, lower + travel * 0.062, 0.147, segments=34, mat_idx=MAT_CAST_STEEL)
        cylinders.add_tube_span(upper - travel * 0.052, upper, 0.124, segments=34, mat_idx=MAT_MACHINED_STEEL)
        for t in (0.14, 0.42):
            mount = lower + travel * t + np.array([sign * 0.20, -0.02, 0.0])
            cylinders.add_cylinder(mount, 0.088, 0.082, 0.205, segments=16, axis="X", mat_idx=MAT_MACHINED_STEEL)
        cylinders.add_tube_span(lower + travel * 0.14 + [sign * 0.29, 0.04, 0.0],
                                lower + travel * 0.42 + [sign * 0.29, 0.04, 0.0], 0.042, segments=18, mat_idx=MAT_MACHINED_STEEL)
    parts["lift_cylinders"] = _part(cylinders, "CN171_TwinThreeStageLiftCylinders", collection, root, materials, color, coupling=True)
    return parts


def _jumper_height(u):
    return 3.88 + 0.57 * u + 0.64 * math.sin(math.pi * ((u + 0.055) ** 0.55 - 0.055 ** 0.55) /
                                             (1.055 ** 0.55 - 0.055 ** 0.55))


def _build_hydraulic_jumpers(root, collection, materials):
    hardware = MeshBuilder()
    hardware.add_multi_beveled_box((0.0, -4.85, 3.85), (1.73, 0.33, 0.51), bevel=0.046, mat_idx=MAT_CAST_STEEL)
    hardware.add_multi_beveled_box((0.0, 0.55, 4.45), (1.73, 0.32, 0.42), bevel=0.043, mat_idx=MAT_CAST_STEEL)
    for y, z, height in ((-4.90, 3.59, 0.86), (0.56, 4.04, 0.86)):
        for x in (-0.63, 0.63):
            hardware.add_multi_beveled_box((x, y, z), (0.25, 0.45, height), bevel=0.045, mat_idx=MAT_CHASSIS_DARK)
            foot_y = y + 0.10 if y < 0.0 else y
            foot_z = z - height * 0.5 + 0.043
            hardware.add_multi_beveled_box((x, foot_y, foot_z), (0.38, 0.30, 0.095), bevel=0.022, mat_idx=MAT_CAST_STEEL)
            for dx in (-0.139, 0.139):
                _fastener(hardware, (x + dx, foot_y, foot_z + 0.052), 0.032, axis="Z")
            for dx in (-0.065, 0.065):
                _fastener(hardware, (x + dx, y - 0.25, z + 0.11), 0.036, axis="Y")

    start, end = -4.68, 0.39
    length = end - start
    stations = np.linspace(0.0, 1.0, 15)
    for a, b in zip(stations[:-1], stations[1:]):
        for x in (-0.804, 0.804):
            hardware.add_beam_span((x, start + a * length, _jumper_height(a) - 0.10),
                                   (x, start + b * length, _jumper_height(b) - 0.10), 0.13, 0.092, mat_idx=MAT_CAST_STEEL)
        hardware.add_beam_span((0.0, start + a * length, _jumper_height(a) - 0.117),
                               (0.0, start + b * length, _jumper_height(b) - 0.117), 1.58, 0.055, mat_idx=MAT_CHASSIS_DARK)
    for t in (0.17, 0.39, 0.62, 0.85):
        y, z = start + t * length, _jumper_height(t) - 0.17
        hardware.add_multi_beveled_box((0.0, y, z), (2.75, 0.163, 0.13), bevel=0.026, mat_idx=MAT_CAST_STEEL)
        for x in (-1.20, 1.20):
            hardware.add_multi_beveled_box((x, y, z - 0.16), (0.24, 0.22, 0.35), bevel=0.038, mat_idx=MAT_CAST_STEEL)
            _fastener(hardware, (x, y, z + 0.07), 0.039, axis="Z")

    for sign in (-1.0, 1.0):
        for k, x0 in enumerate((0.329, 0.508, 0.684)):
            x = x0 * sign
            points = [(x, start + t * length, _jumper_height(t)) for t in np.linspace(0.0, 1.0, 129)]
            hardware.add_curved_tube(points, 0.048 - k * 0.003, radial_segments=14,
                                     corrugated_amp=0.007 if k != 1 else 0.0, corrugated_freq=0.5,
                                     mat_idx=MAT_HOSE_RUBBER if k != 1 else MAT_MACHINED_STEEL)
            for t in (0.0, 1.0):
                hardware.add_lathe([(0.058, -0.10), (0.074, -0.07), (0.074, -0.015),
                                    (0.061, 0.015), (0.063, 0.075), (0.052, 0.096)],
                                   center=(x, start + t * length, _jumper_height(t)), axis="Y", segments=12, mat_idx=MAT_MACHINED_STEEL)
            for t in (0.17, 0.62, 0.85):
                hardware.add_pipe_clamp((x, start + t * length, _jumper_height(t)), (0.0, 1.0, 0.0),
                                        0.053 - k * 0.003, width=0.048, mat_idx=MAT_CAST_STEEL,
                                        hardware_mat_idx=MAT_MACHINED_STEEL)

    for i, t in enumerate(np.linspace(0.006, 0.994, 22)):
        y, z = start + t * length, _jumper_height(t)
        pitch = math.atan2(_jumper_height(t + 0.004) - _jumper_height(t - 0.004), length * 0.008)
        for x in (-0.207, 0.207):
            hardware.add_multi_beveled_box((x, y, z), (0.080, 0.252, 0.174), bevel=0.022,
                                            rot_euler=(pitch, 0.0, 0.0), mat_idx=MAT_CAST_STEEL)
            _fastener(hardware, (math.copysign(0.255, x), y + 0.060, z + 0.018), 0.029)
        for dz in (-0.061, 0.061):
            hardware.add_multi_beveled_box((0.0, y, z + dz), (0.40, 0.078, 0.038), bevel=0.012,
                                            rot_euler=(pitch, 0.0, 0.0), mat_idx=MAT_MACHINED_STEEL if i % 2 == 0 else MAT_CAST_STEEL)
    return _part(hardware, "CN171_CouplingManifoldsHosesAndDragChain", collection, root, materials,
                 (0.84, 0.60, 0.25, 1.0), coupling=True)


# ---------------------------------------------------------------------------
# 1. TRACTOR RAILS, EQUIPMENT BAY AND RUNNING GEAR
# ---------------------------------------------------------------------------
def _add_axle_gear(mb):
    y = 0.0
    z = TIRE_OUTER_RADIUS
    mb.add_lathe([(0.18, -3.14), (0.29, -2.88), (0.29, -2.23), (0.238, -1.98),
                 (0.238, 1.98), (0.29, 2.23), (0.29, 2.88), (0.18, 3.14)],
                center=(0.0, y, z), segments=38, mat_idx=MAT_CHASSIS_DARK)
    mb.add_multi_beveled_box((0.0, y, z), (1.14, 0.97, 0.98), bevel=0.145, mat_idx=MAT_CAST_STEEL)
    mb.add_lathe([(0.28, -0.075), (0.38, -0.045), (0.395, 0.007), (0.36, 0.083)],
                center=(0.0, y - 0.44, z), axis="Y", segments=36, mat_idx=MAT_CAST_STEEL)
    for k in range(12):
        a = math.tau * k / 12
        _fastener(mb, (0.340 * math.cos(a), y - 0.530, z + 0.340 * math.sin(a)), 0.036, axis="Y")

    mb.add_multi_beveled_box((2.61, y, z), (0.54, 0.76, 0.86), bevel=0.12,
                            mat_idx=MAT_CAST_STEEL, mirror_x=True)
    mb.add_lathe([(0.14, -0.56), (0.216, -0.48), (0.223, -0.37), (0.19, -0.32), (0.19, 0.32),
                 (0.223, 0.37), (0.223, 0.47), (0.14, 0.56)], center=(2.61, y, z), axis="Z",
                segments=30, mat_idx=MAT_MACHINED_STEEL, mirror_x=True)
    for sy in (y - 0.22, y + 0.22):
        for sz in (z - 0.29, z + 0.29):
            _fastener(mb, (2.875, sy, sz), 0.043, mirror_x=True)

    for dy in (-0.36, 0.36):
        lower = np.array((2.24, y + dy, z + 0.15))
        upper = np.array((1.94, y + dy * 0.73, 2.69))
        delta = upper - lower
        mb.add_tube_span(lower, upper, 0.082, segments=24, mat_idx=MAT_CHROME_ROD, mirror_x=True)
        mb.add_tube_span(lower, lower + delta * 0.68, 0.111, segments=24, mat_idx=MAT_CAST_STEEL, mirror_x=True)
        mb.add_coil_spring(lower, upper, coil_radius=0.171, wire_radius=0.037, turns=6,
                           steps_per_turn=18, radial_segments=10, mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
        for point in (lower, upper):
            mb.add_cylinder(point, 0.222, 0.211, 0.104, segments=32, axis="Z", mat_idx=MAT_CAST_STEEL, mirror_x=True)
        mb.add_extruded_xz([(1.58, 2.38), (1.73, 2.34), (2.15, 2.58), (2.16, 2.78), (1.59, 2.78)],
                           y_center=upper[1], thickness=0.17, mat_idx=MAT_CAST_STEEL, mirror_x=True)
        for side_delta in (-0.11, 0.11):
            _fastener(mb, (2.167, upper[1] + side_delta, 2.665), 0.042, mirror_x=True)
        reservoir = (2.48, y + dy * 1.54, 2.13)
        mb.add_lathe([(0.069, -0.31), (0.102, -0.28), (0.102, -0.235), (0.093, -0.204),
                     (0.093, 0.204), (0.105, 0.236), (0.105, 0.277), (0.071, 0.302)],
                    center=reservoir, axis="Z", segments=28, mat_idx=MAT_CAST_STEEL, mirror_x=True)
        for h in (1.95, 2.26):
            mb.add_multi_beveled_box((2.33, reservoir[1], h), (0.41, 0.12, 0.105), bevel=0.025,
                                    mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
            _fastener(mb, (2.579, reservoir[1], h), 0.034, mirror_x=True)
        mb.add_curved_tube([(2.48, reservoir[1], 2.43), (2.46, reservoir[1], 2.52),
                            (2.36, upper[1], 2.56), (2.19, upper[1], 2.55), (2.12, upper[1], 2.49)],
                           0.027, radial_segments=12, mat_idx=MAT_HOSE_RUBBER, mirror_x=True)

    for swing_y, swing_z, anchor_y, anchor_z in ((-0.21, z - 0.18, 1.37, 2.03), (0.21, z + 0.26, 1.04, 2.52)):
        axle = np.array((2.18, y + swing_y, swing_z))
        rail = np.array((1.65, y + anchor_y, anchor_z))
        mb.add_beam_span(axle, rail, 0.208, 0.189, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
        mb.add_beam_span(axle + [0.06, 0.0, 0.045], rail + [0.06, 0.0, 0.045],
                         0.124, 0.11, mat_idx=MAT_CAST_STEEL, mirror_x=True)
        for point in (axle, rail):
            mb.add_cylinder(point, 0.145, 0.142, 0.285, segments=24, axis="X", mat_idx=MAT_CAST_STEEL, mirror_x=True)
            for offset in (-0.198, 0.198):
                mb.add_multi_beveled_box(point + [offset, -0.037, 0.03], (0.105, 0.33, 0.34), bevel=0.048,
                                        mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
                _fastener(mb, point + [offset * 1.32, 0.0, 0.0], 0.067, mirror_x=True)
            mb.add_cylinder(point, 0.069, 0.069, 0.523, segments=24, axis="X", mat_idx=MAT_MACHINED_STEEL, mirror_x=True)


def _add_front_steering(mb):
    y = AXLES_Y[0][1]
    z = TIRE_OUTER_RADIUS
    mb.add_tube_span((-2.61, y - 0.49, z - 0.06), (2.61, y - 0.49, z - 0.06), 0.117, segments=28, mat_idx=MAT_CAST_STEEL)
    mb.add_tube_span((0.76, y - 0.42, z + 0.15), (2.13, y - 0.42, z + 0.15), 0.151,
                     segments=30, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    mb.add_tube_span((2.06, y - 0.42, z + 0.15), (2.59, y - 0.42, z + 0.15), 0.087,
                     segments=28, mat_idx=MAT_CHROME_ROD, mirror_x=True)
    mb.add_extruded_yz([(y - 0.64, z - 0.25), (y - 0.67, z + 0.12), (y - 0.30, z + 0.39),
                        (y + 0.19, z + 0.29), (y + 0.12, z - 0.25)], x_center=2.59,
                       thickness=0.39, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    for offset in (-0.65, 0.65):
        mb.add_multi_beveled_box((offset, y - 0.45, z + 0.14), (0.29, 0.37, 0.34), bevel=0.065, mat_idx=MAT_CHASSIS_DARK)
        _fastener(mb, (offset, y - 0.647, z + 0.14), 0.078, axis="Y")


def build_chassis(
    root: bpy.types.Object,
    collection: bpy.types.Collection,
    materials: list[bpy.types.Material],
) -> dict[str, bpy.types.Object]:
    mb = MeshBuilder()

    # Tractor I-beams, continuous through the rear crossmember at Y = +0.15 m.
    # Web + top/bottom heavy flanges (real I-beam profile!)
    mb.add_box((1.52, -6.10, 2.38), (0.26, 12.50, 0.88), mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb.add_box((1.52, -6.10, 2.86), (0.68, 12.50, 0.14), mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
    mb.add_box((1.52, -6.10, 1.90), (0.68, 12.50, 0.14), mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    # Periodic vertical I-beam web stiffener ribs + flange bolt lines along entire tractor rail
    for y_rib in np.linspace(-11.8, -0.6, 19):
        mb.add_box((1.68, float(y_rib), 2.38), (0.24, 0.09, 0.82), mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
        mb.add_box((1.36, float(y_rib), 2.38), (0.24, 0.09, 0.82), mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb.add_bolt_line((1.88, -11.9, 2.86), (1.88, -0.5, 2.86), count=28, radius=0.030, height=0.04, axis="X", mat_idx=MAT_TRIM_LIGHT, mirror_x=True)

    # Heavy boxed crossmembers + front/mid armored belly skid pans
    for y in (-12.10, -11.15, -9.40, -7.70, -6.00, -4.25, -2.70, -1.20, -0.09):
        mb.add_multi_beveled_box((0.0, y, 2.36), (3.45, 0.48, 0.72), bevel=0.06, mat_idx=MAT_CHASSIS_DARK)
    mb.add_multi_beveled_box((0.0, -10.85, 1.78), (2.75, 2.65, 0.22), bevel=0.05, rot_euler=(-0.12, 0.0, 0.0), mat_idx=MAT_CHASSIS_DARK)
    # Heavy central transfer case & gearbox housing inside mid-belly
    mb.add_multi_beveled_box((0.0, -7.75, 2.15), (2.15, 2.85, 1.12), bevel=0.14, mat_idx=MAT_CHASSIS_DARK)
    for gy in (-8.8, -8.1, -7.4, -6.7):
        mb.add_box((0.0, gy, 2.15), (2.30, 0.12, 0.96), mat_idx=MAT_TRIM_LIGHT)

    # --- B. DENSELY PACKED 1-2 AXLE MID-BELLY BAY (Y = -9.45..-5.85, eliminating hollow void!) ---
    # 1. Layered outboard armored diesel fuel tanks with heavy mounting straps, filler necks & sight gauges
    mb.add_multi_beveled_box((2.78, -7.65, 2.32), (1.42, 3.25, 1.18), bevel=0.10, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb.add_multi_beveled_box((2.92, -7.65, 2.28), (1.28, 3.05, 0.96), bevel=0.08, mat_idx=MAT_CAB_ARMOR, mirror_x=True)
    # 4 heavy vertical clamping straps with bolted tension brackets across fuel tank
    for sy in (-8.85, -8.05, -7.25, -6.45):
        mb.add_box((3.56, sy, 2.30), (0.09, 0.14, 1.16), mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
        mb.add_box((2.85, sy, 1.70), (1.38, 0.14, 0.09), mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
    # Fuel filler cap & recessed inspection panel
    mb.add_cylinder((3.52, -8.55, 2.75), 0.14, 0.12, 0.18, segments=14, axis="X", mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
    mb.add_bolt_line((3.58, -9.05, 2.78), (3.58, -6.25, 2.78), count=12, radius=0.025, height=0.035, axis="X", mat_idx=MAT_TRIM_LIGHT, mirror_x=True)

    # Reinforced battery cabinet with bay access doors above the fuel tanks.
    mb.add_multi_beveled_box((2.88, -7.65, 3.30), (1.25, 3.15, 0.72), bevel=0.07, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    for ly in np.linspace(-7.58, -6.35, 7):
        mb.add_box((3.53, float(ly), 3.30), (0.08, 0.11, 0.52), mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
    mb.add_recessed_hatch((3.51, -8.45, 3.30), (1.35, 0.59), depth=0.105, mat_idx=MAT_CAB_ARMOR,
                          seam_mat_idx=MAT_SEAM, hardware_mat_idx=MAT_MACHINED_STEEL, mirror_x=True)
    mb.add_recessed_hatch((3.56, -7.61, 2.294), (0.48, 0.46), depth=0.082, mat_idx=MAT_CAST_STEEL,
                          seam_mat_idx=MAT_SEAM, hardware_mat_idx=MAT_MACHINED_STEEL, mirror_x=True)

    # 3. Twin pressurized cylindrical air-brake & hydraulic accumulator tanks tucked under inner belly
    for tz in (1.76, 2.18):
        mb.add_cylinder((2.05, -7.65, tz), 0.21, 0.21, 2.65, segments=18, axis="Y", mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
        for by in (-8.55, -6.75):
            mb.add_cylinder((2.05, by, tz), 0.24, 0.24, 0.12, segments=16, axis="Y", mat_idx=MAT_CHASSIS_DARK, mirror_x=True)

    # 4. Longitudinal hydraulic rigid plumbing manifolds running through mid-belly
    for idx_p, pz in enumerate((1.95, 2.12, 2.29)):
        mb.add_curved_tube(
            [
                (1.92 + idx_p * 0.08, -10.8, pz + 0.15),
                (2.15 + idx_p * 0.08, -9.2, pz),
                (2.15 + idx_p * 0.08, -6.0, pz),
                (1.95 + idx_p * 0.08, -4.4, pz + 0.25),
            ],
            radius=0.048,
            radial_segments=10,
            mat_idx=MAT_HOSE_RUBBER if idx_p == 1 else MAT_TRIM_LIGHT,
            mirror_x=True,
        )

    _add_front_steering(mb)

    # Heavy driveshafts & U-joints connecting transfer case to Axles 1, 2, 3
    mb.add_tube_span((0.0, -11.15, TIRE_OUTER_RADIUS + 0.06), (0.0, -7.75, 2.02), 0.135, segments=14, mat_idx=MAT_TRIM_LIGHT)
    mb.add_tube_span((0.0, -7.75, 2.02), (0.0, -4.25, TIRE_OUTER_RADIUS + 0.06), 0.145, segments=14, mat_idx=MAT_TRIM_LIGHT)
    mb.add_tube_span((0.0, -4.25, TIRE_OUTER_RADIUS + 0.06), (0.0, -1.20, TIRE_OUTER_RADIUS + 0.06), 0.135, segments=14, mat_idx=MAT_TRIM_LIGHT)

    chassis_obj = mb.build_object(
        "CN171_ChassisAndSuspension",
        collection=collection,
        parent=root,
        materials=materials,
        viewport_color=(0.24, 0.30, 0.38, 1.0),
    )
    chassis_obj["cn171_coupling"] = True
    axle_builder = MeshBuilder()
    _add_axle_gear(axle_builder)
    axle_mesh = axle_builder.build_mesh("CN171_SharedAxleAndSuspension_Mesh", materials=materials)
    axles = []
    for name, y, _ in AXLES_Y:
        axle = instantiate_mesh(
            axle_mesh, name=f"RunningGear_{name}", location=(0.0, y, 0.0),
            rotation_euler=(0.0, 0.0, math.pi if y > 0.0 else 0.0), collection=collection,
            parent=root, viewport_color=(0.22, 0.29, 0.35, 1.0),
        )
        axles.append(axle)
    return {"chassis": chassis_obj, "axles": axles}


# ---------------------------------------------------------------------------
# 2. CRASH ROLLER, ARMORED CAB, DUMP BED AND WHEELS
# ---------------------------------------------------------------------------
def _wrapped_wear_block(mb, center, x, angle, half_width, half_angle, lead, root_radius, crown_radius, mat_idx):
    """Form a tapered tread or roller tooth conformal to the barrel beneath it."""
    outline = np.array([(-1.0, 0.0), (-0.72, -0.75), (-0.38, -1.0), (0.62, -0.93), (1.0, -0.59),
                        (1.0, 0.57), (0.58, 0.96), (-0.46, 1.0), (-0.78, 0.65)])
    height = crown_radius - root_radius
    sections = []
    for fraction, width, length in ((0.0, 0.98, 0.96), (0.16, 1.0, 1.0), (0.69, 0.94, 0.89),
                                    (0.90, 0.89, 0.79), (1.0, 0.79, 0.69)):
        axial = x + outline[:, 0] * half_width * width
        theta = angle + outline[:, 1] * half_angle * length + outline[:, 0] * lead
        radius = root_radius + height * fraction
        sections.append(np.column_stack((axial, radius * np.cos(theta), radius * np.sin(theta))) + center)
    mb.add_loft(sections, mat_idx=mat_idx)


def _arc_section(mb, profile, center, angle_start, angle_end, segments, mat_idx, *, mirror_x=False):
    """Sweep a closed radial profile through a finite arc around X."""
    radial = np.asarray(profile)
    rings = [np.column_stack((radial[:, 1], radial[:, 0] * math.cos(t), radial[:, 0] * math.sin(t))) + center
             for t in np.linspace(angle_start, angle_end, segments + 1)]
    mb.add_loft(rings, mat_idx=mat_idx, mirror_x=mirror_x)


def _roller_tooth(mb, center, x, angle, width, stagger, crown_radius, mat_idx):
    # Molded interlocks alternate across the axle. A shallow crown and a wide
    # heel keep the chamfer across the corner of the forged tooth readable.
    outline = np.array([(-1.0, -0.56), (-0.70, -0.56), (-0.70, -0.96), (0.55, -0.96),
                        (0.86, -0.76), (0.86, -0.23), (1.0, -0.23), (1.0, 0.61),
                        (0.78, 0.86), (0.19, 0.86), (-0.02, 1.0), (-0.67, 1.0), (-1.0, 0.74)])
    rings = []
    for radius, x_scale, angular_scale in ((0.508, 1.012, 1.00), (0.546, 1.0, 1.0),
                                           (crown_radius - 0.014, 0.975, 0.955), (crown_radius, 0.924, 0.88)):
        axial = x + outline[:, 0] * width * x_scale
        theta = angle + outline[:, 1] * 0.168 * angular_scale + outline[:, 0] * stagger
        rings.append(np.column_stack((axial, radius * np.cos(theta), radius * np.sin(theta))) + center)
    mb.add_loft(rings, mat_idx=mat_idx)


def _build_crash_roller(root, collection, materials):
    steel, bright = MAT_CAST_STEEL, MAT_MACHINED_STEEL
    mb = MeshBuilder()
    y, z = -12.745, 2.38
    center = np.array((0.0, y, z))
    mb.add_lathe([
        (0.31, -3.42), (0.40, -3.36), (0.46, -3.26), (0.49, -3.15), (0.51, -2.99),
        (0.53, -2.76), (0.540, -2.60), (0.540, -0.45), (0.527, -0.36), (0.527, 0.36),
        (0.540, 0.45), (0.540, 2.60), (0.53, 2.76), (0.51, 2.99), (0.49, 3.15),
        (0.46, 3.26), (0.40, 3.36), (0.31, 3.42),
    ], center=center, segments=96, mat_idx=steel)
    # Long cast interlocks are staggered so the assembly reads as one drum.
    for row, x in enumerate((-2.59, -1.92, -1.25, -0.62, 0.0, 0.62, 1.25, 1.92, 2.59)):
        for k in range(14):
            angle = math.tau * (k + 0.47 * (row % 2)) / 14
            _roller_tooth(mb, center, x, angle, 0.322 if row != 4 else 0.215, 0.035 * (-1) ** row,
                           0.582 if row % 2 else 0.596, steel if (k + row) % 4 else MAT_CAB_ARMOR)
    for x in (0.31, 2.985):
        for start_deg, stop_deg in ((8, 178), (188, 358)):
            collar = [(0.481, -0.112), (0.535, -0.112), (0.562, -0.080), (0.572, -0.036),
                      (0.572, 0.036), (0.562, 0.080), (0.535, 0.112), (0.481, 0.112)]
            _arc_section(mb, collar, (x, y, z), math.radians(start_deg), math.radians(stop_deg),
                         36, steel, mirror_x=True)
        for k in range(8):
            angle = math.tau * (k + 0.5) / 8
            on_ring = np.array((x, y + 0.548 * math.cos(angle), z + 0.548 * math.sin(angle)))
            mb.add_multi_beveled_box(on_ring, (0.14, 0.10, 0.105), bevel=0.024,
                                    rot_euler=(angle - math.pi / 2, 0.0, 0.0), mat_idx=steel, mirror_x=True)
            for dx in (-0.092, 0.092):
                _fastener(mb, on_ring + [dx, 0.0, 0.0], 0.036, mirror_x=True)
    mb.add_lathe([(0.23, -0.22), (0.34, -0.19), (0.397, -0.13), (0.397, 0.16), (0.36, 0.22), (0.26, 0.26)],
                 center=(3.48, y, z), segments=64, mat_idx=steel, mirror_x=True)
    mb.add_lathe([(0.24, -0.25), (0.263, -0.23), (0.263, 0.185), (0.245, 0.22), (0.182, 0.254)],
                 center=(3.79, y, z), segments=48, mat_idx=bright, mirror_x=True)
    for k in range(14):
        angle = math.tau * k / 14
        _fastener(mb, (3.736, y + 0.325 * math.cos(angle), z + 0.325 * math.sin(angle)), 0.037, mirror_x=True)

    # Forged roller cheeks, full-width tie box and outboard ladder wing carrier.
    mb.add_multi_beveled_box((0.0, -12.04, 2.43), (7.24, 0.43, 0.69), bevel=0.10, mat_idx=MAT_CHASSIS_DARK)
    cheek = [(y - 0.31, 2.05), (y - 0.31, 2.56), (-12.89, 2.82), (-12.22, 2.95),
             (-11.88, 2.86), (-11.89, 2.19), (-12.34, 1.99)]
    mb.add_extruded_yz(cheek, x_center=3.85, thickness=0.62, mat_idx=steel, mirror_x=True)
    mb.add_extruded_yz(cheek, x_center=4.175, thickness=0.16, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb.add_multi_beveled_box((4.20, -12.79, 2.49), (0.44, 0.51, 0.56), bevel=0.067, mat_idx=steel, mirror_x=True)
    mb.add_multi_beveled_box((4.43, -12.90, 2.57), (0.40, 0.25, 0.224), bevel=0.032, mat_idx=steel)
    mb.add_extruded_xz([(3.95, 2.58), (4.58, 2.62), (4.49, 2.415), (4.20, 2.38)],
                      y_center=-12.88, thickness=0.153, mat_idx=steel)
    for py, pz in ((-12.77, 2.68), (-12.40, 2.72), (-12.10, 2.67), (-12.14, 2.30), (-12.58, 2.16)):
        _fastener(mb, (4.278, py, pz), 0.060, mirror_x=True)
    for x in (1.58, 2.92):
        mb.add_extruded_yz([(y - 0.11, 2.24), (y + 0.16, 1.99), (-11.43, 2.09),
                            (-11.42, 2.86), (y + 0.16, 2.72)], x_center=x, thickness=0.34, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
        for py in (-12.62, -12.25, -11.81, -11.50):
            _fastener(mb, (x + 0.192, py, 2.55), 0.055, mirror_x=True)

    mb.add_tube_span((1.03, -12.36, 2.63), (1.03, -11.42, 2.65), 0.174, segments=44, mat_idx=steel, mirror_x=True)
    mb.add_tube_span((1.03, -12.73, 2.63), (1.03, -12.30, 2.63), 0.094, segments=38, mat_idx=MAT_CHROME_ROD, mirror_x=True)
    for py in (-12.37, -11.47):
        mb.add_cylinder((1.03, py, 2.63), 0.198, 0.197, 0.14, segments=36, axis="Y", mat_idx=bright, mirror_x=True)
    mb.add_lathe([(0.06, -0.44), (0.115, -0.39), (0.13, -0.34), (0.13, 0.30), (0.115, 0.37), (0.057, 0.42)],
                 center=(1.29, -11.91, 2.937), segments=36, axis="Y", mat_idx=steel, mirror_x=True)
    for py in (-12.13, -11.69):
        mb.add_pipe_clamp((1.29, py, 2.937), (0.0, 1.0, 0.0), 0.131, width=0.085,
                          mat_idx=MAT_CHASSIS_DARK, hardware_mat_idx=bright, mirror_x=True)
        mb.add_multi_beveled_box((1.29, py, 2.777), (0.45, 0.13, 0.08), bevel=0.022, mat_idx=steel, mirror_x=True)
    for x, h in ((2.23, 0.074), (2.46, 0.062), (2.71, 0.057)):
        route = [(x - 0.18, -11.79, 3.11), (x, -12.14, 3.18), (x + 0.10, -12.43, 3.05),
                 (x + 0.14, -12.65, 2.902), (x + 0.16, -12.77, 2.66), (x + 0.11, -12.80, 2.505)]
        sections = [np.array(a) * (1 - t) + np.array(b) * t for a, b in zip(route[:-1], route[1:])
                    for t in np.linspace(0.0, 1.0, 15, endpoint=False)] + [route[-1]]
        mb.add_curved_tube(sections, h, radial_segments=16, corrugated_amp=h * 0.13, corrugated_freq=0.5,
                           mat_idx=MAT_HOSE_RUBBER, mirror_x=True)
        mb.add_pipe_clamp(route[2], np.subtract(route[3], route[1]), h * 1.06, width=0.065,
                          mat_idx=steel, hardware_mat_idx=bright, mirror_x=True)
        mb.add_tube_span(route[-2], route[-1], h * 1.32, segments=12, mat_idx=bright, mirror_x=True)
    mb.add_multi_beveled_box((0.0, -12.38, 1.816), (5.97, 0.79, 0.235), bevel=0.054,
                            rot_euler=(0.31, 0.0, 0.0), mat_idx=MAT_CHASSIS_DARK)
    for x in np.linspace(-2.65, 2.65, 11):
        mb.add_multi_beveled_box((x, -12.405, 1.719), (0.14, 0.70, 0.105), bevel=0.023,
                                rot_euler=(0.31, 0.0, 0.0), mat_idx=steel)
        for py, pz in ((-12.726, 1.821), (-12.14, 1.997)):
            _fastener(mb, (x, py, pz), 0.046, axis="Z")
    mb.add_multi_beveled_box((2.03, -12.69, 1.968), (0.48, 0.48, 0.48), bevel=0.07, mat_idx=steel, mirror_x=True)
    mb.add_d_shackle((2.03, -12.95, 1.91), direction=(0.0, -0.50, -0.866), radius=0.222, length=0.365,
                     rod_radius=0.065, mat_idx=MAT_SERVICE_HANDLE, pin_mat_idx=bright, mirror_x=True)

    roller = _part(mb, "CN171_ForgedCrashRollerAndBuffer", collection, root, materials, (0.34, 0.63, 0.67, 1.0))
    roller["cn171_coupling_obstruction"] = True
    return roller


def _add_nose_glacis(mb):
    angle = 0.465
    x_edges = (-3.57, -2.45, -1.22, 1.22, 2.45, 3.57)
    for row, (y, z, depth) in enumerate(((-12.06, 4.03, 0.52), (-11.584, 4.267, 0.516), (-11.102, 4.509, 0.50))):
        mb.add_multi_beveled_box((0.0, y + 0.025, z - 0.073), (7.14, depth + 0.038, 0.126),
                                bevel=0.030, rot_euler=(angle, 0.0, 0.0), mat_idx=MAT_SEAM)
        for j, (a, b) in enumerate(zip(x_edges[:-1], x_edges[1:])):
            x = (a + b) * 0.5
            material = MAT_CAB_ARMOR if (row + j) % 3 else MAT_CAST_STEEL
            mb.add_multi_beveled_box((x, y, z), (b - a - 0.024, depth, 0.102), bevel=0.024,
                                    rot_euler=(angle, 0.0, 0.0), mat_idx=material)
            for fastener_x in (a + 0.105, b - 0.105):
                _fastener(mb, (fastener_x, y - 0.069, z + 0.020), 0.034, axis="Z")
    for line_x in (-2.72, 2.72):
        mb.add_multi_beveled_box((line_x, -11.67, 4.315), (0.22, 1.15, 0.11), bevel=0.031,
                                rot_euler=(angle, 0.0, 0.0), mat_idx=MAT_CHASSIS_DARK)


def _add_rear_engine_armor(mb):
    # The engine enclosure ends ahead of the coupling swept envelope.
    profile = [(-5.55, 3.12), (-4.32, 3.12), (-4.23, 3.79), (-4.39, 4.82), (-5.55, 5.80)]
    mb.add_extruded_yz(profile, x_center=1.94, thickness=2.04, mat_idx=MAT_CAB_ARMOR, mirror_x=True)
    central = [(-5.55, 3.12), (-5.05, 3.12), (-5.05, 4.37), (-4.82, 5.16), (-5.55, 5.80)]
    mb.add_extruded_yz(central, x_center=0.0, thickness=1.87, mat_idx=MAT_CAB_ARMOR)
    for y, z, length in ((-5.300, 5.622, 0.56), (-4.895, 5.280, 0.474), (-4.550, 4.988, 0.382)):
        for x in (-2.19, -0.74, 0.74, 2.19):
            mb.add_multi_beveled_box((x, y, z), (1.422, length, 0.112), bevel=0.035,
                                    rot_euler=(-0.705, 0.0, 0.0), mat_idx=MAT_CAST_STEEL)
            for dx in (-0.591, 0.591):
                _fastener(mb, (x + dx, y + 0.03, z + 0.070), 0.036, axis="Z")
    for x in (-1.67, 1.67):
        mb.add_multi_beveled_box((x, -4.270, 4.134), (1.41, 0.131, 0.66), bevel=0.035, mat_idx=MAT_SEAM)
        for z in (3.91, 4.011, 4.112, 4.213, 4.314):
            mb.add_multi_beveled_box((x, -4.17, z), (1.29, 0.169, 0.055), bevel=0.012,
                                    rot_euler=(0.26, 0.0, 0.0), mat_idx=MAT_CAST_STEEL)
    mb.add_recessed_hatch((2.957, -4.91, 4.51), (0.85, 0.77), depth=0.115, mat_idx=MAT_CAB_ARMOR,
                          seam_mat_idx=MAT_SEAM, hardware_mat_idx=MAT_MACHINED_STEEL, mirror_x=True)


def _add_cab_side_armor(mb):
    # A dark continuous backing is visible through the 24 mm panel joints.
    mb.add_multi_beveled_box((3.981, -7.933, 3.83), (0.15, 4.49, 1.28), bevel=0.038, mat_idx=MAT_SEAM, mirror_x=True)
    y_edges = (-10.24, -8.63, -6.62, -5.63)
    for i, (front, back) in enumerate(zip(y_edges[:-1], y_edges[1:])):
        y = (front + back) * 0.5
        length = back - front - 0.025
        mb.add_multi_beveled_box((4.067, y, 3.82), (0.21, length, 1.23), bevel=0.051,
                                mat_idx=MAT_CAB_ARMOR if i != 2 else MAT_CAST_STEEL, mirror_x=True)
        mb.add_multi_beveled_box((4.093, y, 3.17), (0.15, length, 0.24), bevel=0.035, mat_idx=MAT_CAST_STEEL, mirror_x=True)
        for z in (3.24, 4.35):
            for sy in np.linspace(front + 0.118, back - 0.118, max(3, round(length / 0.31))):
                _fastener(mb, (4.177, sy, z), 0.036, mirror_x=True)
    mb.add_recessed_hatch((4.168, -9.455, 3.853), (1.15, 0.83), depth=0.106, mat_idx=MAT_CAB_ARMOR,
                          seam_mat_idx=MAT_SEAM, hardware_mat_idx=MAT_MACHINED_STEEL, mirror_x=True)
    mb.add_recessed_hatch((4.167, -6.093, 3.827), (0.72, 0.84), depth=0.104, mat_idx=MAT_CAST_STEEL,
                          seam_mat_idx=MAT_SEAM, hardware_mat_idx=MAT_MACHINED_STEEL, mirror_x=True)
    # Slats sit in a dark pocket instead of being drawn across the door face.
    mb.add_multi_beveled_box((4.201, -7.62, 3.815), (0.087, 1.55, 0.85), bevel=0.026, mat_idx=MAT_SEAM, mirror_x=True)
    for sy in (-8.37, -6.87):
        mb.add_multi_beveled_box((4.273, sy, 3.815), (0.161, 0.11, 0.92), bevel=0.021, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    for k in range(9):
        mb.add_multi_beveled_box((4.256, -7.62, 3.455 + k * 0.090), (0.123, 1.407, 0.048), bevel=0.011,
                                rot_euler=(0.0, 0.44, 0.0), mat_idx=MAT_CAST_STEEL, mirror_x=True)
    for z in (3.014, 3.115):
        mb.add_curved_tube([(4.03, -10.53, z + 0.21), (4.158, -10.21, z), (4.216, -9.77, z),
                            (4.218, -6.91, z), (4.151, -6.28, z + 0.026), (4.041, -5.94, z + 0.227)],
                           0.040, radial_segments=20, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    for y in (-9.81, -8.43, -7.13):
        mb.add_multi_beveled_box((4.116, y, 3.064), (0.22, 0.157, 0.31), bevel=0.033,
                                mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
        for z in (3.014, 3.115):
            mb.add_pipe_clamp((4.217, y, z), (0, 1, 0), 0.041, width=0.052, mount_normal=(1, 0, 0),
                              mat_idx=MAT_CAST_STEEL, hardware_mat_idx=MAT_MACHINED_STEEL, mirror_x=True)


def _worklight(mb, x, y, z, *, downward=False):
    if downward:
        mb.add_multi_beveled_box((x, y, z), (0.64, 0.44, 0.20), bevel=0.065, mat_idx=MAT_CAST_STEEL)
        mb.add_multi_beveled_box((x, y, z - 0.111), (0.50, 0.31, 0.052), bevel=0.029, mat_idx=MAT_HEADLAMP)
        for lateral in (-0.22, -0.073, 0.073, 0.22):
            mb.add_tube_span((x + lateral, y - 0.214, z - 0.151), (x + lateral, y + 0.217, z - 0.151),
                             0.014, segments=12, mat_idx=MAT_CAST_STEEL)
        return
    mb.add_multi_beveled_box((x, y, z), (0.64, 0.30, 0.32), bevel=0.058, mat_idx=MAT_CAST_STEEL)
    mb.add_multi_beveled_box((x, y - 0.150, z), (0.52, 0.072, 0.23), bevel=0.031, mat_idx=MAT_SEAM)
    for led in (-0.167, 0.0, 0.167):
        mb.add_multi_beveled_box((x + led, y - 0.190, z), (0.133, 0.034, 0.142), bevel=0.017, mat_idx=MAT_HEADLAMP)
    for h in (-0.108, 0.108):
        mb.add_tube_span((x - 0.305, y - 0.222, z + h), (x + 0.305, y - 0.222, z + h), 0.023,
                         segments=12, mat_idx=MAT_CAST_STEEL)
    for dx in (-0.253, -0.084, 0.084, 0.253):
        mb.add_tube_span((x + dx, y - 0.231, z - 0.131), (x + dx, y - 0.231, z + 0.131), 0.013,
                         segments=12, mat_idx=MAT_CAST_STEEL)


def _add_roof_equipment(mb):
    mb.add_multi_beveled_box((0.0, -7.75, 6.087), (5.85, 3.35, 0.20), bevel=0.051, mat_idx=MAT_CHASSIS_DARK)
    mb.add_multi_beveled_box((1.55, -7.45, 6.322), (1.95, 2.15, 0.38), bevel=0.090, mat_idx=MAT_CAB_ARMOR)
    mb.add_lathe([(0.59, -0.057), (0.62, -0.037), (0.62, 0.043), (0.556, 0.065)], center=(1.55, -7.45, 6.55),
                 axis="Z", segments=44, mat_idx=MAT_CAST_STEEL)
    for fx in (-2.18, -0.83):
        mb.add_multi_beveled_box((fx, -7.65, 6.35), (0.30, 2.28, 0.44), bevel=0.065, mat_idx=MAT_CAB_ARMOR)
    for y in (-8.23, -7.08):
        x = -1.50
        mb.add_cylinder((x, y, 6.27), 0.565, 0.565, 0.15, segments=44, mat_idx=MAT_SEAM)
        _annulus(mb, [(0.465, -0.15), (0.550, -0.15), (0.578, -0.11), (0.578, 0.123),
                      (0.548, 0.165), (0.465, 0.165)], (x, y, 6.459), axis="Z", segments=56)
        mb.add_lathe([(0.12, -0.10), (0.145, -0.063), (0.145, 0.034), (0.105, 0.075)], center=(x, y, 6.422),
                     axis="Z", segments=32, mat_idx=MAT_MACHINED_STEEL)
        for k in range(7):
            angle = math.tau * k / 7
            blade = []
            for radius, sweep, half_length, height in ((0.126, 0, 0.052, 0.0), (0.25, 0.035, 0.084, 0.014),
                                                       (0.384, 0.125, 0.094, 0.031), (0.438, 0.177, 0.060, 0.043)):
                a = angle + sweep
                radial, tangent = np.array((math.cos(a), math.sin(a), 0.0)), np.array((-math.sin(a), math.cos(a), 0.0))
                p = np.array((x, y, 6.418 + height)) + radial * radius
                blade.append(np.asarray([p - tangent * half_length + [0, 0, -0.030], p + tangent * half_length,
                                         p + tangent * half_length + [0, 0, 0.028], p - tangent * half_length + [0, 0, -0.003]]))
            mb.add_loft(blade, mat_idx=MAT_MACHINED_STEEL)
        for dy in np.linspace(-0.418, 0.418, 13):
            width = 2 * math.sqrt(0.486 ** 2 - dy ** 2)
            mb.add_multi_beveled_box((x, y + dy, 6.632), (width, 0.032, 0.040), bevel=0.009,
                                    rot_euler=(0.32, 0.0, 0.0), mat_idx=MAT_CAST_STEEL)
        for deg in (45, 135, 225, 315):
            a = math.radians(deg)
            _fastener(mb, (x + 0.519 * math.cos(a), y + 0.519 * math.sin(a), 6.635), 0.033, axis="Z")

    mb.add_multi_beveled_box((0.0, -10.42, 6.055), (5.4, 0.24, 0.16), bevel=0.035, mat_idx=MAT_CHASSIS_DARK)
    for x in (-2.23, -0.76, 0.76, 2.23):
        _worklight(mb, x, -10.53, 6.133)
    for x, y, z_top in ((-2.91, -5.88, 8.04), (2.61, -6.16, 7.44)):
        mb.add_multi_beveled_box((x, y, 6.128), (0.29, 0.32, 0.124), bevel=0.032, mat_idx=MAT_CAST_STEEL)
        mb.add_lathe([(0.076, -0.11), (0.116, -0.075), (0.116, 0.006), (0.073, 0.039), (0.073, 0.13)],
                    center=(x, y, 6.275), axis="Z", segments=24, mat_idx=MAT_CAST_STEEL)
        mb.add_coil_spring((x, y, 6.37), (x, y + 0.045, 6.68), coil_radius=0.047, wire_radius=0.011,
                           turns=6, steps_per_turn=13, radial_segments=8, mat_idx=MAT_MACHINED_STEEL)
        mb.add_curved_tube([(x, y + .030, 6.38), (x, y + .073, 6.73), (x + 0.016, y + 0.19, z_top)],
                           0.018, radial_segments=12, mat_idx=MAT_MACHINED_STEEL)


def _add_cockpit_details(mb):
    for x in (-1.65, 1.65):
        mb.add_multi_beveled_box((x, -8.61, 5.587), (0.63, 0.202, 0.092), bevel=0.022, mat_idx=MAT_COCKPIT_DARK)
        mb.add_multi_beveled_box((x, -8.61, 5.532), (0.504, 0.137, 0.029), bevel=0.011, mat_idx=MAT_CABIN_DOME)
        for dx in (-0.33, 0.33):
            mb.add_curved_tube([(x + dx, -8.84, 4.56), (x + dx, -8.09, 4.56), (x + dx, -7.846, 4.81),
                                (x + dx, -7.85, 5.57), (x + dx * 0.81, -7.83, 5.69)],
                               0.032, radial_segments=16, mat_idx=MAT_CAST_STEEL)
            mb.add_multi_beveled_box((x + dx * 1.47, -8.30, 5.002), (0.17, 0.52, 0.11), bevel=0.039,
                                    mat_idx=MAT_COCKPIT_DARK)
        for z in (4.99, 5.15, 5.33, 5.51):
            mb.add_multi_beveled_box((x, -8.10, z), (0.565, 0.345, 0.11), bevel=0.036, mat_idx=MAT_COCKPIT_DARK)
        for d in (-0.42, 0.0, 0.42):
            mb.add_multi_beveled_box((x + d, -9.764, 5.018), (0.35, 0.46, 0.068), bevel=0.021,
                                    rot_euler=(-0.25, 0.0, 0.0), mat_idx=MAT_CAST_STEEL)
            mb.add_multi_beveled_box((x + d, -9.674, 5.06), (0.253, 0.148, 0.026), bevel=0.015,
                                    rot_euler=(-0.25, 0.0, 0.0), mat_idx=MAT_CONSOLE_GLOW)
            for n in range(4):
                mb.add_cylinder((x + d - 0.1 + n * 0.067, -9.9, 5.078), 0.022, 0.022, 0.027,
                                segments=12, mat_idx=MAT_TRIM_LIGHT)
    _annulus(mb, [(0.206, -0.045), (0.273, -0.045), (0.295, -0.022), (0.295, 0.022),
                  (0.273, 0.045), (0.206, 0.045)], (1.65, -9.010, 5.08), axis="Y", segments=48, mat_idx=MAT_COCKPIT_DARK)
    mb.add_cylinder((1.65, -9.0, 5.08), 0.085, 0.085, 0.111, segments=24, axis="Y", mat_idx=MAT_CAST_STEEL)
    for theta in (0.30, 2.84, 4.72):
        mb.add_beam_span((1.65, -9.016, 5.08), (1.65 + 0.237 * math.cos(theta), -9.016, 5.08 + 0.237 * math.sin(theta)),
                         0.051, 0.043, mat_idx=MAT_CAST_STEEL)


def _add_front_fenders(mb):
    yz = [(-12.74, 2.56), (-12.56, 3.17), (-11.88, 3.55), (-10.35, 3.55), (-9.52, 2.95),
          (-9.52, 2.68), (-10.42, 3.25), (-11.82, 3.25), (-12.37, 2.87), (-12.43, 2.56)]
    mb.add_extruded_yz(yz, x_center=3.83, thickness=1.40, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    for y, z, length, angle in ((-12.172, 3.401, 0.758, 0.51), (-11.15, 3.572, 1.287, 0.0), (-9.996, 3.309, 0.961, -0.614)):
        mb.add_multi_beveled_box((3.864, y, z), (1.384, length, 0.117), bevel=0.038, rot_euler=(angle, 0.0, 0.0),
                                mat_idx=MAT_CAB_ARMOR, mirror_x=True)
        mb.add_multi_beveled_box((4.560, y, z - 0.109), (0.126, length, 0.215), bevel=0.032,
                                rot_euler=(angle, 0.0, 0.0), mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
        for t in (-0.34, 0.0, 0.34):
            _fastener(mb, (4.636, y + math.cos(angle) * length * t, z - 0.109 + math.sin(angle) * length * t), 0.037, mirror_x=True)


def _build_tandem_fenders(root, collection, materials):
    mb = MeshBuilder()
    # Twin floating fenders carry their own struts, leaving the saddle span open.
    for ay in (-4.25, -1.20):
        yz = [(ay - 1.48, 2.61), (ay - 1.22, 3.12), (ay - 0.77, 3.37), (ay + 0.77, 3.37),
              (ay + 1.22, 3.12), (ay + 1.48, 2.61), (ay + 1.28, 2.59), (ay + 1.04, 2.976),
              (ay + 0.70, 3.18), (ay - 0.70, 3.18), (ay - 1.04, 2.976), (ay - 1.28, 2.59)]
        mb.add_extruded_yz(yz, x_center=3.60, thickness=1.54, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
        for dy, z, length, angle in ((-0.979, 3.237, 0.53, 0.47), (0.0, 3.384, 1.45, 0.0), (0.979, 3.237, 0.53, -0.47)):
            mb.add_multi_beveled_box((3.67, ay + dy, z), (1.51, length, 0.127), bevel=0.031,
                                    rot_euler=(angle, 0.0, 0.0), mat_idx=MAT_CAST_STEEL, mirror_x=True)
            for t in (-0.35, 0.35):
                _fastener(mb, (4.44, ay + dy + t * length, z + math.sin(angle) * length * t), 0.032, mirror_x=True)
        for y in (ay - 0.84, ay + 0.84):
            mb.add_beam_span((2.35, y, 2.91), (3.56, y, 3.19), 0.14, 0.13, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    obj = _part(mb, "CN171_TractorTandemFenders", collection, root, materials, (0.32, 0.45, 0.54, 1.0))
    obj["cn171_coupling_obstruction"] = True
    return obj


def _build_armored_cab(
    root: bpy.types.Object,
    collection: bpy.types.Collection,
    materials: list[bpy.types.Material],
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """
    Low-slung wedged armored CN171 tractor cab (roof Z = 5.95 m vs dump canopy Z = 8.35 m),
    complete with giant front cylindrical hydraulic crash roller (f0000), true hollow cockpit +
    transparent bulletproof glass, tubular exoskeleton roll-cage, and multi-panel beveled armor seams.
    """
    mb = MeshBuilder()
    mb_glass = MeshBuilder()

    # --- B. LOW-SLUNG WEDGE ARMORED NOSE GLACIS & LOWER CAB HULL (Z = 2.65..4.55) ---
    # Multi-section faceted lower armor body (strictly BELOW windshield level so cockpit window is truly hollow!)
    lower_hull_spec = [
        # (y, w_bot, w_mid, w_top, z_bot, z_mid, z_top)
        (-12.28, 3.10, 3.65, 3.55, 2.82, 3.45, 3.85),  # Protruding low wedge nose above roller
        (-11.55, 3.45, 3.92, 3.72, 2.65, 3.65, 4.38),  # Sloped front hood glacis up to windshield base
        (-10.55, 3.62, 4.02, 3.80, 2.65, 3.75, 4.52),  # Windshield sill / cowl line
        (-6.20,  3.62, 4.02, 3.82, 2.65, 3.75, 4.52),  # Long low side armor waist
        (-5.30,  3.45, 3.85, 3.60, 2.75, 3.70, 4.48),  # Rear cab waist
    ]
    mb.add_loft(
        [
            np.array(
                [[-wb, y, zb], [+wb, y, zb], [+wm, y, zm], [+wt, y, zt], [-wt, y, zt], [-wm, y, zm]],
                dtype=np.float64,
            )
            for y, wb, wm, wt, zb, zm, zt in lower_hull_spec
        ],
        closed_caps=True,
        mat_idx=MAT_CAB_ARMOR,
    )

    _add_nose_glacis(mb)
    # Recessed armored front central heavy recovery winch bay with WOUND STEEL CABLE COILS!
    mb.add_multi_beveled_box((0.0, -12.30, 3.40), (3.40, 0.30, 0.76), bevel=0.05, mat_idx=MAT_CHASSIS_DARK)
    mb.add_cylinder((0.0, -12.35, 3.38), 0.19, 0.19, 1.88, segments=24, axis="X", mat_idx=MAT_TRIM_LIGHT)
    mb.add_coil_spring((-0.82, -12.35, 3.38), (+0.82, -12.35, 3.38), coil_radius=0.22, wire_radius=0.024, turns=22, steps_per_turn=14, radial_segments=8, mat_idx=MAT_TRIM_LIGHT)
    for wx in (-1.25, -0.92, +0.92, +1.25):
        mb.add_box((wx, -12.38, 3.40), (0.14, 0.24, 0.68), mat_idx=MAT_CAB_ARMOR)
    # Twin heavy windshield wiper arms + blades on raked front armored glass
    for wx in (-1.45, +1.45):
        mb.add_tube_span((wx, -10.80, 4.52), (wx + 0.65, -10.35, 5.20), 0.026, segments=8, mat_idx=MAT_CHASSIS_DARK)
        mb.add_box((wx + 0.62, -10.37, 5.18), (0.04, 0.04, 0.72), rot_euler=(-0.58, 0.0, 0.12), mat_idx=MAT_HOSE_RUBBER)

    # --- C. TRUE HOLLOW UPPER CAB COCKPIT + REAL TRANSPARENT ARMORED GLASS + INTERIOR ---
    # 1. Rear solid armored cockpit bulkhead (Y = -6.75..-5.35, Z = 4.45..5.95)
    mb.add_multi_beveled_box((0.0, -6.05, 5.20), (7.55, 1.45, 1.52), bevel=0.14, mat_idx=MAT_CAB_ARMOR)
    # 2. Sloped low-profile armored roof slab (Z = 5.62..5.98, overhanging sun-visor brow at front!)
    roof_secs = [
        np.array([[-3.28, -10.35, 5.62], [+3.28, -10.35, 5.62], [+3.05, -10.15, 5.92], [-3.05, -10.15, 5.92]]),
        np.array([[-3.68, -9.65, 5.62], [+3.68, -9.65, 5.62], [+3.35, -9.65, 5.98], [-3.35, -9.65, 5.98]]),
        np.array([[-3.68, -5.65, 5.62], [+3.68, -5.65, 5.62], [+3.35, -5.65, 5.98], [-3.35, -5.65, 5.98]]),
    ]
    mb.add_loft(roof_secs, closed_caps=True, mat_idx=MAT_CAB_ARMOR)
    # Aggressive forward-angled sun-visor armor brow overhanging the windshield
    mb.add_multi_beveled_box((0.0, -10.55, 5.76), (6.95, 0.88, 0.22), bevel=0.04, rot_euler=(0.18, 0.0, 0.0), mat_idx=MAT_CAB_ARMOR)

    # 3. Heavy raked front A-pillars, central windshield mullion & B-pillars framing the hollow window openings!
    # Raked front windshield plane runs from (Y=-10.85, Z=4.48) to (Y=-10.05, Z=5.68) => rake angle ~ 33.7 deg!
    mb.add_beam_span((0.0, -10.82, 4.45), (0.0, -10.02, 5.68), 0.34, 0.36, mat_idx=MAT_CAB_ARMOR)
    mb.add_beam_span((3.52, -10.72, 4.45), (3.26, -9.96, 5.68), 0.48, 0.44, mat_idx=MAT_CAB_ARMOR, mirror_x=True)
    # Side window mid-pillar (B-pillar) & rear C-pillar
    mb.add_beam_span((3.72, -8.80, 4.45), (3.55, -8.80, 5.68), 0.28, 0.32, mat_idx=MAT_CAB_ARMOR, mirror_x=True)
    mb.add_beam_span((3.72, -6.95, 4.45), (3.55, -6.95, 5.68), 0.56, 0.44, mat_idx=MAT_CAB_ARMOR, mirror_x=True)
    # Side lower window sill & upper lintel armor frames
    mb.add_box((3.75, -8.50, 4.54), (0.32, 3.80, 0.16), mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb.add_box((3.56, -8.50, 5.60), (0.30, 3.60, 0.14), mat_idx=MAT_CHASSIS_DARK, mirror_x=True)

    # 4. REAL HOLLOW COCKPIT INTERIOR (clearly readable through transparent armored glass in Cycles!)
    # Interior floor & rear wall
    mb.add_box((0.0, -8.65, 4.48), (6.40, 3.80, 0.12), mat_idx=MAT_COCKPIT_DARK)
    # Sculpted sloped instrument dashboard & glowing telemetry monitors
    mb.add_multi_beveled_box((0.0, -9.95, 4.78), (6.15, 0.95, 0.58), bevel=0.06, mat_idx=MAT_COCKPIT_DARK)
    for dx in (-1.75, 0.0, +1.75):
        mb.add_box((dx, -9.58, 4.94), (1.15, 0.08, 0.34), rot_euler=(-0.32, 0.0, 0.0), mat_idx=MAT_CONSOLE_GLOW)
    # Twin armored high-back operator seats + steering column/yoke
    for sx in (-1.65, +1.65):
        mb.add_multi_beveled_box((sx, -8.35, 4.75), (0.88, 0.85, 0.28), bevel=0.04, mat_idx=MAT_COCKPIT_DARK)
        mb.add_multi_beveled_box((sx, -7.95, 5.22), (0.84, 0.24, 0.92), bevel=0.05, rot_euler=(-0.14, 0.0, 0.0), mat_idx=MAT_COCKPIT_DARK)
        mb.add_multi_beveled_box((sx, -7.90, 5.74), (0.48, 0.18, 0.24), bevel=0.04, mat_idx=MAT_COCKPIT_DARK)
    # Steering yoke on left driver station (+X)
    mb.add_tube_span((+1.65, -9.55, 4.78), (+1.65, -9.05, 5.05), 0.055, segments=10, mat_idx=MAT_TRIM_LIGHT)

    # 5. REAL TRANSPARENT ARMORED GLASS PANES (separate object so Cycles transmission & Workbench shading shine!)
    # Split raked front bulletproof glass panes
    mb_glass.add_box((1.65, -10.38, 5.06), (2.92, 0.06, 1.24), rot_euler=(-0.58, 0.0, 0.03), mat_idx=MAT_GLASS_TRANSPARENT, mirror_x=True)
    # Side armored window panes (front + rear bay)
    mb_glass.add_box((3.64, -9.45, 5.08), (0.06, 1.15, 1.02), rot_euler=(0.0, 0.14, 0.0), mat_idx=MAT_GLASS_TRANSPARENT, mirror_x=True)
    mb_glass.add_box((3.64, -7.90, 5.08), (0.06, 1.52, 1.02), rot_euler=(0.0, 0.14, 0.0), mat_idx=MAT_GLASS_TRANSPARENT, mirror_x=True)

    _add_rear_engine_armor(mb)
    _add_cab_side_armor(mb)

    # --- F. HEAVY EXTERNAL TUBULAR EXOSKELETON / ROLL-CAGE WRAPPING CAB & REAR DECK ---
    exo_r = 0.095
    exo_pts = [
        (3.88, -11.95, 3.65),
        (3.85, -10.90, 4.55),
        (3.58, -10.05, 5.95),
        (3.52, -5.55, 6.02),
        (3.18, -4.57, 4.93),
        (2.90, -4.16, 3.85),
        (2.20, -4.28, 3.20),
    ]
    mb.add_curved_tube(exo_pts, radius=exo_r, radial_segments=12, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    # Cross-roof exoskeleton roll-bars & side armor bumper rail
    for ry in (-10.02, -8.20, -6.40, -5.55):
        mb.add_tube_span((-3.52, ry, 6.00), (+3.52, ry, 6.00), 0.085, segments=12, mat_idx=MAT_CHASSIS_DARK)
    # Bolted exoskeleton stanchion brackets into cab walls
    for py, pz in ((-10.85, 4.55), (-8.80, 5.95), (-6.80, 5.98), (-5.55, 5.95)):
        mb.add_multi_beveled_box((3.58, py, pz - 0.08), (0.28, 0.24, 0.24), bevel=0.03, mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
    mb.add_multi_beveled_box((2.20, -4.28, 3.205), (0.35, 0.38, 0.17), bevel=0.032, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    for dy in (-0.132, 0.132):
        _fastener(mb, (2.212, -4.28 + dy, 3.291), 0.047, axis="Z", mirror_x=True)

    _add_roof_equipment(mb)
    _add_cockpit_details(mb)
    _add_front_fenders(mb)

    cab_obj = mb.build_object(
        "CN171_ArmoredCab",
        collection=collection,
        parent=root,
        materials=materials,
        viewport_color=(0.22, 0.54, 0.86, 1.0),
    )
    glass_obj = mb_glass.build_object(
        "CN171_CabArmoredGlass",
        collection=collection,
        parent=root,
        materials=materials,
        viewport_color=(0.45, 0.82, 0.96, 1.0),
    )
    cab_obj["cn171_coupling_obstruction"] = True
    glass_obj["cn171_coupling_obstruction"] = True
    return cab_obj, glass_obj


def _dump_front_y(z):
    return np.interp(z, [4.45, 5.95, 6.60, 8.20], [1.56, 0.88, 0.50, 0.25])


def _build_dump_bulkhead(parent, collection, materials):
    mb = MeshBuilder()
    levels = ((2.65, 4.45), (4.28, 5.95), (4.325, 6.60), (4.44, 8.20))
    for (w0, z0), (w1, z1) in zip(levels[:-1], levels[1:]):
        face = np.array([[-w0, _dump_front_y(z0), z0 - 0.014], [w0, _dump_front_y(z0), z0 - 0.014],
                         [w1, _dump_front_y(z1), z1 + 0.014], [-w1, _dump_front_y(z1), z1 + 0.014]])
        mb.add_loft([face, face + [0.0, 0.36, 0.0]], mat_idx=MAT_DUMP_STEEL)
    # These forward-facing stiffeners weld into the sloped wall and are the
    # parent structure of the upper cylinder clevis pockets.
    for x in (-2.80, -1.68, 0.0, 1.68, 2.80):
        recess = 0.065 if abs(x) == 1.68 else 0.0
        for (_, z0), (_, z1) in zip(levels[:-1], levels[1:]):
            p0 = (x, _dump_front_y(z0) + 0.014 + recess, z0 + 0.015)
            p1 = (x, _dump_front_y(z1) + 0.014 + recess, z1 - 0.02)
            mb.add_beam_span(p0, p1, 0.38, 0.27, mat_idx=MAT_CAST_STEEL)
        for z in (5.44, 5.96, 6.60, 7.38, 7.94):
            y = float(_dump_front_y(z)) - 0.152 + recess
            mb.add_multi_beveled_box((x, y + 0.052, z), (0.46, 0.16, 0.22), bevel=0.029, mat_idx=MAT_CHASSIS_DARK)
            for dx in (-0.134, 0.134):
                _fastener(mb, (x + dx, y - 0.023, z), 0.039, axis="Y")
    for z in (5.95, 7.52):
        y = float(_dump_front_y(z))
        mb.add_multi_beveled_box((0.0, y + 0.055, z), (8.14, 0.19, 0.20), bevel=0.043, mat_idx=MAT_CAST_STEEL)
    return _part(mb, "CN171_DumpFrontBulkhead", collection, parent, materials, (0.72, 0.52, 0.27, 1.0),
                 "dump_front_bulkhead", coupling=True)


def _add_dump_tailgate(mb: MeshBuilder) -> None:
    """Heavy armored rear tailgate closing the +Y dump trough with zero light-leak gaps."""
    # 1. Main thick-walled trapezoidal armored bulkhead plate seated deeply into rear walls & floor
    # (Y = +12.78..+13.22 m; ore load stays strictly <= +12.51 m for guaranteed zero clipping).
    tail_sections = [
        np.array(
            [
                [-4.24, 12.78, 8.00], [-4.12, 12.78, 6.32], [-3.02, 12.78, 5.02],
                [+3.02, 12.78, 5.02], [+4.12, 12.78, 6.32], [+4.24, 12.78, 8.00],
            ],
            dtype=np.float64,
        ),
        np.array(
            [
                [-4.32, 13.16, 7.98], [-4.18, 13.16, 6.40], [-3.08, 13.16, 5.05],
                [+3.08, 13.16, 5.05], [+4.18, 13.16, 6.40], [+4.32, 13.16, 7.98],
            ],
            dtype=np.float64,
        ),
        np.array(
            [
                [-4.24, 13.22, 7.94], [-4.10, 13.22, 6.42], [-3.02, 13.22, 5.11],
                [+3.02, 13.22, 5.11], [+4.10, 13.22, 6.42], [+4.24, 13.22, 7.94],
            ],
            dtype=np.float64,
        ),
    ]
    mb.add_loft(tail_sections, closed_caps=True, mat_idx=MAT_DUMP_STEEL)

    # Heavy beveled top header cap rail flush with side coaming rails + corner cheek gussets
    mb.add_multi_beveled_box((0.0, 13.06, 8.06), (8.94, 0.46, 0.30), bevel=0.055, mat_idx=MAT_TRIM_LIGHT)
    mb.add_multi_beveled_box((4.42, 13.04, 8.10), (0.56, 0.48, 0.36), bevel=0.05, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    mb.add_bolt_line((-3.95, 13.30, 8.06), (+3.95, 13.30, 8.06), count=18, radius=0.030, height=0.036,
                     axis="Y", mat_idx=MAT_CHASSIS_DARK)

    # 2. Horizontal armored belt & lower sill beam matching the side dump belt architecture
    mb.add_multi_beveled_box((0.0, 13.28, 6.46), (8.28, 0.24, 0.38), bevel=0.045, mat_idx=MAT_CHASSIS_DARK)
    mb.add_multi_beveled_box((0.0, 13.26, 5.26), (6.16, 0.24, 0.28), bevel=0.042, mat_idx=MAT_CAST_STEEL)
    mb.add_bolt_line((-3.85, 13.40, 6.46), (+3.85, 13.40, 6.46), count=18, radius=0.028, height=0.032,
                     axis="Y", mat_idx=MAT_TRIM_LIGHT)

    # 3. Chamfered armor panel inlays, dark panel seam recesses & countersunk bolt arrays across 5 bays
    # Bays sit cleanly between the 6 symmetric vertical ribs at X = +-0.38, +-1.82, +-3.25
    # (left-mid bay centered at X = -1.10 receives the exterior rear inspection ladder).
    upper_bays = ((-2.535, 1.06), (-1.10, 1.06), (0.0, 0.48), (+1.10, 1.06), (+2.535, 1.06))
    for bx, bw in upper_bays:
        mb.add_multi_beveled_box((bx, 13.225, 7.21), (bw + 0.06, 0.05, 1.12), bevel=0.015, mat_idx=MAT_SEAM)
        mb.add_multi_beveled_box((bx, 13.255, 7.21), (bw, 0.09, 1.04), bevel=0.030, mat_idx=MAT_DUMP_STEEL)
        for dx in (-bw * 0.38, +bw * 0.38):
            for dz in (-0.38, +0.38):
                _fastener(mb, (bx + dx, 13.304, 7.21 + dz), 0.034, axis="Y")

    lower_bays = ((-2.48, 0.96), (-1.10, 1.06), (0.0, 0.48), (+1.10, 1.06), (+2.48, 0.96))
    for bx, bw in lower_bays:
        mb.add_multi_beveled_box((bx, 13.225, 5.84), (bw + 0.06, 0.05, 0.88), bevel=0.015, mat_idx=MAT_SEAM)
        mb.add_multi_beveled_box((bx, 13.255, 5.84), (bw, 0.09, 0.80), bevel=0.028, mat_idx=MAT_DUMP_STEEL)
        for dx in (-bw * 0.38, +bw * 0.38):
            for dz in (-0.28, +0.28):
                _fastener(mb, (bx + dx, 13.304, 5.84 + dz), 0.032, axis="Y")

    # Outer cheek armor plates on slanted flanks
    for sx in (-1.0, +1.0):
        mb.add_multi_beveled_box((sx * 3.74, 13.24, 7.20), (0.64, 0.11, 1.06), bevel=0.028, mat_idx=MAT_CAST_STEEL)
        for dz in (-0.38, +0.38):
            _fastener(mb, (sx * 3.74, 13.298, 7.20 + dz), 0.034, axis="Y")

    # 4. Six symmetric heavy vertical box-section structural ribs (with cast flanges, gussets & bolts)
    for rx in (0.38, 1.82, 3.25):
        z_bot = 5.14 if rx < 2.9 else 5.42
        z_top = 7.96
        z_mid = 0.5 * (z_bot + z_top)
        h_rib = z_top - z_bot
        mb.add_multi_beveled_box((rx, 13.30, z_mid), (0.28, 0.24, h_rib), bevel=0.038,
                                 mat_idx=MAT_DUMP_STEEL, mirror_x=True)
        mb.add_multi_beveled_box((rx, 13.38, z_mid), (0.20, 0.11, h_rib - 0.12), bevel=0.024,
                                 mat_idx=MAT_CAST_STEEL, mirror_x=True)
        for gz in (5.56, 6.46, 7.56):
            if gz >= z_bot + 0.12:
                mb.add_multi_beveled_box((rx, 13.35, gz), (0.34, 0.18, 0.18), bevel=0.025,
                                         mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
                _fastener(mb, (rx, 13.442, gz), 0.038, axis="Y", mirror_x=True)

    # 5. Triple heavy top swing-up hinge pivot lugs & machined hinge pins (X = -3.25, 0.00, +3.25)
    for hx in (-3.25, 0.0, +3.25):
        # Twin welded bed-side clevis ears anchoring back onto the upper trough rear header
        for dx in (-0.28, +0.28):
            mb.add_extruded_yz(
                [(12.64, 7.94), (13.44, 7.94), (13.48, 8.32), (13.10, 8.38), (12.64, 8.18)],
                x_center=hx + dx, thickness=0.14, mat_idx=MAT_CAST_STEEL,
            )
            mb.add_multi_beveled_box((hx + dx, 12.82, 8.16), (0.20, 0.26, 0.18), bevel=0.025, mat_idx=MAT_CHASSIS_DARK)
            _fastener(mb, (hx + dx, 12.82, 8.26), 0.034, axis="Z")
        # Interlocking tailgate swing-arm knuckle & vertical strap welded down onto the tailgate face
        mb.add_extruded_yz(
            [(13.06, 7.72), (13.46, 7.72), (13.50, 8.30), (13.14, 8.34)],
            x_center=hx, thickness=0.34, mat_idx=MAT_DUMP_STEEL,
        )
        mb.add_multi_beveled_box((hx, 13.36, 7.82), (0.34, 0.18, 0.44), bevel=0.030, mat_idx=MAT_CAST_STEEL)
        # Heavy horizontal machined steel pivot pin + end retainer bosses
        mb.add_cylinder((hx, 13.30, 8.18), 0.105, 0.105, 0.88, segments=28, axis="X", mat_idx=MAT_MACHINED_STEEL)
        for dx in (-0.45, +0.45):
            mb.add_cylinder((hx + dx, 13.30, 8.18), 0.135, 0.135, 0.06, segments=24, axis="X", mat_idx=MAT_CHASSIS_DARK)
            _fastener(mb, (hx + dx + (0.04 if dx > 0 else -0.04), 13.30, 8.18), 0.042, axis="X")

    # 6. Bottom left & right mechanical locking hooks, latch striker pins & actuator linkages
    # Positioned cleanly outboard on the lower slanted cheeks (X = +-3.38..+-3.92, Z = 5.18..6.12).
    for sx in (-1.0, +1.0):
        # Bed-side lower cheek anchor housing
        mb.add_multi_beveled_box((sx * 3.58, 12.92, 5.66), (0.44, 0.56, 0.50), bevel=0.040, mat_idx=MAT_CHASSIS_DARK)
        # Machined latch striker pin projecting from tailgate lower corner cheek
        mb.add_multi_beveled_box((sx * 3.24, 13.26, 5.36), (0.34, 0.24, 0.34), bevel=0.032, mat_idx=MAT_CAST_STEEL)
        mb.add_cylinder((sx * 3.54, 13.28, 5.36), 0.075, 0.075, 0.48, segments=24, axis="X", mat_idx=MAT_MACHINED_STEEL)
        # Articulated J-hook locking claw wrapping around the striker pin
        mb.add_extruded_yz(
            [
                (12.84, 5.74), (13.34, 5.74), (13.48, 5.52), (13.48, 5.18),
                (13.18, 5.14), (13.14, 5.28), (13.32, 5.30), (13.32, 5.50), (12.84, 5.52),
            ],
            x_center=sx * 3.64, thickness=0.22, mat_idx=MAT_CAST_STEEL,
        )
        # Pivot boss & bolt at upper hook hinge
        mb.add_cylinder((sx * 3.64, 12.98, 5.64), 0.085, 0.085, 0.38, segments=20, axis="X", mat_idx=MAT_MACHINED_STEEL)
        # Compact hydraulic/spring latch actuator cylinder along rear bed flank
        mb.add_tube_span((sx * 3.82, 12.15, 5.92), (sx * 3.74, 12.72, 5.76), 0.095, segments=18, mat_idx=MAT_CHASSIS_DARK)
        mb.add_tube_span((sx * 3.74, 12.72, 5.76), (sx * 3.66, 13.16, 5.66), 0.052, segments=16, mat_idx=MAT_CHROME_ROD)
        # Manual safety lock-pin handle on outer face of hook
        mb.add_multi_beveled_box((sx * 3.80, 13.36, 5.36), (0.10, 0.22, 0.08), bevel=0.015, mat_idx=MAT_SERVICE_HANDLE)

    # 7. Tailgate rear warning reflector bezel housings (paired with emissive strips in build_greebles)
    mb.add_multi_beveled_box((2.48, 13.30, 5.84), (0.86, 0.09, 0.30), bevel=0.020, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb.add_multi_beveled_box((3.74, 13.30, 7.68), (0.48, 0.12, 0.24), bevel=0.020, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)


def _build_dump_bed(
    root: bpy.types.Object,
    collection: bpy.types.Collection,
    materials: list[bpy.types.Material],
) -> tuple[bpy.types.Object, bpy.types.Object, list[bpy.types.Object]]:
    """Open-top hopper and its separately inspectable, load-bearing bulkhead."""
    mb = MeshBuilder()

    # Main open-top thick-walled U-trough (Y = +0.25..+13.15, W_top = 9.04 m, Z_top = 8.15 m)
    bed_stations = [
        (+0.25, 4.44, 4.28, 2.65, 4.45, 5.95, 8.20),
        (+2.53, 4.52, 4.38, 2.75, 3.72, 5.70, 8.18),
        (+9.65, 4.52, 4.38, 2.75, 3.60, 5.65, 8.12),
        (+11.45, 4.46, 4.30, 2.82, 4.10, 5.90, 8.08),
        (+13.15, 4.32, 4.18, 3.08, 5.05, 6.40, 7.98),
    ]
    wall_t = 0.44
    sections = []
    for station, (y, wt, wm, wb, zb, zm, zt) in enumerate(bed_stations):
        ring = np.array(
            [
                [-wt, y, zt], [-wm, y, zm], [-wb, y, zb], [+wb, y, zb], [+wm, y, zm], [+wt, y, zt],
                [+(wt - wall_t), y, zt], [+(wm - wall_t), y, zm + 0.14], [+(wb - wall_t * 0.8), y, zb + 0.46],
                [-(wb - wall_t * 0.8), y, zb + 0.46], [-(wm - wall_t), y, zm + 0.14], [-(wt - wall_t), y, zt],
            ],
            dtype=np.float64,
        )
        if station == 0:
            ring[:, 1] = _dump_front_y(ring[:, 2])
        sections.append(ring)
    mb.add_loft(sections, closed_caps=True, mat_idx=MAT_DUMP_STEEL)

    # Forward-cantilevered trapezoidal rock canopy (Y = -2.45..+0.45, Z_top = 8.35 m — towers cleanly over 5.95m cab!)
    canopy_stations = [
        (-2.45, 3.78, 3.48, 7.68, 8.22),
        (-1.05, 4.24, 3.96, 7.75, DUMP_CANOPY_Z),
        (+0.45, 4.48, 4.26, 7.55, 8.26),
    ]
    mb.add_loft(
        [np.array([[-wb, y, zb], [+wb, y, zb], [+wt, y, zt], [-wt, y, zt]], dtype=np.float64) for y, wt, wb, zb, zt in canopy_stations],
        closed_caps=True,
        mat_idx=MAT_DUMP_STEEL,
    )
    # Open-web canopy knees put the lower chord in tension and keep the
    # welded upper chord seated continuously against the canopy skin.
    for x in (3.34, 1.30):
        mb.add_open_web_truss((x, -2.21, 7.56), (x, 0.84, 5.91), (x, -2.29, 7.76), (x, 0.25, 7.77),
                              bays=3, width=0.29, depth=0.19, mat_idx=MAT_CAST_STEEL,
                              gusset_mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    for x in (-2.63, -0.73, 0.73, 2.63):
        _worklight(mb, x, -1.60, 7.64, downward=True)
        mb.add_curved_tube([(x, -1.40, 7.62), (x, -1.24, 7.49), (x, -0.22, 7.51), (x, 0.41, 7.52),
                            (x, 0.59, 7.41)], 0.037, radial_segments=14, mat_idx=MAT_CHASSIS_DARK)
        mb.add_pipe_clamp((x, -0.25, 7.51), (0, 1, 0), 0.036, width=0.056, mount_normal=(0, 0, -1),
                          mat_idx=MAT_CAST_STEEL, hardware_mat_idx=MAT_MACHINED_STEEL)

    for y in (3.83, 5.42, 7.13, 8.73, 10.15):
        mb.add_multi_beveled_box((0.0, y, 3.47), (4.74, 0.55, 0.43), bevel=0.055, mat_idx=MAT_CHASSIS_DARK)
        mb.add_multi_beveled_box((1.57, y, 3.26), (0.69, 0.53, 0.43), bevel=0.056, mat_idx=MAT_CAST_STEEL, mirror_x=True)
        for x in (1.23, 1.93):
            _fastener(mb, (x, y, 3.479), 0.052, axis="Z", mirror_x=True)
    mb.add_extruded_yz([(10.77, 3.02), (11.87, 3.02), (11.87, 4.20), (11.51, 4.29), (11.0, 3.94)],
                      x_center=1.57, thickness=0.51, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    mb.add_cylinder((0.0, 11.64, 3.31), 0.20, 0.20, 4.55, segments=44, axis="X", mat_idx=MAT_MACHINED_STEEL)

    # Heavy beveled top coaming rail, mid-height longitudinal armor belt & lower skirt guard with bolt lines!
    mb.add_multi_beveled_box((4.52, +6.68, 8.15), (0.48, 12.90, 0.36), bevel=0.06, mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
    mb.add_multi_beveled_box((4.54, +6.60, 5.72), (0.38, 12.15, 0.44), bevel=0.05, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb.add_multi_beveled_box((3.74, +7.25, 3.85), (0.94, 10.65, 0.42), bevel=0.06, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb.add_bolt_line((4.78, +0.65, 8.15), (4.78, +12.75, 8.15), count=26, radius=0.030, height=0.04, axis="X", mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb.add_bolt_line((4.75, +0.85, 5.72), (4.75, +12.35, 5.72), count=26, radius=0.030, height=0.04, axis="X", mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
    for y in (1.58, 3.125, 4.675, 6.225, 7.775, 9.325, 10.875, 12.27):
        mb.add_multi_beveled_box((4.452, y, 6.842), (0.223, 1.395, 1.98), bevel=0.061,
                                rot_euler=(0.0, 0.069, 0.0), mat_idx=MAT_DUMP_STEEL, mirror_x=True)
        mb.add_multi_beveled_box((4.577, y, 6.058), (0.106, 1.18, 0.31), bevel=0.023, mat_idx=MAT_CAST_STEEL, mirror_x=True)
        for offset in (-0.55, -0.339, 0.339, 0.55):
            for x, z in ((4.601, 7.633), (4.632, 6.053)):
                _fastener(mb, (x, y + offset, z), 0.041, mirror_x=True)

    # Detailed sculpted frozen ore / crushed rock load inside dump trough (~160 irregular faceted boulders)
    rng = np.random.default_rng(1712026)
    ore_secs = []
    for y, hw, ztop in [
        (+1.05, 2.35, 5.95),
        (+3.60, 3.38, 7.45),
        (+6.80, 3.48, 7.65),
        (+10.00, 3.22, 7.15),
        (+12.15, 2.30, 5.90),
    ]:
        ore_secs.append(
            np.array(
                [[-hw, y, 5.10], [+hw, y, 5.10], [+hw * 0.72, y, ztop - 0.32], [0.0, y, ztop], [-hw * 0.72, y, ztop - 0.32]],
                dtype=np.float64,
            )
        )
    mb.add_loft(ore_secs, closed_caps=True, mat_idx=MAT_ORE_LOAD)
    for _ in range(135):
        bx = float(rng.uniform(-2.95, 2.95))
        by = float(rng.uniform(+1.35, +11.45))
        crest = 7.25 - 0.14 * abs(by - 6.5) - 0.25 * abs(bx)
        bz = crest + float(rng.uniform(-0.22, 0.38))
        s = float(rng.uniform(0.32, 0.98))
        mb.add_multi_beveled_box(
            (bx, by, bz),
            (s * 1.25, s * 1.08, s * 0.70),
            bevel=s * 0.24,
            rot_euler=(float(rng.uniform(0, 3.1)), float(rng.uniform(0, 3.1)), float(rng.uniform(0, 3.1))),
            mat_idx=MAT_ORE_LOAD,
        )

    _add_dump_tailgate(mb)

    bed_obj = mb.build_object(
        "CN171_MiningDumpBed",
        collection=collection,
        parent=root,
        materials=materials,
        viewport_color=(0.86, 0.56, 0.22, 1.0),
    )
    bed_obj["cn171_coupling_obstruction"] = True
    front_obj = _build_dump_bulkhead(bed_obj, collection, materials)

    # GPU-INSTANCED external trapezoidal box-section dump stiffening ribs (1 shared mesh x 16 instances!)
    mb_rib = MeshBuilder()
    rib_xz = [
        (2.58, 3.72), (3.02, 3.78), (4.66, 5.72), (4.74, 8.10), (4.42, 8.18), (4.24, 5.72),
    ]
    mb_rib.add_extruded_xz(rib_xz, y_center=0.0, thickness=0.44, mat_idx=MAT_DUMP_STEEL)
    mb_rib.add_multi_beveled_box((4.69, 0.0, 6.91), (0.17, 0.51, 2.41), bevel=0.036,
                                rot_euler=(0.0, 0.035, 0.0), mat_idx=MAT_CAST_STEEL)
    for dy in (-0.25, 0.25):
        mb_rib.add_extruded_xz(rib_xz, y_center=dy, thickness=0.106, mat_idx=MAT_CAST_STEEL)
        mb_rib.add_extruded_xz([(3.80, 4.87), (4.61, 5.56), (4.64, 6.23), (4.28, 6.06)],
                               y_center=dy * 1.29, thickness=0.068, mat_idx=MAT_CAST_STEEL)
        for z in (5.70, 6.57, 6.92, 7.28, 7.63, 7.94):
            _fastener(mb_rib, (4.770 + (z - 6.91) * 0.039, dy, z), 0.041)
    mb_rib.add_multi_beveled_box((4.712, 0.0, 6.22), (0.132, 0.392, 0.417), bevel=0.036, mat_idx=MAT_SEAM)
    for dy in (-0.19, 0.19):
        mb_rib.add_multi_beveled_box((4.781, dy, 6.22), (0.16, 0.066, 0.38), bevel=0.019, mat_idx=MAT_CAST_STEEL)
    mb_rib.add_multi_beveled_box((4.775, 0.0, 6.044), (0.14, 0.38, 0.08), bevel=0.018, mat_idx=MAT_CAST_STEEL)
    mb_rib.add_d_shackle((4.803, 0.0, 6.353), pin_axis=(0, 1, 0), direction=(0.16, 0, -1), radius=0.110,
                         length=0.24, rod_radius=0.028, mat_idx=MAT_CAST_STEEL, pin_mat_idx=MAT_MACHINED_STEEL)
    shared_rib_mesh = mb_rib.build_mesh("CN171_SharedDumpRib_Mesh", materials=materials)

    rib_instances = []
    rib_ys = (+0.80, +2.35, +3.90, +5.45, +7.00, +8.55, +10.10, +11.65)
    for idx_r, ry in enumerate(rib_ys):
        for side_lbl, rot_z in (("L", 0.0), ("R", math.pi)):
            inst = instantiate_mesh(
                shared_rib_mesh,
                name=f"DumpRib_{idx_r+1:02d}_{side_lbl}",
                location=(0.0, ry, 0.0),
                rotation_euler=(0.0, 0.0, rot_z),
                collection=collection,
                parent=bed_obj,
                viewport_color=(0.76, 0.48, 0.18, 1.0),
            )
            inst["cn171_coupling_obstruction"] = True
            rib_instances.append(inst)

    return bed_obj, front_obj, rib_instances


def _add_braided_caliper_line(mb, points):
    points = np.asarray(points)
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    across = np.array([1.0, 0.0, 0.0])
    radial = np.cross(tangent, across)
    angles = np.arange(24) * math.tau / 24
    phase = np.linspace(0.0, 6.0 * math.tau, len(points))
    rings = []
    for p, upright, twist in zip(points, radial, phase):
        strands = np.cos(4.0 * angles + twist) + np.cos(4.0 * angles - twist)
        radius = 0.026 + 0.0014 * strands
        rings.append(p + np.outer(radius * np.cos(angles), across) + np.outer(radius * np.sin(angles), upright))
    mb.add_loft(rings, smooth=True, mat_idx=MAT_HOSE_RUBBER)


def _build_shared_wheel_mesh(materials: list[bpy.types.Material]) -> bpy.types.Mesh:
    """A molded mining tire, dished beadlock, planetary drive and vented brakes."""
    mb = MeshBuilder()
    origin = np.zeros(3)
    carcass = [
        (0.745, -0.590), (0.766, -0.632), (0.811, -0.676), (0.872, -0.696),
        (0.945, -0.707), (1.008, -0.720), (1.072, -0.720), (1.125, -0.707),
        (1.175, -0.681), (1.216, -0.630), (1.245, -0.573), (TIRE_BODY_RADIUS, -0.490),
        (TIRE_BODY_RADIUS, -0.326), (TIRE_BODY_RADIUS, 0.0),
    ]
    carcass += [(r, -x) for r, x in reversed(carcass[:-1])]
    _annulus(mb, carcass, origin, segments=120, mat_idx=MAT_TIRE_RUBBER)
    # Chevron shoulders leave drainage channels between the contact patches.
    for k in range(36):
        theta = math.tau * k / 36
        # A centered crown vertex falls exactly at -Z in the ground-contact row.
        _wrapped_wear_block(mb, origin, 0.0, theta, 0.149, 0.057, 0.0, 1.232, TIRE_OUTER_RADIUS, MAT_TIRE_RUBBER)
        for sign in (-1.0, 1.0):
            _wrapped_wear_block(mb, origin, sign * 0.308, theta + sign * 0.017, 0.245, 0.049,
                                sign * 0.042, 1.235, 1.330, MAT_TIRE_RUBBER)
            _wrapped_wear_block(mb, origin, sign * 0.515, theta + sign * 0.091, 0.108, 0.052,
                                -sign * 0.028, 1.188, 1.306, MAT_TIRE_RUBBER)
    for k in range(28):
        for sign in (-1.0, 1.0):
            theta = math.tau * k / 28 + sign * 0.055
            _wrapped_wear_block(mb, origin, sign * 0.661, theta, 0.053, 0.060,
                                sign * 0.049, 1.098, 1.238, MAT_TIRE_RUBBER)
    for sign in (-1.0, 1.0):
        lip = [(0.766, 0.611), (0.804, 0.656), (0.835, 0.697), (0.855, 0.674),
               (0.862, 0.646), (0.832, 0.602), (0.795, 0.585)]
        _annulus(mb, [(r, x * sign) for r, x in lip], origin, segments=96, mat_idx=MAT_TIRE_RUBBER)

    _annulus(mb, [(0.702, -0.672), (0.730, -0.710), (0.799, -0.714), (0.818, -0.695),
                  (0.819, -0.640), (0.790, -0.603), (0.752, -0.558), (0.718, -0.533),
                  (0.649, -0.442), (0.505, -0.289), (0.337, -0.250), (0.334, -0.173),
                  (0.555, -0.196), (0.709, -0.388), (0.768, -0.523), (0.733, -0.636)],
             origin, segments=96, mat_idx=MAT_RIM_STEEL)
    _annulus(mb, [(0.685, -0.493), (0.706, -0.521), (0.735, -0.477), (0.704, -0.428)],
             origin, segments=96, mat_idx=MAT_CAST_STEEL)
    for k in range(24):
        a = math.tau * k / 24
        _fastener(mb, (-0.688, 0.764 * math.cos(a), 0.764 * math.sin(a)), 0.034, mat_idx=MAT_MACHINED_STEEL)
    for k in range(12):
        a = math.tau * k / 12
        rail = []
        for r, x, w in ((0.335, -0.436, 0.080), (0.464, -0.444, 0.077), (0.584, -0.486, 0.066),
                        (0.674, -0.566, 0.051), (0.712, -0.580, 0.044)):
            p = np.array((x, r * math.cos(a), r * math.sin(a)))
            u = np.array((0.0, -math.sin(a), math.cos(a)))
            section = [p - u * w + [dx, 0, 0] for dx in (-0.034, 0.038)]
            section += [p + u * w + [dx, 0, 0] for dx in (0.038, -0.034)]
            rail.append(np.asarray(section))
        mb.add_loft(rail, mat_idx=MAT_RIM_STEEL)
        _arc_section(mb, [(0.496, -0.472), (0.545, -0.472), (0.544, -0.445), (0.496, -0.446)],
                     origin, a + 0.14, a + 0.38, 9, MAT_CYAN_ACCENT)
    mb.add_lathe([(0.259, -0.695), (0.295, -0.680), (0.315, -0.646), (0.321, -0.605), (0.409, -0.592),
                  (0.423, -0.569), (0.423, -0.502), (0.402, -0.474), (0.370, -0.428), (0.363, 0.521)],
                 center=origin, segments=72, mat_idx=MAT_CAST_STEEL)
    mb.add_lathe([(0.120, -0.715), (0.217, -0.709), (0.246, -0.686), (0.244, -0.666)],
                 center=origin, segments=48, mat_idx=MAT_MACHINED_STEEL)
    for k in range(16):
        a = math.tau * k / 16
        _fastener(mb, (-0.599, 0.375 * math.cos(a), 0.375 * math.sin(a)), 0.031)
        center = (-0.618, 0.271 * math.cos(a), 0.271 * math.sin(a))
        mb.add_multi_beveled_box(center, (0.137, 0.103, 0.056), bevel=0.018, rot_euler=(a, 0, 0), mat_idx=MAT_CAST_STEEL)
    _fastener(mb, (-0.681, 0.138, -0.148), 0.055, mat_idx=MAT_SERVICE_HANDLE)
    mb.add_lathe([(0.498, -0.095), (0.601, -0.059), (0.609, 0.022), (0.570, 0.052), (0.36, 0.155)],
                 center=(0.392, 0.0, 0.0), segments=72, mat_idx=MAT_CAST_STEEL)
    # Two friction faces with open radial grooves, joined by air-cooled vanes.
    for k in range(24):
        a = math.tau * k / 24
        sector = math.tau / 24
        for x in (0.405, 0.535):
            profile = [(0.449, x - 0.025), (0.635, x - 0.025), (0.654, x - 0.014),
                       (0.654, x + 0.014), (0.635, x + 0.027), (0.449, x + 0.027)]
            _arc_section(mb, profile, origin, a + 0.012, a + sector - 0.013, 6, MAT_MACHINED_STEEL)
        mb.add_multi_beveled_box((0.47, 0.557 * math.cos(a), 0.557 * math.sin(a)), (0.107, 0.179, 0.041),
                                bevel=0.014, rot_euler=(a, 0, 0), mat_idx=MAT_CAST_STEEL)
    for angle in (0.67, 3.83):
        radial = np.array((0.0, math.cos(angle), math.sin(angle)))
        tangential = np.array((0.0, -math.sin(angle), math.cos(angle)))
        caliper = np.array((0.477, 0.0, 0.0)) + radial * 0.676
        mb.add_multi_beveled_box(caliper, (0.285, 0.242, 0.37), bevel=0.059,
                                rot_euler=(angle, 0, 0), mat_idx=MAT_CAST_STEEL)
        for d in (-0.106, 0.106):
            piston = caliper + tangential * d
            mb.add_lathe([(0.067, -0.094), (0.087, -0.064), (0.089, 0.047), (0.066, 0.081)],
                         center=piston + [0.104, 0.0, 0.0], segments=28, mat_idx=MAT_RIM_STEEL)
            _fastener(mb, piston + [0.173, 0.0, 0.0], 0.047)
        points = [caliper + [0.171, 0.0, 0.0] + radial * (0.084 - 0.465 * t)
                  + tangential * (0.106 + 0.10 * math.sin(math.pi * t)) for t in np.linspace(0.0, 1.0, 34)]
        _add_braided_caliper_line(mb, points)
        mb.add_tube_span(points[0], points[2], 0.037, segments=16, mat_idx=MAT_MACHINED_STEEL)
    return mb.build_mesh("CN171_SharedMiningWheel_Mesh", materials=materials)


def _build_wheels_hierarchy(
    root: bpy.types.Object,
    collection: bpy.types.Collection,
    materials: list[bpy.types.Material],
) -> tuple[bpy.types.Object, list[bpy.types.Object], list[bpy.types.Object]]:
    wheels_group = bpy.data.objects.new("CN171_WheelsGroup", None)
    wheels_group.empty_display_type = "PLAIN_AXES"
    collection.objects.link(wheels_group)
    wheels_group.parent = root

    shared_wheel_mesh = _build_shared_wheel_mesh(materials)
    spin_pivots: list[bpy.types.Object] = []
    steer_pivots: list[bpy.types.Object] = []

    for axle_name, ay, is_steer in AXLES_Y:
        for side_label, sx in (("R", -1.0), ("L", +1.0)):
            steer = bpy.data.objects.new(f"PivotSteer_{axle_name}_{side_label}", None)
            steer.empty_display_type = "ARROWS"
            steer.empty_display_size = 0.5
            steer.location = Vector((sx * TRACK_HALF_X, ay, TIRE_OUTER_RADIUS))
            collection.objects.link(steer)
            steer.parent = wheels_group
            if is_steer:
                steer_pivots.append(steer)

            spin = bpy.data.objects.new(f"PivotSpin_{axle_name}_{side_label}", None)
            spin.empty_display_type = "CIRCLE"
            spin.empty_display_size = 0.7
            collection.objects.link(spin)
            spin.parent = steer
            spin_pivots.append(spin)

            rot_z = math.pi if sx > 0 else 0.0
            instantiate_mesh(
                shared_wheel_mesh,
                name=f"Wheel_{axle_name}_{side_label}",
                location=(0.0, 0.0, 0.0),
                rotation_euler=(0.0, 0.0, rot_z),
                collection=collection,
                parent=spin,
                viewport_color=(0.16, 0.18, 0.22, 1.0),
            )

    return wheels_group, spin_pivots, steer_pivots


def build_sub_assemblies(
    root: bpy.types.Object,
    collection: bpy.types.Collection,
    materials: list[bpy.types.Material],
) -> dict[str, object]:
    cab, glass = _build_armored_cab(root, collection, materials)
    dump_bed, dump_front, dump_ribs = _build_dump_bed(root, collection, materials)
    wheels_group, spin_pivots, steer_pivots = _build_wheels_hierarchy(root, collection, materials)
    return {
        "cab": cab,
        "glass": glass,
        "dump_bed": dump_bed,
        "dump_front_bulkhead": dump_front,
        "front_buffer": _build_crash_roller(root, collection, materials),
        "tandem_fenders": _build_tandem_fenders(root, collection, materials),
        "dump_ribs": dump_ribs,
        "wheels_group": wheels_group,
        "spin_pivots": spin_pivots,
        "steer_pivots": steer_pivots,
    }


# ---------------------------------------------------------------------------
# 3. BOARDING, SIGNALS AND EXTERNAL CAB EQUIPMENT
# ---------------------------------------------------------------------------
def _grated_landing(mb, x, y, z, width, depth):
    for sy in (y - depth * 0.46, y + depth * 0.46):
        mb.add_multi_beveled_box((x, sy, z), (width, 0.054, 0.081), bevel=0.011, mat_idx=MAT_CAST_STEEL)
    for sx in (x - width * 0.455, x + width * 0.455):
        mb.add_multi_beveled_box((sx, y, z), (0.054, depth, 0.081), bevel=0.011, mat_idx=MAT_CAST_STEEL)
    for sx in np.linspace(x - width * 0.40, x + width * 0.40, max(6, round(width / 0.065))):
        mb.add_multi_beveled_box((sx, y, z + 0.018), (0.028, depth - 0.045, 0.052), bevel=0.007, mat_idx=MAT_MACHINED_STEEL)
    for sy in np.linspace(y - depth * 0.41, y + depth * 0.41, max(4, round(depth / 0.087))):
        mb.add_multi_beveled_box((x, sy, z + 0.042), (width - 0.068, 0.022, 0.020), bevel=0.005, mat_idx=MAT_CAST_STEEL)


def _build_boarding_ladders(root, collection, materials):
    parts = {}
    color = (0.37, 0.80, 0.53, 1.0)
    x, y = 4.90, -12.867
    left = MeshBuilder()
    z_bottom, z_top = 0.93, 5.46
    for sx in (x - 0.294, x + 0.294):
        left.add_multi_beveled_box((sx, y + 0.013, (z_bottom + z_top) * 0.5), (0.038, 0.115, z_top - z_bottom),
                                   bevel=0.010, mat_idx=MAT_CAST_STEEL)
        for dy in (-0.043, 0.062):
            left.add_multi_beveled_box((sx, y + dy, (z_bottom + z_top) * 0.5), (0.088, 0.025, z_top - z_bottom),
                                       bevel=0.009, mat_idx=MAT_MACHINED_STEEL)
        for z in (1.78, 2.57, 3.35, 4.49):
            left.add_multi_beveled_box((sx, y + 0.053, z), (0.111, 0.144, 0.133), bevel=0.022, mat_idx=MAT_CAST_STEEL)
            _fastener(left, (sx, y - 0.023, z), 0.032, axis="Y")
    _grated_landing(left, x, -12.891, 1.035, 0.688, 0.286)
    _grated_landing(left, x, -12.458, 4.537, 0.688, 0.836)
    _grated_landing(left, 4.377, -11.211, 4.537, 0.955, 1.819)
    left.add_multi_beveled_box((4.567, -12.071, 4.52), (0.51, 0.234, 0.123), bevel=0.028, mat_idx=MAT_CAST_STEEL)
    for sy in (-11.64, -10.67):
        left.add_beam_span((3.58, sy + 0.044, 3.68), (4.75, sy, 4.51), 0.158, 0.166, mat_idx=MAT_CAST_STEEL)
        left.add_multi_beveled_box((3.82, sy + 0.06, 3.95), (0.20, 0.30, 0.37), bevel=0.034, mat_idx=MAT_CAST_STEEL)
        _fastener(left, (3.935, sy + 0.059, 4.021), 0.042)
        left.add_tube_span((4.801, sy, 4.55), (4.801, sy, 5.194), 0.029, segments=12, mat_idx=MAT_CAST_STEEL)
    left.add_tube_span((4.801, -12.06, 5.194), (4.801, -10.67, 5.194), 0.032, segments=14, mat_idx=MAT_CAST_STEEL)

    # Below the low cage the only mounting path is through the outboard wing.
    left.add_multi_beveled_box((4.727, -12.902, 2.57), (0.318, 0.235, 0.218), bevel=0.037, mat_idx=MAT_CAST_STEEL)
    left.add_extruded_xz([(4.588, 2.58), (4.874, 2.58), (4.770, 2.302), (4.614, 2.31)],
                        y_center=-12.903, thickness=0.102, mat_idx=MAT_CAST_STEEL)
    for z in (2.509, 2.629):
        _fastener(left, (4.717, -13.026, z), 0.046, axis="Y")
    for z in (3.33, 4.54):
        left.add_multi_beveled_box((4.341, -12.35, z), (0.97, 0.26, 0.215), bevel=0.042, mat_idx=MAT_CAST_STEEL)
        left.add_beam_span((4.694, -12.37, z), (4.645, -12.86, z), 0.19, 0.144, mat_idx=MAT_CAST_STEEL)
        left.add_beam_span((4.575, -12.30, z + 0.052), (5.146, -12.85, z + 0.052), 0.108, 0.112, mat_idx=MAT_CAST_STEEL)
        for sx in (3.96, 4.69):
            _fastener(left, (sx, -12.49, z), 0.047, axis="Y")

    for z in (2.735, 3.38, 4.02, 4.69, 5.34):
        loop = [(x + 0.325 * math.cos(t), y - 0.182 * math.sin(t), z) for t in np.linspace(0.0, math.pi, 25)]
        left.add_curved_tube(loop, 0.027, radial_segments=12, mat_idx=MAT_CAST_STEEL)
    for offset, dy in ((-0.213, -0.143), (0.0, -0.179), (0.213, -0.143)):
        left.add_tube_span((x + offset, y + dy, 2.733), (x + offset, y + dy, 5.35), 0.018, segments=12, mat_idx=MAT_CAST_STEEL)
    for sx in (x - 0.31, x + 0.31):
        left.add_curved_tube([(sx, y - 0.015, 4.17), (sx, y - 0.029, 5.59), (sx, y + 0.09, 5.77),
                              (sx, -12.21, 5.77), (sx, -12.07, 5.57), (sx, -12.07, 4.53)],
                             0.032, radial_segments=16, mat_idx=MAT_CAST_STEEL)
    left.add_multi_beveled_box((5.083, -12.988, 2.44), (0.196, 0.110, 0.29), bevel=0.030, mat_idx=MAT_CAST_STEEL)
    left.add_multi_beveled_box((5.083, -13.051, 2.45), (0.123, 0.033, 0.198), bevel=0.015, mat_idx=MAT_AMBER_BEACON)
    parts["ladder_left"] = _part(left, "CN171_FrontLeftLadder", collection, root, materials, color, "ladder_left")

    right = MeshBuilder()
    right_x, right_y = -4.56, -8.87
    for sy in (right_y - 0.289, right_y + 0.289):
        right.add_multi_beveled_box((right_x, sy, 2.765), (0.093, 0.068, 3.15), bevel=0.016, mat_idx=MAT_CAST_STEEL)
        right.add_tube_span((right_x, sy, 4.19), (-4.175, sy, 4.48), 0.033, segments=16, mat_idx=MAT_MACHINED_STEEL)
        for z in (2.10, 3.23, 4.24):
            right.add_multi_beveled_box((-4.31, sy, z), (0.54, 0.124, 0.144), bevel=0.025, mat_idx=MAT_CAST_STEEL)
            _fastener(right, (-4.590, sy, z), 0.037)
    _grated_landing(right, -4.422, right_y, 1.365, 0.398, 0.686)
    _grated_landing(right, -4.364, right_y, 4.318, 0.523, 0.769)
    parts["ladder_right"] = _part(right, "CN171_RightServiceLadder", collection, root, materials, color, "ladder_right")

    rear = MeshBuilder()
    # Relocated cleanly outboard onto the rear armored tailgate's left-mid bay (X = -1.10,
    # centered between vertical ribs X = -1.82 and -0.38) with full toe clearance & zero clipping.
    rear_y = 13.56
    for lx in (-1.385, -0.815):
        rear.add_multi_beveled_box((lx, rear_y, 6.62), (0.091, 0.118, 3.16), bevel=0.016, mat_idx=MAT_CAST_STEEL)
        # Top curved grab-rail loops anchoring neatly onto the tailgate top header cap (Z = 8.06..8.48)
        rear.add_curved_tube(
            [(lx, rear_y, 8.08), (lx, rear_y, 8.44), (lx, 13.42, 8.54), (lx, 13.14, 8.46), (lx, 13.08, 8.18)],
            0.030, radial_segments=14, mat_idx=MAT_CAST_STEEL,
        )
    for z in (5.32, 6.46, 7.72):
        rear.add_multi_beveled_box((-1.10, 13.41, z), (0.78, 0.30, 0.11), bevel=0.024, mat_idx=MAT_CAST_STEEL)
        for lx in (-1.385, -0.815):
            _fastener(rear, (lx, rear_y + 0.062, z), 0.030, axis="Y")
    parts["ladder_rear"] = _part(rear, "CN171_RearInspectionLadder", collection, root, materials, color)

    rung = MeshBuilder()
    rung.add_multi_beveled_box((0.0, 0.0, 0.0), (0.606, 0.113, 0.051), bevel=0.012, mat_idx=MAT_CAST_STEEL)
    for sx in np.linspace(-0.249, 0.249, 12):
        rung.add_multi_beveled_box((sx, -0.019, 0.028), (0.022, 0.078, 0.020), bevel=0.007,
                                   rot_euler=(0, 0.0, math.radians(23)), mat_idx=MAT_MACHINED_STEEL)
    for sx in (-0.279, 0.279):
        _fastener(rung, (sx, -0.051, -0.006), 0.026, axis="Y")
    shared = rung.build_mesh("CN171_SharedLadderRung_Mesh", materials=materials)
    parts["ladder_rungs"] = []
    for key, prefix, count, rx, ry, z0, dz, yaw in (
        ("ladder_left", "LadderFrontLeft", 13, x, y, 1.177, 0.346, 0.0),
        ("ladder_right", "LadderRightSide", 8, right_x, right_y, 1.54, 0.357, math.pi * 0.5),
        ("ladder_rear", "LadderRear", 9, -1.10, rear_y + 0.016, 5.20, 0.340, math.pi),
    ):
        parts[key]["cn171_coupling_obstruction"] = True
        for k in range(count):
            obj = instantiate_mesh(shared, name=f"{prefix}_Rung_{k + 1:02d}", location=(rx, ry, z0 + k * dz),
                                   rotation_euler=(0.0, 0.0, yaw), collection=collection, parent=parts[key], viewport_color=color)
            if key != "ladder_rear":
                obj["cn171_audit_role"] = key
            obj["cn171_coupling_obstruction"] = True
            parts["ladder_rungs"].append(obj)
    return parts


def _add_mirrors(mb):
    for z in (4.67, 5.43):
        mb.add_multi_beveled_box((3.83, -10.14, z), (0.24, 0.31, 0.24), bevel=0.034, mat_idx=MAT_CAST_STEEL, mirror_x=True)
        for dy in (-0.095, 0.095):
            _fastener(mb, (3.969, -10.14 + dy, z), 0.031, mirror_x=True)
        mb.add_tube_span((3.91, -10.18, z), (4.64, -10.42, z + 0.066), 0.047, segments=18,
                         mat_idx=MAT_CAST_STEEL, mirror_x=True)
    mb.add_tube_span((3.96, -10.13, 4.69), (4.59, -10.43, 5.41), 0.034, segments=16, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    mb.add_tube_span((4.648, -10.43, 4.73), (4.648, -10.43, 5.49), 0.047, segments=18, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    mb.add_multi_beveled_box((4.642, -10.42, 5.145), (0.295, 0.30, 0.56), bevel=0.057, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    mb.add_multi_beveled_box((4.642, -10.267, 5.145), (0.227, 0.028, 0.455), bevel=0.016, mat_idx=MAT_MIRROR, mirror_x=True)
    mb.add_lathe([(0.118, -0.084), (0.148, -0.047), (0.150, 0.019), (0.135, 0.039)], axis="Y",
                 center=(4.641, -10.37, 4.716), segments=36, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    mb.add_lathe([(0.132, -0.012), (0.130, 0.006), (0.113, 0.017), (0.074, 0.027), (0.020, 0.036)], axis="Y",
                 center=(4.641, -10.325, 4.716), segments=40, mat_idx=MAT_MIRROR, mirror_x=True)
    for dx in (-0.185, 0.185):
        mb.add_curved_tube([(4.64 + dx, -10.34, 4.54), (4.64 + dx, -10.58, 4.65), (4.64 + dx, -10.61, 5.42),
                            (4.64 + dx, -10.34, 5.48)], 0.024, radial_segments=14, mat_idx=MAT_CAST_STEEL, mirror_x=True)
    for z in (4.57, 4.87, 5.44):
        mb.add_tube_span((4.45, -10.59, z), (4.83, -10.59, z), 0.025, segments=14, mat_idx=MAT_CAST_STEEL, mirror_x=True)


def build_greebles(
    root: bpy.types.Object,
    collection: bpy.types.Collection,
    materials: list[bpy.types.Material],
) -> dict[str, object]:
    mb_struct = MeshBuilder()
    mb_lights = MeshBuilder()

    # --- A. DEEP-RECESSED MULTI-CAVITY FRONT HEADLAMP ARRAYS + STEEL CRASH CAGES (Y = -12.38) ---
    # Each side has a deep armored bucket with 3 individual recessed optical cavities + welded protective cage!
    for sx in (-1.0, +1.0):
        cx = sx * 2.86
        cy = -12.34
        cz = 3.36
        # Heavy recessed outer bezel frame (top, bottom, left, right walls creating true deep cavity!)
        mb_struct.add_multi_beveled_box((cx, cy, cz + 0.44), (1.76, 0.44, 0.12), bevel=0.02, mat_idx=MAT_CHASSIS_DARK)
        mb_struct.add_multi_beveled_box((cx, cy, cz - 0.44), (1.76, 0.44, 0.12), bevel=0.02, mat_idx=MAT_CHASSIS_DARK)
        mb_struct.add_multi_beveled_box((cx - 0.84, cy, cz), (0.12, 0.44, 0.96), bevel=0.02, mat_idx=MAT_CHASSIS_DARK)
        mb_struct.add_multi_beveled_box((cx + 0.84, cy, cz), (0.12, 0.44, 0.96), bevel=0.02, mat_idx=MAT_CHASSIS_DARK)
        mb_struct.add_box((cx, cy + 0.16, cz), (1.68, 0.10, 0.86), mat_idx=MAT_CHASSIS_DARK)  # backplate
        # Vertical internal dividers splitting into 3 distinct optical lamp cavities!
        for div_x in (-0.28, +0.28):
            mb_struct.add_box((cx + div_x, cy + 0.02, cz), (0.07, 0.34, 0.82), mat_idx=MAT_TRIM_LIGHT)
        # 3 recessed twin-row optical headlamp emitters inside cavities
        for lamp_dx in (-0.55, 0.0, +0.55):
            mb_lights.add_box((cx + lamp_dx, cy + 0.08, cz + 0.18), (0.42, 0.08, 0.24), mat_idx=MAT_HEADLAMP)
            mb_lights.add_box((cx + lamp_dx, cy + 0.08, cz - 0.18), (0.42, 0.08, 0.22), mat_idx=MAT_HEADLAMP)
            mb_struct.add_cylinder((cx + lamp_dx, cy + 0.04, cz + 0.18), 0.13, 0.17, 0.09, segments=14, axis="Y", mat_idx=MAT_CHROME_ROD)
        # Welded external tubular steel crash-guard cage + horizontal & vertical guard mesh bars
        cage_y = cy - 0.26
        for bz in (cz - 0.36, cz - 0.12, cz + 0.12, cz + 0.36):
            mb_struct.add_tube_span((cx - 0.88, cage_y, bz), (cx + 0.88, cage_y, bz), 0.024, segments=8, mat_idx=MAT_TRIM_LIGHT)
        for bx_off in (-0.88, -0.44, 0.0, +0.44, +0.88):
            mb_struct.add_tube_span((cx + bx_off, cage_y, cz - 0.40), (cx + bx_off, cage_y, cz + 0.40), 0.022, segments=8, mat_idx=MAT_TRIM_LIGHT)
        # Corner mounting standoffs back to armor hull
        for bx_off in (-0.86, +0.86):
            for bz in (cz - 0.38, cz + 0.38):
                mb_struct.add_tube_span((cx + bx_off, cage_y, bz), (cx + bx_off, cy + 0.10, bz), 0.026, segments=8, mat_idx=MAT_CHASSIS_DARK)

    # Lower auxiliary amber fog pods tucked inside bumper mount bays
    mb_struct.add_multi_beveled_box((0.92, -12.35, 3.05), (0.66, 0.24, 0.32), bevel=0.03, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb_lights.add_box((0.92, -12.46, 3.05), (0.52, 0.08, 0.18), mat_idx=MAT_AMBER_BEACON, mirror_x=True)

    # --- C. ICONIC VERTICAL WARM-AMBER CAB PILLAR BEACON HOUSING (f0030 / f0042, with fins & steel frame!) ---
    for sx in (-1.0, +1.0):
        bx = sx * 4.02
        by = -6.55
        bz = 4.92
        mb_struct.add_multi_beveled_box((bx, by, bz), (0.30, 0.58, 1.38), bevel=0.04, mat_idx=MAT_CHASSIS_DARK)
        # Horizontal cooling heat-sink fins wrapping top & bottom of beacon housing
        for fz in (bz - 0.58, bz - 0.48, bz + 0.48, bz + 0.58):
            mb_struct.add_box((bx + sx * 0.08, by, fz), (0.28, 0.64, 0.045), mat_idx=MAT_TRIM_LIGHT)
        # Protective vertical steel guard bars over glowing amber lens
        for gy in (by - 0.14, by + 0.14):
            mb_struct.add_tube_span((bx + sx * 0.21, gy, bz - 0.55), (bx + sx * 0.21, gy, bz + 0.55), 0.018, segments=8, mat_idx=MAT_TRIM_LIGHT)
        mb_lights.add_box((bx + sx * 0.14, by, bz), (0.10, 0.36, 1.06), mat_idx=MAT_AMBER_BEACON)

    # Roof brow marker lamps, dump skirt clearance lamps & rear caged tail-light clusters
    for mx in (-2.55, -0.85, +0.85, +2.55):
        mb_struct.add_box((mx, -10.90, 5.90), (0.40, 0.18, 0.16), mat_idx=MAT_CHASSIS_DARK)
        mb_lights.add_box((mx, -10.99, 5.90), (0.30, 0.06, 0.10), mat_idx=MAT_AMBER_BEACON)
    for sy in (+1.40, +4.45, +7.45, +10.45):
        mb_struct.add_box((4.22, sy, 3.85), (0.12, 0.44, 0.20), mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
        mb_lights.add_box((4.28, sy, 3.85), (0.06, 0.34, 0.12), mat_idx=MAT_RED_TAILLAMP, mirror_x=True)
    # Rear brake/hazard cluster with protective cage (seated cleanly beneath rear tailgate sill)
    mb_struct.add_multi_beveled_box((2.35, +12.90, 4.74), (1.52, 0.34, 0.44), bevel=0.04, mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb_lights.add_box((2.35, +13.07, 4.74), (1.30, 0.08, 0.26), mat_idx=MAT_RED_TAILLAMP, mirror_x=True)
    for rz in (4.64, 4.74, 4.84):
        mb_struct.add_tube_span((1.62, +13.14, rz), (3.08, +13.14, rz), 0.018, segments=8, mat_idx=MAT_TRIM_LIGHT, mirror_x=True)

    # Tailgate warning reflector chevron strips & upper corner marker lamps on outer tailgate face
    for idx_c, dx_c in enumerate((-0.27, -0.09, +0.09, +0.27)):
        mat_c = MAT_AMBER_BEACON if idx_c % 2 == 0 else MAT_RED_TAILLAMP
        mb_lights.add_box((2.48 + dx_c, +13.352, 5.84), (0.14, 0.032, 0.18),
                          rot_euler=(0.0, 0.30, 0.0), mat_idx=mat_c, mirror_x=True)
    mb_lights.add_box((3.74, +13.368, 7.68), (0.36, 0.042, 0.12), mat_idx=MAT_RED_TAILLAMP, mirror_x=True)
    for rz in (7.62, 7.74):
        mb_struct.add_tube_span((3.52, +13.40, rz), (3.96, +13.40, rz), 0.014, segments=8, mat_idx=MAT_TRIM_LIGHT, mirror_x=True)

    _add_mirrors(mb_struct)

    # Dual vertical exhaust stacks with heat-shield rings behind cab
    mb_struct.add_cylinder((2.58, -5.20, 5.25), 0.22, 0.22, 2.95, segments=20, axis="Z", mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb_struct.add_cylinder((2.58, -5.20, 5.10), 0.29, 0.29, 1.85, segments=20, axis="Z", mat_idx=MAT_TRIM_LIGHT, mirror_x=True)
    for ez in (4.35, 4.85, 5.35, 5.85):
        mb_struct.add_cylinder((2.58, -5.20, ez), 0.315, 0.315, 0.07, segments=20, axis="Z", mat_idx=MAT_CHASSIS_DARK, mirror_x=True)
    mb_struct.add_cylinder((2.58, -5.06, 6.76), 0.20, 0.18, 0.38, segments=16, axis="Y", mat_idx=MAT_CHASSIS_DARK, mirror_x=True)

    # Dump canopy top safety handrail
    for rx in (-3.45, -1.72, 0.0, +1.72, +3.45):
        mb_struct.add_tube_span((rx, -2.28, 8.20), (rx, -2.28, 8.65), 0.032, segments=8, mat_idx=MAT_TRIM_LIGHT)
    mb_struct.add_tube_span((-3.45, -2.28, 8.65), (+3.45, -2.28, 8.65), 0.035, segments=8, mat_idx=MAT_TRIM_LIGHT)

    greebles_obj = mb_struct.build_object(
        "CN171_CabAndBedFittings",
        collection=collection,
        parent=root,
        materials=materials,
        viewport_color=(0.26, 0.80, 0.54, 1.0),
    )
    lights_obj = mb_lights.build_object(
        "CN171_LightingArray",
        collection=collection,
        parent=root,
        materials=materials,
        viewport_color=(1.00, 0.84, 0.16, 1.0),
    )
    greebles_obj["cn171_coupling_obstruction"] = True
    lights_obj["cn171_coupling_obstruction"] = True
    return {"greebles": greebles_obj, "lights": lights_obj, **_build_boarding_ladders(root, collection, materials)}


# ---------------------------------------------------------------------------
# 4. MATERIAL ASSIGNMENT & PUBLIC BUILD ENTRYPOINT
# ---------------------------------------------------------------------------
def assign_materials(parts: dict[str, object], mode: str = "part_color") -> None:
    part_colors = {
        "chassis": (0.28, 0.34, 0.44, 1.0),
        "cab": (0.22, 0.54, 0.86, 1.0),
        "glass": (0.45, 0.84, 0.98, 1.0),
        "dump_bed": (0.86, 0.56, 0.22, 1.0),
        "greebles": (0.26, 0.80, 0.54, 1.0),
        "lights": (1.00, 0.84, 0.16, 1.0),
    }
    for key, obj in parts.items():
        if not isinstance(obj, bpy.types.Object):
            continue
        if mode == "whitebox":
            obj.color = (0.78, 0.80, 0.84, 1.0)
        elif key in part_colors:
            obj.color = part_colors[key]


def build_hero_haul_truck(
    name: str = "HeroHaulTruck_CN171_v3",
    collection: bpy.types.Collection | None = None,
    parent: bpy.types.Object | None = None,
) -> dict[str, object]:
    """Build the standalone CN171 v3 at local origin with the tread crowns on Z=0."""
    target_col = collection or bpy.context.scene.collection
    materials = _make_material_palette()

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "ARROWS"
    root.empty_display_size = 3.0
    target_col.objects.link(root)
    if parent is not None:
        root.parent = parent

    chassis_parts = build_chassis(root, target_col, materials)
    sub_parts = build_sub_assemblies(root, target_col, materials)
    greeble_parts = build_greebles(root, target_col, materials)

    coupling_parts = {
        **_build_fifth_wheel(root, target_col, materials),
        **_build_gooseneck(root, target_col, materials),
        **_build_lift_cylinders(root, sub_parts["dump_front_bulkhead"], target_col, materials),
        "hydraulic_jumpers": _build_hydraulic_jumpers(root, target_col, materials),
    }
    all_parts = {**chassis_parts, **sub_parts, **greeble_parts, **coupling_parts}
    assign_materials(all_parts, mode="part_color")

    bpy.context.view_layer.update()
    mins = np.array([math.inf, math.inf, math.inf], dtype=np.float64)
    maxs = np.array([-math.inf, -math.inf, -math.inf], dtype=np.float64)
    tri_counts: dict[bpy.types.Mesh, int] = {}
    root_inverse = root.matrix_world.inverted_safe()
    total_instance_tris = 0

    def walk(obj: bpy.types.Object) -> None:
        nonlocal total_instance_tris
        if obj.type == "MESH" and obj.data:
            mesh = obj.data
            if mesh not in tri_counts:
                tri_counts[mesh] = sum(len(p.vertices) - 2 for p in mesh.polygons)
            total_instance_tris += tri_counts[mesh]
            M = root_inverse @ obj.matrix_world
            for corner in obj.bound_box:
                p = M @ Vector(corner)
                mins[:] = np.minimum(mins, [p.x, p.y, p.z])
                maxs[:] = np.maximum(maxs, [p.x, p.y, p.z])
        for child in obj.children:
            walk(child)

    walk(root)
    unique_tris = sum(tri_counts.values())
    unique_verts = sum(len(m.vertices) for m in tri_counts)

    wheel_d = TIRE_OUTER_RADIUS * 2.0
    axle1_y, axle2_y = AXLES_Y[0][1], AXLES_Y[1][1]
    axle3_y, axle4_y = AXLES_Y[2][1], AXLES_Y[3][1]
    gap12_clear = abs(axle2_y - axle1_y) - wheel_d
    gap34_clear = abs(axle4_y - axle3_y) - wheel_d

    metrics = {
        "asset_name": name,
        "local_axes": {"forward": "-Y", "up": "+Z", "camera_facing_right": "-X", "left_ladder_side": "+X"},
        "bbox_min_m": [round(float(x), 4) for x in mins],
        "bbox_max_m": [round(float(x), 4) for x in maxs],
        "dimensions_m": {
            "width_x": round(float(maxs[0] - mins[0]), 4),
            "length_y": round(float(maxs[1] - mins[1]), 4),
            "height_z": round(float(maxs[2] - mins[2]), 4),
        },
        "cab_roof_height_m": CAB_ROOF_Z,
        "cab_exoskeleton_height_m": 6.67,
        "dump_canopy_height_m": DUMP_CANOPY_Z,
        "cab_to_canopy_height_ratio": round(CAB_ROOF_Z / DUMP_CANOPY_Z, 4),
        "wheel_diameter_m": round(wheel_d, 4),
        "wheel_width_m": round(TIRE_WIDTH, 4),
        "axle_1_2_center_dist_m": round(abs(axle2_y - axle1_y), 4),
        "axle_1_2_clear_gap_m": round(gap12_clear, 4),
        "axle_1_2_gap_in_diameters": round(gap12_clear / wheel_d, 4),
        "axle_3_4_gooseneck_clear_gap_m": round(gap34_clear, 4),
        "axle_3_4_gap_in_diameters": round(gap34_clear / wheel_d, 4),
        "axle_count": len(AXLES_Y),
        "wheel_count": len(AXLES_Y) * 2,
        "ground_contact_z_m": round(float(mins[2]), 5),
        "chassis_rail_bottom_z_m": 1.83,
        "unique_mesh_datablocks": len(tri_counts),
        "unique_vertices": unique_verts,
        "unique_triangles": unique_tris,
        "instanced_total_triangles": total_instance_tris,
        "instancing_savings_pct": round((1.0 - unique_tris / max(1, total_instance_tris)) * 100.0, 1),
    }

    return {
        "root": root,
        "parts": all_parts,
        "materials": materials,
        "metrics": metrics,
    }
