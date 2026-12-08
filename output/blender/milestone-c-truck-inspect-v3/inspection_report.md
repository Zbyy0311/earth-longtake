# Hero Heavy Articulated Mining Haul Truck (`CN171`) — v3 Standalone Inspection Report

**Status**: **PASS (Standalone v3 Inspection Gate Ready for User Sign-Off — NOT yet mounted into scene)**  
**Asset**: `HeroHaulTruck_CN171_v3` (`hero_haul_truck_v3.blend`)  
**Visual Reference**: *The Wandering Earth* (2019) original film (`crop=920:360:0:0`, `f0000` / `f0012` / `f0021` / `f0042` / `f0086` / `f0098`)  
**Pipeline**: Gemini 4 Neon (Architecture & Final Verification) + Codex `gpt-6.2-sol` (`effort=max`, Implementation)  
**Hardware**: NVIDIA GeForce RTX 4060 Ti (8,188 MiB VRAM), Blender 5.3.0, Cycles OptiX (64 spp, no adaptive sampling, OptiX Denoiser)

---

## 1. Quantitative Acceptance Matrix (from `asset_metrics.json`)

| Acceptance Metric | Target / Contract | v2 Baseline | **v3 Observed** | Status |
| :--- | :--- | ---: | ---: | :---: |
| **Unique Triangles** | `250,000 – 650,000` (zero blind subdiv) | `96,398` | **`567,094`** | PASS |
| **Instanced Total Triangles** | GPU instanced (12 wheels, 16 ribs, 30 rungs) | `232,750` | **`1,406,086`** (`59.7%` saved) | PASS |
| **Peak VRAM (Cycles OptiX 64 spp)** | `<= 5,500 MiB` (`5.37 GiB`) | `3,479 MiB` | **`3,684 MiB`** (`3.60 GiB`) | PASS |
| **Single-Frame Render Time (64 spp)** | Interactive / fast on 4060 Ti | `0.75 – 0.94 s` | **`0.95 – 1.19 s`** | PASS |
| **Dimensions (`L × W × H`)** | Movie-calibrated CN171 | `26.59 × 9.63 × 8.68 m` | **`26.56 × 10.12 × 8.69 m`** | PASS |
| **1–2 Axle Clear Gap Ratio** | `1.50 – 1.70 × D` (`D = 2.66 m`) | `1.594 × D` (`4.24 m`) | **`1.594 × D`** (`4.24 m`) | PASS |
| **Cab Roof / Dump Canopy Height Ratio** | `<= 0.75` (`5.98 m / 8.35 m`) | `0.7162` | **`0.7162`** | PASS |
| **Ground Contact (`Z_min`, all 12 tires)** | `|Z_min| <= 0.002 m` | `0.00069 m` | **`0.00000 m`** (all 12 wheels) | PASS |
| **Degenerate Faces / Non-Finite Verts** | `0` / `0` | `0` / `0` | **`0` / `0`** (`44` unique meshes) | PASS |
| **Gooseneck ↔ Fifth-Wheel Seating** | Overlap `>= 0.01 m`, Air Gap `= 0.00 m` | Disconnected gap | **Overlap `0.040 m`, Gap `0.000 m`** (`378` samples) | PASS |
| **Kingpin Lock & Spine Splice** | Locked in twin jaws, Splice `>= 1.0 m` | Unanchored | **Locked (`0.00425 m`), Splice `2.500 m`** | PASS |
| **Lift Cylinder Clevises (4 ends)** | All 4 pinned inside real welded ears | Lower floated | **All 4/4 `anchored = true`** | PASS |
| **`+X` Front Ladder Steering Clearance** | `>= 0.25 m` across `±28°` steer, `X_min >= 4.48 m` | Blocked tire tread | **`0.3808 m`** (cont. bound `0.3645 m`), **`X_min = 4.548 m`** | PASS |
| **`-X` Service Ladder Steering Clearance** | `>= 0.25 m` across `±28°` steer | Unaudited | **`0.5358 m`** (cont. bound `0.5179 m`) | PASS |
| **`+X` Ladder Framing (`0.00s_inspect`)** | Right band `u ∈ [0.60, 0.96]` | Blocked tire | **`u = [0.642, 0.787]`** (`77.0%` height, `641` rays) | PASS |

> **Transparent Engineering Note on Frozen Phase-1 `0.00s` Camera (`frame_0p00s_anchor`)**:
> In the un-tweaked frozen Phase-1 Three.js camera (`v2-full-cam-r7`, `t = 0.00s`), even the **inner wall** of the left-front (`+X`) tire projects outside the right frame border (`left_front_tire_inner_u = 1.0578`, `outer_u = 1.1518`), so any ladder placed strictly outboard of the tire tread (`X >= 4.48 m`) necessarily projects at `u = [0.991, 1.257]` in that old camera. This directly corresponds to Milestone C TODO Item 1 (adjusting `0–1.8s` camera framing after mounting the true-width Hero truck into Blender). In both `0.00s_inspect` (`u = [0.642, 0.787]`) and exact `0.88s`, the `+X` ladder frames cleanly on the right edge with zero tire interference.

---

## 2. Summary of v3 Upgrades

1. **Cinema-Grade Mechanical Detail (`567,094` unique tris / `1,406,086` instanced tris, `3.60 GiB` peak VRAM)**:
   - Added pure-NumPy multi-bevel plates, recessed inspection hatches (with twin barrel hinges, D-handles & perimeter hex bolts), pipe P-clamps, forged recovery D-shackles, and open-web diagonal trusses in `blender/slib/mesh_builder.py`.
   - Overhauled the front cylindrical crash roller (`0.00s` hero close-up) with interlocking machined beveled impact blocks, heavy forged end pivot housings, twin hydraulic buffer cylinders, yellow bow recovery D-shackles, recessed cable winch drum, multi-cavity caged headlamps, and ribbed lower skid armor.
   - Eliminated flat-block feel across the cab & dump bed: layered overlapping multi-bevel armor with shadow seams, recessed inspection hatches, armored conduit runs with P-clamps, multi-bar mirror brackets with cages, 4-pod roof LED work-light bar, open-web I-beam diagonal canopy truss struts, deeper chevron + shoulder tire lugs, 24 beadlock bolts + 16 hub flange bolts, ventilated brake discs/calipers, and 4-link coil-over suspension with piggyback reservoirs.
2. **Hard Red-Line Fix — Tractor ↔ Dump Trailer Gooseneck Coupling**:
   - Constructed a full-width bolted tractor rear saddle deck over Axles 2–3 with tapered rear lead-in skid ramps, trunnion pivot pedestals, beveled cast-steel fifth-wheel turntable with V-throat horns, twin forged locking jaws, and `-X` release handle.
   - Extended the trailer tri-axle I-beam rails forward into a continuous twin-box-girder gooseneck + bolted splice bulkhead (`2.500 m` overlap) seating flush onto the fifth-wheel plate (`0.040 m` overlap, `0.000 m` vertical air gap across 378 BVHTree samples) with central kingpin locked in the jaws.
   - Anchored all four ends of the twin 3-stage telescoping hydraulic lift cylinders inside double-eared clevis brackets welded into the gooseneck/spine knee and dump front bulkhead, with bolted bulkhead manifolds, rigid/corrugated jumper hoses, and an articulated steel cable drag chain.
3. **`+X` Left-Front Boarding Ladder Relocation**:
   - Moved outboard onto the front-left cheek wing bracket (`X_min = 4.548 m` vs tire outer face `4.280 m`), achieving `0.381 m` minimum clearance (`0.364 m` continuous lower bound across `±28°` steering) and zero tread overlap while keeping upper catwalk, safety cage hoops, and right-edge visual framing intact.

---

## 3. Standalone v3 Cycles OptiX 64 spp Benchmark (`RTX 4060 Ti`)

| Shot | Resolution | Wall Time | Baseline VRAM | Peak VRAM | Delta VRAM | Output |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `0.00s_inspect` | `1024×400` | `1.175 s` | `2,720 MiB` | **`3,684 MiB`** | `+964 MiB` | `cycles_0p00s_front_roller_ladder_64spp.png` |
| `1.76s_inspect` | `1024×400` | `1.018 s` | `3,062 MiB` | `3,522 MiB` | `+460 MiB` | `cycles_1p76s_cab_closeup_64spp.png` |
| `coupling_side` | `1024×540` | `0.947 s` | `3,062 MiB` | `3,532 MiB` | `+470 MiB` | `cycles_coupling_side_64spp.png` |
| `coupling_34_front` | `1024×540` | `0.996 s` | `3,111 MiB` | `3,534 MiB` | `+423 MiB` | `cycles_coupling_34_front_64spp.png` |
| `coupling_34_rear` | `1024×540` | `1.186 s` | `3,131 MiB` | `3,532 MiB` | `+401 MiB` | `cycles_coupling_34_rear_64spp.png` |
| `coupling_top` | `1024×540` | `1.124 s` | `3,340 MiB` | `3,550 MiB` | `+210 MiB` | `cycles_coupling_top_64spp.png` |

---

## 4. Verification Commands Executed (Exit Code `0`)

```powershell
E:\software\blender\blender.exe --background --factory-startup --python blender/scripts/inspect_asset.py -- --asset hero_haul_truck --bridge output/bridge/v2-full-cam-r7 --ref-dir output/blender/milestone-c-truck-inspect/ref_frames --out output/blender/milestone-c-truck-inspect-v3
python blender/scripts/compose_inspect_sheets.py --out output/blender/milestone-c-truck-inspect-v3 --ref-dir output/blender/milestone-c-truck-inspect/ref_frames
```

---

## 5. Deliverables Index

- **Gooseneck / Fifth-Wheel Coupling 4-View Cycles Sheet**: `coupling_closeup_sheet.png`
- **0.00s Front Roller & Outboard `+X` Ladder (Cycles 64 spp)**: `cycles_0p00s_front_roller_ladder_64spp.png`
- **1.76s Layered Cab, Hatches, Canopy Truss & Hubs (Cycles 64 spp)**: `cycles_1p76s_cab_closeup_64spp.png`
- **4-View Whitebox Orthos & 3/4**: `whitebox_4view.png`
- **Part-Color & Crisp Wireframe Topology**: `partcolor_and_wireframe.png`
- **3.60s Side Silhouette Overlay & Dimension Audit**: `side_3p60s_movie_overlay.png`
- **4-Camera Movie Comparison (`0.00s / 0.88s / 1.76s / 3.60s`)**: `movie_camera_comparison.png`
- **Standalone Asset `.blend` & Metrics**: `hero_haul_truck_v3.blend`, `asset_metrics.json`
