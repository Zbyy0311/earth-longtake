# Milestone C Stage 1 Layout v3 Report (`0.00–6.00s` Parallel-Line Alignment + Armored Rear Tailgate)

## 1. Executive Summary

- **Deliverable Directory**: `output/blender/milestone-c-stage1-layout-v3/`
- **Overall Status**: **ALL 7 AUTOMATED HARD GATES PASSED (`all_gates_pass = true`)**, **Tailgate Geometric QA PASSED (`hard_metrics_pass = true`)**, and **1K60 Comparison MP4 PASSED (`mp4_verify_pass = true`)**.
- **Scope Completed**:
  1. **Heavy Armored Rear Tailgate (`HeroHaulTruck_CN171_v3`)**: Closed the open `+Y` dump-bed rear trough in `blender/slib/assets/hero_haul_truck.py` with zero light-leak gaps (`0 / 500` rays leaked), film-grade vertical/horizontal ribs, chamfered armor inlays, countersunk bolt arrays, triple top swing-up hinges, bottom left/right mechanical J-hook latches with hydraulic actuators, warning chevron reflectors & caged marker lamps, and cleanly relocated `CN171_RearInspectionLadder` outboard onto the tailgate's dedicated left-mid bay (`X = -1.10`) with zero ore/ladder clipping. Automatically GPU-instanced across Hero + all 4 traffic trucks with **exact `44` unique mesh datablocks** and **`0` extra unique meshes/tris**.
  2. **Parallel-Line Screen Tilt Correction (`3.55–5.90s`)**: Eliminated the v2 downward-right perspective tilt at `4.73s` (`+2.07° → -0.32°`), `4.98s` (`+1.93° → -0.35°`), and `5.33s` (`+1.24° → +0.09°`) **100% via Priority-1 pure geometric `C²` along-road camera shift (`+dy_h`) + matching `-dyaw`** (`Roll = 0.000°`, `0` roll oscillation), keeping all vehicles strictly upright with `Z_min = 0.00000 m`.
  3. **Strict Two-End Zero-Regression Protection**:
     - `0.00–3.50s` (`i ∈ [0, 211)`): **exact `0.0` diff** vs user-approved v2 camera.
     - `6.00–54.25s` (`i ∈ [360, 3255)`, `2,895` frames / `3,064` scene camera entries): **exact `0.0` diff** vs frozen `v2-full-cam-r7` bridge timeline (`exact_merge_pass = true` from `i = 354 / 5.90s`).

---

## 2. HeroHaulTruck_CN171_v3 Heavy Armored Rear Tailgate Audit

| Metric | Value | Gate / Target | Status |
| :--- | :---: | :---: | :---: |
| Unique Mesh Datablocks (Fleet-wide) | `44` (`+0` extra) | `== 44`, `extra == 0` | PASS |
| Unique Triangles (Fleet-wide) | `587,886` (`+0` extra across 5 rigs) | Shared across 5 rigs | PASS |
| Sharp Edges (`>= 35°` split active) | `365,267 / 577,456` | `>= 35°` hard-surface rule | PASS |
| Degenerate Faces | `0` | `== 0` | PASS |
| Rear Trough Light-Leak Ray Test | `500 / 500` sealed (`0` leaks) | `0` leaks | PASS |
| Ore Load Clearance to Tailgate (`Y_inner = 12.78 m`) | `0.6300 m` (`max_ore_y = 12.15 m`) | `>= 0.20 m` | PASS |
| Exterior Rear Ladder Rung Clearance (`Y` / Left & Right Ribs) | `0.1195 m` / `0.2664 m` / `0.2664 m` | Zero clipping (`0` BVH overlaps) | PASS |
| Signed-Off Hard Metrics (`Z_min` / `1-2 Axle Gap` / `Cab:Canopy`) | `0.00000 m` / `1.594× D` / `0.7162` | Exact zero regression | PASS |

---

## 3. Parallel-Line Screen Tilt Verification (`920×360`, `+°` = downward-right)

Camera calibration applies a smooth `C²` bell envelope `w(u) = (4u(1-u))^3` strictly on `t ∈ (3.55s, 5.90s)` (`dy_h = [2.0, 4.0, 0.0]`, `dyaw_deg = [-2.1, -3.2, 0.0]`, `droll_deg = [0.0]`):

| Time / Frame | Original `α_ref` | v2 `α_wheel` | v3 `α_wheel` | v3 `α_bed` | `Δ = α_wheel - α_ref` | Oncoming `α_onc` (`|onc - hero|`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3.60s` (`f217`) | `-0.50°` | `-0.88°` | **`-0.88°`** | `-0.26°` | `-0.38°` | — | PASS |
| `3.87s` (`f233`) | `-0.40°` | `-0.61°` | **`-0.74°`** | `-0.39°` | `-0.34°` | `-0.49°` (`0.25°`) | PASS |
| `4.73s` (`f285`) | `-0.50°` | `+2.07°` | **`-0.32°`** | `-0.28°` | `+0.18°` | — | PASS |
| `4.98s` (`f300`) | `-0.50°` | `+1.93°` | **`-0.35°`** | `-0.31°` | `+0.15°` | `-0.29°` (`0.06°`) | PASS |
| `5.33s` (`f321`) | `-0.50°` | `+1.24°` | **`+0.09°`** | `+0.08°` | `+0.59°` | — | PASS |

- **Max `|α_wheel - α_ref|`**: **`0.59°`** (hard gate `<= 1.50°`).
- **4.73s & 4.98s Absolute Levelness**: `-0.32°` and `-0.35°` (within `0.35°` of strict `0.00°` horizontal).
- **Parallelism with Oncoming Trucks**: `0.25°` (`3.87s`) and `0.06°` (`4.98s`).

---

## 4. Full Stage 1 v3 Automated Gate Summary

- **`framing_gates_pass`**: `true` (`0.00s`: `u=[0.2930, 0.9940], v_bottom=0.7874`; `0.88s`: `u=[0.3598, 1.0288], Δv_wheels=+0.1496`; `1.76s`: `u=[0.2435, 1.1359], Δv_wheels=+0.2225`; `4.73s`: `v_center_topdown=0.4171`).
- **`parallel_tilt_gates_pass`**: `true` (all 5 frames `<= 0.59°` vs `α_ref`).
- **`traffic_gates_pass`**: `true` (`21` legacy vehicles hidden; `0.00–1.15s` right edge clear; `0.88s` distant-left; `2.75–3.25s` foreground wipe; `3.87s` 1 oncoming in junction `14,475 px / 95.9%`; `4.98s` 1 oncoming behind bed `2,083 px` cab left of bed, `138 px` bed occluded).
- **`wheel_slip_pass`**: `true` (all 60 wheel-spin curves `LINEAR`, zero slip across Hero + 4 instanced traffic trucks).
- **`zero_regression_pass`**: `true` (`0.00–3.50s` vs v2 `maxDelta = 0.0`; `6.00–54.25s` vs frozen bridge `maxDelta = 0.0` across `2,895` frames / `3,064` camera records).
- **`kinematics_pass`**: `true` (`max_accel = 47.02 m/s² <= 65`, `max_yaw_rate = 39.63°/s <= 55`, `max_pitch_rate = 22.63°/s <= 45`, `max_roll = 0.00001° <= 6.0`, `roll_deriv_flips = 0`, `C²` seam delta `[0.0, 0.0, 0.0]`).
- **`bvhtree_anti_clipping_pass`**: `true` (4× sub-frame sweep across all 5 rigs: Hero min clearance `3.346 m`, Traffic min clearance `0.492 m`, near-plane min `0.405 m`, `0` ray hits, `0` near-clip corner hits).
- **`mp4_verify_pass`**: `true` (`stage1_0_to_6s_workbench_compare_v3_1k60.mp4`: H.264 `yuv420p`, `1024×800`, `60/1 fps`, `360` frames, `6.000000s`, `-xerror` full decode zero errors, 10-frame pairing PSNR `39.41–44.38 dB`).

---

## 5. Key Output Artifacts

- `parallel_tilt_5frame_compare_v3.png` — 5-frame red-reference vs green-projected parallel-line verification sheet
- `tailgate_rear34_top_verify_v3.png` — Cycles 64 spp Rear 3/4 + Top-Down armored tailgate verification sheet
- `anchors_6frame_workbench_overlay_v3.png` — 6-anchor Workbench clay + cyan wire overlay
- `traffic_3p87s_4p98s_compare_v3.png` — 3.87s & 4.98s Top-Movie / Bottom-Workbench traffic & tailgate comparison
- `stage1_0_to_6s_workbench_compare_v3_1k60.mp4` — Verified 1K60 Top-Movie / Bottom-Workbench comparison video
- `mp4_decode_verify_sheet_v3.png` & `mp4_verify_metrics_v3.json` — MP4 decode & frame-pairing verification
- `stage1_layout_v3_0_to_6s.blend`, `calibrated_camera_v3_0_to_6s.json`, `stage1_v3_audit_metrics.json`, `tailgate_qa_metrics_v3.json`
