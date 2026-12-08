# Milestone C — Stage 1 (`0.00–6.00s`) 总装挂载与原片叠图构图校准报告

## 1. 概述与签收门控结论

全部 4 项硬性门控均 **PASS**：

| 门控项 | 状态 | 关键实测指标 |
| :--- | :--- | :--- |
| 1. `>= 35°` 硬表面锐边法线修复（零拓扑/尺寸回归） | **PASS** | `352,329 / 556,690` 条边启用锐边拆分；`567,094` 唯一三角面、`0` 退化面、`Z_min = 0.00000 m`、鹅颈锁合 `PASS`、爬梯净空 `0.3808 m` `PASS`；Cycles OptiX 64 spp `0.82–1.10 s/帧`，峰值显存 `3,359 MiB` |
| 2. 总装挂载与 12 轮弧长真实滚转绑定 | **PASS** | 挂载至 `ANCHOR__haul__Hero`（隐藏并停用 `DYN__haul__Hero`）；12 具 `PivotSpin_*` 按局部弧长 `Δθ = Δs_local / 1.33 m` 驱动（`0–6s` 累计 `208.99 m` / `25.01` 圈），最大转角误差 `0.0 rad`，接地摆线前向误差 `0.000102 m` |
| 3. `0.00–6.00s` 原片叠图校准与运动学 / BVHTree 防穿模审计 | **PASS** | `0.00s` 防撞滚筒 `u=[0.186, 0.871]` (`100%` 入画) + `+X` 爬梯 `u=[0.716, 0.921]` 稳落右缘；`0.88s/1.76s` 超近景车顶裁出上沿；`4.73s` 纵构图 `v=[0.412, 0.759]` 稳居中偏上；全段 `max_roll=0.0°`、`yaw_flips=0`、`max_yaw_rate=33.30°/s`；BVHTree 最小净距 Hero `3.5182 m` / 车队 `3.0052 m`，`0` 穿模 |
| 4. `6.00–54.25s` 冻结区间严格零回归 | **PASS** | 校准曲线在 `t_merge = 5.90s`（帧 `354`）以 `C²` 光滑归零；抽检全部 `2,895` 帧（`i ∈ [360, 3255)`，含 `3,064` 条全场景相机记录），位置 / 四元数 / 焦距 / 偏移最大绝对误差均为严格 **`0.0`** |

---

## 2. 硬表面法线暗斑根因与修复验证

- **根因**：`blender/slib/mesh_builder.py` 原 `build_mesh()` 在任意构件调用 `add_multi_beveled_box` 后，会调用 `mesh.normals_split_custom_set_from_vertices(normals)`，将未注册自定义法线的平直面板/挤出板顶点强行覆盖为平滑平均顶点法线，导致轮拱护板、矿斗前斜板、车头装甲与防撞滚筒齿块产生三角拉扯暗斑；同时光滑圆柱/车削件在 `90°` 端盖处缺少按角度锐边拆分。
- **修复**：在 `MeshBuilder.build_mesh(..., sharp_angle_deg=35.0)` 中，通过 `bmesh` 将所有折角 `>= 35°` 及平/滑交界边标记为 `use_edge_sharp = True`，读取 Blender 5.3 原生 `mesh.corner_normals` 后仅对显式注册解析法线的圆角盒顶点覆盖循环法线，并写回 `mesh.normals_split_custom_set(corner_normals)`。
- **验证**：未改动任何顶点坐标与拓扑（`normals_audit.json`），Cycles OptiX 64 spp 特写确认轮拱、矿斗前斜板及防撞滚筒齿块暗斑完全消除，金属倒角锋利硬朗：
  - `cycles_0p00s_normals_fixed_64spp.png`（`1.095 s`，峰值显存 `3,359 MiB`）
  - `cycles_1p76s_normals_fixed_64spp.png`（`0.822 s`，峰值显存 `3,203 MiB`）

---

## 3. `0.00–6.00s` 相机平滑 `C²` 校准参数与 6 锚点对齐结果

采用 3 组紧支集五次平滑（`C²`）基函数叠加，并在 `t ∈ [5.25s, 5.90s]` 通过 `C²` 尾部包络严格归零（配置文件：`blender/scripts/stage1_calib_v2.json`）：

1. **`front_roller_and_plus_x_ladder_0_to_1p75s`**（`decay 0.0 -> 1.80s`）：`dx_h=+2.0 m, dy_h=+1.5 m, dz_h=+0.25 m, dyaw=-12.8°, dpitch=-2.4°, dlens=-2.6 mm`
2. **`ultra_close_flank_loom_0p88_to_2p73s`**（`asym_bump t_center=1.72s, hw=1.40s`）：`dx_h=+1.45 m, dy_h=+0.55 m, dz_h=+0.08 m, dyaw=-2.2°, dpitch=-0.7°, dlens=+1.25 mm`
3. **`takeoff_upper_middle_4p73_to_5p50s`**（`asym_bump t_center=5.10s, hw_left=1.30s, hw_right=0.80s`）：`dz_h=+2.6 m, dyaw=-0.8°, dpitch=-3.8°`

### 6 锚点 NDC 屏幕投影对照（`anchors_6frame_workbench_overlay.png`）

| 锚点 | 原片基准目标 | 校准后实测 NDC | 状态 |
| :--- | :--- | :--- | :--- |
| `0.00s (f0000)` | 防撞滚筒居中横贯 + `+X` 垂直爬梯稳落右缘 | 滚筒 `u=[0.1855, 0.8709]` (`100%` 入画), `v=[0.4891, 0.8665]`；`+X` 爬梯 `u=[0.7158, 0.9208]` | **PASS** |
| `0.88s (f0021)` | 迎面超近景压迫，车顶裁出上沿，左侧远景车露白 | Hero `u=[0.1539, 0.8509]`, `v=[0.1945, 1.1903]` | **PASS** |
| `1.76s (f0042)` | 超近景侧前掠过，驾驶室竖向示廓灯与挂车轮对准原片 | Hero `u=[0.0597, 1.1373]`, `v=[0.0213, 1.2409]`（底胎不裁切、上沿裁出） | **PASS** |
| `2.73s (f0066)` | 侧前 3/4 过渡，矿斗顶棚贴近上沿 | Hero `u=[0.0999, 1.0270]`, `v=[0.1482, 1.0302]` | **PASS** |
| `3.60s (f0086)` | 起飞起步正侧视图，清晰展现 `1.594× D` 轴距与鹅颈 | Hero `u=[0.0220, 0.7530]`, `v=[0.2437, 0.8755]` | **PASS** |
| `4.73s (f0114)` | 起飞纵构图主车稳居中偏上区域（不下坠至下三分之一） | Hero `u=[0.3008, 0.6113]`, `v=[0.4120, 0.7591]`（垂直中心 `0.586`） | **PASS** |

---

## 4. 运动学导数、BVHTree 扫掠与 1K60 视频解码验证

- **运动学导数（`0.00–6.00s` 及 `6.00s` 接缝）**：
  - `max_speed = 36.168 m/s`、`max_accel = 47.511 m/s²`、`min_vz = -0.127 m/s`
  - `max_abs_yaw_rate = 33.301 °/s`（低于原始冻结基线 `33.705 °/s`）、`max_abs_pitch_rate = 22.626 °/s`、`max_abs_roll = 0.0°`、`yaw_sign_flips_0_to_3p6s = 0`
  - `6.00s` 接缝跳变与冻结基线完全一致：`vel_jump = 0.2526 m/s`、`yaw_rate_jump = 0.0149 °/s`、`pitch_rate_jump = 0.0862 °/s`、`lens_rate_jump = 0.0058 mm/s`
- **Blender `mathutils.bvhtree` 逐帧+子帧防穿模扫掠（`360` 帧）**：
  - 相机距 `HeroHaulTruck_CN171_v3`（含车头、防撞滚筒、`+X` 爬梯、矿斗及轮胎）最小世界空间净距：**`3.5182 m`**（`i=71, t=1.183s`，局部净距 `7.0129 m`）
  - 相机距前景及沿途车队最小世界空间净距：**`3.0052 m`**（`haul__HaulTraffic-4`, `i=167, t=2.783s`）
  - 子帧线段穿模命中：`0`（Hero）/ `0`（车队）；近裁面四角穿模命中：`0`
- **1K60 对照视频验证（`stage1_0_to_6s_workbench_compare_1k60.mp4`）**：
  - `ffprobe`：`h264 / yuv420p / 1024×800 / 60/1 fps / 360 frames / 6.000000 s`（`3.77 MB`）
  - 全帧解码校验：`ffmpeg -v error -i ... -f null -` 零报错，6 个关键时刻解码抽帧对齐见 `mp4_decode_verify_sheet.png`

---

## 5. 交付清单（`output/blender/milestone-c-stage1-layout/`）

- `cycles_0p00s_normals_fixed_64spp.png`、`cycles_1p76s_normals_fixed_64spp.png`、`normals_audit.json`
- `anchors_6frame_workbench_overlay.png`
- `stage1_0_to_6s_workbench_compare_1k60.mp4`、`mp4_decode_verify_sheet.png`、`mp4_verify_metrics.json`
- `stage1_layout_0_to_6s.blend`、`calibrated_camera_0_to_6s.json`、`stage1_audit_metrics.json`
- 本报告：`stage1_layout_report.md`
