# Milestone C · Stage 2 v2 验收报告（`milestone-c-haul-terrain-layout-v2`）

**范围**：`0.00–25.25s`（`1,515` 帧 @ `60fps`，Blender 5.3 纯 Workbench 迭代）  
**输出目录**：`output/blender/milestone-c-haul-terrain-layout-v2/`  
**结论**：**全部 11 项自动化硬门控 + MP4 全帧无错解码校验全绿通过（`all_gates_pass = true`, `mp4_verify_pass = true`）**，等待人工审片签收后进入逐个电影级工业资产精建。

---

## 1. 交付物总览

| 交付文件 | 大小 | 说明 |
| :--- | ---: | :--- |
| [haul_terrain_layout_0_to_25p25s_v2.blend](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-haul-terrain-layout-v2/haul_terrain_layout_0_to_25p25s_v2.blend) | 50.75 MB | Stage 2 v2 完整 Blender 5.3 场景（冻结相机 + Stage 1 全部 5 辆 CN171 车队 + 高密度连续露天矿阶梯地形 + 31 组重力竖直巨构包络） |
| [haul_0_to_25p25s_workbench_compare_v2_1k60.mp4](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-haul-terrain-layout-v2/haul_0_to_25p25s_workbench_compare_v2_1k60.mp4) | 18.86 MB | `1024×800 @ 60/1 fps`、`1,515` 帧（`25.250000s`）上原片下 Blender Workbench 对照视频 |
| [anchors_12frame_workbench_overlay.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-haul-terrain-layout-v2/anchors_12frame_workbench_overlay.png) | 5.57 MB | 12 锚点半透明泥模 + 青色轮廓原片叠图（原 10 锚点 + 新增 `11.00s` / `19.50s`） |
| [anchors_12frame_top_bottom_compare.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-haul-terrain-layout-v2/anchors_12frame_top_bottom_compare.png) | 7.62 MB | 12 锚点纯上原片 / 下实底 Workbench 白盒对照图 |
| [clearance_14p67_14p87_overlay.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-haul-terrain-layout-v2/clearance_14p67_14p87_overlay.png) | 0.93 MB | `14.67s (f881)` / `14.87s (f893)` 弧形悬挑与同心阶梯圆台穿行净空叠图 |
| [diagnostic_13p30_22p00_compare.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-haul-terrain-layout-v2/diagnostic_13p30_22p00_compare.png) | 2.19 MB | `13.30s`（三帧挖掘机中继诊断）与 `22.00s`（高架峡谷 + 右侧地标筒仓）三联对照图 |
| [mp4_decode_verify_sheet.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-haul-terrain-layout-v2/mp4_decode_verify_sheet.png) | 2.80 MB | 最终 MP4 实测解码 12 锚点抽帧验证图 |
| [haul_terrain_audit_metrics_v2.json](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-haul-terrain-layout-v2/haul_terrain_audit_metrics_v2.json) | 92.62 KB | 11 项硬门控、三帧挖掘机求解证书、三联斗轮露出、双侧通道净空完整审计数据 |
| [mp4_verify_metrics.json](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-haul-terrain-layout-v2/mp4_verify_metrics.json) | 5.59 KB | `ffprobe` / `-xerror` 全帧解码 / 12 锚点 PSNR 逐帧配对验证指标 |

新增 v2 源码（v1 全部脚本、Stage 1 v3 资产/相机及旧桥接资产均严格零改动）：
- [haul_terrain_layout_v2.py](file:///e:/workspace/blender/earth-longtake/blender/slib/haul_terrain_layout_v2.py)
- [build_haul_terrain_layout_v2.py](file:///e:/workspace/blender/earth-longtake/blender/scripts/build_haul_terrain_layout_v2.py)
- [compose_haul_terrain_overlay_v2.py](file:///e:/workspace/blender/earth-longtake/blender/scripts/compose_haul_terrain_overlay_v2.py)
- [encode_haul_terrain_mp4_v2.py](file:///e:/workspace/blender/earth-longtake/blender/scripts/encode_haul_terrain_mp4_v2.py)

---

## 2. 11 项自动化硬门控验收总表

| 门控项 | 阈值 / 规范 | v2 实测结果 | 状态 |
| :--- | :--- | :--- | :---: |
| `camera_freeze` | `0.00–26.25s`（`1,575` 帧）`maxDelta == 0.0` | `0–6s` JSON 差 `0.0`、`6–26.25s` JSON 差 `0.0`、Blender float32 键差 `0.0` | **PASS** |
| `stage1_ground_contact` | Stage 1 全部 5 辆 CN171（60 轮）误差 `<= 0.005 m` | 逐帧采样 `361` 帧、共 `21,660` 次射线接地检验，全局最大误差 **`0.00000 m`** | **PASS** |
| `terrain_continuity` | 单一连通网格，近中景格距 `<= 2.5 m` | `1,594 × 638` 连续网格（`1,016,972` 顶点 / `2,029,482` 三角面），近中景最大格距 `ds = 2.092 m`、`dn = 1.943 m`，`smooth_shading = true`，`bench_tread_fraction = 0.86` | **PASS** |
| `rendered_mesh_coverage` | 无旧 Three.js 残留网格，新资产完整渲染 | `legacy_glb_imported = false`、`rendered_mesh_count = 551`、`unexpected = 0`、`missing = 0` | **PASS** |
| `full_bvh_anti_clipping` | `0.00–25.25s` 全段 `4×` 子帧零穿模 | `6,060` 个四分之一子帧样本：射线命中 **`0`**、近裁剪角命中 **`0`**、贴面命中 **`0`** | **PASS** |
| `structure_clearance_windows` | 关键近掠窗口实测净空达标 | `12.50s` 前景桥 `51.62 m (>20 m)`；`14.08–14.87s` 悬挑近掠最小 **`8.075 m (>6 m)`**（`14.67s = 41.06 m`, `14.87s = 53.34 m`）；三联斗轮过桥 `41.17 m (>12 m)`；`22–25s` 远塔 `64.16 m (>60 m)` | **PASS** |
| `overhang_14p08s_top_right` | `14.08s` 仅入右上角不糊圆台，`14.67s/14.87s` 弧形压框 | `14.08s: u ∈ [0.883, 1.000], v ∈ [0.033, 0.226]`；`14.67s: u_min = 0.191`；`14.87s: u ∈ [0.081, 1.000], v_max = 0.323` | **PASS** |
| `wheel_exposure` | `16.50s` 三联斗轮垂直露出比例 `>= 75%` | 3 具斗轮全部达到 **`88.50%`** 露出（见第 4 节） | **PASS** |
| `convoy_flat_benches` | `6.50–11.50s` 全部车队落于水平矿台（坡度 `< 2°`） | `13` 辆中景与矿底车队最大基底坡度 **`0.00055°`**，最大车底间隙 **`0.000 m`** | **PASS** |
| `excavator_diagnostic_complete` | 三帧联合求解残差及相机偏差透明输出 | 全部 4 个关键特征点带 `1e-5 px` 全局下界认证（见第 3 节） | **PASS** |
| `corridor_bilateral_enclosure` | `19.50–22.50s` 双侧实体围合 `< 160 m` 且净空 `> 6 m` | 总体最小净空 **`39.939 m`**，左侧最远 `108.55 m`、右侧最远 `77.18 m`（见第 5 节） | **PASS** |

---

## 3. 中景斗轮挖掘机三帧联合 3D 定位透明诊断（`12.50s / 13.30s / 14.08s`）

在**严格冻结相机**（`maxDelta == 0.0`）条件下，对原片 `12.50s (i=750)`、`13.30s (i=798)`、`14.08s (i=845)` 中同一座中景巨型斗轮挖掘机的 4 个核心特征点，在矿坑物理可行域内进行了带分支定界全局下界证明（`optimality_gap_rms_px < 1e-5 px`）的最小二乘 3D 求解。

> **透明诊断结论（已触发 `> 60 px` 红线）**：  
> 在当前冻结相机下，4 个特征点的**物理理论最小三帧重投影残差全部显著超过 `60 px` 红线（`RMS = 86.0–141.9 px`, `MAX = 107.1–189.2 px`）**。因此 v2 已彻底清除 v1 强行摆在 `14.08s` 下红圈的重复假机与 3 根孤立小柱，仅保留**唯一一座**按原片比例精建并锚定 `12.50s` 坑底平阶的巨型斗轮挖掘机（`Block_Z3_HeroExcavator_12p50_14p08s`），同时在此完整呈报不可消除的几何根因。

### 3.1 特征点三帧物理最优重投影残差表（`920×360` 像素）

| 特征点 | 三帧 RMS (`px`) | 三帧最大误差 (`px`) | 全局最优间隙 (`px`) | `12.50s` (`du, dv`) | `13.30s` (`du, dv`) | `14.08s` (`du, dv`) | 仅匹配纵坐标所需 `ΔZ` / `ΔPitch` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wheel_left`（左主斗轮心） | **89.37** | **121.34** | `9.89e-6` | `-0.7, +56.9` | `+3.4, -77.4` | `+19.9, -119.7` | `+113.62 m` 或 `+16.65°` |
| `tower_mid`（双高立柱中段） | **86.01** | **107.13** | `9.27e-6` | `+39.7, +46.8` | `-49.8, -66.8` | `+7.3, -106.9` | `+115.95 m` 或 `+14.19°` |
| `pivot_base`（臂架枢轴底座） | **114.74** | **153.88** | `9.91e-6` | `+17.6, +60.6` | `-16.4, -107.5` | `+13.0, -153.3` | `+139.55 m` 或 `+20.72°` |
| `left_drum`（左侧滚筒驱动体） | **141.89** | **189.16** | `8.44e-6` | `+23.8, +68.0` | `-23.7, -137.3` | `+6.3, -189.1` | `+151.10 m` 或 `+25.11°` |

### 3.2 相机轨迹偏差根因分析（冻结相机 vs 原片视差）

| 参数（`12.50s → 14.08s`） | 当前冻结相机实测值 | 沿 `-26.61°` 初始视线等比拉远所需值 |
| :--- | ---: | ---: |
| 相机起点 (`12.50s, i=750`) | `[-629.04, 112.56, 117.00] m`（Pitch `-26.61°`） | — |
| 相机终点 (`14.08s, i=845`) | `[-832.93, 221.32, 122.60] m`（Pitch `-27.80°`） | — |
| 水平后拉距离 | `231.08 m` | `231.08 m` |
| 垂直爬升 `ΔZ` | **`+5.60 m`**（爬升角仅 **`+1.39°`**） | **`+115.77 m`**（需沿俯角同步爬高） |
| 相机俯仰变化 `ΔPitch` | **`-1.19°`**（几乎平直略低头） | 若不补高程，需上仰 **`+14.2° ~ +25.1°`** |

**根因小结**：水平 `u` 向几乎完全吻合（`14.08s` 的 `du` 仅 `+6.3 ~ +19.9 px`），问题纯粹在垂直 `v` 向——冻结相机在 `12.50–14.08s` 以几乎水平（`+1.39°`）的方式后拉 `231 m`，导致位于坑底的同一静态巨构在 `14.08s` 必然向上漂移 `107–189 px`。若后续需要 `12.50–14.08s` 单座挖掘机三帧完美贴合下红圈，需在用户明确解冻该局部窗口相机后，专门为 `12.0–15.0s` 补足相机爬升高程或俯仰角。

---

## 4. `16.50s` 三联巨型斗轮露出比例审计（`i = 990`）

通过沿各斗轮旋转平面 `[-0.5R, 0, +0.5R]` 向 `Haul_UnifiedPitTerrain` 投射垂直射线，实测三具斗轮全部完整矗立露出（`>= 75%` 门槛与 `>= 78%` 收口线均大幅通过）：

| 斗轮编号 | 轮心世界坐标 `(X, Y, Z)` | 半径 `R` | 轮顶 `Z` / 轮底 `Z` | 足迹最高地形 `Z` | 实测露出高度 | 露出比例 | 状态 |
| :---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| Wheel 1（左） | `(-888.0, 274.0, 86.0)` | `26.0 m` | `112.0 / 60.0 m` | `65.98 m` | `46.02 m` | **88.50%** | **PASS** |
| Wheel 2（中） | `(-918.0, 248.0, 87.5)` | `26.5 m` | `114.0 / 61.0 m` | `67.10 m` | `46.90 m` | **88.50%** | **PASS** |
| Wheel 3（右） | `(-948.0, 222.0, 88.5)` | `26.0 m` | `114.5 / 62.5 m` | `68.48 m` | `46.02 m` | **88.50%** | **PASS** |

---

## 5. `19.50–22.50s` 高架通道双侧实体围合与实测净空（`i ∈ [1170, 1350]`，`721` 个四分之一子帧）

已彻底摒弃 v1 孤立悬浮薄板，完整重建中心高架主桥、管廊与龙门桁架（`Block_Z3_ElevatedCorridor_18_23s`）、`20.50s` 前景横向跨桥（`Block_Z3_CanyonCrossing_20p50s`）及左右双侧阶梯式工业厂房与护坡（`Block_Z3_CanyonFlankingPlants_18_23s_Left / Right`）：

| 实体组 | 存在性 | 相机至 BVH 最小净空 | 相机至 BVH 最大距离（围合上限 `< 160 m`） | 穿模命中 |
| :--- | :---: | ---: | ---: | :---: |
| 中心高架主通道 + 龙门桁架 | 是 | `39.987 m` | `303.615 m` | `0` |
| `20.50s` 前景横桥（全场最小净空点） | 是 | **`39.939 m`** | — | `0` |
| 左侧阶梯工业厂房与峡谷壁 | 是 | `77.678 m` | **`108.551 m`**（`< 160 m`） | `0` |
| 右侧阶梯工业厂房与地标筒仓 | 是 | `64.056 m` | **`77.177 m`**（`< 160 m`） | `0` |
| 开挖后峡谷地形 | 是 | `79.623 m` | `105.123 m` | `0` |

---

## 6. 1K60 完整对照视频编码与 12 锚点配对校验

- **流规格**：`h264` / `yuv420p` / `1024×800` / `SAR 1:1` / `60/1 fps` / `1,515` 帧 / `25.250000s` / `exact_60hz_display_timestamps = true`
- **全帧严苛解码**：`ffmpeg -xerror -v error -i ... -f null -` 退出码 `0`、标准错误空、实测解码 `1,515` 帧。
- **12 锚点上半区原片逐帧配对 PSNR（门槛 `>= 28.0 dB`）**：最低 **`43.42 dB`**（`14.08s`）、最高 **`51.85 dB`**（`24.50s`），全部 12 帧配对通过。
