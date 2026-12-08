# Milestone C · Stage 2：`0.00–25.25s` 统一连续矿坑大地形与宏观结构白盒验收报告

> **模式**：纯 Blender 5.3 Workbench 布局与地形迭代（不开 Cycles、不做新精模；全部以《流浪地球》2019 原片 `crop=920:360:0:0` 为唯一视觉基准）  
> **交付目录**：`output/blender/milestone-c-haul-terrain-layout/`  
> **总门控结论**：`all_gates_pass = true` · `mp4_verify_pass = true`

---

## 1. 冻结边界与资产继承核查

| 检查项 | 目标标准 | 实测结果 | 结论 |
| :--- | :--- | :--- | :---: |
| 0.00–6.00s 相机冻结（vs `calibrated_camera_v3_0_to_6s.json`） | `maxDelta == 0.0` | `0.0`（360 帧全通道逐值零回退） | PASS |
| 6.00–26.25s 相机冻结（vs `layout_timeline.json`） | `maxDelta == 0.0` | `0.0`（1,215 帧全通道逐值零回退） | PASS |
| Blender 评估相机误差（`0.00–26.25s`, 1,575 帧） | 浮点精度内 | `loc=0.0 m`, `quat=0.0`, `lens=9.44e-7 mm` | PASS |
| 旧 Three.js 地形/建筑/车辆隐藏 | 100% 永久隐藏并清除动画 | 共隐藏 `58` 个对象（全部 `STATIC__haul__*` 与 `DYN__haul__*`） | PASS |
| Stage 1 资产与车流保留 | 完整保留 5 辆 CN171 + 60 条滚转曲线 | `HeroHaulTruck_CN171_v3`（含装甲尾门）+ 4 处 GPU 实例化车流完整保留 | PASS |
| Stage 1 全部 5 辆 CN171 车轮贴地误差（0.00–6.00s） | `<= 0.005 m` | **`0.00001 m`（0.01 mm）**（1,500 次采样，零悬空/零陷地） | PASS |

> **注**：排查发现桥接 `ANCHOR__haul__Hero` 在 `0–6s` 继承了旧 Three.js 路面 `±2.4 cm` 微起伏；本轮在 `HeroHaulTruck_CN171_v3` 局部根节点增加 `0–6s` 垂直贴地补偿（`6–7s` 线性平滑归零），不改动桥接锚点与任何相机关键帧，使 5 辆车 60 个车轮底面全部严密锁定在主矿道基准面 `Z_world = 45.0000 m`（相对主矿道高程 `Z_road = 0.000 m`），最大偏差仅 `0.00001 m`。

---

## 2. 连续矿坑大地形与 11 组重力竖直宏观结构白盒

- **单一连续地形网格**：`Haul_UnifiedPitTerrain`（`278 × 164` 自适应疏密单一连通四边形网，`45,592` 顶点 / `90,302` 三角面，`Z ∈ [39.48 m, 654.65 m]`，Zone 1 / Zone 2 / Zone 3 无接缝、无高程断层）。
- **重力竖直结构红线**：全部 11 组结构白盒立柱与平台严格垂直于世界 `+Z`，底座嵌入地形无悬空：
  1. `Block_Z1_LeftGantryMasts`：`0.88s / 1.76s` 宽阔雪路左侧钢桁架立柱（消除旧版近景深灰斜坡）。
  2. `Block_Z1_FgSweepGantry_4p73_5p50`：`4.73s` 斜向掠过龙门梁 + `5.50s` 前景双桁架塔柱。
  3. `Block_Z2_VChevronConveyors_9s`：`9.08s / 9.25s` 前景左右“八字”双斜向输送带（`/` 与 `\`）及竖直支撑塔架（配合左上高雪坡彻底封闭天空漏空）。
  4. `Block_Z2_MidConvoyAndLoader_9s`：`9s` 中景横向矿道大车队白盒与前景卸料斗。
  5. `Block_Z3_FgGantry_12p50s`：`12.50s` 前景钢结构栈桥平台。
  6. `Block_Z3_MidExcavators_12p50_14p08s`：`12.50s / 14.08s` 中景巨型斗轮挖掘机（双竖直主塔 + 水平机架自然暴露于平整矿台，彻底消除旧版深雪坑掩埋）。
  7. `Block_Z3_RotaryPedestal_14s`：`14.08s / 14.67s / 14.87s` 右侧多层阶梯圆台（嵌入左下至中右斜切矿坑雪脊）。
  8. `Block_Z3_UpperOverhang_14p67_14p87s`：`14.08s / 14.67s / 14.87s` 上方悬挑桁架（紧贴原片顶部构图且保持大净空）。
  9. `Block_Z3_TripleBucketWheels_15p5_16p5s`：`15.50s` 近景擦轮穿行与 `16.50s` 三联巨型斗轮集群。
  10. `Block_Z3_FlythroughCorridor_19p5_22p5s`：`19.50–22.50s` 中央工业穿行栈道通道、前景桥沿与右侧筒仓/铁塔。
  11. `Block_Z3_DistantEnginePylon_24p50s`：`24.50s` 远景行星发动机/巨型塔体剪影占位（横向偏离相机航道 `> 34 m`）。

---

## 3. 全段 `0.00–25.25s` BVH 防穿模净空审计表

全段共完成 `1,515` 帧 × 自适应子帧（`0–6s` 与 `13.5–17.5s` 为 `4×` 子帧，其余 `2×`）合计 **`4,164` 次子帧 BVH 扫描**：
- **总子帧射线命中（`total_subframe_ray_hits`）**：**`0`**
- **总近裁面角点命中（`total_near_clip_corner_hits`）**：**`0`**
- **`14.67s (f881)` 悬挑净空**：**`20.025 m`**（悬挑全程最小净空 `7.171 m @ 14.433s`）
- **`14.87s (f893)` 悬挑净空**：**`35.913 m`**（该帧最近物体为三联斗轮集群 `19.386 m`）
- **`19.50–22.50s (f1171..f1351)` 穿行通道最小净空**：**`34.464 m`**（远超 `> 6.0 m` 硬门控，发生于 `i=1340 / 22.333s`；通道本体最小净空 `52.965 m`）

| 资产 / 地形对象 | 全段最近中心距 (m) | 最近近裁面距 (m) | 最近时刻 (s) | 射线命中 | 角点命中 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Haul_UnifiedPitTerrain` | 0.613 | 0.595 | 1.000 | 0 | 0 |
| `Block_Z1_LeftGantryMasts` | 25.011 | 24.924 | 0.000 | 0 | 0 |
| `Block_Z1_FgSweepGantry_4p73_5p50` | 2.137 | 2.045 | 4.183 | 0 | 0 |
| `Block_Z2_VChevronConveyors_9s` | 18.199 | 18.138 | 6.200 | 0 | 0 |
| `Block_Z2_MidConvoyAndLoader_9s` | 32.721 | 32.641 | 6.350 | 0 | 0 |
| `Block_Z3_FgGantry_12p50s` | 35.070 | 35.016 | 12.050 | 0 | 0 |
| `Block_Z3_MidExcavators_12p50_14p08s` | 23.016 | 22.957 | 11.700 | 0 | 0 |
| `Block_Z3_RotaryPedestal_14s` | 39.544 | 39.485 | 13.517 | 0 | 0 |
| `Block_Z3_UpperOverhang_14p67_14p87s` | 7.171 | 7.107 | 14.433 | 0 | 0 |
| `Block_Z3_TripleBucketWheels_15p5_16p5s` | 18.350 | 18.287 | 14.933 | 0 | 0 |
| `Block_Z3_FlythroughCorridor_19p5_22p5s` | 52.965 | >40.0 | 19.883 | 0 | 0 |
| `Block_Z3_DistantEnginePylon_24p50s` | 34.464 | 34.287 | 22.333 | 0 | 0 |
| `HeroHaulTruck_CN171_v3` | 3.347 | 3.261 | 1.583 | 0 | 0 |
| `Traffic_FgPass_3p00s` | 0.492 | 0.405 | 2.833 | 0 | 0 |
| `Traffic_Oncoming1_3p87s` | 20.046 | 19.966 | 3.583 | 0 | 0 |
| `Traffic_Oncoming2_4p98s` | 27.993 | 27.903 | 4.233 | 0 | 0 |

---

## 4. 1K60 对照视频编码与解码配对验证

- **视频规格**：`h264 / yuv420p / 1024×800 / SAR 1:1 / 60/1 fps / 1,515 帧 / 25.250000s / 15.49 MB`
- **全帧 `-xerror` 解码**：`0` 错误（`1,515 / 1,515` 完整可读）
- **10 锚点 24fps→60fps 帧配对 PSNR**：`40.747 dB – 44.647 dB`（全部远高于 `28.0 dB` 门控线）

---

## 5. 交付文件清单

- 10 锚点透明 Workbench 叠图拼图：`output/blender/milestone-c-haul-terrain-layout/anchors_10frame_workbench_overlay.png`
- `14.67s / 14.87s` 悬挑净空叠图：`output/blender/milestone-c-haul-terrain-layout/clearance_14p67_14p87_overlay.png`
- 全段 1K60 上下对照视频：`output/blender/milestone-c-haul-terrain-layout/haul_0_to_25p25s_workbench_compare_1k60.mp4`
- MP4 解码抽帧验证拼图：`output/blender/milestone-c-haul-terrain-layout/mp4_decode_verify_sheet.png`
- 全段审计 JSON：`output/blender/milestone-c-haul-terrain-layout/haul_terrain_audit_metrics.json` & `mp4_verify_metrics.json`
- Blender 5.3 工程文件：`output/blender/milestone-c-haul-terrain-layout/haul_terrain_layout_0_to_25p25s.blend`
