# Milestone D · `0.00–10.00s` 相机永久冻结 + Cycles OptiX 分层 Lookdev 试点报告

## 1. 相机尾抖修光与永久冻结（`22.60–25.25s`）

- **最终冻结相机**：`output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json`（状态：`PERMANENTLY_FROZEN_DO_NOT_MODIFY`）
- **修光策略**：将浓雾 $C^2$ 强低通平滑与平滑续延窗口起点由 `24.21s` 提前至 **`22.60s` (`i=1356`)**，严格保持：
  - `0.00–5.50s` 相对 Stage 1 v3 回归 **`= 0.0`**（逐帧位元一致）；
  - `0.00–22.60s` 相对已签收 v1 反求轨差异 **`= 0.0`**，完整保留原片 `17.875s` 前景横梁暗切变速与 `19.0–22.5s` 高架通道 `26.66°` 倾角；
  - `22.60–25.25s` 彻底抹平浓雾抖动，并以 `34.15 m/s`、`0.0 deg/s` 角速度平稳衔接至冻结 `engine`（`30.24 m/s`）。

| 指标 (`22.60–25.25s` 雾区尾段) | 修光前 (v1) | 修光后 (Final Frozen) | 改善幅度 |
| :--- | :---: | :---: | :---: |
| 速度范围 (`m/s`) | `7.82 – 161.86` (`std=18.16`) | **`31.83 – 42.48`** (`std=1.24`) | 抖动标准差 `-93.2%` |
| 最大线性加速度 (`m/s²`) | `7,861.83` (`P95=1,599.82`) | **`92.82`** (`P95=38.71`) | **降低 84.7×** |
| 最大角速度 (`deg/s`) | `45.22` | **`6.86`** | **降低 6.6×** |
| 最大角加速度 (`deg/s²`) | `2,219.54` | **`28.40`** | **降低 78.2×** |
| `25.25s` 交接速度 (`m/s`) | `35.06` (`ang=1.50 deg/s`) | **`34.15`** (`ang=0.00 deg/s`) | 距 `engine` 仅 `+3.91 m/s` |
| `0.00–5.50s` vs Stage 1 v3 最大误差 | `0.0` | **`0.0`** | 严格零回归 |

- 对比曲线：`output/blender/camera-solve-haul/camera_tail_polish_before_after.png`

---

## 2. Milestone D `0.00–10.00s` 场景资产与 Cycles OptiX Lookdev 规格

- **主场景工程**：`output/blender/milestone-d-lookdev-0_to_10s/milestone_d_lookdev_0_to_10s.blend`
- **GPU 实例化与几何资产统计**：
  - **CN171 车队**：共 **`14` 辆**（Stage 1 5 辆 + `6.00–10.00s` 中景 9 辆），100% 共享 **`HeroHaulTruck_CN171_v3` 的 44 个独立 Mesh（`587,886` 唯一三角面）**，零低模盒车，全车 12 轮精准滚转绑定；
  - **真点云驱动地形**：基于 `sparse_points_metric.npz`（`4.5–11.5s` `11,264` 个真实 3D 稀疏点）拟合连续矿坑高程（`56,400` 四边面），`0.00–6.00s` 主矿道严格锁定 `Z = 45.000 m`，程序化雪地压实冰辙 PBR + 坡度/岩渣融合；
  - **Geometry Nodes 高密度黑岩矿渣散布**：6 套锐利多面体玄武岩/铁矿石原型（自带世界 +Z 顶面覆雪/暗面炭黑着色器），经 `Instance on Points`（不 Realize）散布约 **`92,000` 个共享 GPU 实例**覆盖 `7.50–9.80s` 斜切矿渣长垄与边坡；
  - **前景精模与远景工业密度**：
    - `5.0–7.5s` 高空悬索龙门：4 座 X 型格构钢塔（含中心塔红/绿/黄竖向警示灯柱）、主斜拉钢索与 Y 形分叉吊索（含左下橙色警示牌）、`4.73s` 前景斜向擦镜钢索、高空双轨桁架梁与沿轨 `34 m/s` 高速滑动的黄色重型行车头（自带双排琥珀灯条与真实物理动态模糊）；
    - `8.0–9.8s` 左右“八字”宽体防风罩输送带：Warren 开放式钢桁架 + 波纹拱形防风护罩 + 检修走道护栏 + 接地 A 字支架 + 右侧 32 m 高 A 字悬索塔头 + `9.08s` 前景重型加筋矿石受料斗；
    - `7.5–10.0s` 远景工业纵深：**`39` 座 GPU 实例化远景采矿桁架塔** + 塔间悬索钢缆网 + `19` 处阶梯作业台红/黄/白照明灯杆。
- **Cycles OptiX 分层渲染管线**：
  - 后端：`NVIDIA GeForce RTX 4060 Ti (OPTIX)` 独占 GPU，`64 spp` 自适应采样（`0.018`）+ `OpenImageDenoise (RGB_ALBEDO_NORMAL)`，`1024×400`，`AgX - Medium High Contrast`；
  - 物理快门动态模糊：`shutter = 0.48`（`CENTER`）；
  - 双层局部体积雪雾（避免无限世界体积遮蔽天光）：`MD_VolBox_PitAtmosphere`（矿坑漂移冷灰雪雾）+ `MD_VolBox_RoadBlizzard_0_to_3s`（低空高各向异性公路飞雪，精确还原 `0.00s / 0.88s` 车灯雾光穿透）；
  - Blender 5.3 合成器：`CompositorNodeGlare (Fog Glow)` + 低饱和极寒银灰 `ColorBalance + HueSat`。

---

## 3. 单帧耗时、RTX 4060 Ti 峰值显存与全段零穿模审计

| 锚点 / 分层 | 项目帧 (`i`) | 渲染耗时 (`s`) | 峰值总显存 (`MiB / GiB`) | 显存安全线 (`<= 6.0 GiB`) |
| :--- | :---: | :---: | :---: | :---: |
| `0.00s` (Cycles 64spp Final) | `i=0 (f1)` | `8.35 s` | `3,393 MiB (3.31 GiB)` | **PASS** |
| `0.88s` (Cycles 64spp Final) | `i=53 (f54)` | `9.73 s` | `3,414 MiB (3.33 GiB)` | **PASS** |
| `3.60s` (Cycles 64spp Final) | `i=216 (f217)` | `10.46 s` | `3,346 MiB (3.27 GiB)` | **PASS** |
| `4.73s` (Cycles 64spp Final) | `i=284 (f285)` | `11.14 s` | `3,341 MiB (3.26 GiB)` | **PASS** |
| `6.50s` (Cycles 64spp Final) | `i=390 (f391)` | `9.18 s` | `3,342 MiB (3.26 GiB)` | **PASS** |
| `9.08s` (Cycles 64spp Final) | `i=545 (f546)` | `6.79 s` | `3,328 MiB (3.25 GiB)` | **PASS** |
| `9.08s` Stage 1 Clay 白模 | `i=545 (f546)` | `3.50 s` | `3,186 MiB (3.11 GiB)` | **PASS** |
| `9.08s` Stage 2 Raw PBR 材质 | `i=545 (f546)` | `3.73 s` | `3,250 MiB (3.17 GiB)` | **PASS** |
| **6 锚点均值 / 全场峰值** | — | **`9.28 s/帧`** | **`3.33 GiB`** | **PASS（余量 > 2.6 GiB）** |

- **60 轮贴地审计（Stage 1 `0.00–6.00s`，360 采样点）**：最大贴地误差 **`0.00000 m`**（门控 `<= 0.005 m`，**PASS**）。
- **全段 `0.00–10.00s` BVHTree 零穿模扫描（601 帧，覆盖地形 + 14 辆 CN171 + 静态龙门/输送带/受料斗 + 动态黄色行车头）**：
  - 穿模帧数：**`0`**（**PASS**）；
  - 全程最近安全净距：**`0.566 m`**（出现在 `2.833s / i=170` 前景高速擦镜卡车 `Traffic_FgPass_3p00s`，符合原片贴身擦镜设计且零穿透）。

## 4. 交付物清单

1. 永久冻结相机与尾抖对比图：
   - `output/blender/camera-solve-haul/solved_camera_haul_0_to_25p25s_final.json`
   - `output/blender/camera-solve-haul/camera_tail_polish_before_after.png`
2. 6 核心锚点 Cycles OptiX 64 spp 对照拼图（上原片下 Blender）：
   - `output/blender/milestone-d-lookdev-0_to_10s/milestone_d_6anchors_cycles_compare.png`
3. `9.08s` 3 阶段分层拆解图（原片 → Clay 白模 → Raw PBR 材质 → 体积雾/灯晕最终合成）：
   - `output/blender/milestone-d-lookdev-0_to_10s/milestone_d_9p08s_layered_breakdown.png`
4. 主工程与完整量化审计：
   - `output/blender/milestone-d-lookdev-0_to_10s/milestone_d_lookdev_0_to_10s.blend`
   - `output/blender/milestone-d-lookdev-0_to_10s/milestone_d_audit_report.json`
