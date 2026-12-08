# Milestone C · Hero 重型矿用运载车（`CN171 v2`）独立验模报告

- **重构依据**：原片 `f0000 / f0012 / f0042 / f0086 / f0098`（`crop=920:360:0:0`）及人工红线标注反馈
- **资产源码**：[mesh_builder.py](file:///e:/workspace/blender/earth-longtake/blender/slib/mesh_builder.py)、[hero_haul_truck.py](file:///e:/workspace/blender/earth-longtake/blender/slib/assets/hero_haul_truck.py)
- **验模输出目录**：`output/blender/milestone-c-truck-inspect-v2/`
- **当前门控状态**：停留在**独立验模阶段**（未挂载进总装），等待人工签收后挂入 `ANCHOR__haul__Hero` 进行 `0.00–5.50s` 原片 Workbench 叠图与 `4.73s` 起飞微调。

## 1. 四项核心重构项逐一核对（v1 → v2）

| 核对项 | v1 问题 | v2 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| **1. 1–2 轴距与底盘中腹** | 轮径过大、1–2 轴紧挤、中腹空洞 | 前转向轴前移至 `Y=-11.15m`，1–2 轴中心距 `6.90m`，**两轮缘净距 `4.24m = 1.59× 轮径`**（目标 `1.4–1.8×`）；鹅颈 3–4 轴净距 `2.99m = 1.12× D`；中腹填实分层装甲燃油箱+夹带、百叶电瓶液压舱、双储气罐、纵梁肋板、三维螺旋弹簧减震器与刚性油管 | PASS |
| **2. 0.00s 前脸圆柱防撞梁 + 左前侧垂直爬梯** | 简陋平板百叶格栅、缺少 `+X` 左前爬梯 | 彻底删除平板格栅；构建 `D=1.08m` 巨型横向分段防撞滚筒（8 道带螺栓耐磨环 + 端盖 + 双液压缓冲支架 + 3 根波纹弯曲液压管 + 钢索绞盘 + 外露转向节/拉杆）；前大灯改为**深嵌三腔阵列 + 外焊防撞格栅护笼**；**`+X` 左前角紧邻滚筒端盖构建完整垂直钢制登车梯**（13 级防滑齿横档 + 环形护笼 + 双层格栅检修平台 + 角落灯），同时保留 `-X` 右侧检修梯与车尾爬梯 | PASS |
| **3. 低趴楔形装甲车头** | 高耸方盒大巴感 | 车头屋顶压低至 **`5.98 m`**（外骨骼顶 `6.67 m`），与矿斗前探顶棚 **`8.35 m`** 形成清晰阶梯（**车头/矿斗高度比 `0.716`**）；多段斜切装甲面带物理拼缝与螺栓阵列；**真实透明防弹玻璃 + 镂空驾驶室内构**（仪表控制台、发光屏、双装甲座椅、方向盘与双雨刮）；全周外骨骼防滚架、侧百叶进气舱、带散热片与护栏的竖向暖黄示廓灯箱、车顶雷达/双风扇 HVAC/天线 | PASS |
| **4. 电影级 Hero 几何复杂度** | 1.5 万面低模玩具 | **唯一三角面数 `96,398`**（落在 `80,000–180,000` 目标区间），**GPU 实例化总三角面 `232,750`**（12 轮、16 矿斗肋板、30 爬梯横档共享实例化，节省 `58.6%`）；鹅颈处补齐三级伸缩举升油缸（铬杆+耳轴）、带螺栓转盘鞍座、6 根波纹跨接高压油管束与 **22 节金属电缆拖链** | PASS |

## 2. 资产量化规格与 GPU Cycles 实测（`asset_metrics.json`）

- **总体尺寸（ANCHOR 1:1 局部米制）**：长 **`26.59 m`** × 宽 **`9.63 m`** × 高 **`8.68 m`**
- **关键几何参数**：轮径 **`2.66 m`** × 胎宽 **`1.44 m`**（6 轴 12 轮，80 段胎体 + 44 组切角斜齿 + 深凹轮毂/刹车盘/卡钳 + 24 螺栓）；车轮底面最低点 **`Z = 0.00069 m`**；主大梁离地 **`1.83 m`**；退化面 **`0`**、非法顶点 **`0`**；开启背面剔除零法线翻转。
- **Cycles OptiX 64 spp 实测（RTX 4060 Ti，`1024×400` + OptiX 降噪）**：
  - `0.00s` 前脸滚筒 + 左爬梯特写：**`0.936 s`**，峰值显存 `3479 MiB`（首次增量 `+832 MiB`）
  - `1.76s` 装甲车头 3/4 特写：**`0.754 s`**，峰值显存 `3479 MiB`（稳态增量 **`+428 MiB`**）

## 3. v2 独立验模交付物索引

- 白膜标准四视图：[whitebox_4view.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect-v2/whitebox_4view.png)
- 零件分色 + 线框拓扑审计图：[partcolor_and_wireframe.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect-v2/partcolor_and_wireframe.png)
- **`0.00s` Cycles OptiX 64 spp 前脸滚筒 + 左前垂直爬梯特写**：[cycles_0p00s_front_roller_ladder_64spp.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect-v2/cycles_0p00s_front_roller_ladder_64spp.png)
- **`1.76s` Cycles OptiX 64 spp 装甲车头 3/4 特写**：[cycles_1p76s_cab_closeup_64spp.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect-v2/cycles_1p76s_cab_closeup_64spp.png)
- **`3.60s` 正侧视叠加原片轮廓 + 轴距/高度比标注图**：[side_3p60s_movie_overlay.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect-v2/side_3p60s_movie_overlay.png)
- `0.00s / 0.88s / 1.76s / 3.60s` 四机位与原片并排对照图：[movie_camera_comparison.png](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect-v2/movie_camera_comparison.png)
- 独立资产工程与指标：[hero_haul_truck_v2.blend](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect-v2/hero_haul_truck_v2.blend)、[asset_metrics.json](file:///e:/workspace/blender/earth-longtake/output/blender/milestone-c-truck-inspect-v2/asset_metrics.json)

```powershell
# v2 可复现独立验模命令
E:\software\blender\blender.exe --background --factory-startup `
  --python blender/scripts/inspect_asset.py -- `
  --asset hero_haul_truck `
  --bridge output/bridge/v2-full-cam-r7 `
  --ref-dir output/blender/milestone-c-truck-inspect/ref_frames `
  --out output/blender/milestone-c-truck-inspect-v2

python blender/scripts/compose_inspect_sheets.py `
  --out output/blender/milestone-c-truck-inspect-v2 `
  --ref-dir output/blender/milestone-c-truck-inspect/ref_frames
```
