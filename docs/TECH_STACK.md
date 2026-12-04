# 当前技术栈与未来技术栈演进蓝图（Technology Stack Roadmap）

本文立足于项目实测暴露的核心瓶颈——**无 VSMB 标注条件、圆周聚束视场连续大角度旋转、极小弱对比度阴影（6–12 u8 / ~7×15 px）及高杂波虚警**——制定面向高可用检测与真实感仿真的顶层技术栈选型与演进路线，坚决避免“只追单数据集指标”的过拟合堆叠。

---

## 一、现役技术栈基线（已验证运行环境）

| 层级 | 当前选型（已实测） | 角色与局限 |
| :--- | :--- | :--- |
| **硬件与运行时** | Windows + Python 3.11 (`.venv`) / `NVIDIA GeForce RTX 4070 Laptop GPU` / CUDA 12.6 | 单卡笔记本算力约束下要求模型轻量化与高效特征缓存 |
| **深度学习框架** | `torch 2.7.1+cu126` · `torchvision 0.22.1` · `ultralytics 8.4.218` · `segmentation-models-pytorch 0.5.0` | `RadarCenterNet` / `SPD-UNet` / `YOLO11s-P2` 均独立训练与推理，尚未端到端统一 |
| **科学计算与配准** | `numpy 2.4.6` · `scipy 1.17.1` · `opencv-python (cv2) 5.1.0` | LK-RANSAC / 相位相关配准与多滞后特征计算全在 CPU 执行（如 `spd_unet_causal` 推理约 `299 ms/帧`） |
| **物理仿真与链路** | 纯 NumPy/SciPy `coherent_pulse` 慢时间卷积 + `MicrowavePhotonicsChannel` + `MAPS` | 与 GPU 训练解耦，依赖离线数据集目录，难以在线大规模域随机化 |
| **后端与可视化** | `FastAPI 0.165.0` + `Uvicorn` + 原生 JS/CSS (`server.py` + `web/`) | 零构建、完全离线，适合逐帧审阅与指标对比 |

---

## 二、决定技术栈演进的四个根本瓶颈

1. **离散配准 + 多分支后融合的算力与信息损耗**：当前最优链路需要先在 CPU 上计算 `CausalAffineStack` 7 滞后对齐与多尺通道，再分别跑 `RadarCenterNet` 与两个 `YOLO11s-P2` 切块头做单帧 WBF，最后接后验卡尔曼 TBD；弱峰值在单帧二值截断后无法通过后处理无损找回。
2. **非旋转等变特征与角度外推失效**：2D 常规卷积缺少 `SO(2)` 旋转等变性，在 SNL 圆周扫描 `1–520` 学到的背景杂波抑制与拖尾形态在 `617–899`（`+67° ~ +98°`）直接失效。
3. **固定 IoU 框回归与极小目标物理尺度冲突**：在 `7×15 px` 且对比度仅数个灰度级的目标上，常规 CIoU / BCE 框回归对边缘模糊极其敏感，易在小数据集上严重过拟合。
4. **“无 VSMB”下的多场景实测训练匮乏**：VSMB 尚未取得前，仅凭 SNL 单序列难以学出跨海域、跨城市场景的通用杂波抑制度量。

---

## 三、未来技术栈选型规划（五层重构架构）

```mermaid
flowchart TB
    L1["Layer 1 数据底座（无 VSMB 方案）<br/>SNL + ICEYE vid-cog + VSDFormer + SARDet-100K/SSDD + 物理标定注入"]
    L2["Layer 2 核心网络（主干选型）<br/>方位规范化/旋转等变主干 + DCNv4 特征对齐 + ConvGRU/注意力融合 + Center-NWD + Soft-TBD"]
    L3["Layer 3 GPU 物理引擎<br/>PyTorch CUDA/Kornia 在线配准 + GPU 极坐标/BP 仿真 + 可微 MWP/MAPS 链路"]
    L4["Layer 4 训练与严谨评测治理<br/>Pydantic/Hydra 配置 + torch.compile/bf16 + Point/NWD/HOTA/Recall@FA"]
    L5["Layer 5 实时推理与工作台<br/>ONNX Runtime / TensorRT FP16 + FastAPI 流式轨迹质检台"]
    L1 --> L2
    L3 --> L2
    L2 --> L4 --> L5
```

### Layer 1：无 VSMB 条件下的多源数据与实测杂波底座
在无法依赖 VSMB 的前提下，构建“**无标注真实杂波预训练 + 稀疏真实交通标定 + 物理统计校准注入**”三合一数据管线：
- **多源公开数据源组合**：
  1. **动态实测视频源**：`SNL Eubank Gate` + `VSDFormer`（卡塔尔/澳大利亚/鹿特丹）+ **ICEYE Open Data Catalog STAC (`vid-cog`)** 公开采集项（原生 25 波段 `UInt16` 子孔径影像）。
  2. **静态 SAR 与运动学迁移源**：接入 **SARDet-100K / HRSID / SSDD** 提供真实 SAR 地物/舰船/车辆杂波先验；接入光学航拍/星载弱小运动目标数据集（如 **SDM-Car / VisDrone**）学习多目标长时运动学与遮挡轨迹分布，避免轨迹先验过拟合 SNL 单一道路。
- **人机协同稀疏真值标注**：利用 **SAM2 + Label Studio** 辅助工具链对已取得的 ICEYE `vid-cog` 与 VSDFormer 中实际存在运动车流/船只的片段补充关键帧点/框真值，替代盲目扩增合成框。
- **传感器自适应杂波与阴影注入**：针对不同传感器（ICEYE 16-bit 幅度 vs 8-bit MP4），在复幅度/对数幅度域直接拟合真实背景的 **Gamma / K 分布杂波直方图与子孔径散斑相关性**，校准合成阴影衰减系数与多普勒散焦模糊核。

### Layer 2：推荐网络与时空表征架构（核心算法栈）
围绕 **“端到端时空特征对齐、旋转不变性、亚像素中心点定位、可微多帧聚能”** 放弃笨重的多模型拼装：

1. **主推生产架构：旋转感知高分辨率时空中心网络（Rotation-Aware Causal Center-TBD Net）**
   - **空间编码器（无损浅层 + 旋转等变）**：采用 **ConvNeXt-Tiny / ResNet-18 + SPD-Conv** 保留 `stride=1/2` 高频弱阴影纹理；结合 **`escnn`（E(2)-Steerable 等变卷积）** 或基于实测航向角的 **方位向规范化特征网格（Azimuth-Canonicalized Warping）**，从结构上消除圆周扫描视角旋转带来的特征漂移。
   - **特征域因果对齐与融合（替代像素域反复重采样）**：丢弃手工 7 滞后像素差分栈，改用 **PyTorch CUDA 仿射初对齐 + 轻量 `DCNv4`（可变形卷积）/ 光流引导特征对齐（FGFA）** 在高维特征图上对齐过去 `W = 5–8` 帧，再经 **因果 `ConvGRU` 或轻量时空交叉注意力** 输出当前帧时序增强特征图，避免原始像素多次双线性插值冲刷弱阴影。
   - **检测头与小目标损失**：放弃易在 `<10 px` 上震荡的纯锚框回归，采用 **多目标高斯中心热图（Focal Loss）+ 亚像素偏置/宽高预测 + NWD（Normalized Wasserstein Distance）损失**。`NWD` 将边界框建模为二维高斯分布，对 `1–2 px` 标注误差平滑可微，显著优于标准 IoU 监督。
   - **端到端可微 Soft-TBD（替代硬阈值 Kalman 后处理）**：在连续特征图与低门限峰值上直接构建 **多帧时空轨迹代价体（Tracklet Cost Volume / Temporal Transformer Score Head）**，联合利用目标表观一致性、阴影物理暗差残差与恒速/微加速运动学约束输出轨迹级置信度，使原本被单帧阈值丢弃的弱目标在 3–5 帧聚能后稳定检出。
2. **无监督/自监督 SAR 杂波抑制预训练**：在海量无标注 ICEYE `vid-cog` 与 VSDFormer 帧上采用 **SAR-MAE（掩码自编码器）或因果对比预测编码（CPC）** 预训练骨干网，使网络在微调前已掌握真实 SAR 强杂波（如海杂波、建筑亮线边缘）的抑制能力。
3. **辅助/对照高速分支**：保留 **YOLO11s-P2 / RT-DETR-Tiny（引入 NWD-Loss + P2 `stride=4` 层）** 作为多尺度强对照基准，不再作为独立旋转 SAR 主检测器。

### Layer 3：GPU 原生特征计算与可微物理仿真栈
- **算子全 GPU 化**：将当前 `center_causal.py` / `spd_seg.py` 中的相位相关、仿射变换矩阵估计与多滞后特征拼接迁移至 **`torch.fft` + `kornia` / `F.grid_sample`**，消除 CPU↔GPU 拷贝与上千兆 `.npy` 磁盘特征缓存，单帧对齐与特征提取目标压降至 **`< 15 ms/帧`**（RTX 4070 上支撑 `>= 25 fps` 实时推理）。
- **物理真实感升级**：
  - 将 `VideoSARSimulator` 中的 2D 点散射模型升级为 **GPU 加速极坐标/后向投影成像 + 真实 ICEYE `vid-cog` 复散射背景叠加**；
  - 结合 **`RadarSimPy` / `Sionna RT`** 引入三维车辆网格视线遮挡与多径杂波建模；
  - 将 `MicrowavePhotonicsChannel` 与 `MAPS` 通道矩阵改写为 **PyTorch 可微层**，支持在端到端训练时在线采样随机线宽、MZM 偏置漂移与通道误差，作为真实物理级域随机化算子。

### Layer 4：配置、训练与防作弊评测工程栈
- **配置与实验治理**：以 **`Pydantic v2` Schema + `Hydra` YAML** 统一管理数据切分、物理参数、网络结构与 TBD 超参，替代各 `scripts/train_*.py` 零散 CLI 参数；接入 **轻量本地实验跟踪（SQLite + Parquet 或自托管 MLflow）**，自动绑定 `git_commit`、`dataset_hash`、`train_split_max_frame`。
- **高效训练**：基于 `PyTorch 2.7+` 开启 **`AMP (bf16/fp16)`、`torch.compile`** 与 **Copy-Paste + MixUp 小目标物理对比度增强**，匹配 8GB 显存单卡训练。
- **诚实多维评测体系（绝不凑单一指标）**：除保留 `mAP@0.5 / mAP@0.3` 与 `MOTA / HOTA` 外，新增 **`Center-Point Recall@2px/3px`、`NWD-AP` 与 `Recall @ Fixed FA/km² (及 0.5/1.0 FA/帧)`**，并在固定旋转区间分段（如 `0°–30°` / `30°–60°` / `60°–100°`）与高杂波空场独立报告失效边界。

### Layer 5：部署与可视化工作台
- **推理加速**：主干检测网络与时空对齐模块导出为 **ONNX Runtime (CUDA EP) / TensorRT FP16 Engine**，将实时流推理延迟控制在帧周期以内。
- **工作台演进**：保留 `FastAPI + 原生 JS/CSS` 零构建轻量化设计（[`server.py`](../server.py) + [`web/`](../web/index.html)），扩展 **TBD 轨迹回放、旋转角度分段统计视图、自动难例聚类（海杂波/强反射虚警 Top-K 检索）**，服务算法诊断与科研演示交付。

---

## 四、实施优先级与里程碑设计

| 优先级 | 工程与科研目标 | 核心技术动作 | 可验证验收标准 | 当前落地状态与实测核验 |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | 算子 GPU 化与配置收口 | 将 LK/相位配准与多滞后特征迁至 `torch` GPU 算子；统一 `Pydantic + YAML` 配置并去除 `.npy` 离线缓存依赖 | 推理速度提升至 `>= 25 fps`；与既有 CPU 特征数值对齐误差 `< 1e-3` | **已完成**（`videosar/gpu_ops.py` 达 `32.7 fps` / `3.6×` 加速；`videosar/schema.py` + `configs/*.yaml` 已全面接管） |
| **P1** | 旋转不变时空骨干 + NWD 头 | 构建精确 `C4` 等变编码-解码 + `CausalEgoConvGRU` + `Center-NWD` 单阶段时序网络，替换多头拼装 | SNL `617–899`（`+67°~+98°`）无重训外推掉点幅度显著收窄，`Recall@1FA` 与 `mAP@0.3` 突破基线 | **已完成**（`rot_center_tbd` 参数 `0.562M`，`Recall@1FA = 0.0318` 创全仓新高，`test/val` 保持率 `59.2%`；见 [`p1-rot-center/REPORT.md`](../deliverables/p1-rot-center/REPORT.md)） |
| **P2** | 多源 SAR 自监督与跨传感器泛化 | 基于互斥 ICEYE + Lima + SNL `<=520` 做 SAR-MAE 预训练与三源微调 | 跨场景弱阴影检测与空场虚警显著改善 | **已完成**（`rot_center_p2_tbd` 外部 5 景注入 `mAP@0.3 = 0.5193–0.6048` 全面超越旧基线，`vsd_noisy_australia` 空场 `1.38/帧`；见 [`p2-sar-mae/REPORT.md`](../deliverables/p2-sar-mae/REPORT.md)） |
| **P3** | 端到端 Soft-TBD 与可微 MWP/MAPS | 内嵌可微 `C4` 等变 3 帧 `SoftTBDCostVolume`；在线 GPU 耦合 MWP/MAPS 物理退化层并导出标准化流式运行时 | 高线宽 MWP（`1 kHz`）与 MAPS 退化鲁棒性显著提升，导出比特一致流式模型 | **已完成**（`rot_soft_tbd` `0.571M`，`1 kHz` MWP `mAP@0.5` 同骨干净增 `+92.7%`，外部 5 景注入 `mAP@0.3 = 0.6890–0.7548`，TorchScript `2.54 MB` 5 步误差 `0.0` / `28.1 FPS @ 384×384`；见 [`p3-soft-tbd/REPORT.md`](../deliverables/p3-soft-tbd/REPORT.md)） |
