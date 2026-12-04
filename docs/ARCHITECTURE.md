# 系统架构与技术文档体系（Architecture & Documentation Taxonomy）

本文档定义 **Ka 频段微波光子（MWP）视频 SAR 动目标阴影检测与跟踪** 项目的工程架构、模块职责、严格防泄露契约以及仓库级文档组织规范。

---

## 一、技术文档体系规划

仓库文档按“入口索引 → 系统设计 → 量化基准 → 演进蓝图 → 单项报告”五层组织，避免过程性流水账与分散重复：

| 层级 | 文档路径 | 定位与职责 | 维护原则 |
| :--- | :--- | :--- | :--- |
| **1. 仓库入口** | [`README.md`](../README.md) | 项目定位、环境要求、文档导航与 Windows PowerShell 快速开始 | 只保留最新稳定入口命令与全局导航 |
| **2. 系统与设计文档** | [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) | 数据流、核心类与接口契约、检测器注册表、工程隔离红线 | 随 `videosar/` 核心接口同步更新 |
| **3. 统一基准清单** | [`docs/BENCHMARKS.md`](BENCHMARKS.md) | SNL / 外部实测 / MWP / MAPS / Sim-to-Real 统一指标矩阵与失效边界 | 严禁 `real` 与 `synthetic` 混池；所有数字对应可复现输出 |
| **4. 技术栈演进蓝图** | [`docs/TECH_STACK.md`](TECH_STACK.md) | 现役运行时依赖基线、核心技术瓶颈与下一代端到端技术栈选型 | 面向“无 VSMB、旋转视场、极弱对比度”场景做顶层选型 |
| **5. 运行指南与专项说明** | [`docs/HANDOFF.md`](HANDOFF.md) / [`docs/web-ui-handoff.md`](web-ui-handoff.md) / [`CONTEXT.md`](../CONTEXT.md) | 常用复现命令、Web 工作台约定、领域核心术语与成员任务分工 | 运行指令与工作台接口约定集中维护 |
| **6. 单项实验报告** | `deliverables/*/REPORT.md` | 特定实验或消融的参数配置、消融明细与结论归档 | 独立自洽，附对应 `outputs/` 或脚本入口 |

---

## 二、总体系统架构

系统围绕 **“实测盲测为主门槛，物理仿真与 MWP/MAPS 链路退化为独立可验证支线”** 组织为五层架构：

```mermaid
flowchart LR
    D["数据与对齐层<br/>videosar/datasets/"] --> F["因果配准与特征层<br/>snl_causal / spd_seg / center_causal"]
    S["物理仿真与信道退化层<br/>simulation + mwp + maps"] --> F
    F --> M["统一检测器接口<br/>videosar/detectors.py"]
    M --> T["因果仿射 TBD 跟踪层<br/>CausalAffineTBDTracker"]
    T --> E["严格隔离评测与指标层<br/>experiment.py + metrics.py"]
    E --> O["标准化产物 outputs/<br/>config / metrics / summary / froc"]
    O --> W["FastAPI + 原生 JS 工作台<br/>server.py + web/"]
```

### 1. 数据与对齐层（`videosar/datasets/`）
- **`base.py`**：提供统一序列数据结构 `SequenceRecord`、`TemporalWindowSample`、因果滑窗 `VideoSARSequenceDataset`、重叠切块计算 `compute_tile_grid` 与互斥序列划分 `split_sequence_ids`。
- **`snl.py` (`SNLDataset`)**：加载 Sandia National Laboratories Eubank Gate 实测视频（`data/snl_v2_aligned/`，899 帧 / `660×720` / `7,032` 个框，通过 `gt_frame_offset` 修复帧号偏移），执行严格时间块划分：
  - `train`: `1–520`（4,887 框；合成背景裁剪仅允许从此区间取帧）
  - `val`: `521–600`（657 框；阈值与超参数标定）
  - `guard`: `601–616`（16 帧隔离带，防止因果/时序窗口跨区泄露）
  - `test`: `617–899`（283 帧 / 1,415 框，中位框尺寸 `7.71 × 14.61 px`，冻结盲测）
- **`vsmb.py` (`VSMBDataset`)**：兼容 DarkLabel MOT 格式与按 `sequence_id` 严格互斥的 `70/15/15` 序列切分；当本地未配备 VSMB 数据时，跨场景实测校验由 `scripts/eval_external_sar.py` 基于本地 VSDFormer（3 景）+ ICEYE Open `vid-cog`（2 景）承担。

### 2. 物理仿真、微波光子与多孔径成像层（`videosar/simulation.py`, `videosar/mwp.py`, `videosar/maps.py`）
- **`simulation.py` (`VideoSARSimulator`)**：
  - 强制分辨率 `>= 256×256`（`config.py` 校验拦截低分辨率历史配置，已废止 `proposal_data.py`）。
  - 支持三种后端：`real_bg_injection`（真实底图物理阴影注入）、`coherent_pulse`（慢时间脉冲域相干成像与动态遮挡反投影）和 `radarsimpy`（可选射线追踪接口）。
  - 支持连续圆周平台旋转模拟（`rotation_deg_per_frame` 联合变换图像、掩膜与框真值）及原生像素尺度真实空场裁剪（`crop_real_background`），用于构造零实测标注 Sim-to-Real 训练序列。
- **`mwp.py` (`MicrowavePhotonicsChannel`)**：在复基带慢时间回波上建模三类光子链路损伤：激光洛伦兹线宽相噪（Wiener 过程）、电光 MZM 正弦非线性与三阶互调、光电探测散粒噪声与热噪声，记录实测 `EVM` 与阴影对比度退化。
- **`maps.py`**：实现 Ka 频段方位向多通道多孔径 SAR（MAPS）非均匀采样建模、通道间幅度/亚像素时延/相位失配注入与盲校准（`MNIS` 最大归一化图像锐度、图像域最小 `L1-Norm`），以及抑制动目标径向速度相位失配导致的 `M-1` 个方位向鬼影算法。

### 3. 因果检测器注册层（`videosar/detectors.py`）
所有检测器实现统一序列契约：`predict_sequence(frames: np.ndarray) -> List[List[BoxDetection]]`，并受自动化测试强制约束：**修改帧 `t` 之后任意未来帧像素，不得影响 `<= t` 帧的检测结果**。

| 注册名 | 实现类 | 特征与核心结构 | 默认权重 / 配置来源 |
| :--- | :--- | :--- | :--- |
| `baseline` | `BaselineCausalDetector` | 因果背景差分 + 暗区连通域阈值 | 无参数（规则基线） |
| `multi_interval_baseline` | `MultiIntervalBaselineDetector` | 多步长 `lags=(1,3,5)` 暗残差聚合 | 无参数（规则基线） |
| `yolo11_p2_registered` | `YOLORegisteredTileDetector` | 因果配准 3 通道特征 + YOLO11s-P2（stride=4）重叠切块 | `runs/snl_phase2/weights/snl_plus_aug/weights/best.pt` |
| `yolo11_p2_tracked` | `YOLOTrackedTileDetector` | `yolo11_p2_registered` + 轻量轨迹运动确认过滤 | 同上 |
| `yolo11_p2_tbd` | `YOLOP2TBDDetector` | `yolo11_p2_registered` + `CausalAffineTBDTracker` | 同上（`vel_lead=0.0`） |
| `unet_temporal_causal` | `UNetTemporalCausalDetector` | 5 通道因果配准灰度/差分帧 + SMP U-Net | `runs/unet_causal_v2/weights/unet_temporal_causal.json` |
| `spd_unet_causal` | `SPDCausalSegDetector` | 8 通道因果配准特征 + 无损 SPD-Conv U-Net（中心热图+分割） | `runs/spd_unet_p3/weights/spd_unet_causal.json` |
| `spd_unet_tbd` | `SPDCausalTBDDetector` | `spd_unet_causal` + `CausalAffineTBDTracker` | 同上（`vel_lead=0.0`） |
| `radar_center_causal` | `RadarCenterCausalDetectorWrapper` | `CausalAffineStack` LK-RANSAC 仿射配准 + `tiny_wide RadarCenterNet` + YOLO11s-P2 Affine/Signed WBF 单帧融合 | `runs/snl_center_v2/weights/radar_center_causal.json` |
| `radar_center_tbd` | `RadarCenterTBDDetectorWrapper` | `radar_center_causal` + `CausalAffineTBDTracker`（仿射稳像 Kalman、低分候选用阴影物理残差与运动一致性重打分、1 帧滑行及滞后补偿） | `runs/snl_center_v2/weights/radar_center_tbd.json` |
| `rot_center_causal` | `RotCenterCausalDetectorWrapper` | `IsotropicRadarFrontend` + 精确 `C4` 群等变编码-解码（`C4DualPool2d`）+ 仿射运动补偿 `CausalEgoConvGRU` + `Center-NWD` 头（`0.562M` 单阶段） | `runs/p1_rot_center/weights/rot_center_causal.json` |
| `rot_center_tbd` | `RotCenterTBDDetectorWrapper` | `rot_center_causal` + `CausalAffineTBDTracker`（GPU 预计算 `shadow_maps`） | `runs/p1_rot_center/weights/rot_center_tbd.json` |
| `rot_center_p2_causal` | `RotCenterP2CausalDetectorWrapper` | SAR-MAE 多源预训练 `C4` 编码器 + 三源均衡微调 `RotCausalCenterNet`（`0.562M`） | `runs/p2_rot_center/weights/rot_center_p2_causal.json` |
| `rot_center_p2_tbd` | `RotCenterP2TBDDetectorWrapper` | `rot_center_p2_causal` + `CausalAffineTBDTracker`（跨传感器泛化与低虚警抑噪） | `runs/p2_rot_center/weights/rot_center_p2_tbd.json` |
| `rot_soft_tbd` | `RotSoftTBDDetectorWrapper` | `RotSoftTBDCenterNet`（`C4` 等变编码-解码 + `CausalEgoConvGRU` + 端到端可微 3 帧 `SoftTBDCostVolume` + 在线 GPU MWP/MAPS 物理耦合，`0.571M`，支持 TorchScript 导出） | `runs/p3_soft_tbd/weights/rot_soft_tbd.json` |
| `rot_soft_tbd_tracked` | `RotSoftTBDTrackedDetectorWrapper` | `rot_soft_tbd` + 长程 `CausalAffineTBDTracker`（通用零滞后 `vel_lead=0.0`，兼顾 SNL 低虚警与多场景轨迹抑噪） | `runs/p3_soft_tbd/weights/rot_soft_tbd_tracked.json` |
| `rot_hr_causal` | `RotHRCausalDetectorWrapper` | `RotHRCenterNet`（15 通道全滞后前端 + `C4LineContext` + 全分辨率 `stride=1` 残差融合 + `C4EquivariantBoxHead`，`0.585M`） | `runs/p4_rot_hr/weights/rot_hr_causal.json` |
| `rot_hr_tbd` | `RotHRTBDDetectorWrapper` | `rot_hr_causal` + `CausalAffineTBDTracker`（零跨旋转掉点与低海杂波空场虚警） | `runs/p4_rot_hr/weights/rot_hr_tbd.json` |

### 4. 评测隔离、指标与标准化产物（`videosar/experiment.py`, `videosar/metrics.py`）
- **域隔离保护**：`ExperimentRunner` 强制把实测结果写入 `metrics.json["real_blind_eval"]`，仿真消融写入 `metrics.json["synthetic_ablation"]`，代码层禁止跨域混池计算总均值。
- **目标级与 MOT 指标**：全面基于 `BoxDetection` 计算 `mAP@0.5`、`mAP@0.3`、`P@0.5 / R@0.5 / F1@0.5`、`FA/frame`、`Recall@1FA / 2FA / 5FA` 以及 `MOTA / IDF1 / HOTA / DetA`，兼容零目标空场（无 NaN）。
- **标准输出契约**：每次运行均生成 `config.json`、`metrics.json`、`summary.csv`、`froc_curve.csv`，供 [`server.py`](../server.py) 与 [`web/`](../web/index.html) 离线工作台直读。

---

## 三、工程硬性约束（不可违反）

1. **严格因果性**：`t` 时刻任意配准、背景建模、归一化滑窗、热图打分与轨迹关联均只能读取 `0..t` 帧。
2. **禁止数据泄露**：SNL `521–600` 仅限验证标定，`601–616` 隔离带禁止任何读取，`617–899` 严禁参与底图裁剪、均值方差统计或阈值搜索。
3. **禁止域混池**：外部实测空场（`real`）统计虚警，注入序列（`synthetic`）单独统计注入召回，绝不合并报告单一均值。
4. **文档规范**：技术文档与实验报告应直接陈述设计、条件、指标与局限边界，避免使用过程性阶段代号或轮次流水账描述。
