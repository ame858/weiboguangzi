# 端到端可微 Soft-TBD 体素检测器与在线 MWP/MAPS 物理耦合报告（`rot_soft_tbd`）

## 一、核心设计与实现清单

为克服外置后处理跟踪器无法向特征与热图反向传播的割裂问题，并提升模型在 Ka 频段微波光子（MWP）高线宽相噪及多孔径（MAPS）通道失配下的鲁棒性，新增四项核心工程组件：

1. **端到端可微 `C4` 等变 Soft-TBD 轨迹体素头（`videosar/soft_tbd.py`）**：
   - 在 `RotCausalCenterNet`（`0.562M`）基础上内嵌严格因果 3 帧轨迹体素 `SoftTBDCostVolume`（仅新增 `9,133` 参数，总参数量 **`571,363` / `0.571M`**）。
   - 每步将过去两帧中心概率图 `(P_{t-1}, P_{t-2})` 按缩放仿射矩阵配准到当前帧 `stride=2` 网格，在关于 `90°` 旋转封闭的 `16` 个运动速度假设（慢速 8 向 + 中高速 8 向）与 `1` 个静态假设 `(0, 0)` 上计算 4 维 `C4` 不变轨迹特征：当前概率 `P_t`、运动轨迹峰值能量 `max_{v!=0} E_t(v)`、平滑 LogSumExp 运动能量、运动-静态杂波裕度 `max_{v!=0} E_t(v) - S_t(0,0)`。
   - 通过 `C4LiftConv2d → C4GroupConv2d → 方向池化 → 零初始化 1×1 残差卷积` 在阈值化之前直接修正中心热图 logits，保证全网络严格 `C4` 旋转等变（两步流式误差 `< 2e-3`）与严格因果性（仅依赖 `0..t` 帧）。
2. **在线 GPU 可微 MWP + MAPS 物理退化层（`videosar/diff_physics.py`）**：
   - `DifferentiableMWPLayer`：与相干仿真后端保持同尺度慢时间采样率（`prf_hz × 128`），在复地形散斑域经方位 `FFT` 注入洛伦兹线宽 Wiener 激光相噪、MZM 正弦非线性与热噪声后再 `IFFT` 重构，全程支持 PyTorch Autograd。
   - `DifferentiableMAPSLayer`：对整个片段施加一致的 `M=3` 通道幅相失配（反映真实硬件静态失配），模拟方位周期性鬼影旁瓣。
   - 训练中以 `45%` 概率对三源无泄漏样本施加在线 GPU 物理域随机化（MWP 线宽 `100–8000 Hz`、MAPS 相位误差 `0.12–0.55 rad` 或联合退化），完全消除离线缓存。
3. **注册接口与配置**：
   - 在 `videosar/detectors.py` 注册 `rot_soft_tbd`（总计 15 个已注册因果检测器），配套 Pydantic v2 配置 [`configs/p3_soft_tbd.yaml`](../../configs/p3_soft_tbd.yaml) 与训练脚本 [`scripts/train_p3_soft_tbd.py`](../../scripts/train_p3_soft_tbd.py)。
4. **标准化运行时导出（`scripts/export_p3_runtime.py`）**：
   - 通过纯张量流式单步封装 `ExportableRotSoftTBDStep` 导出 TorchScript 运行时 `runs/p3_soft_tbd/export/rot_soft_tbd_step.ts`（`2.538 MB`），并在 5 步连续仿射旋转平移流式推理下验证数值一致性。

---

## 二、训练配置与数据隔离边界

- **初始化**：由 `runs/p2_rot_center/weights/rot_center_p2_causal.pt` 初始化 `model.base`，`soft_tbd` 末层零初始化起步。
- **训练数据（零泄露）**：
  - `50%` 实测 SNL `1–520`（`65%` 精确 `D4` + `35%` 双三次 `SO(2)` + 序列 Copy-Paste）
  - `25%` 互斥 5 景 ICEYE 弱阴影物理注入（`9G3MZC`、`9XJ64F`、`GCVEE1`、`THKXTW`、`U14ZW3`）
  - `25%` 互斥 ICEYE 与 Lima 16-bit 真实空场硬负样本
  - 严禁读取 SNL `601–899` 与 5 景外部留出评测场景。
- **训练细节**：`16 epochs` × `72 steps/epoch`，`batch_size=4`，`tile=192`，`clip_len=4`（`k=0` 热身不反传以适配 8 GB VRAM），`physics_prob=0.45`，单帧原热图辅助监督权重 `0.25`，总耗时 `839.2 s`（RTX 4070 Laptop GPU）。
- **验证标定（SNL `val = 521–600`）**：最优模型来自第 4 轮（`threshold = 0.18`，`contrast_gain = 1.35`），无外置跟踪器下验证集从初始化的 `mAP@0.3 = 0.0653 / FA = 13.71` 提升至 **`mAP@0.3 = 0.1093 (+67.4%) / mAP@0.5 = 0.0058 (+41.5%) / FA = 9.11 (-33.6%)`**。

---

## 三、全量量化评测结果

### 1. MWP 相干脉冲域消融对照（同骨干严格受控对比）

在 `coherent_pulse` 后端下，对比相同 `RotCausalCenterNet` 骨干的 `rot_center_p2_causal`（无 Soft-TBD、无在线物理耦合）与 `rot_soft_tbd`（加 `9,133` 参数 Soft-TBD + 在线 GPU MWP/MAPS 耦合）：

| 工况 | 激光线宽 | 实测 EVM | 阴影对比度 | `rot_center_p2_causal` (`mAP@0.5 / R@1FA`) | **`rot_soft_tbd` (`mAP@0.5 / mAP@0.3 / R@1FA`)** | `mAP@0.5` 净增益 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ka_ideal_no_mwp` | 0 Hz | 0.0000 | 0.3240 | 0.3831 / 0.3681 | **0.4437 / 0.6642 / 0.4637** | **+15.8%** |
| `mwp_narrow_50hz` | 50 Hz | 0.5313 | 0.3203 | 0.3606 / 0.3537 | **0.4324 / 0.6474 / 0.4665** | **+19.9%** |
| `mwp_mid_250hz` | 250 Hz | 0.9938 | 0.3065 | 0.3128 / 0.3289 | **0.4205 / 0.6329 / 0.4474** | **+34.4%** |
| **`mwp_high_1khz`** | **1000 Hz** | 1.2938 | 0.2734 | 0.1832 / 0.2103 | **0.3530 / 0.5251 / 0.3547** | **+92.7%** |
| `mwp_severe_20khz` | 20000 Hz | 1.3988 | 0.0832 | 0.0000 / 0.0000 | 0.0002 / 0.0003 / 0.0019 | 物理对比度崩溃 |

> 完整输出见 [`deliverables/mwp-coherent-ablation-rot-soft-tbd/REPORT.md`](../mwp-coherent-ablation-rot-soft-tbd/REPORT.md)。在 `1 kHz` 高线宽相干退化下，`rot_soft_tbd` 相比同骨干对照组 `mAP@0.5` 提升近一倍（`+92.7%`），`Recall@1FA` 提升 `+68.7%`。

### 2. Ka 频段 MAPS 6 工况全链路消融

| 工况 | 校准 | 去鬼影 | MWP | `rot_soft_tbd` (`mAP@0.5 / mAP@0.3`) | `R@1FA` | FA/帧 | HOTA | 测速 MAE (m/s) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `maps_uncalibrated_err` | `none` | N | N | 0.2219 / 0.3959 | 0.2180 | 3.69 | 0.201 | 2.85 |
| `maps_mnis_cal_noghost` | `mnis` | N | N | 0.3336 / 0.5421 | 0.3499 | 2.87 | 0.273 | 2.60 |
| `maps_l1_cal_noghost` | `l1` | N | N | 0.3322 / 0.5397 | 0.3260 | 2.70 | 0.273 | 2.52 |
| `maps_mnis_deghost` | `mnis` | Y | N | 0.3343 / 0.5420 | 0.3595 | 2.85 | 0.276 | 2.63 |
| `maps_oracle_deghost` | `oracle` | Y | N | 0.3481 / 0.5389 | 0.3499 | 2.73 | 0.288 | 2.36 |
| **`maps_deghost_mwp_1khz`** | `mnis` | Y | 1kHz | **0.0336** / 0.0800 | 0.0497 | 4.15 | 0.078 | 3.41 |

> 完整输出见 [`deliverables/maps-p2-rot-soft-tbd/REPORT.md`](../maps-p2-rot-soft-tbd/REPORT.md)。在最严苛的 MAPS + MWP `1 kHz` 联合退化工况下，`rot_soft_tbd` 的 `mAP@0.5 = 0.0336` 高于 `spd_unet_tbd` 的 `0.0273`（`+23.1%`）。

### 3. 5 景严格留出外部实测 SAR 跨传感器盲测（VSDFormer 3 景 + ICEYE 2 景）

| 场景 | 真实空场 FA/帧（`rot_center_p2_tbd` → **`rot_soft_tbd`**） | 弱阴影注入 `mAP@0.5 / mAP@0.3`（`rot_center_p2_tbd`） | **弱阴影注入 `mAP@0.5 / mAP@0.3`（`rot_soft_tbd`）** | `mAP@0.3` 变化 |
| :--- | ---: | ---: | ---: | ---: |
| `vsd_noisy_qatar` | 0.10 → 0.75 | 0.2020 / 0.5924 | **0.5810 / 0.7476** | **+26.2%** |
| `vsd_noisy_australia` | 1.38 → 4.17 | 0.2462 / 0.5193 | **0.4961 / 0.7024** | **+35.3%** |
| `vsd_noisy_rotterdam` | 0.38 → 1.95 | 0.1816 / 0.5705 | **0.5651 / 0.7548** | **+32.3%** |
| `iceye_6mc5kr` | 13.84 → **10.20 (-26.3%)** | 0.2002 / 0.5575 | **0.5071 / 0.6890** | **+23.6%** |
| `iceye_6qe022` | 0.60 → **0.36 (-40.0%)** | 0.2617 / 0.6048 | **0.5290 / 0.7470** | **+23.5%** |

> 完整输出见 [`deliverables/external-sar-eval-rot-soft-tbd/REPORT.md`](../external-sar-eval-rot-soft-tbd/REPORT.md)。全部 5 景留出外部 SAR 场景的弱阴影注入 `mAP@0.5` 均跃升至 `0.4961–0.5810`（`mAP@0.3` 达 `0.6890–0.7548`），显著刷新全仓库跨传感器最优记录，且两景真实 ICEYE 空场虚警率进一步下降。

### 4. SNL Eubank Gate 冻结盲测（`617–899`，283 帧 / 1,415 GT）

| 检测器 | 外置跟踪器 | mAP@0.5 | mAP@0.3 | P@0.5 | R@0.5 | FA/帧 | Recall@1FA | Recall@5FA | `test/val` 保持率（`mAP@0.3`） |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rot_center_causal` | 无 | 0.0041 | 0.0340 | — | — | 10.99 | — | — | — |
| `rot_soft_tbd`（单阶段无外置跟踪） | 无 | 0.0028 | 0.0797 | 0.026 | 0.064 | 11.71 | 0.0092 | 0.0396 | 72.9% |
| **`rot_soft_tbd_tracked`**（`vel_lead=0.0` 通用零滞后） | 有 | 0.0043 | 0.1100 | 0.032 | 0.058 | 8.67 | 0.0170 | 0.0523 | **87.6%** |
| `rot_soft_tbd_tracked`（`vel_lead=0.5` SNL 滞后补偿） | 有 | 0.0040 | **0.1357** | 0.033 | 0.059 | 8.66 | 0.0134 | 0.0502 | 73.5% |
| `rot_center_p2_tbd` | 有 | 0.0049 | 0.1206 | 0.042 | 0.061 | 7.01 | 0.0191 | 0.0580 | 75.4% |
| `radar_center_tbd` | 有 | **0.0193** | **0.1885** | **0.108** | **0.152** | **6.25** | 0.0205 | **0.1343** | 54.4% |

> **叠加长程仿射 TBD（`rot_soft_tbd_tracked`，通用默认 `vel_lead=0.0`，脚本 [`scripts/calibrate_p3_soft_tbd_tracker.py`](../../scripts/calibrate_p3_soft_tbd_tracker.py)）全维度对照**：
> - **SNL `617–899`**：零滞后配置将 `rot_soft_tbd` 的 `mAP@0.5` 提升 `+53.6%`（`0.0028 → 0.0043`）、`mAP@0.3` 提升 `+38.0%`（`0.0797 → 0.1100`）、`Recall@1FA` 提升 **`+84.8%`**（`0.0092 → 0.0170`）、`FA/帧` 降低 `-26.0%`（`11.71 → 8.67`），且 `test/val` 保持率达 **`87.6%`**；若针对 SNL 实测标注滞后开启 `vel_lead=0.5`，`mAP@0.3` 可进一步达 **`0.1357`**（单阶段 `C4` 族最高），但在零滞后仿真序列上会引入半帧框偏移，因此默认注册锁定 `vel_lead=0.0`。
> - **外部 5 景盲测（[`external-sar-eval-rot-soft-tbd-tracked/REPORT.md`](../external-sar-eval-rot-soft-tbd-tracked/REPORT.md)）**：3 景 VSDFormer 真实空场虚警全部压降（`vsd_noisy_qatar`: `0.75 → 0.65`、`vsd_noisy_australia`: `4.17 → 2.30 (-44.8%)`、`vsd_noisy_rotterdam`: `1.95 → 1.38 (-29.2%)`），同时 5 景弱阴影注入保持 `mAP@0.5 = 0.4275–0.5324 / mAP@0.3 = 0.6114–0.6650`（全面高于 `rot_center_p2_tbd`）；仅 `ICEYE_6MC5KR` 空场因低分海杂波尾迹被 `tbd_probe` 放行升至 `19.36/帧`。
> - **MWP & MAPS 消融（[`mwp-coherent-ablation-rot-soft-tbd-tracked/REPORT.md`](../mwp-coherent-ablation-rot-soft-tbd-tracked/REPORT.md) / [`maps-p2-rot-soft-tbd-tracked/REPORT.md`](../maps-p2-rot-soft-tbd-tracked/REPORT.md)）**：MAPS 全部 5 项无 MWP 工况 `mAP@0.5` 均进一步提升（`maps_mnis_deghost`: `0.3343 → 0.3492`，测速 MAE `2.63 → 2.45 m/s`；`maps_oracle_deghost`: `0.3481 → 0.3667`），`maps_deghost_mwp_1khz` 保持 `0.0327`；MWP `50 Hz` 提升至 `0.4356`，`1 kHz` 保持 `0.3497`。

### 5. TorchScript 导出一致性与流式吞吐（RTX 4070 Laptop GPU，AMP FP16）

- **导出产物**：`runs/p3_soft_tbd/export/rot_soft_tbd_step.ts`（`2.538 MB`，`571,363` 参数）
- **5 步仿射流式数值一致性**（对比 Eager `RotSoftTBDCenterNet.forward_step`）：`max_abs_diff_pred = 0.0`、`max_abs_diff_prob = 0.0`、`max_abs_diff_state = 0.0`、`max_abs_diff_probs = 0.0`（完全比特一致）
- **流式吞吐**：
  - `384 × 384`：Eager `33.32 ms/帧 (30.02 FPS)` · TorchScript `35.58 ms/帧 (28.11 FPS)`
  - `720 × 660`：Eager `129.81 ms/帧 (7.70 FPS)` · TorchScript `139.34 ms/帧 (7.18 FPS)`
- **ONNX 状态**：当前环境未安装 `onnx` 包，脚本按约定跳过 `.onnx` 并在 `runs/p3_soft_tbd/export/export_report.json` 中显式记录；安装 `onnx` 后可直接执行同一脚本生成动态分辨率 `.onnx`。

---

## 四、诚实边界与已知局限

1. **SNL 实测极小目标绝对精度仍受单场景标注规模制约**：`rot_soft_tbd` 在 SNL `617–899` 盲测上虽然在无外置跟踪器下将单阶段 `mAP@0.3` 相比 `rot_center_causal` 翻倍（`0.0340 → 0.0797`）并保持 `72.9%` 的跨旋转保持率，但绝对精度仍低于带外置仿射 Kalman 轨迹滤波的 `rot_center_p2_tbd`（`0.1206`）与多模型集成 `radar_center_tbd`（`0.1885`），说明 3 帧局部体素尚不能完全替代 6–10 帧长程轨迹确认对高频虚警的抑噪能力。
2. **VSDFormer 空场虚警权衡**：在线 MWP/MAPS 强退化增强显著提升了低对比度阴影的召回率（外部 5 景注入 `mAP@0.3` 全面突破 `0.69–0.75`），但在未叠加外置轨迹确认时，高噪声 VSDFormer 空场（如 `vsd_noisy_australia`）虚警为 `4.17/帧`（高于带外部 TBD 跟踪的 `rot_center_p2_tbd` 的 `1.38/帧`）。
3. **极端 20 kHz 相干退化的物理极限**：当激光线宽升至 `20 kHz`、阴影对比度坍塌至 `0.0832` 时，图像域已几乎丧失阴影可分辨性（`mAP@0.5 = 0.0002`），需在雷达前端通过窄线宽激光器或复数回波域相位自聚焦补偿解决。
