# 统一因果仿射 TBD 跨场景验证与圆周旋转 Sim-to-Real 闭环报告

> 更新时间：2026-12-02 · 核心思路：将 `CausalAffineTBDTracker`（默认 `vel_lead=0.0` 通用零滞后配置）解耦为可插拔后处理层，统一验证跨传感器（VSDFormer / ICEYE）、相干脉冲 MWP、多孔径 MAPS 与 SNL 盲测；同时通过在 `VideoSARSimulator` 引入圆周旋转（`rotation_deg_per_frame`）与原生尺度背景裁剪（`crop_real_background`），打破 `synth_only` 零样本迁移 `0.0000` 壁垒。

---

## 一、通用因果仿射 TBD 跨场景统一评测

### 1. 外部实测 SAR（VSDFormer 3 景 + ICEYE 2 景，`deliverables/external-sar-eval-spd-tbd/` & `external-sar-eval-yolo-tbd/`）

| 场景 / 域 | `spd_unet_causal` | **`spd_unet_tbd`（本轮）** | `yolo11_p2_registered` | **`yolo11_p2_tbd`（本轮）** |
| :--- | ---: | ---: | ---: | ---: |
| `vsd_noisy_qatar` (real 空场 FA/帧) | 0.10 | 0.28 | 0.05 | **0.03** |
| `vsd_noisy_australia` (real 空场 FA/帧) | 0.05 | 0.15 | 87.25 | **11.72** (`-86.6%`) |
| `vsd_noisy_rotterdam` (real 空场 FA/帧) | 0.35 | 0.65 | 0.05 | **0.00** |
| `iceye_6mc5kr` (real 空场 FA/帧) | 2.60 | 5.36 | 31.56 | **8.84** (`-72.0%`) |
| `iceye_6qe022` (real 空场 FA/帧) | **0.00** | **0.00** | 2.40 | **1.24** |
| `inj_vsd_noisy_qatar` (`mAP@0.5 / 0.3`) | 0.2304 / 0.3150 | **0.2764 / 0.4016** | 0.0664 / 0.1270 | **0.1592 / 0.2415** |
| `inj_vsd_noisy_australia` (`mAP@0.5 / 0.3`) | **0.2356** / 0.3363 | 0.2092 / **0.3476** | — | 0.0121 / 0.0131 |
| `inj_vsd_noisy_rotterdam` (`mAP@0.5 / 0.3`) | 0.3190 / 0.4224 | **0.3651 / 0.5281** | 0.1331 / 0.1749 | 0.1288 / **0.2450** |
| `inj_iceye_6mc5kr` (`mAP@0.5 / 0.3`) | 0.1942 / 0.3019 | **0.2139 / 0.3602** | — | **0.1937 / 0.2746** |
| `inj_iceye_6qe022` (`mAP@0.5 / 0.3`) | 0.2698 / 0.3997 | **0.3360 / 0.4845** | 0.1352 / 0.2408 | 0.1220 / **0.2810** |

### 2. 相干脉冲域 MWP 链路退化（`deliverables/mwp-coherent-ablation-spd-tbd/REPORT.md`）

| 工况 | 线宽 (Hz) | `spd_unet_causal` `mAP@0.5 / 0.3` | **`spd_unet_tbd` `mAP@0.5 / 0.3`** |
| :--- | ---: | ---: | ---: |
| `ka_ideal_no_mwp` | 0 | 0.7073 / 0.7511 | **0.7108 / 0.7602** |
| `mwp_narrow_50hz` | 50 | 0.7026 / 0.7505 | **0.7121 / 0.7642** |
| `mwp_mid_250hz` | 250 | 0.6846 / 0.7346 | **0.7001 / 0.7592** |
| `mwp_high_1khz` | 1000 | 0.5761 / 0.6736 | **0.5777 / 0.6904** |
| `mwp_severe_20khz` | 20000 | 0.0075 / 0.0355 | **0.0109 / 0.0535** |

### 3. P2 Ka 频段 MAPS 多孔径消融（`deliverables/maps-p2-spd-tbd/REPORT.md`）

| 工况 | `spd_unet_causal` `mAP@0.5 / 0.3` | **`spd_unet_tbd` `mAP@0.5 / 0.3`** |
| :--- | ---: | ---: |
| `maps_uncalibrated_err` | 0.4556 / 0.5644 | **0.4702 / 0.6053** |
| `maps_mnis_cal_noghost` | 0.6064 / 0.6862 | **0.6305 / 0.7108** |
| `maps_l1_cal_noghost` | 0.6072 / 0.6870 | **0.6276 / 0.7123** |
| `maps_mnis_deghost` | 0.6081 / 0.6871 | **0.6290 / 0.7111** |
| `maps_oracle_deghost` | 0.6119 / 0.6858 | **0.6237 / 0.7121** |
| `maps_deghost_mwp_1khz` | 0.0210 / 0.0720 | **0.0273 / 0.0831** |

### 4. SNL 盲测对比汇总（`617–899`，283 帧 / 1415 GT）

- `spd_unet_causal`：`mAP@0.5 = 0.0066`, `mAP@0.3 = 0.1242`, `FA/帧 = 3.68`
- `spd_unet_tbd` (`outputs/eval_snl_spd_tbd/`)：`mAP@0.5 = 0.0064`, `mAP@0.3 = 0.1263`, `FA/帧 = 3.29`（`Recall@1FA = 0.0212`）
- `radar_center_tbd` (`outputs/eval_snl_center_tbd/`)：**`mAP@0.5 = 0.0193`**, **`mAP@0.3 = 0.1885`**, `F1@0.5 = 0.1265`, `FA/帧 = 6.25`

---

## 二、圆周旋转 Sim-to-Real 零样本迁移闭环（`scripts/train_sim2real_circular.py`）

- **定位根因**：旧版 `proposal_v2` 仿真器将 `660×720` SNL 底图压缩至 `256×256`（`2.7×` 尺度失配），且缺乏连续圆周平台旋转（`0°/frame`）与仿射对齐表征，导致 Phase 2 `synth_only` 在 SNL 上零样本迁移恒为 `0.0000 / 0.0000`。
- **物理闭环改进**：在 `videosar/config.py` 与 `videosar/simulation.py` 新增 `rotation_deg_per_frame`（支持圆周连续旋转及图像/掩膜/GT 联合变换）和 `crop_real_background`（原生像素尺度随机裁剪），并使用仅含合成目标与 SNL `≤520` 空背景中值（**0 条 SNL 真值标注**）的 28 段序列（756 帧）训练 `RadarCenterNet (tiny_wide)` + `CausalAffineTBDTracker`（`vel_lead=0.0`）。
- **零样本盲测结果**：
  - `val 521–600`：`raw` `mAP@0.5 = 0.0008, mAP@0.3 = 0.0533` → `tbd` **`mAP@0.5 = 0.0019, mAP@0.3 = 0.1098`**（ep 12 达 `0.1330`）
  - 冻结 `test 617–899`（`outputs/eval_snl_sim2real_circular/`）：**`mAP@0.5 = 0.0016`, `mAP@0.3 = 0.0606`, `Recall@1FA = 0.0106`, `Recall@5FA = 0.0261`**（打破 `0.0000` 迁移僵局，验证了圆周旋转物理建模对实测迁移的真实贡献；同时 `FA=38.45` 也诚实反映纯合成模型在强实测杂波下仍需要更高质量实测多场景数据如 VSMB 联合抑制虚警）。
