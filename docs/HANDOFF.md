# 项目交接文档 — Video-SAR 动目标检测与跟踪

> 更新时间：2026-11-28 01:10 GMT+8
> 适用对象：接手本项目的协作者或 Agent
> 仓库：`https://github.com/ame858/weiboguangzi.git`
> 当前分支：`fix/snl-alignment-p0`（完成 Phase 0–3 + P2 MAPS 多孔径 + SNL `radar_center_causal` 因果仿射多路融合）

---

## 一、项目目标与当前范式

微波光子 Ka 频段视频 SAR 动目标阴影建模与智能检测。v2.0 的核心是**倒置数据主次**：

- 公开实测集（SNL Eubank Gate / 外部 VSDFormer + ICEYE）作为**不可作弊的盲测与跨传感器主门槛**
- 物理仿真与微波光子（MWP）链路退化作为**独立可控的消融支线**
- 严禁把 `real` 与 `synthetic` 指标混池求平均

历史 v1 模块清单见 [docs/legacy-module-index.md](legacy-module-index.md)；**新实验一律走 v2.0 入口 `scripts/run_benchmark.py` 与专题脚本**。

---

## 二、Phase 0–3 已完成成果汇总

### 1. Phase 0：修复 149 帧错位与对齐重跑（commit `cdb0e42`）
- 定位并修复原 `snl_v2` 149 帧偏移（`gt.txt` 使用 MP4 `150..527` 帧号而图像为 `1..378`），通过 `scripts/prepare_snl_aligned.py` 重建像素对齐数据集 `data/snl_v2_aligned/`，并在 `videosar/datasets/snl.py` 增加 `gt_frame_offset`。
- 在对齐子集盲测区 `331–378`（48 帧 / 449 GT）确立非零基准与 Sim-to-Real 正向增益（见 `deliverables/snl-sim2real-deep/REPORT.md`：`YOLO11n 3帧` 从 `0.0000` 恢复至 `snl_train mAP@0.5=0.0311`、`snl_plus_aug mAP@0.5=0.0480`、`mAP@0.3=0.2128`）。

### 2. Phase 1：补齐全量 899 帧 SNL 标注 + 弱对比度仿真 + 外部实测集接入
- 新增 `scripts/fetch_snl_labels.py`，从 GitHub `Jiangxb8/Video-SAR` 拉取并依据 `runs/snl-eubank-check/jiang-tree.json` 完成 **899/899** 帧 JSON SHA1 校验（`missing=0`）。
- 运行 `scripts/prepare_snl_aligned.py`，生成全量 899 帧对齐版 `data/snl_v2_aligned/`（`1..899`，共 `7032` 个标注框，0 缺失帧）：
  - **train**：`1–520`（4887 框；真实底图仅从此段提取）
  - **val**：`521–600`（657 框；仅用于阈值标定/早停）
  - **guard**：`601–616`（16 帧隔离带）
  - **test**：`617–899`（283 帧 / 1415 框；中位框尺寸仅 `7.71 × 14.61 px`，完全冻结盲测）
- 在 `scripts/build_proposal_dataset.py` 增加 `--shadow-contrast-preset snl_weak`（`(0.72, 0.90)` 弱对比度对齐 SNL 实测），生成 `data/proposal_v2_snl520/`（120 序列 / 3000 帧，`snl_max_train_frame_used=520`）。
- 新增 `scripts/eval_external_sar.py`，接入本地外部实测 SAR 视频（VSDFormer 3 景 + ICEYE 2 景，严格隔离 `real` 空场虚警与 `synthetic` 弱阴影注入，详见 `deliverables/external-sar-eval/REPORT.md`）：
  - **实测空场虚警对比（`baseline` → `yolo11_p2_registered`）**：`vsd_noisy_qatar` `10.12 → 0.05` FA/帧、`vsd_noisy_rotterdam` `20.25 → 0.05` FA/帧、`iceye_iceye_6qe022` `6.92 → 2.40` FA/帧、`iceye_iceye_6mc5kr` `46.00 → 31.56` FA/帧；失败案例为 `vsd_noisy_australia`（`9.62 → 87.25` FA/帧，强海杂波/船尾迹敏感）。
  - **弱阴影跨场景注入（`baseline` → `yolo11_p2_registered`）**：`inj_iceye_iceye_6qe022` `mAP@0.3 0.0068 → 0.2408`（`mAP@0.5=0.1352`）、`inj_vsd_noisy_rotterdam` `0.0110 → 0.1749`（`mAP@0.5=0.1331`）、`inj_vsd_noisy_qatar` `0.0014 → 0.1270`（`mAP@0.5=0.0664`）。

### 3. Phase 2：因果配准特征 + 高分辨重叠切块 YOLO11s-P2 全量盲测（`617–899`）
- 新增 `configs/yolo11s_p2.yaml`（stride=4 P2 小目标头，`7,093,299` 参数）与 `videosar/detectors.py` 中的 `YOLORegisteredTileDetector`（注册名 `"yolo11_p2_registered"`，严格因果 `CausalFeatures("registered")` + `384×384` 重叠切块 NMS）。
- 修复 `scripts/run_benchmark.py` 在使用非 `baseline` 检测器时因 `normalize_db=True` 对已压缩 8-bit PNG 二次取对数导致虚警激增（`1087.7 → 6.12` FA/帧）的问题。
- 在全量盲测 `617–899`（283 帧 / 1415 GT，详见 `deliverables/snl-phase2/REPORT.md`）结果：

| 方法 | 组 | val阈值 | mAP@0.5 | mAP@0.3 | P@0.5 | R@0.5 | F1@0.5 | FA/帧 | Recall@1FA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `median_diff_baseline` | `untrained` | — | 0.0000 | 0.0005 | 0.002 | 0.013 | 0.003 | 37.78 | 0.0000 |
| `yolo11s_p2_registered_tile384` | `synth_only` | 0.15 | 0.0000 | 0.0000 | 0.000 | 0.000 | 0.000 | 0.00 | 0.0000 |
| `yolo11s_p2_registered_tile384` | `snl_train` | 0.05 | **0.0085** | **0.1203** | 0.039 | **0.129** | **0.060** | 15.76 | **0.0170** |
| `yolo11s_p2_registered_tile384` | `snl_plus_aug` | 0.05 | 0.0058 | 0.1199 | **0.040** | 0.098 | 0.056 | **11.86** | 0.0099 |

- **坦诚边界分析**：相比 Phase 0 的 `331–378`（密度 9.35 框/帧），标准全量后段盲测 `617–899` 密度仅 5.00 框/帧且目标极小（`7.7×14.6 px`，1–2 px 偏移即跌破 `IoU=0.50`），`snl_plus_aug` 虽将误报压低 25%（`15.76 → 11.86`），但 `synth_only` 零样本迁移仍为 0、`snl_train` 出现明显验证集过拟合（Epoch 45 `val/cls_loss=3.12` vs `train/cls_loss=1.11`）。后续建议从以下两方面继续突破：
  1. 针对 `7.7×14.6 px` 小框，改用高分辨 `imgsz=736` + 多帧中心点热图 / `stacked-quantile` 7 通道或早停策略抑制过拟合；
  2. 在 `synth_only` 中引入真实 SAR 杂波纹理与因果归一化对齐（train-only stats），打通纯仿真零样本迁移。

### 4. Phase 3：相干脉冲域微波光子（MWP）退化闭环
- 在 `videosar/config.py` 与 `videosar/simulation.py` 新增 `backend="coherent_pulse"`，在慢时间脉冲域（`np.fft.fft → MicrowavePhotonicsChannel.apply → np.fft.ifft`）施加激光线宽相噪、MZM 非线性与散粒/热噪声，真实触发方位向散焦、杂波泄漏与阴影对比度损失。
- 新增 `scripts/run_mwp_coherent_ablation.py`，在 `0 / 50 / 250 / 1000 / 20000 Hz` 线宽梯度下对比 `baseline` 与 `yolo11_p2_registered`（`deliverables/mwp-coherent-ablation-baseline/REPORT.md` & `deliverables/mwp-coherent-ablation-yolo/REPORT.md`）：

| 工况 | 线宽 (Hz) | 实测 EVM | 阴影对比度 | Baseline mAP@0.5 / R@1FA | YOLO-P2-Reg mAP@0.5 / R@1FA |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ka_ideal_no_mwp` | 0 | 0.0000 | 0.2633 | 0.1112 / 0.1549 | **0.3088 / 0.2725** |
| `mwp_narrow_50hz` | 50 | 0.5313 | 0.2603 | 0.1001 / 0.1338 | **0.2334 / 0.2122** |
| `mwp_mid_250hz` | 250 | 0.9937 | 0.2491 | 0.0402 / 0.0612 | **0.1243 / 0.1052** |
| `mwp_high_1khz` | 1000 | 1.2938 | 0.2234 | 0.0017 / 0.0029 | **0.0547 / 0.0535** |
| `mwp_severe_20khz` | 20000 | 1.3988 | 0.0748 | 0.0000 / 0.0000 | 0.0003 / 0.0019 |

### 5. SNL Eubank Gate 因果仿射对齐与多路融合优化（`radar_center_causal` & `radar_center_tbd`）
- 诊断并缓解了 SNL 旋转视场（`1–600` 累计旋转 `+65.55°`）、中后段对比度衰减（`-35%`）与横向快速运动问题（详见 [deliverables/snl-center-v2/REPORT.md](../deliverables/snl-center-v2/REPORT.md)）。
- 新增 `videosar/center_causal.py`（`CausalAffineStack` LK-RANSAC 相似变换配准 + `STRIDE=1 tiny_wide RadarCenterNet` + `YOLO11s-P2 Affine / Signed-Dipole` 单帧 WBF 融合），在冻结 `val 521–600` 将 `mAP@0.5` 从 `0.0220` 升至 **`0.0502–0.0565`**（`F1=0.1723`, `mAP@0.3=0.2342–0.2700`）。
- 严格盲测 `617–899`（283 帧 / 1415 GT，`threshold=0.07`）达到 **`mAP@0.5=0.0109`**（对比 `spd_unet_p3` `0.0066` 提升 `+65.2%`）、**`mAP@0.3=0.1571`**（`+26.5%`）、**`F1@0.5=0.0841`**、`FA/帧=7.80`。
- **因果仿射 Track-Before-Detect 与运动一致性重打分升级（`radar_center_tbd`，详见 [deliverables/snl-center-tbd/REPORT.md](../deliverables/snl-center-tbd/REPORT.md)）**：不重训权重，暴露 `CausalAffineStack.last_step_matrix`，新增 `CausalAffineTBDTracker`（仿射稳像 Kalman 状态传播、低分候选入池、物理阴影残差与运动一致性二次重打分、连续热图 1 帧滑行探测、边框平滑与 `vel_lead=0.50` 滞后补偿）：
  - `val 521–600`：`mAP@0.5` `0.0513 → 0.0804`，`mAP@0.3` `0.2403 → 0.3462`，`F1@0.5` `0.1631 → 0.1836`，`R@1FA` `0.0426 → 0.0639`；
  - 冻结盲测 `617–899`（`outputs/eval_snl_center_tbd/metrics.json`）：**`mAP@0.5 = 0.0193`**（再升 **`+78.0%`**）、**`mAP@0.3 = 0.1885`**（**`+20.0%`**）、**`F1@0.5 = 0.1265`**（**`+50.4%`**）、**`FA/帧 = 6.25`**（降 **`19.9%`**）、`Recall@5FA = 0.1343`（`+52.0%`）。仍受跨旋转角度外推与极弱对比度极限制约，尚未达到 `0.30+` 工业交付水平。

### 6. 统一可插拔 TBD 跨场景验证与圆周旋转 Sim-to-Real 闭环（详见 [deliverables/unified-tbd-sim2real/REPORT.md](../deliverables/unified-tbd-sim2real/REPORT.md)）
- 在 `videosar/detectors.py` 新增通用包装器 `CausalAffineTBDWrapper`（默认 `vel_lead=0.0`，注册 `"spd_unet_tbd"` 与 `"yolo11_p2_tbd"`），将同一套因果仿射稳像 TBD 层接入外部 SAR、相干脉冲 MWP 与 MAPS 消融：
  - **外部 VSDFormer + ICEYE**：`spd_unet_tbd` 在全部 5 景弱阴影注入的 `mAP@0.3` 全面超越 `spd_unet_causal`（`0.3476–0.5281` vs `0.3019–0.4224`）；`yolo11_p2_tbd` 将强海杂波空场虚警（`vsd_noisy_australia`）从 `87.25` 压降至 **`11.72` FA/帧**（`-86.6%`）、`iceye_6mc5kr` 从 `31.56` 降至 **`8.84` FA/帧**（`-72.0%`）。
  - **MWP 与 MAPS 全线增益**：`spd_unet_tbd` 在 MWP 5 档线宽与 MAPS 6 组消融的 `mAP@0.5 / mAP@0.3` 均一致优于 `spd_unet_causal`（`maps_mnis_cal_noghost`: `0.6064/0.6862 → 0.6305/0.7108`）。
- **圆周旋转 Sim-to-Real 零样本迁移突破**：在 `VideoSARSimulator` 新增 `rotation_deg_per_frame` 与 `crop_real_background`，仅用零 SNL 标注合成序列训练（`scripts/train_sim2real_circular.py`），在冻结盲测 `617–899` 将历史 `synth_only` `0.0000 / 0.0000` 突破至 **`mAP@0.5 = 0.0016`、`mAP@0.3 = 0.0606`**（`val 521–600` 达 `0.0019 / 0.1098`）。

---

## 三、常用复现命令（仓库根目录）

```powershell
# 核心单测与编译检查（清掉沙盒 PYTHONPYCACHEPREFIX 后执行）
Remove-Item Env:PYTHONPYCACHEPREFIX -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m unittest tests/test_deliverables_compile.py tests/test_videosar_refactor.py -v

# 1. 全量 899 帧 SNL 对齐数据 & 隔离仿真集
.\.venv\Scripts\python.exe scripts/fetch_snl_labels.py --prepare-only
.\.venv\Scripts\python.exe scripts/prepare_snl_aligned.py
.\.venv\Scripts\python.exe scripts/build_proposal_dataset.py --snl-train-frames-dir data/snl_v2_aligned --snl-min-train-frame 1 --snl-max-train-frame 520 --target-scale-preset snl_small --shadow-contrast-preset snl_weak --output-dir data/proposal_v2_snl520

# 2. Phase 2 因果配准 + 重叠切块 YOLO11s-P2 基准
.\.venv\Scripts\python.exe scripts/run_snl_phase2.py --epochs 45 --imgsz 512 --batch 8 --train-stride 2

# 3. 统一 v2.0 CLI 盲测入口
.\.venv\Scripts\python.exe scripts/run_benchmark.py --mode eval-snl --detector yolo11_p2_registered --data-root data/snl_v2_aligned --output-dir outputs/snl_phase2_cli_verify

# 4. 外部实测跨传感器评测 & 相干脉冲域 MWP 消融
.\.venv\Scripts\python.exe scripts/eval_external_sar.py --detector yolo11_p2_registered --weights runs/snl_phase2/weights/snl_plus_aug/weights/best.pt
.\.venv\Scripts\python.exe scripts/run_mwp_coherent_ablation.py --detector yolo11_p2_registered --weights runs/snl_phase2/weights/snl_plus_aug/weights/best.pt --output-dir deliverables/mwp-coherent-ablation-yolo
```

---

## 四、环境提示与红线

1. **沙盒测试注意**：
   - `tests/test_deliverables_compile.py` 在标准沙盒中需先清除 `PYTHONPYCACHEPREFIX`，避免 `PermissionError`。
   - `tests/test_videosar_ui.py` 中的 `V2ApiTest` 依赖 Windows 环回 socketpair，标准沙盒会阻塞，可在沙盒中运行 `CommandsTest` / `ImagingTest` / `ScanningTest` / `V2ContractTest`，或按需在非沙盒验证全套 UI API 测试。
2. **红线**：
   - 不碰同仓库并行会话的未提交 Web UI 修改（`server.py`、`web/*`、`tests/test_videosar_ui.py`、`scripts/smoke_web_ui.py`、`.workbuddy/memory/2026-11-25.md`）。
   - 不把 `real` 与 `synthetic` 混池；不重新启用 `proposal_data.py`；分辨率不得低于 `256×256`；SNL 底图不得读取 `521–899` 帧；阈值/早停不得接触 `617–899` 测试集。
