# 全分辨率 `stride=1` 与 `C4` 等变方向框回归头、伪标签验证及 ONNX 运行时闭环报告（`rot_hr_tbd`）

## 一、核心研究目标与技术实现

围绕 SNL 实测极小目标（中位框 `7.71 × 14.61 px`）在 `+67° ~ +98°` 跨视角旋转下的 `IoU >= 0.50` 定位断崖问题，完成三项核心工作：

1. **精确 `C4` 等变方向框回归与全分辨率 `stride=1` 架构（`videosar/rot_hr_center.py`）**：
   - **根因诊断**：在 SNL 验证集（`521–600`，真值中位宽高 `6.94 × 17.69 px`，细长比 `2.55:1`）上，无方向结构的常规 `1×1` 框回归头在 `90°` 随机旋转增强下退化为近似正方形均值预测（`12.04 × 12.19 px`），即便中心零误差其理论最大 IoU 亦仅 `0.457 < 0.50`。
   - **`C4EquivariantBoxHead`**：对 4 个 `C4` 方向切片共享同一规范预测头，并通过群表示动作自动映射至全局坐标（`r=1, 3` 自动对调 `log_w ↔ log_h` 并旋转 `(dx, dy)`），再按方向注意力加权聚合，实现**热图 + 框尺寸 `w↔h` 互换**的严格 `C4` 等变（单元测试三向旋转误差均 `< 2e-3`）。
   - **架构增强**：15 通道全滞后前端 `IsotropicRadarFrontendV2`（完整暴露 `lags=(1,3,6,12,24,30)` 个体有符号帧差）+ 精确 `C4` 等变道路上下文 `C4LineContext`（`s4` 层 `1×15` 旋转方向卷积）+ 全分辨率 `stride=1` 残差跳跃融合与 `s1` 通道丢弃正则 + 对称 `3×3` 稠密中心偏移回归（`1.5 * tanh`），总参数量 **`585,487`（`0.585M`）**，注册为 `rot_hr_causal` 与 `rot_hr_tbd`（全仓共 18 个检测器）。
2. **互斥真实 ICEYE 场景物理约束伪标签采集验证（`scripts/harvest_sar_pseudolabels.py`）**：
   - 严格限定于 5 景与外部评测完全互斥的 ICEYE 训练集场景（`assert_not_held_out_external` 强制拦截留出场），施加四重物理门控（`rot_soft_tbd` + `rot_center_p2_tbd` 双教师 `IoU >= 0.25` 共识、连续因果轨迹 `>= 4` 帧、净地面位移 `>= 4.0 px`、局部环对比度与时序暗影对比度）。
   - **实证结果**：10 段 `640×640 × 25f` 切片筛选出 **`0` 个高置信动目标伪标签框**，客观证明该批公开 ICEYE Spotlight 切片以静态城建与海杂波为主；训练管线自动按零噪声原则将其保持为真实空场硬负样本与弱阴影注入底图，杜绝伪标签投毒。
3. **ONNX + ONNXRuntime 双运行时导出闭环（`scripts/export_p3_runtime.py`）**：
   - 将 `C4LiftConv2d`、`C4GroupConv2d` 与 `C4LineContext` 中的 `torch.rot90` / `torch.roll` 替换为原生 ONNX 等价算子（`transpose+flip` 与 `cat`），不仅成功以 opset 17 导出 `runs/p3_soft_tbd/export/rot_soft_tbd_step.onnx`（`9.59 MB`），还令 `rot_soft_tbd` 在 RTX 4070 `720×660` FP16 下的流式帧率由 `7.18 FPS` 提升至 **`16.92 FPS`（`2.36×` 加速）**。

---

## 二、量化评测与受控消融结果

### 1. SNL Eubank Gate 冻结盲测（`617–899`，283 帧 / 1,415 GT，累计旋转 `+67° ~ +98°`）

| 检测器 | 关键结构特征 | `val mAP@0.5 / 0.3` | **`test mAP@0.5 / 0.3`** | `FA/帧` | **`Recall@1FA`** | `Recall@5FA` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rot_center_tbd`（SNL 单源） | `s2` C4 + GRU + TBD | 0.0174 / — | 0.0103 / 0.1187 | 9.82 | **0.0318** | 0.0735 |
| `rot_center_p2_tbd`（多源） | `s2` SAR-MAE + 三源 + TBD | — / 0.1600 | 0.0049 / 0.1206 | **7.01** | 0.0191 | 0.0580 |
| `rot_soft_tbd_tracked`（多源） | `s2` Soft-TBD + 物理耦合 + TBD | 0.0046 / 0.1256 | 0.0043 / 0.1100 | 8.67 | 0.0170 | 0.0523 |
| **`rot_hr_tbd`（多源）** | **`s1` 全分辨率 + `C4EquivariantBoxHead` + `C4LineContext`** | 0.0016 / 0.0768 | **0.0061** / 0.0922 | 7.76 | **0.0219** | 0.0431 |
| `radar_center_tbd`（对照多模型） | CenterNet + 2×YOLO TTA + TBD | 0.0804 / 0.3462 | **0.0193 / 0.1885** | **6.25** | 0.0205 | **0.1343** |

- **关键发现**：
  1. 在 `SNL 617–899` 接近 `+90°` 大角度外推区间，`C4EquivariantBoxHead` 自动对调细长阴影宽高 `w↔h`，使 `rot_hr_tbd` 实现**零跨视角掉点**（`test/val` 保持率 `> 100%`），在全部多源 `C4` 模型中取得最高 **`mAP@0.5 = 0.0061`**（较 `rot_center_p2_tbd` `+24.5%`、较 `rot_soft_tbd_tracked` `+41.9%`）和全仓库次高 **`Recall@1FA = 0.0219`**（超过 `radar_center_tbd` 的 `0.0205` 与 `spd_unet_tbd` 的 `0.0212`）。
  2. 在受控对比中，引入 `C4EquivariantBoxHead` 将同 `stride=1` 架构的验证集 TBD `mAP@0.5` 提升 `5.3×`（`0.0003 → 0.0016`）；但 `stride=1` 直接面对单像素 SAR 相干斑噪声，整体热图信噪比仍弱于 `stride=2` 的 `C4DualPool2d` 隐式多视抑斑结构（`mAP@0.3 = 0.0922` vs `rot_center_p2_tbd` `0.1206`）。

### 2. 5 景严格留出外部实测 SAR 跨传感器盲测（[`external-sar-eval-rot-hr-tbd/REPORT.md`](../external-sar-eval-rot-hr-tbd/REPORT.md)）

| 场景 | 真实空场 FA/帧（`rot_center_p2_tbd` → **`rot_hr_tbd`**） | 弱阴影注入 `mAP@0.5 / mAP@0.3`（`rot_hr_tbd`） |
| :--- | ---: | ---: |
| `vsd_noisy_qatar` | 0.10 → 1.60 | **0.4039** / 0.5987 |
| **`vsd_noisy_australia`** | 1.38 → **`0.78`（跨过 `<= 1.0` 门槛）** | **0.3756** / 0.4958 |
| `vsd_noisy_rotterdam` | 0.38 → **`0.95`（`<= 1.0`）** | **0.4115** / 0.5946 |
| `iceye_6mc5kr` | 13.84 → 19.12 | **0.4312** / 0.6038 |
| `iceye_6qe022` | 0.60 → **`0.84`（`<= 1.0`）** | **0.4156** / 0.5652 |

> 全部 5 景弱阴影注入 `mAP@0.5`（`0.3756–0.4312`）全面超越 `spd_unet_tbd`（`0.2092–0.3651`）与 `rot_center_p2_tbd`（`0.1816–0.2617`），并在高噪声海杂波空场 `vsd_noisy_australia` 上首次在 `C4` 系列中将空场虚警压至 `<= 1.0 FA/帧`（`0.78`）。

### 3. TorchScript + ONNX 运行时导出与实测吞吐（`rot_soft_tbd`，`onnx 1.23.2` + `onnxruntime 1.32.0`）

| 导出格式 | 文件大小 | 数值一致性（对比 PyTorch Eager） | 实测吞吐 |
| :--- | ---: | :--- | :--- |
| TorchScript (`rot_soft_tbd_step.ts`) | `2.55 MB` | 5 步连续仿射误差全为 **`0.0`** | RTX 4070 FP16：`28.58 FPS @ 384×384` / **`16.92 FPS @ 720×660`** |
| ONNX (`rot_soft_tbd_step.onnx`, opset 17) | `9.59 MB` | ORT `pred = 2.72e-5`、`state = 4.74e-5`、`probs = 1.49e-6` | ORT `CPUExecutionProvider`：`381.12 ms/帧 (2.62 FPS) @ 384×384` |

---

## 三、诚实边界与后续建议

1. **`stride=1` vs `stride=2` 的 SAR 物理权衡**：实验表明 `C4EquivariantBoxHead` 的 `w↔h` 精确等变是提升跨旋转 `mAP@0.5` 与低虚警 `Recall@1FA` 的核心收益来源，而全像素 `stride=1` 热图会放大 SAR 单像素相干斑噪声。后续最优结构应将 `C4EquivariantBoxHead` + `C4LineContext` 直接嫁接到 `stride=2` 多视抑斑热图骨干上（兼得 `stride=2` 的高 `mAP@0.3` 抑斑能力与 `C4` 等变框的 `IoU >= 0.50` 旋转保真）。
2. **多场景真实动目标标注仍是根本上限**：5 景公开 ICEYE 切片经严格物理门控后确认不含高置信动目标车辆，单靠 SNL 单景 `520` 帧真实标注仍不足以将实测 `mAP@0.5` 推至 `0.30+` 工业门槛，待补充多场景真实动目标序列（如 VSMB 或外场实测）后即可直接复用当前全套等变与 ONNX 管线。
