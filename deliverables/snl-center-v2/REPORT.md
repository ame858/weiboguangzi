# SNL Eubank Gate 因果仿射对齐与多路中心/P2融合评测报告 (`radar_center_causal`)

> 协议严格隔离：`train = 150–520`（含 1–520 因果历史），`val = 521–600`（阈值标定与消融选择），`guard = 601–616`（16 帧隔离带），`test = 617–899`（283 帧 / 1415 GT，中位框尺寸 `7.71 × 14.61 px`，完全冻结盲测）。

---

## 一、实测 SNL 掉点物理与工程根因定位

1. **圆周 SAR 视场持续旋转（`+0.11°/frame`）**：Lucas-Kanade + RANSAC 实测表明，SNL Eubank Gate 序列在 `1–600` 帧累计旋转 **`+65.55°`**，`lag=30` 帧内即可旋转 **`+3.13°~+3.68°`**（画面边缘静物位移达 `~16 px`）。传统纯平移相位相关配准无法补偿旋转（`lag=30` 背景 MAD 反而从 `9.83` 升至 `10.17`），导致静止建筑边缘产生大量虚警；引入**前向因果链路 LK-RANSAC 相似变换配准**（`CausalAffineStack`，约 `23.5 ms/帧`）后，`lag=30` MAD 降至 **`8.11`**，`val 521–600` 阴影 `q75` 均值信噪比提升 **`+16.2%`**（`0.845 → 0.982`）。
2. **中后段目标对比度下降与高速横向通行**：统计对比 `150–296` 与 `297–600` 发现，中位阴影深度由 `14.14 u8` 降至 **`8.87–9.62 u8`**（弱 `35%`）；且 `521–600` 中 **`69.5%` 车辆以横向运动为主**（`med |vx| = 3.08 px/帧`），相对 `6.94 px` 窄框宽度，3 帧内即完全错位，必须使用短长多时相协同与高分辨特征保留（禁止 `stride=8` U-Net 降采样及过拟合静物底图的大主干）。
3. **跨时段过拟合与尺寸混淆对比**：`21.5M` `ResNet34-FPN` 在 `495–520`（训练末段）取得 `AP@0.5=0.4825 / AP@0.3=0.7883`，仅 25 帧后的物理条件一致段 `521–545`（`min_inl=592`, `p25_dark=7.76`）却骤降至 `0.0487`；D4 `90°` 旋转增强将狭长车影混淆为宽短框（`8.59×16.61` vs `6.94×17.69`）。

---

## 二、方案设计与验证集（`521–600`）消融

针对上述根因，构建 `videosar/center_causal.py`（注册名 `"radar_center_causal"`）：
- **`CausalAffineStack`**：严格前向因果 CLAHE + GFTT + LK 光流 + `estimateAffinePartial2D(RANSAC)`，将 `lags=(1,3,6,12,24,30)` 对齐至当前帧坐标。
- **`RadarCenterNet (tiny_wide, STRIDE=1)`**：约 `480K` 纯 GroupNorm + `Dropout2d` 主干，`20` 通道物理/轨迹张量（含 `MixedTemporalContrast` 3D 卷积 + 局部残差 `Copy-Paste` + `NWD(6.0)/GIoU/PeakRank`）。
- **`YOLO11s-P2 Affine / Signed-Dipole + WBF 融合`**：在仿射对齐多时相 RGB（`[local_z, long_dark, fast_dark]` 与有符号偶极子版本）上微调 P2（`stride=4`）检测头，与 `tiny_wide` 做单帧加权框融合（WBF）及水平翻转 TTA。

| 模型/配置（严格 `val 521–600`，80 帧 / 657 GT） | mAP@0.5 | F1@0.5 | P@0.5 | R@0.5 | FA/帧 | mAP@0.3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0.0000 | 0.0009 | 0.001 | 0.003 | 45.89 | 0.0009 |
| `yolo11_p2_registered`（Phase 2 旧平移配准） | 0.0040 | 0.0391 | 0.027 | 0.023 | 1.19 | 0.0346 |
| `yolo11_p2_tracked` | 0.0126 | 0.0893 | 0.215 | 0.056 | 1.69 | 0.0592 |
| `stacked-center`（`snl-causal-study` 历史最佳，仅前296帧） | 0.0037 | 0.0413 | 0.038 | 0.046 | 9.56 | 0.0714 |
| `spd_unet_causal`（`runs/spd_unet_p3`, 6ch DIoU） | 0.0220 | 0.1224 | 0.165 | 0.097 | 4.06 | 0.1489 |
| `RadarCenterNet (resnet34_fpn, s2, D4)` | 0.0181 | 0.1085 | 0.090 | 0.135 | 11.19 | 0.1831 |
| `RadarCenterNet (tiny_wide, s1, hflip, Copy-Paste)` | 0.0229 | 0.1237 | 0.117 | 0.131 | 8.10 | 0.1925 |
| `YOLO11s-P2 Affine (conf=0.03 / 0.10)` | 0.0552 | 0.1461 | 0.132 | 0.164 | 8.91 | 0.2229 |
| `WBF(YOLO-Aff-TTA + YOLO-Signed-TTA + tiny_wide)` (`conf=0.04`) | **0.0565** | 0.1376 | 0.093 | **0.263** | 21.05 | **0.2700** |
| `WBF(YOLO-Aff-TTA + YOLO-Signed-TTA + tiny_wide)` (`conf=0.08`, 运行点近邻 `0.07`) | **0.0502** | **0.1723** | 0.146 | 0.210 | 10.09 | **0.2342** |

---

## 三、冻结盲测集（`617–899`，283 帧 / 1415 GT）正式对比结果

使用统一标准 CLI `scripts/run_benchmark.py --mode eval-snl` 对完全未参与训练及调参的盲测后段 `617–899` 进行独立评估（文件见 `outputs/eval_snl_center_v2/metrics.json`）：

| 检测器 | 阈值 | mAP@0.5 | mAP@0.3 | P@0.5 | R@0.5 | F1@0.5 | FA/帧 | Recall@1FA | Recall@5FA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | — | 0.0000 | 0.0005 | 0.002 | 0.013 | 0.0031 | 37.78 | 0.0000 | 0.0000 |
| `unet_temporal_causal` | — | 0.0004 | 0.0536 | 0.009 | 0.022 | 0.0126 | 12.30 | — | — |
| `yolo11_p2_registered` | 0.05 | 0.0026 | 0.0874 | 0.039 | 0.049 | 0.0435 | 6.12 | — | — |
| `spd_unet_causal`（`runs/spd_unet_p3`） | — | 0.0066 | 0.1242 | **0.088** | 0.071 | 0.0782 | **3.68** | — | — |
| `snl_phase2` (`yolo11s_p2 snl_train`) | 0.05 | 0.0085 | 0.1203 | 0.032 | **0.158** | 0.0531 | 23.91 | 0.0170 | — |
| **`radar_center_causal`（本轮）** | **0.07** | **0.0109** | **0.1571** | 0.067 | 0.112 | **0.0841** | 7.80 | **0.0240** | **0.0883** |

- **提升幅度**：相比本轮优化前 `spd_unet_p3`（`0.0066 / 0.1242`），盲测 **`mAP@0.5` 提升 `+65.2%`**（`0.0066 → 0.0109`，命中数 `100 → 159`），**`mAP@0.3` 提升 `+26.5%`**（`0.1242 → 0.1571`），同时虚警率显著低于同梯次纯 YOLO 方案（`7.80` vs `23.91` FA/帧）。
- **坦诚边界声明**：尽管取得了仓库内实测盲测最佳表现，但后段 `617–899`（继续旋转至 `+67°~+98°`，远超训练集角度且低对比度 `7.7×14.6 px` 目标占比高、标注本身存在 `1–2 px` 边界不确定性）下 `mAP@0.5 = 0.0109` 与 `mAP@0.3 = 0.1571` 仍**显著低于正式交付验收门槛**（如 `IoU ≥ 0.50` 下的可用检测需求），主要受限于跨角度零样本外推与微弱动阴影信噪比边界，当前未达到面向真实场景的高精度工业交付水平。

---

## 四、复现命令（仓库根目录）

```powershell
# 1. 训练并标定 STRIDE=1 因果中心分支 (仅用 SNL 150..520 -> val 521..600)
.\.venv\Scripts\python.exe scripts\train_snl_center.py --backbone tiny_wide --out-stride 1 --train-start 150 --aug-mode hflip --nwd-scale 6.0 --weight-decay 5e-3 --batch-size 12 --epochs 24

# 2. 运行冻结盲测 617..899 正式评估
.\.venv\Scripts\python.exe scripts\run_benchmark.py --mode eval-snl --data-root data/snl_v2_aligned --detector radar_center_causal --output-dir outputs/eval_snl_center_v2
```
