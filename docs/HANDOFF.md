# 项目交接文档 — Video-SAR 动目标检测与跟踪

> 更新时间：2026-11-25 23:10 GMT+8
> 适用对象：接手本项目的协作者或 Agent
> 仓库：`https://github.com/ame858/weiboguangzi.git`
> 当前分支：`fix/snl-alignment-p0`（基于 `main@8086aa0` 完成 Phase 0 纠偏与对齐重跑）

---

## 一、项目目标与当前范式

微波光子 Ka 频段视频 SAR 动目标阴影建模与智能检测。v2.0 的核心是**倒置数据主次**：

- 公开实测集（VSMB / SNL Eubank Gate）作为**不可作弊的盲测主门槛**
- 物理仿真与微波光子（MWP）链路退化收束为**独立可控的消融支线**
- 严禁把 `real` 与 `synthetic` 指标混池求平均

v1 一代 CLI（`python -m videosar`，注：因 v2.0 替换 `simulation.py`/`config.py` 当前缺 `box_mean` 暂不可直接跑）与 v2.0 基准 CLI（`python scripts/run_benchmark.py`）并存。**新实验一律走 v2.0 入口**。历史模块清单见 [docs/legacy-module-index.md](legacy-module-index.md)。

---

## 二、Phase 0 关键发现与修复（2026-11-25 晚）

### 1. 已定位并修复原 `snl_v2` 149 帧错位 Bug
此前工单 4/5 在 `E:/workspace/weiboguangzi-refactor/data/snl_v2/` 上跑出全 0 `mAP@0.5`，原误判为“数据量不足”。经逐像素校验实证：
- `snl_v2/frames/frame_00001.png` 与 `runs/snl-causal-study/eubank-gray-660x720.raw[0]`（MP4 零基第 `150` 帧）完全一致（`corr=1.0`, `max_diff=0`），即 `frame_00378.png` 对应 MP4 第 `527` 帧；
- 而原 `snl_v2/gt.txt` 使用了 MP4 帧号 `150..527`（如 `fid=527` 对应 `000379.json`，与 `frame_00378` 相关系数 `0.9979`，与 `frame_00527` 仅 `0.6484`），导致所有训练/测试样本与真值框整体错位 149 帧！

**已落地修复**：
- 新增 `scripts/prepare_snl_aligned.py` 生成像素对齐数据集 `data/snl_v2_aligned/`（`gt.txt` 映射至 1-based `1..378`，恢复全部 369 帧 / 3216 框，锚点验证 `corr >= 0.992`）。
- `videosar/datasets/snl.py` 新增 `gt_frame_offset` 参数及零匹配告警。
- 重建严格隔离训练集 `data/proposal_v2_snl240/`（`--snl-min-train-frame 1 --snl-max-train-frame 240 --target-scale-preset snl_small`，120 序列 / 3000 帧）。

### 2. 对齐后的统一时间块切分与重跑基准（盲测区 `331–378`，48 帧 / 449 GT）

| 区段 | 对齐帧范围 | 对应 MP4 帧 | 帧数 | GT 框 | 用途 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| train | 1–240 | 150–389 | 240 | 2060 | 真实训练帧；真实底图仅从此段提取 |
| val | 241–295 | 390–444 | 55 | 494 | 选阈值/早停 |
| guard | 296–330 | 445–479 | 35 | — | 隔离带（≥16 帧且越过第 308 与 323–330 缺失标注帧） |
| **test** | **331–378** | **480–527** | **48** | **449** | **唯一盲测区（与原 `dev` 块同源）** |

对齐重跑核心指标（详见 `deliverables/snl-sim2real-deep/REPORT.md`）：

| 方法 | 组 | mAP@0.5 | mAP@0.3 | Recall@1FA | FA/frame | ms/帧 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 中值背景差分 | `snl_train` | 0.0002 | 0.0036 | 0.0000 | 165.21 | — |
| YOLO11n 3帧 | `synth_only` | 0.0000 | 0.0000 | 0.0000 | 75.23 | 17.1 |
| YOLO11n 3帧 | `snl_train` | 0.0311 | 0.1931 | 0.0223 | 16.35 | 19.9 |
| YOLO11n 3帧 | `snl_plus_aug` | **0.0480** | **0.2128** | **0.0379** | **10.40** | 32.4 |
| YOLO11n-P2 3帧 | `snl_train` | 0.0330 | **0.2154** | 0.0290 | 23.46 | 21.1 |
| YOLO11n-P2 3帧 | `snl_plus_aug` | 0.0351 | 0.1585 | **0.0379** | 15.88 | 16.9 |
| U-Net 5帧 | `snl_train` | 0.0005 | 0.0200 | 0.0045 | 5.04 | 58.5 |
| U-Net 5帧 | `snl_plus_aug` | 0.0001 | 0.0263 | 0.0022 | **3.75** | 80.1 |

**对齐重跑关键结论**：
- 修复错位后，真实盲测确立非零基准与正向 Sim-to-Real 增益（`YOLO11n` 上 `snl_plus_aug - snl_train = +0.0169 mAP@0.5`，虚警降 36%）。
- `mAP@0.3 (0.215)` 显著高于 `mAP@0.5 (0.048)`，证明后续主攻方向为**帧间局部配准 + 高分辨切块训练 + 小目标框定位/对比度对齐**。

---

## 三、环境与沙盒注意事项

1. GPU 环境：`RTX 4070 Laptop (8188 MiB)`，`torch 2.7.1+cu126`，`ultralytics 8.4.218`。
2. 沙盒内跑 Ultralytics 必须设置 `YOLO_CONFIG_DIR` 与 `MPLCONFIGDIR` 到仓库 `runs/` 下（`scripts/run_snl_sim2real_yolo.py` 已内置）。
3. `tests/test_videosar_ui.py` 中的 `V2ApiTest` 使用 `starlette.testclient`（Windows `ProactorEventLoop._make_self_pipe` 需要环回 socketpair），在标准沙盒中会被网络策略阻塞，需在非沙盒下运行 UI API 测试；`tests/test_deliverables_compile.py` 与 `tests/test_videosar_refactor.py` 可直接在沙盒内跑通。

---

## 四、下一步总体路线（Phase 1 → Phase 3）

| 阶段 | 核心事项 | 备注 |
| :--- | :--- | :--- |
| **Phase 1（数据补齐）** | 1) 按标准规范通过 `jiang-tree.json` + `acquire.py` 解封/补齐 SNL 后段标注（恢复 `617–900` 测试区）；2) 激活 `runs/snl-causal-study/external-sar/` 中已落盘的 7 段 ICEYE `_VID.mp4` 与 3 段 VSDFormer 视频作跨场景空场虚警与注入测试（不再死等失效的 VSMB 网盘） | 若 VSMB 镜像恢复，直接接入 `VSMBDataset` |
| **Phase 2（算法突破）** | 1) 因果局部帧间配准压制机载视角漂移；2) 基于 `512×512` / `256×256` 重叠瓦片训练 `YOLO11-P2` / `MiT-b0` 中心检测器并接入 `videosar/detectors.py` 统一走 `run_benchmark.py`；3) 将仿真阴影对比度校准至 SNL 实测 5 级暗度范围，攻克 `synth_only` 与 `ood_speed` 停启跟踪 | 解决当前 `mAP@0.3` 高但 `mAP@0.5` 低的框定位瓶颈 |
| **Phase 3（MWP 闭环与交付）** | 将 `MicrowavePhotonicsChannel` 从图像域后处理接入慢时间/回波相干成像域（真实反映线宽相噪导致的方位散焦与阴影对比度损失），打通 FastAPI 工作台展示并定稿结题报告 | 同步清理 `python -m videosar` v1 遗留断链与已合入旧 worktree |

---

## 五、常用运行命令（对齐版，仓库根目录）

```powershell
# 核心单测（18 项，含对齐与防泄露检查）
.\.venv\Scripts\python.exe -m unittest tests/test_deliverables_compile.py tests/test_videosar_refactor.py -v

# 1. 重建对齐版 SNL 数据集
.\.venv\Scripts\python.exe scripts/prepare_snl_aligned.py

# 2. 重建严格隔离仿真训练集（底图仅读 1..240）
.\.venv\Scripts\python.exe scripts/build_proposal_dataset.py `
  --snl-train-frames-dir data/snl_v2_aligned `
  --snl-min-train-frame 1 --snl-max-train-frame 240 `
  --target-scale-preset snl_small --output-dir data/proposal_v2_snl240

# 3. 跑通传统 + GPU 深度对照并生成汇总报告
.\.venv\Scripts\python.exe scripts/run_snl_sim2real.py
.\.venv\Scripts\python.exe scripts/run_snl_sim2real_yolo.py --epochs 60 --batch 8 --imgsz 736
.\.venv\Scripts\python.exe scripts/run_snl_sim2real_yolo.py --model-yaml deliverables/snl-causal-study/yolo11n_p2.yaml --route-tag yolo11n_p2_3frame --work-dir runs/yolo_p2_sim2real_aligned --report-name yolo_p2_report.json --csv-name yolo_p2_contrast.csv --epochs 60 --batch 8 --imgsz 736
.\.venv\Scripts\python.exe scripts/run_snl_sim2real_unet.py --epochs 40 --batch 4 --device cuda
.\.venv\Scripts\python.exe scripts/build_snl_sim2real_report.py
```

---

## 六、红线

1. 不碰主工作区原未提交文件（`.workbuddy/memory/2026-11-25.md`）。
2. 不把 `real` 与 `synthetic` 混池；不重新启用 `proposal_data.py`；分辨率不得低于 256×256。
3. SNL 底图**只允许读对齐后 `train` 窗口内**的帧（`1–240`），绝不越过 `guard`（`296–330`）或读取 `test`（`331–378`）。
4. 归一化统计量**只从 `id_train` 计算**。
5. 像素级指标空场景必须返回有限值，禁止 NaN/Inf。
6. 阈值/早停**只能在 `val(241–295)` 选**，测试集 `331–378` 不得参与任何调参。
