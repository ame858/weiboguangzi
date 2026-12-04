# Ka 频段微波光子视频 SAR 动目标阴影检测与跟踪（Video-SAR v2.0）

本项目围绕 **Ka 频段微波光子（MWP）视频 SAR 动目标阴影建模、弱目标因果检测与仿射稳像 Track-Before-Detect（TBD）跟踪** 展开，坚持**“实测盲测为主门槛，物理仿真与光子链路退化为独立可控消融支线”**的工程原则，严禁 `real` 与 `synthetic` 数据混池评测。

---

## 一、技术文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 系统五层架构、文档组织规范、数据切分隔离契约、`videosar/detectors.py` 全量注册表 |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | SNL Eubank Gate 899 全量盲测、VSDFormer + ICEYE 跨传感器评测、MWP 与 MAPS 消融统一指标与失效边界 |
| [`docs/TECH_STACK.md`](docs/TECH_STACK.md) | 现役运行时依赖基线、核心技术瓶颈分析与面向“无 VSMB / 旋转视场 / 弱小阴影”的未来五层技术栈选型 |
| [`docs/HANDOFF.md`](docs/HANDOFF.md) | Windows PowerShell 常用复现命令速查与沙盒/数据隔离红线 |
| [`docs/web-ui-handoff.md`](docs/web-ui-handoff.md) | FastAPI + 原生 JS 本地可视化对比工作台开发与维护约定 |
| [`docs/legacy-module-index.md`](docs/legacy-module-index.md) | `python -m videosar` 一代研究模块与 `deliverables/` 历史索引 |
| [`CONTEXT.md`](CONTEXT.md) / [`团队成员学习与任务清单.md`](团队成员学习与任务清单.md) | 领域术语表、团队分工与实验学习路径 |

---

## 二、核心能力与已注册因果检测器

所有检测器均通过 [`videosar/detectors.py`](videosar/detectors.py) 暴露统一严格因果接口 `predict_sequence`（仅依赖 `0..t` 历史帧）：

- **规则基线**：`baseline`、`multi_interval_baseline`
- **高分辨率小目标框检测与跟踪**：`yolo11_p2_registered`（因果配准 3 通道 + `384×384` 重叠切块 YOLO11s-P2）、`yolo11_p2_tracked`、`yolo11_p2_tbd`
- **时序分割与中心点检测**：`unet_temporal_causal`（5 通道因果 U-Net）、`spd_unet_causal`（8 通道因果配准 + 无损 SPD-Conv U-Net）、`spd_unet_tbd`
- **因果仿射稳像融合与 TBD**：`radar_center_causal`（LK-RANSAC 仿射配准 + `tiny_wide RadarCenterNet` + YOLO11s-P2 Affine/Signed WBF 融合）、`radar_center_tbd`（`CausalAffineTBDTracker` 轨迹重打分与滑行）
- **单阶段旋转等变与端到端 Soft-TBD 网络**：`rot_center_causal` / `rot_center_tbd`（精确 `C4` 群等变编码-解码 + `CausalEgoConvGRU` + `Center-NWD` 头）、`rot_center_p2_causal` / `rot_center_p2_tbd`（多源 SAR-MAE 自监督预训练 + 跨传感器三源微调）、`rot_soft_tbd` / `rot_soft_tbd_tracked`（内嵌可微 `C4` 等变 Soft-TBD 轨迹体素 + 在线 GPU MWP/MAPS 物理耦合与 TorchScript/ONNX 导出）、`rot_hr_causal` / `rot_hr_tbd`（全分辨率 `stride=1` + 精确 `C4` 等变方向框回归头 `C4EquivariantBoxHead` + `C4LineContext`）

---

## 三、快速开始（Windows PowerShell，仓库根目录）

```powershell
# 1. 创建/确认虚拟环境并安装核心依赖
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 运行核心单元测试与交付脚本编译检查（标准沙盒需先清理 PYTHONPYCACHEPREFIX）
Remove-Item Env:PYTHONPYCACHEPREFIX -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m unittest tests/test_deliverables_compile.py tests/test_videosar_refactor.py -v

# 3. 运行端到端基准冒烟评测（生成 config.json / metrics.json / summary.csv / froc_curve.csv）
.\.venv\Scripts\python.exe scripts/run_benchmark.py --mode smoke --output-dir outputs/smoke_baseline

# 4. 运行 SNL Eubank Gate 对齐版标准盲测（严格时间块隔离：train 1-520 / val 521-600 / guard 601-616 / test 617-899）
.\.venv\Scripts\python.exe scripts/run_benchmark.py --mode eval-snl --detector radar_center_tbd --data-root data/snl_v2_aligned --output-dir outputs/eval_snl_center_tbd

# 5. 运行外部实测跨传感器评测（VSDFormer 3 景 + ICEYE 2 景）与相干脉冲 MWP / MAPS 消融
.\.venv\Scripts\python.exe scripts/eval_external_sar.py --detector spd_unet_tbd --output-dir deliverables/external-sar-eval-spd-tbd
.\.venv\Scripts\python.exe scripts/run_mwp_coherent_ablation.py --detector spd_unet_tbd --output-dir deliverables/mwp-coherent-ablation-spd-tbd
.\.venv\Scripts\python.exe scripts/run_maps_p2_ablation.py --detector spd_unet_tbd --output-dir deliverables/maps-p2-spd-tbd

# 6. 启动离线可视化工作台（http://127.0.0.1:8000）
.\.venv\Scripts\python.exe server.py
```

---

## 四、数据隔离与评测红线

1. **禁止混合汇总**：`ExperimentRunner` 将实测结果写入 `metrics.json["real_blind_eval"]`，仿真消融写入 `metrics.json["synthetic_ablation"]`，绝不混池求平均。
2. **禁止低分辨率与泄露模块**：默认分辨率强制 `>= 256×256`，已永久下线旧版 `videosar/proposal_data.py`（调用将抛出 `LegacyProposalDataRemovedError`）。
3. **严格切分隔离**：SNL 验证集 `521–600` 仅用于阈值/超参标定，隔离带 `601–616` 禁止读取，冻结盲测 `617–899` 严禁参与底图裁剪或模型调整。
