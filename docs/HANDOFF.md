# 开发运维速查与运行红线（Developer Runbook）

> 本文为日常研发与实验复现操作速查手册，系统级设计与数据流见 [`docs/ARCHITECTURE.md`](ARCHITECTURE.md)，完整指标见 [`docs/BENCHMARKS.md`](BENCHMARKS.md)，未来技术演进见 [`docs/TECH_STACK.md`](TECH_STACK.md)。

---

## 一、常用复现命令（Windows PowerShell，仓库根目录）

```powershell
# 1. 核心单测与编译检查（清掉沙盒 PYTHONPYCACHEPREFIX 后执行）
Remove-Item Env:PYTHONPYCACHEPREFIX -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m unittest tests/test_deliverables_compile.py tests/test_videosar_refactor.py -v

# 2. 校验所有已注册因果检测器权重加载
$env:YOLO_CONFIG_DIR = "$PWD\runs\.ultralytics"
.\.venv\Scripts\python.exe -c "from videosar.detectors import get_detector, list_detectors; print(list_detectors()); [get_detector(n) for n in list_detectors()]"

# 3. 准备全量 899 帧 SNL 对齐数据 & 隔离仿真集
.\.venv\Scripts\python.exe scripts/fetch_snl_labels.py --prepare-only
.\.venv\Scripts\python.exe scripts/prepare_snl_aligned.py
.\.venv\Scripts\python.exe scripts/build_proposal_dataset.py --snl-train-frames-dir data/snl_v2_aligned --snl-min-train-frame 1 --snl-max-train-frame 520 --target-scale-preset snl_small --shadow-contrast-preset snl_weak --output-dir data/proposal_v2_snl520

# 4. 运行统一 CLI 盲测评测（可选 detector 见 ARCHITECTURE.md）
.\.venv\Scripts\python.exe scripts/run_benchmark.py --mode eval-snl --detector radar_center_tbd --data-root data/snl_v2_aligned --output-dir outputs/eval_snl_center_tbd

# 5. 外部实测跨传感器、相干脉冲 MWP 与 MAPS 多孔径消融
.\.venv\Scripts\python.exe scripts/eval_external_sar.py --detector spd_unet_tbd --output-dir deliverables/external-sar-eval-spd-tbd
.\.venv\Scripts\python.exe scripts/run_mwp_coherent_ablation.py --detector spd_unet_tbd --output-dir deliverables/mwp-coherent-ablation-spd-tbd
.\.venv\Scripts\python.exe scripts/run_maps_p2_ablation.py --detector spd_unet_tbd --output-dir deliverables/maps-p2-spd-tbd

# 6. 训练参考脚本
.\.venv\Scripts\python.exe scripts/run_snl_phase2.py --epochs 45 --imgsz 512 --batch 8 --train-stride 2
.\.venv\Scripts\python.exe scripts/train_spd_unet.py
.\.venv\Scripts\python.exe scripts/train_snl_center.py
.\.venv\Scripts\python.exe scripts/train_sim2real_circular.py
```

---

## 二、环境提示与研发红线

1. **沙盒与缓存环境**：
   - 运行 `tests/test_deliverables_compile.py` 前需清除 `PYTHONPYCACHEPREFIX`，避免在受限目录写 `.pyc` 报 `PermissionError`。
   - 调用 Ultralytics YOLO 时建议设置 `$env:YOLO_CONFIG_DIR = "$PWD\runs\.ultralytics"`，防止访问系统漫游目录失败。
   - `tests/test_videosar_ui.py` 中的 `V2ApiTest` 依赖本地环回 socketpair，标准沙盒可能阻塞，可在非沙盒验证全套 UI API 测试，或单独跑 `CommandsTest` / `ImagingTest` / `ScanningTest` / `V2ContractTest`。
2. **并行工作区边界**：
   - Web 工作台代码与说明位于 `server.py`、`web/*`、`videosar_ui/*`、`tests/test_videosar_ui.py`、`scripts/smoke_web_ui.py` 及 [`docs/web-ui-handoff.md`](web-ui-handoff.md)，改动前需确认相关前端与路由测试契约。
3. **数据与实验隔离红线**：
   - 不把 `real` 与 `synthetic` 混池；不重新启用 `videosar/proposal_data.py`；分辨率不得低于 `256×256`；SNL 底图不得读取 `521–899` 帧；阈值/早停不得接触 `617–899` 测试集。
   - 保持文档与报告客观表述，禁止使用过程性阶段编号或轮次流水账措辞。
