# Phase 4 / Step 2：5 通道因果时序 U-Net 评测报告

> 权重：`runs\unet_causal_v2\weights\unet_temporal_causal.pt` · best_epoch=11 · 耗时=309.6s · 推理=102.5 ms/帧

| 评测集 | 域 | val阈值 | mAP@0.5 | mAP@0.3 | P@0.5 | R@0.5 | F1@0.5 | FA/帧 | Recall@1FA | HOTA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SNL 617–899 | real | 0.60 | 0.0004 | 0.0536 | 0.012 | 0.023 | 0.016 | 9.69 | 0.0007 | 0.018 |
| proposal_v2 id_test | synthetic | 0.75 | 0.0227 | 0.1213 | 0.169 | 0.100 | 0.126 | 3.43 | 0.0249 | 0.050 |
