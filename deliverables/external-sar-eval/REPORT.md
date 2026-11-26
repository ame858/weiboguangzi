# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vsd_noisy_qatar | real | baseline | 40 | 0 | 405 | 10.12 | 0.0000 | 0.0000 | 89.1 |
| vsd_noisy_qatar | real | yolo11_p2_registered | 40 | 0 | 2 | 0.05 | 0.0000 | 0.0000 | 472.1 |
| inj_vsd_noisy_qatar | synthetic | baseline | 24 | 181 | 6 | 0.25 | 0.0000 | 0.0014 | 39.5 |
| inj_vsd_noisy_qatar | synthetic | yolo11_p2_registered | 24 | 181 | 192 | 6.88 | 0.0664 | 0.1270 | 46.1 |
| vsd_noisy_australia | real | baseline | 40 | 0 | 385 | 9.62 | 0.0000 | 0.0000 | 92.3 |
| vsd_noisy_australia | real | yolo11_p2_registered | 40 | 0 | 3490 | 87.25 | 0.0000 | 0.0000 | 167.9 |
| inj_vsd_noisy_australia | synthetic | baseline | 24 | 181 | 1 | 0.04 | 0.0000 | 0.0000 | 37.4 |
| inj_vsd_noisy_australia | synthetic | yolo11_p2_registered | 24 | 181 | 695 | 28.79 | 0.0029 | 0.0039 | 35.3 |
| vsd_noisy_rotterdam | real | baseline | 40 | 0 | 810 | 20.25 | 0.0000 | 0.0000 | 90.1 |
| vsd_noisy_rotterdam | real | yolo11_p2_registered | 40 | 0 | 2 | 0.05 | 0.0000 | 0.0000 | 155.6 |
| inj_vsd_noisy_rotterdam | synthetic | baseline | 24 | 181 | 9 | 0.38 | 0.0000 | 0.0110 | 36.4 |
| inj_vsd_noisy_rotterdam | synthetic | yolo11_p2_registered | 24 | 181 | 136 | 3.88 | 0.1331 | 0.1749 | 34.5 |
| iceye_iceye_6mc5kr | real | baseline | 25 | 0 | 1150 | 46.00 | 0.0000 | 0.0000 | 125.9 |
| iceye_iceye_6mc5kr | real | yolo11_p2_registered | 25 | 0 | 789 | 31.56 | 0.0000 | 0.0000 | 140.2 |
| inj_iceye_iceye_6mc5kr | synthetic | baseline | 24 | 181 | 1 | 0.04 | 0.0000 | 0.0000 | 35.9 |
| inj_iceye_iceye_6mc5kr | synthetic | yolo11_p2_registered | 24 | 181 | 424 | 16.21 | 0.0536 | 0.1089 | 34.8 |
| iceye_iceye_6qe022 | real | baseline | 25 | 0 | 173 | 6.92 | 0.0000 | 0.0000 | 128.1 |
| iceye_iceye_6qe022 | real | yolo11_p2_registered | 25 | 0 | 60 | 2.40 | 0.0000 | 0.0000 | 135.3 |
| inj_iceye_iceye_6qe022 | synthetic | baseline | 24 | 181 | 10 | 0.42 | 0.0000 | 0.0068 | 36.4 |
| inj_iceye_iceye_6qe022 | synthetic | yolo11_p2_registered | 24 | 181 | 258 | 8.67 | 0.1352 | 0.2408 | 37.6 |
