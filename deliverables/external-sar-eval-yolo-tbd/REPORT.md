# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vsd_noisy_qatar | real | baseline | 40 | 0 | 405 | 10.12 | 0.0000 | 0.0000 | 148.2 |
| vsd_noisy_qatar | real | yolo11_p2_tbd | 40 | 0 | 1 | 0.03 | 0.0000 | 0.0000 | 382.0 |
| inj_vsd_noisy_qatar | synthetic | baseline | 24 | 181 | 17 | 0.71 | 0.0000 | 0.0157 | 45.3 |
| inj_vsd_noisy_qatar | synthetic | yolo11_p2_tbd | 24 | 181 | 253 | 8.46 | 0.1592 | 0.2415 | 85.3 |
| vsd_noisy_australia | real | baseline | 40 | 0 | 385 | 9.62 | 0.0000 | 0.0000 | 108.6 |
| vsd_noisy_australia | real | yolo11_p2_tbd | 40 | 0 | 469 | 11.72 | 0.0000 | 0.0000 | 347.0 |
| inj_vsd_noisy_australia | synthetic | baseline | 24 | 181 | 6 | 0.21 | 0.0028 | 0.0110 | 48.7 |
| inj_vsd_noisy_australia | synthetic | yolo11_p2_tbd | 24 | 181 | 66 | 2.54 | 0.0121 | 0.0131 | 70.9 |
| vsd_noisy_rotterdam | real | baseline | 40 | 0 | 810 | 20.25 | 0.0000 | 0.0000 | 109.9 |
| vsd_noisy_rotterdam | real | yolo11_p2_tbd | 40 | 0 | 0 | 0.00 | 0.0000 | 0.0000 | 239.4 |
| inj_vsd_noisy_rotterdam | synthetic | baseline | 24 | 181 | 18 | 0.71 | 0.0018 | 0.0297 | 43.1 |
| inj_vsd_noisy_rotterdam | synthetic | yolo11_p2_tbd | 24 | 181 | 289 | 9.58 | 0.1288 | 0.2450 | 88.7 |
| iceye_iceye_6mc5kr | real | baseline | 25 | 0 | 1150 | 46.00 | 0.0000 | 0.0000 | 158.0 |
| iceye_iceye_6mc5kr | real | yolo11_p2_tbd | 25 | 0 | 221 | 8.84 | 0.0000 | 0.0000 | 216.7 |
| inj_iceye_iceye_6mc5kr | synthetic | baseline | 24 | 181 | 6 | 0.25 | 0.0000 | 0.0028 | 43.3 |
| inj_iceye_iceye_6mc5kr | synthetic | yolo11_p2_tbd | 24 | 181 | 217 | 6.88 | 0.1937 | 0.2746 | 74.8 |
| iceye_iceye_6qe022 | real | baseline | 25 | 0 | 173 | 6.92 | 0.0000 | 0.0000 | 150.6 |
| iceye_iceye_6qe022 | real | yolo11_p2_tbd | 25 | 0 | 31 | 1.24 | 0.0000 | 0.0000 | 204.4 |
| inj_iceye_iceye_6qe022 | synthetic | baseline | 24 | 181 | 19 | 0.75 | 0.0018 | 0.0214 | 41.8 |
| inj_iceye_iceye_6qe022 | synthetic | yolo11_p2_tbd | 24 | 181 | 334 | 11.75 | 0.1220 | 0.2810 | 82.8 |
