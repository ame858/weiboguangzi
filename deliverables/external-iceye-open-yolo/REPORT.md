# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| iceye_iceye_6m6s6s | real | baseline | 25 | 0 | 50 | 2.00 | 0.0000 | 0.0000 | 206.8 |
| iceye_iceye_6m6s6s | real | yolo11_p2_tracked | 25 | 0 | 0 | 0.00 | 0.0000 | 0.0000 | 432.2 |
| inj_iceye_iceye_6m6s6s | synthetic | baseline | 24 | 181 | 11 | 0.42 | 0.0055 | 0.0092 | 49.5 |
| inj_iceye_iceye_6m6s6s | synthetic | yolo11_p2_tracked | 24 | 181 | 106 | 2.54 | 0.1492 | 0.2590 | 44.4 |
| iceye_iceye_9q55d0 | real | baseline | 25 | 0 | 292 | 11.68 | 0.0000 | 0.0000 | 157.7 |
| iceye_iceye_9q55d0 | real | yolo11_p2_tracked | 25 | 0 | 9 | 0.36 | 0.0000 | 0.0000 | 168.3 |
| inj_iceye_iceye_9q55d0 | synthetic | baseline | 24 | 181 | 9 | 0.33 | 0.0018 | 0.0074 | 49.3 |
| inj_iceye_iceye_9q55d0 | synthetic | yolo11_p2_tracked | 24 | 181 | 5 | 0.04 | 0.0177 | 0.0177 | 44.1 |
| iceye_iceye_9vk1mc | real | baseline | 25 | 0 | 2040 | 81.60 | 0.0000 | 0.0000 | 146.1 |
| iceye_iceye_9vk1mc | real | yolo11_p2_tracked | 25 | 0 | 39 | 1.56 | 0.0000 | 0.0000 | 165.7 |
| inj_iceye_iceye_9vk1mc | synthetic | baseline | 24 | 181 | 17 | 0.62 | 0.0062 | 0.0124 | 51.1 |
| inj_iceye_iceye_9vk1mc | synthetic | yolo11_p2_tracked | 24 | 181 | 16 | 0.42 | 0.0151 | 0.0492 | 45.2 |
| iceye_iceye_gcmd9u | real | baseline | 25 | 0 | 214 | 8.56 | 0.0000 | 0.0000 | 151.6 |
| iceye_iceye_gcmd9u | real | yolo11_p2_tracked | 25 | 0 | 3 | 0.12 | 0.0000 | 0.0000 | 168.4 |
| inj_iceye_iceye_gcmd9u | synthetic | baseline | 24 | 181 | 10 | 0.42 | 0.0000 | 0.0052 | 65.1 |
| inj_iceye_iceye_gcmd9u | synthetic | yolo11_p2_tracked | 24 | 181 | 54 | 1.58 | 0.0490 | 0.1083 | 54.0 |
| iceye_iceye_ge2kut | real | baseline | 25 | 0 | 782 | 31.28 | 0.0000 | 0.0000 | 147.2 |
| iceye_iceye_ge2kut | real | yolo11_p2_tracked | 25 | 0 | 56 | 2.24 | 0.0000 | 0.0000 | 159.3 |
| inj_iceye_iceye_ge2kut | synthetic | baseline | 24 | 181 | 9 | 0.38 | 0.0000 | 0.0074 | 45.9 |
| inj_iceye_iceye_ge2kut | synthetic | yolo11_p2_tracked | 24 | 181 | 44 | 1.17 | 0.0444 | 0.1001 | 44.5 |
| iceye_iceye_rcexms | real | baseline | 25 | 0 | 579 | 23.16 | 0.0000 | 0.0000 | 130.6 |
| iceye_iceye_rcexms | real | yolo11_p2_tracked | 25 | 0 | 0 | 0.00 | 0.0000 | 0.0000 | 163.8 |
| inj_iceye_iceye_rcexms | synthetic | baseline | 24 | 181 | 15 | 0.62 | 0.0000 | 0.0109 | 47.8 |
| inj_iceye_iceye_rcexms | synthetic | yolo11_p2_tracked | 24 | 181 | 59 | 1.25 | 0.1016 | 0.1631 | 42.6 |
