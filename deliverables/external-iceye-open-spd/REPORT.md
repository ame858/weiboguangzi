# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| iceye_iceye_6m6s6s | real | baseline | 25 | 0 | 50 | 2.00 | 0.0000 | 0.0000 | 171.9 |
| iceye_iceye_6m6s6s | real | spd_unet_causal | 25 | 0 | 5 | 0.20 | 0.0000 | 0.0000 | 209.7 |
| inj_iceye_iceye_6m6s6s | synthetic | baseline | 24 | 181 | 11 | 0.42 | 0.0055 | 0.0092 | 46.4 |
| inj_iceye_iceye_6m6s6s | synthetic | spd_unet_causal | 24 | 181 | 253 | 6.92 | 0.2949 | 0.3726 | 64.4 |
| iceye_iceye_9q55d0 | real | baseline | 25 | 0 | 292 | 11.68 | 0.0000 | 0.0000 | 165.6 |
| iceye_iceye_9q55d0 | real | spd_unet_causal | 25 | 0 | 13 | 0.52 | 0.0000 | 0.0000 | 176.9 |
| inj_iceye_iceye_9q55d0 | synthetic | baseline | 24 | 181 | 9 | 0.33 | 0.0018 | 0.0074 | 47.0 |
| inj_iceye_iceye_9q55d0 | synthetic | spd_unet_causal | 24 | 181 | 145 | 4.04 | 0.1691 | 0.2537 | 56.8 |
| iceye_iceye_9vk1mc | real | baseline | 25 | 0 | 2040 | 81.60 | 0.0000 | 0.0000 | 161.5 |
| iceye_iceye_9vk1mc | real | spd_unet_causal | 25 | 0 | 5 | 0.20 | 0.0000 | 0.0000 | 177.5 |
| inj_iceye_iceye_9vk1mc | synthetic | baseline | 24 | 181 | 17 | 0.62 | 0.0062 | 0.0124 | 46.5 |
| inj_iceye_iceye_9vk1mc | synthetic | spd_unet_causal | 24 | 181 | 132 | 3.83 | 0.1320 | 0.2980 | 54.9 |
| iceye_iceye_gcmd9u | real | baseline | 25 | 0 | 214 | 8.56 | 0.0000 | 0.0000 | 165.0 |
| iceye_iceye_gcmd9u | real | spd_unet_causal | 25 | 0 | 0 | 0.00 | 0.0000 | 0.0000 | 184.5 |
| inj_iceye_iceye_gcmd9u | synthetic | baseline | 24 | 181 | 10 | 0.42 | 0.0000 | 0.0052 | 48.2 |
| inj_iceye_iceye_gcmd9u | synthetic | spd_unet_causal | 24 | 181 | 221 | 6.21 | 0.2560 | 0.3624 | 53.8 |
| iceye_iceye_ge2kut | real | baseline | 25 | 0 | 782 | 31.28 | 0.0000 | 0.0000 | 162.2 |
| iceye_iceye_ge2kut | real | spd_unet_causal | 25 | 0 | 2 | 0.08 | 0.0000 | 0.0000 | 182.4 |
| inj_iceye_iceye_ge2kut | synthetic | baseline | 24 | 181 | 9 | 0.38 | 0.0000 | 0.0074 | 49.4 |
| inj_iceye_iceye_ge2kut | synthetic | spd_unet_causal | 24 | 181 | 228 | 6.96 | 0.1812 | 0.2736 | 64.7 |
| iceye_iceye_rcexms | real | baseline | 25 | 0 | 579 | 23.16 | 0.0000 | 0.0000 | 140.0 |
| iceye_iceye_rcexms | real | spd_unet_causal | 25 | 0 | 0 | 0.00 | 0.0000 | 0.0000 | 188.8 |
| inj_iceye_iceye_rcexms | synthetic | baseline | 24 | 181 | 15 | 0.62 | 0.0000 | 0.0109 | 46.4 |
| inj_iceye_iceye_rcexms | synthetic | spd_unet_causal | 24 | 181 | 184 | 5.33 | 0.1656 | 0.2478 | 60.8 |
