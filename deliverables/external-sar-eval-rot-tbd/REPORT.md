# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vsd_noisy_qatar | real | baseline | 40 | 0 | 405 | 10.12 | 0.0000 | 0.0000 | 137.3 |
| vsd_noisy_qatar | real | rot_center_tbd | 40 | 0 | 24 | 0.60 | 0.0000 | 0.0000 | 365.6 |
| inj_vsd_noisy_qatar | synthetic | baseline | 24 | 181 | 17 | 0.71 | 0.0000 | 0.0157 | 49.5 |
| inj_vsd_noisy_qatar | synthetic | rot_center_tbd | 24 | 181 | 49 | 2.04 | 0.0000 | 0.0122 | 64.6 |
| vsd_noisy_australia | real | baseline | 40 | 0 | 385 | 9.62 | 0.0000 | 0.0000 | 141.0 |
| vsd_noisy_australia | real | rot_center_tbd | 40 | 0 | 51 | 1.27 | 0.0000 | 0.0000 | 193.1 |
| inj_vsd_noisy_australia | synthetic | baseline | 24 | 181 | 6 | 0.21 | 0.0028 | 0.0110 | 51.2 |
| inj_vsd_noisy_australia | synthetic | rot_center_tbd | 24 | 181 | 31 | 1.25 | 0.0002 | 0.0176 | 61.5 |
| vsd_noisy_rotterdam | real | baseline | 40 | 0 | 810 | 20.25 | 0.0000 | 0.0000 | 131.6 |
| vsd_noisy_rotterdam | real | rot_center_tbd | 40 | 0 | 46 | 1.15 | 0.0000 | 0.0000 | 240.4 |
| inj_vsd_noisy_rotterdam | synthetic | baseline | 24 | 181 | 18 | 0.71 | 0.0018 | 0.0297 | 53.2 |
| inj_vsd_noisy_rotterdam | synthetic | rot_center_tbd | 24 | 181 | 38 | 1.46 | 0.0013 | 0.0140 | 63.6 |
| iceye_iceye_6mc5kr | real | baseline | 25 | 0 | 1150 | 46.00 | 0.0000 | 0.0000 | 166.6 |
| iceye_iceye_6mc5kr | real | rot_center_tbd | 25 | 0 | 209 | 8.36 | 0.0000 | 0.0000 | 205.3 |
| inj_iceye_iceye_6mc5kr | synthetic | baseline | 24 | 181 | 6 | 0.25 | 0.0000 | 0.0028 | 49.2 |
| inj_iceye_iceye_6mc5kr | synthetic | rot_center_tbd | 24 | 181 | 50 | 1.92 | 0.0091 | 0.0115 | 71.1 |
| iceye_iceye_6qe022 | real | baseline | 25 | 0 | 173 | 6.92 | 0.0000 | 0.0000 | 177.9 |
| iceye_iceye_6qe022 | real | rot_center_tbd | 25 | 0 | 72 | 2.88 | 0.0000 | 0.0000 | 203.6 |
| inj_iceye_iceye_6qe022 | synthetic | baseline | 24 | 181 | 19 | 0.75 | 0.0018 | 0.0214 | 51.7 |
| inj_iceye_iceye_6qe022 | synthetic | rot_center_tbd | 24 | 181 | 38 | 1.54 | 0.0002 | 0.0069 | 70.2 |
