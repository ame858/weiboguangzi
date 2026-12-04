# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vsd_noisy_qatar | real | baseline | 40 | 0 | 405 | 10.12 | 0.0000 | 0.0000 | 136.1 |
| vsd_noisy_qatar | real | rot_soft_tbd_tracked | 40 | 0 | 26 | 0.65 | 0.0000 | 0.0000 | 364.5 |
| inj_vsd_noisy_qatar | synthetic | baseline | 24 | 181 | 17 | 0.71 | 0.0000 | 0.0157 | 52.2 |
| inj_vsd_noisy_qatar | synthetic | rot_soft_tbd_tracked | 24 | 181 | 271 | 6.46 | 0.5324 | 0.6650 | 81.0 |
| vsd_noisy_australia | real | baseline | 40 | 0 | 385 | 9.62 | 0.0000 | 0.0000 | 138.0 |
| vsd_noisy_australia | real | rot_soft_tbd_tracked | 40 | 0 | 92 | 2.30 | 0.0000 | 0.0000 | 222.6 |
| inj_vsd_noisy_australia | synthetic | baseline | 24 | 181 | 6 | 0.21 | 0.0028 | 0.0110 | 54.4 |
| inj_vsd_noisy_australia | synthetic | rot_soft_tbd_tracked | 24 | 181 | 284 | 7.42 | 0.4275 | 0.6114 | 80.6 |
| vsd_noisy_rotterdam | real | baseline | 40 | 0 | 810 | 20.25 | 0.0000 | 0.0000 | 140.3 |
| vsd_noisy_rotterdam | real | rot_soft_tbd_tracked | 40 | 0 | 55 | 1.38 | 0.0000 | 0.0000 | 218.6 |
| inj_vsd_noisy_rotterdam | synthetic | baseline | 24 | 181 | 18 | 0.71 | 0.0018 | 0.0297 | 53.3 |
| inj_vsd_noisy_rotterdam | synthetic | rot_soft_tbd_tracked | 24 | 181 | 263 | 6.29 | 0.4662 | 0.6605 | 83.6 |
| iceye_iceye_6mc5kr | real | baseline | 25 | 0 | 1150 | 46.00 | 0.0000 | 0.0000 | 182.6 |
| iceye_iceye_6mc5kr | real | rot_soft_tbd_tracked | 25 | 0 | 484 | 19.36 | 0.0000 | 0.0000 | 243.4 |
| inj_iceye_iceye_6mc5kr | synthetic | baseline | 24 | 181 | 6 | 0.25 | 0.0000 | 0.0028 | 57.7 |
| inj_iceye_iceye_6mc5kr | synthetic | rot_soft_tbd_tracked | 24 | 181 | 264 | 6.71 | 0.4481 | 0.6200 | 82.0 |
| iceye_iceye_6qe022 | real | baseline | 25 | 0 | 173 | 6.92 | 0.0000 | 0.0000 | 182.8 |
| iceye_iceye_6qe022 | real | rot_soft_tbd_tracked | 25 | 0 | 24 | 0.96 | 0.0000 | 0.0000 | 229.5 |
| inj_iceye_iceye_6qe022 | synthetic | baseline | 24 | 181 | 19 | 0.75 | 0.0018 | 0.0214 | 51.3 |
| inj_iceye_iceye_6qe022 | synthetic | rot_soft_tbd_tracked | 24 | 181 | 251 | 5.79 | 0.4554 | 0.6587 | 80.5 |
