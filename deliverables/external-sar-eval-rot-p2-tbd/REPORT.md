# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vsd_noisy_qatar | real | baseline | 40 | 0 | 405 | 10.12 | 0.0000 | 0.0000 | 132.9 |
| vsd_noisy_qatar | real | rot_center_p2_tbd | 40 | 0 | 4 | 0.10 | 0.0000 | 0.0000 | 338.0 |
| inj_vsd_noisy_qatar | synthetic | baseline | 24 | 181 | 17 | 0.71 | 0.0000 | 0.0157 | 56.6 |
| inj_vsd_noisy_qatar | synthetic | rot_center_p2_tbd | 24 | 181 | 201 | 5.12 | 0.2020 | 0.5924 | 75.1 |
| vsd_noisy_australia | real | baseline | 40 | 0 | 385 | 9.62 | 0.0000 | 0.0000 | 148.3 |
| vsd_noisy_australia | real | rot_center_p2_tbd | 40 | 0 | 55 | 1.38 | 0.0000 | 0.0000 | 198.1 |
| inj_vsd_noisy_australia | synthetic | baseline | 24 | 181 | 6 | 0.21 | 0.0028 | 0.0110 | 57.6 |
| inj_vsd_noisy_australia | synthetic | rot_center_p2_tbd | 24 | 181 | 203 | 5.12 | 0.2462 | 0.5193 | 73.7 |
| vsd_noisy_rotterdam | real | baseline | 40 | 0 | 810 | 20.25 | 0.0000 | 0.0000 | 153.2 |
| vsd_noisy_rotterdam | real | rot_center_p2_tbd | 40 | 0 | 15 | 0.38 | 0.0000 | 0.0000 | 194.2 |
| inj_vsd_noisy_rotterdam | synthetic | baseline | 24 | 181 | 18 | 0.71 | 0.0018 | 0.0297 | 56.7 |
| inj_vsd_noisy_rotterdam | synthetic | rot_center_p2_tbd | 24 | 181 | 185 | 4.62 | 0.1816 | 0.5705 | 70.9 |
| iceye_iceye_6mc5kr | real | baseline | 25 | 0 | 1150 | 46.00 | 0.0000 | 0.0000 | 191.5 |
| iceye_iceye_6mc5kr | real | rot_center_p2_tbd | 25 | 0 | 346 | 13.84 | 0.0000 | 0.0000 | 221.7 |
| inj_iceye_iceye_6mc5kr | synthetic | baseline | 24 | 181 | 6 | 0.25 | 0.0000 | 0.0028 | 47.2 |
| inj_iceye_iceye_6mc5kr | synthetic | rot_center_p2_tbd | 24 | 181 | 195 | 4.96 | 0.2002 | 0.5575 | 73.7 |
| iceye_iceye_6qe022 | real | baseline | 25 | 0 | 173 | 6.92 | 0.0000 | 0.0000 | 122.0 |
| iceye_iceye_6qe022 | real | rot_center_p2_tbd | 25 | 0 | 15 | 0.60 | 0.0000 | 0.0000 | 183.3 |
| inj_iceye_iceye_6qe022 | synthetic | baseline | 24 | 181 | 19 | 0.75 | 0.0018 | 0.0214 | 65.8 |
| inj_iceye_iceye_6qe022 | synthetic | rot_center_p2_tbd | 24 | 181 | 212 | 5.25 | 0.2617 | 0.6048 | 69.8 |
