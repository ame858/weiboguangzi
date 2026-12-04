# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vsd_noisy_qatar | real | baseline | 40 | 0 | 405 | 10.12 | 0.0000 | 0.0000 | 91.3 |
| vsd_noisy_qatar | real | rot_hr_tbd | 40 | 0 | 64 | 1.60 | 0.0000 | 0.0000 | 391.8 |
| inj_vsd_noisy_qatar | synthetic | baseline | 24 | 181 | 17 | 0.71 | 0.0000 | 0.0157 | 34.4 |
| inj_vsd_noisy_qatar | synthetic | rot_hr_tbd | 24 | 181 | 229 | 5.04 | 0.4039 | 0.5987 | 110.9 |
| vsd_noisy_australia | real | baseline | 40 | 0 | 385 | 9.62 | 0.0000 | 0.0000 | 146.3 |
| vsd_noisy_australia | real | rot_hr_tbd | 40 | 0 | 31 | 0.78 | 0.0000 | 0.0000 | 353.3 |
| inj_vsd_noisy_australia | synthetic | baseline | 24 | 181 | 6 | 0.21 | 0.0028 | 0.0110 | 52.1 |
| inj_vsd_noisy_australia | synthetic | rot_hr_tbd | 24 | 181 | 132 | 2.17 | 0.3756 | 0.4958 | 112.9 |
| vsd_noisy_rotterdam | real | baseline | 40 | 0 | 810 | 20.25 | 0.0000 | 0.0000 | 139.7 |
| vsd_noisy_rotterdam | real | rot_hr_tbd | 40 | 0 | 38 | 0.95 | 0.0000 | 0.0000 | 349.7 |
| inj_vsd_noisy_rotterdam | synthetic | baseline | 24 | 181 | 18 | 0.71 | 0.0018 | 0.0297 | 54.1 |
| inj_vsd_noisy_rotterdam | synthetic | rot_hr_tbd | 24 | 181 | 252 | 6.17 | 0.4115 | 0.5946 | 113.5 |
| iceye_iceye_6mc5kr | real | baseline | 25 | 0 | 1150 | 46.00 | 0.0000 | 0.0000 | 178.6 |
| iceye_iceye_6mc5kr | real | rot_hr_tbd | 25 | 0 | 478 | 19.12 | 0.0000 | 0.0000 | 369.0 |
| inj_iceye_iceye_6mc5kr | synthetic | baseline | 24 | 181 | 6 | 0.25 | 0.0000 | 0.0028 | 53.5 |
| inj_iceye_iceye_6mc5kr | synthetic | rot_hr_tbd | 24 | 181 | 195 | 3.96 | 0.4312 | 0.6038 | 111.9 |
| iceye_iceye_6qe022 | real | baseline | 25 | 0 | 173 | 6.92 | 0.0000 | 0.0000 | 188.5 |
| iceye_iceye_6qe022 | real | rot_hr_tbd | 25 | 0 | 21 | 0.84 | 0.0000 | 0.0000 | 368.8 |
| inj_iceye_iceye_6qe022 | synthetic | baseline | 24 | 181 | 19 | 0.75 | 0.0018 | 0.0214 | 49.4 |
| inj_iceye_iceye_6qe022 | synthetic | rot_hr_tbd | 24 | 181 | 274 | 7.08 | 0.4156 | 0.5652 | 120.5 |
