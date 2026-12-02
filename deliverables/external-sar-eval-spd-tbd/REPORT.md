# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vsd_noisy_qatar | real | baseline | 40 | 0 | 405 | 10.12 | 0.0000 | 0.0000 | 136.6 |
| vsd_noisy_qatar | real | spd_unet_tbd | 40 | 0 | 11 | 0.28 | 0.0000 | 0.0000 | 400.3 |
| inj_vsd_noisy_qatar | synthetic | baseline | 24 | 181 | 17 | 0.71 | 0.0000 | 0.0157 | 50.0 |
| inj_vsd_noisy_qatar | synthetic | spd_unet_tbd | 24 | 181 | 347 | 11.00 | 0.2764 | 0.4016 | 90.8 |
| vsd_noisy_australia | real | baseline | 40 | 0 | 385 | 9.62 | 0.0000 | 0.0000 | 140.9 |
| vsd_noisy_australia | real | spd_unet_tbd | 40 | 0 | 6 | 0.15 | 0.0000 | 0.0000 | 257.7 |
| inj_vsd_noisy_australia | synthetic | baseline | 24 | 181 | 6 | 0.21 | 0.0028 | 0.0110 | 47.7 |
| inj_vsd_noisy_australia | synthetic | spd_unet_tbd | 24 | 181 | 225 | 6.83 | 0.2092 | 0.3476 | 84.2 |
| vsd_noisy_rotterdam | real | baseline | 40 | 0 | 810 | 20.25 | 0.0000 | 0.0000 | 140.8 |
| vsd_noisy_rotterdam | real | spd_unet_tbd | 40 | 0 | 26 | 0.65 | 0.0000 | 0.0000 | 257.3 |
| inj_vsd_noisy_rotterdam | synthetic | baseline | 24 | 181 | 18 | 0.71 | 0.0018 | 0.0297 | 54.1 |
| inj_vsd_noisy_rotterdam | synthetic | spd_unet_tbd | 24 | 181 | 384 | 11.79 | 0.3651 | 0.5281 | 93.7 |
| iceye_iceye_6mc5kr | real | baseline | 25 | 0 | 1150 | 46.00 | 0.0000 | 0.0000 | 188.9 |
| iceye_iceye_6mc5kr | real | spd_unet_tbd | 25 | 0 | 134 | 5.36 | 0.0000 | 0.0000 | 287.6 |
| inj_iceye_iceye_6mc5kr | synthetic | baseline | 24 | 181 | 6 | 0.25 | 0.0000 | 0.0028 | 57.3 |
| inj_iceye_iceye_6mc5kr | synthetic | spd_unet_tbd | 24 | 181 | 268 | 8.38 | 0.2139 | 0.3602 | 96.0 |
| iceye_iceye_6qe022 | real | baseline | 25 | 0 | 173 | 6.92 | 0.0000 | 0.0000 | 184.9 |
| iceye_iceye_6qe022 | real | spd_unet_tbd | 25 | 0 | 0 | 0.00 | 0.0000 | 0.0000 | 274.4 |
| inj_iceye_iceye_6qe022 | synthetic | baseline | 24 | 181 | 19 | 0.75 | 0.0018 | 0.0214 | 53.1 |
| inj_iceye_iceye_6qe022 | synthetic | spd_unet_tbd | 24 | 181 | 434 | 14.46 | 0.3360 | 0.4845 | 104.7 |
