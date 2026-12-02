# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vsd_noisy_qatar | real | baseline | 40 | 0 | 405 | 10.12 | 0.0000 | 0.0000 | 139.6 |
| vsd_noisy_qatar | real | spd_unet_causal | 40 | 0 | 4 | 0.10 | 0.0000 | 0.0000 | 221.4 |
| inj_vsd_noisy_qatar | synthetic | baseline | 24 | 181 | 17 | 0.71 | 0.0000 | 0.0157 | 54.0 |
| inj_vsd_noisy_qatar | synthetic | spd_unet_causal | 24 | 181 | 251 | 7.33 | 0.2304 | 0.3150 | 64.3 |
| vsd_noisy_australia | real | baseline | 40 | 0 | 385 | 9.62 | 0.0000 | 0.0000 | 142.4 |
| vsd_noisy_australia | real | spd_unet_causal | 40 | 0 | 2 | 0.05 | 0.0000 | 0.0000 | 195.4 |
| inj_vsd_noisy_australia | synthetic | baseline | 24 | 181 | 6 | 0.21 | 0.0028 | 0.0110 | 58.8 |
| inj_vsd_noisy_australia | synthetic | spd_unet_causal | 24 | 181 | 150 | 3.88 | 0.2356 | 0.3363 | 72.1 |
| vsd_noisy_rotterdam | real | baseline | 40 | 0 | 810 | 20.25 | 0.0000 | 0.0000 | 154.0 |
| vsd_noisy_rotterdam | real | spd_unet_causal | 40 | 0 | 14 | 0.35 | 0.0000 | 0.0000 | 197.3 |
| inj_vsd_noisy_rotterdam | synthetic | baseline | 24 | 181 | 18 | 0.71 | 0.0018 | 0.0297 | 62.2 |
| inj_vsd_noisy_rotterdam | synthetic | spd_unet_causal | 24 | 181 | 291 | 7.92 | 0.3190 | 0.4224 | 67.3 |
| iceye_iceye_6mc5kr | real | baseline | 25 | 0 | 1150 | 46.00 | 0.0000 | 0.0000 | 186.1 |
| iceye_iceye_6mc5kr | real | spd_unet_causal | 25 | 0 | 65 | 2.60 | 0.0000 | 0.0000 | 198.0 |
| inj_iceye_iceye_6mc5kr | synthetic | baseline | 24 | 181 | 6 | 0.25 | 0.0000 | 0.0028 | 58.9 |
| inj_iceye_iceye_6mc5kr | synthetic | spd_unet_causal | 24 | 181 | 186 | 5.17 | 0.1942 | 0.3019 | 61.5 |
| iceye_iceye_6qe022 | real | baseline | 25 | 0 | 173 | 6.92 | 0.0000 | 0.0000 | 198.5 |
| iceye_iceye_6qe022 | real | spd_unet_causal | 25 | 0 | 0 | 0.00 | 0.0000 | 0.0000 | 206.1 |
| inj_iceye_iceye_6qe022 | synthetic | baseline | 24 | 181 | 19 | 0.75 | 0.0018 | 0.0214 | 61.5 |
| inj_iceye_iceye_6qe022 | synthetic | spd_unet_causal | 24 | 181 | 304 | 9.21 | 0.2698 | 0.3997 | 67.1 |
