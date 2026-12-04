# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）

| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vsd_noisy_qatar | real | baseline | 40 | 0 | 405 | 10.12 | 0.0000 | 0.0000 | 154.2 |
| vsd_noisy_qatar | real | rot_soft_tbd | 40 | 0 | 30 | 0.75 | 0.0000 | 0.0000 | 486.1 |
| inj_vsd_noisy_qatar | synthetic | baseline | 24 | 181 | 17 | 0.71 | 0.0000 | 0.0157 | 61.3 |
| inj_vsd_noisy_qatar | synthetic | rot_soft_tbd | 24 | 181 | 240 | 5.08 | 0.5810 | 0.7476 | 77.9 |
| vsd_noisy_australia | real | baseline | 40 | 0 | 385 | 9.62 | 0.0000 | 0.0000 | 144.0 |
| vsd_noisy_australia | real | rot_soft_tbd | 40 | 0 | 167 | 4.17 | 0.0000 | 0.0000 | 234.6 |
| inj_vsd_noisy_australia | synthetic | baseline | 24 | 181 | 6 | 0.21 | 0.0028 | 0.0110 | 56.4 |
| inj_vsd_noisy_australia | synthetic | rot_soft_tbd | 24 | 181 | 227 | 5.00 | 0.4961 | 0.7024 | 82.8 |
| vsd_noisy_rotterdam | real | baseline | 40 | 0 | 810 | 20.25 | 0.0000 | 0.0000 | 135.5 |
| vsd_noisy_rotterdam | real | rot_soft_tbd | 40 | 0 | 78 | 1.95 | 0.0000 | 0.0000 | 293.9 |
| inj_vsd_noisy_rotterdam | synthetic | baseline | 24 | 181 | 18 | 0.71 | 0.0018 | 0.0297 | 51.5 |
| inj_vsd_noisy_rotterdam | synthetic | rot_soft_tbd | 24 | 181 | 227 | 4.62 | 0.5651 | 0.7548 | 89.1 |
| iceye_iceye_6mc5kr | real | baseline | 25 | 0 | 1150 | 46.00 | 0.0000 | 0.0000 | 170.9 |
| iceye_iceye_6mc5kr | real | rot_soft_tbd | 25 | 0 | 255 | 10.20 | 0.0000 | 0.0000 | 301.9 |
| inj_iceye_iceye_6mc5kr | synthetic | baseline | 24 | 181 | 6 | 0.25 | 0.0000 | 0.0028 | 47.5 |
| inj_iceye_iceye_6mc5kr | synthetic | rot_soft_tbd | 24 | 181 | 251 | 5.96 | 0.5071 | 0.6890 | 79.4 |
| iceye_iceye_6qe022 | real | baseline | 25 | 0 | 173 | 6.92 | 0.0000 | 0.0000 | 168.0 |
| iceye_iceye_6qe022 | real | rot_soft_tbd | 25 | 0 | 9 | 0.36 | 0.0000 | 0.0000 | 299.7 |
| inj_iceye_iceye_6qe022 | synthetic | baseline | 24 | 181 | 19 | 0.75 | 0.0018 | 0.0214 | 50.2 |
| inj_iceye_iceye_6qe022 | synthetic | rot_soft_tbd | 24 | 181 | 229 | 4.83 | 0.5290 | 0.7470 | 76.9 |
