# blur: our own photos vs ImageNet (synthetic degradations, frozen classifiers)

- imagenet_val30: 300 images, 300 scenes (results/02_blur_classical/synthetic/per_image.csv, results/02_blur_learned/synthetic/per_image.csv)
- own_photos: 100 images, 76 scenes (results/02_blur_own/synthetic/per_image.csv)

## resnet50

| Method | Dataset | photos (scenes) | clean top-1 % | degraded top-1 % [95% CI] | Δ vs none (pp) | rel. to clean % | top-1 on clean-correct % [95% CI] | lenient top-1 % |
|---|---|---|---|---|---|---|---|---|
| none | imagenet_val30 | 300 (300) | 67.3 | 49.2 [45.2, 53.7] | +0.0 | 73.0 | 67.5 [63.8, 71.4] | n/a |
| none | own_photos | 100 (76) | 63.0 | 40.1 [31.0, 49.0] | +0.0 | 63.6 | 60.0 [51.3, 67.8] | 49.6 |
| unsharp | imagenet_val30 | 300 (300) | 67.3 | 45.6 [41.8, 49.8] | -3.6 | 67.7 | 62.5 [58.6, 66.4] | n/a |
| unsharp | own_photos | 100 (76) | 63.0 | 39.0 [29.7, 48.0] | -1.1 | 61.9 | 58.0 [49.1, 66.5] | 47.8 |
| wiener_unmodified | imagenet_val30 | 300 (300) | 67.3 | 56.3 [52.1, 61.0] | +7.1 | 83.6 | 78.6 [75.2, 81.7] | n/a |
| wiener_unmodified | own_photos | 100 (76) | 63.0 | 44.1 [34.2, 54.0] | +4.0 | 70.0 | 65.7 [55.6, 74.7] | 53.4 |
| rl_unmodified | imagenet_val30 | 300 (300) | 67.3 | 54.1 [50.1, 58.5] | +4.9 | 80.4 | 74.7 [71.2, 78.0] | n/a |
| rl_unmodified | own_photos | 100 (76) | 63.0 | 43.1 [33.0, 53.1] | +3.0 | 68.4 | 65.9 [56.0, 74.9] | 53.0 |
| wiener_adapted | imagenet_val30 | 300 (300) | 67.3 | 53.5 [49.4, 58.2] | +4.4 | 79.5 | 74.4 [70.8, 78.1] | n/a |
| wiener_adapted | own_photos | 100 (76) | 63.0 | 41.0 [31.4, 50.5] | +0.9 | 65.1 | 61.6 [52.5, 70.7] | 50.5 |
| rl_adapted | imagenet_val30 | 300 (300) | 67.3 | 52.4 [48.4, 56.8] | +3.2 | 77.8 | 72.2 [68.6, 75.7] | n/a |
| rl_adapted | own_photos | 100 (76) | 63.0 | 42.0 [32.1, 51.6] | +1.9 | 66.7 | 63.5 [53.9, 72.4] | 52.3 |
| nafnet_released | imagenet_val30 | 300 (300) | 67.3 | 59.1 [54.8, 63.8] | +9.9 | 87.7 | 82.0 [78.9, 85.3] | n/a |
| nafnet_released | own_photos | 100 (76) | 63.0 | 50.3 [39.7, 60.3] | +10.2 | 79.8 | 76.5 [69.3, 83.2] | 61.9 |
| nafnet_finetuned_cv | own_photos | 100 (76) | 63.0 | 55.6 [44.6, 65.8] | +15.5 | 88.3 | 84.7 [78.8, 89.8] | 68.1 |
| wiener_full_entropy | own_photos | 100 (76) | 63.0 | 40.9 [31.8, 50.0] | +0.8 | 64.9 | 61.3 [52.1, 70.1] | 50.5 |
| wiener_oracle_psf_entropy | own_photos | 100 (76) | 63.0 | 42.7 [32.3, 53.1] | +2.6 | 67.7 | 63.5 [52.5, 73.8] | 51.8 |
| wiener_psnr_select | own_photos | 100 (76) | 63.0 | 44.9 [34.9, 54.9] | +4.8 | 71.3 | 67.4 [57.4, 76.4] | 54.4 |
| wiener_roi_fixed | own_photos | 100 (76) | 63.0 | 39.5 [30.8, 48.4] | -0.6 | 62.6 | 59.3 [50.6, 67.5] | 48.5 |

## vit_b_16

| Method | Dataset | photos (scenes) | clean top-1 % | degraded top-1 % [95% CI] | Δ vs none (pp) | rel. to clean % | top-1 on clean-correct % [95% CI] | lenient top-1 % |
|---|---|---|---|---|---|---|---|---|
| none | imagenet_val30 | 300 (300) | 69.7 | 52.8 [48.5, 57.4] | +0.0 | 75.8 | 71.2 [67.2, 75.1] | n/a |
| none | own_photos | 100 (76) | 58.0 | 40.8 [32.0, 49.5] | +0.0 | 70.4 | 63.5 [54.2, 71.4] | 51.2 |
| unsharp | imagenet_val30 | 300 (300) | 69.7 | 53.1 [48.8, 57.5] | +0.3 | 76.3 | 71.9 [67.9, 75.6] | n/a |
| unsharp | own_photos | 100 (76) | 58.0 | 41.5 [32.7, 50.0] | +0.7 | 71.6 | 65.8 [57.2, 73.0] | 51.9 |
| wiener_unmodified | imagenet_val30 | 300 (300) | 69.7 | 59.5 [54.9, 64.1] | +6.6 | 85.3 | 81.9 [78.3, 85.1] | n/a |
| wiener_unmodified | own_photos | 100 (76) | 58.0 | 47.1 [37.6, 56.5] | +6.3 | 81.2 | 74.5 [66.4, 81.7] | 57.5 |
| rl_unmodified | imagenet_val30 | 300 (300) | 69.7 | 58.0 [53.5, 62.6] | +5.2 | 83.3 | 79.3 [75.8, 82.7] | n/a |
| rl_unmodified | own_photos | 100 (76) | 58.0 | 45.2 [36.0, 54.8] | +4.4 | 77.9 | 71.9 [63.3, 79.3] | 55.8 |
| wiener_adapted | imagenet_val30 | 300 (300) | 69.7 | 58.4 [54.0, 63.1] | +5.6 | 83.8 | 80.0 [76.6, 83.3] | n/a |
| wiener_adapted | own_photos | 100 (76) | 58.0 | 46.7 [37.5, 55.8] | +5.9 | 80.6 | 73.8 [66.5, 80.6] | 56.6 |
| rl_adapted | imagenet_val30 | 300 (300) | 69.7 | 57.1 [52.6, 61.6] | +4.2 | 81.9 | 77.9 [74.3, 81.3] | n/a |
| rl_adapted | own_photos | 100 (76) | 58.0 | 44.6 [35.3, 54.1] | +3.8 | 77.0 | 71.2 [62.6, 78.7] | 55.5 |
| nafnet_released | imagenet_val30 | 300 (300) | 69.7 | 62.1 [57.3, 66.8] | +9.3 | 89.1 | 85.3 [82.2, 88.1] | n/a |
| nafnet_released | own_photos | 100 (76) | 58.0 | 46.6 [36.6, 56.3] | +5.8 | 80.4 | 77.0 [68.9, 83.7] | 59.5 |
| nafnet_finetuned_cv | own_photos | 100 (76) | 58.0 | 50.4 [40.2, 60.3] | +9.5 | 86.8 | 83.9 [77.4, 89.1] | 63.7 |
| wiener_full_entropy | own_photos | 100 (76) | 58.0 | 46.6 [37.5, 55.5] | +5.8 | 80.4 | 73.2 [65.9, 79.7] | 56.7 |
| wiener_oracle_psf_entropy | own_photos | 100 (76) | 58.0 | 47.5 [37.8, 57.4] | +6.7 | 81.9 | 74.7 [66.4, 82.5] | 56.8 |
| wiener_psnr_select | own_photos | 100 (76) | 58.0 | 47.5 [38.2, 57.3] | +6.7 | 82.0 | 75.5 [67.7, 82.6] | 58.2 |
| wiener_roi_fixed | own_photos | 100 (76) | 58.0 | 45.5 [36.6, 54.3] | +4.6 | 78.4 | 71.8 [64.8, 78.0] | 55.2 |


## Paired differences (A − B, same image / condition / classifier; degraded conditions)

| A | B | Dataset | Classifier | pairs | Δ top-1 pp [95% CI] | A better / B better |
|---|---|---|---|---|---|---|
| unsharp | none | imagenet_val30 | resnet50 | 3300 | -3.6 [-4.8, -2.4] | 80 / 199 |
| wiener_unmodified | none | imagenet_val30 | resnet50 | 3300 | +7.1 [+5.5, +9.0] | 387 / 152 |
| rl_unmodified | none | imagenet_val30 | resnet50 | 3300 | +4.9 [+3.4, +6.5] | 301 / 138 |
| wiener_adapted | wiener_unmodified | imagenet_val30 | resnet50 | 3300 | -2.8 [-4.1, -1.4] | 105 / 196 |
| rl_adapted | rl_unmodified | imagenet_val30 | resnet50 | 3300 | -1.7 [-2.7, -0.8] | 75 / 132 |
| nafnet_released | none | imagenet_val30 | resnet50 | 3300 | +9.9 [+7.4, +12.4] | 496 / 170 |
| unsharp | none | imagenet_val30 | vit_b_16 | 3300 | +0.3 [-0.7, +1.4] | 98 / 88 |
| wiener_unmodified | none | imagenet_val30 | vit_b_16 | 3300 | +6.6 [+4.8, +8.5] | 347 / 128 |
| rl_unmodified | none | imagenet_val30 | vit_b_16 | 3300 | +5.2 [+3.6, +6.9] | 297 / 126 |
| wiener_adapted | wiener_unmodified | imagenet_val30 | vit_b_16 | 3300 | -1.1 [-2.2, +0.3] | 121 / 156 |
| rl_adapted | rl_unmodified | imagenet_val30 | vit_b_16 | 3300 | -0.9 [-1.8, -0.1] | 76 / 107 |
| nafnet_released | none | imagenet_val30 | vit_b_16 | 3300 | +9.3 [+6.9, +11.6] | 447 / 141 |
| unsharp | none | own_photos | resnet50 | 1100 | -1.1 [-3.0, +0.7] | 32 / 44 |
| wiener_unmodified | none | own_photos | resnet50 | 1100 | +4.0 [+1.1, +6.9] | 107 / 63 |
| rl_unmodified | none | own_photos | resnet50 | 1100 | +3.0 [+0.3, +5.5] | 89 / 56 |
| wiener_adapted | wiener_unmodified | own_photos | resnet50 | 1100 | -3.1 [-5.2, -1.1] | 41 / 75 |
| rl_adapted | rl_unmodified | own_photos | resnet50 | 1100 | -1.1 [-2.7, +0.5] | 31 / 43 |
| wiener_adapted | wiener_psnr_select | own_photos | resnet50 | 1100 | -3.9 [-6.1, -1.7] | 29 / 72 |
| wiener_roi_fixed | wiener_unmodified | own_photos | resnet50 | 1100 | -4.6 [-7.3, -1.9] | 53 / 104 |
| wiener_adapted | wiener_full_entropy | own_photos | resnet50 | 1100 | +0.1 [-1.2, +1.4] | 28 / 27 |
| nafnet_released | none | own_photos | resnet50 | 1100 | +10.2 [+6.3, +13.9] | 159 / 47 |
| nafnet_finetuned_cv | nafnet_released | own_photos | resnet50 | 1100 | +5.4 [+2.9, +7.8] | 88 / 29 |
| nafnet_finetuned_cv | none | own_photos | resnet50 | 1100 | +15.5 [+10.8, +20.4] | 212 / 41 |
| unsharp | none | own_photos | vit_b_16 | 1100 | +0.7 [-0.8, +2.3] | 34 / 26 |
| wiener_unmodified | none | own_photos | vit_b_16 | 1100 | +6.3 [+3.2, +9.5] | 114 / 45 |
| rl_unmodified | none | own_photos | vit_b_16 | 1100 | +4.4 [+2.1, +6.8] | 85 / 37 |
| wiener_adapted | wiener_unmodified | own_photos | vit_b_16 | 1100 | -0.4 [-2.4, +1.8] | 53 / 57 |
| rl_adapted | rl_unmodified | own_photos | vit_b_16 | 1100 | -0.5 [-2.1, +1.0] | 27 / 33 |
| wiener_adapted | wiener_psnr_select | own_photos | vit_b_16 | 1100 | -0.8 [-2.7, +1.3] | 43 / 52 |
| wiener_roi_fixed | wiener_unmodified | own_photos | vit_b_16 | 1100 | -1.6 [-3.8, +0.9] | 68 / 86 |
| wiener_adapted | wiener_full_entropy | own_photos | vit_b_16 | 1100 | +0.1 [-1.2, +1.3] | 29 / 28 |
| nafnet_released | none | own_photos | vit_b_16 | 1100 | +5.8 [+1.6, +10.0] | 126 / 62 |
| nafnet_finetuned_cv | nafnet_released | own_photos | vit_b_16 | 1100 | +3.7 [+1.4, +6.2] | 72 / 31 |
| nafnet_finetuned_cv | none | own_photos | vit_b_16 | 1100 | +9.5 [+4.9, +14.2] | 160 / 55 |
