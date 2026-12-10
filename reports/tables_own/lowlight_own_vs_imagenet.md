# lowlight: our own photos vs ImageNet (synthetic degradations, frozen classifiers)

- imagenet_val30: 300 images, 300 scenes (results/03_lowlight_classical/synthetic/per_image.csv, results/03_lowlight_learned/synthetic/per_image.csv)
- own_photos: 100 images, 76 scenes (results/03_lowlight_own/synthetic/per_image.csv)

## resnet50

| Method | Dataset | photos (scenes) | clean top-1 % | degraded top-1 % [95% CI] | Δ vs none (pp) | rel. to clean % | top-1 on clean-correct % [95% CI] | lenient top-1 % |
|---|---|---|---|---|---|---|---|---|
| none | imagenet_val30 | 300 (300) | 67.3 | 47.8 [44.1, 51.6] | +0.0 | 71.0 | 64.7 [61.9, 67.7] | n/a |
| none | own_photos | 100 (76) | 63.0 | 39.8 [31.8, 47.5] | +0.0 | 63.2 | 58.7 [52.3, 64.4] | 48.0 |
| histeq | imagenet_val30 | 300 (300) | 67.3 | 42.8 [39.5, 46.4] | -5.0 | 63.6 | 57.5 [54.0, 60.8] | n/a |
| histeq | own_photos | 100 (76) | 63.0 | 33.0 [26.4, 39.6] | -6.8 | 52.4 | 48.3 [40.6, 55.5] | 41.4 |
| gamma | imagenet_val30 | 300 (300) | 67.3 | 48.8 [45.1, 52.7] | +1.0 | 72.5 | 65.3 [62.5, 68.3] | n/a |
| gamma | own_photos | 100 (76) | 63.0 | 41.6 [33.8, 49.1] | +1.8 | 66.0 | 60.0 [53.9, 65.6] | 49.2 |
| msrcr_unmodified | imagenet_val30 | 300 (300) | 67.3 | 43.2 [39.6, 46.7] | -4.6 | 64.2 | 58.9 [55.7, 62.3] | n/a |
| msrcr_unmodified | own_photos | 100 (76) | 63.0 | 36.2 [28.6, 43.8] | -3.6 | 57.5 | 52.1 [44.5, 59.0] | 44.6 |
| msrcr_adapted | imagenet_val30 | 300 (300) | 67.3 | 44.5 [40.9, 48.2] | -3.3 | 66.1 | 61.3 [58.0, 64.7] | n/a |
| msrcr_adapted | own_photos | 100 (76) | 63.0 | 40.6 [32.1, 48.6] | +0.8 | 64.4 | 59.7 [52.9, 65.7] | 49.0 |
| zerodce_released | imagenet_val30 | 300 (300) | 67.3 | 46.4 [42.9, 50.3] | -1.4 | 68.9 | 63.4 [60.3, 66.4] | n/a |
| zerodce_released | own_photos | 100 (76) | 63.0 | 39.8 [32.1, 47.2] | +0.0 | 63.2 | 57.1 [50.5, 63.2] | 46.6 |
| zerodce_finetuned_cv | own_photos | 100 (76) | 63.0 | 36.2 [28.3, 43.4] | -3.6 | 57.5 | 51.7 [43.9, 59.2] | 43.4 |
| msrcr_adapted_enhance_first | own_photos | 100 (76) | 63.0 | 35.8 [28.5, 43.1] | -4.0 | 56.8 | 52.4 [45.1, 59.3] | 43.8 |
| msrcr_adapted_fixed_sigma | own_photos | 100 (76) | 63.0 | 39.0 [30.5, 46.5] | -0.8 | 61.9 | 58.7 [52.1, 64.7] | 49.4 |
| msrcr_adapted_no_denoise | own_photos | 100 (76) | 63.0 | 35.4 [27.7, 42.9] | -4.4 | 56.2 | 51.4 [44.0, 58.3] | 42.4 |
| msrcr_fixed_map_denoise | own_photos | 100 (76) | 63.0 | 39.6 [31.3, 48.0] | -0.2 | 62.9 | 58.1 [50.5, 64.9] | 48.4 |

## vit_b_16

| Method | Dataset | photos (scenes) | clean top-1 % | degraded top-1 % [95% CI] | Δ vs none (pp) | rel. to clean % | top-1 on clean-correct % [95% CI] | lenient top-1 % |
|---|---|---|---|---|---|---|---|---|
| none | imagenet_val30 | 300 (300) | 69.7 | 24.1 [22.1, 26.1] | +0.0 | 34.5 | 32.6 [30.9, 34.2] | n/a |
| none | own_photos | 100 (76) | 58.0 | 17.4 [13.3, 21.7] | +0.0 | 30.0 | 28.6 [25.2, 31.8] | 22.2 |
| histeq | imagenet_val30 | 300 (300) | 69.7 | 45.3 [41.5, 49.2] | +21.2 | 65.0 | 60.7 [57.0, 64.1] | n/a |
| histeq | own_photos | 100 (76) | 58.0 | 33.6 [26.2, 40.4] | +16.2 | 57.9 | 52.8 [46.0, 59.3] | 44.6 |
| gamma | imagenet_val30 | 300 (300) | 69.7 | 41.2 [38.0, 44.5] | +17.1 | 59.1 | 56.9 [54.8, 58.9] | n/a |
| gamma | own_photos | 100 (76) | 58.0 | 32.8 [26.1, 39.8] | +15.4 | 56.6 | 53.1 [48.3, 57.5] | 39.4 |
| msrcr_unmodified | imagenet_val30 | 300 (300) | 69.7 | 46.9 [43.0, 50.9] | +22.9 | 67.4 | 63.3 [59.9, 66.9] | n/a |
| msrcr_unmodified | own_photos | 100 (76) | 58.0 | 36.4 [28.2, 44.6] | +19.0 | 62.8 | 57.6 [50.2, 63.9] | 46.2 |
| msrcr_adapted | imagenet_val30 | 300 (300) | 69.7 | 49.0 [44.9, 53.2] | +24.9 | 70.3 | 66.3 [62.5, 70.0] | n/a |
| msrcr_adapted | own_photos | 100 (76) | 58.0 | 41.2 [32.6, 49.2] | +23.8 | 71.0 | 62.8 [56.4, 68.7] | 52.0 |
| zerodce_released | imagenet_val30 | 300 (300) | 69.7 | 49.0 [45.1, 53.1] | +24.9 | 70.3 | 66.9 [63.5, 70.0] | n/a |
| zerodce_released | own_photos | 100 (76) | 58.0 | 41.2 [32.7, 49.6] | +23.8 | 71.0 | 65.5 [58.5, 71.5] | 49.4 |
| zerodce_finetuned_cv | own_photos | 100 (76) | 58.0 | 34.0 [25.2, 42.7] | +16.6 | 58.6 | 54.1 [45.2, 62.4] | 42.6 |
| msrcr_adapted_enhance_first | own_photos | 100 (76) | 58.0 | 40.0 [31.9, 47.7] | +22.6 | 69.0 | 61.4 [55.2, 67.0] | 49.8 |
| msrcr_adapted_fixed_sigma | own_photos | 100 (76) | 58.0 | 37.2 [29.6, 44.9] | +19.8 | 64.1 | 56.9 [49.7, 63.4] | 48.8 |
| msrcr_adapted_no_denoise | own_photos | 100 (76) | 58.0 | 38.6 [30.8, 46.4] | +21.2 | 66.6 | 59.7 [53.5, 65.2] | 46.6 |
| msrcr_fixed_map_denoise | own_photos | 100 (76) | 58.0 | 37.0 [29.1, 44.7] | +19.6 | 63.8 | 57.9 [50.6, 64.3] | 49.4 |


## Paired differences (A − B, same image / condition / classifier; degraded conditions)

| A | B | Dataset | Classifier | pairs | Δ top-1 pp [95% CI] | A better / B better |
|---|---|---|---|---|---|---|
| histeq | none | imagenet_val30 | resnet50 | 1500 | -5.0 [-7.4, -2.5] | 74 / 149 |
| gamma | none | imagenet_val30 | resnet50 | 1500 | +1.0 [-0.5, +2.5] | 58 / 43 |
| msrcr_unmodified | none | imagenet_val30 | resnet50 | 1500 | -4.6 [-6.9, -2.5] | 66 / 135 |
| msrcr_adapted | none | imagenet_val30 | resnet50 | 1500 | -3.3 [-5.5, -0.8] | 94 / 143 |
| msrcr_adapted | msrcr_unmodified | imagenet_val30 | resnet50 | 1500 | +1.3 [-0.5, +3.1] | 91 / 71 |
| zerodce_released | none | imagenet_val30 | resnet50 | 1500 | -1.4 [-3.1, +0.2] | 55 / 76 |
| histeq | none | imagenet_val30 | vit_b_16 | 1500 | +21.2 [+18.5, +24.0] | 358 / 40 |
| gamma | none | imagenet_val30 | vit_b_16 | 1500 | +17.1 [+15.5, +18.9] | 277 / 20 |
| msrcr_unmodified | none | imagenet_val30 | vit_b_16 | 1500 | +22.9 [+20.0, +25.8] | 390 / 47 |
| msrcr_adapted | none | imagenet_val30 | vit_b_16 | 1500 | +24.9 [+22.0, +27.9] | 419 / 45 |
| msrcr_adapted | msrcr_unmodified | imagenet_val30 | vit_b_16 | 1500 | +2.1 [+0.2, +3.9] | 107 / 76 |
| zerodce_released | none | imagenet_val30 | vit_b_16 | 1500 | +24.9 [+22.4, +27.5] | 407 / 33 |
| histeq | none | own_photos | resnet50 | 500 | -6.8 [-12.9, -1.2] | 24 / 58 |
| gamma | none | own_photos | resnet50 | 500 | +1.8 [-0.9, +4.6] | 24 / 15 |
| msrcr_unmodified | none | own_photos | resnet50 | 500 | -3.6 [-8.3, +0.6] | 25 / 43 |
| msrcr_adapted | none | own_photos | resnet50 | 500 | +0.8 [-3.3, +4.7] | 33 / 29 |
| msrcr_adapted | msrcr_unmodified | own_photos | resnet50 | 500 | +4.4 [+1.0, +7.9] | 43 / 21 |
| msrcr_adapted | msrcr_adapted_no_denoise | own_photos | resnet50 | 500 | +5.2 [+1.6, +8.8] | 44 / 18 |
| msrcr_adapted | msrcr_adapted_fixed_sigma | own_photos | resnet50 | 500 | +1.6 [-1.9, +5.3] | 35 / 27 |
| msrcr_adapted | msrcr_adapted_enhance_first | own_photos | resnet50 | 500 | +4.8 [+1.0, +8.5] | 42 / 18 |
| msrcr_adapted | msrcr_fixed_map_denoise | own_photos | resnet50 | 500 | +1.0 [-1.6, +3.5] | 16 / 11 |
| zerodce_released | none | own_photos | resnet50 | 500 | +0.0 [-3.2, +2.9] | 19 / 19 |
| zerodce_finetuned_cv | zerodce_released | own_photos | resnet50 | 500 | -3.6 [-6.9, -0.6] | 21 / 39 |
| histeq | none | own_photos | vit_b_16 | 500 | +16.2 [+11.3, +20.9] | 92 / 11 |
| gamma | none | own_photos | vit_b_16 | 500 | +15.4 [+12.2, +18.7] | 80 / 3 |
| msrcr_unmodified | none | own_photos | vit_b_16 | 500 | +19.0 [+13.9, +24.2] | 105 / 10 |
| msrcr_adapted | none | own_photos | vit_b_16 | 500 | +23.8 [+18.3, +29.2] | 128 / 9 |
| msrcr_adapted | msrcr_unmodified | own_photos | vit_b_16 | 500 | +4.8 [+2.0, +7.8] | 42 / 18 |
| msrcr_adapted | msrcr_adapted_no_denoise | own_photos | vit_b_16 | 500 | +2.6 [-0.8, +5.7] | 38 / 25 |
| msrcr_adapted | msrcr_adapted_fixed_sigma | own_photos | vit_b_16 | 500 | +4.0 [+0.5, +7.5] | 38 / 18 |
| msrcr_adapted | msrcr_adapted_enhance_first | own_photos | vit_b_16 | 500 | +1.2 [-2.0, +4.3] | 32 / 26 |
| msrcr_adapted | msrcr_fixed_map_denoise | own_photos | vit_b_16 | 500 | +4.2 [+2.2, +6.4] | 24 / 3 |
| zerodce_released | none | own_photos | vit_b_16 | 500 | +23.8 [+18.7, +29.1] | 125 / 6 |
| zerodce_finetuned_cv | zerodce_released | own_photos | vit_b_16 | 500 | -7.2 [-11.3, -3.6] | 15 / 51 |
