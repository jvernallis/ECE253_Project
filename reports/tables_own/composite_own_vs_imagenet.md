# composite: our own photos vs ImageNet (synthetic degradations, frozen classifiers)

- imagenet_val30: 30 images, 30 scenes (results/04_composite_mpc1/synthetic/per_image.csv)
- own_photos: 100 images, 76 scenes (results/04_composite_own/synthetic/per_image.csv)

## resnet50

| Method | Dataset | photos (scenes) | clean top-1 % | degraded top-1 % [95% CI] | Δ vs none (pp) | rel. to clean % | top-1 on clean-correct % [95% CI] | lenient top-1 % |
|---|---|---|---|---|---|---|---|---|
| none | imagenet_val30 | 30 (30) | 80.0 | 25.6 [15.6, 35.6] | +0.0 | 31.9 | 31.9 [22.2, 43.1] | n/a |
| none | own_photos | 100 (76) | 63.0 | 20.3 [14.0, 26.5] | +0.0 | 32.3 | 28.6 [20.2, 36.5] | 23.7 |
| conv_A_enhance_then_deblur | imagenet_val30 | 30 (30) | 80.0 | 24.4 [14.4, 34.4] | -1.1 | 30.6 | 30.6 [19.4, 41.7] | n/a |
| conv_A_enhance_then_deblur | own_photos | 100 (76) | 63.0 | 14.0 [9.6, 18.6] | -6.3 | 22.2 | 20.1 [14.3, 26.3] | 18.7 |
| conv_B_deblur_then_enhance | imagenet_val30 | 30 (30) | 80.0 | 20.0 [12.2, 28.9] | -5.6 | 25.0 | 25.0 [15.3, 34.7] | n/a |
| conv_B_deblur_then_enhance | own_photos | 100 (76) | 63.0 | 12.3 [8.7, 16.5] | -8.0 | 19.6 | 16.9 [12.0, 22.6] | 16.3 |
| conv_A_gated | imagenet_val30 | 30 (30) | 80.0 | 30.0 [20.0, 40.0] | +4.4 | 37.5 | 37.5 [26.4, 48.6] | n/a |
| conv_A_gated | own_photos | 100 (76) | 63.0 | 20.0 [14.0, 25.9] | -0.3 | 31.7 | 29.6 [22.7, 36.6] | 25.7 |
| conv_B_gated | imagenet_val30 | 30 (30) | 80.0 | 30.0 [20.0, 40.0] | +4.4 | 37.5 | 37.5 [26.4, 48.6] | n/a |
| conv_B_gated | own_photos | 100 (76) | 63.0 | 20.3 [14.5, 26.2] | +0.0 | 32.3 | 30.2 [23.5, 36.9] | 26.0 |
| learned_A_zerodce_then_nafnet | imagenet_val30 | 30 (30) | 80.0 | 0.0 [0.0, 0.0] | -25.6 | 0.0 | 0.0 [0.0, 0.0] | n/a |
| learned_A_zerodce_then_nafnet | own_photos | 100 (76) | 63.0 | 0.0 [0.0, 0.0] | -20.3 | 0.0 | 0.0 [0.0, 0.0] | 0.0 |
| learned_B_nafnet_then_zerodce | imagenet_val30 | 30 (30) | 80.0 | 5.6 [1.1, 11.1] | -20.0 | 6.9 | 6.9 [2.7, 12.5] | n/a |
| learned_B_nafnet_then_zerodce | own_photos | 100 (76) | 63.0 | 4.0 [1.4, 7.1] | -16.3 | 6.3 | 5.8 [1.8, 10.1] | 5.7 |
| enhance_only_conv | imagenet_val30 | 30 (30) | 80.0 | 30.0 [20.0, 40.0] | +4.4 | 37.5 | 37.5 [26.4, 48.6] | n/a |
| enhance_only_conv | own_photos | 100 (76) | 63.0 | 20.7 [15.1, 26.5] | +0.3 | 32.8 | 30.2 [23.4, 37.0] | 26.7 |

## vit_b_16

| Method | Dataset | photos (scenes) | clean top-1 % | degraded top-1 % [95% CI] | Δ vs none (pp) | rel. to clean % | top-1 on clean-correct % [95% CI] | lenient top-1 % |
|---|---|---|---|---|---|---|---|---|
| none | imagenet_val30 | 30 (30) | 70.0 | 7.8 [3.3, 13.3] | +0.0 | 11.1 | 9.5 [3.2, 15.9] | n/a |
| none | own_photos | 100 (76) | 58.0 | 3.3 [1.0, 5.9] | +0.0 | 5.7 | 5.7 [2.0, 9.3] | 6.0 |
| conv_A_enhance_then_deblur | imagenet_val30 | 30 (30) | 70.0 | 34.4 [22.2, 47.8] | +26.7 | 49.2 | 47.6 [33.3, 63.5] | n/a |
| conv_A_enhance_then_deblur | own_photos | 100 (76) | 58.0 | 22.3 [15.9, 28.7] | +19.0 | 38.5 | 35.1 [26.7, 43.2] | 28.3 |
| conv_B_deblur_then_enhance | imagenet_val30 | 30 (30) | 70.0 | 34.4 [22.2, 47.8] | +26.7 | 49.2 | 47.6 [31.7, 63.5] | n/a |
| conv_B_deblur_then_enhance | own_photos | 100 (76) | 58.0 | 18.0 [12.7, 23.2] | +14.7 | 31.0 | 25.3 [18.8, 31.8] | 24.7 |
| conv_A_gated | imagenet_val30 | 30 (30) | 70.0 | 40.0 [27.8, 53.3] | +32.2 | 57.1 | 52.4 [38.1, 66.7] | n/a |
| conv_A_gated | own_photos | 100 (76) | 58.0 | 22.3 [16.0, 28.7] | +19.0 | 38.5 | 33.9 [26.2, 40.9] | 30.7 |
| conv_B_gated | imagenet_val30 | 30 (30) | 70.0 | 41.1 [28.9, 53.3] | +33.3 | 58.7 | 52.4 [38.1, 66.7] | n/a |
| conv_B_gated | own_photos | 100 (76) | 58.0 | 23.0 [16.7, 29.6] | +19.7 | 39.7 | 35.1 [27.3, 42.5] | 31.0 |
| learned_A_zerodce_then_nafnet | imagenet_val30 | 30 (30) | 70.0 | 0.0 [0.0, 0.0] | -7.8 | 0.0 | 0.0 [0.0, 0.0] | n/a |
| learned_A_zerodce_then_nafnet | own_photos | 100 (76) | 58.0 | 0.0 [0.0, 0.0] | -3.3 | 0.0 | 0.0 [0.0, 0.0] | 0.0 |
| learned_B_nafnet_then_zerodce | imagenet_val30 | 30 (30) | 70.0 | 6.7 [2.2, 12.2] | -1.1 | 9.5 | 7.9 [1.6, 14.3] | n/a |
| learned_B_nafnet_then_zerodce | own_photos | 100 (76) | 58.0 | 4.0 [1.3, 7.1] | +0.7 | 6.9 | 6.9 [2.5, 11.3] | 6.0 |
| enhance_only_conv | imagenet_val30 | 30 (30) | 70.0 | 40.0 [26.7, 53.3] | +32.2 | 57.1 | 50.8 [34.9, 66.7] | n/a |
| enhance_only_conv | own_photos | 100 (76) | 58.0 | 23.3 [16.8, 29.9] | +20.0 | 40.2 | 35.1 [27.3, 42.5] | 31.3 |


## Paired differences (A − B, same image / condition / classifier; degraded conditions)

| A | B | Dataset | Classifier | pairs | Δ top-1 pp [95% CI] | A better / B better |
|---|---|---|---|---|---|---|
| conv_A_enhance_then_deblur | none | imagenet_val30 | resnet50 | 90 | -1.1 [-8.9, +5.6] | 5 / 6 |
| conv_A_enhance_then_deblur | conv_B_deblur_then_enhance | imagenet_val30 | resnet50 | 90 | +4.4 [-2.2, +11.1] | 7 / 3 |
| conv_A_gated | conv_A_enhance_then_deblur | imagenet_val30 | resnet50 | 90 | +5.6 [+1.1, +10.0] | 5 / 0 |
| conv_B_gated | conv_B_deblur_then_enhance | imagenet_val30 | resnet50 | 90 | +10.0 [+3.3, +16.7] | 10 / 1 |
| enhance_only_conv | conv_A_enhance_then_deblur | imagenet_val30 | resnet50 | 90 | +5.6 [+1.1, +10.0] | 5 / 0 |
| learned_A_zerodce_then_nafnet | learned_B_nafnet_then_zerodce | imagenet_val30 | resnet50 | 90 | -5.6 [-11.1, -1.1] | 0 / 5 |
| conv_A_enhance_then_deblur | none | imagenet_val30 | vit_b_16 | 90 | +26.7 [+15.6, +37.8] | 25 / 1 |
| conv_A_enhance_then_deblur | conv_B_deblur_then_enhance | imagenet_val30 | vit_b_16 | 90 | +0.0 [-6.7, +6.7] | 5 / 5 |
| conv_A_gated | conv_A_enhance_then_deblur | imagenet_val30 | vit_b_16 | 90 | +5.6 [-1.1, +13.3] | 8 / 3 |
| conv_B_gated | conv_B_deblur_then_enhance | imagenet_val30 | vit_b_16 | 90 | +6.7 [+1.1, +12.2] | 7 / 1 |
| enhance_only_conv | conv_A_enhance_then_deblur | imagenet_val30 | vit_b_16 | 90 | +5.6 [-2.2, +13.3] | 9 / 4 |
| learned_A_zerodce_then_nafnet | learned_B_nafnet_then_zerodce | imagenet_val30 | vit_b_16 | 90 | -6.7 [-12.2, -2.2] | 0 / 6 |
| conv_A_enhance_then_deblur | none | own_photos | resnet50 | 300 | -6.3 [-10.7, -1.8] | 11 / 30 |
| conv_A_enhance_then_deblur | conv_B_deblur_then_enhance | own_photos | resnet50 | 300 | +1.7 [-2.0, +5.2] | 20 / 15 |
| conv_A_gated | conv_A_enhance_then_deblur | own_photos | resnet50 | 300 | +6.0 [+2.6, +9.6] | 22 / 4 |
| conv_B_gated | conv_B_deblur_then_enhance | own_photos | resnet50 | 300 | +8.0 [+3.9, +12.0] | 30 / 6 |
| enhance_only_conv | conv_A_enhance_then_deblur | own_photos | resnet50 | 300 | +6.7 [+3.4, +10.1] | 25 / 5 |
| learned_A_zerodce_then_nafnet | learned_B_nafnet_then_zerodce | own_photos | resnet50 | 300 | -4.0 [-7.1, -1.4] | 0 / 12 |
| conv_A_enhance_then_deblur | none | own_photos | vit_b_16 | 300 | +19.0 [+13.7, +24.5] | 58 / 1 |
| conv_A_enhance_then_deblur | conv_B_deblur_then_enhance | own_photos | vit_b_16 | 300 | +4.3 [+0.7, +8.0] | 25 / 12 |
| conv_A_gated | conv_A_enhance_then_deblur | own_photos | vit_b_16 | 300 | +0.0 [-4.3, +4.1] | 16 / 16 |
| conv_B_gated | conv_B_deblur_then_enhance | own_photos | vit_b_16 | 300 | +5.0 [+0.6, +9.2] | 27 / 12 |
| enhance_only_conv | conv_A_enhance_then_deblur | own_photos | vit_b_16 | 300 | +1.0 [-3.3, +5.3] | 19 / 16 |
| learned_A_zerodce_then_nafnet | learned_B_nafnet_then_zerodce | own_photos | vit_b_16 | 300 | -4.0 [-7.1, -1.3] | 0 / 12 |
