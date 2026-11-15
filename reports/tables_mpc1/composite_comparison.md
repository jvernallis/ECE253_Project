# composite: comparison (degraded conditions; synthetic and real rows are labeled by the Source column)

Results dir suffix: `_mpc1`; 30 test scenes. Frozen classifiers unless the row says otherwise.

| Method | Source | Classifier | n | Top-1 % [95% CI] | Top-5 % [95% CI] | Δ top-1 vs none (pp) | PSNR | SSIM |
|---|---|---|---|---|---|---|---|---|
| No preprocessing | synthetic | resnet50 | 90 | 25.6 [15.6, 35.6] | 44.4 [34.4, 55.6] | +0.0 | 6.08 | 0.140 |
| No preprocessing | synthetic | vit_b_16 | 90 | 7.8 [3.3, 13.3] | 13.3 [7.8, 18.9] | +0.0 | 6.08 | 0.140 |
| Conventional, order A (enhance -> deblur) | synthetic | resnet50 | 90 | 24.4 [14.4, 34.4] | 34.4 [23.3, 45.6] | -1.1 | 12.76 | 0.400 |
| Conventional, order A (enhance -> deblur) | synthetic | vit_b_16 | 90 | 34.4 [22.2, 47.8] | 51.1 [38.9, 63.3] | +26.7 | 12.76 | 0.400 |
| Conventional, order B (deblur -> enhance) | synthetic | resnet50 | 90 | 20.0 [12.2, 28.9] | 33.3 [23.3, 43.3] | -5.6 | 12.03 | 0.274 |
| Conventional, order B (deblur -> enhance) | synthetic | vit_b_16 | 90 | 34.4 [22.2, 47.8] | 46.7 [32.2, 61.1] | +26.7 | 12.03 | 0.274 |
| Conventional, order A, gated | synthetic | resnet50 | 90 | 30.0 [20.0, 40.0] | 40.0 [28.9, 52.2] | +4.4 | 13.07 | 0.472 |
| Conventional, order A, gated | synthetic | vit_b_16 | 90 | 40.0 [27.8, 53.3] | 51.1 [38.9, 64.4] | +32.2 | 13.07 | 0.472 |
| Conventional, order B, gated | synthetic | resnet50 | 90 | 30.0 [20.0, 40.0] | 41.1 [30.0, 52.2] | +4.4 | 13.06 | 0.476 |
| Conventional, order B, gated | synthetic | vit_b_16 | 90 | 41.1 [28.9, 53.3] | 52.2 [40.0, 65.6] | +33.3 | 13.06 | 0.476 |
| Learned, order A | synthetic | resnet50 | 90 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -25.6 | 4.84 | 0.004 |
| Learned, order A | synthetic | vit_b_16 | 90 | 0.0 [0.0, 0.0] | 2.2 [0.0, 6.7] | -7.8 | 4.84 | 0.004 |
| Learned, order B | synthetic | resnet50 | 90 | 5.6 [1.1, 11.1] | 7.8 [3.3, 13.3] | -20.0 | 6.02 | 0.060 |
| Learned, order B | synthetic | vit_b_16 | 90 | 6.7 [2.2, 12.2] | 10.0 [4.4, 15.6] | -1.1 | 6.02 | 0.060 |
| Classifier-side fine-tuning (not frozen) | – | - | – | excluded | excluded | – | – | – |
