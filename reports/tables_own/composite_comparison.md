# composite: comparison (degraded conditions; synthetic and real rows are labeled by the Source column)

Results dir suffix: `_own`; 76 test scenes. Frozen classifiers unless the row says otherwise.

| Method | Source | Classifier | n | Top-1 % [95% CI] | Top-5 % [95% CI] | Δ top-1 vs none (pp) | PSNR | SSIM |
|---|---|---|---|---|---|---|---|---|
| No preprocessing | synthetic | resnet50 | 300 | 20.3 [14.0, 26.5] | 38.3 [31.1, 45.2] | +0.0 | 6.95 | 0.114 |
| No preprocessing | synthetic | vit_b_16 | 300 | 3.3 [1.0, 5.9] | 11.3 [7.4, 15.2] | +0.0 | 6.95 | 0.114 |
| Conventional, order A (enhance -> deblur) | synthetic | resnet50 | 300 | 14.0 [9.6, 18.6] | 27.3 [21.8, 33.0] | -6.3 | 14.87 | 0.425 |
| Conventional, order A (enhance -> deblur) | synthetic | vit_b_16 | 300 | 22.3 [15.9, 28.7] | 37.0 [30.2, 43.5] | +19.0 | 14.87 | 0.425 |
| Conventional, order B (deblur -> enhance) | synthetic | resnet50 | 300 | 12.3 [8.7, 16.5] | 26.7 [21.8, 32.0] | -8.0 | 13.73 | 0.259 |
| Conventional, order B (deblur -> enhance) | synthetic | vit_b_16 | 300 | 18.0 [12.7, 23.2] | 38.3 [31.2, 45.2] | +14.7 | 13.73 | 0.259 |
| Conventional, order A, gated | synthetic | resnet50 | 300 | 20.0 [14.0, 25.9] | 36.3 [30.0, 42.0] | -0.3 | 15.45 | 0.513 |
| Conventional, order A, gated | synthetic | vit_b_16 | 300 | 22.3 [16.0, 28.7] | 43.0 [36.1, 49.5] | +19.0 | 15.45 | 0.513 |
| Conventional, order B, gated | synthetic | resnet50 | 300 | 20.3 [14.5, 26.2] | 36.7 [30.8, 42.4] | +0.0 | 15.48 | 0.515 |
| Conventional, order B, gated | synthetic | vit_b_16 | 300 | 23.0 [16.7, 29.6] | 42.3 [35.0, 49.5] | +19.7 | 15.48 | 0.515 |
| Learned, order A | synthetic | resnet50 | 300 | 0.0 [0.0, 0.0] | 0.7 [0.0, 2.1] | -20.3 | 5.30 | 0.004 |
| Learned, order A | synthetic | vit_b_16 | 300 | 0.0 [0.0, 0.0] | 0.3 [0.0, 1.1] | -3.3 | 5.30 | 0.004 |
| Learned, order B | synthetic | resnet50 | 300 | 4.0 [1.4, 7.1] | 7.0 [3.6, 10.4] | -16.3 | 6.51 | 0.049 |
| Learned, order B | synthetic | vit_b_16 | 300 | 4.0 [1.3, 7.1] | 5.7 [2.6, 8.8] | +0.7 | 6.51 | 0.049 |
| Classifier-side fine-tuning (not frozen) | – | - | – | excluded | excluded | – | – | – |
