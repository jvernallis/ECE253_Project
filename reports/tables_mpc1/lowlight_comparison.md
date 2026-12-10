# lowlight: comparison (degraded conditions; synthetic and real rows are labeled by the Source column)

Results dir suffix: `_mpc1`; 30 test scenes. Frozen classifiers unless the row says otherwise.

| Method | Source | Classifier | n | Top-1 % [95% CI] | Top-5 % [95% CI] | Δ top-1 vs none (pp) | PSNR | SSIM |
|---|---|---|---|---|---|---|---|---|
| No preprocessing | synthetic | resnet50 | 150 | 50.7 [40.0, 61.3] | 69.3 [60.0, 78.7] | +0.0 | 6.80 | 0.229 |
| No preprocessing | synthetic | vit_b_16 | 150 | 26.0 [19.3, 32.0] | 34.7 [29.3, 40.0] | +0.0 | 6.80 | 0.229 |
| Simple baseline: histogram equalization | synthetic | resnet50 | 150 | 43.3 [34.0, 52.7] | 63.3 [54.0, 73.3] | -7.3 | 13.61 | 0.307 |
| Simple baseline: histogram equalization | synthetic | vit_b_16 | 150 | 48.0 [35.3, 60.0] | 62.0 [51.3, 72.7] | +22.0 | 13.61 | 0.307 |
| Simple baseline: fixed gamma | synthetic | resnet50 | 150 | 47.3 [38.0, 56.7] | 68.7 [59.3, 77.3] | -3.3 | 12.29 | 0.369 |
| Simple baseline: fixed gamma | synthetic | vit_b_16 | 150 | 56.7 [42.7, 70.0] | 70.0 [58.0, 81.3] | +30.7 | 12.29 | 0.369 |
| Conventional (MSRCR), unmodified | synthetic | resnet50 | 150 | 44.0 [34.0, 54.0] | 64.0 [55.3, 72.7] | -6.7 | 11.23 | 0.288 |
| Conventional (MSRCR), unmodified | synthetic | vit_b_16 | 150 | 53.3 [42.0, 65.3] | 67.3 [56.0, 78.7] | +27.3 | 11.23 | 0.288 |
| Conventional (MSRCR), adapted | synthetic | resnet50 | 150 | 45.3 [34.7, 55.3] | 68.7 [60.7, 76.7] | -5.3 | 10.23 | 0.433 |
| Conventional (MSRCR), adapted | synthetic | vit_b_16 | 150 | 55.3 [44.7, 66.0] | 71.3 [60.0, 82.7] | +29.3 | 10.23 | 0.433 |
| Learned (Zero-DCE), before fine-tuning | synthetic | resnet50 | 150 | 49.3 [39.3, 60.0] | 68.0 [58.7, 77.3] | -1.3 | 11.31 | 0.344 |
| Learned (Zero-DCE), before fine-tuning | synthetic | vit_b_16 | 150 | 51.3 [39.3, 63.3] | 67.3 [56.7, 78.7] | +25.3 | 11.31 | 0.344 |
| Learned (Zero-DCE), after fine-tuning | – | resnet50,vit_b_16 | – | not run | not run | – | – | – |
| Classifier-side fine-tuning (not frozen) | – | - | – | excluded | excluded | – | – | – |
