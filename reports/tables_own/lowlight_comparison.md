# lowlight: comparison (degraded conditions; synthetic and real rows are labeled by the Source column)

Results dir suffix: `_own`; 76 test scenes. Frozen classifiers unless the row says otherwise.

| Method | Source | Classifier | n | Top-1 % [95% CI] | Top-5 % [95% CI] | Δ top-1 vs none (pp) | PSNR | SSIM |
|---|---|---|---|---|---|---|---|---|
| No preprocessing | synthetic | resnet50 | 500 | 39.8 [31.8, 47.5] | 61.8 [54.8, 68.0] | +0.0 | 7.65 | 0.207 |
| No preprocessing | synthetic | vit_b_16 | 500 | 17.4 [13.3, 21.7] | 29.6 [25.9, 33.0] | +0.0 | 7.65 | 0.207 |
| Simple baseline: histogram equalization | synthetic | resnet50 | 500 | 33.0 [26.4, 39.6] | 57.2 [51.1, 62.8] | -6.8 | 14.09 | 0.293 |
| Simple baseline: histogram equalization | synthetic | vit_b_16 | 500 | 33.6 [26.2, 40.4] | 61.4 [53.6, 68.2] | +16.2 | 14.09 | 0.293 |
| Simple baseline: fixed gamma | synthetic | resnet50 | 500 | 41.6 [33.8, 49.1] | 64.6 [57.6, 70.7] | +1.8 | 10.48 | 0.355 |
| Simple baseline: fixed gamma | synthetic | vit_b_16 | 500 | 32.8 [26.1, 39.8] | 53.0 [46.2, 59.2] | +15.4 | 10.48 | 0.355 |
| Conventional (MSRCR), unmodified | synthetic | resnet50 | 500 | 36.2 [28.6, 43.8] | 59.2 [52.5, 65.1] | -3.6 | 11.32 | 0.271 |
| Conventional (MSRCR), unmodified | synthetic | vit_b_16 | 500 | 36.4 [28.2, 44.6] | 62.4 [54.3, 69.7] | +19.0 | 11.32 | 0.271 |
| Conventional (MSRCR), adapted | synthetic | resnet50 | 500 | 40.6 [32.1, 48.6] | 63.0 [56.3, 69.3] | +0.8 | 12.17 | 0.475 |
| Conventional (MSRCR), adapted | synthetic | vit_b_16 | 500 | 41.2 [32.6, 49.2] | 65.4 [57.3, 72.7] | +23.8 | 12.17 | 0.475 |
| Learned (Zero-DCE), before fine-tuning | synthetic | resnet50 | 500 | 39.8 [32.1, 47.2] | 64.8 [57.8, 71.1] | +0.0 | 12.60 | 0.337 |
| Learned (Zero-DCE), before fine-tuning | synthetic | vit_b_16 | 500 | 41.2 [32.7, 49.6] | 65.2 [57.2, 72.5] | +23.8 | 12.60 | 0.337 |
| Learned (Zero-DCE), after fine-tuning | synthetic | resnet50 | 500 | 36.2 [28.3, 43.4] | 60.0 [52.4, 66.7] | -3.6 | 11.10 | 0.281 |
| Learned (Zero-DCE), after fine-tuning | synthetic | vit_b_16 | 500 | 34.0 [25.2, 42.7] | 62.4 [54.4, 69.9] | +16.6 | 11.10 | 0.281 |
| Classifier-side fine-tuning (not frozen) | – | - | – | excluded | excluded | – | – | – |
