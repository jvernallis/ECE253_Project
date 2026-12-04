# blur: comparison (degraded conditions; synthetic and real rows are labeled by the Source column)

Results dir suffix: `_own`; 76 test scenes. Frozen classifiers unless the row says otherwise.

| Method | Source | Classifier | n | Top-1 % [95% CI] | Top-5 % [95% CI] | Δ top-1 vs none (pp) | PSNR | SSIM |
|---|---|---|---|---|---|---|---|---|
| No preprocessing | synthetic | resnet50 | 1100 | 40.1 [31.0, 49.0] | 66.6 [58.2, 74.1] | +0.0 | 24.26 | 0.689 |
| No preprocessing | synthetic | vit_b_16 | 1100 | 40.8 [32.0, 49.5] | 66.0 [57.2, 74.1] | +0.0 | 24.26 | 0.689 |
| Simple baseline: unsharp masking | synthetic | resnet50 | 1100 | 39.0 [29.7, 48.0] | 63.2 [54.8, 70.6] | -1.1 | 23.97 | 0.677 |
| Simple baseline: unsharp masking | synthetic | vit_b_16 | 1100 | 41.5 [32.7, 50.0] | 67.2 [58.5, 74.9] | +0.7 | 23.97 | 0.677 |
| Conventional (Wiener), unmodified | synthetic | resnet50 | 1100 | 44.1 [34.2, 54.0] | 69.3 [60.6, 77.0] | +4.0 | 25.15 | 0.677 |
| Conventional (Wiener), unmodified | synthetic | vit_b_16 | 1100 | 47.1 [37.6, 56.5] | 72.0 [63.2, 79.8] | +6.3 | 25.15 | 0.677 |
| Conventional (RL), unmodified | synthetic | resnet50 | 1100 | 43.1 [33.0, 53.1] | 67.2 [58.2, 75.1] | +3.0 | 23.95 | 0.687 |
| Conventional (RL), unmodified | synthetic | vit_b_16 | 1100 | 45.2 [36.0, 54.8] | 69.1 [60.2, 76.9] | +4.4 | 23.95 | 0.687 |
| Conventional (Wiener), adapted | synthetic | resnet50 | 1100 | 41.0 [31.4, 50.5] | 65.0 [56.4, 73.0] | +0.9 | 22.82 | 0.567 |
| Conventional (Wiener), adapted | synthetic | vit_b_16 | 1100 | 46.7 [37.5, 55.8] | 70.4 [62.0, 78.0] | +5.9 | 22.82 | 0.567 |
| Conventional (RL), adapted | synthetic | resnet50 | 1100 | 42.0 [32.1, 51.6] | 66.6 [58.0, 74.4] | +1.9 | 24.08 | 0.689 |
| Conventional (RL), adapted | synthetic | vit_b_16 | 1100 | 44.6 [35.3, 54.1] | 67.8 [59.1, 75.6] | +3.8 | 24.08 | 0.689 |
| Learned (NAFNet), before fine-tuning | synthetic | resnet50 | 1100 | 50.3 [39.7, 60.3] | 77.4 [70.1, 83.9] | +10.2 | 24.70 | 0.689 |
| Learned (NAFNet), before fine-tuning | synthetic | vit_b_16 | 1100 | 46.6 [36.6, 56.3] | 75.1 [66.7, 82.2] | +5.8 | 24.70 | 0.689 |
| Learned (NAFNet), after fine-tuning | synthetic | resnet50 | 1100 | 55.6 [44.6, 65.8] | 81.5 [74.3, 87.4] | +15.5 | 26.23 | 0.722 |
| Learned (NAFNet), after fine-tuning | synthetic | vit_b_16 | 1100 | 50.4 [40.2, 60.3] | 80.3 [72.1, 87.1] | +9.5 | 26.23 | 0.722 |
| Classifier-side fine-tuning (not frozen) | – | - | – | excluded | excluded | – | – | – |
