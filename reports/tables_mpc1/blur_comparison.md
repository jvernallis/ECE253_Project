# blur: comparison (degraded conditions; synthetic and real rows are labeled by the Source column)

Results dir suffix: `_mpc1`; 30 test scenes. Frozen classifiers unless the row says otherwise.

| Method | Source | Classifier | n | Top-1 % [95% CI] | Top-5 % [95% CI] | Δ top-1 vs none (pp) | PSNR | SSIM |
|---|---|---|---|---|---|---|---|---|
| No preprocessing | synthetic | resnet50 | 330 | 53.9 [40.3, 68.2] | 70.9 [57.9, 83.0] | +0.0 | 23.22 | 0.688 |
| No preprocessing | synthetic | vit_b_16 | 330 | 59.1 [45.4, 73.0] | 72.1 [58.8, 84.8] | +0.0 | 23.22 | 0.688 |
| Simple baseline: unsharp masking | synthetic | resnet50 | 330 | 48.5 [34.8, 61.8] | 65.8 [52.1, 78.8] | -5.5 | 21.06 | 0.617 |
| Simple baseline: unsharp masking | synthetic | vit_b_16 | 330 | 55.8 [40.9, 70.3] | 70.6 [57.3, 83.3] | -3.3 | 21.06 | 0.617 |
| Conventional (Wiener), unmodified | synthetic | resnet50 | 330 | 57.3 [43.3, 70.6] | 77.9 [66.1, 88.2] | +3.3 | 22.06 | 0.486 |
| Conventional (Wiener), unmodified | synthetic | vit_b_16 | 330 | 65.5 [50.6, 79.4] | 82.7 [70.6, 93.0] | +6.4 | 22.06 | 0.486 |
| Conventional (RL), unmodified | synthetic | resnet50 | 330 | 59.4 [46.1, 72.4] | 77.6 [65.2, 88.5] | +5.5 | 23.38 | 0.692 |
| Conventional (RL), unmodified | synthetic | vit_b_16 | 330 | 63.6 [49.7, 77.6] | 80.0 [67.0, 91.2] | +4.5 | 23.38 | 0.692 |
| Conventional (Wiener), adapted | synthetic | resnet50 | 330 | 57.6 [44.5, 71.2] | 78.2 [65.8, 88.8] | +3.6 | 22.36 | 0.618 |
| Conventional (Wiener), adapted | synthetic | vit_b_16 | 330 | 66.7 [52.7, 80.0] | 80.3 [67.9, 91.2] | +7.6 | 22.36 | 0.618 |
| Conventional (RL), adapted | synthetic | resnet50 | 330 | 57.3 [44.5, 70.0] | 72.7 [60.3, 84.2] | +3.3 | 23.50 | 0.696 |
| Conventional (RL), adapted | synthetic | vit_b_16 | 330 | 63.3 [50.0, 77.0] | 75.2 [62.1, 87.3] | +4.2 | 23.50 | 0.696 |
| Learned (NAFNet), before fine-tuning | synthetic | resnet50 | 330 | 64.5 [52.1, 76.7] | 81.8 [70.3, 91.5] | +10.6 | 24.19 | 0.706 |
| Learned (NAFNet), before fine-tuning | synthetic | vit_b_16 | 330 | 66.4 [52.1, 80.0] | 80.0 [66.7, 91.5] | +7.3 | 24.19 | 0.706 |
| Learned (NAFNet), after fine-tuning | – | resnet50,vit_b_16 | – | not run | not run | – | – | – |
| Classifier-side fine-tuning (not frozen) | – | - | – | excluded | excluded | – | – | – |
