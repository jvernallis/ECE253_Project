# baseline: our own photos vs ImageNet (synthetic degradations, frozen classifiers)

- imagenet_val30: 90 images, 90 scenes (results/01_baseline_mpc1/synthetic/per_image.csv)
- own_photos: 100 images, 76 scenes (results/01_baseline_own/synthetic/per_image.csv)

## resnet50

| Method | Dataset | photos (scenes) | clean top-1 % | degraded top-1 % [95% CI] | Δ vs none (pp) | rel. to clean % | top-1 on clean-correct % [95% CI] | lenient top-1 % |
|---|---|---|---|---|---|---|---|---|
| none | imagenet_val30 | 90 (90) | 66.7 | 46.1 [38.8, 53.7] | +0.0 | 69.2 | 65.5 [58.8, 71.8] | n/a |
| none | own_photos | 100 (76) | 63.0 | 40.0 [31.6, 48.1] | +0.0 | 63.5 | 59.6 [52.5, 66.0] | 49.1 |

## vit_b_16

| Method | Dataset | photos (scenes) | clean top-1 % | degraded top-1 % [95% CI] | Δ vs none (pp) | rel. to clean % | top-1 on clean-correct % [95% CI] | lenient top-1 % |
|---|---|---|---|---|---|---|---|---|
| none | imagenet_val30 | 90 (90) | 67.8 | 45.7 [38.7, 52.4] | +0.0 | 67.4 | 62.9 [57.4, 67.7] | n/a |
| none | own_photos | 100 (76) | 58.0 | 33.5 [26.3, 40.8] | +0.0 | 57.8 | 52.6 [45.6, 58.5] | 42.1 |

