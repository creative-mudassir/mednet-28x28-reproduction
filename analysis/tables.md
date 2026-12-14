# Tables reproduced from analysis/per_class_results.json

## Table 2. Paper (3 seeds) vs ours (seed 42)

| Dataset | CBAM | Our run | Paper acc % | Our acc % | Paper AUC | Our AUC |
|---|---|---|---|---|---|---|
| dermamnist | yes | none, 70 ep | 77.7 ± 0.7 | 77.46 | 0.937 ± 0.005 | 0.9213 |
| dermamnist | yes | none (early-stopped), 26 ep | 77.7 ± 0.7 | 75.51 | 0.937 ± 0.005 | 0.9234 |
| bloodmnist | yes | alpha, 70 ep | 96.1 ± 0.3 | 95.76 | 0.975 ± 0.001 | 0.9978 |
| bloodmnist | no | alpha, 70 ep | 95.2 ± 0.2 | 95.88 | 0.976 ± 0.001 | 0.9976 |
| octmnist | yes | alpha, 15 ep | 92.7 ± 0.5 | 81.20 | 0.923 ± 0.004 | 0.9650 |
| octmnist | no | alpha, 15 ep | 92.4 ± 0.7 | 76.30 | 0.963 ± 0.005 | 0.9484 |

## Table 3. DermaMNIST, each imbalance strategy

| Configuration | Epochs | Acc % | Bal. acc % | Macro F1 | AUC |
|---|---|---|---|---|---|
| Uniform α + early stopping (released code) | 26 | 75.51 | 44.73 | 0.481 | 0.9234 |
| Uniform α, 70 epochs (control) | 70 | 77.46 | 53.98 | 0.570 | 0.9213 |
| Inverse-frequency α | 70 | 66.93 | 59.26 | 0.514 | 0.9145 |
| Sampler + α | 70 | 56.56 | 60.44 | 0.481 | 0.8962 |
| Inverse-frequency α, no CBAM | 70 | 68.78 | 60.29 | 0.509 | 0.9170 |

## Table 4. DermaMNIST per-class recall

| Class | n | baseline | cbam_uniform | cbam_alpha | cbam_combined | nocbam_alpha |
|---|---|---|---|---|---|---|
| df | 23 | 0.043 | 0.261 | 0.348 | 0.391 | 0.391 |
| vasc | 29 | 0.621 | 0.759 | 0.793 | 0.828 | 0.931 |
| akiec | 66 | 0.258 | 0.424 | 0.545 | 0.606 | 0.530 |
| bcc | 103 | 0.553 | 0.515 | 0.621 | 0.583 | 0.524 |
| bkl | 220 | 0.423 | 0.518 | 0.505 | 0.577 | 0.518 |
| mel | 223 | 0.291 | 0.372 | 0.619 | 0.713 | 0.570 |
| nv | 1341 | 0.942 | 0.930 | 0.717 | 0.533 | 0.755 |

## Table 5. CBAM ablation, inverse-frequency α

| Dataset | Acc CBAM | Acc none | Δ acc | AUC CBAM | AUC none | Δ AUC |
|---|---|---|---|---|---|---|
| dermamnist | 66.93 | 68.78 | -1.85 | 0.9145 | 0.9170 | -0.0025 |
| bloodmnist | 95.76 | 95.88 | -0.12 | 0.9978 | 0.9976 | +0.0002 |
| octmnist | 81.20 | 76.30 | +4.90 | 0.9650 | 0.9484 | +0.0166 |
