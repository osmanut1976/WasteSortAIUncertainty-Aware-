## Table 1. Dataset after de-duplication and split
| Class | Train | Validation | Test | Total |
|---|---|---|---|---|
| battery | 659 | 141 | 141 | 941 |
| biological | 687 | 147 | 147 | 981 |
| brown-glass | 423 | 90 | 91 | 604 |
| cardboard | 621 | 133 | 133 | 887 |
| clothes | 3726 | 799 | 798 | 5323 |
| green-glass | 423 | 90 | 91 | 604 |
| metal | 537 | 115 | 116 | 768 |
| paper | 733 | 158 | 157 | 1048 |
| plastic | 603 | 129 | 129 | 861 |
| shoes | 1377 | 295 | 295 | 1967 |
| trash | 483 | 104 | 103 | 690 |
| white-glass | 540 | 116 | 116 | 772 |
| **Total** | 10812 | 2317 | 2317 | 15446 |

Duplicates removed: 69 (phash); cross-label duplicate groups dropped: 6.

## Table 2. Test-set performance (mean ± SD over 1 seed(s); %, except κ and MCC)
| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | κ | MCC | ECE | Acc. 95% CI (seed 1) |
|---|---|---|---|---|---|---|---|---|
| proposed | 97.24 | 96.17 | 96.41 | 96.27 | 0.967 | 0.967 | 1.01 | 96.50–97.84 |
| effnetv2b0 | 97.19 | 96.48 | 96.44 | 96.44 | 0.966 | 0.966 | 1.92 | 96.50–97.84 |
| resnet50v2 | 95.77 | 94.15 | 94.36 | 94.15 | 0.949 | 0.950 | 2.62 | 94.95–96.55 |
| mobilenetv3s | 95.90 | 94.82 | 94.30 | 94.51 | 0.951 | 0.951 | 2.86 | 95.12–96.68 |

## Table 3. Exact McNemar tests vs. proposed model (seed 1, test set)
| Comparison | Proposed right / other wrong | Proposed wrong / other right | p |
|---|---|---|---|
| proposed vs effnetv2b0 | 22 | 21 | 1 |
| proposed vs resnet50v2 | 65 | 31 | 0.0006747 |
| proposed vs mobilenetv3s | 48 | 17 | 0.0001521 |
| proposed vs ensemble(opt) | 5 | 20 | 0.004077 |

## Table 4. Ensemble and uncertainty-aware sorting (seed 1, test set)
| Setting | Weights | Accuracy | Macro-F1 | MCC | ECE |
|---|---|---|---|---|---|
| fixed weights | [0.5, 0.3, 0.2] | 97.89 | 97.34 | 0.975 | 1.70 |
| optimised weights | [0.5, 0.3, 0.2] | 97.89 | 97.34 | 0.975 | 1.70 |

Entropy threshold τ = 0.283 (chosen on validation for ≥99.0% accuracy): test coverage 95.7%, accuracy on auto-sorted items 98.96%, items routed to manual check 4.3%.

## Table 5. Computational efficiency (batch size 1)
| Model | Params (M) | GFLOPs* | Keras CPU latency (ms) | TFLite FP32 (MB) | TFLite INT8 (MB) | INT8 latency (ms, median) | INT8 test accuracy (%) |
|---|---|---|---|---|---|---|---|
| proposed | 6.77 | 1.47 | 49.5 | 25.57 | 7.68 | 25.1 | 96.63 |
| effnetv2b0 | 6.25 | 1.46 | 46.9 | 23.59 | 7.12 | 24.9 | 96.68 |
| resnet50v2 | 24.09 | 6.99 | 75.8 | nan | nan | nan | nan |
| mobilenetv3s | 1.09 | 0.12 | 16.5 | 4.15 | 1.33 | 9.6 | 84.33 |

*Profiler FLOPs count multiplications and additions separately (≈ 2 × MACs). Hardware: x86_64 / Tesla T4.


## Per-class report, proposed model (seed 1)
```
              precision    recall  f1-score   support

     battery     0.9858    0.9858    0.9858       141
  biological     0.9932    1.0000    0.9966       147
 brown-glass     0.9479    1.0000    0.9733        91
   cardboard     0.9627    0.9699    0.9663       133
     clothes     0.9962    0.9875    0.9918       798
 green-glass     0.9778    0.9670    0.9724        91
       metal     0.8960    0.9655    0.9295       116
       paper     0.9671    0.9363    0.9515       157
     plastic     0.9268    0.8837    0.9048       129
       shoes     0.9669    0.9898    0.9782       295
       trash     0.9900    0.9612    0.9754       103
 white-glass     0.9304    0.9224    0.9264       116

    accuracy                         0.9724      2317
   macro avg     0.9617    0.9641    0.9627      2317
weighted avg     0.9727    0.9724    0.9724      2317

```