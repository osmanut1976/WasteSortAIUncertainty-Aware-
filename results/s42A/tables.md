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
| proposed | 96.94 | 95.80 | 96.05 | 95.88 | 0.963 | 0.963 | 0.94 | 96.20–97.58 |
| effnetv2b0 | 96.72 | 95.83 | 95.67 | 95.73 | 0.961 | 0.961 | 1.97 | 95.94–97.41 |
| resnet50v2 | 95.94 | 94.83 | 94.34 | 94.47 | 0.952 | 0.952 | 2.73 | 95.17–96.72 |
| mobilenetv3s | 95.86 | 94.86 | 94.31 | 94.52 | 0.950 | 0.951 | 2.51 | 95.08–96.63 |

## Table 3. Exact McNemar tests vs. proposed model (seed 1, test set)
| Comparison | Proposed right / other wrong | Proposed wrong / other right | p |
|---|---|---|---|
| proposed vs effnetv2b0 | 28 | 23 | 0.5758 |
| proposed vs resnet50v2 | 53 | 30 | 0.01523 |
| proposed vs mobilenetv3s | 52 | 27 | 0.006553 |
| proposed vs ensemble(opt) | 6 | 18 | 0.02266 |

## Table 4. Ensemble and uncertainty-aware sorting (seed 1, test set)
| Setting | Weights | Accuracy | Macro-F1 | MCC | ECE |
|---|---|---|---|---|---|
| fixed weights | [0.5, 0.3, 0.2] | 97.41 | 96.64 | 0.969 | 1.57 |
| optimised weights | [0.7, 0.25, 0.05] | 97.45 | 96.66 | 0.970 | 1.47 |

Entropy threshold τ = 0.286 (chosen on validation for ≥99.0% accuracy): test coverage 95.3%, accuracy on auto-sorted items 98.69%, items routed to manual check 4.7%.

## Table 5. Computational efficiency (batch size 1)
| Model | Params (M) | GFLOPs* | Keras CPU latency (ms) | TFLite FP32 (MB) | TFLite INT8 (MB) | INT8 latency (ms, median) | INT8 test accuracy (%) |
|---|---|---|---|---|---|---|---|
| proposed | 6.77 | 1.47 | 47.5 | 25.57 | 7.68 | 25.0 | 96.33 |
| effnetv2b0 | 6.25 | 1.46 | 46.2 | 23.59 | 7.12 | 25.9 | 96.33 |
| resnet50v2 | 24.09 | 6.99 | 79.3 | nan | nan | nan | nan |
| mobilenetv3s | 1.09 | 0.12 | 16.5 | 4.15 | 1.33 | 8.8 | 85.63 |

*Profiler FLOPs count multiplications and additions separately (≈ 2 × MACs). Hardware: x86_64 / Tesla T4.


## Per-class report, proposed model (seed 1)
```
              precision    recall  f1-score   support

     battery     0.9790    0.9929    0.9859       141
  biological     0.9800    1.0000    0.9899       147
 brown-glass     0.9362    0.9670    0.9514        91
   cardboard     0.9481    0.9624    0.9552       133
     clothes     0.9962    0.9850    0.9905       798
 green-glass     0.9780    0.9780    0.9780        91
       metal     0.8992    1.0000    0.9469       116
       paper     0.9664    0.9172    0.9412       157
     plastic     0.9256    0.8682    0.8960       129
       shoes     0.9605    0.9898    0.9750       295
       trash     0.9800    0.9515    0.9655       103
 white-glass     0.9464    0.9138    0.9298       116

    accuracy                         0.9694      2317
   macro avg     0.9580    0.9605    0.9588      2317
weighted avg     0.9697    0.9694    0.9692      2317

```