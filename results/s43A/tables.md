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
| proposed | 97.32 | 96.37 | 96.61 | 96.46 | 0.968 | 0.968 | 0.95 | 96.68–97.93 |
| effnetv2b0 | 97.32 | 96.73 | 96.64 | 96.68 | 0.968 | 0.968 | 1.86 | 96.63–97.93 |
| resnet50v2 | 96.50 | 95.92 | 95.15 | 95.48 | 0.958 | 0.958 | 2.68 | 95.77–97.20 |
| mobilenetv3s | 95.60 | 94.96 | 94.32 | 94.59 | 0.947 | 0.947 | 2.79 | 94.78–96.37 |

## Table 3. Exact McNemar tests vs. proposed model (seed 1, test set)
| Comparison | Proposed right / other wrong | Proposed wrong / other right | p |
|---|---|---|---|
| proposed vs effnetv2b0 | 18 | 18 | 1 |
| proposed vs resnet50v2 | 43 | 24 | 0.02712 |
| proposed vs mobilenetv3s | 58 | 18 | 4.713e-06 |
| proposed vs ensemble(opt) | 5 | 15 | 0.04139 |

## Table 4. Ensemble and uncertainty-aware sorting (seed 1, test set)
| Setting | Weights | Accuracy | Macro-F1 | MCC | ECE |
|---|---|---|---|---|---|
| fixed weights | [0.5, 0.3, 0.2] | 97.67 | 97.06 | 0.972 | 0.90 |
| optimised weights | [0.45, 0.35, 0.2] | 97.76 | 97.21 | 0.973 | 1.03 |

Entropy threshold τ = 0.300 (chosen on validation for ≥99.0% accuracy): test coverage 97.2%, accuracy on auto-sorted items 98.49%, items routed to manual check 2.8%.

## Table 5. Computational efficiency (batch size 1)
| Model | Params (M) | GFLOPs* | Keras CPU latency (ms) | TFLite FP32 (MB) | TFLite INT8 (MB) | INT8 latency (ms, median) | INT8 test accuracy (%) |
|---|---|---|---|---|---|---|---|
| proposed | 6.77 | 1.47 | 51.4 | 25.57 | 7.68 | 24.8 | 96.50 |
| effnetv2b0 | 6.25 | 1.46 | 48.4 | 23.59 | 7.12 | 24.3 | 96.81 |
| resnet50v2 | 24.09 | 6.99 | 75.9 | nan | nan | nan | nan |
| mobilenetv3s | 1.09 | 0.12 | 17.2 | 4.15 | 1.33 | 8.5 | 82.87 |

*Profiler FLOPs count multiplications and additions separately (≈ 2 × MACs). Hardware: x86_64 / Tesla T4.


## Per-class report, proposed model (seed 1)
```
              precision    recall  f1-score   support

     battery     0.9859    0.9929    0.9894       141
  biological     0.9733    0.9932    0.9832       147
 brown-glass     0.9362    0.9670    0.9514        91
   cardboard     0.9695    0.9549    0.9621       133
     clothes     0.9949    0.9875    0.9912       798
 green-glass     0.9780    0.9780    0.9780        91
       metal     0.9040    0.9741    0.9378       116
       paper     0.9671    0.9363    0.9515       157
     plastic     0.9580    0.8837    0.9194       129
       shoes     0.9668    0.9864    0.9765       295
       trash     0.9903    0.9903    0.9903       103
 white-glass     0.9402    0.9483    0.9442       116

    accuracy                         0.9732      2317
   macro avg     0.9637    0.9661    0.9646      2317
weighted avg     0.9736    0.9732    0.9732      2317

```