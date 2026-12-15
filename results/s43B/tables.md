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
| proposed | 97.45 | 96.43 | 96.66 | 96.52 | 0.970 | 0.970 | 1.06 | 96.81–98.06 |
| proposed-noCBAM | 96.98 | 95.83 | 96.12 | 95.95 | 0.964 | 0.964 | 0.75 | 96.25–97.67 |
| proposed-noFusion | 97.37 | 96.57 | 96.54 | 96.54 | 0.969 | 0.969 | 1.05 | 96.63–97.97 |
| proposed-CE | 97.19 | 96.46 | 96.36 | 96.40 | 0.966 | 0.966 | 1.47 | 96.46–97.84 |

## Table 3. Exact McNemar tests vs. proposed model (seed 1, test set)
| Comparison | Proposed right / other wrong | Proposed wrong / other right | p |
|---|---|---|---|
| proposed vs proposed-noCBAM | 27 | 16 | 0.1263 |
| proposed vs proposed-noFusion | 21 | 19 | 0.8746 |
| proposed vs proposed-CE | 29 | 23 | 0.4885 |
## Table 5. Computational efficiency (batch size 1)
| Model | Params (M) | GFLOPs* | Keras CPU latency (ms) | TFLite FP32 (MB) | TFLite INT8 (MB) | INT8 latency (ms, median) | INT8 test accuracy (%) |
|---|---|---|---|---|---|---|---|
| proposed | 6.77 | 1.47 | 48.7 | nan | nan | nan | nan |

*Profiler FLOPs count multiplications and additions separately (≈ 2 × MACs). Hardware: x86_64 / Tesla T4.


## Per-class report, proposed model (seed 1)
```
              precision    recall  f1-score   support

     battery     0.9787    0.9787    0.9787       141
  biological     0.9866    1.0000    0.9932       147
 brown-glass     0.9663    0.9451    0.9556        91
   cardboard     0.9844    0.9474    0.9655       133
     clothes     0.9962    0.9875    0.9918       798
 green-glass     0.9574    0.9890    0.9730        91
       metal     0.9487    0.9569    0.9528       116
       paper     0.9565    0.9809    0.9686       157
     plastic     0.9492    0.8682    0.9069       129
       shoes     0.9701    0.9898    0.9799       295
       trash     0.9444    0.9903    0.9668       103
 white-glass     0.9333    0.9655    0.9492       116

    accuracy                         0.9745      2317
   macro avg     0.9643    0.9666    0.9652      2317
weighted avg     0.9747    0.9745    0.9744      2317

```