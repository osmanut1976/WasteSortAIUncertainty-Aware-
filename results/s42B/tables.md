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
| proposed | 97.24 | 96.36 | 96.55 | 96.44 | 0.967 | 0.967 | 0.80 | 96.46–97.89 |
| proposed-noCBAM | 97.45 | 96.52 | 96.79 | 96.63 | 0.970 | 0.970 | 0.85 | 96.76–98.06 |
| proposed-noFusion | 97.24 | 96.29 | 96.49 | 96.37 | 0.967 | 0.967 | 1.01 | 96.55–97.93 |
| proposed-CE | 96.94 | 96.02 | 96.00 | 95.97 | 0.963 | 0.963 | 2.00 | 96.20–97.63 |

## Table 3. Exact McNemar tests vs. proposed model (seed 1, test set)
| Comparison | Proposed right / other wrong | Proposed wrong / other right | p |
|---|---|---|---|
| proposed vs proposed-noCBAM | 13 | 18 | 0.4731 |
| proposed vs proposed-noFusion | 22 | 22 | 1 |
| proposed vs proposed-CE | 25 | 18 | 0.3604 |
## Table 5. Computational efficiency (batch size 1)
| Model | Params (M) | GFLOPs* | Keras CPU latency (ms) | TFLite FP32 (MB) | TFLite INT8 (MB) | INT8 latency (ms, median) | INT8 test accuracy (%) |
|---|---|---|---|---|---|---|---|
| proposed | 6.77 | 1.47 | 47.3 | nan | nan | nan | nan |

*Profiler FLOPs count multiplications and additions separately (≈ 2 × MACs). Hardware: x86_64 / Tesla T4.


## Per-class report, proposed model (seed 1)
```
              precision    recall  f1-score   support

     battery     0.9790    0.9929    0.9859       141
  biological     0.9799    0.9932    0.9865       147
 brown-glass     0.9468    0.9780    0.9622        91
   cardboard     0.9697    0.9624    0.9660       133
     clothes     0.9937    0.9862    0.9899       798
 green-glass     1.0000    0.9780    0.9889        91
       metal     0.9250    0.9569    0.9407       116
       paper     0.9675    0.9490    0.9582       157
     plastic     0.9339    0.8760    0.9040       129
       shoes     0.9635    0.9831    0.9732       295
       trash     0.9808    0.9903    0.9855       103
 white-glass     0.9237    0.9397    0.9316       116

    accuracy                         0.9724      2317
   macro avg     0.9636    0.9655    0.9644      2317
weighted avg     0.9725    0.9724    0.9723      2317

```