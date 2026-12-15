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
| proposed | 97.45 | 96.62 | 96.83 | 96.71 | 0.970 | 0.970 | 1.11 | 96.76–98.10 |
| proposed-noCBAM | 97.07 | 96.18 | 96.18 | 96.17 | 0.965 | 0.965 | 1.58 | 96.33–97.76 |
| proposed-noFusion | 97.15 | 96.09 | 96.25 | 96.13 | 0.966 | 0.966 | 1.69 | 96.42–97.76 |
| proposed-CE | 96.89 | 95.82 | 95.96 | 95.86 | 0.963 | 0.963 | 1.50 | 96.07–97.58 |

## Table 3. Exact McNemar tests vs. proposed model (seed 1, test set)
| Comparison | Proposed right / other wrong | Proposed wrong / other right | p |
|---|---|---|---|
| proposed vs proposed-noCBAM | 17 | 8 | 0.1078 |
| proposed vs proposed-noFusion | 22 | 15 | 0.324 |
| proposed vs proposed-CE | 34 | 21 | 0.1048 |
## Table 5. Computational efficiency (batch size 1)
| Model | Params (M) | GFLOPs* | Keras CPU latency (ms) | TFLite FP32 (MB) | TFLite INT8 (MB) | INT8 latency (ms, median) | INT8 test accuracy (%) |
|---|---|---|---|---|---|---|---|
| proposed | 6.77 | 1.47 | 41.0 | nan | nan | nan | nan |

*Profiler FLOPs count multiplications and additions separately (≈ 2 × MACs). Hardware: x86_64 / NVIDIA A100-SXM4-80GB.


## Per-class report, proposed model (seed 1)
```
              precision    recall  f1-score   support

     battery     0.9789    0.9858    0.9823       141
  biological     0.9865    0.9932    0.9898       147
 brown-glass     0.9570    0.9780    0.9674        91
   cardboard     0.9766    0.9398    0.9579       133
     clothes     0.9949    0.9862    0.9906       798
 green-glass     0.9890    0.9890    0.9890        91
       metal     0.9180    0.9655    0.9412       116
       paper     0.9557    0.9618    0.9587       157
     plastic     0.9516    0.9147    0.9328       129
       shoes     0.9668    0.9864    0.9765       295
       trash     0.9709    0.9709    0.9709       103
 white-glass     0.9483    0.9483    0.9483       116

    accuracy                         0.9745      2317
   macro avg     0.9662    0.9683    0.9671      2317
weighted avg     0.9747    0.9745    0.9745      2317

```