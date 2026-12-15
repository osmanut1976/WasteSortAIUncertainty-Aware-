# WasteSortingNet

Source code and supporting materials for **Edge-Deployable Intelligent Waste Sorting for Urban Sustainability: A Calibrated EfficientNetV2 Classifier with Uncertainty-Aware Routing**.

## Repository contents

| path | content |
|---|---|
| `waste_sorting_experiment.py` | full pipeline: de-duplication, split, training, baselines, ablations, calibration, ensemble, uncertainty routing, Grad-CAM, TFLite conversion |
| `bench_pi.py` | Raspberry Pi latency benchmark for the INT8 TFLite models |
| `split/split.json` | the fixed stratified split (split seed 2026): class list and the train / val / test image paths after de-duplication |
| `results/s42A`, `s43A`, `s44A` | main runs, seeds 42, 43, 44: WasteSortingNet, EfficientNetV2-B0, ResNet50V2, MobileNetV3-Small and the ensemble |
| `results/s42B`, `s43B`, `s44B` | ablation runs, seeds 42, 43, 44: full model, without CBAM, without fusion, cross-entropy instead of focal loss |
| `pibench/` | INT8 TFLite models of seed 42 and the Raspberry Pi 4 benchmark results (`bench_results.json`) |

Each `results/<run>/` folder holds the original outputs of that run:

- `results.json`: arguments, software environment, test and validation metrics, training histories, bootstrap CIs, McNemar tests, per-class reports, ensemble and efficiency results
- `tables.md`: the tables generated from `results.json`
- `probs_test_<model>_s<seed>.npy`: softmax probabilities on the 2,317 test images, in the order of `split/split.json`
- `cm_*.png`, `curves_*.png`, `gradcam_proposed.png`, `risk_coverage_ensemble.png`: figures
- A runs only: `tflite_<model>.json` (FP32 and INT8 model size in MB) and `rep_paths_<model>.json` (the 200 training images used to calibrate INT8 quantization)

Seeds 42 and 43 and the main seed-44 run were trained on a Tesla T4 (Kaggle); the seed-44 ablation run (`s44B`) on an A100 (Colab Pro). All runs used TensorFlow 2.21.0, Keras 3 and Python 3.13. The `s44B` outputs store Colab image paths, but the split is the same as in `split/split.json`.

Model weights are not included because of their size (up to 238 MB).

## Where the paper's results come from

| paper | source |
|---|---|
| Table 1 (dataset after de-duplication) | `tables.md` of any run; `split/split.json` |
| Table 3 (model comparison) and Table 4 (McNemar tests) | `results/s4?A/results.json` |
| Table 5 (ablation) | `results/s4?B/results.json` |
| Table 6 and Figure 4 (ensemble, risk-coverage) | `results/s4?A/results.json`, `risk_coverage_ensemble.png` |
| Table 7 (efficiency) | `results/s4?A/results.json`, `tflite_*.json`, `pibench/bench_results.json` |
| Figure 2 (training curves) | `results/s4?A/curves_proposed_s4?.png` |
| Figure 3 (confusion matrix, three seeds pooled) | `results/s4?A/probs_test_proposed_s4?.npy` with the test labels in `split/split.json` |
| Figure 5 (Grad-CAM) | `results/s4?A/gradcam_proposed.png` |

## Dataset

Garbage Classification (12 classes): https://www.kaggle.com/datasets/mostafaabla/garbage-classification

The dataset is not redistributed here. Set `--data_dir` to the directory containing one subfolder per class. The script performs perceptual-hash de-duplication and the stratified 70/15/15 split.

## Installation

```bash
pip install -r requirements.txt
```

The experiments were run with TensorFlow 2.21.0, Keras 3 and Python 3.13.

## Training and evaluation

```bash
python waste_sorting_experiment.py --data_dir /kaggle/input/garbage-classification/garbage_classification --out_dir results_run --seeds 42 43 44 --split_seed 2026 --dedup phash
```

The script writes `results.json`, `split.json`, `tables.md`, weights, TFLite models and figures to `--out_dir`. GPU training is not bit-for-bit deterministic, so a rerun gives slightly different numbers (about 0.2 percentage points in mean accuracy).

Quick pipeline check (not a manuscript experiment):

```bash
python waste_sorting_experiment.py --data_dir DATA --out_dir quick --max_per_class 40 --img_size 128 --epochs_head 1 --epochs_ft 1 --seeds 42 --no_tflite
```

## Raspberry Pi benchmark

Copy the INT8 models from `pibench/` and `bench_pi.py` to the device:

```bash
pip install numpy ai-edge-litert
python bench_pi.py proposed_int8.tflite effnetv2b0_int8.tflite mobilenetv3s_int8.tflite --threads 4 --runs 50
```

The benchmark writes `bench_results.json`. The file in `pibench/` was transcribed from the terminal output of the run reported in the paper (Raspberry Pi 4 Model B, 4 threads, XNNPACK).

## License

MIT, see `LICENSE`.
