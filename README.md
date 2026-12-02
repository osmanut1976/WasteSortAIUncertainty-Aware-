# WasteSortingNet

Source code for **Edge-Deployable Intelligent Waste Sorting for Urban Sustainability: A Calibrated EfficientNetV2 Classifier with Uncertainty-Aware Routing**.

## Dataset

Garbage Classification: https://www.kaggle.com/datasets/mostafaabla/garbage-classification

Add this dataset to a Kaggle notebook or download it locally. The dataset is not redistributed here. Set `--data_dir` to the directory containing one subfolder per class. The script performs perceptual-hash deduplication and a stratified 70/15/15 split.

## Installation

```bash
pip install -r requirements.txt
```

The dependencies are inferred from the source code, not an archived experimental environment. Exact original package versions and dataset revision have not been confirmed.

## Training and evaluation

Example using the script defaults (adjust the dataset path to your actual Kaggle mount):

```bash
python waste_sorting_experiment.py --data_dir /kaggle/input/garbage-classification/garbage_classification --out_dir results --seeds 42 43 44 --split_seed 2026 --dedup phash
```

The pipeline includes the proposed model, baselines, ablations, calibration, ensemble uncertainty, Grad-CAM and TFLite conversion. It generates `results.json`, `split.json`, `tables.md`, weights and figures. This example has not been verified against the original run logs.

For a quick pipeline check (not a manuscript experiment):

```bash
python waste_sorting_experiment.py --data_dir DATA --out_dir quick --max_per_class 40 --img_size 128 --epochs_head 1 --epochs_ft 1 --seeds 42 --no_tflite
```

## Raspberry Pi benchmark

After generating the TFLite models, copy them and `bench_pi.py` to the device:

```bash
pip install numpy ai-edge-litert
python bench_pi.py proposed_int8.tflite effnetv2b0_int8.tflite mobilenetv3s_int8.tflite --threads 4 --runs 50
```

The benchmark writes `bench_results.json`. Model binaries and original experimental outputs are not included in this code-only package.

## License

The main script declares MIT. The repository owner should confirm licensing rights and add the corresponding LICENSE file before publication.
