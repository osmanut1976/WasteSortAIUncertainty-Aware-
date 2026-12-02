#!/usr/bin/env python3
"""
Deep-learning intelligent waste sorting for urban sustainability
=================================================================
Reproducible experiment pipeline for the manuscript (free, open-source; runs on
Kaggle Notebooks or Google Colab free GPUs, or any machine with TensorFlow >= 2.13).

What it does (each step maps to a section of the revised manuscript):
  1. Scans an image-folder dataset (one sub-folder per class), removes exact /
     perceptual duplicates (prevents train-test leakage), and makes a fixed,
     stratified 70/15/15 split (Sec. 2.1).
  2. Trains the proposed model: EfficientNetV2-B0 + CBAM + multi-scale feature
     fusion, focal loss, two-phase transfer learning (Sec. 2.2-2.3).
  3. Trains baselines under the identical protocol: plain EfficientNetV2-B0,
     ResNet50V2, MobileNetV3-Small (Sec. 3.1).
  4. Runs an ablation study: -CBAM, -fusion, focal -> cross-entropy (Sec. 3.2).
  5. Repeats training over several seeds and reports mean +/- SD, plus
     bootstrap 95% CIs and exact McNemar tests on the test set (Sec. 3.1).
  6. Builds a weighted soft-voting ensemble whose weights are *optimised on the
     validation set* (not hand-set), computes normalised predictive entropy,
     selective-prediction (risk-coverage) and calibration (ECE) (Sec. 3.3).
  7. Grad-CAM maps for correct and incorrect test predictions (Sec. 3.4).
  8. Efficiency: parameters, FLOPs, Keras CPU latency, TFLite FP32 and full-INT8
     size / latency / test accuracy after quantisation (Sec. 3.5).
  9. Writes results.json, tables.md (paste-ready manuscript tables) and figures.

Usage examples
--------------
  # Kaggle: add dataset "mostafaabla/garbage-classification" to the notebook
  python waste_sorting_experiment.py \
      --data_dir /kaggle/input/garbage-classification/garbage_classification \
      --out_dir /kaggle/working/results --seeds 42 43 44

  # quick pipeline check (minutes, CPU): tiny subset, 1 epoch each phase
  python waste_sorting_experiment.py --data_dir DATA --out_dir quick \
      --max_per_class 40 --img_size 128 --epochs_head 1 --epochs_ft 1 --seeds 42

  # one seed per Kaggle session, then combine the three output folders
  python waste_sorting_experiment.py --merge results_s42 results_s43 results_s44 --out_dir results_all

  # benchmark an exported .tflite model on a Raspberry Pi / Jetson
  python waste_sorting_experiment.py --bench_tflite model_int8.tflite --img_size 224

Optional external (cross-dataset) test, e.g. TrashNet, with a label mapping:
  --external_dir /path/trashnet --external_map "glass=brown-glass|green-glass|white-glass"
  (classes not mapped are matched by identical folder name; images whose
   prediction falls in a merged group count as correct.)

Licence: MIT. No result in the manuscript should be reported unless produced by
this script (or an equivalent run) on the stated hardware.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import keras  # Keras 3 (bundled with TensorFlow >= 2.16; `pip install keras>=3` for older TF)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

SCRIPT_VERSION = "2026-11-16b"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------------------
# 1. Data: scan, de-duplicate, split
# ----------------------------------------------------------------------------
def scan_folder(root: Path, max_per_class: int | None = None, seed: int = 0):
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if not classes:
        sys.exit(f"No class sub-folders found in {root}")
    rng = np.random.default_rng(seed)
    paths, labels = [], []
    for ci, c in enumerate(classes):
        files = sorted(p for p in (root / c).rglob("*") if p.suffix.lower() in IMG_EXT)
        if max_per_class and len(files) > max_per_class:
            files = list(rng.choice(files, max_per_class, replace=False))
        paths += [str(p) for p in files]
        labels += [ci] * len(files)
    return np.array(paths), np.array(labels), classes


def deduplicate(paths, labels, mode: str):
    """Remove duplicate images so that copies cannot fall into both train and test.
    mode = 'none' | 'md5' (byte-identical) | 'phash' (perceptual, catches resized copies).
    Images duplicated across *different* classes are dropped entirely (label noise)."""
    if mode == "none":
        return paths, labels, {"removed": 0, "conflicting_label_groups": 0}
    keys = []
    if mode == "phash":
        try:
            import imagehash
            from PIL import Image
        except ImportError:
            print("imagehash not installed -> falling back to md5 (pip install imagehash)")
            mode = "md5"
    for p in paths:
        if mode == "phash":
            try:
                with Image.open(p) as im:
                    keys.append(str(imagehash.phash(im.convert("RGB"))))
            except Exception:
                keys.append("unreadable:" + p)
        else:
            import hashlib
            keys.append(hashlib.md5(Path(p).read_bytes()).hexdigest())
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    keep, conflicts = [], 0
    for k, idx in groups.items():
        if k.startswith("unreadable:"):
            continue
        if len(set(labels[idx])) > 1:
            conflicts += 1
            continue
        keep.append(idx[0])
    keep = np.array(sorted(keep))
    info = {"method": mode, "removed": int(len(paths) - len(keep)),
            "conflicting_label_groups": conflicts}
    return paths[keep], labels[keep], info


def split(paths, labels, seed, val=0.15, test=0.15):
    p_tr, p_tmp, y_tr, y_tmp = train_test_split(paths, labels, test_size=val + test,
                                                stratify=labels, random_state=seed)
    p_va, p_te, y_va, y_te = train_test_split(p_tmp, y_tmp, test_size=test / (val + test),
                                              stratify=y_tmp, random_state=seed)
    return (p_tr, y_tr), (p_va, y_va), (p_te, y_te)


def load_image(path, img_size):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (img_size, img_size), antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)


def augmentation(img_size):
    layers = [keras.layers.RandomFlip("horizontal"),
              keras.layers.RandomRotation(30 / 360, fill_mode="reflect"),
              keras.layers.RandomTranslation(0.2, 0.2, fill_mode="reflect"),
              keras.layers.RandomZoom(0.2, fill_mode="reflect"),
              keras.layers.RandomBrightness(0.2, value_range=(0, 255))]
    if hasattr(keras.layers, "RandomShear"):  # Keras >= 3.8
        layers.insert(3, keras.layers.RandomShear(x_factor=0.2, y_factor=0.2, fill_mode="reflect"))
    return keras.Sequential(layers, name="augment")


def make_ds(paths, labels, n_classes, img_size, batch, training, seed, cache=True):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, y: (load_image(p, img_size), tf.one_hot(y, n_classes)),
                num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()  # uint8 in RAM: ~2.3 GB for 15k images at 224 px
    if training:
        ds = ds.shuffle(min(len(paths), 4096), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch)
    # images stay in [0, 255]; each model normalises internally
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        aug = augmentation(img_size)
        ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0, 255), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# ----------------------------------------------------------------------------
# 2. Models
# ----------------------------------------------------------------------------
@keras.saving.register_keras_serializable(package="waste")
class CBAM(keras.layers.Layer):
    """Convolutional Block Attention Module (Woo et al., 2018): channel then spatial."""

    def __init__(self, ratio=8, kernel_size=7, **kw):
        super().__init__(**kw)
        self.ratio, self.kernel_size = ratio, kernel_size

    def build(self, input_shape):
        c = int(input_shape[-1])
        hidden = max(c // self.ratio, 1)
        self.fc1 = keras.layers.Dense(hidden, activation="relu", name="mlp_1")
        self.fc2 = keras.layers.Dense(c, name="mlp_2")
        self.conv = keras.layers.Conv2D(1, self.kernel_size, padding="same",
                                        activation="sigmoid", use_bias=False, name="spatial")
        self.fc1.build((None, c))
        self.fc2.build((None, hidden))
        self.conv.build((None, None, None, 2))
        self.c = c
        super().build(input_shape)

    def call(self, x):
        avg = keras.ops.mean(x, axis=(1, 2))
        mx = keras.ops.max(x, axis=(1, 2))
        mc = keras.ops.sigmoid(self.fc2(self.fc1(avg)) + self.fc2(self.fc1(mx)))   # Eq. (1)
        x = x * keras.ops.reshape(mc, (-1, 1, 1, self.c))                          # F'
        s = keras.ops.concatenate([keras.ops.mean(x, axis=-1, keepdims=True),
                                   keras.ops.max(x, axis=-1, keepdims=True)], axis=-1)
        return x * self.conv(s)                                                    # Eq. (2)-(3)

    def get_config(self):
        return {**super().get_config(), "ratio": self.ratio, "kernel_size": self.kernel_size}


def head(x, n_classes, l2, dropout, units=256):
    reg = keras.regularizers.l2(l2)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.Dense(units, activation="relu", kernel_regularizer=reg)(x)
    x = keras.layers.Dropout(dropout / 2)(x)
    return keras.layers.Dense(n_classes, activation="softmax", kernel_regularizer=reg,
                              dtype="float32", name="probs")(x)


def build_model(kind, n_classes, img_size, weights, l2=1e-3, dropout=0.4,
                use_cbam=True, use_fusion=True, cbam_ratio=8):
    """Returns (model, backbone_layers). Inputs are float images in [0, 255]."""
    shape = (img_size, img_size, 3)
    if kind in ("proposed", "effnetv2b0"):
        base = keras.applications.EfficientNetV2B0(include_top=False, weights=weights,
                                                   input_shape=shape, include_preprocessing=True)
        top = base.get_layer("top_activation").output
        if kind == "proposed" and use_cbam:
            top = CBAM(cbam_ratio, 7, name="cbam")(top)
        feats = [keras.layers.GlobalAveragePooling2D(name="gap_top")(top)]
        if kind == "proposed" and use_fusion:     # multi-scale fusion: stride-16 and stride-32 stages
            for ln in ("block5e_add", "block6h_add"):
                f = base.get_layer(ln).output
                f = keras.layers.Conv2D(128, 1, activation="swish", name=f"proj_{ln}")(f)
                feats.append(keras.layers.GlobalAveragePooling2D(name=f"gap_{ln}")(f))
        x = keras.layers.Concatenate(name="fusion")(feats) if len(feats) > 1 else feats[0]
        model = keras.Model(base.input, head(x, n_classes, l2, dropout), name=kind)
        return model, base.layers
    inp = keras.Input(shape)
    if kind == "resnet50v2":
        base = keras.applications.ResNet50V2(include_top=False, weights=weights, input_shape=shape)
        x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)     # ResNetV2 expects [-1, 1]
    elif kind == "mobilenetv3s":
        base = keras.applications.MobileNetV3Small(include_top=False, weights=weights,
                                                   input_shape=shape, include_preprocessing=True)
        x = inp
    else:
        raise ValueError(kind)
    x = keras.layers.GlobalAveragePooling2D()(base(x))
    return keras.Model(inp, head(x, n_classes, l2, dropout), name=kind), base.layers


def focal_loss(alpha, gamma=2.0, n_classes=None):
    """Multi-class focal loss (Lin et al., 2017), Eq. (4). alpha: scalar or per-class vector."""
    a = np.full(n_classes, alpha, np.float32) if np.isscalar(alpha) else np.asarray(alpha, np.float32)
    a = keras.ops.convert_to_tensor(a)

    def loss(y_true, y_pred):
        y_pred = keras.ops.clip(y_pred, 1e-7, 1 - 1e-7)
        w = a * keras.ops.power(1.0 - y_pred, gamma)
        return keras.ops.sum(-y_true * w * keras.ops.log(y_pred), axis=-1)
    loss.__name__ = "focal_loss"
    return loss


def set_backbone_trainable(backbone_layers, n_unfreeze):
    """Freeze everything, then unfreeze the last n backbone layers (BatchNorm stays frozen)."""
    for l in backbone_layers:
        l.trainable = False
    if n_unfreeze > 0:
        for l in backbone_layers[-n_unfreeze:]:
            if not isinstance(l, keras.layers.BatchNormalization):
                l.trainable = True


def train(model, backbone_layers, loss, train_ds, val_ds, args, tag, out):
    hist = {}
    t0 = time.time()
    # phase 1: frozen backbone, train the head (and CBAM / fusion projections)
    set_backbone_trainable(backbone_layers, 0)
    model.compile(keras.optimizers.Adam(args.lr_head), loss=loss, metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, verbose=2)
    # phase 2: selective fine-tuning of the last part of the backbone
    n_bb = len(backbone_layers)
    n_unfreeze = args.ft_layers if args.ft_layers is not None else int(round(args.ft_fraction * n_bb))
    set_backbone_trainable(backbone_layers, n_unfreeze)
    model.compile(keras.optimizers.Adam(args.lr_ft, beta_1=0.9, beta_2=0.999, epsilon=1e-7),
                  loss=loss, metrics=["accuracy"])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                         restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7)]
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_ft, callbacks=cbs, verbose=2)
    for k in h1.history:
        hist[k] = list(map(float, h1.history[k])) + list(map(float, h2.history.get(k, [])))
    hist["phase1_epochs"] = len(h1.history["loss"])
    hist["train_time_s"] = time.time() - t0
    hist["backbone_layers"] = n_bb
    hist["unfrozen_layers"] = n_unfreeze
    hist["trainable_params"] = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    plot_history(hist, out / f"curves_{tag}.png", tag)
    return hist


# ----------------------------------------------------------------------------
# 3. Metrics and statistics
# ----------------------------------------------------------------------------
def metrics(y, prob):
    pred = prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "precision_macro": p, "recall_macro": r,
            "f1_macro": f, "f1_weighted": f1_score(y, pred, average="weighted"),
            "kappa": cohen_kappa_score(y, pred), "mcc": matthews_corrcoef(y, pred),
            "ece": ece(y, prob), "nll": float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1))))}


def bootstrap_ci(y, prob, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    pred = prob.argmax(1)
    stats = {"accuracy": [], "f1_macro": [], "mcc": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        stats["accuracy"].append(accuracy_score(y[i], pred[i]))
        stats["f1_macro"].append(f1_score(y[i], pred[i], average="macro"))
        stats["mcc"].append(matthews_corrcoef(y[i], pred[i]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def mcnemar(y, prob_a, prob_b):
    a, b = prob_a.argmax(1) == y, prob_b.argmax(1) == y
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_exact": float(p)}


def ece(y, prob, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def norm_entropy(prob):
    k = prob.shape[1]
    return -np.sum(prob * np.log(np.clip(prob, 1e-12, 1)), 1) / np.log(k)   # Eq. (6)


def optimise_weights(val_probs: list, y_val, step=0.05):
    """Grid search on the simplex; objective = macro-F1 on validation, tie-break by NLL."""
    m = len(val_probs)
    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    best = (-1, 1e9, None)
    for w in itertools.product(grid, repeat=m - 1):
        last = 1 - sum(w)
        if last < -1e-9:
            continue
        w = np.array(list(w) + [max(last, 0.0)])
        p = sum(wi * pi for wi, pi in zip(w, val_probs))
        f = f1_score(y_val, p.argmax(1), average="macro")
        nll = -np.mean(np.log(np.clip(p[np.arange(len(y_val)), y_val], 1e-12, 1)))
        if f > best[0] + 1e-9 or (abs(f - best[0]) <= 1e-9 and nll < best[1]):
            best = (f, nll, w)
    return best[2]


def selective(y, prob, h, tau):
    keep = h <= tau
    cov = keep.mean()
    acc = (prob.argmax(1)[keep] == y[keep]).mean() if keep.any() else float("nan")
    return float(cov), float(acc)


def choose_tau(y_val, p_val, target_acc):
    h = norm_entropy(p_val)
    best = 0.0
    for tau in np.unique(np.round(h, 4)):
        cov, acc = selective(y_val, p_val, h, tau)
        if acc >= target_acc:
            best = max(best, tau)
    return float(best)


# ----------------------------------------------------------------------------
# 4. Plots
# ----------------------------------------------------------------------------
def plot_history(h, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for i, k in enumerate(("loss", "accuracy")):
        ax[i].plot(h[k], label="train")
        ax[i].plot(h["val_" + k], label="validation")
        ax[i].axvline(h["phase1_epochs"] - 0.5, ls="--", c="grey", lw=0.8)
        ax[i].set_xlabel("epoch"); ax[i].set_ylabel(k); ax[i].legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_cm(y, pred, classes, path, title):
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.6 * len(classes) + 3, 0.6 * len(classes) + 2.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_risk_coverage(y, prob, path):
    h = norm_entropy(prob)
    taus = np.linspace(0, 1, 101)
    pts = [selective(y, prob, h, t) for t in taus]
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.plot([c for c, _ in pts], [a for _, a in pts])
    ax.set_xlabel("Coverage (fraction auto-sorted)"); ax.set_ylabel("Accuracy on retained")
    ax.set_title("Entropy-based selective prediction"); fig.tight_layout()
    fig.savefig(path, dpi=200); plt.close(fig)


def gradcam(model, images, class_idx, layer="cbam"):
    target = model.get_layer(layer).output if layer in [l.name for l in model.layers] \
        else model.get_layer("top_activation").output
    gm = keras.Model(model.inputs, [target, model.output])
    x = tf.convert_to_tensor(images, tf.float32)
    with tf.GradientTape() as tape:
        A, out = gm(x, training=False)
        score = tf.gather(out, class_idx, axis=1, batch_dims=1)
    g = tape.gradient(score, A)
    alpha = tf.reduce_mean(g, axis=(1, 2), keepdims=True)                 # Eq. (7)
    cam = tf.nn.relu(tf.reduce_sum(alpha * A, axis=-1)).numpy()           # Eq. (8)
    cam = cam / (cam.max(axis=(1, 2), keepdims=True) + 1e-8)
    return cam


def plot_gradcam(model, paths, y, prob, classes, img_size, path, n=8):
    pred = prob.argmax(1)
    right = np.where(pred == y)[0][: n // 2]
    wrong = np.where(pred != y)[0][: n - len(right)]
    idx = np.concatenate([right, wrong]).astype(int)
    if len(idx) == 0:
        return
    imgs = np.stack([load_image(paths[i], img_size).numpy() for i in idx]).astype(np.float32)
    cams = gradcam(model, imgs, pred[idx])
    fig, ax = plt.subplots(2, len(idx), figsize=(2.2 * len(idx), 4.6))
    ax = np.array(ax).reshape(2, -1)
    for j, i in enumerate(idx):
        cam = tf.image.resize(cams[j][..., None], (img_size, img_size)).numpy()[..., 0]
        ax[0, j].imshow(imgs[j].astype(np.uint8)); ax[0, j].axis("off")
        ax[0, j].set_title(f"T:{classes[y[i]]}\nP:{classes[pred[i]]}", fontsize=7,
                           color="green" if pred[i] == y[i] else "red")
        ax[1, j].imshow(imgs[j].astype(np.uint8)); ax[1, j].imshow(cam, cmap="jet", alpha=0.45)
        ax[1, j].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------
# 5. Efficiency: FLOPs, latency, TFLite
# ----------------------------------------------------------------------------
def count_flops(model, img_size):
    """Total float ops for one 1xHxWx3 image (TF profiler counts mul and add separately,
    i.e. FLOPs ~= 2 x MACs). Returns None if the profiler is unavailable."""
    try:
        from tensorflow.python.framework.convert_to_constants import \
            convert_variables_to_constants_v2_as_graph
        fn = tf.function(lambda x: model(x, training=False))
        cf = fn.get_concrete_function(tf.TensorSpec([1, img_size, img_size, 3], tf.float32))
        _, gd = convert_variables_to_constants_v2_as_graph(cf)
        with tf.Graph().as_default() as g:
            tf.graph_util.import_graph_def(gd, name="")
            opts = (tf.compat.v1.profiler.ProfileOptionBuilder(
                tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()).with_empty_output().build())
            info = tf.compat.v1.profiler.profile(graph=g, run_meta=tf.compat.v1.RunMetadata(),
                                                 cmd="op", options=opts)
        return int(info.total_float_ops)
    except Exception as e:  # noqa: BLE001
        print("FLOPs count skipped:", e)
        return None


def keras_latency(model, img_size, runs=50):
    x = tf.random.uniform((1, img_size, img_size, 3), 0, 255)
    f = tf.function(lambda t: model(t, training=False))
    for _ in range(5):
        f(x)
    t = []
    for _ in range(runs):
        s = time.perf_counter(); f(x).numpy(); t.append(time.perf_counter() - s)
    return float(np.median(t) * 1000)


def convert_saved_model(sm, out, rep_paths, img_size, tag):
    """FP32 and full-INT8 TFLite conversion of an exported SavedModel."""
    res = {}
    conv = tf.lite.TFLiteConverter.from_saved_model(str(sm))
    fp32 = conv.convert()
    (out / f"{tag}_fp32.tflite").write_bytes(fp32)
    res["fp32_mb"] = len(fp32) / 2**20

    def rep():
        for p in rep_paths:
            yield [load_image(p, img_size).numpy()[None].astype(np.float32)]
    conv = tf.lite.TFLiteConverter.from_saved_model(str(sm))
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8          # camera frames are uint8
    conv.inference_output_type = tf.float32
    try:
        int8 = conv.convert()
    except Exception as e:  # noqa: BLE001  some ops may lack INT8 kernels
        print("Full-INT8 conversion failed, retrying with float fallback:", e)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
                                          tf.lite.OpsSet.TFLITE_BUILTINS]
        conv.inference_input_type = tf.float32
        int8 = conv.convert()
    (out / f"{tag}_int8.tflite").write_bytes(int8)
    res["int8_mb"] = len(int8) / 2**20
    return res


def export_tflite(model, out, rep_paths, img_size, tag):
    """Exports a SavedModel, then converts it in a separate Python process: the TFLite
    converter can crash natively after several models in one process, which would
    otherwise kill the whole experiment."""
    import subprocess
    sm = out / f"saved_model_{tag}"
    try:
        model.export(str(sm), verbose=False)
    except TypeError:
        model.export(str(sm))
    rp = out / f"rep_paths_{tag}.json"
    rp.write_text(json.dumps([str(p) for p in rep_paths]))
    cmd = [sys.executable, os.path.abspath(__file__), "--convert_saved_model", str(sm),
           "--out_dir", str(out), "--img_size", str(img_size), "--tag", tag, "--rep_paths", str(rp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    res_file = out / f"tflite_{tag}.json"
    if r.returncode != 0 or not res_file.exists():
        raise RuntimeError(f"conversion subprocess failed (code {r.returncode}): {r.stderr[-800:]}")
    return json.loads(res_file.read_text())



def make_interpreter(path, threads=None, prefer_runtime=False):
    """Create a TFLite/LiteRT interpreter. If the default XNNPACK CPU delegate cannot
    prepare the model (seen with INT8 MobileNetV3 hard-swish layers), retry with the
    built-in kernels only. Returns (interpreter, used_xnnpack)."""
    candidates = []
    if prefer_runtime:
        try:
            from ai_edge_litert.interpreter import Interpreter, OpResolverType
            candidates.append((Interpreter, OpResolverType))
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter, OpResolverType
                candidates.append((Interpreter, OpResolverType))
            except ImportError:
                pass
    candidates.append((tf.lite.Interpreter, tf.lite.experimental.OpResolverType))
    last = None
    for Interp, ORT in candidates:
        for use_xnn in (True, False):
            try:
                kw = {} if use_xnn else {"experimental_op_resolver_type": ORT.BUILTIN_WITHOUT_DEFAULT_DELEGATES}
                it = Interp(model_path=str(path), num_threads=threads, **kw)
                it.allocate_tensors()
                # delegates are applied lazily at the first invoke(), so run one dummy inference
                d = it.get_input_details()[0]
                it.set_tensor(d["index"], np.zeros(d["shape"], dtype=d["dtype"]))
                it.invoke()
                return it, use_xnn
            except Exception as e:  # noqa: BLE001
                last = e
    raise RuntimeError(f"could not load {path}: {last}")

def tflite_run(path, paths, img_size, threads=None):
    interp, _ = make_interpreter(path, threads)
    i_det, o_det = interp.get_input_details()[0], interp.get_output_details()[0]
    probs = []
    for p in paths:
        x = load_image(p, img_size).numpy()[None].astype(i_det["dtype"])
        interp.set_tensor(i_det["index"], x); interp.invoke()
        out = interp.get_tensor(o_det["index"])[0].astype(np.float32)
        if o_det["dtype"] != np.float32:
            s, z = o_det["quantization"]; out = (out - z) * s
        probs.append(out)
    return np.array(probs)


def tflite_latency(path, img_size, runs=50, threads=None):
    interp, used_xnn = make_interpreter(path, threads, prefer_runtime=True)
    if not used_xnn:
        print(f"Note: {Path(path).name} runs without the XNNPACK delegate (built-in kernels).")
    d = interp.get_input_details()[0]
    x = np.random.randint(0, 255, (1, img_size, img_size, 3)).astype(d["dtype"])
    for _ in range(5):
        interp.set_tensor(d["index"], x); interp.invoke()
    t = []
    for _ in range(runs):
        s = time.perf_counter(); interp.set_tensor(d["index"], x); interp.invoke()
        t.append(time.perf_counter() - s)
    return float(np.median(t) * 1000), float(np.percentile(t, 95) * 1000)


# ----------------------------------------------------------------------------
# 6. Tables
# ----------------------------------------------------------------------------
def fmt(ms, k, pct=True):
    v = np.array([m[k] for m in ms]) * (100 if pct else 1)
    d = 2 if pct else 3
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}"


def write_tables(R, path):
    L = []
    s = R["dataset"]
    L += ["## Table 1. Dataset after de-duplication and split",
          "| Class | Train | Validation | Test | Total |", "|---|---|---|---|---|"]
    for c, row in s["per_class"].items():
        L.append(f"| {c} | {row[0]} | {row[1]} | {row[2]} | {sum(row)} |")
    L.append(f"| **Total** | {s['n_train']} | {s['n_val']} | {s['n_test']} | "
             f"{s['n_train'] + s['n_val'] + s['n_test']} |")
    L.append(f"\nDuplicates removed: {s['dedup']['removed']} "
             f"({s['dedup'].get('method', 'none')}); cross-label duplicate groups dropped: "
             f"{s['dedup']['conflicting_label_groups']}.\n")

    n_seeds = len(R["seeds"])
    L += [f"## Table 2. Test-set performance (mean ± SD over {n_seeds} seed(s); %, except κ and MCC)",
          "| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | κ | MCC | ECE | Acc. 95% CI (seed 1) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, ms in R["test_metrics"].items():
        ci = R["bootstrap_ci"].get(name, {}).get("accuracy")
        cis = f"{100*ci[0]:.2f}–{100*ci[1]:.2f}" if ci else "–"
        L.append(f"| {name} | {fmt(ms,'accuracy')} | {fmt(ms,'precision_macro')} | "
                 f"{fmt(ms,'recall_macro')} | {fmt(ms,'f1_macro')} | {fmt(ms,'kappa',False)} | "
                 f"{fmt(ms,'mcc',False)} | {fmt(ms,'ece')} | {cis} |")
    if R.get("mcnemar"):
        L += ["\n## Table 3. Exact McNemar tests vs. proposed model (seed 1, test set)",
              "| Comparison | Proposed right / other wrong | Proposed wrong / other right | p |",
              "|---|---|---|---|"]
        for k, v in R["mcnemar"].items():
            L.append(f"| proposed vs {k} | {v['a_right_b_wrong']} | {v['a_wrong_b_right']} | {v['p_exact']:.4g} |")
    if R.get("ensemble"):
        e = R["ensemble"]
        L += ["\n## Table 4. Ensemble and uncertainty-aware sorting (seed 1, test set)",
              "| Setting | Weights | Accuracy | Macro-F1 | MCC | ECE |", "|---|---|---|---|---|---|"]
        for k in ("fixed_weights", "optimised_weights"):
            m = e[k]["metrics"]
            L.append(f"| {k.replace('_', ' ')} | {e[k]['weights']} | {100*m['accuracy']:.2f} | "
                     f"{100*m['f1_macro']:.2f} | {m['mcc']:.3f} | {100*m['ece']:.2f} |")
        sp = e["selective"]
        L.append(f"\nEntropy threshold τ = {sp['tau']:.3f} (chosen on validation for ≥{100*sp['target']:.1f}% "
                 f"accuracy): test coverage {100*sp['coverage']:.1f}%, accuracy on auto-sorted items "
                 f"{100*sp['accuracy']:.2f}%, items routed to manual check {100*(1-sp['coverage']):.1f}%.\n")
    if R.get("efficiency"):
        L += ["## Table 5. Computational efficiency (batch size 1)",
              "| Model | Params (M) | GFLOPs* | Keras CPU latency (ms) | TFLite FP32 (MB) | TFLite INT8 (MB) "
              "| INT8 latency (ms, median) | INT8 test accuracy (%) |", "|---|---|---|---|---|---|---|---|"]
        for k, v in R["efficiency"].items():
            g = f"{v['flops']/1e9:.2f}" if v.get("flops") else "–"
            L.append(f"| {k} | {v['params']/1e6:.2f} | {g} | {v['keras_cpu_ms']:.1f} | "
                     f"{v.get('fp32_mb', float('nan')):.2f} | {v.get('int8_mb', float('nan')):.2f} | "
                     f"{v.get('int8_ms', float('nan')):.1f} | "
                     f"{100*v['int8_acc'] if v.get('int8_acc') is not None else float('nan'):.2f} |")
        no_x = [k for k, v in R["efficiency"].items() if v.get("int8_xnnpack") is False]
        if no_x:
            L.append(f"\nINT8 latency for {', '.join(no_x)} was measured without the XNNPACK delegate "
                     "(XNNPACK could not prepare the model), so it is not directly comparable.")
        L.append("\n*Profiler FLOPs count multiplications and additions separately (≈ 2 × MACs). "
                 f"Hardware: {R['env']['cpu']} / {R['env']['gpu']}.\n")
    if R.get("external"):
        L += ["## Table 6. Cross-dataset test (no re-training)",
              "| Model | External dataset | n | Accuracy | Macro-F1 |", "|---|---|---|---|---|"]
        for k, v in R["external"].items():
            L.append(f"| {k} | {v['name']} | {v['n']} | {100*v['accuracy']:.2f} | {100*v['f1_macro']:.2f} |")
    L += ["\n## Per-class report, proposed model (seed 1)", "```", R.get("class_report", ""), "```"]
    Path(path).write_text("\n".join(L), encoding="utf-8")



def merge_results(dirs, out):
    """Combine runs made in separate sessions (e.g. one seed per Kaggle session).
    Per-seed metrics are pooled for mean +/- SD; single-run analyses (bootstrap CI,
    McNemar, ensemble, efficiency, Grad-CAM) are taken from the first directory."""
    rs = [json.load(open(Path(d) / "results.json")) for d in dirs]
    R = rs[0]
    seen = {(name, sd) for name, ms in R["test_metrics"].items() for sd in R["seeds"][:len(ms)]}
    for r in rs[1:]:
        if r["classes"] != R["classes"] or r["dataset"]["n_test"] != R["dataset"]["n_test"]:
            sys.exit(f"Incompatible runs: classes or split differ ({r['args']['out_dir']})")
        for name in r["test_metrics"]:
            for i, sd in enumerate(r["seeds"]):
                if (name, sd) in seen or i >= len(r["test_metrics"][name]):
                    continue          # same model and seed already present (session split by model)
                seen.add((name, sd))
                R["test_metrics"].setdefault(name, []).append(r["test_metrics"][name][i])
                R["val_metrics"].setdefault(name, []).append(r["val_metrics"][name][i])
        R["seeds"] = sorted(set(R["seeds"]) | set(r["seeds"]))
        R["histories"].update(r["histories"])
        for k in ("ensemble", "mcnemar", "efficiency", "class_report"):
            if not R.get(k) and r.get(k):
                R[k] = r[k]
        for name, ci in r.get("bootstrap_ci", {}).items():
            R.setdefault("bootstrap_ci", {}).setdefault(name, ci)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(out / "results.json", "w"), indent=1, default=float)
    write_tables(R, out / "tables.md")
    print(f"Merged {len(dirs)} runs (seeds {R['seeds']}) -> {out.resolve()}")

# ----------------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------------
def parse():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data_dir"); a.add_argument("--out_dir", default="results")
    a.add_argument("--img_size", type=int, default=224); a.add_argument("--batch", type=int, default=32)
    a.add_argument("--epochs_head", type=int, default=10); a.add_argument("--epochs_ft", type=int, default=50)
    a.add_argument("--patience", type=int, default=15)
    a.add_argument("--lr_head", type=float, default=1e-3); a.add_argument("--lr_ft", type=float, default=1e-4)
    a.add_argument("--ft_fraction", type=float, default=0.3,
                   help="fraction of backbone layers unfrozen in phase 2 (ignored if --ft_layers given)")
    a.add_argument("--ft_layers", type=int, default=None)
    a.add_argument("--l2", type=float, default=1e-3); a.add_argument("--dropout", type=float, default=0.4)
    a.add_argument("--focal_alpha", default="balanced",
                   help="'balanced' (inverse class frequency, normalised) or a float such as 0.25")
    a.add_argument("--focal_gamma", type=float, default=2.0)
    a.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a.add_argument("--split_seed", type=int, default=2026)
    a.add_argument("--weights", default="imagenet", help="'imagenet' or 'none' (debug only)")
    a.add_argument("--models", nargs="+", default=["proposed", "effnetv2b0", "resnet50v2", "mobilenetv3s"])
    a.add_argument("--no_ablation", action="store_true")
    a.add_argument("--dedup", default="phash", choices=["none", "md5", "phash"])
    a.add_argument("--max_per_class", type=int, default=None)
    a.add_argument("--target_acc", type=float, default=0.99,
                   help="accuracy required on auto-sorted items when choosing the entropy threshold")
    a.add_argument("--no_tflite", action="store_true")
    a.add_argument("--external_dir", default=None); a.add_argument("--external_map", default="")
    a.add_argument("--no_cache", action="store_true")
    a.add_argument("--bench_tflite", default=None, help="only benchmark this .tflite file and exit")
    a.add_argument("--threads", type=int, default=None)
    a.add_argument("--merge", nargs="+", default=None,
                   help="combine results.json from several output folders (one per seed) into --out_dir")
    # internal: used by export_tflite's subprocess
    a.add_argument("--convert_saved_model", default=None, help=argparse.SUPPRESS)
    a.add_argument("--tag", default=None, help=argparse.SUPPRESS)
    a.add_argument("--rep_paths", default=None, help=argparse.SUPPRESS)
    return a.parse_args()


def main():
    args = parse()
    print(f"waste_sorting_experiment.py version {SCRIPT_VERSION}")
    if args.merge:
        merge_results(args.merge, args.out_dir)
        return
    if args.bench_tflite:
        med, p95 = tflite_latency(args.bench_tflite, args.img_size, threads=args.threads)
        print(json.dumps({"model": args.bench_tflite, "median_ms": med, "p95_ms": p95,
                          "machine": platform.platform(), "threads": args.threads}, indent=2))
        return
    if args.convert_saved_model:
        out = Path(args.out_dir)
        res = convert_saved_model(args.convert_saved_model, out, json.loads(Path(args.rep_paths).read_text()),
                                  args.img_size, args.tag)
        (out / f"tflite_{args.tag}.json").write_text(json.dumps(res))
        return
    if not args.data_dir:
        sys.exit("--data_dir is required")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    weights = None if args.weights.lower() == "none" else args.weights
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    R = {"args": vars(args), "seeds": args.seeds,
         "env": {"tf": tf.__version__, "python": platform.python_version(),
                 "cpu": platform.processor() or platform.machine(),
                 "gpu": tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
                 if gpus else "none"}}

    # ---- data
    paths, labels, classes = scan_folder(Path(args.data_dir), args.max_per_class, args.split_seed)
    n_raw = len(paths)
    paths, labels, dd = deduplicate(paths, labels, args.dedup)
    print(f"{n_raw} images, {len(classes)} classes; duplicates removed: {dd['removed']}")
    (tr, ytr), (va, yva), (te, yte) = split(paths, labels, args.split_seed)
    K = len(classes)
    R["classes"] = classes
    R["dataset"] = {"n_raw": n_raw, "dedup": dd, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                    "per_class": {c: [int((ytr == i).sum()), int((yva == i).sum()), int((yte == i).sum())]
                                  for i, c in enumerate(classes)}}
    json.dump({"classes": classes, "train": tr.tolist(), "val": va.tolist(), "test": te.tolist()},
              open(out / "split.json", "w"))
    cache = not args.no_cache
    if args.focal_alpha == "balanced":
        freq = np.bincount(ytr, minlength=K) / len(ytr)
        alpha = (1 / freq) / (1 / freq).sum() * K * 0.25   # mean alpha = 0.25
    else:
        alpha = float(args.focal_alpha)
    R["focal_alpha"] = np.atleast_1d(alpha).round(4).tolist()

    variants = [(m, {}) for m in args.models]
    if "proposed" in args.models and not args.no_ablation:
        variants += [("proposed-noCBAM", {"use_cbam": False}),
                     ("proposed-noFusion", {"use_fusion": False}),
                     ("proposed-CE", {"loss": "ce"})]

    R["test_metrics"], R["val_metrics"], R["histories"], R["bootstrap_ci"] = {}, {}, {}, {}
    probs_val, probs_test, first_models = {}, {}, {}

    for si, seed in enumerate(args.seeds):
        for name, opt in variants:
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)
            kind = name.split("-")[0]
            print(f"\n=== seed {seed} | {name} ===")
            model, bb = build_model(kind, K, args.img_size, weights, args.l2, args.dropout,
                                    use_cbam=opt.get("use_cbam", True), use_fusion=opt.get("use_fusion", True))
            loss = ("categorical_crossentropy" if opt.get("loss") == "ce" or kind != "proposed"
                    else focal_loss(alpha, args.focal_gamma, K))
            train_ds = make_ds(tr, ytr, K, args.img_size, args.batch, True, seed, cache)
            val_ds = make_ds(va, yva, K, args.img_size, args.batch, False, seed, cache)
            test_ds = make_ds(te, yte, K, args.img_size, args.batch, False, seed, cache)
            tag = f"{name}_s{seed}"
            hist = train(model, bb, loss, train_ds, val_ds, args, tag, out)
            pv = model.predict(val_ds, verbose=0); pt = model.predict(test_ds, verbose=0)
            R["histories"][tag] = hist
            R["val_metrics"].setdefault(name, []).append(metrics(yva, pv))
            R["test_metrics"].setdefault(name, []).append(metrics(yte, pt))
            np.save(out / f"probs_test_{tag}.npy", pt)
            if si == 0:
                probs_val[name], probs_test[name] = pv, pt
                R["bootstrap_ci"][name] = bootstrap_ci(yte, pt)
                plot_cm(yte, pt.argmax(1), classes, out / f"cm_{name}.png", name)
                model.save_weights(out / f"{name}.weights.h5")
                if name in args.models:
                    first_models[name] = model
            json.dump(R, open(out / "results.json", "w"), indent=1, default=float)

    # ---- statistics vs proposed
    if "proposed" in probs_test:
        R["mcnemar"] = {k: mcnemar(yte, probs_test["proposed"], v)
                        for k, v in probs_test.items() if k != "proposed"}
        R["class_report"] = classification_report(yte, probs_test["proposed"].argmax(1),
                                                  target_names=classes, digits=4)

    # ---- ensemble + uncertainty (proposed, ResNet50V2, MobileNetV3-Small)
    members = [m for m in ("proposed", "resnet50v2", "mobilenetv3s") if m in probs_val]
    if len(members) >= 2:
        fixed = np.array([0.5, 0.3, 0.2][: len(members)]); fixed /= fixed.sum()
        w_opt = optimise_weights([probs_val[m] for m in members], yva)
        ens = {}
        for key, w in (("fixed_weights", fixed), ("optimised_weights", w_opt)):
            pt = sum(wi * probs_test[m] for wi, m in zip(w, members))
            ens[key] = {"members": members, "weights": [round(float(x), 2) for x in w], "metrics": metrics(yte, pt)}
        pv_e = sum(wi * probs_val[m] for wi, m in zip(w_opt, members))
        pt_e = sum(wi * probs_test[m] for wi, m in zip(w_opt, members))
        tau = choose_tau(yva, pv_e, args.target_acc)
        cov, acc = selective(yte, pt_e, norm_entropy(pt_e), tau)
        ens["selective"] = {"tau": tau, "target": args.target_acc, "coverage": cov, "accuracy": acc}
        R["ensemble"] = ens
        plot_cm(yte, pt_e.argmax(1), classes, out / "cm_ensemble.png", "Ensemble")
        plot_risk_coverage(yte, pt_e, out / "risk_coverage_ensemble.png")
        R["mcnemar"]["ensemble(opt)"] = mcnemar(yte, probs_test["proposed"], pt_e) if "proposed" in probs_test else None

    # ---- Grad-CAM
    if "proposed" in first_models:
        plot_gradcam(first_models["proposed"], te, yte, probs_test["proposed"], classes,
                     args.img_size, out / "gradcam_proposed.png")

    # ---- efficiency
    R["efficiency"] = {}
    rep_paths = list(np.random.default_rng(0).choice(tr, min(200, len(tr)), replace=False))
    for name, model in first_models.items():
        e = {"params": int(model.count_params()), "flops": count_flops(model, args.img_size),
             "keras_cpu_ms": None}
        with tf.device("/CPU:0"):
            e["keras_cpu_ms"] = keras_latency(model, args.img_size)
        if not args.no_tflite and name in ("proposed", "mobilenetv3s", "effnetv2b0"):
            try:
                e.update(export_tflite(model, out, rep_paths, args.img_size, name))
                e["int8_ms"], e["int8_p95_ms"] = tflite_latency(out / f"{name}_int8.tflite", args.img_size,
                                                                threads=args.threads)
                e["int8_xnnpack"] = make_interpreter(out / f"{name}_int8.tflite")[1]
                pq = tflite_run(out / f"{name}_int8.tflite", te, args.img_size)
                e["int8_acc"] = float(accuracy_score(yte, pq.argmax(1)))
                e["int8_f1_macro"] = float(f1_score(yte, pq.argmax(1), average="macro"))
            except Exception as ex:  # noqa: BLE001
                print(f"TFLite export failed for {name}: {ex}")
        R["efficiency"][name] = e

    # ---- optional cross-dataset test
    if args.external_dir and "proposed" in first_models:
        ep, ey_names = [], []
        for c in sorted(d.name for d in Path(args.external_dir).iterdir() if d.is_dir()):
            fs = [str(p) for p in (Path(args.external_dir) / c).rglob("*") if p.suffix.lower() in IMG_EXT]
            ep += fs; ey_names += [c] * len(fs)
        mapping = {}
        for item in filter(None, args.external_map.split(",")):
            k, v = item.split("="); mapping[k.strip()] = [s.strip() for s in v.split("|")]
        R["external"] = {}
        for name, model in first_models.items():
            ds = make_ds(np.array(ep), np.zeros(len(ep), int), K, args.img_size, args.batch, False, 0, False)
            pred = model.predict(ds, verbose=0).argmax(1)
            ok, yt, yp = [], [], []
            for n_, pi in zip(ey_names, pred):
                allowed = mapping.get(n_, [n_])
                if not any(a in classes for a in allowed):
                    continue
                ok.append(classes[pi] in allowed); yt.append(n_)
                yp.append(n_ if classes[pi] in allowed else classes[pi])
            R["external"][name] = {"name": Path(args.external_dir).name, "n": len(ok),
                                   "accuracy": float(np.mean(ok)) if ok else float("nan"),
                                   "f1_macro": float(f1_score(yt, yp, average="macro", labels=sorted(set(yt))))
                                   if ok else float("nan")}

    json.dump(R, open(out / "results.json", "w"), indent=1, default=float)
    write_tables(R, out / "tables.md")
    print(f"\nDone. Results in {out.resolve()} (results.json, tables.md, figures).")


if __name__ == "__main__":
    main()
