"""Stand-alone TFLite/LiteRT latency benchmark for Raspberry Pi (or any CPU).

Same protocol as waste_sorting_experiment.py --bench_tflite: batch size 1, 5 warm-up
runs, then the median and 95th percentile of 50 timed runs. Needs only numpy and
ai-edge-litert (no TensorFlow):

    pip install numpy ai-edge-litert
    python3 bench_pi.py proposed_int8.tflite effnetv2b0_int8.tflite mobilenetv3s_int8.tflite

Optional: --threads 4 (default: all cores) --runs 50
Results are printed and saved to bench_results.json.
"""
import argparse, json, os, platform, subprocess, time
from pathlib import Path

import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
except ImportError:
    from tflite_runtime.interpreter import Interpreter, OpResolverType


def device_info():
    info = {"machine": platform.machine(), "python": platform.python_version(), "cores": os.cpu_count()}
    for f, k in (("/proc/device-tree/model", "model"),
                 ("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "max_freq_khz")):
        try:
            info[k] = Path(f).read_text().strip("\x00\n ")
        except OSError:
            pass
    try:
        info["temp"] = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return info


def make_interpreter(path, threads):
    last = None
    for use_xnn in (True, False):
        try:
            kw = {} if use_xnn else {"experimental_op_resolver_type": OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES}
            it = Interpreter(model_path=str(path), num_threads=threads, **kw)
            it.allocate_tensors()
            d = it.get_input_details()[0]
            it.set_tensor(d["index"], np.zeros(d["shape"], dtype=d["dtype"]))
            it.invoke()  # the XNNPACK delegate is applied at the first invoke
            return it, use_xnn
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"could not load {path}: {last}")


def latency(path, runs, threads):
    it, xnn = make_interpreter(path, threads)
    d = it.get_input_details()[0]
    x = np.random.randint(0, 255, d["shape"]).astype(d["dtype"])
    for _ in range(5):
        it.set_tensor(d["index"], x); it.invoke()
    t = []
    for _ in range(runs):
        s = time.perf_counter(); it.set_tensor(d["index"], x); it.invoke()
        t.append(time.perf_counter() - s)
    t = np.array(t) * 1000
    return {"model": Path(path).name, "median_ms": round(float(np.median(t)), 2),
            "p95_ms": round(float(np.percentile(t, 95)), 2), "xnnpack": xnn,
            "images_per_s": round(1000 / float(np.median(t)), 1), "threads": threads or os.cpu_count()}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("models", nargs="+")
    a.add_argument("--runs", type=int, default=50)
    a.add_argument("--threads", type=int, default=None)
    args = a.parse_args()
    out = {"device": device_info(), "results": [latency(m, args.runs, args.threads) for m in args.models]}
    print(json.dumps(out, indent=2))
    Path("bench_results.json").write_text(json.dumps(out, indent=2))
