"""Batch-size-1 CPU latency of exported models.

    python -m eval.latency --ids M1 M2 M3 M4 M5 M6 M7 --threads 1 4

Times results/<id>/seed<k>/model.onnx with ONNX Runtime (and the PyTorch model with
--runtimes pytorch). 50 warm-up runs, then 500 timed runs. Writes latency.json into each run
folder and rebuilds results/latency.csv with columns
id, seed, runtime, threads, median_ms, p95_ms, file_size_mb, params, nonzero_params, flops.
Time all poster models in ONE session on ONE machine, plugged in, other apps closed.
"""
import argparse
import csv
import glob
import json
import os
import platform
import subprocess
import time

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.flop_counter import FlopCounterMode

from train.checkpoint import load_checkpoint

STATS_FROM = {"M4": "M1", "M12": "M2"}


def stats_source(mid):
    """INT8 models take params and FLOPs from their float source."""
    if mid in STATS_FROM:
        return STATS_FROM[mid]
    return mid[:-5] if mid.endswith("_int8") else mid

       # INT8 models take counts from their float source
COLUMNS = ["id", "seed", "runtime", "threads", "median_ms", "p95_ms",
           "file_size_mb", "params", "nonzero_params", "flops"]


def cpu_name():
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or platform.machine()


def model_stats(model):
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    return params, nonzero, int(fc.get_total_flops())


def time_ort(path, threads, warmup, runs):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    feed = {"input": np.random.default_rng(0).standard_normal((1, 3, 32, 32)).astype(np.float32)}
    for _ in range(warmup):
        sess.run(None, feed)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        sess.run(None, feed)
        times.append((time.perf_counter_ns() - t0) / 1e6)
    return times


def time_torch(model, threads, warmup, runs):
    torch.set_num_threads(threads)
    model.eval()
    x = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        for _ in range(runs):
            t0 = time.perf_counter_ns()
            model(x)
            times.append((time.perf_counter_ns() - t0) / 1e6)
    return times


def save_record(folder, rec):
    path = os.path.join(folder, "latency.json")
    records = []
    if os.path.exists(path):
        with open(path) as f:
            records = json.load(f)
    records = [r for r in records if (r["runtime"], r["threads"]) != (rec["runtime"], rec["threads"])]
    records.append(rec)
    with open(path, "w") as f:
        json.dump(records, f, indent=2)


def rebuild_csv(results_dir):
    rows = []
    for path in glob.glob(os.path.join(results_dir, "*", "seed*", "latency.json")):
        with open(path) as f:
            rows.extend(json.load(f))
    rows.sort(key=lambda r: (len(r["id"]), r["id"], r["seed"], r["runtime"], r["threads"]))
    out = os.path.join(results_dir, "latency.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return out, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--threads", type=int, nargs="+", default=[1])
    ap.add_argument("--runtimes", nargs="+", default=["onnxruntime"], choices=["onnxruntime", "pytorch"])
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    env = {"cpu": cpu_name(), "platform": platform.platform(), "python": platform.python_version(),
           "onnxruntime": ort.__version__, "torch": torch.__version__}
    print(f"machine: {env['cpu']} | onnxruntime {env['onnxruntime']} | torch {env['torch']}")

    for mid in args.ids:
        for seed in args.seeds:
            folder = os.path.join(args.results_dir, mid, f"seed{seed}")
            onnx_path = os.path.join(folder, "model.onnx")
            if not os.path.exists(onnx_path):
                raise FileNotFoundError(f"{onnx_path} missing: export or quantize it first")
            src = stats_source(mid)
            model, _ = load_checkpoint(os.path.join(args.results_dir, src, f"seed{seed}", "last.pt"))
            params, nonzero, flops = model_stats(model)
            size_mb = os.path.getsize(onnx_path) / 1e6
            for runtime in args.runtimes:
                if runtime == "pytorch" and stats_source(mid) != mid:
                    continue                                  # INT8 models run in ONNX Runtime only
                for threads in args.threads:
                    if runtime == "onnxruntime":
                        t = time_ort(onnx_path, threads, args.warmup, args.runs)
                    else:
                        t = time_torch(model, threads, args.warmup, args.runs)
                    rec = {"id": mid, "seed": seed, "runtime": runtime, "threads": threads,
                           "median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
                           "file_size_mb": round(size_mb, 3), "params": params,
                           "nonzero_params": nonzero, "flops": flops,
                           "warmup": args.warmup, "runs": args.runs, "env": env}
                    save_record(folder, rec)
                    print(f"{mid} seed{seed} {runtime} {threads}t: median {rec['median_ms']:.2f} ms, "
                          f"p95 {rec['p95_ms']:.2f} ms, {size_mb:.1f} MB, "
                          f"{params / 1e6:.2f}M params ({nonzero / 1e6:.2f}M nonzero), {flops / 1e9:.2f} GFLOPs")
    out, n = rebuild_csv(args.results_dir)
    print(f"wrote {out} ({n} rows)")


if __name__ == "__main__":
    main()
