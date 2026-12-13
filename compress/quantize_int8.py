"""INT8 post-training quantization with ONNX Runtime: static, QDQ format, per-channel weights.

    python -m compress.quantize_int8 --src M1 --id M4 --seeds 0

Takes results/<src>/seed<k>/model.onnx (from compress.export_onnx), calibrates on the
1,000 fixed images in data/calib_indices.json (eval transforms), and writes to
results/<id>/seed<k>/: model.onnx (INT8), val/test logits and labels (.npy), quant_meta.json.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import time

import numpy as np
import onnxruntime as ort
import torch
import yaml
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100

from compress.make_calib import digest
from data.datasets import build_transforms, file_sha256, get_datasets

METHODS = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
           "percentile": CalibrationMethod.Percentile}


def cpu_name():
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or platform.machine()


class CalibReader(CalibrationDataReader):
    def __init__(self, cfg, indices, batch=50):
        ds = CIFAR100(cfg["data"]["root"], train=True,
                      transform=build_transforms(cfg, False), download=False)
        sub = Subset(ds, indices)
        xs = torch.stack([sub[i][0] for i in range(len(sub))]).numpy()
        self.batches = iter([{"input": xs[i:i + batch]} for i in range(0, len(xs), batch)])

    def get_next(self):
        return next(self.batches, None)


def load_calib(path):
    with open(path) as f:
        doc = json.load(f)
    if digest(doc["indices"]) != doc["sha256"]:
        raise RuntimeError(f"{path} was edited: its indices no longer match its sha256.")
    return doc


def evaluate(path, dataset, bs=250):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    logits, labels = [], []
    for x, y in DataLoader(dataset, batch_size=bs, shuffle=False, num_workers=0):
        logits.append(sess.run(None, {"input": x.numpy()})[0])
        labels.append(y.numpy())
    return np.concatenate(logits).astype(np.float32), np.concatenate(labels).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="float model id, e.g. M1")
    ap.add_argument("--id", required=True, help="INT8 model id, e.g. M4")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--method", choices=list(METHODS), default="minmax")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--config", default="configs/recipe.yaml")
    ap.add_argument("--calib", default="data/calib_indices.json")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    calib = load_calib(args.calib)
    ds, _ = get_datasets(cfg)

    for seed in args.seeds:
        src = os.path.join(args.results_dir, args.src, f"seed{seed}", "model.onnx")
        if not os.path.exists(src):
            raise FileNotFoundError(f"{src} missing: run python -m compress.export_onnx --id {args.src} first")
        out_dir = os.path.join(args.results_dir, args.id, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, "model.onnx")
        prep = os.path.join(out_dir, "model_prep.onnx")
        t0 = time.perf_counter()
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            quant_pre_process(src, prep)
        except Exception as e:                       # pre-processing is optional
            print(f"pre-process skipped ({type(e).__name__}: {e})")
            shutil.copy(src, prep)
        quantize_static(prep, out, CalibReader(cfg, calib["indices"]),
                        quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=METHODS[args.method])
        quant_seconds = time.perf_counter() - t0
        os.remove(prep)

        acc = {}
        for split in ("val", "test"):
            logits, labels = evaluate(out, ds[split])
            np.save(os.path.join(out_dir, f"{split}_logits.npy"), logits)
            np.save(os.path.join(out_dir, f"{split}_labels.npy"), labels)
            acc[split] = float((logits.argmax(1) == labels).mean())
        meta = {"id": args.id, "src": args.src, "seed": seed, "method": args.method,
                "calib_sha256": calib["sha256"], "src_onnx_sha256": file_sha256(src),
                "onnxruntime": ort.__version__, "quant_seconds": round(quant_seconds, 2),
                "machine": cpu_name(), "val_top1": acc["val"], "test_top1": acc["test"]}
        with open(os.path.join(out_dir, "quant_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"{args.id} seed{seed}: {os.path.getsize(out) / 1e6:.1f} MB, "
              f"val top-1 {acc['val'] * 100:.2f}%, test top-1 {acc['test'] * 100:.2f}%, "
              f"calibration+quantization {quant_seconds:.1f} s")


if __name__ == "__main__":
    main()
