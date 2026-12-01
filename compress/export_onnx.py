"""Export trained models to ONNX and check them against PyTorch.

    python -m compress.export_onnx --id M1 --seeds 0

Reads results/<id>/seed<k>/last.pt, writes results/<id>/seed<k>/model.onnx (fp32,
batch axis dynamic, batch norm folded into the convolutions), then runs the first
--n test images through PyTorch and ONNX Runtime and compares the logits.
"""
import argparse
import os

import numpy as np
import onnxruntime as ort
import torch
import yaml
from torch.utils.data import Subset

from data.datasets import get_datasets
from train.checkpoint import load_checkpoint


def export(model, path, opset=17):
    model.eval()
    x = torch.randn(1, 3, 32, 32)
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
              opset_version=opset, do_constant_folding=True)
    with torch.no_grad():
        try:
            torch.onnx.export(model, x, path, dynamo=False, **kw)
        except TypeError:                      # older torch has no dynamo argument
            torch.onnx.export(model, x, path, **kw)


def check(model, path, cfg, n=512, chunk=64):
    ds, _ = get_datasets(cfg)
    sub = Subset(ds["test"], range(n))
    x = torch.stack([sub[i][0] for i in range(n)])
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ref, out = [], []
    with torch.no_grad():
        for i in range(0, n, chunk):
            xb = x[i:i + chunk]
            ref.append(model(xb).numpy())
            out.append(sess.run(None, {"input": xb.numpy()})[0])
    ref, out = np.concatenate(ref), np.concatenate(out)
    return float(np.abs(ref - out).max()), float((ref.argmax(1) == out.argmax(1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--config", default="configs/recipe.yaml")
    ap.add_argument("--n", type=int, default=512)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for seed in args.seeds:
        folder = os.path.join(args.results_dir, args.id, f"seed{seed}")
        model, _ = load_checkpoint(os.path.join(folder, "last.pt"))
        model.eval()
        path = os.path.join(folder, "model.onnx")
        export(model, path)
        diff, agree = check(model, path, cfg, n=args.n)
        size_mb = os.path.getsize(path) / 1e6
        status = "OK" if diff < 1e-3 and agree == 1.0 else "CHECK"
        print(f"{status} {args.id} seed{seed}: {size_mb:.1f} MB, "
              f"max |logit diff| {diff:.2e}, argmax agreement {agree:.4f} on {args.n} test images")


if __name__ == "__main__":
    main()
