#!/usr/bin/env python
"""Score a checkpoint without training it, e.g. a pruned model before its fine-tune.

    python -m train.eval_checkpoint --id M10_pruned --seed 0 --ckpt results/M10/seed0/pruned_init.pt

Writes results/<id>/seed<n>/ in the same layout as a finished training run, so
eval.metrics and train.rq3_report read it like any other model:
val_logits.npy, val_labels.npy, test_logits.npy, test_labels.npy and meta.json.
Logits are computed in FP32. Nothing is trained, so there is no last.pt or train_log.jsonl;
meta.json names the checkpoint it scored and its hash.
"""
import argparse
import json
import os
import platform

import numpy as np
import torch
import yaml

from data.datasets import file_sha256, get_datasets, make_loader
from train.checkpoint import load_checkpoint
from train.models import count_params
from train.train import device_label, git_commit, pick_device, predict


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", required=True, help="stage id, e.g. M10_pruned")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ckpt", required=True, help="checkpoint to score")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--recipe", default="configs/recipe.yaml")
    p.add_argument("--data-root", help="override data.root")
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int)
    p.add_argument("--limit-batches", type=int, help="smoke test: stop each pass after N batches")
    p.add_argument("--force", action="store_true", help="score again even if meta.json exists")
    args = p.parse_args()

    out = os.path.join(args.results_dir, args.id, f"seed{args.seed}")
    meta_path = os.path.join(out, "meta.json")
    if os.path.exists(meta_path) and not args.force:
        print(f"{out} already scored (meta.json exists); nothing to do.")
        return
    with open(args.recipe) as f:
        cfg = yaml.safe_load(f)
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.data_root:
        cfg["data"]["root"] = args.data_root

    device = pick_device(args.device)
    ds, split = get_datasets(cfg)
    model, ckpt = load_checkpoint(args.ckpt, device)

    os.makedirs(out, exist_ok=True)
    top1 = {}
    for name in ("val", "test"):
        loader = make_loader(ds[name], cfg, train=False, batch_size=512)
        logits, labels = predict(model, loader, device, limit=args.limit_batches)
        np.save(os.path.join(out, f"{name}_logits.npy"), logits)
        np.save(os.path.join(out, f"{name}_labels.npy"), labels)
        top1[name] = float((logits.argmax(1) == labels).mean())

    meta = {
        "id": args.id, "seed": args.seed, "stage": "scored without training",
        "model_file": None, "checkpoint": args.ckpt, "checkpoint_sha256": file_sha256(args.ckpt),
        "model_name": ckpt["model_name"], "full_model": ckpt.get("full_model") is not None,
        "pruning": ckpt.get("pruning"), "epochs": 0, "deviations_from_recipe": {},
        "final_val_top1": top1["val"], "test_top1": top1["test"],
        "params_total": count_params(model), "params_nonzero": count_params(model, nonzero=True),
        "split_sha256": split["sha256"], "recipe_sha256": file_sha256(args.recipe),
        "git_commit": git_commit(), "torch": torch.__version__,
        "device": device_label(device), "host": platform.node(), "precision": "fp32",
    }
    with open(meta_path + ".tmp", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"{args.id} seed {args.seed}: val top-1 {top1['val']:.2%}, test top-1 {top1['test']:.2%} -> {out}")


if __name__ == "__main__":
    main()
