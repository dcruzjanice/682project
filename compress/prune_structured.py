#!/usr/bin/env python
"""Structured (channel) pruning of a trained CIFAR ResNet with Torch-Pruning.

    python -m compress.prune_structured --id M8 --ratio 0.25 --seeds 0 1 2
    python -m compress.prune_structured --id M9 --ratio 0.50 --seeds 0 1 2
    python -m compress.prune_structured --id M8 --ratio 0.25 --dry-run     # numbers only, writes nothing

For each seed it loads results/M1/seed<n>/last.pt (change with --init; "{seed}" is filled in),
removes the requested share of channels once (global group-L2 magnitude importance, per-layer cap
--max-ratio, channel counts rounded to a multiple of --round-to, the final fc kept at its 100
outputs) and writes, in results/<id>/seed<n>/:

    pruned_init.pt    shared checkpoint format with full_model=True (layer shapes no longer
                      match build_model), ready for train.py --init
    prune_meta.json   what was pruned, with parameter, MAC and channel counts before and after

Fine-tune it afterwards with train.py (30 epochs, lr 0.01, same as M5-M7), e.g. a config with
    id: M8
    model: resnet50
    seed: 0
    init: results/M8/seed0/pruned_init.pt

The model is pruned once and not retrained here. Importance needs no data, only the weights.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import torch_pruning as tp

from data.datasets import file_sha256
from train.checkpoint import load_checkpoint, save_checkpoint
from train.models import count_params
from train.train import git_commit


def conv_channels(model: nn.Module) -> dict:
    """{layer name: out_channels} for every convolution."""
    return {n: m.out_channels for n, m in model.named_modules() if isinstance(m, nn.Conv2d)}


def _importance(p: int = 2):
    """Group magnitude importance (L_p norm of each channel group). Class name differs by version."""
    for name in ("GroupMagnitudeImportance", "GroupNormImportance", "MagnitudeImportance"):
        cls = getattr(tp.importance, name, None)
        if cls is None:
            continue
        try:
            return cls(p=p), name
        except TypeError:
            return cls(), name
    raise RuntimeError("no magnitude importance class found in this torch_pruning version")


def _pruner(model, example, imp, ratio, max_ratio, round_to, ignored):
    cls = getattr(tp.pruner, "BasePruner", None) or getattr(tp.pruner, "MagnitudePruner")
    new = dict(importance=imp, iterative_steps=1, pruning_ratio=ratio, global_pruning=True,
               max_pruning_ratio=max_ratio, round_to=round_to, ignored_layers=ignored)
    try:
        return cls(model, example, **new)
    except TypeError:   # older Torch-Pruning argument names
        old = dict(importance=imp, iterative_steps=1, ch_sparsity=ratio, global_pruning=True,
                   max_ch_sparsity=max_ratio, round_to=round_to, ignored_layers=ignored)
        return cls(model, example, **old)


def _stats(model: nn.Module, example: torch.Tensor) -> dict:
    try:
        macs, _ = tp.utils.count_ops_and_params(model, example)
        macs = int(macs)
    except Exception:   # counting is informational; do not fail the prune over it
        macs = None
    widths = conv_channels(model)
    return {"params": count_params(model), "macs": macs,
            "conv_out_channels": sum(widths.values()), "widths": widths}


def prune_structured(model: nn.Module, ratio: float, max_ratio: float = 0.9, round_to: int = 8,
                     p: int = 2, input_size=(1, 3, 32, 32)) -> dict:
    """Prune `model` in place; return the before/after numbers. Raises if the pruned net breaks."""
    if not 0 < ratio < 1:
        raise ValueError(f"ratio must be between 0 and 1, got {ratio}")
    model.eval()
    example = torch.randn(*input_size)
    n_classes = model.fc.out_features

    before = _stats(model, example)
    imp, imp_name = _importance(p)
    pruner = _pruner(model, example, imp, ratio, max_ratio, round_to, [model.fc])
    pruner.step()
    after = _stats(model, example)

    with torch.no_grad():
        out = model(example)
    if tuple(out.shape) != (input_size[0], n_classes):
        raise RuntimeError(f"pruned model outputs {tuple(out.shape)}, expected {(input_size[0], n_classes)}")

    removed = 1 - after["conv_out_channels"] / before["conv_out_channels"]
    return {
        "target_ratio": ratio, "max_ratio": max_ratio, "round_to": round_to, "norm_p": p,
        "importance": imp_name, "scope": "global", "schedule": "one-shot",
        "ignored": ["fc"], "torch_pruning": getattr(tp, "__version__", None),
        "before": before, "after": after,
        "removed_channel_fraction": removed,
        "params_reduction": 1 - after["params"] / before["params"],
        "macs_reduction": None if before["macs"] is None or after["macs"] is None
        else 1 - after["macs"] / before["macs"],
    }


def _summary(info: dict) -> dict:
    """The info dict without the per-layer width lists (those go in prune_meta.json only)."""
    s = dict(info)
    s["before"] = {k: v for k, v in info["before"].items() if k != "widths"}
    s["after"] = {k: v for k, v in info["after"].items() if k != "widths"}
    return s


def run_seed(args, seed: int) -> None:
    src = args.init.format(seed=seed) if args.init else os.path.join(args.results_dir, "M1", f"seed{seed}", "last.pt")
    out_dir = os.path.join(args.results_dir, args.id, f"seed{seed}")
    out_path = os.path.join(out_dir, "pruned_init.pt")
    if os.path.exists(out_path) and not args.force and not args.dry_run:
        print(f"seed {seed}: {out_path} exists, skipping (use --force to overwrite)")
        return

    model, ckpt = load_checkpoint(src, "cpu")
    if ckpt.get("full_model") is not None:
        print(f"note: {src} is already a modified architecture; pruning it further")
    info = prune_structured(model, args.ratio, args.max_ratio, args.round_to, args.p)
    b, a = info["before"], info["after"]
    print(f"seed {seed}: {src}")
    print(f"  params   {b['params']:>12,} -> {a['params']:>12,}  ({info['params_reduction']:.1%} fewer)")
    if b["macs"] is not None and a["macs"] is not None:
        print(f"  MACs     {b['macs']:>12,} -> {a['macs']:>12,}  ({info['macs_reduction']:.1%} fewer)")
    print(f"  conv out channels {b['conv_out_channels']:,} -> {a['conv_out_channels']:,}"
          f"  ({info['removed_channel_fraction']:.1%} removed, target {args.ratio:.0%})")
    if abs(info["removed_channel_fraction"] - args.ratio) > 0.05:
        print(f"  WARNING: removed share differs from the target by more than 5 points "
              f"(the per-layer cap and rounding make the global ratio approximate)", file=sys.stderr)

    if args.dry_run:
        print("  dry run: nothing written")
        return
    os.makedirs(out_dir, exist_ok=True)
    save_checkpoint(out_path, model, ckpt["model_name"], full_model=True, epoch=0, pruning=_summary(info))
    meta = {"id": args.id, "seed": seed, "source": src, "source_sha256": file_sha256(src),
            "model_name": ckpt["model_name"], "pruned_init_sha256": file_sha256(out_path),
            "git_commit": git_commit(), "torch": torch.__version__, **info}
    with open(os.path.join(out_dir, "prune_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", required=True, help="run id for the pruned model, e.g. M8")
    p.add_argument("--ratio", type=float, required=True, help="share of channels to remove, e.g. 0.25")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--init", help="source checkpoint; {seed} is filled in (default results/M1/seed{seed}/last.pt)")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--max-ratio", type=float, default=0.9, help="cap on the share removed from any one layer")
    p.add_argument("--round-to", type=int, default=8, help="keep channel counts a multiple of this")
    p.add_argument("--p", type=int, default=2, help="norm for the group importance (2 = L2)")
    p.add_argument("--dry-run", action="store_true", help="print the numbers, write nothing")
    p.add_argument("--force", action="store_true", help="overwrite an existing pruned_init.pt")
    args = p.parse_args()
    for seed in args.seeds:
        run_seed(args, seed)


if __name__ == "__main__":
    main()
