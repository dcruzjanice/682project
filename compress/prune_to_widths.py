#!/usr/bin/env python
"""Structured pruning to the layer widths of a reference model (RQ3 pipelines).

    python -m compress.prune_to_widths --id M10 --widths results/M10/seed0/prune_meta.json --init "results/M3/seed{seed}/last.pt" --seeds 1 2
    python -m compress.prune_to_widths --id M11 --widths results/M10/seed0/prune_meta.json --init "results/M2/seed{seed}/last.pt" --seeds 0 1 2
    python -m compress.prune_to_widths --id x --widths results/M10/seed0/prune_meta.json --init "results/M3/seed{seed}/last.pt" --seeds 0 --compare-to "results/M10/seed{seed}/pruned_init.pt"

The last form writes nothing: it checks that this script, given the reference's own widths,
removes exactly the channels the global pruner removed (prints MATCH, exit code 0).

The reference (Pipeline A seed 0) is pruned first with compress.prune_structured, which picks
the per-layer widths globally. This script gives every other pipeline model exactly those
widths, so all of them end in the same architecture. Each model still picks its own channels:
inside every channel group (the convolutions Torch-Pruning ties together, e.g. a residual
stage) it removes the channels with the lowest group L2 importance in its own weights, the
same importance prune_structured uses.

Writes, in results/<id>/seed<n>/, the same two files as prune_structured:

    pruned_init.pt    shared checkpoint format with full_model=True, ready for train.py --init
    prune_meta.json   source, reference widths file, parameter, MAC and channel counts
"""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch_pruning as tp

from compress.prune_structured import _importance, _stats, _summary, conv_channels
from data.datasets import file_sha256
from train.checkpoint import load_checkpoint, save_checkpoint
from train.train import git_commit


def load_widths(path: str) -> dict:
    """{conv name: out_channels} after pruning, from a prune_meta.json."""
    with open(path) as f:
        meta = json.load(f)
    return meta["after"]["widths"]


def prune_to_widths(model: nn.Module, widths: dict, p: int = 2, input_size=(1, 3, 32, 32)) -> dict:
    """Prune `model` in place so every conv has widths[name] output channels."""
    have = conv_channels(model)
    if set(have) != set(widths):
        raise ValueError(f"layer names differ from the reference: {sorted(set(have) ^ set(widths))[:5]}")
    model.eval()
    example = torch.randn(*input_size)
    n_classes = model.fc.out_features
    names = {m: n for n, m in model.named_modules()}

    before = _stats(model, example)
    imp, imp_name = _importance(p)
    dg = tp.DependencyGraph().build_dependency(model, example_inputs=example)
    # Score every group on the unpruned model first, then prune, as Torch-Pruning's own pruner
    # does: a group's score includes the input weights of the layers it feeds, so scoring after
    # another group was pruned would rank channels differently.
    plan = []
    for group in dg.get_all_groups(ignored_layers=[model.fc], root_module_types=[nn.Conv2d, nn.Linear]):
        root, handler = group[0].dep.target.module, group[0].dep.handler
        if root not in names or names[root] not in widths:
            raise RuntimeError(f"channel group rooted at {root} has no reference width")
        name = names[root]
        n_drop = root.out_channels - widths[name]
        if n_drop < 0:
            raise ValueError(f"{name}: reference has {widths[name]} channels, model only {root.out_channels}")
        if n_drop == 0:
            continue
        scores = imp(group)
        if scores is None:
            raise RuntimeError(f"{name}: no importance score for its channel group")
        drop = torch.argsort(scores.cpu())[:n_drop].tolist()   # lowest importance first
        plan.append((name, root, handler, drop))
    for name, root, handler, drop in plan:
        dg.get_pruning_group(root, handler, drop).prune()
    groups = [{"root": name, "removed": len(drop)} for name, _, _, drop in plan]
    after = _stats(model, example)

    wrong = {n: (w, widths[n]) for n, w in after["widths"].items() if w != widths[n]}
    if wrong:
        raise RuntimeError(f"widths differ from the reference after pruning (got, want): {wrong}")
    with torch.no_grad():
        out = model(example)
    if tuple(out.shape) != (input_size[0], n_classes):
        raise RuntimeError(f"pruned model outputs {tuple(out.shape)}, expected {(input_size[0], n_classes)}")

    return {
        "norm_p": p, "importance": imp_name, "scope": "widths from reference", "schedule": "one-shot",
        "ignored": ["fc"], "torch_pruning": getattr(tp, "__version__", None), "groups": groups,
        "before": before, "after": after,
        "removed_channel_fraction": 1 - after["conv_out_channels"] / before["conv_out_channels"],
        "params_reduction": 1 - after["params"] / before["params"],
        "macs_reduction": None if before["macs"] is None or after["macs"] is None
        else 1 - after["macs"] / before["macs"],
    }


def compare(args, widths: dict, seed: int) -> bool:
    """Prune the source and check it is tensor-for-tensor the checkpoint in --compare-to."""
    model, _ = load_checkpoint(args.init.format(seed=seed), "cpu")
    prune_to_widths(model, widths, args.p)
    ref, _ = load_checkpoint(args.compare_to.format(seed=seed), "cpu")
    a, b = model.state_dict(), ref.state_dict()
    same = a.keys() == b.keys() and all(a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in a)
    print(f"seed {seed}: {'MATCH' if same else 'DIFFERENT'} - this script on {args.init.format(seed=seed)} "
          f"vs {args.compare_to.format(seed=seed)}")
    return same


def run_seed(args, widths: dict, seed: int) -> None:
    src = args.init.format(seed=seed)
    out_dir = os.path.join(args.results_dir, args.id, f"seed{seed}")
    out_path = os.path.join(out_dir, "pruned_init.pt")
    if os.path.exists(out_path) and not args.force:
        print(f"seed {seed}: {out_path} exists, skipping (use --force to overwrite)")
        return

    model, ckpt = load_checkpoint(src, "cpu")
    info = prune_to_widths(model, widths, args.p)
    b, a = info["before"], info["after"]
    print(f"seed {seed}: {src}")
    print(f"  params   {b['params']:>12,} -> {a['params']:>12,}  ({info['params_reduction']:.1%} fewer)")
    print(f"  conv out channels {b['conv_out_channels']:,} -> {a['conv_out_channels']:,}"
          f"  ({info['removed_channel_fraction']:.1%} removed), widths match {args.widths}")

    os.makedirs(out_dir, exist_ok=True)
    save_checkpoint(out_path, model, ckpt["model_name"], full_model=True, epoch=0, pruning=_summary(info))
    meta = {"id": args.id, "seed": seed, "source": src, "source_sha256": file_sha256(src),
            "widths_from": args.widths, "widths_from_sha256": file_sha256(args.widths),
            "model_name": ckpt["model_name"], "pruned_init_sha256": file_sha256(out_path),
            "git_commit": git_commit(), "torch": torch.__version__, **info}
    with open(os.path.join(out_dir, "prune_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", required=True, help="run id for the pruned model, e.g. M11")
    p.add_argument("--widths", required=True, help="prune_meta.json of the reference model")
    p.add_argument("--init", required=True, help="source checkpoint; {seed} is filled in")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--results-dir", default="results")
    p.add_argument("--p", type=int, default=2, help="norm for the group importance (2 = L2)")
    p.add_argument("--force", action="store_true", help="overwrite an existing pruned_init.pt")
    p.add_argument("--compare-to", help="write nothing; check the result equals this checkpoint ({seed} is filled in)")
    args = p.parse_args()
    widths = load_widths(args.widths)
    if args.compare_to:
        raise SystemExit(0 if all([compare(args, widths, s) for s in args.seeds]) else 1)
    for seed in args.seeds:
        run_seed(args, widths, seed)


if __name__ == "__main__":
    main()
