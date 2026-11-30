#!/usr/bin/env python
"""Check that the unstructured-pruning runs (M5, M6, M7) are really pruned.

    python -m train.audit_pruning
    python -m train.audit_pruning --ids M5 M6 M7 M7_lr05 M1_ft --seeds 0 1 2

For every results/<id>/seed<n>/ that has finished (meta.json + last.pt), next to its parent
results/M1/seed<n>/last.pt, it checks independently of train.py:
  1. sparsity of last.pt, per layer and over all pruned layers, against meta.json's target
  2. conv1 and fc are dense, and exactly 52 layers / ~23.4M weights are pruned
  3. the zeros in last.pt are exactly the global-magnitude choice made on the parent
     (recomputed here with one threshold over all layers), so no pruned weight came back
  4. meta.json's init_sha256 is the parent file, so each seed was pruned from its own M1
  5. last.pt re-evaluated on val matches meta.json and val_logits.npy (eval used the pruned model)
  6. "epoch 0" val top-1: the parent with the pruned weights zeroed, before any fine-tuning
Then it prints a verdict. M1_ft (M1 fine-tuned 30 epochs with no pruning) is optional; when it
exists the report separates the cost of pruning from the gain of 30 extra epochs.
"""
import argparse
import json
import os
import statistics
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import yaml

from data.datasets import file_sha256, get_datasets, make_loader
from train.checkpoint import load_checkpoint

EXCLUDE = ("conv1", "fc")        # recipe.yaml -> unstructured.exclude
EXPECTED_LAYERS = 52             # ResNet-50: 53 convs + fc, minus conv1 and fc
SPARSITY_TOL = 0.005             # global sparsity may differ from the target by 0.5 pt at most
EVAL_TOL = 0.003                 # re-evaluated val top-1 vs meta.json (GPU rounding)
LIMIT = None                     # smoke test only: stop val after N batches
NEAR_COLLAPSE = 0.99             # a layer with more than 99% zeros is close to cut off
EPOCH0_MIN_DROP_90 = 0.02        # at 90% sparsity, epoch-0 accuracy should fall well below dense


@dataclass(frozen=True)
class LayerStat:
    name: str
    numel: int
    zeros: int

    @property
    def sparsity(self) -> float:
        return self.zeros / self.numel


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    fatal: bool = True           # False = a caveat (WARN), not a bug


@dataclass
class RunAudit:
    run_id: str
    seed: int
    target: Optional[float] # None for a dense run such as M1_ft
    val_top1_meta: float
    val_top1_logits: float
    test_top1: float # from test_logits.npy; reported, never used for choices
    regime: tuple # (regime, epochs, lr) from meta.json
    val_top1_reeval: float
    pruned_layers: list[LayerStat]
    excluded_layers: list[LayerStat]
    parent_sha_ok: bool
    came_back: Optional[int] = None # weights the parent mask prunes that are nonzero in last.pt
    extra_zeros: Optional[int] = None # zeros in last.pt the mask did not ask for
    epoch0_val: Optional[float] = None
    epoch1: dict = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)

    @property
    def weights(self) -> int:
        return sum(l.numel for l in self.pruned_layers)

    @property
    def global_sparsity(self) -> float:
        return sum(l.zeros for l in self.pruned_layers) / self.weights


@dataclass(frozen=True)
class Parent:
    seed: int
    test_top1: float
    path: str
    sha: str
    model: torch.nn.Module
    val_top1: float
    val_top1_meta: float


def weight_layers(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]


def layer_stats(model: torch.nn.Module) -> tuple[list[LayerStat], list[LayerStat]]:
    pruned, excluded = [], []
    for name, m in weight_layers(model):
        stat = LayerStat(name, m.weight.numel(), int((m.weight == 0).sum().item()))
        (excluded if name in EXCLUDE else pruned).append(stat)
    return pruned, excluded


def flat_weights(model: torch.nn.Module) -> torch.Tensor:
    """All prunable weights as one vector, in named_modules order."""
    return torch.cat([m.weight.detach().flatten() for n, m in weight_layers(model) if n not in EXCLUDE])


@dataclass(frozen=True)
class GlobalMask:
    pruned: torch.Tensor # bool, exactly k positions (ties at the threshold broken by topk)
    below: torch.Tensor # bool, |w| strictly below the threshold: must be pruned in any run
    above: torch.Tensor # bool, |w| strictly above the threshold: must be kept in any run


def global_magnitude_mask(parent_flat: torch.Tensor, sparsity: float) -> GlobalMask:
    """One global threshold on |w|, same k as torch.nn.utils.prune (round).

    Positions whose |w| equals the threshold are left out of the checks, because CPU and
    CUDA topk may break those ties differently.
    """
    mag = parent_flat.abs()
    k = int(round(sparsity * mag.numel()))
    pruned = torch.zeros_like(mag, dtype=torch.bool)
    if not k:
        return GlobalMask(pruned, pruned.clone(), torch.ones_like(pruned))
    idx = torch.topk(mag, k, largest=False).indices
    pruned[idx] = True
    thr = mag[idx].max()
    return GlobalMask(pruned, mag < thr, mag > thr)


def zero_out(model: torch.nn.Module, pruned_flat: torch.Tensor) -> torch.nn.Module:
    """Copy of model with the pruned positions set to 0 (no fine-tuning)."""
    import copy
    m = copy.deepcopy(model)
    i = 0
    with torch.no_grad():
        for name, mod in weight_layers(m):
            if name in EXCLUDE:
                continue
            n = mod.weight.numel()
            mod.weight[pruned_flat[i:i + n].view_as(mod.weight)] = 0.0
            i += n
    return m


@torch.no_grad()
def val_top1(model: torch.nn.Module, loader, device) -> float:
    model.eval().to(device)
    hit = total = 0
    for i, (x, y) in enumerate(loader):
        if LIMIT is not None and i >= LIMIT:
            break
        pred = model(x.to(device, non_blocking=True)).float().argmax(1).cpu()
        hit += int((pred == y).sum())
        total += y.numel()
    return hit / total


def read_meta(run_dir: str) -> Optional[dict]:
    p = os.path.join(run_dir, "meta.json")
    if not (os.path.exists(p) and os.path.exists(os.path.join(run_dir, "last.pt"))):
        return None
    with open(p) as f:
        return json.load(f)


def logits_top1(run_dir: str, split: str = "val") -> float:
    logits = np.load(os.path.join(run_dir, f"{split}_logits.npy"))
    labels = np.load(os.path.join(run_dir, f"{split}_labels.npy"))
    return float((logits.argmax(1) == labels).mean())


def first_epoch(run_dir: str) -> dict:
    p = os.path.join(run_dir, "train_log.jsonl")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        line = f.readline().strip()
    return json.loads(line) if line else {}


def audit_run(run_id: str, parent: Parent, run_dir: str, meta: dict, loader, device, epoch0_cache: dict[tuple[int, float], float]) -> RunAudit:
    model, _ = load_checkpoint(os.path.join(run_dir, "last.pt"), "cpu")
    pruned, excluded = layer_stats(model)
    target = (meta.get("pruning") or {}).get("target")
    a = RunAudit(run_id=run_id, seed=parent.seed, target=target,
                 val_top1_meta=meta["final_val_top1"], val_top1_logits=logits_top1(run_dir),
                 test_top1=logits_top1(run_dir, "test"), regime=(meta["regime"], meta["epochs"], meta["lr"]),
                 val_top1_reeval=val_top1(model, loader, device),
                 pruned_layers=pruned, excluded_layers=excluded,
                 parent_sha_ok=meta.get("init_sha256") == parent.sha, epoch1=first_epoch(run_dir))

    if target is not None:
        mask = global_magnitude_mask(flat_weights(parent.model), target)
        child_zero = flat_weights(model.cpu()) == 0
        a.came_back = int((mask.below & ~child_zero).sum())
        a.extra_zeros = int((mask.above & child_zero).sum())
        key = (parent.seed, target)
        if key not in epoch0_cache:
            epoch0_cache[key] = val_top1(zero_out(parent.model, mask.pruned), loader, device)
        a.epoch0_val = epoch0_cache[key]
    a.checks = run_checks(a)
    model.cpu()
    return a


def run_checks(a: RunAudit) -> list[Check]:
    c = [Check("parent", a.parent_sha_ok, "init_sha256 in meta.json is this seed's M1 last.pt"),
         Check("eval", abs(a.val_top1_reeval - a.val_top1_meta) <= EVAL_TOL
               and abs(a.val_top1_logits - a.val_top1_meta) <= 1e-6,
               f"val top-1 meta {a.val_top1_meta:.4f}, saved logits {a.val_top1_logits:.4f}, "
               f"re-evaluated last.pt {a.val_top1_reeval:.4f}")]
    if a.target is None:
        return c
    dense_ex = all(l.zeros == 0 for l in a.excluded_layers)
    c += [
        Check("layers", len(a.pruned_layers) == EXPECTED_LAYERS and dense_ex,
              f"{len(a.pruned_layers)} pruned layers, {a.weights:,} weights; "
              f"conv1/fc zeros: {[l.zeros for l in a.excluded_layers]}"),
        Check("sparsity", abs(a.global_sparsity - a.target) <= SPARSITY_TOL,
              f"global {a.global_sparsity:.4f} vs target {a.target}"),
        Check("masks fixed", a.came_back == 0,
              f"{a.came_back:,} weights the global mask pruned are nonzero in last.pt"),
        Check("global, one threshold", a.extra_zeros <= 0.001 * a.weights,
              f"{a.extra_zeros:,} zeros the recomputed global mask did not ask for", fatal=False),
    ]
    collapsed = [l.name for l in a.pruned_layers if l.sparsity > NEAR_COLLAPSE]
    c.append(Check("no layer cut off", not collapsed,
                   f"layers over {NEAR_COLLAPSE:.0%} zeros: {collapsed or 'none'}", fatal=False))
    return c


def print_layers(a: RunAudit):
    s = sorted(a.pruned_layers, key=lambda l: l.sparsity)
    med = statistics.median(l.sparsity for l in s)
    print(f"\tper-layer sparsity: min {s[0].sparsity:.3f} ({s[0].name}), median {med:.3f}, "
          f"max {s[-1].sparsity:.3f} ({s[-1].name})")
    print("\tmost pruned: " + ", ".join(f"{l.name} {l.sparsity:.3f}" for l in s[-5:][::-1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", default=["M5", "M6", "M7", "M7_lr05", "M1_ft"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--recipe", default="configs/recipe.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--layers", action="store_true", help="print per-layer sparsity summaries")
    ap.add_argument("--limit-batches", type=int, help=argparse.SUPPRESS)  # smoke test only
    args = ap.parse_args()
    global LIMIT
    LIMIT = args.limit_batches

    with open(args.recipe) as f:
        cfg = yaml.safe_load(f)
    assert tuple(cfg["unstructured"]["exclude"]) == EXCLUDE, "recipe exclude list changed; update EXCLUDE"
    device = torch.device(args.device)
    ds, _ = get_datasets(cfg)
    loader = make_loader(ds["val"], cfg, train=False, batch_size=512)

    audits: list[RunAudit] = []
    parents: dict[int, Parent] = {}
    epoch0_cache: dict[tuple[int, float], float] = {}
    for seed in args.seeds:
        pdir = os.path.join(args.results_dir, "M1", f"seed{seed}")
        pmeta = read_meta(pdir)
        if pmeta is None:
            print(f"skip seed {seed}: {pdir} has no meta.json/last.pt")
            continue
        ppath = os.path.join(pdir, "last.pt")
        pmodel, _ = load_checkpoint(ppath, "cpu")
        parents[seed] = Parent(seed, logits_top1(pdir, "test"), ppath, file_sha256(ppath), pmodel, val_top1(pmodel, loader, device), pmeta["final_val_top1"])
        pmodel.cpu()
        for run_id in args.ids:
            rdir = os.path.join(args.results_dir, run_id, f"seed{seed}")
            meta = read_meta(rdir)
            if meta is None:
                continue
            print(f"auditing {run_id} seed {seed} ...", flush=True)
            audits.append(audit_run(run_id, parents[seed], rdir, meta, loader, device, epoch0_cache))

    if not audits:
        raise SystemExit("no finished runs found; check --results-dir")

    print("\nRuns (val top-1):")
    print(f"{'run':<9}{'seed':>5}{'target':>8}{'zeros':>8}{'epoch0':>9}{'final':>8}{'M1':>8}"
          f"{'final-M1':>10}{'test':>8}{'test-M1':>9}{'ep1 loss':>10}")
    for a in audits:
        p = parents[a.seed]
        tgt = f"{a.target:.2f}" if a.target is not None else "dense"
        e0 = f"{a.epoch0_val:.4f}" if a.epoch0_val is not None else "-"
        sp = f"{a.global_sparsity:.4f}"
        loss = a.epoch1.get("train_loss")
        print(f"{a.run_id:<9}{a.seed:>5}{tgt:>8}{sp:>8}{e0:>9}{a.val_top1_meta:>8.4f}{p.val_top1:>8.4f}"
              f"{a.val_top1_meta - p.val_top1:>+10.4f}{a.test_top1:>8.4f}{a.test_top1 - p.test_top1:>+9.4f}"
              f"{(f'{loss:.3f}' if loss is not None else '-'):>10}")
        if args.layers and a.target is not None:
            print_layers(a)

    # Parent re-evaluation should match its own meta too (same loader, same weights).
    parent_checks = [Check(f"M1 seed{s} eval", abs(p.val_top1 - p.val_top1_meta) <= EVAL_TOL,
                           f"re-evaluated {p.val_top1:.4f} vs meta {p.val_top1_meta:.4f}")
                     for s, p in parents.items()]

    fails, warns = [], []
    for a in audits:
        for c in a.checks:
            if not c.ok:
                (fails if c.fatal else warns).append(f"{a.run_id} seed{a.seed} [{c.name}] {c.detail}")
    for c in parent_checks:
        if not c.ok:
            fails.append(f"[{c.name}] {c.detail}")

    # Epoch 0 at 90% should be far below dense; if it is not, the pruning did not bite.
    for a in audits:
        if a.target is not None and a.target >= 0.9 and a.epoch0_val is not None:
            if parents[a.seed].val_top1 - a.epoch0_val < EPOCH0_MIN_DROP_90:
                fails.append(f"{a.run_id} seed{a.seed} [epoch 0] 90% pruned before fine-tune is "
                             f"{a.epoch0_val:.4f}, almost dense ({parents[a.seed].val_top1:.4f})")

    # M1_ft is only a fair control if it ran the same fine-tune as the pruned runs, unpruned.
    pruned_regimes = {a.regime for a in audits if a.target is not None}
    for a in audits:
        if a.run_id == "M1_ft" and (a.target is not None or a.regime not in pruned_regimes):
            fails.append(f"M1_ft seed{a.seed} [control] regime {a.regime}, pruning target {a.target}; "
                         f"pruned runs used {sorted(pruned_regimes)}")

    print("\nMeans over seeds:")
    by_id: dict[str, list[RunAudit]] = {}
    for a in audits:
        by_id.setdefault(a.run_id, []).append(a)
    ft = {a.seed: a.val_top1_meta for a in by_id.get("M1_ft", [])}
    for run_id, runs in by_id.items():
        final = statistics.mean(r.val_top1_meta for r in runs)
        gap = statistics.mean(r.val_top1_meta - parents[r.seed].val_top1 for r in runs)
        e0 = [r.epoch0_val for r in runs if r.epoch0_val is not None]
        tgap = statistics.mean(r.test_top1 - parents[r.seed].test_top1 for r in runs)
        line = f"{run_id:<9} n={len(runs)}  val {final:.4f}  vs M1 {gap:+.4f}  test vs M1 {tgap:+.4f}"
        if e0:
            line += f"  epoch0 {statistics.mean(e0):.4f}"
        paired = [r.val_top1_meta - ft[r.seed] for r in runs if r.seed in ft and run_id != "M1_ft"]
        if paired:
            line += f"  vs M1_ft {statistics.mean(paired):+.4f} (cost of pruning alone, n={len(paired)})"
        print(line)

    print("\nVerdict:")
    for w in warns:
        print("WARN " + w)
    for f_ in fails:
        print("FAIL " + f_)
    if fails:
        print("\nPROBLEM: at least one check failed (see FAIL lines). The pruned results are not trustworthy yet.")
        raise SystemExit(1)
    print("PRUNING IS REAL: last.pt files hold the target sparsity, conv1/fc are dense, every weight the "
          "global mask removed is still zero after fine-tuning, and val numbers come from the pruned weights.")
    print("Epoch-0 accuracy is context: it is the parent with this script's mask applied, so it shows how much "
          "pruning broke the model before fine-tuning, not that the run was pruned ('masks fixed' shows that).")
    if not ft:
        print("Caveat: pruned runs got 30 more epochs than M1. Run M1_ft (M1 + the same 30-epoch fine-tune, "
              "no pruning) to see how much of 'level with M1' is extra training rather than free sparsity.")


if __name__ == "__main__":
    main()
