#!/usr/bin/env python
"""Read run folders and say whether training looks healthy.

    python -m train.check_runs results/M1/seed0 results/M2/seed0

For each run: finished or still going (with an ETA), best and latest val top-1, and
problems found in train_log.jsonl (non-finite loss, loss spikes, not learning, val
collapse, a run that stopped writing). Exits 1 if any run has a FAIL.
"""
import argparse
import json
import math
import os
import statistics
import time
from collections import deque
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from enum import IntEnum
from typing import Optional

import yaml

SPIKE_WINDOW = 10        # epochs of history a spike is measured against
SPIKE_RATIO = 1.5        # train loss above 1.5x the recent minimum counts as a spike
COLLAPSE_DROP = 0.10     # median of the last 5 val top-1 this far below the best (single epochs swing at lr 0.1)
NOT_LEARNING = (10, 0.10)  # after 10 epochs, best val top-1 still under 10%
FINAL_FLOOR = 0.70       # CIFAR-100 ResNet-18/50 with crop+flip+Cutout land well above this, even at 100 epochs
STALL_FACTOR = 3         # no log write for 3x the usual epoch time (and at least 10 min)


@dataclass(frozen=True)
class Epoch:
    epoch: int
    train_loss: float
    lr: float
    train_time_s: float                 # cumulative, carried across resumes
    val_top1: Optional[float] = None
    val_nll: Optional[float] = None


_EPOCH_FIELDS = {f.name for f in fields(Epoch)}


@dataclass
class Run:
    path: str
    epochs: list[Epoch]
    meta: Optional[dict]                # present once the run has finished
    target_epochs: int
    last_write: Optional[float]         # mtime of train_log.jsonl

    @property
    def finished(self) -> bool:
        return self.meta is not None

    @property
    def run_id(self) -> str:
        return self.meta["id"] if self.meta else os.path.basename(os.path.dirname(os.path.normpath(self.path)))

    def epoch_seconds(self) -> list[float]:
        prev, out = 0.0, []
        for e in self.epochs:
            out.append(e.train_time_s - prev)
            prev = e.train_time_s
        return out


def load_run(path: str, target_epochs: Optional[int] = None) -> Run:
    log_path = os.path.join(path, "train_log.jsonl")
    epochs = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            epochs = [Epoch(**{k: v for k, v in json.loads(line).items() if k in _EPOCH_FIELDS})
                      for line in f if line.strip()]
    meta_path = os.path.join(path, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else None
    target = meta["epochs"] if meta else target_epochs
    mtime = os.path.getmtime(log_path) if os.path.exists(log_path) else None
    return Run(path, epochs, meta, target or len(epochs), mtime)


class Level(IntEnum):
    OK = 0
    WARN = 1
    FAIL = 2


@dataclass(frozen=True)
class Finding:
    level: Level
    message: str


@dataclass
class Report:
    run: Run
    best: Optional[Epoch]
    latest: Optional[Epoch]
    eta: Optional[datetime]
    findings: list[Finding] = field(default_factory=list)

    @property
    def level(self) -> Level:
        return max((f.level for f in self.findings), default=Level.OK)


def rolling_min_before(values: list[float], window: int) -> list[Optional[float]]:
    """out[i] = min(values[i-window:i]), None for i == 0. Monotonic deque: O(n) time, O(window) space."""
    out, dq = [], deque()   # dq holds indices whose values increase from front to back
    for i, v in enumerate(values):
        while dq and dq[0] < i - window:
            dq.popleft()
        out.append(values[dq[0]] if dq else None)
        while dq and values[dq[-1]] >= v:
            dq.pop()
        dq.append(i)
    return out


def check(run: Run, now: float) -> Report:
    eps = run.epochs
    with_val = [e for e in eps if e.val_top1 is not None]
    best = max(with_val, key=lambda e: e.val_top1, default=None)
    latest = with_val[-1] if with_val else None
    rep = Report(run, best, latest, None)
    add = lambda lvl, msg: rep.findings.append(Finding(lvl, msg))

    if not eps:
        add(Level.OK, "not started, or the first epoch has not finished yet")
        return rep

    bad = next((e for e in eps if not all(math.isfinite(x) for x in (e.train_loss, e.val_nll or 0.0))), None)
    if bad:
        add(Level.FAIL, f"non-finite loss at epoch {bad.epoch}: the run diverged; restart it with --no-resume")

    losses = [e.train_loss for e in eps]
    spikes = [eps[i].epoch for i, m in enumerate(rolling_min_before(losses, SPIKE_WINDOW))
              if m is not None and math.isfinite(losses[i]) and losses[i] > SPIKE_RATIO * m]
    if spikes:
        add(Level.WARN, f"train loss spiked above {SPIKE_RATIO}x its recent minimum at epoch(s) {spikes}")

    min_epochs, min_top1 = NOT_LEARNING
    if best and len(eps) >= min_epochs and best.val_top1 < min_top1:
        add(Level.FAIL, f"not learning: best val top-1 is {best.val_top1:.1%} after {len(eps)} epochs")
    recent = statistics.median(e.val_top1 for e in with_val[-5:]) if with_val else None
    if best and recent is not None and recent < best.val_top1 - COLLAPSE_DROP:
        add(Level.WARN, f"val top-1 over the last 5 epochs (median {recent:.1%}) fell from "
                        f"{best.val_top1:.1%} at epoch {best.epoch}")

    secs = run.epoch_seconds()
    typical = statistics.median(secs[-5:])
    if run.finished:
        final = run.meta.get("final_val_top1")
        if final is not None and final < FINAL_FLOOR and not run.meta.get("deviations_from_recipe"):
            add(Level.WARN, f"final val top-1 {final:.1%} is below the {FINAL_FLOOR:.0%} expected for this recipe")
    else:
        idle = now - run.last_write
        if idle > max(STALL_FACTOR * typical, 600):
            add(Level.WARN, f"no new epoch for {idle / 3600:.1f} h (usual epoch {typical:.0f} s): it looks stopped. "
                            "Rerun the same train command to resume.")
        else:
            rep.eta = datetime.now() + timedelta(seconds=(run.target_epochs - len(eps)) * typical)
    return rep


def describe(rep: Report) -> str:
    r = rep.run
    lines = [f"{r.run_id} ({r.path}): " + (
        f"finished, {r.meta['epochs']} epochs, {r.meta['gpu_hours']:.2f} h on {r.meta['device']}, "
        f"final val top-1 {r.meta['final_val_top1']:.1%}" if r.finished else
        f"epoch {len(r.epochs)}/{r.target_epochs}" + (f", ETA {rep.eta:%a %H:%M}" if rep.eta else ""))]
    if rep.best:
        lines.append(f"  best val top-1 {rep.best.val_top1:.1%} (epoch {rep.best.epoch}), "
                     f"latest {rep.latest.val_top1:.1%} (epoch {rep.latest.epoch})")
    lines += [f"  {f.level.name}: {f.message}" for f in rep.findings]
    lines.append(f"  verdict: {rep.level.name}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders, e.g. results/M1/seed0")
    p.add_argument("--recipe", default="configs/recipe.yaml")
    p.add_argument("--epochs", type=int, help="target epochs of unfinished runs (default: recipe from_scratch)")
    args = p.parse_args()
    target = args.epochs or yaml.safe_load(open(args.recipe))["from_scratch"]["epochs"]

    now = time.time()
    reports = [check(load_run(path, target), now) for path in args.runs]
    print("\n\n".join(describe(r) for r in reports))
    if any(r.run.finished and r.run.run_id == "M1" and not r.run.meta.get("deviations_from_recipe")
           and r.level < Level.FAIL for r in reports):
        print("\nM1 is finished and healthy: it can be the teacher for M3.")
    raise SystemExit(1 if any(r.level == Level.FAIL for r in reports) else 0)


if __name__ == "__main__":
    main()
