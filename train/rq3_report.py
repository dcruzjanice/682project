#!/usr/bin/env python
"""Check and interpret the RQ3 pipeline runs (order of distillation and pruning).

    python -m train.rq3_report                 # 25% pipelines, seeds 0 1 2
    python -m train.rq3_report --ratio 50      # the 50% variant
    python -m train.rq3_report --seeds 0       # while only seed 0 is done

Pipeline A (M10): M3 (KD ResNet-18) -> pruned -> cross-entropy fine-tune
Pipeline B (M11): M2 (ResNet-18)    -> pruned -> KD fine-tune (teacher M1 seed 0)
Control (M11_ce): M2 -> the same pruned model as B -> cross-entropy fine-tune

Part 1 checks the runs are what the plan says: every stage finished, all pruned models have
the Pipeline A seed 0 widths, each pruned model came from the right source checkpoint, B and
the control start from the identical pruned model, only B uses the teacher (M1 seed 0), and
every fine-tune is the recipe's (30 epochs, lr 0.01). Part 2 gives top-1 per stage (mean and
spread over seeds), the paired differences between pipelines with a 95% bootstrap interval
over test images, and how much the worst-10 test classes of A and B overlap. It ends with a
plain-words reading. Writes results/rq3/rq3_<ratio>.json. Exits 1 if a check fails.
The fine-tune settings it checks against are recipe.yaml -> fine_tune. Needs only NumPy and PyYAML.
"""
import argparse
import heapq
import json
import os
import statistics
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np
import yaml

N_BOOT = 2000
WORST_K = 10


@dataclass(frozen=True)
class Pipelines:
    """Run ids of one pruning ratio."""
    a: str           # Pipeline A, fine-tuned
    b: str           # Pipeline B, fine-tuned
    ctrl: str        # control, fine-tuned
    a_pruned: str    # Pipeline A right after pruning
    b_pruned: str    # Pipeline B (and control) right after pruning


RATIOS = {
    25: Pipelines("M10", "M11", "M11_ce", "M10_pruned", "M11_pruned"),
    50: Pipelines("M10_50", "M11_50", "M11_ce_50", "M10_50_pruned", "M11_50_pruned"),
}
KD = {"temperature": 4, "alpha": 0.9}


class Level(IntEnum):
    OK = 0
    WAIT = 1     # not run yet
    FAIL = 2


@dataclass(frozen=True)
class Check:
    level: Level
    message: str


@dataclass
class Run:
    """One results/<id>/seed<n> folder."""
    run_id: str
    seed: int
    path: str
    meta: Optional[dict]
    prune_meta: Optional[dict]
    val_top1: Optional[float] = None
    test_top1: Optional[float] = None
    test_correct: Optional[np.ndarray] = field(default=None, repr=False)   # bool [N]
    class_acc: Optional[np.ndarray] = field(default=None, repr=False)      # float [100]

    @property
    def finished(self) -> bool:
        return self.meta is not None and self.test_correct is not None


def _json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_run(results_dir: str, run_id: str, seed: int) -> Run:
    path = os.path.join(results_dir, run_id, f"seed{seed}")
    run = Run(run_id, seed, path, _json(os.path.join(path, "meta.json")), _json(os.path.join(path, "prune_meta.json")))
    if run.meta is None or not os.path.exists(os.path.join(path, "test_logits.npy")):
        return run
    scores = {}
    for split in ("val", "test"):
        logits = np.load(os.path.join(path, f"{split}_logits.npy"))
        labels = np.load(os.path.join(path, f"{split}_labels.npy"))
        correct = logits.argmax(1) == labels
        scores[split] = float(correct.mean())
        if split == "test":
            run.test_correct = correct
            run.class_acc = np.bincount(labels, weights=correct, minlength=100) / np.maximum(np.bincount(labels, minlength=100), 1)
    run.val_top1, run.test_top1 = scores["val"], scores["test"]
    return run


class Runs:
    """Every run the report needs, loaded once, keyed by (id, seed)."""

    def __init__(self, results_dir: str, ids, seeds):
        self.seeds = list(seeds)
        self.by_key = {(i, s): load_run(results_dir, i, s) for i in ids for s in self.seeds}
        self.ref0 = load_run(results_dir, "M1", 0)   # the teacher

    def __getitem__(self, key) -> Run:
        return self.by_key[key]


# ---- part 1: checks --------------------------------------------------------------------------

def check_all(runs: Runs, p: Pipelines, inputs: dict, fine_tune: dict) -> list[Check]:
    out = []
    add = lambda lvl, msg: out.append(Check(lvl, msg))

    ref = runs[(p.a, 0)].prune_meta
    if ref is None:
        add(Level.WAIT, f"{p.a} seed 0 is not pruned yet (results/{p.a}/seed0/prune_meta.json): "
                        "every other model takes its widths from it")
        return out
    ref_widths = ref["after"]["widths"]
    narrow = min(ref_widths, key=ref_widths.get)
    add(Level.OK, f"reference widths: {ref['removed_channel_fraction']:.1%} of conv channels removed, "
                  f"narrowest layer {narrow} keeps {ref_widths[narrow]}"
                  + (" (very thin: mention it in Methods)" if ref_widths[narrow] <= 8 else ""))
    if runs.ref0.meta is None:
        add(Level.FAIL, "results/M1/seed0/meta.json is missing: cannot check the teacher")
    teacher_sha = runs.ref0.meta.get("model_sha256") if runs.ref0.meta else None

    for s in runs.seeds:
        a, b, c = runs[(p.a, s)], runs[(p.b, s)], runs[(p.ctrl, s)]
        ap, bp = runs[(p.a_pruned, s)], runs[(p.b_pruned, s)]

        # Pruned models: widths and sources.
        for run, src_id in ((a, inputs["a"]), (b, inputs["b"])):
            pm = run.prune_meta
            if pm is None:
                add(Level.WAIT, f"{run.run_id} seed {s}: not pruned yet")
                continue
            if pm["after"]["widths"] != ref_widths:
                diff = [n for n, w in pm["after"]["widths"].items() if ref_widths.get(n) != w]
                add(Level.FAIL, f"{run.run_id} seed {s}: layer widths differ from {p.a} seed 0 in {diff[:4]}")
            src = runs[(src_id, s)].meta
            if src is None:
                add(Level.FAIL, f"results/{src_id}/seed{s}/meta.json missing: cannot check the pruning source")
            elif pm["source_sha256"] != src["model_sha256"]:
                add(Level.FAIL, f"{run.run_id} seed {s}: pruned from {pm['source']}, which is not {src_id} seed {s}'s last.pt")

        # Pruned stage scored from the right checkpoint.
        for stage, run in ((ap, a), (bp, b)):
            if stage.meta is None:
                add(Level.WAIT, f"{stage.run_id} seed {s}: pruned model not scored yet (train.eval_checkpoint)")
            elif run.prune_meta and stage.meta["checkpoint_sha256"] != run.prune_meta["pruned_init_sha256"]:
                add(Level.FAIL, f"{stage.run_id} seed {s}: scored a different checkpoint than {run.run_id}'s pruned_init.pt")

        # Fine-tunes: init, teacher, recipe.
        for run, init_from, wants_kd in ((a, a, False), (b, b, True), (c, b, False)):
            m = run.meta
            if m is None:
                add(Level.WAIT, f"{run.run_id} seed {s}: fine-tune not finished")
                continue
            if init_from.prune_meta and m["init_sha256"] != init_from.prune_meta["pruned_init_sha256"]:
                add(Level.FAIL, f"{run.run_id} seed {s}: started from a different model than "
                                f"results/{init_from.run_id}/seed{s}/pruned_init.pt")
            if m["regime"] != "fine_tune" or m["epochs"] != fine_tune["epochs"] or m["lr"] != fine_tune["lr"]:
                add(Level.FAIL, f"{run.run_id} seed {s}: {m['regime']}, {m['epochs']} epochs, lr {m['lr']} "
                                f"(recipe: fine_tune, {fine_tune['epochs']} epochs, lr {fine_tune['lr']})")
            if m.get("deviations_from_recipe"):
                add(Level.FAIL, f"{run.run_id} seed {s}: differs from the recipe: {m['deviations_from_recipe']}")
            if wants_kd:
                if m["teacher_sha256"] is None:
                    add(Level.FAIL, f"{run.run_id} seed {s}: no teacher; Pipeline B needs the KD fine-tune")
                elif teacher_sha and m["teacher_sha256"] != teacher_sha:
                    add(Level.FAIL, f"{run.run_id} seed {s}: teacher is not M1 seed 0")
                elif {k: m["kd"][k] for k in KD} != KD:
                    add(Level.FAIL, f"{run.run_id} seed {s}: KD settings {m['kd']} (plan: T 4, alpha 0.9)")
            elif m["teacher_sha256"] is not None:
                add(Level.FAIL, f"{run.run_id} seed {s}: has a teacher, but this one is cross-entropy only")

        sizes = {r.run_id: r.meta["params_total"] for r in (a, b, c) if r.meta}
        if len(set(sizes.values())) > 1:
            add(Level.FAIL, f"seed {s}: final models differ in size {sizes}; they must share one architecture")

    if not any(c.level > Level.OK for c in out[1:]):
        add(Level.OK, f"all {len(runs.seeds)} seed(s): same architecture as {p.a} seed 0, right sources, "
                      "B and control from the same pruned model, KD only in B, recipe fine-tunes")
    return out


# ---- part 2: numbers --------------------------------------------------------------------------

@dataclass(frozen=True)
class StageRow:
    pipeline: str
    stage: str
    run_id: str
    seeds: int
    val_mean: float
    test_mean: float
    test_sd: Optional[float]
    params: Optional[int]


@dataclass(frozen=True)
class Diff:
    name: str
    what_it_measures: str
    per_seed: list                 # test top-1 differences, points
    mean: float                    # points
    ci_low: float                  # 95% bootstrap over test images, points
    ci_high: float
    same_sign_seeds: int


@dataclass(frozen=True)
class Overlap:
    pair: str
    per_seed: list                 # shared classes among the two worst-10 sets
    mean: float
    chance: float


def stage_row(runs: Runs, pipeline: str, stage: str, run_id: str) -> Optional[StageRow]:
    done = [runs[(run_id, s)] for s in runs.seeds if runs[(run_id, s)].finished]
    if not done:
        return None
    tests = [r.test_top1 for r in done]
    return StageRow(pipeline, stage, run_id, len(done), statistics.mean(r.val_top1 for r in done),
                    statistics.mean(tests), statistics.stdev(tests) if len(tests) > 1 else None,
                    done[0].meta.get("params_total"))


def paired_diff(runs: Runs, x: str, y: str, name: str, what: str, rng) -> Optional[Diff]:
    """x - y in test top-1, paired by seed; interval from resampling test images (seed-averaged)."""
    pairs = [(runs[(x, s)], runs[(y, s)]) for s in runs.seeds]
    pairs = [(a, b) for a, b in pairs if a.finished and b.finished]
    if not pairs:
        return None
    per_seed = [100 * (a.test_top1 - b.test_top1) for a, b in pairs]
    d = np.mean([a.test_correct.astype(np.float32) - b.test_correct for a, b in pairs], axis=0)   # [N]
    boot = np.concatenate([100 * d[rng.integers(0, len(d), size=(100, len(d)))].mean(axis=1)
                           for _ in range(N_BOOT // 100)])   # 100 resamples at a time keeps memory small
    lo, hi = np.percentile(boot, [2.5, 97.5])
    sign = np.sign(statistics.mean(per_seed))
    return Diff(name, what, [round(v, 2) for v in per_seed], round(float(100 * d.mean()), 2),
                round(float(lo), 2), round(float(hi), 2), int(sum(np.sign(v) == sign for v in per_seed)))


def worst_classes(class_acc: np.ndarray, k: int = WORST_K) -> set:
    """The k classes with the lowest test accuracy; ties go to the lower class index."""
    return set(heapq.nsmallest(k, range(len(class_acc)), key=lambda c: (class_acc[c], c)))


def overlap(runs: Runs, x: str, y: str) -> Optional[Overlap]:
    shared = [len(worst_classes(runs[(x, s)].class_acc) & worst_classes(runs[(y, s)].class_acc))
              for s in runs.seeds if runs[(x, s)].finished and runs[(y, s)].finished]
    if not shared:
        return None
    return Overlap(f"{x} vs {y}", shared, statistics.mean(shared), WORST_K * WORST_K / 100)


def reading(diffs: dict, overlaps: dict) -> list[str]:
    """Plain-words reading of the numbers."""
    out = []

    def verdict(d: Diff, better: str, worse: str) -> str:
        n = len(d.per_seed)
        ci = f"95% CI {d.ci_low:+.2f} to {d.ci_high:+.2f}"
        if d.ci_low <= 0 <= d.ci_high:
            return f"{better} and {worse} are within noise: {d.mean:+.2f} points, {ci} includes zero."
        lead, lag = (better, worse) if d.mean > 0 else (worse, better)
        if d.same_sign_seeds < n:
            return (f"{lead} leans ahead of {lag} by {abs(d.mean):.2f} points ({ci}), but only on "
                    f"{d.same_sign_seeds} of {n} seeds, so treat it as not settled.")
        seeds = f", on all {n} seeds" if n > 1 else " (one seed only)"
        return f"{lead} is ahead of {lag} by {abs(d.mean):.2f} points ({ci}){seeds}."

    if "A-B" in diffs:
        out.append("Order (A vs B): " + verdict(diffs["A-B"], "Pipeline A (distill, then prune)", "Pipeline B (prune, then distill)"))
    if "B-ctrl" in diffs:
        out.append("Loss type (B vs control, same pruned start): " + verdict(diffs["B-ctrl"], "the KD fine-tune", "the cross-entropy fine-tune"))
    if "A-ctrl" in diffs:
        out.append("Distill first vs never, both cross-entropy (A vs control): "
                   + verdict(diffs["A-ctrl"], "Pipeline A", "the control")
                   + " This compares whole source models (M3 vs M2), not only the order.")
    trio = [diffs.get(k) for k in ("A-B", "A-ctrl", "B-ctrl")]
    if all(trio) and len({len(d.per_seed) for d in trio}) == 1:
        ab, ac, bc = trio
        out.append(f"Split of the A-B gap: A-B ({ab.mean:+.2f}) = A-ctrl ({ac.mean:+.2f}, what starting from the "
                   f"distilled model adds) minus B-ctrl ({bc.mean:+.2f}, what the KD fine-tune adds to B).")
    if trio[0]:
        out.append("The intervals cover test-image sampling only; the seed spread (sd column, per-seed lists) is the other half.")
    ab = overlaps.get("A-B")
    if ab:
        ref = overlaps.get("M3-M2")
        line = f"Worst-10 classes: A and B share {ab.mean:.1f} of 10 on average (chance is {ab.chance:.0f})"
        if ref:
            line += f"; the unpruned inputs M3 and M2 share {ref.mean:.1f}. "
            if ab.mean >= ref.mean - 1:
                line += "So A and B are no more different in their weakest classes than their inputs already were."
            else:
                line += ("A and B differ more in their weakest classes than their inputs did "
                         "(with 100 test images per class these sets are noisy, so check the per-seed values).")
        out.append(line + ("" if ref else "."))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratio", type=int, choices=sorted(RATIOS), default=25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--recipe", default="configs/recipe.yaml")
    args = ap.parse_args()
    with open(args.recipe) as f:
        fine_tune = yaml.safe_load(f)["fine_tune"]

    p = RATIOS[args.ratio]
    inputs = {"a": "M3", "b": "M2"}
    runs = Runs(args.results_dir, ["M2", "M3", p.a, p.b, p.ctrl, p.a_pruned, p.b_pruned], args.seeds)
    rng = np.random.default_rng(0)

    checks = check_all(runs, p, inputs, fine_tune)
    print(f"RQ3 pipelines, {args.ratio}% channels removed, seeds {args.seeds}\n\nChecks")
    for c in checks:
        print(f"  {c.level.name:<4} {c.message}")

    stages = [("A", "input (M3)", "M3"), ("A", "pruned", p.a_pruned), ("A", "fine-tuned CE", p.a),
              ("B", "input (M2)", "M2"), ("B", "pruned", p.b_pruned), ("B", "fine-tuned KD", p.b),
              ("control", "pruned (same as B)", p.b_pruned), ("control", "fine-tuned CE", p.ctrl)]
    rows = [r for r in (stage_row(runs, *s) for s in stages) if r]
    print("\nTop-1 per stage (mean over finished seeds; sd = spread over seeds)")
    print(f"  {'pipeline':<9}{'stage':<20}{'id':<15}{'seeds':>5}{'val':>8}{'test':>8}{'sd':>7}{'params':>12}")
    for r in rows:
        sd = f"{100 * r.test_sd:.2f}" if r.test_sd is not None else "-"
        params = f"{r.params:,}" if r.params else "-"
        print(f"  {r.pipeline:<9}{r.stage:<20}{r.run_id:<15}{r.seeds:>5}{100 * r.val_mean:>8.2f}"
              f"{100 * r.test_mean:>8.2f}{sd:>7}{params:>12}")

    specs = {"A-B": (p.a, p.b, "order, mixed with loss type"),
             "B-ctrl": (p.b, p.ctrl, "KD vs CE fine-tune on the same pruned model"),
             "A-ctrl": (p.a, p.ctrl, "distilled vs plain source, both CE")}
    diffs = {k: d for k, (x, y, w) in specs.items() if (d := paired_diff(runs, x, y, k, w, rng))}
    if diffs:
        print("\nPaired differences in test top-1 (points; 95% bootstrap CI over test images)")
        for d in diffs.values():
            print(f"  {d.name:<7}{d.mean:>+7.2f}  [{d.ci_low:+.2f}, {d.ci_high:+.2f}]  per seed {d.per_seed}  ({d.what_it_measures})")

    overlaps = {k: o for k, (x, y) in {"A-B": (p.a, p.b), "B-ctrl": (p.b, p.ctrl), "M3-M2": ("M3", "M2")}.items()
                if (o := overlap(runs, x, y))}
    if overlaps:
        print(f"\nWorst-{WORST_K} test classes shared (of {WORST_K}; chance {WORST_K * WORST_K / 100:.0f})")
        for o in overlaps.values():
            print(f"  {o.pair:<22} per seed {o.per_seed}  mean {o.mean:.1f}")

    level = max((c.level for c in checks), default=Level.OK)
    print("\nReading")
    if level == Level.FAIL:
        print("  A check FAILED: fix that run before reading the numbers.")
    for line in reading(diffs, overlaps):
        print(f"  {line}")
    if level == Level.WAIT:
        print("  Some runs are not done yet (WAIT lines above); numbers cover the finished seeds only.")
    print(f"\nverdict: {'PROBLEM' if level == Level.FAIL else 'OK' if level == Level.OK else 'INCOMPLETE'}")

    os.makedirs(os.path.join(args.results_dir, "rq3"), exist_ok=True)
    out = os.path.join(args.results_dir, "rq3", f"rq3_{args.ratio}.json")
    with open(out, "w") as f:
        json.dump({"ratio": args.ratio, "seeds": args.seeds, "checks": [asdict(c) | {"level": c.level.name} for c in checks],
                   "stages": [asdict(r) for r in rows], "diffs": [asdict(d) for d in diffs.values()],
                   "overlaps": [asdict(o) for o in overlaps.values()]}, f, indent=2, default=float)
    print(f"wrote {out}")
    raise SystemExit(1 if level == Level.FAIL else 0)


if __name__ == "__main__":
    main()
