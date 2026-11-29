"""Gap between M1 seed 0 and other runs, overall and on M1's 10 worst validation
classes, with a paired bootstrap over test images. Also reports whether the 10th and
11th worst classes tie, and how much the hard-class gap depends on the tie-break.

    python3 -m eval.gap_ci
    python3 -m eval.gap_ci --ids M2 M3 --seeds 0 1 2
"""
import argparse

import numpy as np

from eval.metrics import load_run, per_class_accuracy, worst_classes

K = 10


def tie_report(val_acc):
    """Return (classes surely in the worst K, classes tied at the cut, free slots)."""
    cut = np.sort(val_acc)[K - 1]
    sure = np.flatnonzero(val_acc < cut)
    tied = np.flatnonzero(val_acc == cut)
    return sure, tied, K - len(sure)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", nargs="+", default=["M2"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--results-dir", default="results")
    p.add_argument("--bootstrap", type=int, default=10000)
    args = p.parse_args()

    ref = load_run(args.results_dir, "M1", 0)
    (val_x, val_y), (test_x, y) = ref["val"], ref["test"]
    val_pred = val_x.argmax(1)
    chosen = worst_classes(val_pred, val_y)
    val_acc = per_class_accuracy(val_pred, val_y)
    hard = np.isin(y, chosen)
    ref_correct = (test_x.argmax(1) == y).astype(float)

    ranked = np.sort(val_acc)
    sure, tied, slots = tie_report(val_acc)
    print(f"M1 val accuracy, 10th worst {ranked[K - 1]:.0%}, 11th worst {ranked[K]:.0%}")
    if len(tied) > slots:
        print(f"TIE: {len(tied)} classes {tied.tolist()} share {slots} slot(s); "
              "the lowest class index wins")
    else:
        print("no tie at the cut: the set of 10 classes does not depend on class order")

    for seed in args.seeds:
        for run_id in args.ids:
            run = load_run(args.results_dir, run_id, seed)
            for split in ("val", "test"):
                if not np.array_equal(run[split][1], ref[split][1]):
                    raise ValueError(f"{run_id} seed {seed}: {split} labels differ from M1 seed 0")
            d = ref_correct - (run["test"][0].argmax(1) == y)
            rng = np.random.default_rng(0)
            s = []
            for _ in range(args.bootstrap):
                j = rng.integers(0, len(y), len(y))
                s.append((d[j].mean(), d[j][hard[j]].mean()))
            s = np.array(s)
            print(f"\nM1 seed 0 minus {run_id} seed {seed}")
            for name, point, v in (("top-1 gap", d.mean(), s[:, 0]),
                                   ("hard-class gap", d[hard].mean(), s[:, 1]),
                                   ("hard minus top-1", d[hard].mean() - d.mean(), s[:, 1] - s[:, 0])):
                lo, hi = np.percentile(v, [2.5, 97.5])
                print(f"{name:<18}{100 * point:6.1f} pts   95% CI [{100 * lo:.1f}, {100 * hi:.1f}]")
            if len(tied) > slots:
                gap = np.array([d[y == c].mean() for c in range(len(val_acc))])
                t = np.sort(gap[tied])
                low = np.concatenate([gap[sure], t[:slots]]).mean()
                high = np.concatenate([gap[sure], t[-slots:]]).mean()
                every = d[np.isin(y, np.concatenate([sure, tied]))].mean()
                print(f"hard-class gap over all tie-breaks: {100 * low:.1f} to {100 * high:.1f} pts; "
                      f"with every tied class ({len(sure) + len(tied)} classes): {100 * every:.1f}")


if __name__ == "__main__":
    main()
