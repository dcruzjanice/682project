"""Accuracy, worst-10-class, calibration and negative-flip metrics from saved logits.

    python -m eval.metrics --ids M1 M2
    python -m eval.metrics --ids M1 M2 M3 M4 M5 M6 M7 --seed 0

Reads results/<id>/seed<n>/{val,test}_{logits,labels}.npy and writes
metrics.csv, per_class_accuracy.csv and metrics.json to results/metrics/.
Negative flips are always measured against M1 seed 0. Temperature is fitted on
validation only. Needs only NumPy.
"""
import argparse
import csv
import json
import os
import warnings

import numpy as np

NUM_CLASSES = 100


def log_softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def nll(logits, labels, temperature=1.0):
    logp = log_softmax(logits / temperature)
    return float(-logp[np.arange(len(labels)), labels].mean())


def fit_temperature(val_logits, val_labels, lo=0.05, hi=20.0, iters=80):
    """Temperature minimising validation NLL (golden-section search over log T)."""
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5) - 1) / 2
    f = lambda u: nll(val_logits, val_labels, np.exp(u))
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    t = float(np.exp((a + b) / 2))
    if t < lo * 1.01 or t > hi * 0.99:
        warnings.warn(f"temperature hit the search limit ({t:.3f}); expected only for "
                      "random logits, otherwise check the val logits")
    return t


def ece(logits, labels, temperature=1.0, n_bins=15):
    """Top-label expected calibration error with equal-width confidence bins."""
    p = np.exp(log_softmax(logits / temperature))
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == labels).astype(np.float64)
    bins = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)  # (lo, hi]
    gap = np.bincount(bins, weights=correct - conf, minlength=n_bins)
    return float(np.abs(gap).sum() / len(labels))


def per_class_accuracy(pred, labels):
    total = np.bincount(labels, minlength=NUM_CLASSES)
    if (total == 0).any():
        raise ValueError("some classes have no images")
    return np.bincount(labels, weights=(pred == labels), minlength=NUM_CLASSES) / total


def negative_flip_rate(ref_pred, new_pred, labels):
    """Share of ALL images the reference gets right and the new model gets wrong."""
    return float(((ref_pred == labels) & (new_pred != labels)).mean())


def evaluate(val_logits, val_labels, test_logits, test_labels, ref_pred):
    val_logits = val_logits.astype(np.float64)
    test_logits = test_logits.astype(np.float64)
    pred = test_logits.argmax(axis=1)
    cls = per_class_accuracy(pred, test_labels)
    worst = np.argsort(cls, kind="stable")[:10]
    t = fit_temperature(val_logits, val_labels)
    row = {
        "top1": float((pred == test_labels).mean()),
        "worst10_acc": float(cls[worst].mean()),
        "neg_flip_rate": negative_flip_rate(ref_pred, pred, test_labels),
        "temperature": t,
        "ece_before_ts": ece(test_logits, test_labels),
        "ece_after_ts": ece(test_logits, test_labels, t),
    }
    return row, cls, worst


def load_run(results_dir, run_id, seed):
    d = os.path.join(results_dir, run_id, f"seed{seed}")
    out = {}
    for split, n in (("val", 5000), ("test", 10000)):
        x = np.load(os.path.join(d, f"{split}_logits.npy"))
        y = np.load(os.path.join(d, f"{split}_labels.npy"))
        if x.shape != (n, NUM_CLASSES) or y.shape != (n,):
            raise ValueError(f"{d} {split}: expected [{n}, 100] logits and [{n}] labels, "
                             f"got {x.shape} and {y.shape}")
        if not np.isfinite(x).all():
            raise ValueError(f"{d} {split}: logits contain NaN or inf")
        out[split] = (x, y.astype(np.int64))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", help="output folder (default <results-dir>/metrics)")
    args = p.parse_args()
    out = args.out or os.path.join(args.results_dir, "metrics")

    ref = load_run(args.results_dir, "M1", 0)
    ref_logits, labels = ref["test"]
    ref_pred = ref_logits.argmax(axis=1)

    rows, classes, details = [], {}, {}
    for run_id in args.ids:
        run = load_run(args.results_dir, run_id, args.seed)
        for split in ("val", "test"):
            if not np.array_equal(run[split][1], ref[split][1]):
                raise ValueError(f"{run_id}: {split} labels differ from M1 seed 0 (different order?)")
        row, cls, worst = evaluate(*run["val"], *run["test"], ref_pred)
        rows.append({"id": run_id, "seed": args.seed, **row})
        classes[run_id] = cls
        details[run_id] = {**row, "worst10_classes": worst.tolist()}

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "per_class_accuracy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class"] + list(classes))
        for c in range(NUM_CLASSES):
            w.writerow([c] + [f"{classes[i][c]:.4f}" for i in classes])
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(details, f, indent=2)

    print(f"{'id':<5}{'top1':>8}{'worst10':>9}{'flips':>8}{'T':>7}{'ECE':>8}{'ECE+TS':>8}")
    for r in rows:
        print(f"{r['id']:<5}{r['top1']:>8.2%}{r['worst10_acc']:>9.2%}{r['neg_flip_rate']:>8.2%}"
              f"{r['temperature']:>7.2f}{r['ece_before_ts']:>8.2%}{r['ece_after_ts']:>8.2%}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
