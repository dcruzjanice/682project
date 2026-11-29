"""Accuracy, worst-10-class, calibration and negative-flip metrics from saved logits.

    python -m eval.metrics --ids M1 M2
    python -m eval.metrics --ids M1 M2 M3 --seeds 0 1 2

Reads results/<id>/seed<n>/{val,test}_{logits,labels}.npy and meta.json, and writes
to results/metrics/: metrics.csv (one row per run, with 95% bootstrap intervals over
test images), summary.csv (mean and sample std over seeds), per_class_accuracy.csv
and metrics.json. Temperature is fitted on validation only. Needs only NumPy.

neg_flip_rate      against M1 seed 0 (the team plan's definition)
neg_flip_sameseed  against M1 of the same seed (blank if that run is not there)
worst10_acc        each model's own 10 worst test classes (reads low: picked and scored
                   on the same images)
worst10_valpick    the 10 worst classes of M1 seed 0 on VALIDATION, scored on test;
                   the same classes for every model

No interval is given for worst10_acc: resampling re-picks the worst classes and pushes
the interval below the estimate. ECE intervals also lean upward for the same kind of reason.

A run without meta.json is treated as unfinished (--allow-missing-meta to override).
"""
import argparse
import csv
import json
import os
import warnings

import numpy as np

NUM_CLASSES = 100
CI_KEYS = ("top1", "worst10_valpick", "neg_flip_rate", "ece_before_ts", "ece_after_ts")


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


def worst_classes(pred, labels):
    return np.argsort(per_class_accuracy(pred, labels), kind="stable")[:10]


def test_metrics(logits, labels, ref_pred, val_classes, t):
    pred = logits.argmax(axis=1)
    cls = per_class_accuracy(pred, labels)
    return {
        "top1": float((pred == labels).mean()),
        "worst10_acc": float(np.sort(cls)[:10].mean()),
        "worst10_valpick": float(cls[val_classes].mean()),
        "neg_flip_rate": negative_flip_rate(ref_pred, pred, labels),
        "ece_before_ts": ece(logits, labels),
        "ece_after_ts": ece(logits, labels, t),
    }


def bootstrap_ci(logits, labels, ref_pred, val_classes, t, n_boot, seed=0):
    """95% percentile intervals, resampling test images. The same seed gives every run
    the same resamples. Temperature stays fixed at its validation fit."""
    rng = np.random.default_rng(seed)
    pred = logits.argmax(axis=1)
    p = np.exp(log_softmax(logits))
    pt = np.exp(log_softmax(logits / t))
    conf, conf_t = p.max(axis=1), pt.max(axis=1)
    correct = (pred == labels).astype(np.float64)
    flip = ((ref_pred == labels) & (pred != labels)).astype(np.float64)
    bins = [np.clip(np.ceil(c * 15).astype(int) - 1, 0, 14) for c in (conf, conf_t)]
    gaps = [correct - conf, correct - conf_t]
    n = len(labels)
    draws = np.empty((n_boot, len(CI_KEYS)))
    for i in range(n_boot):
        j = rng.integers(0, n, n)
        total = np.bincount(labels[j], minlength=NUM_CLASSES)
        cls = np.bincount(labels[j], weights=correct[j], minlength=NUM_CLASSES) / np.maximum(total, 1)
        e = [np.abs(np.bincount(b[j], weights=g[j], minlength=15)).sum() / n for b, g in zip(bins, gaps)]
        draws[i] = (correct[j].mean(), cls[val_classes].mean(),
                    flip[j].mean(), e[0], e[1])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    out = {}
    for k, a, b in zip(CI_KEYS, lo, hi):
        out[f"{k}_lo"], out[f"{k}_hi"] = float(a), float(b)
    return out


def check_meta(run_dir, allow_missing):
    path = os.path.join(run_dir, "meta.json")
    if not os.path.exists(path):
        if allow_missing:
            warnings.warn(f"{run_dir}: no meta.json, scoring it anyway")
            return
        raise FileNotFoundError(f"{path} missing: the run may be unfinished. Copy meta.json, "
                                "or pass --allow-missing-meta if you know it is complete.")
    with open(path) as f:
        meta = json.load(f)
    if meta.get("deviations_from_recipe"):
        warnings.warn(f"{run_dir} differs from the recipe: {meta['deviations_from_recipe']}")


def load_run(results_dir, run_id, seed, allow_missing_meta=False):
    d = os.path.join(results_dir, run_id, f"seed{seed}")
    check_meta(d, allow_missing_meta)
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


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarise(rows):
    keys = [k for k in rows[0] if k not in ("id", "seed") and not k.endswith(("_lo", "_hi"))]
    out = []
    for run_id in dict.fromkeys(r["id"] for r in rows):
        group = [r for r in rows if r["id"] == run_id]
        row = {"id": run_id, "n_seeds": len(group)}
        for k in keys:
            v = [r[k] for r in group if r[k] != ""]
            row[f"{k}_mean"] = float(np.mean(v)) if v else ""
            row[f"{k}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else ""
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--seeds", "--seed", nargs="+", type=int, default=[0])
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", help="output folder (default <results-dir>/metrics)")
    p.add_argument("--bootstrap", type=int, default=1000, help="resamples; 0 to skip")
    p.add_argument("--allow-missing-meta", action="store_true")
    args = p.parse_args()
    out = args.out or os.path.join(args.results_dir, "metrics")
    load = lambda i, s: load_run(args.results_dir, i, s, args.allow_missing_meta)

    ref = load("M1", 0)
    labels = ref["test"][1]
    ref_pred = ref["test"][0].argmax(axis=1)
    val_classes = worst_classes(ref["val"][0].argmax(axis=1), ref["val"][1])

    rows, classes, details = [], {}, {}
    for seed in args.seeds:
        same_pred = None
        if os.path.exists(os.path.join(args.results_dir, "M1", f"seed{seed}", "test_logits.npy")):
            same = load("M1", seed)
            if not np.array_equal(same["test"][1], labels):
                raise ValueError(f"M1 seed {seed}: test labels differ from M1 seed 0")
            same_pred = same["test"][0].argmax(axis=1)
        for run_id in args.ids:
            run = load(run_id, seed)
            for split in ("val", "test"):
                if not np.array_equal(run[split][1], ref[split][1]):
                    raise ValueError(f"{run_id}: {split} labels differ from M1 seed 0 (different order?)")
            val_logits = run["val"][0].astype(np.float64)
            logits = run["test"][0].astype(np.float64)
            pred = logits.argmax(axis=1)
            t = fit_temperature(val_logits, run["val"][1])
            row = {"id": run_id, "seed": seed,
                   **test_metrics(logits, labels, ref_pred, val_classes, t), "temperature": t,
                   "neg_flip_sameseed": "" if same_pred is None
                   else negative_flip_rate(same_pred, pred, labels)}
            if args.bootstrap:
                row.update(bootstrap_ci(logits, labels, ref_pred, val_classes, t, args.bootstrap))
            rows.append(row)
            name = f"{run_id}_seed{seed}"
            classes[name] = per_class_accuracy(pred, labels)
            details[name] = {**row, "worst10_classes": worst_classes(pred, labels).tolist(),
                             "valpick_classes": val_classes.tolist()}

    os.makedirs(out, exist_ok=True)
    write_csv(os.path.join(out, "metrics.csv"), rows)
    write_csv(os.path.join(out, "summary.csv"), summarise(rows))
    with open(os.path.join(out, "per_class_accuracy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class"] + list(classes))
        for c in range(NUM_CLASSES):
            w.writerow([c] + [f"{classes[i][c]:.4f}" for i in classes])
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(details, f, indent=2)

    print(f"{'id':<5}{'seed':>5}{'top1':>8}{'worst10':>9}{'w10-val':>9}{'flips':>8}{'flips-ss':>9}"
          f"{'T':>7}{'ECE':>8}{'ECE+TS':>8}")
    for r in rows:
        ss = "-" if r["neg_flip_sameseed"] == "" else f"{r['neg_flip_sameseed']:.2%}"
        print(f"{r['id']:<5}{r['seed']:>5}{r['top1']:>8.2%}{r['worst10_acc']:>9.2%}"
              f"{r['worst10_valpick']:>9.2%}{r['neg_flip_rate']:>8.2%}{ss:>9}"
              f"{r['temperature']:>7.2f}{r['ece_before_ts']:>8.2%}{r['ece_after_ts']:>8.2%}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
