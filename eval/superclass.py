"""Which classes and superclasses lose the most under corruption, from saved counts.

    python -m eval.superclass --ids M1 M1_ft M2 M3 M4 M5 M6 M7 --seeds 0

Reads results/<id>/seed<n>/corruption.npz (written by eval.corruption; every one of the
75 corruption x severity cells must be done), test_logits.npy and test_labels.npy for the
clean numbers, and data/raw/cifar-100-python/{train,meta} for the 20 CIFAR-100 superclasses
(5 fine classes each). Needs only NumPy. Writes to --out (default results/corruption):
    corruption_superclass.csv   id, seed, superclass, clean_top1, corrupted_top1, drop_abs, drop_rel
    corruption_class.csv        the same per fine class
    superclass_agreement.csv    Spearman rank correlation of each model's per-superclass
                                corrupted accuracy and drop with M1's (same seed)
and prints, per model, the 3 hardest and 3 easiest superclasses and how many of its 10
worst classes under corruption are also among M1's 10 worst.

Corrupted accuracy pools all 15 corruptions and 5 severities (75 cells x 100 test images
per class). One seed: differences of a point or two between models are inside seed noise.
"""
import argparse
import csv
import os
import pickle

import numpy as np

NUM_CLASSES = 100


def load_superclasses(data_root):
    """(fine -> coarse array [100], fine names or None, coarse names or None)."""
    base = os.path.join(data_root, "cifar-100-python")
    with open(os.path.join(base, "train"), "rb") as f:
        d = pickle.load(f, encoding="latin1")
    fine, coarse = np.asarray(d["fine_labels"]), np.asarray(d["coarse_labels"])
    mapping = np.full(NUM_CLASSES, -1, dtype=np.int64)
    mapping[fine] = coarse
    if (mapping < 0).any():
        raise RuntimeError("could not build the fine -> coarse mapping from cifar-100-python/train")
    fine_names = coarse_names = None
    meta = os.path.join(base, "meta")
    if os.path.exists(meta):
        with open(meta, "rb") as f:
            m = pickle.load(f, encoding="latin1")
        fine_names, coarse_names = list(m["fine_label_names"]), list(m["coarse_label_names"])
    return mapping, fine_names, coarse_names


def per_class_counts(run_dir):
    """Per-class correct and total counts: clean test set and pooled over all corruption cells."""
    z = np.load(os.path.join(run_dir, "corruption.npz"), allow_pickle=False)
    if not z["done"].all():
        raise RuntimeError(f"{run_dir}/corruption.npz: only {int(z['done'].sum())} of {z['done'].size} cells "
                           "are done; finish python -m eval.corruption first")
    logits = np.load(os.path.join(run_dir, "test_logits.npy"))
    labels = np.load(os.path.join(run_dir, "test_labels.npy")).astype(np.int64)
    pred = logits.argmax(1)
    clean_total = np.bincount(labels, minlength=NUM_CLASSES)
    clean_correct = np.bincount(labels[pred == labels], minlength=NUM_CLASSES)
    return (clean_correct, clean_total,
            z["correct"].sum((0, 1)).astype(np.int64), z["total"].sum((0, 1)).astype(np.int64))


def group_sum(x, mapping, n_groups):
    return np.bincount(mapping, weights=x, minlength=n_groups)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def level_rows(run_id, seed, ids, names, clean_c, clean_t, corr_c, corr_t):
    rows = []
    for i, name in zip(ids, names):
        cl, co = clean_c[i] / clean_t[i], corr_c[i] / corr_t[i]
        rows.append({"id": run_id, "seed": seed, "index": int(i), "name": name,
                     "clean_top1": float(cl), "corrupted_top1": float(co),
                     "drop_abs": float(cl - co), "drop_rel": float((cl - co) / cl) if cl > 0 else float("nan")})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--results-dir", default="results")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--out", help="output folder (default <results-dir>/corruption)")
    p.add_argument("--reference", default="M1", help="model the agreement and worst-10 overlap are measured against")
    args = p.parse_args(argv)

    out = args.out or os.path.join(args.results_dir, "corruption")
    mapping, fine_names, coarse_names = load_superclasses(args.data_root)
    n_super = int(mapping.max()) + 1
    super_names = coarse_names or [f"superclass {i}" for i in range(n_super)]
    fine_labels = fine_names or [f"class {i}" for i in range(NUM_CLASSES)]

    sup_rows, cls_rows, agree_rows = [], [], []
    ref = {}
    stats = {}
    for seed in args.seeds:
        for run_id in args.ids:
            run_dir = os.path.join(args.results_dir, run_id, f"seed{seed}")
            cc, ct, kc, kt = per_class_counts(run_dir)
            stats[(run_id, seed)] = (cc, ct, kc, kt)
    for seed in args.seeds:
        ref_key = (args.reference, seed)
        for run_id in args.ids:
            cc, ct, kc, kt = stats[(run_id, seed)]
            sup = level_rows(run_id, seed, range(n_super), super_names,
                             group_sum(cc, mapping, n_super), group_sum(ct, mapping, n_super),
                             group_sum(kc, mapping, n_super), group_sum(kt, mapping, n_super))
            sup_rows += sup
            cls_rows += level_rows(run_id, seed, range(NUM_CLASSES), fine_labels, cc, ct, kc, kt)

            order = sorted(sup, key=lambda r: r["corrupted_top1"])
            print(f"{run_id} seed {seed}")
            print("  hardest superclasses:  " + ", ".join(f"{r['name']} {r['corrupted_top1']:.1%}" for r in order[:3]))
            print("  easiest superclasses:  " + ", ".join(f"{r['name']} {r['corrupted_top1']:.1%}" for r in order[::-1][:3]))
            if ref_key in stats:
                rcc, rct, rkc, rkt = stats[ref_key]
                worst = set(np.argsort(kc / kt, kind="stable")[:10])
                ref_worst = set(np.argsort(rkc / rkt, kind="stable")[:10])
                ref_sup = [r for r in sup_rows if r["id"] == args.reference and r["seed"] == seed]
                row = {"id": run_id, "seed": seed, "reference": args.reference,
                       "worst10_overlap_with_reference": len(worst & ref_worst)}
                if run_id != args.reference and len(ref_sup) == n_super:
                    row["spearman_corrupted_top1"] = spearman([r["corrupted_top1"] for r in sup],
                                                              [r["corrupted_top1"] for r in ref_sup])
                    row["spearman_drop_abs"] = spearman([r["drop_abs"] for r in sup], [r["drop_abs"] for r in ref_sup])
                    row["max_abs_diff_in_superclass_corrupted_top1"] = float(max(
                        abs(a["corrupted_top1"] - b["corrupted_top1"]) for a, b in zip(sup, ref_sup)))
                agree_rows.append(row)
                print(f"  {len(worst & ref_worst)} of its 10 worst classes under corruption are also in "
                      f"{args.reference}'s 10 worst")

    write_csv(os.path.join(out, "corruption_superclass.csv"), sup_rows)
    write_csv(os.path.join(out, "corruption_class.csv"), cls_rows)
    keys = []
    for r in agree_rows:
        keys += [k for k in r if k not in keys]
    for r in agree_rows:
        for k in keys:
            r.setdefault(k, "")
    write_csv(os.path.join(out, "superclass_agreement.csv"), agree_rows)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
