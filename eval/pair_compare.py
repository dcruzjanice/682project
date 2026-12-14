"""Compare a compressed run with its own reference run, image by image.

    python3 -m eval.pair_compare --pairs M12:M2 M10_int8:M10 M11_int8:M11 M4:M1 --seeds 0 --allow-missing-meta

Each pair is NEW:REFERENCE, both from the same seed. For the test set it reports
top-1 of each, the difference (NEW minus REFERENCE) with a 95% paired bootstrap interval
over test images, and the image-level changes:
    neg_flip   share of ALL test images the reference gets right and NEW gets wrong
    pos_flip   share the reference gets wrong and NEW gets right
    changed    share where the two predict different classes
and the same difference restricted to the REFERENCE's 10 worst classes on validation
(hard classes). Use it to ask what one step (for example INT8 quantization) cost on top
of the model it was made from. Needs only NumPy. Writes results/pairs/pair_compare.csv.

eval.metrics reports flips against M1 seed 0 only; use this for any other baseline.
Add --allow-missing-meta for INT8 runs, which have quant_meta.json instead of meta.json.
"""
import argparse
import csv
import os

import numpy as np

from eval.metrics import load_run, per_class_accuracy, worst_classes


def compare(new, ref, n_boot=10000, seed=0):
    """Paired comparison of two runs' test predictions. new, ref: load_run() outputs."""
    (nv_x, nv_y), (nt_x, nt_y) = new["val"], new["test"]
    (rv_x, rv_y), (rt_x, rt_y) = ref["val"], ref["test"]
    if not (np.array_equal(nt_y, rt_y) and np.array_equal(nv_y, rv_y)):
        raise ValueError("the two runs have different labels: not the same split")
    npred, rpred = nt_x.argmax(1), rt_x.argmax(1)
    n_ok, r_ok = npred == nt_y, rpred == nt_y
    hard_classes = worst_classes(rv_x.argmax(1), rv_y)
    hard = np.isin(nt_y, hard_classes)
    rng = np.random.default_rng(seed)
    diffs, hdiffs = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, len(nt_y), len(nt_y))
        diffs[i] = n_ok[j].mean() - r_ok[j].mean()
        h = hard[j]
        hdiffs[i] = n_ok[j][h].mean() - r_ok[j][h].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    hlo, hhi = np.percentile(hdiffs, [2.5, 97.5])
    return {
        "new_top1": float(n_ok.mean()), "ref_top1": float(r_ok.mean()),
        "diff": float(n_ok.mean() - r_ok.mean()), "diff_lo": float(lo), "diff_hi": float(hi),
        "hard_diff": float(n_ok[hard].mean() - r_ok[hard].mean()), "hard_diff_lo": float(hlo), "hard_diff_hi": float(hhi),
        "neg_flip": float((r_ok & ~n_ok).mean()), "pos_flip": float((~r_ok & n_ok).mean()),
        "changed": float((npred != rpred).mean()),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", nargs="+", required=True, help="NEW:REFERENCE, e.g. M12:M2")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", help="output folder (default <results-dir>/pairs)")
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--allow-missing-meta", action="store_true")
    args = p.parse_args(argv)

    rows = []
    print(f"{'pair':20s} {'seed':>4s} {'new':>7s} {'ref':>7s} {'diff [95% CI]':>24s} {'hard diff [CI]':>24s} "
          f"{'neg flip':>9s} {'pos flip':>9s} {'changed':>8s}")
    for pair in args.pairs:
        if pair.count(":") != 1:
            raise SystemExit(f"{pair!r}: write each pair as NEW:REFERENCE, for example M12:M2")
        new_id, ref_id = pair.split(":")
        for seed in args.seeds:
            r = compare(load_run(args.results_dir, new_id, seed, args.allow_missing_meta),
                        load_run(args.results_dir, ref_id, seed, args.allow_missing_meta), args.bootstrap)
            rows.append({"new": new_id, "reference": ref_id, "seed": seed, **r})
            print(f"{pair:20s} {seed:4d} {r['new_top1']:7.2%} {r['ref_top1']:7.2%} "
                  f"{r['diff'] * 100:+6.2f} [{r['diff_lo'] * 100:+.2f},{r['diff_hi'] * 100:+.2f}]   "
                  f"{r['hard_diff'] * 100:+6.2f} [{r['hard_diff_lo'] * 100:+.2f},{r['hard_diff_hi'] * 100:+.2f}]   "
                  f"{r['neg_flip']:9.2%} {r['pos_flip']:9.2%} {r['changed']:8.2%}")
    out = args.out or os.path.join(args.results_dir, "pairs")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pair_compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
