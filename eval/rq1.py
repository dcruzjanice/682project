"""RQ1: how well do paper proxies predict real batch-size-1 CPU latency?

    python -m eval.rq1 [--seed 0]

Reads results/latency.csv. For every runtime and thread count, computes the Spearman rank
correlation between median latency and each proxy (params, nonzero params, FLOPs, file size)
across models, with a 95% bootstrap interval over models. Two subsets: "all" models, and
"float" (INT8 models M4, M12 and *_int8 left out, so precision is the same for every model).
Writes results/rq1_spearman.csv.
"""
import argparse
import csv
import os

import numpy as np

PROXIES = ["params", "nonzero_params", "flops", "file_size_mb"]
INT8_IDS = {"M4", "M12"}


def is_int8(mid):
    return mid in INT8_IDS or mid.endswith("_int8")


def rank(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):                      # average the ranks of ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def bootstrap_ci(a, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rho = spearman(a[idx], b[idx])
        if np.isfinite(rho):
            vals.append(rho)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/latency.csv")
    ap.add_argument("--out", default="results/rq1_spearman.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.csv) as f:
        rows = [r for r in csv.DictReader(f) if int(r["seed"]) == args.seed]

    out_rows = []
    for subset in ("all", "float"):
        for runtime in sorted({r["runtime"] for r in rows}):
            for threads in sorted({int(r["threads"]) for r in rows}):
                sel = [r for r in rows if r["runtime"] == runtime and int(r["threads"]) == threads
                       and (subset == "all" or not is_int8(r["id"]))]
                if len(sel) < 4:
                    continue
                lat = np.array([float(r["median_ms"]) for r in sel])
                for proxy in PROXIES:
                    x = np.array([float(r[proxy]) for r in sel])
                    rho = spearman(x, lat)
                    lo, hi = bootstrap_ci(x, lat)
                    out_rows.append({"subset": subset, "runtime": runtime, "threads": threads,
                                     "proxy": proxy, "rho": round(rho, 3), "ci_low": round(lo, 3),
                                     "ci_high": round(hi, 3), "n_models": len(sel)})

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    for r in out_rows:
        print(f"{r['subset']:5s} {r['runtime']:12s} {r['threads']}t  {r['proxy']:15s} "
              f"rho {r['rho']:+.2f}  [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]  n={r['n_models']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
