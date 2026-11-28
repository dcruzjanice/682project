#!/usr/bin/env python
"""Write the fixed split ONCE to data/split_indices.json. Commit it; never regenerate.

45,000 train / 5,000 validation from the official 50k CIFAR-100 training set,
exactly 50 validation images per class (seeded). The test set is the official
10k test set and needs no index file. Run from the repo root:

    python -m data.make_split --root data/raw --download
"""
import argparse
import json
import os

import numpy as np

from data.datasets import split_digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/raw")
    p.add_argument("--out", default="data/split_indices.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-per-class", type=int, default=50)
    p.add_argument("--download", action="store_true")
    p.add_argument("--force", action="store_true", help="overwrite an existing split (team agreement only)")
    a = p.parse_args()

    if os.path.exists(a.out) and not a.force:
        raise SystemExit(f"{a.out} already exists. The split is fixed; use --force only if the team agrees.")

    from torchvision.datasets import CIFAR100
    y = np.asarray(CIFAR100(a.root, train=True, download=a.download).targets)
    CIFAR100(a.root, train=False, download=a.download)   # fetch the test set too

    rng = np.random.default_rng(a.seed)
    val = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), a.val_per_class, replace=False)
                                  for c in range(100)]))
    train = np.setdiff1d(np.arange(len(y)), val)
    split = {"train": train.tolist(), "val": val.tolist()}
    doc = {
        "description": "Fixed CIFAR-100 split: 45k train / 5k val (50 per class) from the official "
                       "training set. Test = the official 10k test set.",
        "seed": a.seed, "val_per_class": a.val_per_class,
        "n_train": len(train), "n_val": len(val),
        "sha256": split_digest(split),
        **split,
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(doc, f)
    print(f"wrote {a.out}: {len(train)} train, {len(val)} val, sha256 {doc['sha256'][:12]}...")


if __name__ == "__main__":
    main()
