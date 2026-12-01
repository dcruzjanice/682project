"""Write data/calib_indices.json: 1,000 train-split indices, 10 per class, seed 0.

    python -m compress.make_calib

Used to calibrate INT8 quantization (M4, M12). Indices point into the official
50k CIFAR-100 training set and are drawn only from the 45k train split.
"""
import argparse
import hashlib
import json

import numpy as np
import yaml
from torchvision.datasets import CIFAR100

from data.datasets import load_split


def digest(indices) -> str:
    payload = json.dumps([int(i) for i in indices], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/recipe.yaml")
    ap.add_argument("--out", default="data/calib_indices.json")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    split = load_split(cfg["data"]["split_file"])
    targets = np.asarray(CIFAR100(cfg["data"]["root"], train=True, download=False).targets)

    rng = np.random.default_rng(args.seed)
    train_idx = split["train"]
    chosen = []
    for c in range(100):
        pool = train_idx[targets[train_idx] == c]
        chosen.extend(rng.choice(pool, size=args.per_class, replace=False).tolist())
    chosen = sorted(int(i) for i in chosen)

    assert len(chosen) == 100 * args.per_class == len(set(chosen))
    assert set(chosen) <= set(train_idx.tolist())
    counts = np.bincount(targets[chosen], minlength=100)
    assert (counts == args.per_class).all()

    doc = {"seed": args.seed, "per_class": args.per_class, "split_sha256": split["sha256"],
           "sha256": digest(chosen), "indices": chosen}
    with open(args.out, "w") as f:
        json.dump(doc, f)
    print(f"wrote {args.out}: {len(chosen)} indices, sha256 {doc['sha256'][:16]}...")


if __name__ == "__main__":
    main()
