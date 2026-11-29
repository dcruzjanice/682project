"""Checks eval/metrics.py on small hand-worked cases and random logits.

    python -m tests.test_metrics
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from eval.metrics import ece, fit_temperature, negative_flip_rate, per_class_accuracy


def main():
    rng = np.random.default_rng(0)

    # flips: reference right on images 0,1,2; new model wrong on 1,2,3 -> 2 of 4
    y = np.array([0, 1, 2, 3])
    assert negative_flip_rate(np.array([0, 1, 2, 0]), np.array([0, 0, 0, 0]), y) == 0.5

    # per class: class c has 2 images, one correct for even c, both for odd c
    y = np.repeat(np.arange(100), 2)
    pred = y.copy()
    pred[::4] = (pred[::4] + 1) % 100
    cls = per_class_accuracy(pred, y)
    assert np.allclose(cls[::2], 0.5) and np.allclose(cls[1::2], 1.0)

    # ECE: every prediction has confidence c and exactly half are right -> |0.5 - c|
    x = np.zeros((1000, 100))
    x[:, 0] = 6.0
    c = np.exp(6) / (np.exp(6) + 99)
    y = np.array([0, 1] * 500)
    assert abs(ece(x, y) - abs(0.5 - c)) < 1e-9

    # temperature: draw labels from softmax(z), then inflate logits 3x -> T should be about 3
    z = rng.normal(0, 3, (20000, 100))
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    y = (p.cumsum(1) < rng.random((len(z), 1))).sum(1).clip(0, 99)
    t = fit_temperature(3 * z, y)
    assert abs(t - 3) < 0.1, t
    assert ece(3 * z, y, t) < ece(3 * z, y)

    # end to end on random logits: top-1 and ECE near 1%, flips near 0.99%
    with tempfile.TemporaryDirectory() as tmp:
        labels = {"val": np.repeat(np.arange(100), 50), "test": np.repeat(np.arange(100), 100)}
        for run in ("M1", "M2"):
            d = os.path.join(tmp, run, "seed0")
            os.makedirs(d)
            with open(os.path.join(d, "meta.json"), "w") as f:
                f.write("{}")
            for s, lab in labels.items():
                np.save(os.path.join(d, f"{s}_labels.npy"), lab)
                np.save(os.path.join(d, f"{s}_logits.npy"),
                        rng.normal(0, 0.5, (len(lab), 100)).astype(np.float32))
        subprocess.check_call([sys.executable, "-m", "eval.metrics", "--ids", "M1", "M2",
                               "--results-dir", tmp, "--bootstrap", "200"])
        with open(os.path.join(tmp, "metrics", "metrics.csv")) as f:
            for r in csv.DictReader(f):
                assert float(r["top1_lo"]) <= float(r["top1"]) <= float(r["top1_hi"])
        # two seeds give a mean and std; a run without meta.json is refused
        for run in ("M1", "M2"):
            shutil.copytree(os.path.join(tmp, run, "seed0"), os.path.join(tmp, run, "seed1"))
        cmd = [sys.executable, "-m", "eval.metrics", "--ids", "M1", "M2", "--seeds", "0", "1",
               "--results-dir", tmp, "--bootstrap", "0"]
        subprocess.check_call(cmd)
        with open(os.path.join(tmp, "metrics", "summary.csv")) as f:
            assert [r["n_seeds"] for r in csv.DictReader(f)] == ["2", "2"]
        os.remove(os.path.join(tmp, "M2", "seed1", "meta.json"))
        assert subprocess.run(cmd, capture_output=True).returncode != 0
    print("all metric tests passed")


if __name__ == "__main__":
    main()
