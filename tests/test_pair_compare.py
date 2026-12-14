"""Checks for eval/pair_compare.py with synthetic runs. Run: python -m tests.test_pair_compare"""
import os
import tempfile
import warnings

import numpy as np

from eval import pair_compare as pc

warnings.simplefilter("ignore")
rng = np.random.default_rng(0)


def make_run(root, run_id, test_pred, val_pred, ty, vy):
    d = os.path.join(root, run_id, "seed0")
    os.makedirs(d)
    for name, pred, y in (("test", test_pred, ty), ("val", val_pred, vy)):
        logits = np.zeros((len(y), 100), np.float32)
        logits[np.arange(len(y)), pred] = 1.0
        np.save(os.path.join(d, f"{name}_logits.npy"), logits)
        np.save(os.path.join(d, f"{name}_labels.npy"), y)


def world(root):
    ty, vy = rng.integers(0, 100, 10000), rng.integers(0, 100, 5000)
    ref_t = np.where(rng.random(10000) < 0.8, ty, (ty + 1) % 100)
    ref_v = np.where(rng.random(5000) < 0.8, vy, (vy + 1) % 100)
    new_t = ref_t.copy()
    new_t[:300] = (ty[:300] + 1) % 100           # force 300 images wrong; only those the ref had right flip
    make_run(root, "REF", ref_t, ref_v, ty, vy)
    make_run(root, "NEW", new_t, ref_v, ty, vy)
    return ty, ref_t, new_t


def test_flip_counts_and_difference():
    with tempfile.TemporaryDirectory() as root:
        ty, ref_t, new_t = world(root)
        pc.main(["--pairs", "NEW:REF", "--results-dir", root, "--bootstrap", "200", "--allow-missing-meta"])
        import csv
        r = list(csv.DictReader(open(os.path.join(root, "pairs", "pair_compare.csv"))))[0]
        want_neg = ((ref_t == ty) & (new_t != ty)).mean()
        want_pos = ((ref_t != ty) & (new_t == ty)).mean()
        assert abs(float(r["neg_flip"]) - want_neg) < 1e-12 and abs(float(r["pos_flip"]) - want_pos) < 1e-12
        assert abs(float(r["diff"]) - ((new_t == ty).mean() - (ref_t == ty).mean())) < 1e-12
        assert float(r["diff_lo"]) <= float(r["diff"]) <= float(r["diff_hi"])
        assert abs(float(r["changed"]) - (new_t != ref_t).mean()) < 1e-12


def test_identical_runs_have_no_flips():
    with tempfile.TemporaryDirectory() as root:
        ty, ref_t, _ = world(root)
        import shutil
        shutil.rmtree(os.path.join(root, "NEW"))
        shutil.copytree(os.path.join(root, "REF"), os.path.join(root, "NEW"))
        pc.main(["--pairs", "NEW:REF", "--results-dir", root, "--bootstrap", "50", "--allow-missing-meta"])
        import csv
        r = list(csv.DictReader(open(os.path.join(root, "pairs", "pair_compare.csv"))))[0]
        assert float(r["neg_flip"]) == 0 and float(r["pos_flip"]) == 0 and float(r["diff"]) == 0


def test_different_labels_are_refused():
    with tempfile.TemporaryDirectory() as root:
        world(root)
        y = np.load(os.path.join(root, "NEW", "seed0", "test_labels.npy"))
        np.save(os.path.join(root, "NEW", "seed0", "test_labels.npy"), (y + 1) % 100)
        try:
            pc.main(["--pairs", "NEW:REF", "--results-dir", root, "--bootstrap", "10", "--allow-missing-meta"])
        except ValueError as e:
            assert "different labels" in str(e)
            return
        raise AssertionError("different labels were accepted")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all pair_compare tests passed")
