"""Checks for eval/superclass.py with synthetic counts. Run: python -m tests.test_superclass"""
import os
import pickle
import tempfile

import numpy as np

from eval import superclass as sc

rng = np.random.default_rng(1)


def world(tmp, ids, partial=None):
    base = os.path.join(tmp, "data", "cifar-100-python")
    os.makedirs(base)
    fine = np.arange(100).repeat(500)
    coarse = (fine // 5)                                   # classes 5k..5k+4 -> superclass k
    with open(os.path.join(base, "train"), "wb") as f:
        pickle.dump({"fine_labels": fine.tolist(), "coarse_labels": coarse.tolist()}, f)
    with open(os.path.join(base, "meta"), "wb") as f:
        pickle.dump({"fine_label_names": [f"c{i}" for i in range(100)],
                     "coarse_label_names": [f"s{i}" for i in range(20)]}, f)
    labels = np.tile(np.arange(100), 100).astype(np.int64)
    for rid in ids:
        d = os.path.join(tmp, "results", rid, "seed0")
        os.makedirs(d)
        logits = np.zeros((10000, 100), np.float32)
        logits[np.arange(10000), labels] = 1.0               # clean accuracy 100%
        np.save(os.path.join(d, "test_logits.npy"), logits)
        np.save(os.path.join(d, "test_labels.npy"), labels)
        correct = np.zeros((15, 5, 100), np.int64)
        total = np.full((15, 5, 100), 100, np.int64)
        correct[:, :, :] = 50                                # 50% on everything...
        correct[:, :, 10:15] = 20 if rid == "A" else 50      # ...except superclass 2 for model A: 20%
        done = np.ones((15, 5), bool)
        if partial == rid:
            done[0, 0] = False
        np.savez(os.path.join(d, "corruption.npz"), correct=correct, total=total, done=done,
                 corruptions=np.array(["x"] * 15))


def test_superclass_numbers():
    with tempfile.TemporaryDirectory() as tmp:
        world(tmp, ["M1", "A"])
        sc.main(["--ids", "M1", "A", "--results-dir", os.path.join(tmp, "results"),
                 "--data-root", os.path.join(tmp, "data")])
        rows = list(__import__("csv").DictReader(open(os.path.join(tmp, "results", "corruption",
                                                                    "corruption_superclass.csv"))))
        a2 = [r for r in rows if r["id"] == "A" and r["name"] == "s2"][0]
        assert abs(float(a2["corrupted_top1"]) - 0.20) < 1e-9 and abs(float(a2["clean_top1"]) - 1.0) < 1e-9
        assert abs(float(a2["drop_abs"]) - 0.80) < 1e-9
        m1 = [r for r in rows if r["id"] == "M1" and r["name"] == "s7"][0]
        assert abs(float(m1["corrupted_top1"]) - 0.50) < 1e-9
        agree = list(__import__("csv").DictReader(open(os.path.join(tmp, "results", "corruption",
                                                                     "superclass_agreement.csv"))))
        a = [r for r in agree if r["id"] == "A"][0]
        assert abs(float(a["max_abs_diff_in_superclass_corrupted_top1"]) - 0.30) < 1e-9
        assert int(a["worst10_overlap_with_reference"]) in range(0, 11)


def test_unfinished_run_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        world(tmp, ["M1"], partial="M1")
        try:
            sc.main(["--ids", "M1", "--results-dir", os.path.join(tmp, "results"),
                     "--data-root", os.path.join(tmp, "data")])
        except RuntimeError as e:
            assert "finish python -m eval.corruption" in str(e)
            return
        raise AssertionError("an unfinished corruption.npz was accepted")


def test_spearman():
    assert abs(sc.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(sc.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all superclass tests passed")
