"""Checks for eval/corruption.py with synthetic data. Run: python -m tests.test_corruption"""
import os
import tempfile
import warnings

import numpy as np

from eval import corruption as c

warnings.simplefilter("ignore")
rng = np.random.default_rng(0)


class FakePredictor:
    """Predicts the true class from a code hidden in pixel [0,0,0] (a perfect model, minus errors)."""
    fixed_batch = None

    def __init__(self, wrong_every=0):
        self.wrong_every, self.calls = wrong_every, 0

    def __call__(self, x):
        # undo normalisation of channel 0, pixel (0,0) -> class code
        code = np.rint((x[:, 0, 0, 0] * c.STD[0] + c.MEAN[0]) * 255).astype(int)
        logits = np.zeros((len(x), 100), np.float32)
        logits[np.arange(len(x)), code] = 5.0
        if self.wrong_every:
            wrong = (np.arange(len(x)) + self.calls) % self.wrong_every == 0
            logits[wrong] = np.roll(logits[wrong], 1, axis=1)
        self.calls += len(x)
        return logits


def make_world(tmp, names):
    base = os.path.join(tmp, "data", "CIFAR-100-C")
    os.makedirs(base)
    labels = np.tile(rng.integers(0, 100, 10000), 5).astype(np.uint8)
    np.save(os.path.join(base, "labels.npy"), labels)
    for n in names:
        imgs = rng.integers(0, 255, (50000, 32, 32, 3), dtype=np.uint8)
        imgs[:, 0, 0, 0] = labels
        np.save(os.path.join(base, f"{n}.npy"), imgs)
    run = os.path.join(tmp, "results", "MX", "seed0")
    os.makedirs(run)
    np.save(os.path.join(run, "test_labels.npy"), labels[:10000].astype(np.int64))
    np.save(os.path.join(run, "test_logits.npy"), np.eye(100, dtype=np.float32)[labels[:10000]])
    return base, run, labels


def args(tmp, names, extra=()):
    return ["--ids", "MX", "--results-dir", os.path.join(tmp, "results"), "--data-root", os.path.join(tmp, "data"),
            "--corruptions", *names, *extra]


def test_prep():
    img = rng.integers(0, 255, (4, 32, 32, 3), dtype=np.uint8)
    x = c.prep(img)
    assert x.shape == (4, 3, 32, 32) and x.dtype == np.float32
    want = (img[1, 5, 7, 2] / 255 - c.MEAN[2]) / c.STD[2]
    assert abs(x[1, 2, 5, 7] - want) < 1e-5


def test_perfect_model_and_outputs():
    names = ["fog", "frost"]
    with tempfile.TemporaryDirectory() as tmp:
        make_world(tmp, names)
        c.main(args(tmp, names, ["--batch-size", "250"]), predictor_factory=lambda d: (FakePredictor(), "fake"))
        out = os.path.join(tmp, "results", "corruption")
        rows = open(os.path.join(out, "corruption_accuracy.csv")).read().strip().split("\n")
        assert len(rows) == 1 + 2 * 5
        assert all(float(r.split(",")[-1]) == 1.0 for r in rows[1:])
        assert os.path.exists(os.path.join(out, "corruption_summary.csv"))


def test_resume_skips_done_cells():
    names = ["fog"]
    with tempfile.TemporaryDirectory() as tmp:
        base, run, labels = make_world(tmp, names)
        p1 = FakePredictor()
        c.main(args(tmp, names), predictor_factory=lambda d: (p1, "fake"))
        p2 = FakePredictor()
        c.main(args(tmp, names), predictor_factory=lambda d: (p2, "fake"))
        assert p1.calls == 50000 and p2.calls == 0


def test_error_rate_is_measured():
    names = ["fog"]
    with tempfile.TemporaryDirectory() as tmp:
        make_world(tmp, names)
        c.main(args(tmp, names), predictor_factory=lambda d: (FakePredictor(wrong_every=10), "fake"))
        out = os.path.join(tmp, "results", "corruption", "corruption_accuracy.csv")
        accs = [float(r.split(",")[-1]) for r in open(out).read().strip().split("\n")[1:]]
        assert all(abs(a - 0.9) < 0.01 for a in accs), accs


def test_label_misalignment_is_caught():
    names = ["fog"]
    with tempfile.TemporaryDirectory() as tmp:
        base, run, labels = make_world(tmp, names)
        bad = labels.copy()
        bad[10000:20000] = np.roll(bad[10000:20000], 1)
        np.save(os.path.join(base, "labels.npy"), bad)
        try:
            c.main(args(tmp, names), predictor_factory=lambda d: (FakePredictor(), "fake"))
        except RuntimeError as e:
            assert "differ between severity blocks" in str(e)
            return
        raise AssertionError("misaligned labels were not caught")


def test_limit_writes_separate_file():
    names = ["fog"]
    with tempfile.TemporaryDirectory() as tmp:
        base, run, labels = make_world(tmp, names)
        c.main(args(tmp, names, ["--limit", "500", "--batch-size", "250"]),
               predictor_factory=lambda d: (FakePredictor(), "fake"))
        assert os.path.exists(os.path.join(run, "corruption_limit500.npz"))
        assert not os.path.exists(os.path.join(run, "corruption.npz"))
        assert os.path.exists(os.path.join(tmp, "results", "corruption_limit500", "corruption_summary.csv"))


def test_clean_check_stops_on_disagreement():
    names = ["fog"]
    with tempfile.TemporaryDirectory() as tmp:
        base, run, labels = make_world(tmp, names)
        import pickle
        os.makedirs(os.path.join(tmp, "data", "cifar-100-python"))
        data = rng.integers(0, 255, (10000, 3, 32, 32), dtype=np.uint8)
        data[:, 0, 0, 0] = labels[:10000]
        with open(os.path.join(tmp, "data", "cifar-100-python", "test"), "wb") as f:
            pickle.dump({"data": data.reshape(10000, -1), "fine_labels": labels[:10000].tolist()}, f)
        c.main(args(tmp, names), predictor_factory=lambda d: (FakePredictor(), "fake"))
        assert os.path.exists(os.path.join(tmp, "results", "corruption", "clean_check.csv"))
        import shutil
        shutil.rmtree(os.path.join(tmp, "results", "corruption"))
        os.remove(os.path.join(run, "corruption.npz"))
        try:
            c.main(args(tmp, names), predictor_factory=lambda d: (FakePredictor(wrong_every=2), "fake"))
        except SystemExit as e:
            assert "agrees with the saved logits" in str(e)
            return
        raise AssertionError("disagreement with saved logits was not caught")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all corruption tests passed")
