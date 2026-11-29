#!/usr/bin/env python
"""End-to-end smoke test on random fake CIFAR-100 data (no download, CPU, ~2 min).

Builds fake data in a temp dir, writes the split, trains M1 and M2 for one short
epoch from their real run configs, checks resume, the run-folder outputs, the split
checks and the augmentation. Run from the repo root:

    python -m tests.smoke_test
"""
import json
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np
import torch
import torchvision.datasets.cifar as tv_cifar
import yaml
from torchvision.datasets import CIFAR100

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Fake files have no official MD5, so skip torchvision's integrity checks.
CIFAR100._check_integrity = lambda self: True
tv_cifar.check_integrity = lambda *a, **k: True


def fake_cifar(root):
    d = os.path.join(root, "cifar-100-python")
    os.makedirs(d)
    rng = np.random.default_rng(0)
    for name, n in (("train", 50000), ("test", 10000)):
        fine = np.repeat(np.arange(100), n // 100)
        rng.shuffle(fine)
        with open(os.path.join(d, name), "wb") as f:
            pickle.dump({"data": rng.integers(0, 256, (n, 3072), dtype=np.uint8),
                         "fine_labels": fine.tolist(), "coarse_labels": (fine // 5).tolist()}, f)
    with open(os.path.join(d, "meta"), "wb") as f:
        pickle.dump({"fine_label_names": [f"c{i}" for i in range(100)],
                     "coarse_label_names": [f"s{i}" for i in range(20)]}, f)


def run(argv):
    from train import train
    sys.argv = ["train.py"] + argv
    train.main()


def main():
    tmp = tempfile.mkdtemp()
    try:
        data, results = os.path.join(tmp, "raw"), os.path.join(tmp, "results")
        split_file = os.path.join(tmp, "split_indices.json")
        fake_cifar(data)

        # ---- split ----
        from data import make_split
        from data.datasets import load_split
        sys.argv = ["make_split.py", "--root", data, "--out", split_file]
        make_split.main()
        split = load_split(split_file)
        labels = np.asarray(CIFAR100(data, train=True).targets)
        assert np.all(np.bincount(labels[split["val"]], minlength=100) == 50), "val must be 50 per class"
        doc = json.load(open(split_file))
        doc["val"][0] = doc["train"][0]
        bad = os.path.join(tmp, "bad.json")
        json.dump(doc, open(bad, "w"))
        try:
            load_split(bad)
        except RuntimeError as e:
            print(f"ok, edited split refused: {e}")
        else:
            raise AssertionError("edited split was accepted")

        # ---- augmentation: crop + flip + Cutout(16) ----
        from data.datasets import Cutout, build_transforms
        rcfg = yaml.safe_load(open(os.path.join(ROOT, "configs/recipe.yaml")))
        assert any(isinstance(t, Cutout) for t in build_transforms(rcfg, True).transforms)
        torch.manual_seed(0)
        cut_img = Cutout(16)(torch.ones(3, 32, 32))
        assert 0 < (cut_img == 0).float().mean() <= 0.25 + 1e-6
        assert not any(isinstance(t, Cutout) for t in build_transforms(rcfg, False).transforms)

        # ---- recipe pointing at the fake data ----
        recipe = os.path.join(tmp, "recipe.yaml")
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/recipe.yaml")))
        cfg["data"].update(root=data, split_file=split_file, num_workers=0)
        yaml.safe_dump(cfg, open(recipe, "w"))
        common = ["--recipe", recipe, "--results-dir", results,
                  "--epochs", "1", "--limit-batches", "2", "--device", "auto"]
        c = lambda name: os.path.join(ROOT, "configs", name)

        # ---- M1 and M2 from their real run configs ----
        run(["--config", c("M1_seed0.yaml")] + common)
        run(["--config", c("M2_seed0.yaml")] + common)
        m1 = os.path.join(results, "M1", "seed0")
        assert not os.path.exists(os.path.join(m1, "best.pt")), "recipe uses the last epoch; no best.pt"
        for f in ("last.pt", "val_logits.npy", "test_logits.npy", "val_labels.npy",
                  "test_labels.npy", "train_log.jsonl", "meta.json"):
            assert os.path.exists(os.path.join(m1, f)), f
        assert not os.path.exists(os.path.join(m1, "resume.pt"))
        vl = np.load(os.path.join(m1, "val_logits.npy"))
        assert vl.dtype == np.float32 and vl.shape[1] == 100
        meta = json.load(open(os.path.join(m1, "meta.json")))
        assert meta["id"] == "M1" and meta["run"]["seed"] == 0 and "gpu_hours" in meta
        assert meta["model_file"] == "last.pt" and meta["recipe"]["from_scratch"]["warmup_epochs"] >= 1
        assert meta["split_sha256"] == split["sha256"] and meta["deviations_from_recipe"] == {"epochs": 1}
        run(["--config", c("M1_seed0.yaml")] + common)   # finished run: must be a no-op

        from train.checkpoint import load_checkpoint
        model, ck = load_checkpoint(os.path.join(m1, "last.pt"))
        assert ck["model_name"] == "resnet50" and ck["full_model"] is None
        assert model(torch.randn(1, 3, 32, 32)).shape == (1, 100)
        dense = sum(p.numel() for p in model.parameters())

        # ---- fine-tune from a checkpoint ----
        run(["--model", "resnet18", "--seed", "1", "--id", "ft",
             "--init", os.path.join(results, "M2", "seed0", "last.pt")] + common)
        ft_meta = json.load(open(os.path.join(results, "ft", "seed1", "meta.json")))
        assert ft_meta["regime"] == "fine_tune" and ft_meta["init_sha256"]

        # ---- KD student (M3 config) and one-shot pruning with fixed masks (M6 config) ----
        m2_last = os.path.join(results, "M2", "seed0", "last.pt")
        run(["--config", c("M3_seed0.yaml"), "--teacher", os.path.join(m1, "last.pt")] + common)
        kd_meta = json.load(open(os.path.join(results, "M3", "seed0", "meta.json")))
        assert kd_meta["teacher_sha256"] and kd_meta["kd"] == {"temperature": 4, "alpha": 0.9}
        two = [x if x != "1" else "2" for x in common]
        prune_run = lambda rid, extra=(): run(["--model", "resnet18", "--seed", "0", "--id", rid, "--init", m2_last,
                                               "--prune-sparsity", "0.7"] + list(extra) + two)
        prune_run("p_full")
        prune_run("p_cut", ["--stop-after-epoch", "1"])
        prune_run("p_cut")
        sp, ck_p = load_checkpoint(os.path.join(results, "p_full", "seed0", "last.pt"))
        assert not any(k.endswith(("_orig", "_mask")) for k in ck_p["state_dict"]), "masks must be folded in"
        w = [m.weight for m in sp.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
        pruned_w = w[1:-1]   # conv1 and fc are excluded
        frac = sum((x == 0).sum().item() for x in pruned_w) / sum(x.numel() for x in pruned_w)
        assert abs(frac - 0.7) < 0.01, f"sparsity after fine-tune is {frac:.3f}, expected 0.7 (masks not fixed?)"
        assert (w[0] != 0).all() and (w[-1] != 0).all(), "conv1 and fc must stay dense"
        sc = load_checkpoint(os.path.join(results, "p_cut", "seed0", "last.pt"))[1]["state_dict"]
        diff_p = max((ck_p["state_dict"][k].float() - sc[k].float()).abs().max().item() for k in sc)
        assert diff_p < 1e-5, f"resumed pruned run differs by {diff_p}"
        p_meta = json.load(open(os.path.join(results, "p_full", "seed0", "meta.json")))
        assert p_meta["pruning"]["target"] == 0.7 and p_meta["regime"] == "fine_tune"
        print(f"ok, KD run and pruned fine-tune (sparsity {frac:.3f}, resume diff {diff_p:.1e})")

        # ---- resume: cut off after epoch 1, restart, compare with an uninterrupted run ----
        run(["--model", "resnet18", "--seed", "3", "--id", "full"] + two)
        run(["--model", "resnet18", "--seed", "3", "--id", "cut",
             "--stop-after-epoch", "1"] + two)
        cut = os.path.join(results, "cut", "seed3")
        assert os.path.exists(f"{cut}/resume.pt") and not os.path.exists(f"{cut}/meta.json")
        run(["--model", "resnet18", "--seed", "3", "--id", "cut"] + two)
        sa = load_checkpoint(os.path.join(results, "full", "seed3", "last.pt"))[1]["state_dict"]
        sb = load_checkpoint(f"{cut}/last.pt")[1]["state_dict"]
        diff = max((sa[k].float() - sb[k].float()).abs().max().item() for k in sa)
        assert diff < 1e-5, f"resumed run differs from uninterrupted run by {diff}"
        assert json.load(open(f"{cut}/meta.json"))["resumed_from_epoch"] == 1
        assert len(open(f"{cut}/train_log.jsonl").read().splitlines()) == 2
        print(f"ok, resume matches an uninterrupted run (max weight difference {diff:.1e})")

        # ---- run readers: timing plan and curve check on the runs above ----
        from train import check_runs, plan_epochs
        assert check_runs.rolling_min_before([3, 1, 2, 5, 4], 2) == [None, 3, 1, 1, 2]
        sys.argv = ["plan_epochs.py", os.path.join(results, "full", "seed3"), m1, "--recipe", recipe]
        plan_epochs.main()
        plan = json.load(open(os.path.join(results, "full", "plan.json")))
        assert plan["epochs"] in (100, 200) and plan["m1"]["model"] == "resnet50"
        assert sum(len(q) for q in plan["queues"].values()) == 2
        sys.argv = ["check_runs.py", m1, cut, "--recipe", recipe]
        try:
            check_runs.main()
        except SystemExit as e:
            assert e.code == 0, "check_runs flagged a healthy smoke run"

        print(f"\nSMOKE TEST PASSED: split, augmentation, M1/M2 training, run-folder outputs, fine-tune, resume, "
              f"timing plan, curve check, KD, pruning (M1 {dense / 1e6:.2f}M params)")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
