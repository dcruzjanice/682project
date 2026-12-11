#!/usr/bin/env python
"""Checks for the DKD row (CPU, about a minute).

    python -m tests.test_dkd

1. train.kd_losses.dkd matches the reference DKD code (mdistiller's formulation, rewritten
   here) on random logits, is zero when student = teacher, and TCKD + NCKD weighting with
   alpha = beta = 1 relates to Hinton KD as in the paper (KD = TCKD + (1 - p_t) * NCKD).
2. hinton_kd equals the formula train.py used before, so M3 / M11 behaviour is unchanged.
3. train.py runs configs/M3_dkd_seed0.yaml end to end on fake data and records the DKD
   settings in meta.json; configs/M3_seed0.yaml still records plain Hinton KD.
"""
import json
import os
import shutil
import sys
import tempfile

import torch
import torch.nn.functional as F
import yaml

from tests.smoke_test import ROOT, fake_cifar
from train.kd_losses import dkd, hinton_kd


def reference_dkd(logits_student, logits_teacher, target, alpha, beta, temperature):
    """DKD as in the authors' code (mdistiller, dkd_loss), rewritten without its helpers."""
    gt_mask = F.one_hot(target, logits_student.size(1)).bool()
    other_mask = ~gt_mask
    pred_student = F.softmax(logits_student / temperature, dim=1)
    pred_teacher = F.softmax(logits_teacher / temperature, dim=1)
    cat = lambda t: torch.stack([(t * gt_mask).sum(1), (t * other_mask).sum(1)], 1)
    pred_student, pred_teacher = cat(pred_student), cat(pred_teacher)
    tckd = (F.kl_div(torch.log(pred_student), pred_teacher, reduction="sum")
            * temperature ** 2 / target.shape[0])
    pred_teacher_part2 = F.softmax(logits_teacher / temperature - 1000.0 * gt_mask, dim=1)
    log_pred_student_part2 = F.log_softmax(logits_student / temperature - 1000.0 * gt_mask, dim=1)
    nckd = (F.kl_div(log_pred_student_part2, pred_teacher_part2, reduction="sum")
            * temperature ** 2 / target.shape[0])
    return alpha * tckd + beta * nckd


def check_losses():
    g = torch.Generator().manual_seed(0)
    for scale in (1.0, 5.0, 20.0):
        s = torch.randn(64, 100, generator=g, dtype=torch.float64) * scale
        t = torch.randn(64, 100, generator=g, dtype=torch.float64) * scale
        y = torch.randint(0, 100, (64,), generator=g)
        ours, tckd, nckd = dkd(s, t, y, 4.0, 1.0, 8.0)
        ref = reference_dkd(s, t, y, 1.0, 8.0, 4.0)
        assert torch.allclose(ours, ref, rtol=1e-6, atol=1e-8), (scale, ours.item(), ref.item())
        assert tckd >= 0 and nckd >= 0

        # Paper's identity, per sample: KD = TCKD + (1 - p_t^teacher) * NCKD (T^2 factor on all).
        T = 4.0
        kd_rows = (F.softmax(t / T, 1) * (F.log_softmax(t / T, 1) - F.log_softmax(s / T, 1))).sum(1)
        pt = F.softmax(t / T, 1).gather(1, y[:, None]).squeeze(1)
        parts = [dkd(s[i:i + 1], t[i:i + 1], y[i:i + 1], T, 1.0, 1.0) for i in range(len(y))]
        rhs = torch.stack([tc + (1 - pt[i]) * nc for i, (_, tc, nc) in enumerate(parts)]) / (T * T)
        assert torch.allclose(kd_rows, rhs, rtol=1e-6, atol=1e-9)

        same, _, _ = dkd(s, s.clone(), y, 4.0, 1.0, 8.0)
        assert abs(same.item()) < 1e-9

    # Float32, very confident teacher: still finite.
    s = torch.randn(8, 100) * 50
    t = torch.randn(8, 100) * 50
    y = torch.randint(0, 100, (8,))
    assert torch.isfinite(dkd(s, t, y, 4.0, 1.0, 8.0)[0])

    # hinton_kd is the exact formula train.py used before this change.
    old = F.kl_div(F.log_softmax(s / 4, 1), F.log_softmax(t / 4, 1), reduction="batchmean", log_target=True) * 16
    assert torch.equal(hinton_kd(s, t, 4), old)
    print("losses OK: matches reference DKD, KD = TCKD + (1 - p_t) NCKD, zero at student = teacher")


def call(module, argv):
    sys.argv = [module] + argv
    try:
        __import__(module, fromlist=["main"]).main()
    except SystemExit as e:
        return e.code or 0
    return 0


def check_training():
    tmp = tempfile.mkdtemp()
    try:
        data, res = os.path.join(tmp, "raw"), os.path.join(tmp, "results")
        split_file = os.path.join(tmp, "split_indices.json")
        fake_cifar(data)
        call("data.make_split", ["--root", data, "--out", split_file])
        recipe = os.path.join(tmp, "recipe.yaml")
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "recipe.yaml")))
        cfg["data"].update(root=data, split_file=split_file, num_workers=0)
        cfg["from_scratch"]["epochs"] = 2
        yaml.safe_dump(cfg, open(recipe, "w"))
        common = ["--recipe", recipe, "--results-dir", res, "--limit-batches", "2", "--device", "cpu"]
        train = lambda name: call("train.train", ["--config", os.path.join(ROOT, "configs", name)] + common)

        assert train("M1_seed0.yaml") == 0
        assert train("M3_dkd_seed0.yaml") == 0
        assert train("M3_seed0.yaml") == 0
        m = json.load(open(os.path.join(res, "M3_dkd", "seed0", "meta.json")))
        assert m["run"]["kd_loss"] == "dkd" and m["kd"]["loss"] == "dkd", m["kd"]
        assert {k: m["kd"][k] for k in ("temperature", "alpha", "beta", "ce_weight", "warmup_epochs")} == \
            {k: cfg["dkd"][k] for k in ("temperature", "alpha", "beta", "ce_weight", "warmup_epochs")}
        assert m["run"]["teacher"].replace("\\", "/").endswith("M1/seed0/last.pt")
        assert not m["deviations_from_recipe"]
        h = json.load(open(os.path.join(res, "M3", "seed0", "meta.json")))
        assert h["kd"] == cfg["kd"] and h["run"]["kd_loss"] is None, h["kd"]
        for rid in ("M3_dkd", "M3"):
            log = [json.loads(l) for l in open(os.path.join(res, rid, "seed0", "train_log.jsonl")) if l.strip()]
            assert len(log) == 2 and all(torch.isfinite(torch.tensor(r["train_loss"])) for r in log)
        assert call("train.train", ["--model", "resnet18", "--seed", "0", "--id", "bad",
                                    "--kd-loss", "dkd"] + common) != 0   # dkd without a teacher is refused
        print("training OK: M3_dkd records DKD settings, M3 still records Hinton KD")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    check_losses()
    check_training()
    print("DKD test passed")
