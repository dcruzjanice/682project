#!/usr/bin/env python
"""End-to-end check of the RQ3 pipeline commands on fake data (CPU, a few minutes).

    python -m tests.test_rq3_pipeline

Trains tiny M1, M2 and M3 stand-ins, then runs every RQ3 step from the real run configs
for two seeds: prune A seed 0 globally, prune the rest to its widths, score the pruned
stages, fine-tune A, B and the control, and run train.rq3_report. Also checks that
prune_to_widths reproduces the global pruner exactly on A seed 0, and that the report
fails a control that starts from the wrong model. No downloads.
"""
import json
import os
import shutil
import sys
import tempfile

import torch
import yaml

from tests.smoke_test import ROOT, fake_cifar

SEEDS = ["0", "1"]


def call(module, argv):
    """Run a module's main() with argv; return its exit code (0 when it just returns)."""
    sys.argv = [module] + argv
    try:
        __import__(module, fromlist=["main"]).main()
    except SystemExit as e:
        return e.code or 0
    return 0


def main():
    tmp = tempfile.mkdtemp()
    try:
        data, res = os.path.join(tmp, "raw"), os.path.join(tmp, "results")
        split_file = os.path.join(tmp, "split_indices.json")
        fake_cifar(data)
        call("data.make_split", ["--root", data, "--out", split_file])

        # Recipe on the fake data, with 1-epoch schedules so no run counts as a deviation.
        recipe = os.path.join(tmp, "recipe.yaml")
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "recipe.yaml")))
        cfg["data"].update(root=data, split_file=split_file, num_workers=0)
        cfg["from_scratch"]["epochs"] = cfg["fine_tune"]["epochs"] = 1
        yaml.safe_dump(cfg, open(recipe, "w"))
        common = ["--recipe", recipe, "--results-dir", res, "--limit-batches", "2", "--device", "cpu"]
        c = lambda name: os.path.join(ROOT, "configs", name)
        r = lambda *p: os.path.join(res, *p)
        train = lambda cfg_name, *extra: call("train.train", ["--config", c(cfg_name), *extra] + common)

        # ---- stand-ins for the finished M1 (seed 0), M2 and M3 ----
        assert train("M1_seed0.yaml") == 0
        for s in SEEDS:
            assert train(f"M2_seed{s}.yaml") == 0
            assert train(f"M3_seed{s}.yaml") == 0

        # ---- step 1: Pipeline A seed 0, global structured pruning (the reference widths) ----
        assert call("compress.prune_structured", ["--id", "M10", "--ratio", "0.25", "--seeds", "0",
                                                  "--results-dir", res, "--init", r("M3", "seed{seed}", "last.pt")]) == 0
        widths = r("M10", "seed0", "prune_meta.json")
        # prune_to_widths on the same source must remove exactly the same channels
        assert call("compress.prune_to_widths", ["--id", "x", "--widths", widths, "--init", r("M3", "seed{seed}", "last.pt"),
                                                 "--seeds", "0", "--compare-to", r("M10", "seed{seed}", "pruned_init.pt")]) == 0

        # ---- step 2: everyone else to those widths ----
        assert call("compress.prune_to_widths", ["--id", "M10", "--widths", widths, "--results-dir", res,
                                                 "--init", r("M3", "seed{seed}", "last.pt"), "--seeds", *SEEDS[1:]]) == 0
        assert call("compress.prune_to_widths", ["--id", "M11", "--widths", widths, "--results-dir", res,
                                                 "--init", r("M2", "seed{seed}", "last.pt"), "--seeds", *SEEDS]) == 0
        ref = json.load(open(widths))["after"]["widths"]
        for rid in ("M10", "M11"):
            for s in SEEDS:
                assert json.load(open(r(rid, f"seed{s}", "prune_meta.json")))["after"]["widths"] == ref

        # ---- step 3: score the pruned stage ----
        for s in SEEDS:
            for stage, src in (("M10_pruned", "M10"), ("M11_pruned", "M11")):
                assert call("train.eval_checkpoint", ["--id", stage, "--seed", s, "--ckpt", r(src, f"seed{s}", "pruned_init.pt"),
                                                      "--results-dir", res, "--recipe", recipe, "--limit-batches", "2",
                                                      "--device", "cpu"]) == 0
            assert os.path.exists(r("M11_pruned", f"seed{s}", "test_logits.npy"))

        # ---- step 4: fine-tunes from the real configs ----
        for s in SEEDS:
            assert train(f"M10_seed{s}.yaml") == 0
            assert train(f"M11_seed{s}.yaml") == 0
            assert train(f"M11_ce_seed{s}.yaml") == 0
        m11 = json.load(open(r("M11", "seed0", "meta.json")))
        assert m11["teacher_sha256"] == json.load(open(r("M1", "seed0", "meta.json")))["model_sha256"]
        assert json.load(open(r("M11_ce", "seed0", "meta.json")))["teacher_sha256"] is None

        # ---- step 5: the report passes ----
        report = ["--results-dir", res, "--recipe", recipe, "--seeds", *SEEDS]
        assert call("train.rq3_report", report) == 0
        out = json.load(open(r("rq3", "rq3_25.json")))
        assert all(ch["level"] == "OK" for ch in out["checks"]), out["checks"]
        assert {d["name"] for d in out["diffs"]} == {"A-B", "B-ctrl", "A-ctrl"}

        # ---- and fails a control that started from the wrong model ----
        shutil.rmtree(r("M11_ce", "seed1"))
        assert call("train.train", ["--config", c("M11_ce_seed1.yaml"), "--init", r("M10", "seed1", "pruned_init.pt")] + common) == 0
        assert call("train.rq3_report", report) == 1
        print("\nRQ3 pipeline test passed")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
