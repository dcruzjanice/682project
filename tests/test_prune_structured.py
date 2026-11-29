"""Checks for compress/prune_structured.py on untrained ResNets (CPU, about a minute).

    python -m tests.test_prune_structured

No checkpoints or data needed.
"""
import os
import tempfile

import torch

from compress.prune_structured import prune_structured
from train.checkpoint import load_checkpoint, save_checkpoint
from train.models import build_model, count_params


def _pruned(ratio: float, name: str = "resnet50"):
    torch.manual_seed(0)
    model = build_model(name)
    info = prune_structured(model, ratio)
    return model, info


def test_forward_and_size():
    results = {}
    for ratio in (0.25, 0.5):
        model, info = _pruned(ratio)
        model.eval()
        assert model(torch.randn(2, 3, 32, 32)).shape == (2, 100)
        assert model.fc.out_features == 100            # classifier outputs untouched
        assert info["after"]["params"] < info["before"]["params"]
        assert info["removed_channel_fraction"] > 0
        results[ratio] = info
    assert results[0.5]["after"]["params"] < results[0.25]["after"]["params"]
    assert results[0.5]["removed_channel_fraction"] > results[0.25]["removed_channel_fraction"]


def test_checkpoint_roundtrip():
    model, _ = _pruned(0.25)
    model.eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        ref = model(x)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "pruned.pt")
        save_checkpoint(path, model, "resnet50", full_model=True)
        loaded, ckpt = load_checkpoint(path)
    assert ckpt["full_model"] is not None
    loaded.eval()
    with torch.no_grad():
        assert torch.allclose(loaded(x), ref, atol=1e-5)
    assert count_params(loaded) < count_params(build_model("resnet50"))   # shapes really changed


def test_resnet18_runs():
    model, info = _pruned(0.25, "resnet18")
    model.eval()
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 100)
    assert info["after"]["params"] < info["before"]["params"]


def test_bad_ratio_rejected():
    for bad in (0.0, 1.0, -0.1):
        try:
            prune_structured(build_model("resnet18"), bad)
        except ValueError:
            continue
        raise AssertionError(f"ratio {bad} was accepted")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
