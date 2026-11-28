"""Checkpoint format and run-folder layout.

Run folder: results/<id>/seed<n>/
  last.pt            final-epoch checkpoint (the model; no checkpoint selection)
  val_logits.npy     float32 [5000, 100]   last.pt on the val split, in split_indices.json order
  val_labels.npy     int64   [5000]
  test_logits.npy    float32 [10000, 100]  last.pt on the official test set, in its order
  test_labels.npy    int64   [10000]
  train_log.jsonl    one line per epoch: train loss, lr, val top-1, val NLL, train time
  meta.json          run config, resolved recipe, seed, git commit, epochs, GPU hours,
                     device, precision, SHA-256 of split, recipe, init and last.pt
  resume.pt          only while training; deleted when the run finishes

Checkpoint (.pt)
  {"model_name": "resnet18" | "resnet50",
   "state_dict": {...},
   "full_model": nn.Module | None,  # whole module, only when layer shapes no longer
                                    # match build_model(model_name); else None
   "epoch": int}
"""
import torch

from train.models import build_model


def save_checkpoint(path: str, model: torch.nn.Module, model_name: str, full_model: bool = False, **extra):
    """Write the shared checkpoint format.

    full_model=True stores the whole module as well. Use it whenever the layer
    shapes no longer match build_model(model_name), e.g. after structured pruning.
    """
    model = model.cpu()
    ckpt = {"model_name": model_name, "state_dict": model.state_dict(),
            "full_model": model if full_model else None, **extra}
    torch.save(ckpt, path)


def load_checkpoint(path: str, device="cpu"):
    """Return (model, checkpoint dict) from the shared checkpoint format."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("full_model") is not None:
        model = ckpt["full_model"]
    else:
        model = build_model(ckpt["model_name"])
        model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt
