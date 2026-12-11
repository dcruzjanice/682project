#!/usr/bin/env python
"""Train a CIFAR-100 ResNet with the shared recipe.

    python -m train.train --config configs/M1_seed0.yaml
    python -m train.train --model resnet18 --seed 0 --id M2
    python -m train.train --model resnet50 --seed 0 --id my_run --init results/M1/seed0/last.pt
    python -m train.train --config configs/M3_seed0.yaml      # KD student (teacher in the config)
    python -m train.train --config configs/M5_seed0.yaml      # M1 pruned 50%, then fine-tuned

From scratch it uses recipe.yaml -> from_scratch; with --init it starts from that
checkpoint and uses recipe.yaml -> fine_tune. --teacher adds Hinton KD (recipe.yaml -> kd);
with --kd-loss dkd it uses Decoupled KD instead (recipe.yaml -> dkd).
--prune-sparsity prunes the --init model once (recipe.yaml -> unstructured) and keeps the
masks fixed while fine-tuning. Flags override the run config.
Writes results/<id>/seed<n>/ (see train/checkpoint.py). The model is the final
epoch; val metrics are logged each epoch for monitoring only. Rerun the same
command after a cut-off and it resumes.
"""
import argparse
import copy
import json
import math
import os
import platform
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import yaml

from data.datasets import file_sha256, get_datasets, make_loader
from train.checkpoint import load_checkpoint, save_checkpoint
from train.kd_losses import dkd, hinton_kd
from train.models import build_model, count_params

RUN_KEYS = ("id", "model", "seed", "epochs", "lr", "init", "teacher", "prune_sparsity", "kd_loss")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="run config yaml with any of: " + ", ".join(RUN_KEYS))
    p.add_argument("--id", help="run name; results go to <results-dir>/<id>/seed<n>")
    p.add_argument("--model", choices=["resnet18", "resnet50"])
    p.add_argument("--seed", type=int)
    p.add_argument("--epochs", type=int, help="override the recipe's epochs (recorded in meta.json)")
    p.add_argument("--lr", type=float, help="override the recipe's learning rate (recorded in meta.json)")
    p.add_argument("--init", help="checkpoint to start from (uses the fine_tune regime)")
    p.add_argument("--teacher", help="teacher checkpoint: train with Hinton KD (recipe.yaml -> kd)")
    p.add_argument("--kd-loss", choices=["hinton", "dkd"],
                   help="distillation loss with --teacher (default hinton; dkd = recipe.yaml -> dkd)")
    p.add_argument("--prune-sparsity", type=float,
                   help="one-shot global magnitude pruning of the --init model, e.g. 0.5; masks stay fixed")
    p.add_argument("--out", help="run directory (default <results-dir>/<id>/seed<n>)")
    p.add_argument("--results-dir", default="results", help="e.g. a Google Drive folder")
    p.add_argument("--recipe", default="configs/recipe.yaml")
    p.add_argument("--data-root", help="override data.root (e.g. /content/data/raw on Colab)")
    p.add_argument("--device", default="auto", help="auto (cuda, then mps, then cpu) | cuda | mps | cpu")
    p.add_argument("--num-workers", type=int, help="override data.num_workers")
    p.add_argument("--download", action="store_true", help="let torchvision download CIFAR-100 into data.root")
    p.add_argument("--deterministic", action="store_true", help="cuDNN deterministic mode (slower)")
    p.add_argument("--no-resume", action="store_true", help="start over even if resume.pt exists")
    p.add_argument("--limit-batches", type=int, help="smoke test: stop each pass after N batches")
    p.add_argument("--stop-after-epoch", type=int, help=argparse.SUPPRESS)  # test only: simulate a cut-off
    args = p.parse_args()

    if args.config:
        with open(args.config) as f:
            run = yaml.safe_load(f) or {}
        for k in RUN_KEYS:
            if getattr(args, k) is None and k in run:
                setattr(args, k, run[k])
    for k in ("model", "seed"):
        if getattr(args, k) is None:
            p.error(f"--{k} is required (on the command line or in --config)")
    if args.prune_sparsity is not None and not args.init:
        p.error("--prune-sparsity needs --init (the trained model to prune)")
    if args.kd_loss == "hinton":
        args.kd_loss = None   # the default; stored as None like every run before --kd-loss existed
    if args.kd_loss == "dkd" and not args.teacher:
        p.error("--kd-loss dkd needs --teacher")
    for k in ("init", "teacher"):
        v = getattr(args, k)
        if v and v.startswith("results/") and args.results_dir != "results":
            setattr(args, k, os.path.join(args.results_dir, v[len("results/"):]))
    return args


def prunable(model, exclude):
    """(module, "weight") for every conv and linear layer except those named in exclude."""
    return [(m, "weight") for name, m in model.named_modules()
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)) and name not in exclude]


def unpruned_copy(model):
    """Copy with the pruning masks folded into the weights, so it saves in the shared format."""
    m = copy.deepcopy(model)
    for mod in m.modules():
        if prune.is_pruned(mod) and hasattr(mod, "weight_mask"):
            prune.remove(mod, "weight")
    return m


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def device_label(device: torch.device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return f"Apple MPS ({platform.machine()}, macOS {platform.mac_ver()[0]})"
    return f"CPU ({platform.processor() or platform.machine()})"


def seed_everything(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def git_commit():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return None


@torch.no_grad()
def predict(model, loader, device, limit=None):
    """Return (logits float32 [N,100], labels int64 [N]) in loader order, computed in fp32."""
    model.eval()
    out, ys = [], []
    for i, (x, y) in enumerate(loader):
        if limit is not None and i >= limit:
            break
        out.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy().astype(np.int64)


def main():
    args = parse_args()
    with open(args.recipe) as f:
        cfg = yaml.safe_load(f)
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.data_root:
        cfg["data"]["root"] = args.data_root

    regime_name = "fine_tune" if args.init else "from_scratch"
    regime = cfg[regime_name]
    epochs = args.epochs if args.epochs is not None else regime["epochs"]
    lr = args.lr if args.lr is not None else regime["lr"]
    deviations = {k: v for k, v in {"epochs": args.epochs, "lr": args.lr}.items()
                  if v is not None and v != regime[k]}
    use_best = cfg["checkpoint"]["use"] == "best_val"

    run_id = args.id or args.model
    out = args.out or os.path.join(args.results_dir, run_id, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(out, "meta.json")
    if os.path.exists(meta_path) and not args.no_resume:
        print(f"{out} already finished (meta.json exists); nothing to do.")
        return

    device = pick_device(args.device)
    print(f"device: {device} ({device_label(device)})")
    seed_everything(args.seed, args.deterministic)

    # ---- data ------------------------------------------------------------------------------
    ds, split = get_datasets(cfg, download=args.download)
    train_loader = make_loader(ds["train"], cfg, train=True, seed=args.seed)
    val_loader = make_loader(ds["val"], cfg, train=False, batch_size=512)
    test_loader = make_loader(ds["test"], cfg, train=False, batch_size=512)  # used only after training

    # ---- model -----------------------------------------------------------------------------
    init_sha = None
    full_model = False
    if args.init:
        model, init_ckpt = load_checkpoint(args.init, device)
        if init_ckpt["model_name"] != args.model:
            raise SystemExit(f"--init is a {init_ckpt['model_name']}, but --model is {args.model}")
        init_sha = file_sha256(args.init)
        full_model = init_ckpt.get("full_model") is not None   # keep a modified architecture as is
    else:
        model = build_model(args.model).to(device)

    pruned = None
    if args.prune_sparsity is not None:
        # One-shot global magnitude pruning; the masks are fixed and re-applied on every forward.
        targets = prunable(model, cfg["unstructured"]["exclude"])
        prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=args.prune_sparsity)
        n = sum(m.weight_mask.numel() for m, _ in targets)
        pruned = {"target": args.prune_sparsity, "layers": len(targets), "weights": n,
                  "zeros": int(sum((m.weight_mask == 0).sum().item() for m, _ in targets)),
                  "exclude": cfg["unstructured"]["exclude"], "scope": "global", "schedule": "one-shot"}
        print(f"pruned {pruned['zeros'] / n:.1%} of {n:,} weights in {len(targets)} layers")

    teacher, teacher_sha = None, None
    use_dkd = args.kd_loss == "dkd"
    kd = dict(cfg["dkd"], loss="dkd") if use_dkd else cfg["kd"]
    if args.teacher:
        teacher, _ = load_checkpoint(args.teacher, device)
        teacher.eval().requires_grad_(False)
        teacher_sha = file_sha256(args.teacher)

    # AMP and channels-last only on CUDA. MPS and CPU train in plain FP32.
    channels_last = bool(cfg.get("channels_last")) and device.type == "cuda"
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        if teacher is not None:
            teacher = teacher.to(memory_format=torch.channels_last)

    # ---- optimisation ----------------------------------------------------------------------
    o = cfg["optim"]
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=o["momentum"],
                          nesterov=o["nesterov"], weight_decay=o["weight_decay"])
    steps_per_epoch = len(train_loader) if args.limit_batches is None else min(args.limit_batches, len(train_loader))
    total = epochs * steps_per_epoch
    warm = regime.get("warmup_epochs", 0) * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = bool(cfg.get("amp")) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    def save(path, **extra):
        tmp = path + ".tmp"
        save_checkpoint(tmp, unpruned_copy(model), args.model, full_model=full_model, **extra)
        os.replace(tmp, path)   # atomic: a cut-off session never leaves a half-written file

    resume_path = os.path.join(out, "resume.pt")

    def save_resume(epoch_done, best, train_time):
        state = {
            "epoch_done": epoch_done, "best": best, "train_time_s": train_time,
            "model": copy.deepcopy(model).cpu() if full_model else None,
            "model_state": None if full_model else model.state_dict(),
            "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "mps": torch.mps.get_rng_state() if device.type == "mps" else None},
            "run": {k: getattr(args, k) for k in RUN_KEYS},
        }
        torch.save(state, resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)

    meta = {
        "id": run_id, "config_file": args.config,
        "run": {k: getattr(args, k) for k in RUN_KEYS},
        "regime": regime_name, "epochs": epochs, "lr": lr, "deviations_from_recipe": deviations,
        "recipe": cfg, "recipe_sha256": file_sha256(args.recipe), "split_sha256": split["sha256"],
        "init_sha256": init_sha, "teacher_sha256": teacher_sha,
        "kd": kd if teacher is not None else None, "pruning": pruned,
        "git_commit": git_commit(), "torch": torch.__version__,
        "device": device_label(device), "host": platform.node(),
        "precision": "fp32" if not use_amp else str(amp_dtype).replace("torch.", "amp-"),
        "params_total": count_params(model),
    }
    if deviations:
        print(f"note: differs from the shared recipe: {deviations} (recorded in meta.json)")

    # ---- resume ----------------------------------------------------------------------------
    log_path = os.path.join(out, "train_log.jsonl")
    best = {"val_top1": -1.0, "epoch": None}
    start_epoch, train_time = 0, 0.0
    if os.path.exists(resume_path) and not args.no_resume:
        st = torch.load(resume_path, map_location=device, weights_only=False)
        now = {k: getattr(args, k) for k in RUN_KEYS}
        changed = {k: (st["run"].get(k), now[k]) for k in RUN_KEYS if st["run"].get(k) != now[k]}
        if changed:
            raise SystemExit(f"{resume_path} was made with different settings {changed}. "
                             "Use the same settings, another --out, or --no-resume.")
        model.load_state_dict(st["model"].state_dict() if st["model"] is not None else st["model_state"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        random.setstate(st["rng"]["python"])
        np.random.set_state(st["rng"]["numpy"])
        torch.set_rng_state(st["rng"]["torch"].cpu())
        if st["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in st["rng"]["cuda"]])
        if st["rng"].get("mps") is not None and device.type == "mps":
            torch.mps.set_rng_state(st["rng"]["mps"].cpu())
        start_epoch, best, train_time = st["epoch_done"], st["best"], st["train_time_s"]
        if os.path.exists(log_path):   # keep only the log lines up to the resumed epoch
            with open(log_path) as f:
                lines = [l for l in f if l.strip() and json.loads(l)["epoch"] <= start_epoch]
            with open(log_path, "w") as f:
                f.writelines(lines)
        meta["resumed_from_epoch"] = start_epoch
        print(f"resuming {out} after epoch {start_epoch}")
    else:
        open(log_path, "w").close()

    # ---- train -----------------------------------------------------------------------------
    for epoch in range(start_epoch, epochs):
        t_epoch = time.time()
        # Shuffle order depends only on (seed, epoch), so a resumed run sees the same batches.
        train_loader.generator.manual_seed(args.seed * 100003 + epoch)
        model.train()
        run_loss = run_n = 0
        for i, (x, y) in enumerate(train_loader):
            if args.limit_batches is not None and i >= args.limit_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(x).float()
                loss = F.cross_entropy(logits, y, label_smoothing=o["label_smoothing"])
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(x).float()
                    if use_dkd:   # CE + linear warm-up of the DKD term over the first epochs
                        ramp = min(1.0, (epoch + 1) / max(1, kd["warmup_epochs"]))
                        soft, _, _ = dkd(logits, t_logits, y, kd["temperature"], kd["alpha"], kd["beta"])
                        loss = kd["ce_weight"] * loss + ramp * soft
                    else:
                        T, a = kd["temperature"], kd["alpha"]
                        loss = a * hinton_kd(logits, t_logits, T) + (1 - a) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * y.numel()
            run_n += y.numel()

        rec = {"epoch": epoch + 1, "train_loss": run_loss / max(run_n, 1), "lr": sched.get_last_lr()[0]}
        if (epoch + 1) % cfg["checkpoint"]["eval_every"] == 0 or epoch + 1 == epochs:
            logits, y = predict(model, val_loader, device, limit=args.limit_batches)
            v_top1 = float((logits.argmax(1) == y).mean())
            rec.update({"val_top1": v_top1,
                        "val_nll": F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y)).item()})
            if v_top1 > best["val_top1"]:
                best = {"val_top1": v_top1, "epoch": epoch + 1}
                if use_best:
                    save(os.path.join(out, "best.pt"), epoch=epoch + 1)
        train_time += time.time() - t_epoch
        rec["train_time_s"] = round(train_time, 1)
        print(json.dumps(rec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        save_resume(epoch + 1, best, train_time)
        if args.stop_after_epoch is not None and epoch + 1 >= args.stop_after_epoch:
            print(f"stopping after epoch {epoch + 1} (--stop-after-epoch)")
            return

    save(os.path.join(out, "last.pt"), epoch=epochs)

    # ---- logits from the model the recipe says to use (last.pt) ------------------------------
    final_path = os.path.join(out, "best.pt" if use_best else "last.pt")
    final_model, _ = load_checkpoint(final_path, device)
    for name, loader in (("val", val_loader), ("test", test_loader)):
        logits, labels = predict(final_model, loader, device, limit=args.limit_batches)
        np.save(os.path.join(out, f"{name}_logits.npy"), logits)
        np.save(os.path.join(out, f"{name}_labels.npy"), labels)

    val_logits, val_labels = np.load(os.path.join(out, "val_logits.npy")), np.load(os.path.join(out, "val_labels.npy"))
    meta.update({
        "model_file": os.path.basename(final_path),
        "final_val_top1": float((val_logits.argmax(1) == val_labels).mean()),
        "train_time_s": round(train_time, 1), "gpu_hours": round(train_time / 3600, 3),
        "params_nonzero": count_params(final_model, nonzero=True),
        "model_sha256": file_sha256(final_path),
    })
    with open(meta_path + ".tmp", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    os.replace(meta_path + ".tmp", meta_path)
    if os.path.exists(resume_path):
        os.remove(resume_path)   # large (weights + optimizer); not needed once the run is finished
    print(f"done: {meta['model_file']} val top1 {meta['final_val_top1']:.4f} -> {out}")


if __name__ == "__main__":
    main()
