"""Accuracy on CIFAR-100-C (15 corruptions x 5 severities) for saved models.

    python -m eval.corruption --ids M1 M2 M3 --seeds 0
    python -m eval.corruption --ids M1 --seeds 0 --limit 500      # quick smoke test

Needs data/raw/CIFAR-100-C (python -m data.download_cifar100c) and, per run,
results/<id>/seed<n>/last.pt (PyTorch models) or model.onnx (INT8 models such as M4,
which have no last.pt). Images are normalised exactly like the clean test set
(x / 255, then mean and std from the recipe).

Per run it writes results/<id>/seed<n>/corruption.npz (correct and total counts per
corruption, severity and class; resumable: finished cells are skipped on a rerun).
Into --out (default results/corruption) it writes
    corruption_accuracy.csv   id, seed, corruption, severity, n, top1
    corruption_summary.csv    id, seed, clean_top1, mean corrupted top-1, per-severity
                              means, absolute and relative drop, plus mean/std over seeds
    clean_check.csv           the model re-run on the clean test set and compared with the
                              logits saved at training time (catches a wrong checkpoint
                              or a device that changes predictions)
Two checks run before any number is trusted: CIFAR-100-C labels must equal the clean
test labels in each severity block, and the clean re-run must agree with the saved logits.

--limit N scores only the first N images of every cell and writes to a separate file
(corruption_limit<N>.npz); never use limited numbers in the report.
"""
import argparse
import csv
import json
import os
import pickle
import time
import warnings

import numpy as np

NUM_CLASSES = 100
# Same list as data.datasets.CORRUPTIONS (kept here so this file needs only NumPy to import).
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]
MEAN = np.array([0.5071, 0.4865, 0.4409], dtype=np.float32)
STD = np.array([0.2673, 0.2564, 0.2762], dtype=np.float32)


# ---- data ------------------------------------------------------------------------------------
def prep(images):
    """uint8 [N,32,32,3] -> float32 [N,3,32,32], normalised like ToTensor + Normalize."""
    x = images.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def load_cell(base, corruption, severity, limit=None):
    """Images [N,32,32,3] uint8 of one corruption at one severity (1-5), N=10000 or limit."""
    arr = np.load(os.path.join(base, f"{corruption}.npy"), mmap_mode="r")
    if arr.shape != (50000, 32, 32, 3):
        raise ValueError(f"{corruption}.npy: expected (50000, 32, 32, 3), got {arr.shape}")
    sl = slice((severity - 1) * 10000, severity * 10000)
    imgs = np.asarray(arr[sl])
    return imgs[:limit] if limit else imgs


def load_labels(base):
    labels = np.load(os.path.join(base, "labels.npy")).astype(np.int64)
    if labels.shape != (50000,):
        raise ValueError(f"labels.npy: expected (50000,), got {labels.shape}")
    return labels


def check_label_blocks(labels, test_labels=None):
    """Every severity block must be the clean test labels in the same order."""
    blocks = labels.reshape(5, 10000)
    if not (blocks == blocks[0]).all():
        raise RuntimeError("CIFAR-100-C labels differ between severity blocks: wrong or damaged download")
    if test_labels is not None and not np.array_equal(blocks[0], test_labels.astype(np.int64)):
        raise RuntimeError("CIFAR-100-C labels do not match the run's test_labels.npy: "
                           "the corrupted images are not aligned with the clean test order")


def load_clean_test(root):
    """Clean CIFAR-100 test images and labels from data/raw/cifar-100-python, or None."""
    path = os.path.join(root, "cifar-100-python", "test")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    imgs = np.asarray(d["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return imgs, np.asarray(d["fine_labels"], dtype=np.int64)


# ---- predictors ------------------------------------------------------------------------------
class TorchPredictor:
    fixed_batch = None

    def __init__(self, path, device):
        import torch
        from train.checkpoint import load_checkpoint
        self.torch, self.device = torch, device
        self.model, _ = load_checkpoint(path, device)
        self.model.eval()

    def __call__(self, x):
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(x).to(self.device)).float().cpu().numpy()


class OrtPredictor:
    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        self.fixed_batch = inp.shape[0] if isinstance(inp.shape[0], int) else None

    def __call__(self, x):
        return self.sess.run(None, {self.name: x})[0]


def pick_device(name):
    import torch
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_predictor(run_dir, device):
    pt, onnx_path = os.path.join(run_dir, "last.pt"), os.path.join(run_dir, "model.onnx")
    if os.path.exists(pt):
        return TorchPredictor(pt, device), "torch"
    if os.path.exists(onnx_path):
        return OrtPredictor(onnx_path), "onnxruntime"
    raise FileNotFoundError(f"{run_dir}: neither last.pt nor model.onnx found")


def predict(predictor, images, batch_size):
    """Logits float32 [N,100] for uint8 images, in order."""
    bs = predictor.fixed_batch or batch_size
    if len(images) % bs:
        raise ValueError(f"{len(images)} images do not divide into batches of {bs}")
    out = [predictor(prep(images[i:i + bs])) for i in range(0, len(images), bs)]
    return np.concatenate(out).astype(np.float32)


def class_counts(logits, labels):
    pred = logits.argmax(1)
    total = np.bincount(labels, minlength=NUM_CLASSES)
    correct = np.bincount(labels[pred == labels], minlength=NUM_CLASSES)
    return correct, total


# ---- per-run store ---------------------------------------------------------------------------
def store_path(run_dir, limit):
    return os.path.join(run_dir, f"corruption_limit{limit}.npz" if limit else "corruption.npz")


def load_store(path, corruptions):
    """Counts [C,5,100] and a done mask [C,5], restored from disk when the corruption list matches."""
    shape = (len(corruptions), 5, NUM_CLASSES)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        if list(z["corruptions"]) == list(corruptions):
            return z["correct"], z["total"], z["done"]
    return np.zeros(shape, np.int64), np.zeros(shape, np.int64), np.zeros(shape[:2], bool)


def save_store(path, correct, total, done, corruptions):
    tmp = path + ".tmp.npz"
    np.savez(tmp, correct=correct, total=total, done=done, corruptions=np.array(corruptions))
    os.replace(tmp, path)


def evaluate_run(predictor, base, run_dir, corruptions, limit, batch_size, labels):
    path = store_path(run_dir, limit)
    correct, total, done = load_store(path, corruptions)
    todo = [(c, s) for c in range(len(corruptions)) for s in range(5) if not done[c, s]]
    t0, n_done = time.time(), 0
    for ci, si in todo:
        name = corruptions[ci]
        imgs = load_cell(base, name, SEVERITIES[si], limit)
        y = labels[si * 10000:si * 10000 + len(imgs)]
        correct[ci, si], total[ci, si] = class_counts(predict(predictor, imgs, batch_size), y)
        done[ci, si] = True
        save_store(path, correct, total, done, corruptions)
        n_done += 1
        eta = (time.time() - t0) / n_done * (len(todo) - n_done)
        print(f"  {name:18s} severity {SEVERITIES[si]}: top-1 {correct[ci, si].sum() / total[ci, si].sum():.2%}"
              f"   [{n_done}/{len(todo)}, ~{eta / 60:.0f} min left]", flush=True)
    return correct, total, done


# ---- reporting -------------------------------------------------------------------------------
def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def accuracy_rows(run_id, seed, corruptions, correct, total, done):
    rows = []
    for ci, name in enumerate(corruptions):
        for si in range(5):
            if done[ci, si]:
                n = int(total[ci, si].sum())
                rows.append({"id": run_id, "seed": seed, "corruption": name, "severity": SEVERITIES[si],
                             "n": n, "top1": float(correct[ci, si].sum() / n)})
    return rows


def summary_row(run_id, seed, correct, total, done, clean_top1):
    acc = np.where(done, correct.sum(2) / np.maximum(total.sum(2), 1), np.nan)      # [C,5]
    mean_acc = float(np.nanmean(acc)) if done.any() else float("nan")
    row = {"id": run_id, "seed": seed, "cells_done": int(done.sum()), "cells_total": int(done.size),
           "clean_top1": clean_top1, "corrupted_top1": mean_acc}
    for si in range(5):
        row[f"sev{si + 1}"] = float(np.nanmean(acc[:, si])) if done[:, si].any() else float("nan")
    if clean_top1 is not None and done.any():
        row["drop_abs"] = clean_top1 - mean_acc
        row["drop_rel"] = (clean_top1 - mean_acc) / clean_top1
    return row


def seed_mean_rows(rows):
    """Mean and sample std over seeds for ids whose every row is complete."""
    out = []
    for run_id in dict.fromkeys(r["id"] for r in rows):
        rs = [r for r in rows if r["id"] == run_id and r["cells_done"] == r["cells_total"]]
        if len(rs) < 2:
            continue
        agg = {"id": run_id, "seed": f"mean of {len(rs)}", "cells_done": rs[0]["cells_done"],
               "cells_total": rs[0]["cells_total"]}
        for k in ("clean_top1", "corrupted_top1", "sev1", "sev2", "sev3", "sev4", "sev5", "drop_abs", "drop_rel"):
            vals = np.array([r[k] for r in rs if r.get(k) is not None], dtype=float)
            if len(vals):
                agg[k] = float(vals.mean())
                agg[k + "_std"] = float(vals.std(ddof=1))
        out.append(agg)
    return out


def clean_check(predictor, clean, run_dir, batch_size):
    """Re-run the clean test set and compare with the logits saved at training time."""
    saved_path = os.path.join(run_dir, "test_logits.npy")
    if clean is None or not os.path.exists(saved_path):
        return None
    imgs, labels = clean
    logits = predict(predictor, imgs, batch_size)
    saved = np.load(saved_path)
    return {"top1_now": float((logits.argmax(1) == labels).mean()),
            "top1_saved": float((saved.argmax(1) == labels).mean()),
            "argmax_agreement": float((logits.argmax(1) == saved.argmax(1)).mean())}


def main(argv=None, predictor_factory=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--results-dir", default="results")
    p.add_argument("--data-root", default="data/raw", help="folder that holds CIFAR-100-C/ (and cifar-100-python/)")
    p.add_argument("--out", help="output folder (default <results-dir>/corruption)")
    p.add_argument("--corruptions", nargs="+", default=CORRUPTIONS, choices=CORRUPTIONS + [
        "speckle_noise", "gaussian_blur", "spatter", "saturate"])
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--device", default="auto", help="auto, cpu, mps or cuda (PyTorch models only)")
    p.add_argument("--limit", type=int, help="score only the first N images per cell (smoke test)")
    p.add_argument("--min-agreement", type=float, default=0.99,
                   help="stop if the clean re-run agrees with the saved logits on fewer test images than this")
    args = p.parse_args(argv)

    base = os.path.join(args.data_root, "CIFAR-100-C")
    if not os.path.exists(os.path.join(base, "labels.npy")):
        raise SystemExit(f"{base}/labels.npy not found: run `python -m data.download_cifar100c` first")
    if args.limit and 10000 % args.limit:
        warnings.warn(f"--limit {args.limit} does not divide 10000; models with a fixed ONNX batch size may fail")
    if args.limit:
        warnings.warn("--limit is set: these numbers are a smoke test, not results")
    out = args.out or os.path.join(args.results_dir, "corruption" + (f"_limit{args.limit}" if args.limit else ""))
    labels = load_labels(base)
    clean = load_clean_test(args.data_root)
    if clean is None:
        warnings.warn(f"{args.data_root}/cifar-100-python/test not found: skipping the clean re-run check")
    if predictor_factory is None:
        device = pick_device(args.device)
        predictor_factory = lambda run_dir: make_predictor(run_dir, device)
        print(f"device: {device}")

    acc_rows, sum_rows, check_rows = [], [], []
    for run_id in args.ids:
        for seed in args.seeds:
            run_dir = os.path.join(args.results_dir, run_id, f"seed{seed}")
            print(f"{run_id} seed {seed}", flush=True)
            test_labels_path = os.path.join(run_dir, "test_labels.npy")
            check_label_blocks(labels, np.load(test_labels_path) if os.path.exists(test_labels_path) else None)
            predictor, kind = predictor_factory(run_dir)
            chk = clean_check(predictor, clean, run_dir, args.batch_size)
            if chk is not None:
                print(f"  clean re-run: top-1 {chk['top1_now']:.2%} (saved {chk['top1_saved']:.2%}), "
                      f"agrees with saved logits on {chk['argmax_agreement']:.2%} of images")
                check_rows.append({"id": run_id, "seed": seed, "runtime": kind, **chk})
                if chk["argmax_agreement"] < args.min_agreement:
                    raise SystemExit(f"{run_id} seed {seed}: clean re-run agrees with the saved logits on only "
                                     f"{chk['argmax_agreement']:.2%} of test images. Wrong checkpoint, or this device "
                                     "changes predictions (try --device cpu). Not scoring corruptions.")
            correct, total, done = evaluate_run(predictor, base, run_dir, args.corruptions, args.limit,
                                                args.batch_size, labels)
            saved_path = os.path.join(run_dir, "test_logits.npy")
            clean_top1 = None
            if os.path.exists(saved_path) and os.path.exists(test_labels_path):
                clean_top1 = float((np.load(saved_path).argmax(1) == np.load(test_labels_path)).mean())
            acc_rows += accuracy_rows(run_id, seed, args.corruptions, correct, total, done)
            sum_rows.append(summary_row(run_id, seed, correct, total, done, clean_top1))
            s = sum_rows[-1]
            print(f"  mean corrupted top-1 {s['corrupted_top1']:.2%} (clean "
                  f"{'n/a' if clean_top1 is None else f'{clean_top1:.2%}'})", flush=True)

    write_csv(os.path.join(out, "corruption_accuracy.csv"), acc_rows)
    write_csv(os.path.join(out, "corruption_summary.csv"), sum_rows + seed_mean_rows(sum_rows))
    if check_rows:
        write_csv(os.path.join(out, "clean_check.csv"), check_rows)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
