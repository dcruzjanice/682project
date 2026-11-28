"""CIFAR-100 data with the fixed 45k/5k/10k split, plus CIFAR-100-C.

The split never changes: it is read from data/split_indices.json, which
data/make_split.py writes once and the repo commits. Loading checks its hash,
its sizes and that train and val do not overlap, so a changed split fails loudly.
"""
import hashlib
import json
import os
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR100

# Corruption types in CIFAR-100-C (Hendrycks & Dietterich, 2019). The four
# "extra" types are distributed too but are conventionally excluded from mCE.
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
EXTRA_CORRUPTIONS = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_digest(split: dict) -> str:
    """SHA-256 of the train and val index lists, independent of JSON formatting."""
    payload = json.dumps({"train": list(map(int, split["train"])), "val": list(map(int, split["val"]))},
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def load_split(split_file: str) -> dict:
    """Load data/split_indices.json and check it is the committed, untouched split."""
    if not os.path.exists(split_file):
        raise FileNotFoundError(
            f"{split_file} missing. Run `python -m data.make_split --download` once, "
            "then commit it so everyone uses the same file.")
    with open(split_file) as f:
        doc = json.load(f)
    train, val = np.asarray(doc["train"], dtype=np.int64), np.asarray(doc["val"], dtype=np.int64)
    if split_digest(doc) != doc["sha256"]:
        raise RuntimeError(f"{split_file} was edited: its indices no longer match its sha256.")
    if len(train) != 45000 or len(val) != 5000:
        raise RuntimeError(f"expected 45000/5000, got {len(train)}/{len(val)}")
    if np.intersect1d(train, val).size:
        raise RuntimeError("train and val indices overlap")
    return {"train": train, "val": val, "sha256": doc["sha256"]}


class Cutout:
    """Zero one random size x size square of a normalised image tensor (DeVries & Taylor, 2017).

    The square's centre can fall anywhere in the image, so part of it may lie outside.
    Uses torch's RNG, which the seeded DataLoader workers control.
    """

    def __init__(self, size: int):
        self.size = size

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        _, h, w = img.shape
        cy, cx = torch.randint(h, (1,)).item(), torch.randint(w, (1,)).item()
        y0, y1 = max(0, cy - self.size // 2), min(h, cy + self.size // 2)
        x0, x1 = max(0, cx - self.size // 2), min(w, cx + self.size // 2)
        img = img.clone()
        img[:, y0:y1, x0:x1] = 0.0
        return img

    def __repr__(self):
        return f"Cutout(size={self.size})"


def build_transforms(cfg: dict, train: bool):
    norm = transforms.Normalize(cfg["data"]["mean"], cfg["data"]["std"])
    if not train:
        return transforms.Compose([transforms.ToTensor(), norm])
    aug = cfg["data"]["augment"]
    t = [transforms.RandomCrop(32, padding=aug["random_crop_padding"])]
    if aug["horizontal_flip"]:
        t.append(transforms.RandomHorizontalFlip())
    if aug.get("trivial_augment"):
        t.append(transforms.TrivialAugmentWide())
    t += [transforms.ToTensor(), norm]
    if aug.get("cutout", 0):
        t.append(Cutout(aug["cutout"]))
    return transforms.Compose(t)


def get_datasets(cfg: dict, download: bool = False) -> tuple:
    """Return ({'train','val','test'} -> Dataset, split info).

    train/val both index the official 50k training set; val gets eval transforms.
    test is the official 10k test set, in its original order.
    """
    root = cfg["data"]["root"]
    idx = load_split(cfg["data"]["split_file"])
    train_aug = CIFAR100(root, train=True, transform=build_transforms(cfg, True), download=download)
    train_plain = CIFAR100(root, train=True, transform=build_transforms(cfg, False), download=download)
    test = CIFAR100(root, train=False, transform=build_transforms(cfg, False), download=download)
    ds = {
        "train": Subset(train_aug, idx["train"].tolist()),
        "val": Subset(train_plain, idx["val"].tolist()),
        "test": test,
    }
    return ds, idx


def _seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    import random
    random.seed(s)


def make_loader(dataset, cfg: dict, train: bool, seed: int = 0, batch_size: int | None = None):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size or cfg["optim"]["batch_size"],
        shuffle=train,
        drop_last=train,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg["data"]["num_workers"] > 0,
        worker_init_fn=_seed_worker,
        generator=g,
    )


def fine_to_coarse(root: str) -> np.ndarray:
    """Length-100 array mapping fine label -> superclass (0..19), read from the raw files."""
    with open(os.path.join(root, "cifar-100-python", "train"), "rb") as f:
        d = pickle.load(f, encoding="latin1")
    fine, coarse = np.asarray(d["fine_labels"]), np.asarray(d["coarse_labels"])
    mapping = np.full(100, -1, dtype=np.int64)
    mapping[fine] = coarse
    assert (mapping >= 0).all()
    return mapping


def class_names(root: str) -> tuple:
    with open(os.path.join(root, "cifar-100-python", "meta"), "rb") as f:
        m = pickle.load(f, encoding="latin1")
    return m["fine_label_names"], m["coarse_label_names"]


class CIFAR100C(Dataset):
    """One corruption type at one severity (1-5) from data/CIFAR-100-C/*.npy.

    Each <corruption>.npy holds 50k images: severities 1..5 stacked in order,
    10k test images each, aligned with labels.npy and with the CIFAR-100 test order.
    """

    def __init__(self, root: str, corruption: str, severity: int, transform=None):
        assert 1 <= severity <= 5
        base = os.path.join(root, "CIFAR-100-C")
        sl = slice((severity - 1) * 10000, severity * 10000)
        self.images = np.load(os.path.join(base, f"{corruption}.npy"), mmap_mode="r")[sl]
        self.labels = np.load(os.path.join(base, "labels.npy"))[sl].astype(np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.fromarray(np.asarray(self.images[i]))
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[i])
