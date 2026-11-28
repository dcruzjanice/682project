#!/usr/bin/env python
"""Download CIFAR-100-C from Zenodo (record 3555552) and unpack it into data/raw/CIFAR-100-C/.

The archive is about 2.9 GB. The expected MD5 is read from Zenodo's own record
metadata, so the download is verified without a hard-coded checksum. Resumes a
partial download. Run from the repo root:

    python -m data.download_cifar100c
"""
import argparse
import hashlib
import json
import os
import tarfile
import urllib.request

RECORD = "3555552"
API = f"https://zenodo.org/api/records/{RECORD}"
FILENAME = "CIFAR-100-C.tar"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def record_entry():
    with urllib.request.urlopen(API, timeout=60) as r:
        rec = json.load(r)
    for f in rec["files"]:
        if f["key"] == FILENAME:
            url = f["links"].get("self") or f"https://zenodo.org/records/{RECORD}/files/{FILENAME}?download=1"
            return url, f["size"], f["checksum"].split(":", 1)[-1]
    raise SystemExit(f"{FILENAME} not found in Zenodo record {RECORD}")


def download(url, dest, size):
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if have == size:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "ab" if have else "wb") as f:
        if have and r.status != 206:          # server ignored the range request: start over
            f.seek(0)
            f.truncate()
            have = 0
        done = have
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            print(f"\r{done / 1e9:.2f} / {size / 1e9:.2f} GB", end="", flush=True)
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/raw")
    p.add_argument("--keep-tar", action="store_true")
    a = p.parse_args()
    os.makedirs(a.root, exist_ok=True)
    target = os.path.join(a.root, "CIFAR-100-C")
    if os.path.exists(os.path.join(target, "labels.npy")):
        print(f"{target} already present; nothing to do.")
        return

    url, size, expected = record_entry()
    tar_path = os.path.join(a.root, FILENAME)
    print(f"downloading {url} ({size / 1e9:.2f} GB)")
    download(url, tar_path, size)
    got = md5(tar_path)
    if got != expected:
        raise SystemExit(f"MD5 mismatch: got {got}, Zenodo says {expected}. Delete {tar_path} and retry.")
    print(f"MD5 ok ({got}); extracting")
    with tarfile.open(tar_path) as t:
        t.extractall(a.root, filter="data")
    n = len([f for f in os.listdir(target) if f.endswith(".npy")])
    print(f"extracted {n} .npy files to {target}")
    if not a.keep_tar:
        os.remove(tar_path)


if __name__ == "__main__":
    main()
