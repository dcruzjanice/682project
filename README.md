# A Deployment Audit of CNN Compression: Real Latency and Hidden Accuracy Costs

CS 682 project. 
Core setup: the fixed data split, data loading, CIFAR-style ResNets, the shared recipe and one training script.

## Layout

```
data/      datasets.py (loaders, augmentation, CIFAR-100-C loader), make_split.py, split_indices.json (after the first run), download_cifar100c.py
train/     train.py, models.py, checkpoint.py (checkpoint format and run-folder layout)
configs/   recipe.yaml (shared recipe), M1_seed*.yaml, M2_seed*.yaml (run configs)
results/   <id>/seed<n>/ for every run (not in git)
tests/     smoke_test.py
```

## Setup

```bash
pip install -r requirements.txt # pinned versions; on Colab restart the runtime after
python -m data.make_split --download # once, by one person; then commit data/split_indices.json
python -m tests.smoke_test # fake data, CPU, about 2 minutes
python -m data.download_cifar100c # 2.9 GB from Zenodo, when needed
```

Raw data goes in `data/raw/` (not in git). `data/split_indices.json` holds 45,000 train and
5,000 validation indices (exactly 50 validation images per class, seed 0) from the official
training set; the test set is the official 10,000. Loading checks the file's hash, the sizes
and that train and validation don't overlap.

## Training

```bash
python -m train.train --config configs/M1_seed0.yaml # ResNet-50
python -m train.train --config configs/M2_seed0.yaml # ResNet-18
python -m train.train --model resnet18 --seed 0 --id anything # same thing with flags
python -m train.train --model resnet50 --seed 0 --id x --init results/M1/seed0/last.pt
```

A run config is a small yaml with any of `id`, `model`, `seed`, `epochs`, `lr`, `init`; flags
override it. From scratch uses the recipe's `from_scratch` block; with `--init` it starts
from that checkpoint and uses `fine_tune`. `--epochs` and `--lr` overrides are recorded in
`meta.json`.

Time M1 and M2 for two epochs (the first includes start-up), then let the script apply the
200-vs-100 rule and print the run queue and commands:

```bash
python -m train.train --config configs/M1_seed0.yaml --epochs 2 --out results/timing/M1
python -m train.train --config configs/M2_seed0.yaml --epochs 2 --out results/timing/M2
python -m train.plan_epochs results/timing/M1 results/timing/M2      # --apply writes epochs to recipe.yaml
```

Check runs while or after they train (progress, ETA, loss spikes, divergence, stalls):

```bash
python -m train.check_runs results/M1/seed0 results/M2/seed0
```

### Saved Results

| File | Contents |
|---|---|
| `last.pt` | final-epoch checkpoint (the model; no checkpoint selection) |
| `val_logits.npy`, `test_logits.npy` | logits of `last.pt`, float32 `[N, 100]`, plus `val_labels.npy`, `test_labels.npy` |
| `train_log.jsonl` | per epoch: train loss, lr, val top-1, val NLL, training time |
| `meta.json` | config, seed, git commit, epochs, GPU hours, device, precision, hashes of split, recipe, init and `last.pt` |

Load a checkpoint with `train.checkpoint.load_checkpoint(path)`; it returns the model and
the checkpoint dict.

### Machines and resuming

`--device auto` (default) uses CUDA, then Apple MPS, then CPU. Mixed precision (bf16 where
the GPU supports it, fp16 otherwise) and channels-last are used on CUDA; MPS and CPU train
in FP32. Logits are always computed in FP32.

If a run is cut off, run the same command again. It resumes from the last finished epoch
(model, optimizer, schedule, AMP scaler, random state) and ends with the same weights as an
uninterrupted run. On Colab, keep data local and results on Drive:

```bash
python -m train.train --config configs/M1_seed0.yaml \
    --data-root /content/data/raw --results-dir /content/drive/MyDrive/cnc/results
```

## Recipe

Final values from the team's "Shared recipe options" doc.

| Setting | Value |
|---|---|
| Optimizer | SGD, Nesterov, momentum 0.9, weight decay 5e-4, batch 128 |
| From scratch | lr 0.1, 200 epochs, 1 warmup epoch, then cosine to 0 |
| From `--init` | lr 0.01, 30 epochs, cosine to 0 |
| Augmentation | random crop (padding 4), horizontal flip, Cutout 16 px |
| Label smoothing | none |
| Model used | final epoch; validation is not used to pick a checkpoint |
| Mixed precision | bf16 where supported, fp16 otherwise |

Models are torchvision ResNet-18/50 with the CIFAR stem: 3x3 stride-1 first convolution, no
max-pool.
