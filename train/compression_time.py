"""Compression time per model and seed, read from the run folders.

Step time is what the compression step itself cost: the training-loop wall clock that
train.py records in meta.json (train_time_s; it adds up across resumes). A run that is
still going falls back to the last train_time_s in train_log.jsonl.

INT8 PTQ rows (M4, M12, *_int8) are timed by compress/quantize_int8.py on Vaikunth's Mac
CPU, not the 4070: quant_seconds in results/<id>/seed<n>/quant_meta.json covers loading
the 1,000 calibration images, MinMax calibration and quantizing (not ONNX export, not
eval). Where that file is not copied here, a hand entry in compress_time.json is used, e.g.
    {"seconds": 10.7, "step": "INT8 PTQ", "device": "Apple M5 MacBook CPU", "parent": "M1"}
and failing both, the times Vaikunth reported (REPORTED_PTQ below). PTQ rows print seconds.

End-to-end time adds every run the model depends on (its init, its teacher, what was
pruned, and theirs), each counted once, so M11 = M2 + M1 teacher + M11's own fine-tune.

    python -m train.compression_time
    python -m train.compression_time --seeds 0 --ids M1 M3 M8
"""
import argparse
import json
import os
import re
import statistics
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Optional


@dataclass(frozen=True)
class ModelSpec:
    run_id: str
    what: str
    timed_by: str                    # meta = train.py meta.json, ptq = quantize_int8 (Mac CPU), stage = scored only
    default_parent: Optional[str] = None   # float source of an INT8 row


MODELS = (
    ModelSpec("M1", "ResNet-50, 200 ep", "meta"),
    ModelSpec("M2", "ResNet-18, 200 ep", "meta"),
    ModelSpec("M3", "KD ResNet-18, 200 ep", "meta"),
    ModelSpec("M3_dkd", "DKD ResNet-18, 200 ep", "meta"),
    ModelSpec("M4", "INT8 PTQ of M1", "ptq", "M1"),
    ModelSpec("M5", "unstr. 50% + 30 ep", "meta"),
    ModelSpec("M6", "unstr. 70% + 30 ep", "meta"),
    ModelSpec("M7", "unstr. 90% + 30 ep", "meta"),
    ModelSpec("M1_ft", "dense M1 + 30 ep", "meta"),
    ModelSpec("M8", "struct. 25% + 30 ep", "meta"),
    ModelSpec("M9", "struct. 50% + 30 ep", "meta"),
    ModelSpec("M10_pruned", "A: M3 pruned 25%", "stage"),
    ModelSpec("M10", "A: + CE 30 ep", "meta"),
    ModelSpec("M11_pruned", "B: M2 pruned 25%", "stage"),
    ModelSpec("M11", "B: + KD 30 ep", "meta"),
    ModelSpec("M11_ce", "ctrl: + CE 30 ep", "meta"),
    ModelSpec("M12", "INT8 PTQ of M2", "ptq", "M2"),
    ModelSpec("M10_int8", "INT8 PTQ of M10", "ptq", "M10"),
    ModelSpec("M11_int8", "INT8 PTQ of M11", "ptq", "M11"),
    ModelSpec("M10_50_pruned", "A: M3 pruned 50%", "stage"),
    ModelSpec("M10_50", "A 50%: + CE 30 ep", "meta"),
    ModelSpec("M11_50_pruned", "B: M2 pruned 50%", "stage"),
    ModelSpec("M11_50", "B 50%: + KD 30 ep", "meta"),
    ModelSpec("M11_ce_50", "ctrl 50%: + CE 30 ep", "meta"),
    ModelSpec("M10_50_int8", "INT8 PTQ of M10_50", "ptq", "M10_50"),
    ModelSpec("M11_50_int8", "INT8 PTQ of M11_50", "ptq", "M11_50"),
)
SPECS = {m.run_id: m for m in MODELS}
# PTQ seconds per seed (0, 1, 2) Vaikunth reported on Dec 13 (Apple M5 MacBook CPU, ONNX Runtime
# 1.29.0, static QDQ, MinMax on data/calib_indices.json). Only used where neither quant_meta.json
# nor compress_time.json is present for that run.
PTQ_DEVICE = "Apple M5 MacBook CPU, ORT 1.29.0"
REPORTED_PTQ = {(run_id, seed): sec
                for run_id, per_seed in {
                    "M4": (10.7, 10.8, 12.3),
                    "M12": (4.3, 5.8, 5.9),
                    "M10_int8": (2.3, 2.8, 3.0),
                    "M11_int8": (2.3, 2.9, 3.1),
                    "M10_50_int8": (1.8, 2.0, 2.0),
                    "M11_50_int8": (1.7, 2.0, 2.0),
                }.items()
                for seed, sec in enumerate(per_seed)}
PTQ_STEP = "PTQ: calib image load + MinMax calibration + quantize (no export, no eval)"
SIDE_RUNS = {"M7_lr05": "side run picked on val, keep out of tables"}
NOT_RUNS = {"timing", "rq3", "x"}    # helper folders, and the --id x prune self-check
RUN_PATH = re.compile(r"results[\\/]+([^\\/]+)[\\/]+seed(\d+)(?:[\\/]+([^\\/]+))?")
SOURCE_TAG = {"meta.json": "meta", "quant_meta.json": "quant", "compress_time.json": "hand",
              "reported": "rep", "train_log.jsonl (running)": "log", "stage": "stage", "none": "-"}
PTQ_SOURCES = {"quant_meta.json", "compress_time.json", "reported"}


@dataclass(frozen=True, order=True)
class RunKey:
    run_id: str
    seed: int

    def __str__(self):
        return f"{self.run_id} seed {self.seed}"


@dataclass
class RunTime:
    key: RunKey
    step_s: Optional[float]          # None = not recorded anywhere
    source: str                      # meta.json | quant_meta.json | compress_time.json | reported | train_log.jsonl (running) | stage | none
    device: str = ""
    epochs: Optional[int] = None
    parents: tuple = ()              # RunKeys this run was built from (init, teacher, pruning source)
    notes: list = field(default_factory=list)


@dataclass
class ModelSummary:
    run_id: str
    what: str
    timed_by: str
    seeds: list
    step_min: list                   # per seed, None where missing
    sources: list                    # per seed: meta | quant | hand | rep | log | stage | -
    step_min_mean: Optional[float]
    step_min_sd: Optional[float]
    e2e_h_mean: Optional[float]
    e2e_complete: bool               # False if some upstream run has no time
    missing_seeds: list


def read_json(path):
    try:
        with open(path, encoding="utf-8-sig") as f:   # -sig: PowerShell may write a BOM
            return json.load(f)
    except (OSError, ValueError):
        return None


def path_to_key(path) -> Optional[tuple]:
    """'results/M1/seed0/last.pt' -> (RunKey('M1', 0), 'last.pt')."""
    m = RUN_PATH.search(str(path or ""))
    return (RunKey(m.group(1), int(m.group(2))), m.group(3)) if m else None


def prune_source(run_dir) -> Optional[RunKey]:
    """Where a pruned_init.pt came from, from prune_meta.json (any results/<id>/seed<n> path in it)."""
    pm = read_json(os.path.join(run_dir, "prune_meta.json")) or {}
    for k in ("source", "init", "parent", "ckpt", "checkpoint"):
        hit = path_to_key(pm.get(k))
        if hit:
            return hit[0]
    for v in pm.values():
        hit = path_to_key(v) if isinstance(v, str) else None
        if hit and hit[1] != "pruned_init.pt":
            return hit[0]
    return None


def parent_of(results, path, key: RunKey, notes: list) -> Optional[RunKey]:
    """The run a checkpoint path depends on. A pruned_init.pt belongs to the model that was pruned,
    not to the run folder it sits in (M10_pruned scores results/M10/seed0/pruned_init.pt, which
    comes from M3, not from M10's fine-tune)."""
    hit = path_to_key(path)
    if not hit:
        return None
    pkey, fname = hit
    if fname != "pruned_init.pt":
        return pkey if pkey != key else None
    notes.append("pruning step itself not timed (seconds)")
    src = prune_source(os.path.join(results, pkey.run_id, f"seed{pkey.seed}"))
    if src:
        return src if src != key else None
    notes.append(f"prune_meta.json names no source; assumed M1 seed {pkey.seed}")
    return RunKey("M1", pkey.seed)   # compress/prune_structured.py prunes M1 of the same seed by default


def read_run(results, key: RunKey) -> RunTime:
    run_dir = os.path.join(results, key.run_id, f"seed{key.seed}")
    meta = read_json(os.path.join(run_dir, "meta.json")) or {}
    run = meta.get("run") or {}
    parents, notes = [], []

    for path in (run.get("init"), run.get("teacher"), meta.get("checkpoint")):
        p = parent_of(results, path, key, notes)
        if p:
            parents.append(p)

    manual = read_json(os.path.join(run_dir, "compress_time.json")) or {}
    quant = read_json(os.path.join(run_dir, "quant_meta.json")) or {}
    spec = SPECS.get(key.run_id)
    float_src = manual.get("parent") or quant.get("src") or (spec.default_parent if spec else None)
    if float_src and not parents and (manual or quant or (spec and spec.timed_by == "ptq")):
        parents.append(RunKey(str(float_src), key.seed))

    common = dict(device=meta.get("device", ""), epochs=meta.get("epochs"),
                  parents=tuple(dict.fromkeys(parents)), notes=notes)
    if meta.get("train_time_s") is not None:
        return RunTime(key, float(meta["train_time_s"]), "meta.json", **common)

    if quant.get("quant_seconds") is not None:
        common["device"] = f"{quant.get('machine') or 'Mac CPU'}, ORT {quant.get('onnxruntime', '?')}"
        return RunTime(key, float(quant["quant_seconds"]), "quant_meta.json", **common)

    if manual.get("seconds") is not None:
        common["device"] = manual.get("device", common["device"])
        common["notes"] = notes + [manual.get("step", "hand-recorded")]
        return RunTime(key, float(manual["seconds"]), "compress_time.json", **common)

    if (key.run_id, key.seed) in REPORTED_PTQ:
        common["device"] = PTQ_DEVICE
        return RunTime(key, REPORTED_PTQ[(key.run_id, key.seed)], "reported", **common)

    log_path = os.path.join(run_dir, "train_log.jsonl")
    last = None
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    last = json.loads(line)
    if last and last.get("train_time_s") is not None:
        common["notes"] = notes + [f"still running or cut off at epoch {last['epoch']}"]
        return RunTime(key, float(last["train_time_s"]), "train_log.jsonl (running)", **common)

    if meta.get("stage"):            # eval_checkpoint: scored, no training; its cost is its parents'
        return RunTime(key, 0.0, "stage", **common)
    return RunTime(key, None, "none", **common)


def find_runs(results):
    keys = []
    for run_id in sorted(os.listdir(results)):
        d = os.path.join(results, run_id)
        if run_id in NOT_RUNS or not os.path.isdir(d):
            continue
        for s in os.listdir(d):
            m = re.fullmatch(r"seed(\d+)", s)
            if m and os.path.isdir(os.path.join(d, s)):
                keys.append(RunKey(run_id, int(m.group(1))))
    return sorted(keys)


def end_to_end(runs: dict):
    """Ancestor closure per run (memoised DFS), each ancestor counted once.
    Returns {key: (seconds, complete)}."""

    @lru_cache(maxsize=None)
    def closure(key: RunKey) -> frozenset:
        rt = runs.get(key)
        out = {key}
        for p in (rt.parents if rt else ()):
            out |= closure(p)
        return frozenset(out)

    totals = {}
    for key in runs:
        anc = closure(key)
        times = [runs[a].step_s if a in runs else None for a in anc]
        totals[key] = (sum(t for t in times if t is not None), all(t is not None for t in times))
    return totals


def summarise(runs, totals, ids, seeds):
    out = []
    for run_id in ids:
        spec = SPECS.get(run_id)
        per_seed = [runs.get(RunKey(run_id, s)) for s in seeds]
        mins = [rt.step_s / 60 if rt and rt.step_s is not None else None for rt in per_seed]
        have = [m for m, rt in zip(mins, per_seed) if m is not None and rt.source != "stage"]
        e2e = [totals[rt.key] for rt in per_seed if rt and rt.step_s is not None]
        is_quant = bool(per_seed) and any(rt and rt.source in PTQ_SOURCES for rt in per_seed)
        out.append(ModelSummary(
            run_id=run_id,
            what=spec.what if spec else SIDE_RUNS.get(run_id, "found in results/"),
            timed_by=spec.timed_by if spec else ("ptq" if is_quant else "meta"),
            seeds=list(seeds), step_min=mins,
            sources=[SOURCE_TAG[rt.source] if rt else "-" for rt in per_seed],
            step_min_mean=statistics.fmean(have) if have else None,
            step_min_sd=statistics.stdev(have) if len(have) > 1 else None,
            e2e_h_mean=statistics.fmean(t for t, _ in e2e) / 3600 if e2e else None,
            e2e_complete=bool(e2e) and all(c for _, c in e2e),
            missing_seeds=[s for s, m in zip(seeds, mins) if m is None]))
    return out


def fmt(x, spec):
    return "-" if x is None else format(x, spec)


def cell(minutes, source, ptq=False):
    if source == "stage":
        return "stage"
    if ptq:                          # PTQ takes seconds, so show seconds
        return fmt(None if minutes is None else minutes * 60, ".1f") + ("s" if minutes is not None else "") \
            + ("*" if source == "hand" else "^" if source == "rep" else "")
    return fmt(minutes, ".1f") + ("*" if source == "hand" else "~" if source == "log" else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--ids", nargs="+", help="default: every planned model plus any other run found")
    p.add_argument("--out", default=os.path.join("results", "compression_time.json"))
    args = p.parse_args()

    keys = sorted(set(find_runs(args.results)) | {RunKey(i, s) for i, s in REPORTED_PTQ})
    runs = {k: read_run(args.results, k) for k in keys}
    totals = end_to_end(runs)
    found = sorted({k.run_id for k in keys} - set(SPECS))
    ids = args.ids or [m.run_id for m in MODELS] + found
    rows = summarise(runs, totals, ids, args.seeds)

    seed_cols = "".join(f"{'seed' + str(s):>9}" for s in args.seeds)
    print("Compression step time (minutes on the RTX 4070; INT8 PTQ rows in seconds on Vaikunth's Mac CPU)"
          " and end-to-end hours\n")
    print(f"{'model':<14}{'what':<22}{seed_cols}{'mean':>8}{'sd':>6}{'e2e h':>8}  from")
    for r in rows:
        ptq = r.timed_by == "ptq"
        k = 60 if ptq else 1
        cells = "".join(f"{cell(m, s, ptq):>9}" for m, s in zip(r.step_min, r.sources))
        src = "/".join(dict.fromkeys(s for s in r.sources if s != "-")) or "-"
        flag = "" if r.e2e_complete or r.e2e_h_mean is None else "  (e2e partial)"
        mean = fmt(None if r.step_min_mean is None else r.step_min_mean * k, ".1f")
        mean += "s" if ptq and r.step_min_mean is not None else ""
        sd = fmt(None if r.step_min_sd is None else r.step_min_sd * k, ".1f")
        print(f"{r.run_id:<14}{r.what[:21]:<22}{cells}{mean:>8}{sd:>6}{fmt(r.e2e_h_mean, '.2f'):>8}  {src}{flag}")
    print("\nfrom: meta = train.py meta.json; quant = quant_meta.json quant_seconds; hand (*) ="
          " compress_time.json typed in;\nrep (^) = PTQ time Vaikunth reported, file not copied here;"
          " log (~) = run not finished, last logged\ntime; stage = scored without training, its e2e is"
          " its parents'; e2e partial = an upstream run has no time yet.\nPTQ e2e = its float parent's"
          " 4070 hours + the PTQ seconds on the Mac (different machines, PTQ part is tiny).")

    notes = sorted({(k, n) for k, rt in runs.items() for n in rt.notes
                    if n != "pruning step itself not timed (seconds)"})
    other_dev = sorted({(k, rt.device) for k, rt in runs.items()
                        if rt.device and "4070" not in rt.device and rt.source not in PTQ_SOURCES})
    ptq_runs = [rt for rt in runs.values() if rt.source in PTQ_SOURCES]
    ptq_devices = sorted({rt.device for rt in ptq_runs})
    by_src = {src: sum(rt.source == src for rt in ptq_runs) for src in sorted(PTQ_SOURCES)}
    side = [r for r in rows if r.run_id in SIDE_RUNS or r.run_id not in SPECS]
    print("\nNotes:")
    print("  pruning steps (seconds) are not timed; pruned models count their fine-tune and parents only")
    for k, n in notes:
        print(f"  {k}: {n}")
    if ptq_runs:
        print(f"  INT8 rows: {PTQ_STEP}")
        print(f"  INT8 rows ran on {' / '.join(ptq_devices)}, not the 4070 ({len(ptq_runs)} runs: "
              + ", ".join(f"{n} from {src}" for src, n in by_src.items() if n) + ")")
    for k, d in other_dev:
        print(f"  {k}: ran on {d}, not the 4070")
    for r in side:
        print(f"  {r.run_id}: {SIDE_RUNS.get(r.run_id, 'not in the plan list; check it belongs in the table')}")

    table = [r for r in rows if r.run_id not in SIDE_RUNS]   # side runs are one seed by design
    run_these = [(r.run_id, s) for r in table if r.timed_by != "ptq" for s in r.missing_seeds]
    hand = [(r.run_id, s) for r in table if r.timed_by == "ptq" for s in r.missing_seeds]
    print("\nStill missing:" + ("" if run_these or hand else " nothing"))
    if run_these:
        print("  no meta.json yet (run not done on this laptop, or its folder not copied here):")
        for run_id, s in run_these:
            print(f"    {run_id} seed {s}")
    if hand:
        print("  PTQ time needed (from Vaikunth): copy results\\<id>\\seed<n>\\quant_meta.json from Drive,"
              " or add it to\n  REPORTED_PTQ in this file, or type a hand entry from the repo root:")
        for run_id, s in hand:
            d = f"results\\{run_id}\\seed{s}"
            parent = SPECS[run_id].default_parent if run_id in SPECS else None
            ptxt = f', "parent": "{parent}"' if parent else ""
            print(f"    New-Item -ItemType Directory -Force {d} | Out-Null; Set-Content {d}\\compress_time.json "
                  f"'{{\"seconds\": SECONDS, \"step\": \"INT8 PTQ\", \"device\": \"{PTQ_DEVICE}\"{ptxt}}}'")
    cells = len(table) * len(args.seeds)
    print(f"\nverdict: {'COMPLETE' if not (run_these or hand) else 'INCOMPLETE'}: "
          f"{cells - len(run_these) - len(hand)} of {cells} model-seed cells have a time "
          f"({len(run_these)} need a run or its folder, {len(hand)} need a PTQ time)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": [asdict(r) for r in rows],
                   "runs": [asdict(rt) | {"key": str(k), "e2e_s": totals[k][0], "e2e_complete": totals[k][1]}
                            for k, rt in sorted(runs.items())]},
                  f, indent=2, default=str)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
