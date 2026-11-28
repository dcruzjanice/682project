#!/usr/bin/env python
"""Turn short timing runs into the 200-vs-100 epoch decision and a run queue per machine.

    python -m train.train --config configs/M1_seed0.yaml --epochs 2 --out results/timing/M1
    python -m train.train --config configs/M2_seed0.yaml --epochs 2 --out results/timing/M2
    python -m train.plan_epochs results/timing/M1 results/timing/M2

Rule (team plan): if M1 (ResNet-50) trains 200 epochs in about 8 hours on its fastest
machine, every from-scratch model and seed trains 200 epochs, otherwise 100.
Timing runs from several machines can be passed together (copy their folders over);
the queue then spreads the jobs across them. --apply writes the decision into
recipe.yaml. The plan is also saved as plan.json in the timing runs' parent folder.
"""
import argparse
import json
import os
import re
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

import yaml

from train.check_runs import load_run

FULL, SHORT = 200, 100
RUN_IDS = {"resnet50": "M1", "resnet18": "M2"}


@dataclass(frozen=True)
class Timing:
    model: str
    machine: str
    sec_per_epoch: float
    source: str

    def hours(self, epochs: int) -> float:
        return self.sec_per_epoch * epochs / 3600


@dataclass(frozen=True)
class Job:
    run_id: str
    model: str
    seed: int

    @property
    def command(self) -> str:
        return f"python -m train.train --config configs/{self.run_id}_seed{self.seed}.yaml"


@dataclass
class Slot:
    job: Job
    start_h: float
    end_h: float


@dataclass
class Plan:
    epochs: int
    budget_hours: float
    m1: Timing
    m1_hours_at_full: float
    queues: dict[str, list[Slot]] = field(default_factory=dict)
    unplaced: list[Job] = field(default_factory=list)


def read_timing(path: str) -> Timing:
    run = load_run(path)
    if not run.finished:
        raise SystemExit(f"{path}: timing run has no meta.json yet; let it finish")
    secs = run.epoch_seconds()
    steady = secs[1:] or secs   # epoch 1 includes cuDNN autotuning and worker start-up
    m = run.meta
    return Timing(m["run"]["model"], f"{m['host']} / {m['device']}", statistics.median(steady), path)


def schedule(jobs: list[Job], timings: list[Timing], epochs: int) -> tuple[dict[str, list[Slot]], list[Job]]:
    """Longest job first, each onto the machine where it would finish earliest. O(n log n + n*m)."""
    hours = {}
    for t in timings:
        key = (t.model, t.machine)
        hours[key] = min(hours.get(key, float("inf")), t.hours(epochs))
    machines = sorted({t.machine for t in timings})
    free = dict.fromkeys(machines, 0.0)
    queues = {m: [] for m in machines}
    unplaced = []
    fastest = lambda j: min((h for (model, _), h in hours.items() if model == j.model), default=0.0)
    for job in sorted(jobs, key=fastest, reverse=True):
        options = [(free[m] + hours[(job.model, m)], m) for m in machines if (job.model, m) in hours]
        if not options:
            unplaced.append(job)
            continue
        end, m = min(options)
        queues[m].append(Slot(job, free[m], end))
        free[m] = end
    return {m: q for m, q in queues.items() if q}, unplaced


def set_scratch_epochs(recipe_path: str, epochs: int):
    text = open(recipe_path).read()
    new, n = re.subn(r"(from_scratch:[^\n]*\n(?:[ \t]+[^\n]*\n)*?[ \t]+epochs:[ \t]*)\d+",
                     rf"\g<1>{epochs}", text, count=1)
    if n != 1:
        raise SystemExit(f"could not find from_scratch.epochs in {recipe_path}; edit it by hand")
    with open(recipe_path, "w") as f:
        f.write(new)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("timing_runs", nargs="+", help="folders of finished timing runs")
    p.add_argument("--budget-hours", type=float, default=8.0, help="M1 must fit in this at 200 epochs")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="seeds to queue (poster: 0)")
    p.add_argument("--recipe", default="configs/recipe.yaml")
    p.add_argument("--apply", action="store_true", help="write the decided epochs into recipe.yaml")
    args = p.parse_args()

    timings = [read_timing(path) for path in args.timing_runs]
    r50 = [t for t in timings if t.model == "resnet50"]
    if not r50:
        raise SystemExit("no ResNet-50 timing run given; the decision depends on M1")
    m1 = min(r50, key=lambda t: t.sec_per_epoch)
    epochs = FULL if m1.hours(FULL) <= args.budget_hours else SHORT

    jobs = [Job(RUN_IDS[model], model, s) for model in RUN_IDS for s in args.seeds]
    queues, unplaced = schedule(jobs, timings, epochs)
    plan = Plan(epochs, args.budget_hours, m1, m1.hours(FULL), queues, unplaced)

    print(f"M1 (ResNet-50) on {m1.machine}: {m1.sec_per_epoch:.0f} s/epoch, so {FULL} epochs take "
          f"{plan.m1_hours_at_full:.1f} h against a budget of {args.budget_hours:.1f} h.")
    print(f"Decision: {epochs} epochs for every from-scratch model and seed.")
    current = yaml.safe_load(open(args.recipe))["from_scratch"]["epochs"]
    recipe_ok = current == epochs or args.apply
    if current == epochs:
        print(f"{args.recipe} already says {epochs}; nothing to change.")
    elif args.apply:
        set_scratch_epochs(args.recipe, epochs)
        print(f"Wrote from_scratch.epochs: {epochs} into {args.recipe}. Commit it so the team trains the same.")
    else:
        print(f"{args.recipe} says {current}. Rerun with --apply to write {epochs} and commit it; "
              "commands are withheld until then, because the train script reads epochs from the recipe.")

    start = datetime.now()
    for machine, slots in queues.items():
        print(f"\nQueue on {machine}:")
        for s in slots:
            done = start + timedelta(hours=s.end_h)
            print(f"  {s.job.run_id} seed {s.job.seed}: {s.end_h - s.start_h:.1f} h, done about {done:%a %H:%M}")
        if recipe_ok:
            print("  command: " + " && ".join(s.job.command for s in slots))
    for job in unplaced:
        print(f"\nNo timing for {job.model} on any machine, so {job.run_id} seed {job.seed} is not queued.")

    out = os.path.join(os.path.dirname(os.path.normpath(args.timing_runs[0])), "plan.json")
    with open(out, "w") as f:
        json.dump(asdict(plan) | {"made_at": start.isoformat(timespec="minutes")}, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
