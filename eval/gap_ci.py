"""M1 vs M2 gap, overall and on M1's 10 worst validation classes (seed 0).
Paired bootstrap over test images.   python3 -m eval.gap_ci
"""
import numpy as np
from eval.metrics import load_run, worst_classes

a, b = load_run("results", "M1", 0), load_run("results", "M2", 0)
y = a["test"][1]
assert np.array_equal(y, b["test"][1])
hard = np.isin(y, worst_classes(a["val"][0].argmax(1), a["val"][1]))
d = (a["test"][0].argmax(1) == y).astype(float) - (b["test"][0].argmax(1) == y)
rng = np.random.default_rng(0)
s = []
for _ in range(10000):
    j = rng.integers(0, len(y), len(y))
    s.append((d[j].mean(), d[j][hard[j]].mean()))
s = np.array(s)
for name, point, v in (("top-1 gap", d.mean(), s[:, 0]), ("hard-class gap", d[hard].mean(), s[:, 1]),
                       ("hard minus top-1", d[hard].mean() - d.mean(), s[:, 1] - s[:, 0])):
    lo, hi = np.percentile(v, [2.5, 97.5])
    print(f"{name:<18}{100*point:6.1f} pts   95% CI [{100*lo:.1f}, {100*hi:.1f}]")
