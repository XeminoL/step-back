import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, model

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
w = 1000.0 / data.distances_mm
fm = model.train(points[data.train], w)
print("depth mm p1/p50/p99", np.round(1000 * np.percentile(fm.depth, [1, 50, 99]), 1))


def rms(a, b):
    s, r, o = model.similarity(a, b, np.ones(len(a)))
    return np.sqrt(np.mean(np.sum((s * a @ r.T + o - b) ** 2, axis=1))) / np.ptp(b[:, 0])


est = np.array([[model.estimate(fm, points[i, j]) for j in range(7)] for i in data.test])
for j in range(7):
    e = est[:, j, 0]
    print(f"{data.distances_mm[j] / 10:5.0f} cm: w true {w[j]:.2f} est median {np.median(e):.2f}, err sd {np.std(e - w[j]):.3f}, fit sigma {np.median(est[:, j, 1]):.3f}, chi2/nu {np.median(est[:, j, 2]):.2f}")
floor = np.median([rms(points[i, 5], points[i, 6]) for i in data.test])
print(f"floor 366 vs 488: {floor * 100:.2f}%")
ex = lambda x: np.sqrt(max(x ** 2 - floor ** 2, 0))
for j0 in (0, 1, 2):
    before, after, oracle = [], [], []
    for k, i in enumerate(data.test):
        near, far = points[i, j0], points[i, 6]
        tilt = fm.fit(far, w[6]).tilt
        before.append(rms(near, far))
        after.append(rms(model.correct(fm, near, est[k, j0, 0], w[6], tilt), far))
        oracle.append(rms(model.correct(fm, near, w[j0], w[6], tilt), far))
    b, a, o = np.median(before), np.median(after), np.median(oracle)
    print(f"{data.distances_mm[j0] / 10:4.0f} cm -> 488: before {b * 100:.2f}% after {a * 100:.2f}% oracle {o * 100:.2f}%  removed {100 * (1 - ex(a) / ex(b)):.0f}% (oracle {100 * (1 - ex(o) / ex(b)):.0f}%)")
