import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, model

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
w = 1000.0 / data.distances_mm
fm = model.train(points[data.train], w)
res = np.zeros((len(data.test), 7))
for k, i in enumerate(data.test):
    fits = [fm.fit(points[i, j], w[j]) for j in range(7)]
    a = 1.0 + fm.depth[None, :] * w[:, None]
    own = np.array([f.local * a[j][:, None] - fm.depth[:, None] * f.tilt for j, f in enumerate(fits)])
    person = own.mean(axis=0)
    for j, f in enumerate(fits):
        pred = model.project(person, fm.depth, w[j], f.tilt)
        width = np.ptp(pred[:, 0])
        res[k, j] = np.sqrt(np.mean(np.sum((f.local - pred) ** 2, axis=1))) / width
print("in-sample residual per photo (% face width), median over test people:")
for j in range(7):
    print(f"  {data.distances_mm[j]/10:4.0f} cm: {np.median(res[:, j])*100:.2f}")
