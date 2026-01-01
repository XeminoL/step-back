import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, model

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
w = 1000.0 / data.distances_mm
fm = model.train(points[data.train], w)


def rms(a, b):
    s, r, o = model.similarity(a, b, np.ones(len(a)))
    return np.sqrt(np.mean(np.sum((s * a @ r.T + o - b) ** 2, axis=1))) / np.ptp(b[:, 0])


floor = np.median([rms(points[i, 5], points[i, 6]) for i in data.test])
ex = lambda x: np.sqrt(max(x ** 2 - floor ** 2, 0))
pop, own, scale_fix = [], [], []
for i in data.test:
    me = model.train(points[i:i + 1, 1:6], w[1:6], iterations=6)
    me = model.FaceModel(shape=fm.shape, depth=me.depth, noise=fm.noise, spread=fm.spread)
    near, far = points[i, 0], points[i, 6]
    pop.append(rms(model.correct(fm, near, w[0], w[6], fm.fit(far, w[6]).tilt), far))
    own.append(rms(model.correct(me, near, w[0], w[6], me.fit(far, w[6]).tilt), far))
    ratio = np.median(me.depth[np.abs(fm.depth) > 0.02] / fm.depth[np.abs(fm.depth) > 0.02])
    scale_fix.append(ratio)
b = np.median([rms(points[i, 0], points[i, 6]) for i in data.test])
print(f"before {b*100:.2f}  population depth {np.median(pop)*100:.2f} removed {100*(1-ex(np.median(pop))/ex(b)):.0f}%  own depth (from 91-366 cm photos) {np.median(own)*100:.2f} removed {100*(1-ex(np.median(own))/ex(b)):.0f}%")
print("own/pop depth ratio per person:", np.round(scale_fix, 2))
