import sys
from pathlib import Path

import numpy as np
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, model

data = cmdp.load()
info = scipy.io.loadmat(cmdp.ROOT / "CMDP-ANNO" / "dinfo.mat", squeeze_me=True)
F = info["fids_Manual_OR"]
points = np.stack([F[:, :55, :], F[:, 55:, :]], axis=-1).transpose(0, 2, 1, 3)
w = 1000.0 / data.distances_mm
sets = {"all 55": np.arange(55), "no ears/contour": np.arange(17)}
names = info["infos"][0].customKeyPointsNames if hasattr(info["infos"][0], "customKeyPointsNames") else None
fm = model.train(points[data.train], w)


def rms(a, b):
    s, r, o = model.similarity(a, b, np.ones(len(a)))
    return np.sqrt(np.mean(np.sum((s * a @ r.T + o - b) ** 2, axis=1))) / np.ptp(b[:, 0])


floor = np.median([rms(points[i, 5], points[i, 6]) for i in data.test])
ex = lambda x: np.sqrt(max(x ** 2 - floor ** 2, 0))
b = np.median([rms(points[i, 0], points[i, 6]) for i in data.test])
o = np.median([rms(model.correct(fm, points[i, 0], w[0], w[6], fm.fit(points[i, 6], w[6]).tilt), points[i, 6]) for i in data.test])
e = np.median([rms(model.correct(fm, points[i, 0], model.estimate(fm, points[i, 0])[0], w[6], fm.fit(points[i, 6], w[6]).tilt), points[i, 6]) for i in data.test])
print(f"manual landmarks: floor {floor*100:.2f} before {b*100:.2f} oracle {o*100:.2f} ({100*(1-ex(o)/ex(b)):.0f}%) estimated {e*100:.2f} ({100*(1-ex(e)/ex(b)):.0f}%)")
print("depth mm", np.round(fm.depth * 1000).astype(int))
