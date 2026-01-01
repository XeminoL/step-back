import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, distance, model

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
sc = np.load(cmdp.ROOT / "scale.npz")
cal = np.load(cmdp.ROOT / "calibration.npz")
lens = distance.Lens(*cal["lens"][:2], cal["lens_cov"], *cal["lens"][2:])
shape_cal = distance.ShapeCalibration(*cal["shape"])
w = 1000.0 / data.distances_mm
fm = model.train(points[data.train], w)
left, right = distance.iris_pixels(points)


def rms(a, b):
    s, r, o = model.similarity(a, b, np.ones(len(a)))
    return np.sqrt(np.mean(np.sum((s * a @ r.T + o - b) ** 2, axis=1))) / np.ptp(b[:, 0])


def measured(i, j):
    rw, fs, _ = model.estimate(fm, points[i, j])
    w1, u1 = distance.shape_inverse_distance(shape_cal, rw, fs)
    if np.isnan(sc["f_mm"][i, j]):
        return w1
    z2, uz2 = distance.scale_distance(lens, sc["f_mm"][i, j], sc["f_px"][i, j], left[i, j], right[i, j])
    return distance.combine(w1, u1, 1000.0 / z2, 1000.0 * uz2 / z2 ** 2)[0]


def residual(i, j, fits, person):
    f = fits[j]
    pred = model.project(person, fm.depth, w[j], f.tilt)
    return np.sqrt(np.mean(np.sum((f.local - pred) ** 2, axis=1))) / np.ptp(pred[:, 0])


far = 6
for j0 in (0, 1, 2):
    removed, removed_oracle, before_all, after_all = [], [], [], []
    for i in data.test:
        fits = [fm.fit(points[i, j], w[j]) for j in range(7)]
        a = 1.0 + fm.depth[None, :] * w[:, None]
        person = np.mean([f.local * a[j][:, None] - fm.depth[:, None] * f.tilt for j, f in enumerate(fits)], axis=0)
        floor = np.hypot(residual(i, j0, fits, person), residual(i, far, fits, person))
        tilt = fits[far].tilt
        near = points[i, j0]
        before = rms(near, points[i, far])
        after = rms(model.correct(fm, near, measured(i, j0), w[far], tilt), points[i, far])
        oracle = rms(model.correct(fm, near, w[j0], w[far], tilt), points[i, far])
        ex = lambda x: np.sqrt(max(x ** 2 - floor ** 2, 0.0))
        removed.append(1 - ex(after) / ex(before))
        removed_oracle.append(1 - ex(oracle) / ex(before))
        before_all.append(before); after_all.append(after)
    print(f"{data.distances_mm[j0] / 10:4.0f} cm -> 488 cm: before {np.median(before_all) * 100:.2f}% after {np.median(after_all) * 100:.2f}%, perspective part removed median {np.median(removed) * 100:.0f}% (true distance {np.median(removed_oracle) * 100:.0f}%)")
