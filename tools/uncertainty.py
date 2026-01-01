import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, distance, model

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
sc = np.load(cmdp.ROOT / "scale.npz")
f_mm, f_px = sc["f_mm"], sc["f_px"]
w = 1000.0 / data.distances_mm
P, D = data.paths.shape
z_true = np.tile(data.distances_mm, (P, 1))
left, right = distance.iris_pixels(points)

tr = data.train
ok = ~np.isnan(f_mm)
sel = np.zeros((P, D), bool); sel[tr] = True; sel &= ok
lens, chi = distance.fit_lens(f_mm[sel], f_px[sel], left[sel], right[sel], z_true[sel])
print(f"lens offset a={lens.a_mm:.0f} mm b={lens.b:.2f}, pixel noise {lens.pixel_noise*100:.2f}%, chi2/nu {chi:.2f}, inflate {lens.inflate:.2f}")

rng = np.random.default_rng(0)
folds = np.array_split(rng.permutation(tr), 4)
raw, truth = [], []
for k in range(4):
    held = folds[k]
    fm = model.train(points[np.setdiff1d(tr, held)], w)
    for i in held:
        for j in range(D):
            raw.append(model.estimate(fm, points[i, j])[:2]); truth.append(w[j])
raw = np.array(raw); truth = np.array(truth)
cal = distance.calibrate_shape(raw[:, 0], truth)
print(f"shape calibration: w = {cal.intercept:.3f} + {cal.slope:.3f} raw, common Type B {cal.common:.3f} /m")

fm = model.train(points[tr], w)
rows = []
for i in data.test:
    for j in range(D):
        rw, fs, _ = model.estimate(fm, points[i, j])
        w1, u1 = distance.shape_inverse_distance(cal, rw, fs)
        if ok[i, j]:
            z2, uz2 = distance.scale_distance(lens, f_mm[i, j], f_px[i, j], left[i, j], right[i, j])
            w2, u2 = 1000.0 / z2, 1000.0 * uz2 / z2 ** 2
            wc, uc, c2 = distance.combine(w1, u1, w2, u2)
        else:
            w2 = u2 = c2 = np.nan
            wc, uc = w1, u1
        lo, hi = distance.interval(wc, uc, rng, draws=40000)
        lo1, hi1 = distance.interval(w1, u1, rng, draws=40000)
        rows.append((j, data.distances_mm[j], lo, hi, lo1, hi1, c2, uc, wc))
rows = np.array(rows)
print("test coverage of 95% intervals and median width:")
for j in range(D):
    r = rows[rows[:, 0] == j]
    inside = (r[:, 2] <= r[:, 1]) & (r[:, 1] <= r[:, 3])
    inside1 = (r[:, 4] <= r[:, 1]) & (r[:, 1] <= r[:, 5])
    print(f"  {data.distances_mm[j]/10:4.0f} cm: combined {inside.mean()*100:3.0f}% [{np.median(r[:,2])/10:.0f}, {np.median(r[:,3])/10:.0f}] cm | shape only {inside1.mean()*100:3.0f}% [{np.median(r[:,4])/10:.0f}, {np.median(r[:,5])/10:.0f}] cm")
c2 = rows[:, 6][~np.isnan(rows[:, 6])]
print(f"two-path consistency chi2 (1 dof): median {np.median(c2):.2f}, over 3.84: {np.mean(c2 > 3.84)*100:.0f}%")
near = rows[(rows[:, 0] <= 2)]
inside = (near[:, 2] <= near[:, 1]) & (near[:, 1] <= near[:, 3])
print(f"61-122 cm combined coverage: {inside.mean()*100:.0f}% (target 90-98%)")
wc, uc = rows[0, 8], rows[0, 7]
gum = (1000 / (wc + 1.96 * uc), 1000 / (wc - 1.96 * uc))
mc = distance.interval(wc, uc, rng)
print(f"one photo: GUM-style [{gum[0]/10:.1f}, {gum[1]/10:.1f}] cm vs Monte Carlo shortest [{mc[0]/10:.1f}, {mc[1]/10:.1f}] cm")
np.savez(cmdp.ROOT / "calibration.npz", lens=[lens.a_mm, lens.b, lens.pixel_noise, lens.inflate], lens_cov=lens.cov, shape=[cal.intercept, cal.slope, cal.common])
