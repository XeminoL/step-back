import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import camera, cmdp

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
IRIS_MM, IRIS_SD = 11.7, 0.46
P, D = data.paths.shape
f_mm = np.zeros((P, D)); f_px = np.zeros((P, D))
for i in range(P):
    for j in range(D):
        f_mm[i, j], f_px[i, j] = camera.focal(data.paths[i, j])
iris = 0.5 * (np.linalg.norm(points[..., 469, :] - points[..., 471, :], axis=-1) + np.linalg.norm(points[..., 474, :] - points[..., 476, :], axis=-1))
m = iris / f_px * f_mm / IRIS_MM
s = f_mm * (1 + 1 / m)
z = data.distances_mm[None, :] * np.ones((P, 1))
ok = ~np.isnan(f_mm)
print("photos with EXIF focal:", ok.sum(), "of", ok.size)
for j in range(D):
    k = ok[:, j]
    pin = f_mm[k, j] / m[k, j]
    print(f"  {data.distances_mm[j]/10:4.0f} cm (f median {np.median(f_mm[k, j]):.0f} mm): pinhole {np.median((pin - z[k, j]) / z[k, j])*100:+.1f}%  thin lens {np.median((s[k, j] - z[k, j]) / z[k, j])*100:+.1f}%")
tr = np.zeros(P, bool); tr[data.train] = True
sel = ok & tr[:, None]
F = f_mm[sel]; R = (z - s)[sel]; Z = z[sel]
wt = 1 / (Z * IRIS_SD / IRIS_MM) ** 2
A = np.column_stack([np.ones_like(F), F])
W = np.sqrt(wt)
coef, *_ = np.linalg.lstsq(A * W[:, None], R * W, rcond=None)
chi2 = np.sum(wt * (R - A @ coef) ** 2); nu = R.size - 2
print(f"offset h = a + b f (train, weighted): a = {coef[0]:.0f} mm, b = {coef[1]:.2f}; chi2/nu = {chi2/nu:.2f}")
te = ok & ~tr[:, None]
zt = s + coef[0] + coef[1] * f_mm
rel = ((zt - z) / z)
u = IRIS_SD / IRIS_MM
print("test rel err median/sd % per distance:")
for j in range(D):
    r = rel[te[:, j], j]
    print(f"  {data.distances_mm[j]/10:4.0f} cm: median {np.median(r)*100:+.1f} sd {np.std(r)*100:.1f} (n={r.size})")
print(f"Type B from iris only: {u*100:.1f}%; coverage of +-2u on test: {np.mean(np.abs(rel[te]) <= 2*u)*100:.0f}%")
