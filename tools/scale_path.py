import numpy as np

from common import landmarks
from stepback import camera, cmdp, distance

dataset = cmdp.load()
points = landmarks()
people, shots = dataset.paths.shape
f_mm, f_px = np.zeros((people, shots)), np.zeros((people, shots))
for person in range(people):
    for shot in range(shots):
        f_mm[person, shot], f_px[person, shot] = camera.focal(dataset.paths[person, shot])
left, right = distance.iris_pixels(points)
iris = 0.5 * (left + right)
magnification = iris / f_px * f_mm / distance.IRIS_MM
thin_lens = f_mm * (1 + 1 / magnification)
true_mm = dataset.distances_mm[None, :] * np.ones((people, 1))
has_focal = ~np.isnan(f_mm)
print("photos with EXIF focal:", has_focal.sum(), "of", has_focal.size)
for shot in range(shots):
    rows = has_focal[:, shot]
    pinhole = f_mm[rows, shot] / magnification[rows, shot]
    truth = true_mm[rows, shot]
    print(f"  {dataset.distances_mm[shot]/10:4.0f} cm (f median {np.median(f_mm[rows, shot]):.0f} mm): pinhole {np.median((pinhole - truth) / truth)*100:+.1f}%  thin lens {np.median((thin_lens[rows, shot] - truth) / truth)*100:+.1f}%")
in_train = np.zeros(people, bool)
in_train[dataset.train] = True
train = has_focal & in_train[:, None]
focal_train = f_mm[train]
gap = (true_mm - thin_lens)[train]
weight = 1 / (true_mm[train] * distance.IRIS_SD_MM / distance.IRIS_MM) ** 2
design = np.column_stack([np.ones_like(focal_train), focal_train])
root = np.sqrt(weight)
coef, *_ = np.linalg.lstsq(design * root[:, None], gap * root, rcond=None)
chi2 = np.sum(weight * (gap - design @ coef) ** 2)
nu = gap.size - 2
print(f"offset h = a + b f (train, weighted): a = {coef[0]:.0f} mm, b = {coef[1]:.2f}; chi2/nu = {chi2/nu:.2f}")
test = has_focal & ~in_train[:, None]
relative_error = (thin_lens + coef[0] + coef[1] * f_mm - true_mm) / true_mm
iris_type_b = distance.IRIS_SD_MM / distance.IRIS_MM
print("test rel err median/sd % per distance:")
for shot in range(shots):
    errors = relative_error[test[:, shot], shot]
    print(f"  {dataset.distances_mm[shot]/10:4.0f} cm: median {np.median(errors)*100:+.1f} sd {np.std(errors)*100:.1f} (n={errors.size})")
print(f"Type B from iris only: {iris_type_b*100:.1f}%; coverage of +-2u on test: {np.mean(np.abs(relative_error[test]) <= 2*iris_type_b)*100:.0f}%")