import numpy as np

from common import FAR, inverse_distances, landmarks, mismatch, share_removed
from stepback import cmdp, model

NEAR_SHOTS = (0, 1, 2)
NEXT_TO_FAR = 5

dataset = cmdp.load()
points = landmarks()
inverse = inverse_distances(dataset)
face = model.train(points[dataset.train], inverse)
shots = len(inverse)
print("depth mm p1/p50/p99", np.round(1000 * np.percentile(face.depth, [1, 50, 99]), 1))

estimates = np.array([[model.estimate(face, points[person, shot]) for shot in range(shots)] for person in dataset.test])
for shot in range(shots):
    found = estimates[:, shot, 0]
    print(f"{dataset.distances_mm[shot] / 10:5.0f} cm: w true {inverse[shot]:.2f} est median {np.median(found):.2f}, err sd {np.std(found - inverse[shot]):.3f}, fit sigma {np.median(estimates[:, shot, 1]):.3f}, chi2/nu {np.median(estimates[:, shot, 2]):.2f}")
floor = np.median([mismatch(points[i, NEXT_TO_FAR], points[i, FAR]) for i in dataset.test])
print(f"floor 366 vs 488: {floor * 100:.2f}%")
for near_shot in NEAR_SHOTS:
    before, after, oracle = [], [], []
    for row, person in enumerate(dataset.test):
        near, far = points[person, near_shot], points[person, FAR]
        tilt = face.fit(far, inverse[FAR]).tilt
        before.append(mismatch(near, far))
        after.append(mismatch(model.correct(face, near, estimates[row, near_shot, 0], inverse[FAR], tilt), far))
        oracle.append(mismatch(model.correct(face, near, inverse[near_shot], inverse[FAR], tilt), far))
    before_median, after_median, oracle_median = np.median(before), np.median(after), np.median(oracle)
    print(f"{dataset.distances_mm[near_shot] / 10:4.0f} cm -> 488: before {before_median * 100:.2f}% after {after_median * 100:.2f}% oracle {oracle_median * 100:.2f}%  removed {100 * share_removed(before_median, after_median, floor):.0f}% (oracle {100 * share_removed(before_median, oracle_median, floor):.0f}%)")