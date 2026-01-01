import numpy as np
import scipy.io

from common import FAR, inverse_distances, mismatch, share_removed
from stepback import cmdp, model

MANUAL_POINTS = 55
NEAR = 0
NEXT_TO_FAR = 5

dataset = cmdp.load()
info = scipy.io.loadmat(cmdp.ROOT / "CMDP-ANNO" / "dinfo.mat", squeeze_me=True)
manual = info["fids_Manual_OR"]
points = np.stack([manual[:, :MANUAL_POINTS, :], manual[:, MANUAL_POINTS:, :]], axis=-1).transpose(0, 2, 1, 3)
inverse = inverse_distances(dataset)
face = model.train(points[dataset.train], inverse)


def moved_back(person, near_inverse):
    tilt = face.fit(points[person, FAR], inverse[FAR]).tilt
    return model.correct(face, points[person, NEAR], near_inverse, inverse[FAR], tilt)


floor = np.median([mismatch(points[i, NEXT_TO_FAR], points[i, FAR]) for i in dataset.test])
before = np.median([mismatch(points[i, NEAR], points[i, FAR]) for i in dataset.test])
oracle = np.median([mismatch(moved_back(i, inverse[NEAR]), points[i, FAR]) for i in dataset.test])
estimated = np.median([mismatch(moved_back(i, model.estimate(face, points[i, NEAR])[0]), points[i, FAR]) for i in dataset.test])
print(f"manual landmarks: floor {floor*100:.2f} before {before*100:.2f} oracle {oracle*100:.2f} ({100*share_removed(before, oracle, floor):.0f}%) estimated {estimated*100:.2f} ({100*share_removed(before, estimated, floor):.0f}%)")
print("depth mm", np.round(face.depth * 1000).astype(int))