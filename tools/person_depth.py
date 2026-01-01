import numpy as np

from common import FAR, inverse_distances, landmarks, mismatch, share_removed
from stepback import cmdp, model

NEAR = 0
NEXT_TO_FAR = 5
OWN_SHOTS = slice(1, 6)
DEPTH_THRESHOLD = 0.02

dataset = cmdp.load()
points = landmarks()
inverse = inverse_distances(dataset)
face = model.train(points[dataset.train], inverse)


def moved_back(model_used, person):
    near, far = points[person, NEAR], points[person, FAR]
    return model.correct(model_used, near, inverse[NEAR], inverse[FAR], model_used.fit(far, inverse[FAR]).tilt)


floor = np.median([mismatch(points[i, NEXT_TO_FAR], points[i, FAR]) for i in dataset.test])
population, own, depth_ratio = [], [], []
deep = np.abs(face.depth) > DEPTH_THRESHOLD
for person in dataset.test:
    trained = model.train(points[person:person + 1, OWN_SHOTS], inverse[OWN_SHOTS], iterations=6)
    personal = model.FaceModel(shape=face.shape, depth=trained.depth, noise=face.noise, spread=face.spread)
    far = points[person, FAR]
    population.append(mismatch(moved_back(face, person), far))
    own.append(mismatch(moved_back(personal, person), far))
    depth_ratio.append(np.median(personal.depth[deep] / face.depth[deep]))
before = np.median([mismatch(points[i, NEAR], points[i, FAR]) for i in dataset.test])
population_median, own_median = np.median(population), np.median(own)
print(f"before {before*100:.2f}  population depth {population_median*100:.2f} removed {100*share_removed(before, population_median, floor):.0f}%  own depth (from 91-366 cm photos) {own_median*100:.2f} removed {100*share_removed(before, own_median, floor):.0f}%")
print("own/pop depth ratio per person:", np.round(depth_ratio, 2))