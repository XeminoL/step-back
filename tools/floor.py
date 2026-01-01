import numpy as np

from common import fit_residual, inverse_distances, landmarks, own_shape
from stepback import cmdp, model

dataset = cmdp.load()
points = landmarks()
inverse = inverse_distances(dataset)
face = model.train(points[dataset.train], inverse)
shots = len(inverse)
residual = np.zeros((len(dataset.test), shots))
for row, person in enumerate(dataset.test):
    fits = [face.fit(points[person, shot], inverse[shot]) for shot in range(shots)]
    own = own_shape(face, fits, inverse)
    for shot, fit in enumerate(fits):
        residual[row, shot] = fit_residual(face, fit, own, inverse[shot])
print("in-sample residual per photo (% face width), median over test people:")
for shot in range(shots):
    print(f"  {dataset.distances_mm[shot]/10:4.0f} cm: {np.median(residual[:, shot])*100:.2f}")