import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, landmarks

data = cmdp.load()
detector = landmarks.landmarker()
persons, distances = data.paths.shape
points = np.full((persons, distances, 478, 2), np.nan)
for i in range(persons):
    for j in range(distances):
        found = landmarks.detect(detector, data.paths[i, j])
        if found is not None:
            points[i, j] = found
    print(i, flush=True)
missing = np.isnan(points[..., 0, 0]).sum()
np.savez_compressed(cmdp.ROOT / "landmarks.npz", points=points)
print("missing", missing)
