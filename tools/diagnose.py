import numpy as np
from mediapipe.tasks.python.vision import FaceLandmarksConnections

from common import FAR, LANDMARK_COUNT, inverse_distances, landmarks, mismatch, share_removed
from stepback import cmdp, model

NEAR = 0
NEXT_TO_FAR = 5

dataset = cmdp.load()
points = landmarks()
inverse = inverse_distances(dataset)
face = model.train(points[dataset.train], inverse)
oval_edges = FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL
oval = sorted({edge.start for edge in oval_edges} | {edge.end for edge in oval_edges})
inner = np.setdiff1d(np.arange(LANDMARK_COUNT), oval)
print("oval points", len(oval))
for name, index in (("all", np.arange(LANDMARK_COUNT)), ("inner", inner), ("oval", np.array(oval))):
    floor = np.median([mismatch(points[i, NEXT_TO_FAR], points[i, FAR], index) for i in dataset.test])
    before = np.median([mismatch(points[i, NEAR], points[i, FAR], index) for i in dataset.test])
    oracle = np.median([mismatch(model.correct(face, points[i, NEAR], inverse[NEAR], inverse[FAR]), points[i, FAR], index) for i in dataset.test])
    print(f"{name}: floor {floor*100:.2f} before {before*100:.2f} oracle {oracle*100:.2f} removed {100*share_removed(before, oracle, floor):.0f}%")
print("depth oval median mm", np.median(face.depth[oval]) * 1000, "inner", np.median(face.depth[inner]) * 1000)
print("spread oval/inner", np.median(face.spread[oval]) / np.median(face.spread[inner]))