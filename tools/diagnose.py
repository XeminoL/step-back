import sys
from pathlib import Path

import numpy as np
from mediapipe.tasks.python.vision import FaceLandmarksConnections as C

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, model

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
w = 1000.0 / data.distances_mm
fm = model.train(points[data.train], w)
oval = sorted({c.start for c in C.FACE_LANDMARKS_FACE_OVAL} | {c.end for c in C.FACE_LANDMARKS_FACE_OVAL})
inner = np.setdiff1d(np.arange(478), oval)
print("oval points", len(oval))
def rms(a, b, idx):
    s, r, o = model.similarity(a[idx], b[idx], np.ones(len(idx)))
    return np.sqrt(np.mean(np.sum((s * a[idx] @ r.T + o - b[idx]) ** 2, axis=1))) / np.ptp(b[:, 0])
for name, idx in (("all", np.arange(478)), ("inner", inner), ("oval", np.array(oval))):
    floor = np.median([rms(points[i, 5], points[i, 6], idx) for i in data.test])
    b = np.median([rms(points[i, 0], points[i, 6], idx) for i in data.test])
    o = np.median([rms(model.correct(fm, points[i, 0], w[0], w[6]), points[i, 6], idx) for i in data.test])
    ex = lambda x: np.sqrt(max(x * x - floor * floor, 0))
    print(f"{name}: floor {floor*100:.2f} before {b*100:.2f} oracle {o*100:.2f} removed {100*(1-ex(o)/ex(b)):.0f}%")
print("depth oval median mm", np.median(fm.depth[oval]) * 1000, "inner", np.median(fm.depth[inner]) * 1000)
print("spread oval/inner", np.median(fm.spread[oval]) / np.median(fm.spread[inner]))
