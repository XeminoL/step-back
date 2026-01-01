import json
import sys
from pathlib import Path

import numpy as np
from mediapipe.tasks.python.vision import FaceLandmarksConnections as C

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, model

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
cal = np.load(cmdp.ROOT / "calibration.npz")
fm = model.train(points[data.train], 1000.0 / data.distances_mm)
oval = [(c.start, c.end) for c in C.FACE_LANDMARKS_FACE_OVAL]
loop = [oval[0][0]]
nxt = {a: b for a, b in oval}
while nxt[loop[-1]] != loop[0]:
    loop.append(nxt[loop[-1]])
triangles = set()
edges = [(c.start, c.end) for c in C.FACE_LANDMARKS_TESSELATION]
adj = {}
for a, b in edges:
    adj.setdefault(a, set()).add(b)
    adj.setdefault(b, set()).add(a)
for a, b in edges:
    for c in adj[a] & adj[b]:
        triangles.add(tuple(sorted((a, b, c))))
params = {
    "shape": np.round(fm.shape, 6).tolist(),
    "depth": np.round(fm.depth, 6).tolist(),
    "noise": np.round(fm.noise, 7).tolist(),
    "spread": np.round(fm.spread, 7).tolist(),
    "shapeCalibration": [round(float(x), 6) for x in cal["shape"]],
    "iris": {"mm": 11.7, "sdMm": 0.46, "pixelNoise": round(float(cal["lens"][2]), 6), "inflate": round(float(cal["lens"][3]), 6)},
    "oval": loop,
    "triangles": sorted(triangles),
}
out = Path(__file__).resolve().parent.parent / "web" / "params.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(params, separators=(",", ":")))
print("oval", len(loop), "triangles", len(triangles), "bytes", out.stat().st_size)
