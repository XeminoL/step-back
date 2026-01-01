import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stepback import cmdp

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
scale = np.load(cmdp.ROOT / "scale.npz")
cases = []
for i in data.test:
    for j in range(points.shape[1]):
        width, height = Image.open(data.paths[i, j]).size
        f_mm, f_px = scale["f_mm"][i, j], scale["f_px"][i, j]
        focal = {"mm": float(f_mm), "px": float(f_px)} if np.isfinite(f_mm) else None
        cases.append({"points": points[i, j].ravel().tolist(), "width": width, "height": height, "focal": focal, "trueMm": float(data.distances_mm[j])})
c = np.load(cmdp.ROOT / "calibration.npz")
lens = {"a": float(c["lens"][0]), "b": float(c["lens"][1]), "cov": c["lens_cov"].tolist()}
(cmdp.ROOT / "web_cases.json").write_text(json.dumps({"lens": lens, "cases": cases}))
print(len(cases))
