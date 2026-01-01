import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stepback import cmdp, distance, model

params = json.loads((ROOT / "web" / "params.json").read_text())
fm = model.FaceModel(np.array(params["shape"]), np.array(params["depth"]), np.array(params["noise"]), np.array(params["spread"]))
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
scale = np.load(cmdp.ROOT / "scale.npz")
c = np.load(cmdp.ROOT / "calibration.npz")
lens = distance.Lens(*c["lens"][:2], c["lens_cov"], params["iris"]["pixelNoise"], params["iris"]["inflate"])
shape_cal = distance.ShapeCalibration(*params["shapeCalibration"])
left, right = distance.iris_pixels(points)
cases = []
for i, j in ((2, 0), (7, 3), (50, 6)):
    p = points[i, j]
    w, sigma, chi = model.estimate(fm, p)
    corrected = model.correct(fm, p, w, 0.3)
    w1, u1 = distance.shape_inverse_distance(shape_cal, w, sigma)
    z2, uz2 = distance.scale_distance(lens, scale["f_mm"][i, j], scale["f_px"][i, j], left[i, j], right[i, j])
    wc, uc, c2 = distance.combine(w1, u1, 1000.0 / z2, 1000.0 * uz2 / z2 ** 2)
    cases.append({"points": p.ravel().tolist(), "w": w, "sigma": sigma, "chi2nu": chi, "corrected": corrected.ravel().tolist(),
                  "focal": {"mm": float(scale["f_mm"][i, j]), "px": float(scale["f_px"][i, j])}, "combined": [wc, uc, c2]})
lens_json = {"a": lens.a_mm, "b": lens.b, "cov": lens.cov.tolist()}
(ROOT / "tests" / "fixture.json").write_text(json.dumps({"lens": lens_json, "cases": cases}))
print("cases", len(cases))
