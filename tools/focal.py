import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import camera, cmdp

data = cmdp.load()
P, D = data.paths.shape
f_mm = np.full((P, D), np.nan)
f_px = np.full((P, D), np.nan)
for i in range(P):
    for j in range(D):
        a, b = camera.focal(data.paths[i, j])
        if a is not None:
            f_mm[i, j], f_px[i, j] = a, b
np.savez(cmdp.ROOT / "scale.npz", f_mm=f_mm, f_px=f_px)
print("with focal:", np.sum(~np.isnan(f_mm)))
