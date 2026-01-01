import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stepback import cmdp, model

PAPER, INK, RUST, MUTED = (244, 239, 230), (29, 27, 24), (181, 86, 43), (120, 112, 100)
FONT = "C:/Windows/Fonts/georgia.ttf"
OUT = Path(__file__).resolve().parent.parent / "docs"

data = cmdp.load()
points = np.load(cmdp.ROOT / "landmarks.npz")["points"]
w = 1000.0 / data.distances_mm
fm = model.train(points[data.train], w)
i = data.test[0]
near, far = points[i, 0], points[i, 6]
w_near = model.estimate(fm, near)[0]
tilt = fm.fit(far, w[6]).tilt

size, pad = 560, 70
center = far.mean(axis=0)
span = np.ptp(far, axis=0).max()
place = lambda p: (p - center) / span * (size - 2 * pad) * 0.92 + np.array([size / 2, size / 2 + 34])


def fit_to(p, ref):
    a, b, c = model.similarity(p, ref, np.ones(len(p)))
    return a * p @ b.T + c


title = ImageFont.truetype(FONT, 22)
small = ImageFont.truetype(FONT, 16)
ref = place(far)
frames = []
for cm in list(np.linspace(61, 488, 28)) + [488] * 10 + list(np.linspace(488, 61, 18)) + [61] * 8:
    moved = model.correct(fm, near, w_near, 1000.0 / (cm * 10), tilt) if cm > 61 else near
    aligned = fit_to(moved, far)
    gap = np.sqrt(np.mean(np.sum((aligned - far) ** 2, axis=1))) / np.ptp(far[:, 0]) * 100
    p = place(aligned)
    im = Image.new("RGB", (size, size + 40), PAPER)
    d = ImageDraw.Draw(im)
    for x, y in ref:
        d.ellipse((x - 3.2, y - 3.2, x + 3.2, y + 3.2), outline=RUST, width=1)
    for x, y in p:
        d.ellipse((x - 1.7, y - 1.7, x + 1.7, y + 1.7), fill=INK)
    d.text((pad - 30, 22), f"Taken from 61 cm, shown as if from {cm:.0f} cm", font=title, fill=INK)
    d.text((pad - 30, 54), f"mismatch with the real 488 cm photo: {gap:.2f}% of face width", font=small, fill=MUTED)
    d.ellipse((pad - 30, size + 2, pad - 22, size + 10), fill=INK)
    d.text((pad - 14, size - 4), "the 61 cm photo, moved back", font=small, fill=MUTED)
    d.ellipse((pad + 230, size + 1, pad + 240, size + 11), outline=RUST, width=1)
    d.text((pad + 248, size - 4), "a real photo taken from 488 cm", font=small, fill=MUTED)
    frames.append(im)
frames[0].save(OUT / "dots.gif", save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
print("dots.gif", (OUT / "dots.gif").stat().st_size)
