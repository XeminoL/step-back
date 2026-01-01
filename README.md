# Step Back

Undo the big-nose look of a close-up selfie, using the lens law instead of a beauty filter.

![dots](docs/dots.gif)

A phone held at arm's length is about 40 cm from your face. Your nose is a few centimetres closer to the lens than your ears, so it comes out bigger. Step Back finds how far away the camera was, with an error bar, then redraws the photo as if it had been taken from further back. Nothing is invented: every pixel is moved by the magnification ratio of its own depth.

## Run it

Double-click `run.cmd` (Windows). It opens the app in your browser. Pick a photo or turn on the camera, then slide "Show it as if taken from". Photos never leave your computer.

On any other system, serve the `web` folder with any static server, for example `python -m http.server -d web`.

## How it works

![how](docs/how.svg)

Two independent measurements of the distance Z:

- Face shape. A point at depth δ behind the face plane lands at x = (X + δτ) / (1 + δ/Z). The depths δ of 478 face points were learned from 37 people photographed at 7 known distances. The best Z is the one with the lowest χ².
- Iris size. The iris is 11.7 ± 0.46 mm across in almost everyone. With the focal length from the photo's EXIF, the thin lens equation gives the distance.

They are averaged by their uncertainties, checked against each other with χ², and the 95% range comes from Monte Carlo. Then each point is scaled by (1 + δ/Z) / (1 + δ/Z′) and the image is warped on a triangle mesh. Points hidden behind the cheek stay hidden.

## How well it works

Tested on 14 people from the Caltech Multi-Distance Portraits set who were not used for learning.

| | |
|---|---|
| Distance error, photos with EXIF | 1 to 2% (median) |
| 95% range contains the true distance, 61 to 122 cm | 93% (39 of 42 photos) |
| Perspective change removed, 61 cm photo shown as 488 cm | 66% |
| Same, 91 cm photo | 59% |
| Camera mode, laptop GPU | 26 frames per second |

## Limits

- Even when the true distance is given, about a third of the perspective change is left at 61 cm. The face outline, lens distortion, head turn, the person's own face depth and the landmark detector were each tested and ruled out. Telling model error apart from small changes between shots needs several photos from the same distance, and the dataset has one.
- Face shape alone barely tells the distance (its 95% range is several times the distance itself): faces differ more between people than perspective changes them. The distance really comes from the iris.
- Without EXIF (camera mode, most screenshots) the lens is assumed to be a typical phone or laptop one, 28 ± 4 mm equivalent.

## Rebuild the model

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python tools\download.py
.venv\Scripts\python tools\extract.py
.venv\Scripts\python tools\focal.py
.venv\Scripts\python tools\uncertainty.py
.venv\Scripts\python tools\export.py
.venv\Scripts\python tests\make_fixture.py
node tests\cross.mjs
```

`tests/cross.mjs` checks that the browser code and the Python code give the same numbers (to 1e-9). `tools/correction.py` and `tools/web_check.mjs` print the table above.

## Credits

Caltech Multi-Distance Portraits (Burgos-Artizzu, Ronchi and Perona, ECCV 2014), BSD licence. MediaPipe Face Landmarker, Apache 2.0.