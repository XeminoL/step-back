# Step Back

Moves the camera back on a close-up selfie, after the fact, using the lens law.

![dots](docs/dots.gif)

## Run

Double-click `run.cmd`, or serve the `web` folder.

## How

![how](docs/how.svg)

## Results

On 14 people from the Caltech Multi-Distance Portraits set, unseen in training.

| | |
|---|---|
| Distance error, photos with EXIF | 1 to 2% |
| 95% range holds the true distance, 61 to 122 cm | 93% |
| Perspective change removed, 61 cm to 488 cm | 66% |
| Camera mode | 26 fps |

Limit: a third of the change stays even at the true distance; the dataset has one photo per distance, so the cause can't be pinned down.

## Build

```
pip install -r requirements.txt
python tools/download.py
python tools/extract.py
python tools/focal.py
python tools/uncertainty.py
python tools/export.py
```

Data: Caltech Multi-Distance Portraits (BSD). Face points: MediaPipe (Apache 2.0).