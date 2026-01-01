import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
RECORD = "https://data.caltech.edu/api/records/n5vnm-mqr05/files/{}/content"
MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
data = ROOT / "data" / "cmdp"


def fetch(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", path.name, flush=True)
    urllib.request.urlretrieve(url, path)


def unpack(archive, rename):
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts = Path(item.filename).parts
            if item.is_dir() or not parts or parts[0] == "__MACOSX" or parts[-1] == ".DS_Store" or ".." in parts:
                continue
            target = data.joinpath(*rename(parts))
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(item))


fetch(MODEL, ROOT / "models" / "face_landmarker.task")
for name in ("CMDP-ANNO.zip", "CMDP_1.zip", "CMDP_2.zip"):
    fetch(RECORD.format(name), data / name)
unpack(data / "CMDP-ANNO.zip", lambda parts: parts)
for name in ("CMDP_1.zip", "CMDP_2.zip"):
    unpack(data / name, lambda parts: ("images",) + parts[1:])
print("ready", data)
