from pathlib import Path
from urllib.request import urlretrieve
import zipfile

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

def valid(path):
    return path.is_file() and path.stat().st_size > 100000 and zipfile.is_zipfile(path)

for name, url in (
    ("hand_landmarker.task", "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"),
    ("pose_landmarker_lite.task", "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
):
    path = MODELS / name
    if valid(path):
        print(f"OK: {path.name}")
        continue
    temp = path.with_suffix(".tmp")
    print(f"Downloading {name} ...", flush=True)
    try:
        urlretrieve(url, temp)
        if not valid(temp):
            raise RuntimeError(f"Invalid model archive: {name}")
        temp.replace(path)
        print(f"Saved: {path}", flush=True)
    finally:
        temp.unlink(missing_ok=True)
