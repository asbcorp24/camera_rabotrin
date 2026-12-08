from pathlib import Path
from urllib.request import urlretrieve
p = Path("models/hand_landmarker.task")
p.parent.mkdir(exist_ok=True)
if not p.exists():
    tmp = p.with_suffix(".tmp")
    urlretrieve("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", tmp)
    tmp.replace(p)

p = Path("models/pose_landmarker_lite.task")
if not p.exists():
    tmp = p.with_suffix(".tmp")
    urlretrieve("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task", tmp)
    tmp.replace(p)
