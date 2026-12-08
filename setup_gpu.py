from pathlib import Path
from urllib.request import urlretrieve
for name in ("palm_detection_mediapipe","handpose_estimation_mediapipe"):
    filename=name+"_2023feb.onnx"
    path=Path("models")/filename
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        temp=path.with_suffix(".tmp")
        urlretrieve(f"https://huggingface.co/opencv/{name}/resolve/main/{filename}",temp)
        if temp.stat().st_size<10000:
            raise RuntimeError("Incomplete model")
        temp.replace(path)
