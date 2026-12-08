from pathlib import Path
from urllib.request import urlretrieve
for name,version in (("palm_detection_mediapipe","2023feb"),("handpose_estimation_mediapipe","2023feb"),("person_detection_mediapipe","2023mar"),("pose_estimation_mediapipe","2023mar")):
    filename=name+"_"+version+".onnx"
    path=Path("models")/filename
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        temp=path.with_suffix(".tmp")
        urlretrieve(f"https://huggingface.co/opencv/{name}/resolve/main/{filename}",temp)
        if temp.stat().st_size<10000:
            raise RuntimeError("Incomplete model")
        temp.replace(path)
