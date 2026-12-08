"""ONNX models from OpenCV Zoo; normalized coordinates compatible in shape with MediaPipe.
Experimental: validate handedness and re-record reference cycles before use.
"""
from types import SimpleNamespace as NS
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp

def anchors():
    return np.array([((x+.5)/n,(y+.5)/n) for n,k in ((24,2),(12,6))
                     for y in range(n) for x in range(n) for _ in range(k)],np.float32)

class DirectMLHands:
    def __init__(self,num_hands):
        import onnxruntime as ort
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML provider unavailable")
        self.sessions=[]
        for filename in ("palm_detection_mediapipe_2023feb.onnx","handpose_estimation_mediapipe_2023feb.onnx"):
            opts=ort.SessionOptions()
            opts.enable_mem_pattern=False
            opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
            session=ort.InferenceSession(str(Path("models")/filename),sess_options=opts,providers=["DmlExecutionProvider","CPUExecutionProvider"])
            if session.get_providers()[0]!="DmlExecutionProvider":
                raise RuntimeError("DirectML session unavailable")
            self.sessions.append(session)
        self.num_hands=num_hands
        self.anchors=anchors()
        self.backend="DirectML (CPU fallback possible)"

    def close(self):
        self.sessions.clear()

    def run(self,index,rgb):
        s=self.sessions[index]
        return s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(rgb[None].astype(np.float32)/255)})

    def detect_for_video(self,image,ts):
        rgb=image.numpy_view()
        h,w=rgb.shape[:2]
        ratio=192/max(h,w)
        rw,rh=max(1,round(w*ratio)),max(1,round(h*ratio))
        left,top=(192-rw)//2,(192-rh)//2
        padded=np.zeros((192,192,3),np.uint8)
        padded[top:top+rh,left:left+rw]=cv2.resize(rgb,(rw,rh))
        outputs=self.run(0,padded)
        raw=next(a.reshape(-1,18) for a in outputs if a.shape[-1]==18)
        logits=next(a.reshape(-1) for a in outputs if a.shape[-1]==1)
        if len(raw)!=len(self.anchors) or len(logits)!=len(raw):
            raise RuntimeError("Unexpected palm model shape")
        scores=1/(1+np.exp(-np.clip(logits,-60,60)))
        centers=(raw[:,:2]+self.anchors*192-[left,top])/ratio
        sizes=raw[:,2:4]/ratio
        xy=centers-sizes/2
        boxes=np.c_[xy,sizes]
        valid=np.where((scores>=.6)&(sizes[:,0]>0)&(sizes[:,1]>0))[0]
        hands=[]; labels=[]
        if len(valid):
            keep=cv2.dnn.NMSBoxes(boxes[valid].tolist(),scores[valid].tolist(),.6,.3)
            for j in np.asarray(keep).reshape(-1)[:self.num_hands]:
                i=valid[int(j)]
                pts=(raw[i,4:].reshape(7,2)+self.anchors[i]*192-[left,top])/ratio
                direction=pts[2]-pts[0]
                if np.linalg.norm(direction)<1:
                    continue
                angle=90+np.degrees(np.arctan2(direction[1],direction[0]))
                rot=cv2.getRotationMatrix2D(tuple(centers[i]),float(angle),1)
                p=pts@rot[:,:2].T+rot[:,2]
                lo,hi=p.min(axis=0),p.max(axis=0)
                size=max(hi-lo)*3
                if size<4: continue
                center=(lo+hi)/2
                center[1]-=.4*(hi[1]-lo[1])
                affine=rot*(224/size)
                affine[:,2]+=112-center*(224/size)
                crop=cv2.warpAffine(rgb,affine,(224,224))
                out=self.run(1,crop)
                if len(out)!=4 or [a.size for a in out]!=[63,1,1,63]:
                    raise RuntimeError("Unexpected hand model outputs")
                landmarks,confidence,side,_=out
                confidence=float(confidence.item()); side=float(side.item())
                if confidence<.8 or max(side,1-side)<.6: continue
                p=landmarks.reshape(21,3)
                inv=cv2.invertAffineTransform(affine)
                xy=p[:,:2]@inv[:,:2].T+inv[:,2]
                if not np.isfinite(xy).all(): continue
                hands.append([NS(x=float(x/w),y=float(y/h)) for x,y in xy])
                labels.append([NS(category_name="Right" if side>=.5 else "Left",score=max(side,1-side))])
        return NS(hand_landmarks=hands,handedness=labels)

def create_detector(mode,num_hands):
    if mode in ("auto","dml"):
        try:
            return DirectMLHands(num_hands)
        except Exception:
            if mode=="dml": raise
    return mp.tasks.vision.HandLandmarker.create_from_options(
        mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path="models/hand_landmarker.task"),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=num_hands))
