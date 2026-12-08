from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import cv2

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-60,60)))

def anchors():
    return np.array([((x+.5)/n,(y+.5)/n) for n,k in ((28,2),(14,2),(7,6))
                     for y in range(n) for x in range(n) for _ in range(k)],np.float32)

class DirectMLPose:
    backend="DirectML"
    def __init__(self):
        import onnxruntime as ort
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML unavailable")
        self.sessions=[]
        for filename in ("person_detection_mediapipe_2023mar.onnx","pose_estimation_mediapipe_2023mar.onnx"):
            opts=ort.SessionOptions()
            opts.enable_mem_pattern=False
            opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
            s=ort.InferenceSession(str(Path("models")/filename),sess_options=opts,providers=["DmlExecutionProvider","CPUExecutionProvider"])
            if s.get_providers()[0]!="DmlExecutionProvider":
                raise RuntimeError("DirectML session unavailable")
            self.sessions.append(s)
        self.anchors=anchors()

    def close(self):
        self.sessions.clear()

    def run(self,i,blob):
        s=self.sessions[i]
        return s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(blob,np.float32)})

    def detect_for_video(self,image,ts):
        rgb=image.numpy_view()
        h,w=rgb.shape[:2]
        ratio=224/max(h,w)
        rw,rh=max(1,round(w*ratio)),max(1,round(h*ratio))
        left,top=(224-rw)//2,(224-rh)//2
        padded=np.zeros((224,224,3),np.float32)
        padded[top:top+rh,left:left+rw]=cv2.resize(rgb,(rw,rh)).astype(np.float32)/127.5-1
        out=self.run(0,padded.transpose(2,0,1)[None])
        raw=next(a.reshape(-1,12) for a in out if a.shape[-1]==12)
        logits=next(a.reshape(-1) for a in out if a.shape[-1]==1)
        if len(raw)!=len(self.anchors) or len(logits)!=len(raw):
            raise RuntimeError("Unexpected person detector outputs")
        scores=sigmoid(logits)
        centers=(raw[:,:2]+self.anchors*224-[left,top])/ratio
        sizes=raw[:,2:4]/ratio
        valid=np.where((scores>=.6)&(sizes[:,0]>0)&(sizes[:,1]>0))[0]
        if not len(valid):
            return NS(pose_landmarks=[])
        boxes=np.c_[centers-sizes/2,sizes]
        keep=np.asarray(cv2.dnn.NMSBoxes(boxes[valid].tolist(),scores[valid].tolist(),.6,.3)).reshape(-1)
        # Multiple detected people are ambiguous even if only one pose is visible.
        if len(keep)!=1:
            return NS(pose_landmarks=[])
        i=valid[int(keep[0])]
        pts=(raw[i,4:].reshape(4,2)+self.anchors[i]*224-[left,top])/ratio
        center=pts[0]
        direction=pts[1]-center
        radius=float(np.linalg.norm(direction))
        if not np.isfinite(radius) or radius<4:
            return NS(pose_landmarks=[])
        angle=90+np.degrees(np.arctan2(direction[1],direction[0]))
        affine=cv2.getRotationMatrix2D(tuple(center),float(angle),256/(2*radius))
        affine[:,2]+=128-center
        crop=cv2.warpAffine(rgb,affine,(256,256)).astype(np.float32)/255
        out=self.run(1,crop[None])
        landmarks=next(a.reshape(39,5) for a in out if a.size==195)
        conf=float(next(a.item() for a in out if a.size==1))
        if not np.isfinite(conf) or conf<.6:
            return NS(pose_landmarks=[])
        inv=cv2.invertAffineTransform(affine)
        xy=landmarks[:33,:2]@inv[:,:2].T+inv[:,2]
        scores=sigmoid(landmarks[:33,3:])
        if not np.isfinite(xy).all():
            return NS(pose_landmarks=[])
        return NS(pose_landmarks=[[NS(x=float(p[0]/w),y=float(p[1]/h),visibility=float(s[0]),presence=float(s[1])) for p,s in zip(xy,scores)]])
