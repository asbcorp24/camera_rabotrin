import cv2
import numpy as np
import mediapipe as mp
from hand_backend import create_detector
from pose_backend import DirectMLPose

ARM_IDS=(11,13,15,12,14,16)
LINKS=((0,1),(1,2),(3,4),(4,5),(0,3))

def elbow_angle(a,b,c,w,h):
    u=(a-b)*[w,h]
    v=(c-b)*[w,h]
    norm=np.linalg.norm(u)*np.linalg.norm(v)
    if norm<1e-6:
        return None
    return float(np.arccos(np.clip(np.dot(u,v)/norm,-1,1))/np.pi)

class MotionTracker:
    def __init__(self, mode, backend):
        self.mode=mode
        self.hands=None
        self.pose=None
        try:
            if mode!="arms":
                self.hands=create_detector(backend,4)
            if mode!="hands":
                if backend in ("dml","auto") and (self.hands is None or hasattr(self.hands,"backend")):
                    try:
                        self.pose=DirectMLPose()
                    except Exception:
                        if backend=="dml": raise
                        if self.hands is not None:
                            self.hands.close()
                            self.hands=create_detector("cpu",4)
                if self.pose is None:
                    self.pose=mp.tasks.vision.PoseLandmarker.create_from_options(
                    mp.tasks.vision.PoseLandmarkerOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path="models/pose_landmarker_lite.task"),
                        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=2))
        except Exception:
            self.close()
            raise

    def close(self):
        for detector in (self.hands,self.pose):
            if detector is not None:
                detector.close()
        self.hands=self.pose=None

    def process(self,bgr,ts,mask=None):
        h,w=bgr.shape[:2]
        img=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        dots=[]; lines=[]; arm=None; hand=None
        def inside(p):
            if not np.isfinite(p).all() or not (0<=p[0]<1 and 0<=p[1]<1):
                return False
            return mask is None or bool(mask[int(p[1]*h),int(p[0]*w)])
        def pixel(p):
            return (int(p[0]*w),int(p[1]*h))
        if self.pose:
            result=self.pose.detect_for_video(img,ts)
            if len(result.pose_landmarks)==1:
                landmarks=result.pose_landmarks[0]
                p=np.array([(landmarks[i].x,landmarks[i].y) for i in ARM_IDS])
                if all(landmarks[i].visibility>=.6 and landmarks[i].presence>=.6 for i in ARM_IDS) and all(inside(q) for q in p):
                    angles=[elbow_angle(*p[:3],w,h),elbow_angle(*p[3:],w,h)]
                    if all(a is not None for a in angles):
                        arm=p.flatten().tolist()+angles
                        dots.extend(map(pixel,p))
                        lines.extend((pixel(p[a]),pixel(p[b])) for a,b in LINKS)
        if self.hands:
            result=self.hands.detect_for_video(img,ts)
            candidates={}
            if len(result.hand_landmarks)==2:
                for landmarks,labels in zip(result.hand_landmarks,result.handedness):
                    if not labels or labels[0].score<.6:
                        continue
                    p=np.array([(q.x,q.y) for q in landmarks])
                    if p.shape!=(21,2) or not all(inside(q) for q in p):
                        continue
                    candidates[labels[0].category_name]=p
                    dots.extend(map(pixel,p))
                if set(candidates)=={"Left","Right"}:
                    left,right=candidates["Left"],candidates["Right"]
                    if self.mode=="combined":
                        if arm is not None:
                            wrists=np.array([arm[4:6],arm[10:12]])
                            # Match wrists geometrically, rejecting distant or ambiguous assignments.
                            a=np.array([left[0],right[0]])
                            scale=np.array([w,h])/max(w,h)
                            direct=np.linalg.norm((a-wrists)*scale,axis=1)
                            swapped=np.linalg.norm((a[::-1]-wrists)*scale,axis=1)
                            if swapped.sum()<direct.sum():
                                left,right=right,left
                                direct,swapped=swapped,direct
                            if direct.max()<=.08 and swapped.sum()-direct.sum()>=.02:
                                hand=np.concatenate((left.ravel(),right.ravel())).tolist()
                    else:
                        hand=np.concatenate((left.ravel(),right.ravel())).tolist()
        points=arm if self.mode=="arms" else hand if self.mode=="hands" else arm+hand if arm is not None and hand is not None else None
        return points,dots,lines
