import cv2
import numpy as np

class Rectifier:
    def __init__(self):
        self.key = None
        self.maps = None

    def apply(self, frame, fov=100, cx=.5, cy=.5):
        h,w = frame.shape[:2]
        key = (w,h,fov,cx,cy)
        if key != self.key:
            y,x = np.indices((h,w), dtype=np.float32)
            focal = min(w,h)/2 / np.tan(np.deg2rad(fov)/2)
            x = (x-(w-1)/2)/focal
            y = (y-(h-1)/2)/focal
            r = np.hypot(x,y)
            theta = np.arctan(r)
            scale = np.divide(theta,r,out=np.ones_like(r),where=r>1e-7)
            radius = min(w,h)/2
            self.maps = ((cx*w+x*scale*radius/(np.pi/2)).astype(np.float32),
                         (cy*h+y*scale*radius/(np.pi/2)).astype(np.float32))
            self.key = key
        return cv2.remap(frame,*self.maps,cv2.INTER_LINEAR)
