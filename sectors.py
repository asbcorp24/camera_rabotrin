import uuid
import json
import cv2
import numpy as np
import mediapipe as mp
from arm_tracking import MotionTracker

class Sector:
    def __init__(self, config):
        self.config = config
        self.backend_mode = 'cpu'
        self.tracking_mode = 'hands'
        self.lines = []
        self.detector = None
        self.last_ts = -1
        self.state = "Готов"
        self.auto = None

    def close(self):
        if self.detector:
            self.detector.close()
            self.detector = None
        self.auto = None
        self.last_ts = -1

    def process(self, frame, ts):
        h,w = frame.shape[:2]
        polygon = np.rint(np.asarray(self.config["polygon"])*[w-1,h-1]).astype(np.int32)
        x,y,bw,bh = cv2.boundingRect(polygon)
        if min(bw,bh)<16:
            return None, polygon, []
        crop = frame[y:y+bh,x:x+bw].copy()
        mask = np.zeros((bh,bw),np.uint8)
        cv2.fillPoly(mask,[polygon-[x,y]],255)
        crop = cv2.bitwise_and(crop,crop,mask=mask)
        if self.detector is None:
            self.detector = MotionTracker(self.tracking_mode,self.backend_mode)
        self.last_ts = max(self.last_ts+1,ts)
        points,dots,lines=self.detector.process(crop,self.last_ts,mask)
        self.lines=[((x+a,y+b),(x+c,y+d)) for (a,b),(c,d) in lines]
        return points,polygon,[(x+a,y+b) for a,b in dots]

def draw_polygon(frame, existing):
    h,w=frame.shape[:2]
    scale=min(1,1200/w,800/h)
    view=cv2.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale))))
    vh,vw=view.shape[:2]
    pts=[]
    title="Sector: click vertices, Enter save, Backspace undo, Esc cancel"
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            pts.append((x,y))
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title,click)
    try:
        while True:
            img=view.copy()
            for sector in existing:
                p=np.rint(np.array(sector["polygon"])*[vw-1,vh-1]).astype(np.int32)
                cv2.polylines(img,[p],True,(0,180,255),2)
            if pts:
                cv2.polylines(img,[np.array(pts,np.int32)],len(pts)>2,(0,255,0),2)
                for p in pts:
                    cv2.circle(img,p,4,(0,255,0),-1)
            cv2.imshow(title,img)
            key=cv2.waitKey(30)&255
            if key==27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                return None
            if key in (8,127) and pts:
                pts.pop()
            if key in (10,13) and len(pts)>=3:
                polygon=np.array(pts,np.int32)
                if abs(cv2.contourArea(polygon))<100:
                    continue
                mask=np.zeros((vh,vw),np.uint8)
                cv2.fillPoly(mask,[polygon],1)
                overlap=False
                for sector in existing:
                    other=np.zeros_like(mask)
                    cv2.fillPoly(other,[np.rint(np.array(sector["polygon"])*[vw-1,vh-1]).astype(np.int32)],1)
                    if np.any(mask & other):
                        overlap=True
                        break
                if overlap:
                    return None
                return [[x/max(1,vw-1),y/max(1,vh-1)] for x,y in pts]
    finally:
        try: cv2.destroyWindow(title)
        except cv2.error: pass
