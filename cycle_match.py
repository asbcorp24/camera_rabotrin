from collections import deque
import numpy as np
from matcher import compare

class CycleMatcher:
    def __init__(self, templates):
        # name, seconds, points, tolerance, stage boundaries
        self.templates = [(n,t,np.asarray(p,float),tol,stages) for n,t,p,tol,stages in templates
                          if t>=.5 and len(p)>=10 and np.max(np.ptp(np.asarray(p),axis=0))>=.03]
        self.buffer = deque(maxlen=2400)
        self.last_check = -1e9
        self.last_times = []
        self.max_duration = max((t*1.5 for _,t,_,_,_ in self.templates),default=1)

    def feed(self, timestamp, points):
        if points is None:
            self.buffer.clear()
            return None
        self.buffer.append((timestamp,points))
        while self.buffer and timestamp-self.buffer[0][0]>self.max_duration+.5:
            self.buffer.popleft()
        if timestamp-self.last_check<.35:
            return None
        self.last_check=timestamp
        data=list(self.buffer)
        best=None
        for name,t,ref,tol,stages in self.templates:
            for factor in (.7,1.,1.4):
                duration=t*factor
                if timestamp-data[0][0]<duration-.2:
                    continue
                segment=[(ts,p) for ts,p in data if ts>=timestamp-duration]
                if len(segment)<10:
                    continue
                sample=np.asarray([p for _,p in segment])
                if np.max(np.ptp(sample,axis=0))<.03:
                    continue
                if np.sqrt(np.mean((sample[-1]-ref[-1])**2))>tol*1.5:
                    continue
                # Limit expensive DTW search to 40 points per sequence.
                a=ref[np.linspace(0,len(ref)-1,min(40,len(ref))).astype(int)]
                b=sample[np.linspace(0,len(sample)-1,min(40,len(sample))).astype(int)]
                distance=compare(a,b)
                if distance<=tol and (best is None or distance<best[0]):
                    best=(distance,name,timestamp-segment[0][0],ref,sample,stages)
                    best_segment=segment
        if best is not None:
            self.last_times = [ts for ts,p in best_segment]
            self.buffer.clear()
        return best
