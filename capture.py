import threading
import time
import cv2

class LiveCapture:
    def __init__(self, source, hardware=True):
        self.source=source
        self.hardware=hardware
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.latest=None
        self.seq=0
        self.generation=0
        self.state="Подключение"
        self.decoder="Не определён"
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def run(self):
        while not self.stop.is_set():
            cap=None
            try:
                params=[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,5000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,5000]
                for mode in ([cv2.VIDEO_ACCELERATION_D3D11,cv2.VIDEO_ACCELERATION_NONE] if self.hardware and hasattr(cv2,"VIDEO_ACCELERATION_D3D11") else [cv2.VIDEO_ACCELERATION_NONE]):
                    if self.stop.is_set():
                        return
                    cap=cv2.VideoCapture(self.source,cv2.CAP_FFMPEG,params+[cv2.CAP_PROP_HW_ACCELERATION,mode])
                    if cap.isOpened():
                        break
                    cap.release()
                if cap is None or not cap.isOpened():
                    raise RuntimeError("Нет соединения")
                actual=cap.get(cv2.CAP_PROP_HW_ACCELERATION)
                with self.lock:
                    self.decoder="D3D11VA (по данным OpenCV)" if actual==getattr(cv2,"VIDEO_ACCELERATION_D3D11",-1) else "CPU / не подтверждено"
                    self.generation+=1
                while not self.stop.is_set():
                    ok,frame=cap.read()
                    if not ok:
                        break
                    with self.lock:
                        self.latest=frame
                        self.seq+=1
                        self.state="Подключено"
            except Exception:
                pass
            finally:
                if cap is not None:
                    cap.release()
                with self.lock:
                    self.latest=None
                    self.state="Переподключение"
            self.stop.wait(2)

    def snapshot(self):
        with self.lock:
            return self.seq,self.generation,self.latest,self.state,self.decoder

    def release(self):
        self.stop.set()
