import json
import numpy as np
from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QComboBox
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT

def migrate_motion(db):
    db.execute("""CREATE TABLE IF NOT EXISTS motion_history(
        source TEXT, cycle_id INTEGER, mode TEXT, samples TEXT, times TEXT,
        PRIMARY KEY(source,cycle_id))""")
    db.commit()

def store_motion(db,source,cycle_id,mode,samples,times):
    if len(samples)<2 or len(samples)!=len(times):
        return
    db.execute("INSERT OR REPLACE INTO motion_history VALUES(?,?,?,?,?)",
        (source,cycle_id,mode,json.dumps(np.asarray(samples).tolist()),json.dumps(list(times))))

def features(mode,samples,times):
    p=np.asarray(samples,float)
    t=np.asarray(times,float)
    expected={"hands":84,"arms":14,"combined":98}
    if p.ndim!=2 or p.shape[1]!=expected.get(mode) or len(t)!=len(p) or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError("Invalid motion history")
    if mode=="hands":
        wrists=p[:,[0,1,42,43]].reshape(-1,2,2)
        angles=None
    else:
        wrists=p[:,[4,5,10,11]].reshape(-1,2,2)
        angles=p[:,12:14]*180
    dt=np.diff(t)
    delta=np.linalg.norm(np.diff(wrists,axis=0),axis=2)
    # Do not connect missing/irregularly spaced observations.
    speed=np.divide(delta,dt[:,None],out=np.full_like(delta,np.nan),where=(dt[:,None]>0)&(dt[:,None]<=.5))
    return t-t[0],wrists,angles,speed

class MotionCharts(QDialog):
    def __init__(self,db,rows,parent=None):
        super().__init__(parent)
        self.setWindowTitle("Траектории технологических циклов")
        self.resize(1150,780)
        self.db=db
        layout=QVBoxLayout(self)
        self.choice=QComboBox()
        available=set(db.execute("SELECT source,cycle_id FROM motion_history"))
        for r in reversed(rows):
            source="sector_cycles" if r[1] else "cycles"
            if (source,r[0]) in available:
                self.choice.addItem(f"{r[3]} | {r[2]} | {r[9]} | {r[8]}",(source,r[0]))
        layout.addWidget(self.choice)
        self.note=QLabel("Карта частоты наблюдений запястий; углы — проекция на изображение, скорость — нормированные координаты/с, не м/с.")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.figure=Figure(layout="constrained")
        self.canvas=FigureCanvasQTAgg(self.figure)
        layout.addWidget(NavigationToolbar2QT(self.canvas,self))
        layout.addWidget(self.canvas)
        self.choice.currentIndexChanged.connect(self.draw)
        self.draw()

    def draw(self,*args):
        self.figure.clear()
        ax=self.figure.subplots(2,2)
        key=self.choice.currentData()
        if key is None:
            ax[0,0].text(.5,.5,"Нет сохранённых траекторий",ha="center")
            self.canvas.draw_idle()
            return
        mode,samples,times=self.db.execute("SELECT mode,samples,times FROM motion_history WHERE source=? AND cycle_id=?",key).fetchone()
        t,w,angles,speed=features(mode,json.loads(samples),json.loads(times))
        for i in range(2):
            a=ax[0,i]
            a.hist2d(w[:,i,0],w[:,i,1],bins=32,range=[[0,1],[0,1]],cmap="inferno")
            a.invert_yaxis()
            a.set_aspect("equal")
            a.set_title(("Левое","Правое")[i]+" запястье: частота точек")
            a.set_xlabel("X"); a.set_ylabel("Y")
        a=ax[1,0]
        if angles is not None:
            for i,label in enumerate(("Левый","Правый")):
                a.plot(t,angles[:,i],label=label)
            a.legend()
        else:
            a.text(.5,.5,"В режиме кистей углы не записываются",ha="center",transform=a.transAxes)
        a.set_title("Углы локтей, градусы");a.set_xlabel("Секунды")
        a=ax[1,1]
        for i,label in enumerate(("Левое","Правое")):
            a.plot(t[1:],speed[:,i],label=label)
        a.legend();a.set_title("Скорость запястий, норм. ед./с");a.set_xlabel("Секунды")
        self.canvas.draw_idle()
