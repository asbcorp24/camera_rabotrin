import json
import sqlite3
import time
from pathlib import Path

import cv2
import mediapipe as mp
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton,
    QLineEdit, QVBoxLayout, QHBoxLayout, QInputDialog, QMessageBox, QCheckBox, QComboBox)
from matcher import compare
from fisheye import Rectifier
from cycle_match import CycleMatcher
import numpy as np
import uuid
from sectors import Sector, draw_polygon
from capture import LiveCapture
from hand_backend import create_detector
from arm_tracking import MotionTracker
from gpu_monitor import GPUMonitor
from analytics import migrate
from concurrent.futures import ThreadPoolExecutor

DATA = Path("data")
DATA.mkdir(exist_ok=True)

class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camera Rabotrin v0.8 — анализ технологических движений")
        self.resize(1000, 760)
        self.cap = self.detector = None
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.last_seq = -1
        self.generation = -1
        self.frame_rate = 0.0
        self.last_frame_time = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.frame)
        self.mode = None
        self.rectifier = Rectifier()
        self.gpu_monitor = GPUMonitor()
        self.backend_mode = 'cpu'
        self.tracking_mode='hands'
        self.fov = 0
        self.cx = self.cy = .5
        self.roi = None
        self.last_frame = None
        self.auto = None
        self.stages = []
        self.samples = []
        self.sample_times=[]
        self.missing = self.total = 0
        self.started = 0
        self.db = sqlite3.connect(DATA / "operations.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS templates(name TEXT PRIMARY KEY, duration REAL, points TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS cycles(id INTEGER PRIMARY KEY, name TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP, duration REAL, distance REAL, visibility REAL, status TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS variants(id INTEGER PRIMARY KEY, name TEXT, duration REAL, points TEXT, tolerance REAL, stages TEXT)")
        self.db.commit()
        self.sectors_path = DATA / "sectors.json"
        self.sectors = []
        self.active_sector = None
        self.db.execute("CREATE TABLE IF NOT EXISTS sector_templates(id INTEGER PRIMARY KEY, sector TEXT, name TEXT, duration REAL, points TEXT, tolerance REAL, stages TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS gpu_templates(id INTEGER PRIMARY KEY, sector TEXT, name TEXT, duration REAL, points TEXT, tolerance REAL, stages TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS sector_cycles(id INTEGER PRIMARY KEY, sector TEXT, name TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP, duration REAL, distance REAL, visibility REAL, status TEXT)")
        self.db.execute('CREATE TABLE IF NOT EXISTS motion_templates(id INTEGER PRIMARY KEY, sector TEXT, mode TEXT, backend TEXT, name TEXT, duration REAL, points TEXT, tolerance REAL, stages TEXT)')
        migrate(self.db)
        from motion_charts import migrate_motion
        migrate_motion(self.db)
        for table in ('cycles','sector_cycles'):
            if 'tracking_mode' not in {r[1] for r in self.db.execute('PRAGMA table_info('+table+')')}:
                self.db.execute("ALTER TABLE "+table+" ADD COLUMN tracking_mode TEXT DEFAULT 'hands'")
        self.statistics_window=None
        self.db.commit()
        try:
            configs = json.loads(self.sectors_path.read_text(encoding="utf-8"))
            for config in configs:
                p = np.asarray(config["polygon"],float)
                if p.ndim == 2 and p.shape[1] == 2 and len(p)>=3 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all():
                    self.sectors.append(Sector(config))
        except (OSError, ValueError, KeyError, TypeError):
            self.sectors = []
        self.settings_path = DATA / "camera.json"
        settings = {}
        settings_error = False
        try:
            if self.settings_path.exists():
                settings = json.loads(self.settings_path.read_text(encoding="utf-8"))
                if not isinstance(settings, dict):
                    raise ValueError("Invalid settings")
        except (OSError, ValueError):
            settings = {}
            settings_error = True
        saved_source = settings.get("source", "0")
        self.source = QLineEdit(saved_source if isinstance(saved_source, str) else "0")
        self.auto_connect = QCheckBox("Подключаться при запуске")
        self.auto_connect.setChecked(settings.get("auto_connect") is True)
        self.hardware = QCheckBox("D3D11VA")
        self.hardware.setChecked(settings.get("hardware_decode", True) is True)
        self.backend_choice = QComboBox()
        for title,mode in (("MediaPipe CPU","cpu"),("DirectML GPU (эксп.)","dml"),("Auto","auto")):
            self.backend_choice.addItem(title,mode)
        idx=self.backend_choice.findData(settings.get("hand_backend","cpu"))
        self.backend_choice.setCurrentIndex(max(0,idx))
        self.tracking_choice=QComboBox()
        for title,mode in (("Кисти","hands"),("Руки","arms"),("Руки + кисти","combined")):
            self.tracking_choice.addItem(title,mode)
        self.tracking_choice.setCurrentIndex(max(0,self.tracking_choice.findData(settings.get("tracking_mode","hands"))))
        self.opencl = QCheckBox("OpenCL")
        self.opencl.setChecked(settings.get("opencl",False) is True)
        self.parallel = QCheckBox("Параллельные секторы")
        self.parallel.setChecked(settings.get("parallel", True) is True)
        self.fps_choice = QComboBox()
        for fps in (5,10,15,20,25,30):
            self.fps_choice.addItem(str(fps),fps)
        idx=self.fps_choice.findData(settings.get("analysis_fps",15))
        self.fps_choice.setCurrentIndex(idx if idx>=0 else 2)
        self.sector_choice = QComboBox()
        self.refresh_sectors()
        self.video = QLabel("Камера отключена")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(640, 360)
        self.status = QLabel("Готово. Запись только с согласия участников.")
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Источник:"))
        bar.addWidget(self.source)
        bar.addWidget(self.auto_connect)
        for title, action in [("Открыть", self.open_camera), ("Сохранить", self.save_camera_settings), ("Остановить", self.stop_camera)]:
            btn = QPushButton(title)
            btn.clicked.connect(action)
            bar.addWidget(btn)
        layout.addLayout(bar)
        perf = QHBoxLayout()
        perf.addWidget(self.hardware)
        perf.addWidget(self.backend_choice)
        perf.addWidget(self.tracking_choice)
        perf.addWidget(self.opencl)
        perf.addWidget(self.parallel)
        perf.addWidget(QLabel("Лимит FPS:"))
        perf.addWidget(self.fps_choice)
        self.perf_label = QLabel("Распознавание: MediaPipe CPU")
        perf.addWidget(self.perf_label,1)
        layout.addLayout(perf)
        self.gpu_label=QLabel(self.gpu_monitor.value)
        layout.addWidget(self.gpu_label)
        self.gpu_timer=QTimer(self)
        self.gpu_timer.timeout.connect(lambda: self.gpu_label.setText(self.gpu_monitor.value))
        self.gpu_timer.start(1000)
        layout.addWidget(self.video, 1)
        sector_bar = QHBoxLayout()
        sector_bar.addWidget(self.sector_choice)
        for title, action in [("Добавить сектор", self.add_sector), ("Удалить сектор", self.delete_sector), ("Авто всех", self.start_all), ("Стоп всех", self.stop_all)]:
            btn = QPushButton(title)
            btn.clicked.connect(action)
            sector_bar.addWidget(btn)
        layout.addLayout(sector_bar)
        self.sector_status = QLabel("")
        self.sector_status.setWordWrap(True)
        layout.addWidget(self.sector_status)
        bar = QHBoxLayout()
        for title, action in [("Записать эталон", lambda: self.begin("reference")),
                              ("Пробный цикл", lambda: self.begin("cycle")),
                              ("Завершить запись", self.finish),
                              ("Журнал", self.journal),
                              ("Статистика", self.show_statistics),
                              ("Авто", self.start_auto),
                              ("Этап", self.mark_stage),
                              ("Объектив", self.lens),
                              ("Область", self.select_roi)]:
            btn = QPushButton(title)
            btn.clicked.connect(action)
            bar.addWidget(btn)
        layout.addLayout(bar)
        layout.addWidget(self.status)
        self.auto_connect.toggled.connect(self.save_camera_settings)
        self.hardware.toggled.connect(self.save_camera_settings)
        self.backend_choice.currentIndexChanged.connect(self.save_camera_settings)
        self.tracking_choice.currentIndexChanged.connect(self.save_camera_settings)
        self.opencl.toggled.connect(self.save_camera_settings)
        self.parallel.toggled.connect(self.save_camera_settings)
        self.fps_choice.currentIndexChanged.connect(self.change_fps)
        if settings_error:
            self.status.setText("Не удалось прочитать настройки камеры")
        elif self.auto_connect.isChecked() and self.source.text().strip():
            QTimer.singleShot(0, self.open_camera)

    def save_camera_settings(self, checked=False):
        source = self.source.text().strip()
        if not source:
            self.status.setText("Укажите источник камеры")
            return False
        try:
            temporary = self.settings_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"source": source,
                "auto_connect": self.auto_connect.isChecked(), "hardware_decode":self.hardware.isChecked(), "parallel":self.parallel.isChecked(), "analysis_fps":self.fps_choice.currentData(), "hand_backend":self.backend_choice.currentData(), "opencl":self.opencl.isChecked(), "tracking_mode":self.tracking_choice.currentData()}, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self.settings_path)
        except OSError:
            self.status.setText("Не удалось сохранить настройки камеры")
            return False
        self.status.setText("Настройки камеры сохранены")
        return True

    def change_fps(self, index):
        if self.timer.isActive():
            self.timer.setInterval(round(1000/self.fps_choice.currentData()))
        self.save_camera_settings()

    def open_camera(self):
        self.stop_camera()
        source = self.source.text().strip()
        if not source:
            self.status.setText("Укажите источник камеры")
            return
        saved = self.save_camera_settings()
        if source.lower().startswith("rtsp://"):
            self.cap = LiveCapture(source,self.hardware.isChecked())
        else:
            self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not isinstance(self.cap,LiveCapture) and not self.cap.isOpened():
            self.stop_camera()
            self.status.setText("Не удалось открыть источник")
            return
        try:
            requested=self.backend_choice.currentData()
            self.tracking_mode=self.tracking_choice.currentData()
            self.detector=MotionTracker(self.tracking_mode,requested)
            self.backend_mode='dml' if (hasattr(self.detector.hands,'backend') or hasattr(self.detector.pose,'backend')) else 'cpu'
            for sector in self.sectors:
                sector.backend_mode=self.backend_mode
                sector.tracking_mode=self.tracking_mode
            self.rectifier.opencl=self.opencl.isChecked()
        except Exception as e:
            self.stop_camera()
            self.status.setText(str(e))
            return
        self.clock = time.monotonic()
        self.last_ts = -1
        self.last_seq=-1
        self.generation=-1
        self.last_frame_time=None
        self.timer.start(round(1000/self.fps_choice.currentData()))
        self.status.setText("Подключение RTSP..." if isinstance(self.cap,LiveCapture) else "Камера открыта")

    def stop_camera(self):
        self.timer.stop()
        self.mode = None
        self.auto = None
        self.active_sector = None
        for sector in self.sectors:
            sector.close()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    def frame(self):
        if isinstance(self.cap,LiveCapture):
            seq,generation,frame,state,decoder=self.cap.snapshot()
            if frame is None or (self.generation>=0 and generation!=self.generation):
                if self.mode:
                    self.mode=None
                    self.active_sector=None
                    self.status.setText("Связь прервана; запись отменена")
                if self.auto:
                    self.auto.buffer.clear()
                for sector in self.sectors:
                    if sector.auto:
                        sector.auto.buffer.clear()
                self.last_frame=None
                self.last_frame_time=None
                self.video.clear()
                self.video.setText(state)
                self.perf_label.setText(f"{state} | {self.backend_mode}")
            self.generation=generation
            if frame is None or seq==self.last_seq:
                return
            self.last_seq=seq
            ok=True
        else:
            ok,frame=self.cap.read()
            decoder="Обычный захват"
        now=time.monotonic()
        if self.last_frame_time is not None:
            instant=1/max(.001,now-self.last_frame_time)
            self.frame_rate=.85*self.frame_rate+.15*instant
        self.last_frame_time=now
        self.perf_label.setText(f"{self.frame_rate:.1f} FPS | {decoder} | {self.tracking_mode} | {'DirectML (CPU fallback возможен)' if self.backend_mode=='dml' else 'CPU'} | {self.rectifier.backend}")
        if not ok:
            self.stop_camera()
            self.status.setText("Конец видео или потеря сигнала; незавершённая запись отменена")
            return
        if self.sectors:
            self.sector_frame(frame)
            return
        if self.fov:
            frame = self.rectifier.apply(frame,self.fov,self.cx,self.cy)
        self.last_frame = frame.copy()
        if self.roi:
            x,y,w,h = self.roi
            if x+w <= frame.shape[1] and y+h <= frame.shape[0]:
                frame = frame[y:y+h,x:x+w]
            else:
                self.stop_camera()
                self.status.setText("Область вне кадра; настройте заново")
                return
        ts = max(self.last_ts + 1, int((time.monotonic() - self.clock)*1000))
        self.last_ts = ts
        try:
            points,dots,lines=self.detector.process(frame,ts)
        except Exception as e:
            self.stop_camera()
            self.status.setText(str(e))
            return
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        h,w=rgb.shape[:2]
        for a,b in lines:
            cv2.line(rgb,a,b,(60,150,255),2)
        for dot in dots:
            cv2.circle(rgb,dot,3,(30,220,100),-1)
        if self.auto:
            hit = self.auto.feed(time.monotonic(),points)
            if hit:
                distance,name,duration,ref,sample,stages = hit
                cur=self.db.execute("INSERT INTO cycles(name,duration,distance,visibility,status,backend,tracking_mode) VALUES(?,?,?,?,?,?,?)",(name,duration,distance,1.0,"Автоматическое совпадение; проверить",self.backend_mode,self.tracking_mode))
                self.save_motion("cycles",cur.lastrowid,sample,self.auto.last_times)
                self.db.commit()
                self.status.setText(f"Совпадение: {name}; {duration:.1f} с; DTW {distance:.4f}")
            elif points is None:
                self.status.setText("Авто: недостаточная видимость; окно сброшено")
        if self.mode:
            self.total += 1
            if points is not None:
                self.samples.append(points)
                self.sample_times.append(time.monotonic())
            else:
                self.missing += 1
            self.status.setText(f"Запись: {self.total} кадров; валидные кадры: {len(self.samples)}")
        image = QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(image).scaled(self.video.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def begin(self, mode):
        if not self.timer.isActive() or self.mode or self.auto or self.last_frame is None:
            return
        self.active_sector = self.selected_sector()
        if self.sectors and (self.active_sector is None or self.active_sector.auto is not None):
            self.status.setText("Выберите сектор и остановите его автоанализ")
            return
        self.mode = mode
        self.stages = []
        self.samples = []
        self.sample_times=[]
        self.total = self.missing = 0
        self.started = time.monotonic()

    def finish(self):
        if not self.mode and self.sectors:
            sector = self.selected_sector()
            if sector:
                sector.auto = None
                sector.state = "Остановлен"
            return
        if self.auto:
            self.auto = None
            self.status.setText("Автоматический режим остановлен")
            return
        if not self.mode:
            return
        mode,self.mode = self.mode,None
        duration = time.monotonic()-self.started
        visibility = len(self.samples)/max(1,self.total)
        if visibility < 0.95 or len(self.samples)<10:
            self.status.setText("Недостаточная видимость выбранных точек. Результат неопределён.")
            return
        if mode == "reference":
            name,ok = QInputDialog.getText(self,"Эталон","Название операции:")
            if ok and name.strip():
                tol,accepted = QInputDialog.getDouble(self,"Допуск","Расстояние DTW (нормированные координаты):",.04,.001,.3,3)
                if not accepted:
                    return
                if self.tracking_mode!="hands":
                    self.db.execute("INSERT INTO motion_templates(sector,mode,backend,name,duration,points,tolerance,stages) VALUES(?,?,?,?,?,?,?,?)",(self.active_sector.config["id"] if self.active_sector else "",self.tracking_mode,self.backend_mode,name.strip(),duration,json.dumps(self.samples),tol,json.dumps(self.stages)))
                elif self.backend_mode=="dml":
                    self.db.execute("INSERT INTO gpu_templates(sector,name,duration,points,tolerance,stages) VALUES(?,?,?,?,?,?)",(self.active_sector.config["id"] if self.active_sector else "",name.strip(),duration,json.dumps(self.samples),tol,json.dumps(self.stages)))
                elif self.active_sector:
                    self.db.execute("INSERT INTO sector_templates(sector,name,duration,points,tolerance,stages) VALUES(?,?,?,?,?,?)",(self.active_sector.config["id"],name.strip(),duration,json.dumps(self.samples),tol,json.dumps(self.stages)))
                else:
                    self.db.execute("INSERT INTO variants(name,duration,points,tolerance,stages) VALUES(?,?,?,?,?)",(name.strip(),duration,json.dumps(self.samples),tol,json.dumps(self.stages)))
                self.db.commit()
                self.status.setText("Эталон сохранён")
            return
        templates = self.templates(self.active_sector)
        if not templates:
            self.status.setText("Сначала запишите эталон")
            return
        distance,name,ref_duration,tol = min((compare(points,self.samples),name,t,tol) for name,t,points,tol,stages in templates)
        status = "Сходство с эталоном" if distance <= tol else "Требуется проверка"
        if self.active_sector:
            self.log_sector(self.active_sector,name,duration,distance,visibility,status,self.samples,self.sample_times)
        else:
            cur=self.db.execute("INSERT INTO cycles(name,duration,distance,visibility,status,backend,tracking_mode) VALUES(?,?,?,?,?,?,?)",(name,duration,distance,visibility,status,self.backend_mode,self.tracking_mode))
            self.save_motion("cycles",cur.lastrowid,self.samples,self.sample_times)
        self.db.commit()
        self.status.setText(f"{name}: {duration:.1f} с (эталон {ref_duration:.1f} с), DTW {distance:.4f}. {status}")

    def templates(self, sector=None):
        if self.tracking_mode!="hands":
            rows=self.db.execute("SELECT name,duration,points,tolerance,stages FROM motion_templates WHERE sector=? AND mode=? AND backend=?",(sector.config["id"] if sector else "",self.tracking_mode,self.backend_mode)).fetchall()
            return [(n,t,json.loads(p),tol,json.loads(stages)) for n,t,p,tol,stages in rows]
        if self.backend_mode=='dml':
            rows=self.db.execute('SELECT name,duration,points,tolerance,stages FROM gpu_templates WHERE sector=?',(sector.config['id'] if sector else '',)).fetchall()
            return [(n,t,json.loads(p),tol,json.loads(stages)) for n,t,p,tol,stages in rows]
        if sector:
            rows = self.db.execute("SELECT name,duration,points,tolerance,stages FROM sector_templates WHERE sector=?",(sector.config["id"],)).fetchall()
            return [(n,t,json.loads(p),tol,json.loads(stages)) for n,t,p,tol,stages in rows]
        rows = self.db.execute("SELECT name,duration,points,tolerance,stages FROM variants").fetchall()
        rows += [(n,t,p,.04,"[]") for n,t,p in self.db.execute("SELECT name,duration,points FROM templates")]
        return [(n,t,json.loads(p),tol,json.loads(stages)) for n,t,p,tol,stages in rows]

    def start_auto(self):
        if not self.timer.isActive() or self.mode:
            return
        if self.sectors:
            sector = self.selected_sector()
            if sector:
                self.enable_sector(sector)
            return
        self.auto = CycleMatcher(self.templates())
        if not self.auto.templates:
            self.auto = None
            self.status.setText("Нет пригодных эталонов с движением")
        else:
            self.status.setText("Автоматический поиск совпадений с эталонами")

    def mark_stage(self):
        if self.mode == "reference":
            self.stages.append({"sample":len(self.samples),"seconds":time.monotonic()-self.started})
            self.status.setText(f"Граница этапа {len(self.stages)}")

    def lens(self):
        if self.sectors:
            self.status.setText("Коррекция объектива пока доступна только в режиме одной области")
            return
        if self.mode or self.auto:
            return
        fov,ok = QInputDialog.getInt(self,"Объектив","Угол исправленного вида (0 — выключено)",self.fov,0,150)
        if not ok:
            return
        cx,ok = QInputDialog.getDouble(self,"Центр","X (0..1)",self.cx,0,1,3)
        if not ok:
            return
        cy,ok = QInputDialog.getDouble(self,"Центр","Y (0..1)",self.cy,0,1,3)
        if ok:
            self.fov = max(20,fov) if fov else 0
            self.cx,self.cy = cx,cy
            self.roi = None
            self.status.setText("Геометрия изменена; запишите новые эталоны для этой конфигурации")

    def select_roi(self):
        if self.sectors:
            self.status.setText("Для нескольких областей используйте редактор секторов")
            return
        if self.mode or self.auto or self.last_frame is None:
            return
        self.timer.stop()
        try:
            x,y,w,h = cv2.selectROI("Select work area (Enter / Esc)",self.last_frame,False,False)
            self.roi = (x,y,w,h) if w and h else None
            cv2.destroyWindow("Select work area (Enter / Esc)")
        finally:
            if self.cap is not None:
                self.timer.start()
        self.status.setText("Область изменена; используйте эталоны с той же геометрией")

    def refresh_sectors(self):
        self.sector_choice.clear()
        if not self.sectors:
            self.sector_choice.addItem("Одна область",None)
        for sector in self.sectors:
            self.sector_choice.addItem(sector.config["name"],sector.config["id"])

    def selected_sector(self):
        key=self.sector_choice.currentData()
        return next((s for s in self.sectors if s.config["id"]==key),None)

    def save_sectors(self):
        tmp=self.sectors_path.with_suffix(".tmp")
        tmp.write_text(json.dumps([s.config for s in self.sectors],ensure_ascii=False,indent=2),encoding="utf-8")
        tmp.replace(self.sectors_path)

    def add_sector(self):
        if not self.timer.isActive() or self.mode or self.auto or any(s.auto for s in self.sectors) or self.last_frame is None:
            self.status.setText("Откройте камеру и остановите анализ перед редактированием")
            return
        if self.fov and not self.sectors:
            self.status.setText("Сначала отключите общую коррекцию объектива")
            return
        self.timer.stop()
        try:
            polygon=draw_polygon(self.last_frame,[s.config for s in self.sectors])
            if polygon is None:
                self.status.setText("Сектор отменён или пересекает другой сектор")
                return
            name,ok=QInputDialog.getText(self,"Сектор","Название:",text=f"Пост {len(self.sectors)+1}")
            if not ok or not name.strip():
                return
            sector=Sector({"id":uuid.uuid4().hex,"name":name.strip(),"polygon":polygon})
            sector.backend_mode=self.backend_mode
            sector.tracking_mode=self.tracking_mode
            self.sectors.append(sector)
            try:
                self.save_sectors()
            except OSError:
                self.sectors.pop()
                self.status.setText("Не удалось сохранить сектор")
                return
            self.refresh_sectors()
            self.sector_choice.setCurrentIndex(len(self.sectors)-1)
            self.status.setText("Сектор добавлен. Запишите отдельный эталон.")
        finally:
            if self.cap is not None:
                self.timer.start()

    def delete_sector(self):
        if self.mode or self.auto or any(s.auto for s in self.sectors):
            return
        sector=self.selected_sector()
        if sector is None:
            return
        if QMessageBox.question(self,"Удаление","Удалить сектор? История останется в базе.")!=QMessageBox.StandardButton.Yes:
            return
        index=self.sectors.index(sector)
        self.sectors.remove(sector)
        try:
            self.save_sectors()
        except OSError:
            self.sectors.insert(index,sector)
            self.status.setText("Не удалось сохранить изменения")
            return
        sector.close()
        self.refresh_sectors()

    def enable_sector(self,sector):
        matcher=CycleMatcher(self.templates(sector))
        sector.auto=matcher if matcher.templates else None
        sector.state="Поиск совпадений" if sector.auto else "Нет эталона"

    def start_all(self):
        if not self.timer.isActive() or self.mode or self.auto:
            return
        for sector in self.sectors:
            self.enable_sector(sector)

    def stop_all(self):
        for sector in self.sectors:
            sector.auto=None
            sector.state="Остановлен"

    def save_motion(self,source,cycle_id,samples,times):
        from motion_charts import store_motion
        store_motion(self.db,source,cycle_id,self.tracking_mode,samples,times)

    def log_sector(self,sector,name,duration,distance,visibility,status,samples=None,times=None):
        cur=self.db.execute("INSERT INTO sector_cycles(sector,name,duration,distance,visibility,status,backend,tracking_mode) VALUES(?,?,?,?,?,?,?,?)",(sector.config["id"],name,duration,distance,visibility,status,self.backend_mode,self.tracking_mode))
        if samples is not None:
            self.save_motion("sector_cycles",cur.lastrowid,samples,times)
        self.db.commit()

    def sector_frame(self,frame):
        self.last_frame=frame.copy()
        display=frame.copy()
        now=time.monotonic()
        ts=int((now-self.clock)*1000)
        futures = [self.pool.submit(sector.process,frame,ts) for sector in self.sectors] if self.parallel.isChecked() else None
        for index,sector in enumerate(self.sectors):
            try:
                points,polygon,dots=futures[index].result() if futures else sector.process(frame,ts)
            except Exception:
                sector.close()
                sector.state="Ошибка анализа"
                if self.mode and self.active_sector is sector:
                    self.total+=1
                    self.missing+=1
                continue
            color=((255,180,0),(0,220,100),(180,80,255),(0,180,255))[index%4]
            cv2.polylines(display,[polygon],True,color,2)
            x,y=polygon[0]
            cv2.putText(display,str(index+1),(int(x),max(18,int(y))),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
            for a,b in sector.lines:
                cv2.line(display,a,b,color,2)
            for dot in dots:
                cv2.circle(display,dot,3,color,-1)
            if sector.auto:
                hit=sector.auto.feed(now,points)
                if hit:
                    d,n,t,_,sample,_=hit
                    self.log_sector(sector,n,t,d,1.0,"Совпадение; проверить",sample,sector.auto.last_times)
                    sector.state=f"{n}: {t:.1f} с; DTW {d:.4f}"
                elif points is None:
                    sector.state="Неопределённо: руки не видны или неоднозначны"
            elif points is None:
                sector.state="Неопределённо"
            elif not self.mode or self.active_sector is not sector:
                sector.state="Контрольные точки видны"
            if self.mode and self.active_sector is sector:
                self.total+=1
                if points is None:
                    self.missing+=1
                else:
                    self.samples.append(points)
                    self.sample_times.append(now)
                sector.state=f"Запись: {len(self.samples)}/{self.total} кадров"
        self.sector_status.setText(" | ".join(f"{i+1}. {s.config['name']}: {s.state}" for i,s in enumerate(self.sectors)))
        rgb=cv2.cvtColor(display,cv2.COLOR_BGR2RGB)
        h,w=rgb.shape[:2]
        image=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(image).scaled(self.video.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def show_statistics(self):
        if self.statistics_window is not None and self.statistics_window.isVisible():
            self.statistics_window.raise_()
            self.statistics_window.activateWindow()
            return
        try:
            from statistics_window import StatisticsWindow
        except ImportError:
            QMessageBox.warning(self,"Статистика","Установите зависимости: install.bat")
            return
        if self.statistics_window is not None:
            self.statistics_window.deleteLater()
        self.statistics_window=StatisticsWindow(self.db,self.sectors,self)
        self.statistics_window.show()

    def journal(self):
        sector=self.selected_sector()
        if sector:
            rows=self.db.execute("SELECT created,name,duration,distance,status FROM sector_cycles WHERE sector=? ORDER BY id DESC LIMIT 20",(sector.config["id"],)).fetchall()
            QMessageBox.information(self,sector.config["name"],"\n".join(f"{date} | {name} | {t:.1f} с | {d:.4f} | {status}" for date,name,t,d,status in rows) or "Нет записей")
            return
        rows = self.db.execute("SELECT created,name,duration,distance,status FROM cycles ORDER BY id DESC LIMIT 20").fetchall()
        QMessageBox.information(self,"Последние циклы","\n".join(f"{date} | {name} | {t:.1f} с | {d:.4f} | {status}" for date,name,t,d,status in rows) or "Нет записей")

    def closeEvent(self,event):
        self.stop_camera()
        if self.statistics_window is not None:
            self.statistics_window.close()
        self.gpu_monitor.close()
        self.pool.shutdown(wait=True)
        self.db.close()
        event.accept()

if __name__ == "__main__":
    app = QApplication([])
    window = Window()
    window.show()
    app.exec()
