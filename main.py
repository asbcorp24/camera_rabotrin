import json
import sqlite3
import time
from pathlib import Path

import cv2
import mediapipe as mp
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton,
    QLineEdit, QVBoxLayout, QHBoxLayout, QInputDialog, QMessageBox)
from matcher import compare
from fisheye import Rectifier
from cycle_match import CycleMatcher
import numpy as np

DATA = Path("data")
DATA.mkdir(exist_ok=True)

class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camera Rabotrin — анализ технологических движений")
        self.resize(1000, 760)
        self.cap = self.detector = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.frame)
        self.mode = None
        self.rectifier = Rectifier()
        self.fov = 0
        self.cx = self.cy = .5
        self.roi = None
        self.last_frame = None
        self.auto = None
        self.stages = []
        self.samples = []
        self.missing = self.total = 0
        self.started = 0
        self.db = sqlite3.connect(DATA / "operations.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS templates(name TEXT PRIMARY KEY, duration REAL, points TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS cycles(id INTEGER PRIMARY KEY, name TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP, duration REAL, distance REAL, visibility REAL, status TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS variants(id INTEGER PRIMARY KEY, name TEXT, duration REAL, points TEXT, tolerance REAL, stages TEXT)")
        self.db.commit()
        self.source = QLineEdit("0")
        self.video = QLabel("Камера отключена")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(640, 360)
        self.status = QLabel("Готово. Запись только с согласия участников.")
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Источник:"))
        bar.addWidget(self.source)
        for title, action in [("Открыть", self.open_camera), ("Остановить", self.stop_camera)]:
            btn = QPushButton(title)
            btn.clicked.connect(action)
            bar.addWidget(btn)
        layout.addLayout(bar)
        layout.addWidget(self.video, 1)
        bar = QHBoxLayout()
        for title, action in [("Записать эталон", lambda: self.begin("reference")),
                              ("Пробный цикл", lambda: self.begin("cycle")),
                              ("Завершить запись", self.finish),
                              ("Журнал", self.journal),
                              ("Авто", self.start_auto),
                              ("Этап", self.mark_stage),
                              ("Объектив", self.lens),
                              ("Область", self.select_roi)]:
            btn = QPushButton(title)
            btn.clicked.connect(action)
            bar.addWidget(btn)
        layout.addLayout(bar)
        layout.addWidget(self.status)

    def open_camera(self):
        self.stop_camera()
        source = self.source.text().strip()
        self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self.cap.isOpened():
            self.stop_camera()
            self.status.setText("Не удалось открыть источник")
            return
        try:
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path="models/hand_landmarker.task"),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=2)
            self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        except Exception as e:
            self.stop_camera()
            self.status.setText(str(e))
            return
        self.clock = time.monotonic()
        self.last_ts = -1
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.timer.start(max(10, round(1000 / fps)) if 1 <= fps <= 120 else 40)

    def stop_camera(self):
        self.timer.stop()
        self.mode = None
        self.auto = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    def frame(self):
        ok, frame = self.cap.read()
        if not ok:
            self.stop_camera()
            self.status.setText("Конец видео или потеря сигнала; незавершённая запись отменена")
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
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(self.last_ts + 1, int((time.monotonic() - self.clock)*1000))
        self.last_ts = ts
        try:
            result = self.detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        except Exception as e:
            self.stop_camera()
            self.status.setText(str(e))
            return
        hands = {}
        h,w = rgb.shape[:2]
        for landmarks, categories in zip(result.hand_landmarks, result.handedness):
            if not categories or categories[0].score < 0.6:
                continue
            label = categories[0].category_name
            if label in hands:
                hands[label] = None
                continue
            hands[label] = [v for p in landmarks for v in (p.x,p.y)]
            for p in landmarks:
                cv2.circle(rgb, (int(p.x*w),int(p.y*h)), 3, (30,220,100), -1)
        if self.auto:
            points = hands["Left"] + hands["Right"] if hands.get("Left") is not None and hands.get("Right") is not None else None
            hit = self.auto.feed(time.monotonic(),points)
            if hit:
                distance,name,duration,ref,sample,stages = hit
                self.db.execute("INSERT INTO cycles(name,duration,distance,visibility,status) VALUES(?,?,?,?,?)",(name,duration,distance,1.0,"Автоматическое совпадение; проверить"))
                self.db.commit()
                self.status.setText(f"Совпадение: {name}; {duration:.1f} с; DTW {distance:.4f}")
            elif points is None:
                self.status.setText("Авто: недостаточная видимость; окно сброшено")
        if self.mode:
            self.total += 1
            if hands.get("Left") is not None and hands.get("Right") is not None:
                self.samples.append(hands["Left"] + hands["Right"])
            else:
                self.missing += 1
            self.status.setText(f"Запись: {self.total} кадров; обе руки видны: {len(self.samples)}")
        image = QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(image).scaled(self.video.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def begin(self, mode):
        if not self.timer.isActive() or self.mode or self.auto:
            return
        self.mode = mode
        self.stages = []
        self.samples = []
        self.total = self.missing = 0
        self.started = time.monotonic()

    def finish(self):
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
            self.status.setText("Недостаточная видимость обеих рук. Результат неопределён.")
            return
        if mode == "reference":
            name,ok = QInputDialog.getText(self,"Эталон","Название операции:")
            if ok and name.strip():
                tol,accepted = QInputDialog.getDouble(self,"Допуск","Расстояние DTW (нормированные координаты):",.04,.001,.3,3)
                if not accepted:
                    return
                self.db.execute("INSERT INTO variants(name,duration,points,tolerance,stages) VALUES(?,?,?,?,?)",(name.strip(),duration,json.dumps(self.samples),tol,json.dumps(self.stages)))
                self.db.commit()
                self.status.setText("Эталон сохранён")
            return
        templates = self.templates()
        if not templates:
            self.status.setText("Сначала запишите эталон")
            return
        distance,name,ref_duration,tol = min((compare(points,self.samples),name,t,tol) for name,t,points,tol,stages in templates)
        status = "Сходство с эталоном" if distance <= tol else "Требуется проверка"
        self.db.execute("INSERT INTO cycles(name,duration,distance,visibility,status) VALUES(?,?,?,?,?)",(name,duration,distance,visibility,status))
        self.db.commit()
        self.status.setText(f"{name}: {duration:.1f} с (эталон {ref_duration:.1f} с), DTW {distance:.4f}. {status}")

    def templates(self):
        rows = self.db.execute("SELECT name,duration,points,tolerance,stages FROM variants").fetchall()
        rows += [(n,t,p,.04,"[]") for n,t,p in self.db.execute("SELECT name,duration,points FROM templates")]
        return [(n,t,json.loads(p),tol,json.loads(stages)) for n,t,p,tol,stages in rows]

    def start_auto(self):
        if not self.timer.isActive() or self.mode:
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

    def journal(self):
        rows = self.db.execute("SELECT created,name,duration,distance,status FROM cycles ORDER BY id DESC LIMIT 20").fetchall()
        QMessageBox.information(self,"Последние циклы","\n".join(f"{date} | {name} | {t:.1f} с | {d:.4f} | {status}" for date,name,t,d,status in rows) or "Нет записей")

    def closeEvent(self,event):
        self.stop_camera()
        self.db.close()
        event.accept()

if __name__ == "__main__":
    app = QApplication([])
    window = Window()
    window.show()
    app.exec()
