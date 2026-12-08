import csv
from collections import Counter
from datetime import datetime, timezone
from PySide6.QtCore import QDate, Qt, QTimer
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QDateEdit, QPushButton, QTabWidget, QWidget, QTableWidget, QTableWidgetItem,
    QFileDialog, QMessageBox, QHeaderView, QCheckBox)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from analytics import load_cycles, summarize, category

def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"

def local_date(value):
    try:
        return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).astimezone()
    except (ValueError,TypeError):
        return None

class StatisticsWindow(QDialog):
    def __init__(self, db, sectors, parent=None):
        super().__init__(parent)
        self.db=db
        self.sectors={s.config["id"]:s.config["name"] for s in sectors}
        self.sectors[""]="Одна область"
        self.rows=[]
        self.setWindowTitle("Статистика технологических операций")
        self.resize(1250,850)
        layout=QVBoxLayout(self)
        filters=QHBoxLayout()
        self.start=QDateEdit(QDate.currentDate().addDays(-6))
        self.end=QDateEdit(QDate.currentDate())
        for label,widget in (("С",self.start),("По",self.end)):
            widget.setCalendarPopup(True)
            widget.setDisplayFormat("dd.MM.yyyy")
            filters.addWidget(QLabel(label))
            filters.addWidget(widget)
        self.sector=QComboBox()
        self.operation=QComboBox()
        self.backend=QComboBox()
        self.tracking=QComboBox()
        for title,key in (("Все режимы",None),("Кисти","hands"),("Руки","arms"),("Руки + кисти","combined")):
            self.tracking.addItem(title,key)
        self.sector.addItem("Все секторы",None)
        ids={r[0] for r in db.execute("SELECT DISTINCT sector FROM sector_cycles")}
        for key in sorted(ids|set(self.sectors)):
            self.sector.addItem(self.sector_name(key),key)
        self.operation.addItem("Все операции",None)
        for (name,) in db.execute("SELECT name FROM cycles UNION SELECT name FROM sector_cycles ORDER BY name"):
            self.operation.addItem(name,name)
        for title,key in (("Все бэкенды",None),("CPU","cpu"),("DirectML","dml"),("Старые записи","unknown")):
            self.backend.addItem(title,key)
        for widget in (self.sector,self.operation,self.backend,self.tracking):
            filters.addWidget(widget)
        layout.addLayout(filters)
        buttons=QHBoxLayout()
        for title,action in (("Обновить",self.refresh),("Сегодня",self.today),("7 дней",self.week),("30 дней",self.month),("CSV",self.export),("Траектории",self.show_motion)):
            b=QPushButton(title)
            b.clicked.connect(action)
            buttons.addWidget(b)
        self.live=QCheckBox("Автообновление")
        buttons.addWidget(self.live)
        buttons.addStretch()
        layout.addLayout(buttons)
        self.summary=QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.tabs=QTabWidget()
        layout.addWidget(self.tabs,1)
        self.figure=Figure(figsize=(11,7),layout="constrained")
        self.canvas=FigureCanvasQTAgg(self.figure)
        charts=QWidget()
        cl=QVBoxLayout(charts)
        cl.addWidget(NavigationToolbar2QT(self.canvas,charts))
        cl.addWidget(self.canvas)
        self.tabs.addTab(charts,"Графики")
        self.groups=QTableWidget()
        self.details=QTableWidget()
        self.tabs.addTab(self.groups,"По операциям и секторам")
        self.tabs.addTab(self.details,"Журнал")
        self.note=QLabel("Совпадения — результаты сравнения движений, не подтверждение качества изделия. "
                         "Автоматические кандидаты требуют проверки. Отсутствие записей не означает простой.")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.timer=QTimer(self)
        self.timer.setInterval(5000)
        self.timer.timeout.connect(self.refresh)
        self.live.toggled.connect(lambda enabled: self.timer.start() if enabled else self.timer.stop())
        self.refresh()

    def sector_name(self,key):
        return self.sectors.get(key,"Удалённый сектор "+key[:8])

    def today(self):
        self.start.setDate(QDate.currentDate())
        self.end.setDate(QDate.currentDate())
        self.refresh()

    def week(self):
        self.start.setDate(QDate.currentDate().addDays(-6))
        self.end.setDate(QDate.currentDate())
        self.refresh()

    def month(self):
        self.start.setDate(QDate.currentDate().addDays(-29))
        self.end.setDate(QDate.currentDate())
        self.refresh()

    def refresh(self):
        if self.start.date()>self.end.date():
            self.summary.setText("Начальная дата позже конечной")
            self.rows=[]
        else:
            self.rows=load_cycles(self.db,self.start.date().toString("yyyy-MM-dd"),
                self.end.date().toString("yyyy-MM-dd"),self.sector.currentData(),
                self.operation.currentData(),self.backend.currentData(),self.tracking.currentData())
        stats=summarize(self.rows)
        counts=stats["counts"]
        if self.start.date()<=self.end.date():
            self.summary.setText(
                f"Записей: {stats['count']} | Сходство: {counts.get('Сходство',0)} | "
                f"Автокандидаты: {counts.get('Кандидат авто',0)} | Отклонения: {counts.get('Отклонение',0)} | "
                f"Неопределённо: {counts.get('Неопределённо',0)}\n"
                f"Среднее: {fmt(stats['mean'])} с | Медиана: {fmt(stats['median'])} с | "
                f"Мин/макс: {fmt(stats['min'])}/{fmt(stats['max'])} с | "
                f"Ст. откл.: {fmt(stats['std'])} с | DTW: {fmt(stats['distance'],4)} | "
                f"Видимость записанных циклов: {fmt(None if stats['visibility'] is None else stats['visibility']*100,1)}%")
        self.draw_charts()
        groups=[]
        for (sector,name,backend,mode),rows in sorted(stats["groups"].items()):
            s=summarize(rows)
            groups.append([self.sector_name(sector),name,backend,mode,len(rows),fmt(s["mean"]),fmt(s["median"]),
                fmt(s["min"]),fmt(s["max"]),fmt(s["std"]),fmt(s["distance"],4),
                s["counts"].get("Сходство",0),s["counts"].get("Кандидат авто",0),
                s["counts"].get("Отклонение",0),s["counts"].get("Неопределённо",0)])
        self.fill(self.groups,["Сектор","Операция","Бэкенд","Режим","Записей","Среднее, с","Медиана, с","Мин","Макс","Ст. откл.","DTW","Сходство","Авто","Отклонения","Неопределённо"],groups)
        self.fill(self.details,["Дата (локальная)","Сектор","Операция","Бэкенд","Режим","Длительность, с","DTW","Видимость, %","Результат"],
            [self.display_row(r) for r in reversed(self.rows[-10000:])])
        self.tabs.setTabText(2,f"Журнал ({min(len(self.rows),10000)}/{len(self.rows)})")

    def display_row(self,r):
        dt=local_date(r[3])
        return [dt.strftime("%d.%m.%Y %H:%M:%S") if dt else r[3],self.sector_name(r[1]),r[2],r[8],r[9],
                fmt(r[4]),fmt(r[5],4),fmt(None if r[6] is None else r[6]*100,1),r[7]]

    def fill(self,table,headers,rows):
        table.setSortingEnabled(False)
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,value in enumerate(row):
                item=QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                table.setItem(i,j,item)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        table.horizontalHeader().setStretchLastSection(True)
        table.setSortingEnabled(True)

    def draw_charts(self):
        self.figure.clear()
        ax=self.figure.subplots(2,3)
        counts=Counter(category(r[7]) for r in self.rows)
        daily=Counter()
        hourly=Counter()
        for r in self.rows:
            dt=local_date(r[3])
            if dt:
                daily[dt.strftime("%d.%m") if self.start.date().daysTo(self.end.date())<365 else dt.strftime("%Y-%m-%d")]+=1
                hourly[dt.hour]+=1
        a=ax[0,0]
        a.bar(range(len(daily)),list(daily.values()))
        step=max(1,len(daily)//8)
        a.set_xticks(range(0,len(daily),step),list(daily)[::step],rotation=45)
        a.set_title("Записи по дням")
        a=ax[0,1]
        a.bar(range(24),[hourly[h] for h in range(24)])
        a.set_xticks(range(0,24,4))
        a.set_title("Записи по часам суток")
        a=ax[0,2]
        a.barh(list(counts),list(counts.values()))
        a.set_title("Результаты сравнения")
        recent=self.rows[-2000:]
        a=ax[1,0]
        a.plot([r[4] if r[4] is not None else float("nan") for r in recent],linewidth=1)
        a.set_title("Длительность последних циклов, с")
        a.set_xlabel("Номер записи")
        a=ax[1,1]
        a.plot([r[5] if r[5] is not None else float("nan") for r in recent],linewidth=1)
        a.set_title("Расстояние DTW (меньше — ближе)")
        a.set_xlabel("Номер записи")
        a=ax[1,2]
        values=[r[4] for r in self.rows if r[4] is not None]
        if values:
            a.hist(values,bins=min(30,max(5,int(len(values)**.5))))
        a.set_title("Распределение длительности, с")
        for a in ax.flat:
            a.grid(alpha=.2)
            if not self.rows:
                a.text(.5,.5,"Нет данных",transform=a.transAxes,ha="center",va="center")
        self.canvas.draw_idle()

    def show_motion(self):
        from motion_charts import MotionCharts
        self.motion_window=MotionCharts(self.db,self.rows,self)
        self.motion_window.exec()

    def export(self):
        path,_=QFileDialog.getSaveFileName(self,"Сохранить CSV","operations.csv","CSV (*.csv)")
        if not path:
            return
        try:
            with open(path,"w",encoding="utf-8-sig",newline="") as f:
                writer=csv.writer(f,delimiter=";")
                writer.writerow(["Дата","Сектор","Операция","Бэкенд","Режим","Длительность, с","DTW","Видимость, %","Результат"])
                for row in self.rows:
                    writer.writerow([("'"+v) if isinstance(v,str) and v.startswith(("=","+","-","@")) else v for v in self.display_row(row)])
        except OSError as exc:
            QMessageBox.warning(self,"Ошибка",str(exc))

    def closeEvent(self,event):
        self.timer.stop()
        super().closeEvent(event)
