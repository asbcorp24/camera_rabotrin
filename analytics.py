from collections import defaultdict
from statistics import mean, median, stdev

def category(status):
    if status == "Сходство с эталоном":
        return "Сходство"
    if status in ("Автоматическое совпадение; проверить","Совпадение; проверить"):
        return "Кандидат авто"
    if status == "Требуется проверка":
        return "Отклонение"
    return "Неопределённо"

def load_cycles(db, start, end, sector=None, operation=None, backend=None, tracking_mode=None):
    sql = """
    SELECT * FROM (
      SELECT id, '' AS sector, name, created, duration, distance, visibility, status, backend, tracking_mode FROM cycles
      UNION ALL
      SELECT id, sector, name, created, duration, distance, visibility, status, backend, tracking_mode FROM sector_cycles
    ) WHERE date(created,'localtime') BETWEEN ? AND ?
    """
    args=[start,end]
    for field,value in (("sector",sector),("name",operation),("backend",backend),("tracking_mode",tracking_mode)):
        if value is not None:
            sql += " AND "+field+"=?"
            args.append(value)
    return db.execute(sql+" ORDER BY created,sector,id",args).fetchall()

def migrate(db):
    for table in ("cycles","sector_cycles"):
        columns={r[1] for r in db.execute("PRAGMA table_info("+table+")")}
        if "backend" not in columns:
            db.execute("ALTER TABLE "+table+" ADD COLUMN backend TEXT DEFAULT 'unknown'")
        db.execute("CREATE INDEX IF NOT EXISTS idx_"+table+"_created ON "+table+"(created)")
    db.commit()

def summarize(rows):
    durations=[r[4] for r in rows if r[4] is not None]
    distances=[r[5] for r in rows if r[5] is not None]
    visible=[r[6] for r in rows if r[6] is not None]
    counts=defaultdict(int)
    groups=defaultdict(list)
    for row in rows:
        counts[category(row[7])]+=1
        groups[(row[1],row[2],row[8],row[9])].append(row)
    return {
      "count":len(rows),"counts":dict(counts),
      "mean":mean(durations) if durations else None,
      "median":median(durations) if durations else None,
      "min":min(durations) if durations else None,
      "max":max(durations) if durations else None,
      "std":stdev(durations) if len(durations)>1 else None,
      "distance":mean(distances) if distances else None,
      "visibility":mean(visible) if visible else None,
      "groups":dict(groups)
    }
