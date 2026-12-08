import os
import subprocess
import threading
import json

class GPUMonitor:
    def __init__(self):
        self.value="GPU: нет данных"
        self.stop=threading.Event()
        if os.name=="nt":
            threading.Thread(target=self.run,daemon=True).start()

    def run(self):
        script="""$e=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine -ErrorAction Stop
$m=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction Stop
$u=($e | Group-Object { $_.Name -replace '^pid_[0-9]+_','' } | ForEach-Object { ($_.Group | Measure-Object UtilizationPercentage -Sum).Sum } | Measure-Object -Maximum).Maximum
$b=($m | Measure-Object DedicatedUsage -Sum).Sum
@{load=$u; bytes=$b} | ConvertTo-Json -Compress"""
        while not self.stop.is_set():
            try:
                out=subprocess.check_output(["powershell.exe","-NoProfile","-NonInteractive","-Command",script],timeout=8,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),stderr=subprocess.DEVNULL)
                data=json.loads(out)
                self.value=f"GPU max engine: {min(100,float(data['load'])):.0f}% | VRAM all adapters: {float(data['bytes'])/1073741824:.2f} GiB"
            except Exception:
                self.value="GPU: счётчики недоступны"
            self.stop.wait(3)

    def close(self):
        self.stop.set()
