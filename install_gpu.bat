@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe call install.bat
.venv\Scripts\python -m pip install onnxruntime-directml || goto fail
.venv\Scripts\python setup_gpu.py || goto fail
exit /b 0
:fail
pause
exit /b 1
