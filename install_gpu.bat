@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    call install.bat
    if errorlevel 1 goto fail
)
.venv\Scripts\python.exe setup_model.py || goto fail
.venv\Scripts\python -m pip install onnxruntime-directml || goto fail
.venv\Scripts\python setup_gpu.py || goto fail
exit /b 0
:fail
pause
exit /b 1
