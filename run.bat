@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    call install.bat
    if errorlevel 1 goto fail
)
.venv\Scripts\python.exe setup_model.py || goto fail
.venv\Scripts\python.exe main.py
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo Startup failed. Check the error above.
pause
exit /b 1
