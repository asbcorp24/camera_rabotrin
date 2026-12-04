@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv || goto fail
.venv\Scripts\python -m pip install -r requirements.txt || goto fail
.venv\Scripts\python setup_model.py || goto fail
exit /b 0
:fail
pause
exit /b 1
