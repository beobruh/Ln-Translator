@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Khong tim thay .venv. Hay tao moi truong ao va cai requirements.txt truoc.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run auto_translate_app.py --server.port 8502
