@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
    echo Khong tim thay .venv. Hay tao moi truong ao va cai requirements.txt truoc.
    pause
    exit /b 1
)
".venv\Scripts\streamlit.exe" run app_local.py
