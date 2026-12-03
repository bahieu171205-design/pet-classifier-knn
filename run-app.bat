@echo off
cd /d "%~dp0"
python app.py
if errorlevel 1 (
    echo Cai dat thu vien: pip install -r requirements.txt
    pause
)
