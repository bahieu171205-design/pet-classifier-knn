@echo off
cd /d "%~dp0"
python evaluate.py
if errorlevel 1 (
    echo Cai dat thu vien: pip install -r requirements.txt
    echo Lan dau can data/ va se tao cache dac trung.
    pause
)
