@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
python cnc_arrow_control.py
pause
