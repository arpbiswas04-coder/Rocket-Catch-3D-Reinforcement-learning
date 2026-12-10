@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" play3d.py --stage distant --model models/inbound.zip --seed 150000
if errorlevel 1 pause
