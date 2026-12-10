@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" play3d.py --stage inbound --model models/inbound.zip --seed 130000
if errorlevel 1 pause
