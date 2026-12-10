@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" play3d.py --stage recovery --model models/recovery.zip
if errorlevel 1 pause
