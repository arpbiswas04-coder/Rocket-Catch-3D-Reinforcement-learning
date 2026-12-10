@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" play3d.py --stage approach --model models/approach.zip
if errorlevel 1 pause
