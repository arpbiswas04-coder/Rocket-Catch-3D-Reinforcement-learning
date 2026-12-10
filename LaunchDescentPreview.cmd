@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" play3d.py --stage distant --reference
if errorlevel 1 pause
