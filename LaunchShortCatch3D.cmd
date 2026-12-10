@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" play3d.py --stage catch --model models/short-catch.zip
if errorlevel 1 pause
