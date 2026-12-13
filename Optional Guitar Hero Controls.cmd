@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run 1 Setup.cmd first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" stage-tour/install_mod.py --controls
if errorlevel 1 pause
