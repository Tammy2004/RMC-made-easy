@echo off
rem Double-click to start the RMC Workflow app (Windows).
cd /d "%~dp0"
python -m rmcgui
if errorlevel 1 pause
