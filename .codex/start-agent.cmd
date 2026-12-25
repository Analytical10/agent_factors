@echo off
setlocal
powershell.exe -NoProfile -File "%~dp0agent.ps1"
if errorlevel 1 pause
