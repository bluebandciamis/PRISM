@echo off
title PRISM Desktop Prototype
cd /d "%~dp0"
"%LOCALAPPDATA%\prism-venv\Scripts\python.exe" main.py %*
if errorlevel 1 pause
