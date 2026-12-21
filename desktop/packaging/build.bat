@echo off
setlocal
cd /d "%~dp0.."
python packaging\build.py
exit /b %errorlevel%
