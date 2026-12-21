@echo off
setlocal
cd /d "%~dp0.."
python packaging\build_installer.py %*
exit /b %errorlevel%
