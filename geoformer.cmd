@echo off
rem Run the geoformer CLI without activating the virtualenv.
rem Usage:  geoformer.cmd doctor --online
setlocal
set "HERE=%~dp0"
if exist "%HERE%.venv\Scripts\python.exe" (
  "%HERE%.venv\Scripts\python.exe" -m geoformer %*
) else (
  python -m geoformer %*
)
exit /b %ERRORLEVEL%
