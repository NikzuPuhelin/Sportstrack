@echo off
rem Build the Sportstrack Windows installer, an .msi in the dist folder: double-click this file.
rem Options go to build-installer.ps1:  -NoModels  -Test  -Yes
setlocal
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-installer.ps1" %*
set "code=%ERRORLEVEL%"
rem Double-clicked (no options), the window would close at once: keep it open to read.
if "%~1"=="" pause
exit /b %code%
