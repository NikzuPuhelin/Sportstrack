@echo off
rem Install or update the Sportstrack backend on this server, as a service other computers use: double-click this file.
rem It asks for administrator rights.  Options go to Install-SportstrackServer.ps1, for example:
rem   Install-SportstrackServer.cmd -Port 8765 -SessionsDir D:\Sportstrack\sessions -Yes
rem   Install-SportstrackServer.cmd -Uninstall
setlocal
set "options=%*"
if "%~1"=="" set "options=-Pause"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0Install-SportstrackServer.ps1" %options%
exit /b %ERRORLEVEL%
