@echo off
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "CFG=%~1"
if not defined CFG set "CFG=%ROOT%\config\hpf_v1.yaml"
call "%~dp0run_fusion.bat" "%CFG%" || exit /b 1
call "%~dp0run_reconstruction.bat" "%CFG%" || exit /b 1
call "%~dp0run_lovo.bat" "%CFG%" || exit /b 1
for %%I in ("%CFG%") do set "POINT_CFG=%%~dpnI_point%%~xI"
if exist "%POINT_CFG%" (
    call "%~dp0run_point_level.bat" "%POINT_CFG%" || exit /b 1
)
exit /b 0
