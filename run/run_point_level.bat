@echo off
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
rem 点级留一视角精度与栅格化多尺度精度：03 步（点级支撑，随机 25%% 的 10 m 分块）→ lovo\point_level.py
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "CFG=%~1"
if "%CFG%"=="" set "CFG=%ROOT%\config\hpf_v1_point.yaml"
set "PY="
if defined HPF_PYTHON if exist "%HPF_PYTHON%" set "PY=%HPF_PYTHON%"
if not defined PY for %%I in (python.exe) do if not "%%~$PATH:I"=="" set "PY=%%~$PATH:I"
echo 点级配置：%CFG%
"%PY%" "%ROOT%\fusion\scripts\03_build_observations.py" --config "%CFG%" || goto :err
"%PY%" "%ROOT%\lovo\point_level.py" --config "%CFG%" || goto :err
exit /b 0
:err
echo Failed.
exit /b 1
