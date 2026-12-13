@echo off
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "CFG=%~1"
if "%CFG%"=="" set "CFG=%ROOT%\config\hpf_v1.yaml"
set "PY="
if defined HPF_PYTHON if exist "%HPF_PYTHON%" set "PY=%HPF_PYTHON%"
if not defined PY for %%I in (python.exe) do if not "%%~$PATH:I"=="" set "PY=%%~$PATH:I"
"%PY%" "%ROOT%\fusion\scripts\01_prepare_scenes.py" --config "%CFG%" || goto :err
"%PY%" "%ROOT%\fusion\scripts\02_register_scenes.py" --config "%CFG%" || goto :err
"%PY%" "%ROOT%\fusion\scripts\03_build_observations.py" --config "%CFG%" || goto :err
echo [scene qa] 逐景辐射一致性检查
"%PY%" "%ROOT%\reconstruction\scene_qa.py" --config "%CFG%" --prepare-if-missing || goto :err
"%PY%" "%ROOT%\fusion\scripts\04_fuse_pointcloud.py" --config "%CFG%" || goto :err
exit /b 0
:err
echo Failed.
exit /b 1
