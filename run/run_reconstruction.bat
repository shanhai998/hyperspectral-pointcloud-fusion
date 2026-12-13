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
"%PY%" "%ROOT%\reconstruction\reconstruct.py" --config "%CFG%" || (echo Failed. & exit /b 1)
