@echo off
rem Run the three workflows with the small point-cloud configuration.
call "%~dp0run_all.bat" "%~dp0..\config\hpf_v1_test.yaml"
exit /b %ERRORLEVEL%
