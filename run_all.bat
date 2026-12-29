@echo off
cd /d "%~dp0"
set CFG=tapiola_otaniemi_keilaniemi.toml
set VIEWER=..\Godot_projects\tapio-ota-viewer

echo === roader ===
call .venv\Scripts\roader -c roader\examples\%CFG% roader_output_v4
if errorlevel 1 goto failed
robocopy roader_output_v4\tiles %VIEWER%\tiles_roader /E /NFL /NDL
if errorlevel 8 goto failed

echo === landcoverer ===
call .venv\Scripts\landcoverer -c landcoverer\examples\%CFG% landcoverer_output_v6
if errorlevel 1 goto failed
robocopy landcoverer_output_v6\tiles %VIEWER%\tiles_landcoverer /E /NFL /NDL
if errorlevel 8 goto failed

echo === wallroofer ===
call wallroofer -c wallroofer\examples\%CFG% -j 13 wallroofer_output_v8
if errorlevel 1 goto failed
robocopy wallroofer_output_v8\tiles %VIEWER%\tiles_wallroofer /E /NFL /NDL
if errorlevel 8 goto failed

echo All three are done.
pause
exit /b 0

:failed
echo Stopped because of an error, see above.
pause
exit /b 1