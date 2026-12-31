@echo off
cd /d "%~dp0"
set CFG=examples\tapiola_otaniemi_keilaniemi.toml

rem Your edits to single roads, forests and buildings, from the output folders of the old tile names
if not exist roader_output_v5\roads if exist roader_output_v4\roads xcopy /e /i /q roader_output_v4\roads roader_output_v5\roads
if not exist landcoverer_output_v7\areas if exist landcoverer_output_v6\areas xcopy /e /i /q landcoverer_output_v6\areas landcoverer_output_v7\areas
if not exist wallroofer_output_v9\buildings if exist wallroofer_output_v8\buildings xcopy /e /i /q wallroofer_output_v8\buildings wallroofer_output_v9\buildings

echo === roader ===
call .venv\Scripts\roader -c %CFG%
if errorlevel 1 goto failed

echo === landcoverer ===
call .venv\Scripts\landcoverer -c %CFG%
if errorlevel 1 goto failed

echo === wallroofer ===
call wallroofer -c %CFG% -j 13
if errorlevel 1 goto failed

echo All three are done.
pause
exit /b 0

:failed
echo Stopped because of an error, see above.
pause
exit /b 1
