@echo off
cd /d "%~dp0"
set CFG=tapiola_otaniemi_keilaniemi.toml

echo === roader ===
call .venv\Scripts\roader -c roader\examples\%CFG% roader_output_v4
if errorlevel 1 goto failed

echo === landcoverer ===
call .venv\Scripts\landcoverer -c landcoverer\examples\%CFG% landcoverer_output_v6
if errorlevel 1 goto failed

echo === wallroofer ===
call wallroofer -c wallroofer\examples\%CFG% -j 13 wallroofer_output_v8
if errorlevel 1 goto failed

echo All three are done.
pause
exit /b 0

:failed
echo Stopped because of an error, see above.
pause
exit /b 1