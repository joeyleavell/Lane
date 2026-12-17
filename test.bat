@echo off
rem Builds the compiler and runs every test:
rem   1. tests\  files must produce exactly the diagnostics named in their "// expect:" comments
rem   2. examples\ must check with no diagnostics
setlocal
set "ROOT=%~dp0"

call "%ROOT%build.bat" %1 || exit /b 1

"%ROOT%bin\lane.exe" check --expect "%ROOT%tests" || exit /b 1
"%ROOT%bin\lane.exe" check "%ROOT%examples" || exit /b 1
echo all tests passed
