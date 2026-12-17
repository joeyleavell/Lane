@echo off
rem Builds the compiler and runs every test:
rem   1. tests\parse\ and tests\check\ files must produce exactly the diagnostics
rem      named in their "// expect:" comments (parse tests stop after parsing)
rem   2. examples\ and std\ must check with no diagnostics
setlocal
set "ROOT=%~dp0"

call "%ROOT%build.bat" %1 || exit /b 1

"%ROOT%bin\lane.exe" check --expect --parse-only "%ROOT%tests\parse" || exit /b 1
"%ROOT%bin\lane.exe" check --expect "%ROOT%tests\check" || exit /b 1
"%ROOT%bin\lane.exe" check "%ROOT%examples" "%ROOT%std" || exit /b 1
echo all tests passed
