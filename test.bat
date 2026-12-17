@echo off
rem Builds the compiler and runs every test:
rem   1. tests\parse\ and tests\check\ files must produce exactly the diagnostics
rem      named in their "// expect:" comments (parse tests stop after parsing)
rem   2. examples\ and std\ must check with no diagnostics
rem   3. test blocks in tests\run\ and examples\ must pass in the interpreter at
rem      lane counts 4, 8, 16 and 64
rem   4. the particles project's manifest (project.lane) must evaluate and check
rem   5. "// explain:" comments in tests\explain\ must match what lane explain finds
setlocal
set "ROOT=%~dp0"

call "%ROOT%build.bat" %1 || exit /b 1

"%ROOT%bin\lane.exe" check --expect --parse-only "%ROOT%tests\parse" || exit /b 1
"%ROOT%bin\lane.exe" check --expect "%ROOT%tests\check" || exit /b 1
"%ROOT%bin\lane.exe" check "%ROOT%examples" "%ROOT%std" || exit /b 1
"%ROOT%bin\lane.exe" test "%ROOT%tests\run" "%ROOT%examples" || exit /b 1
"%ROOT%bin\lane.exe" build "%ROOT%examples\particles" || exit /b 1
"%ROOT%bin\lane.exe" explain --expect "%ROOT%tests\explain" || exit /b 1
echo all tests passed
