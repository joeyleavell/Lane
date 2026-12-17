@echo off
rem Builds the compiler and runs every test:
rem   1. tests\parse\ and tests\check\ files must produce exactly the diagnostics
rem      named in their "// expect:" comments (parse tests stop after parsing)
rem   2. examples\ and std\ must check with no diagnostics
rem   3. test blocks in tests\run\, tests\spirv\ and examples\ must pass in the
rem      interpreter at lane counts 4, 8, 16 and 64, and every dispatch must also run
rem      as native AVX2 code and match the interpreter bit for bit (lane test --native)
rem   4. the particles project's manifest (project.lane) must evaluate and check
rem   5. "// explain:" comments in tests\explain\ must match what lane explain finds
rem   6. every kernel in tests\spirv\ and the examples must compile to SPIR-V at lane counts
rem      4, 32 and 64, and pass spirv-val (when the Vulkan SDK is on PATH)
rem   7. with a Vulkan GPU: every dispatch in tests\spirv\ and examples\ runs on the GPU too
rem      and must match the interpreter (lane test --gpu)
setlocal
set "ROOT=%~dp0"

call "%ROOT%build.bat" %1 || exit /b 1

"%ROOT%bin\lane.exe" check --expect --parse-only "%ROOT%tests\parse" || exit /b 1
"%ROOT%bin\lane.exe" check --expect "%ROOT%tests\check" || exit /b 1
"%ROOT%bin\lane.exe" check "%ROOT%examples" "%ROOT%std" || exit /b 1
"%ROOT%bin\lane.exe" test "%ROOT%tests\run" "%ROOT%tests\spirv" "%ROOT%examples" || exit /b 1
"%ROOT%bin\lane.exe" test --native "%ROOT%tests\run" "%ROOT%tests\spirv" "%ROOT%examples" || exit /b 1
"%ROOT%bin\lane.exe" build "%ROOT%examples\particles" || exit /b 1
"%ROOT%bin\lane.exe" explain --expect "%ROOT%tests\explain" || exit /b 1

set "SPV=%ROOT%lane-out\test-spirv"
where spirv-val >nul 2>nul
set "HAVE_SPIRV_VAL=%ERRORLEVEL%"
for %%L in (4 32 64) do (
    if exist "%SPV%" rmdir /s /q "%SPV%"
    "%ROOT%bin\lane.exe" spirv --lanes %%L -o "%SPV%" "%ROOT%tests\spirv" "%ROOT%examples\saxpy" "%ROOT%examples\decode" "%ROOT%examples\reduce" "%ROOT%examples\particles" "%ROOT%examples\mandelbrot" "%ROOT%tests\run\textures.lane" >nul || exit /b 1
    if "%HAVE_SPIRV_VAL%"=="0" (
        for %%F in ("%SPV%\*.spv") do spirv-val --target-env vulkan1.3 --scalar-block-layout "%%F" || exit /b 1
    )
)
if "%HAVE_SPIRV_VAL%"=="0" (echo SPIR-V: all kernels valid at lane counts 4, 32, 64) else (echo SPIR-V: spirv-val not found, modules generated but not validated)
"%ROOT%bin\lane.exe" gpu >nul 2>nul
if errorlevel 1 (
    echo GPU: no Vulkan GPU, skipping lane test --gpu
) else (
    "%ROOT%bin\lane.exe" test --gpu "%ROOT%tests\spirv" "%ROOT%tests\run\textures.lane" "%ROOT%examples" || exit /b 1
)
echo all tests passed
