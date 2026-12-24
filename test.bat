@echo off
rem Builds the compiler and runs every test:
rem   1. tests\parse\ and tests\check\ files must produce exactly the diagnostics
rem      named in their "// expect:" comments (parse tests stop after parsing)
rem   2. examples\ and std\ must check with no diagnostics
rem   3. test blocks in tests\run\, tests\spirv\ and examples\ must pass in the
rem      interpreter at lane counts 4, 8, 16 and 64, and every dispatch must also run
rem      as native AVX2 code and match the interpreter bit for bit (lane test --native),
rem      with and without register allocation
rem   4. the particles project's manifest (project.lane) must evaluate and check
rem   5. "// explain:" comments in tests\explain\ must match what lane explain finds, and
rem      lane fmt must format tests\fmt\*.in as the .lane files of their names
rem   6. every kernel in tests\spirv\ and the examples must compile to SPIR-V at lane counts
rem      4, 32 and 64, and pass spirv-val (when the Vulkan SDK is on PATH)
rem   7. executables: tests\exe\* and examples\stats build with lane build, and each
rem      executable prints exactly what lane run prints and exits with the same code
rem   8. with a Vulkan GPU: every dispatch in tests\spirv\ and examples\ runs on the GPU too
rem      and must match the interpreter (lane test --gpu); std.vk programs (tests\exe\vkinfo,
rem      the ray tracer's --gpu-check) and std.gpu programs (tests\exe\gpu_api, tests\exe\gpu_rays, tests\exe\gpu_stages: vertex
rem      and fragment stages) run as executables and
rem      under lane run
rem   9. release builds (lane build --release: the LLVM backend): every dispatch of step 3
rem      runs as LLVM-compiled code and must match the interpreter bit for bit
rem      (lane test --native --release), and the executables of steps 7 and 8, the ray
rem      tracer's image, the stack overflow report and the PDB are checked again as release
rem      builds; tests\exe\library's host must call its DLL the same way whichever backend
rem      built each of the two
setlocal
set "ROOT=%~dp0"

call "%ROOT%build.bat" %1 || exit /b 1

"%ROOT%bin\lane.exe" check --expect --parse-only "%ROOT%tests\parse" || exit /b 1
"%ROOT%bin\lane.exe" check --expect "%ROOT%tests\check" || exit /b 1
"%ROOT%bin\lane.exe" check "%ROOT%examples" "%ROOT%std" || exit /b 1
"%ROOT%bin\lane.exe" test "%ROOT%tests\run" "%ROOT%tests\spirv" "%ROOT%examples" || exit /b 1
"%ROOT%bin\lane.exe" test --native "%ROOT%tests\run" "%ROOT%tests\spirv" "%ROOT%examples" || exit /b 1
"%ROOT%bin\lane.exe" test --native --opt "%ROOT%tests\run" "%ROOT%tests\spirv" "%ROOT%examples" >nul || (echo lane test --native fails through the optimizing backend ^(--opt^) & exit /b 1)
"%ROOT%bin\lane.exe" test --native --release "%ROOT%tests\run" "%ROOT%tests\spirv" "%ROOT%examples" >nul || (echo lane test --native fails through LLVM ^(--release^) & exit /b 1)
echo LLVM: every dispatch matches the interpreter as release code ^(lane test --native --release^)
set "LANE_NO_REGALLOC=1"
"%ROOT%bin\lane.exe" test --native "%ROOT%tests\run" "%ROOT%tests\spirv" "%ROOT%examples" >nul || (echo lane test --native fails without register allocation & exit /b 1)
set "LANE_NO_REGALLOC="
"%ROOT%bin\lane.exe" build "%ROOT%examples\particles" || exit /b 1
"%ROOT%bin\lane.exe" explain --expect "%ROOT%tests\explain" || exit /b 1
call :fmt_check || exit /b 1

set "SPV=%ROOT%lane-out\test-spirv"
where spirv-val >nul 2>nul
set "HAVE_SPIRV_VAL=%ERRORLEVEL%"
for %%L in (4 32 64) do (
    if exist "%SPV%" rmdir /s /q "%SPV%"
    "%ROOT%bin\lane.exe" spirv --lanes %%L -o "%SPV%" "%ROOT%tests\spirv" "%ROOT%examples\saxpy" "%ROOT%examples\decode" "%ROOT%examples\reduce" "%ROOT%examples\particles" "%ROOT%examples\mandelbrot" "%ROOT%tests\run\textures.lane" "%ROOT%tests\run\unions.lane" >nul || exit /b 1
    if "%HAVE_SPIRV_VAL%"=="0" (
        for %%F in ("%SPV%\*.spv") do spirv-val --target-env vulkan1.3 --scalar-block-layout "%%F" || exit /b 1
    )
)
call :handles_check || exit /b 1
if "%HAVE_SPIRV_VAL%"=="0" (echo SPIR-V: all kernels valid at lane counts 4, 32, 64) else (echo SPIR-V: spirv-val not found, modules generated but not validated)
for %%P in ("%ROOT%tests\exe\features" "%ROOT%tests\exe\bounds" "%ROOT%tests\exe\many_failures" "%ROOT%tests\exe\strings" "%ROOT%tests\exe\ffi" "%ROOT%tests\exe\lang" "%ROOT%tests\exe\calls" "%ROOT%tests\exe\many_functions" "%ROOT%examples\stats") do (
    call :exe_check "%%~P" || exit /b 1
)
call :args_check || exit /b 1
call :image_check || exit /b 1
call :crash_check || exit /b 1
set "PDBUTIL="
where llvm-pdbutil >nul 2>nul && set "PDBUTIL=llvm-pdbutil"
if not defined PDBUTIL if exist "%ProgramFiles%\LLVM\bin\llvm-pdbutil.exe" set "PDBUTIL=%ProgramFiles%\LLVM\bin\llvm-pdbutil.exe"
if defined PDBUTIL (call :pdb_check || exit /b 1) else (echo debug info: llvm-pdbutil not found, PDB not checked)
"%ROOT%bin\lane.exe" gpu >nul 2>nul
if errorlevel 1 (
    echo GPU: no Vulkan GPU, skipping lane test --gpu
) else (
    "%ROOT%bin\lane.exe" test --gpu "%ROOT%tests\spirv" "%ROOT%tests\run\textures.lane" "%ROOT%tests\run\unions.lane" "%ROOT%examples" || exit /b 1
    call :exe_check "%ROOT%tests\exe\vkinfo" || exit /b 1
    call :exe_check "%ROOT%tests\exe\gpu_api" || exit /b 1
    call :exe_check "%ROOT%tests\exe\gpu_stages" || exit /b 1
    call :exe_check "%ROOT%tests\exe\gpu_rays" || exit /b 1
    call :vulkan_check || exit /b 1
)
call :release_checks || exit /b 1
echo all tests passed
exit /b 0

rem Step 9: the executables again, built by lane build --release (LLVM), and the library.
:release_checks
set "BUILD=--release"
set "LABEL= (release)"
for %%P in ("%ROOT%tests\exe\features" "%ROOT%tests\exe\bounds" "%ROOT%tests\exe\many_failures" "%ROOT%tests\exe\strings" "%ROOT%tests\exe\ffi" "%ROOT%tests\exe\lang" "%ROOT%tests\exe\calls" "%ROOT%tests\exe\many_functions" "%ROOT%examples\stats") do (
    call :exe_check "%%~P" || exit /b 1
)
call :args_check || exit /b 1
call :image_check || exit /b 1
call :crash_check || exit /b 1
if defined PDBUTIL (call :pdb_check_release || exit /b 1)
"%ROOT%bin\lane.exe" gpu >nul 2>nul
if not errorlevel 1 (
    call :exe_check "%ROOT%tests\exe\vkinfo" || exit /b 1
    call :exe_check "%ROOT%tests\exe\gpu_api" || exit /b 1
    call :exe_check "%ROOT%tests\exe\gpu_stages" || exit /b 1
    call :exe_check "%ROOT%tests\exe\gpu_rays" || exit /b 1
    call :vulkan_check || exit /b 1
)
set "BUILD="
set "LABEL="
call :library_check || exit /b 1
exit /b 0

rem tests\exe\library: its host calls the DLL's exports through std.lib. Development and
rem release builds of each, and each host with the other's DLL, must print the same.
:library_check
set "P=%ROOT%tests\exe\library"
set "L=%P%\lane-out"
"%ROOT%bin\lane.exe" build "%P%" >nul || (echo lane build %P% failed & exit /b 1)
copy /y "%L%\plugin\plugin.dll" "%L%\plugin-dev.dll" >nul
copy /y "%L%\library\library.exe" "%L%\library-dev.exe" >nul
"%ROOT%bin\lane.exe" build --release "%P%" >nul || (echo lane build --release %P% failed & exit /b 1)
"%L%\library-dev.exe" "%L%\plugin-dev.dll" > "%L%\dev.txt" 2>&1 || (echo library: the development host fails & exit /b 1)
"%L%\library\library.exe" "%L%\plugin\plugin.dll" > "%L%\release.txt" 2>&1 || (echo library: the release host fails & exit /b 1)
"%L%\library-dev.exe" "%L%\plugin\plugin.dll" > "%L%\mixed1.txt" 2>&1 || (echo library: the development host fails with the release DLL & exit /b 1)
"%L%\library\library.exe" "%L%\plugin-dev.dll" > "%L%\mixed2.txt" 2>&1 || (echo library: the release host fails with the development DLL & exit /b 1)
for %%F in (release mixed1 mixed2) do (
    fc /b "%L%\dev.txt" "%L%\%%F.txt" >nul || (echo library: %%F.txt differs from dev.txt & exit /b 1)
)
findstr /c:"mix: 3 2 1.48219694e-23" "%L%\dev.txt" >nul || (echo library: mix gives the wrong result & exit /b 1)
findstr /c:"sum_big: 1603" "%L%\dev.txt" >nul || (echo library: a struct by value comes back wrong & exit /b 1)
findstr /c:"apply: 63" "%L%\dev.txt" >nul || (echo library: a function value from the host goes wrong & exit /b 1)
findstr /c:"kept over a call: 59954 1.5 2.5 3.5 4.5 5.5 6.5 7.5 8.5 9.5 10.5" "%L%\dev.txt" >nul || (echo library: the host's values are lost over a call & exit /b 1)
findstr /c:"kept over a callback: 52614 2.5 3.5 4.5 5.5 6.5 7.5 8.5 9.5 10.5 11.5" "%L%\dev.txt" >nul || (echo library: the host's values are lost over a C callback & exit /b 1)
echo exe: library loads its DLL through std.lib, built by either backend and mixed
exit /b 0

rem The ray tracer through explicit Vulkan (std.vk): the executable and lane run
rem render on the GPU, and the image must match the CPU's within rounding.
:vulkan_check
set "P=%ROOT%examples\raytracer"
"%P%\lane-out\raytracer\raytracer.exe" "%P%\scenes\spheres.scene" "%P%\lane-out\gpu.ppm" 64 36 2 --gpu-check >nul
if errorlevel 1 (echo raytracer --gpu-check: the executable's GPU image differs from the CPU's & exit /b 1)
"%ROOT%bin\lane.exe" run "%P%" -- "%P%\scenes\spheres.scene" "%P%\lane-out\gpu.ppm" 64 36 2 --gpu-check >nul
if errorlevel 1 (echo raytracer --gpu-check: under lane run, the GPU image differs from the CPU's & exit /b 1)
echo Vulkan: the ray tracer renders on the GPU through std.vk and matches the CPU (executable and lane run)
exit /b 0

rem Builds the project in %1, then runs its executable and lane run: the output
rem (stdout and stderr) and the exit code must be the same.
:exe_check
set "P=%~1"
set "N=%~n1"
"%ROOT%bin\lane.exe" build %BUILD% "%P%" >nul
if errorlevel 1 (echo lane build %BUILD% %P% failed & exit /b 1)
"%ROOT%bin\lane.exe" run "%P%" > "%P%\lane-out\run.txt" 2>&1
set "RC1=%ERRORLEVEL%"
"%P%\lane-out\%N%\%N%.exe" > "%P%\lane-out\exe.txt" 2>&1
set "RC2=%ERRORLEVEL%"
fc /b "%P%\lane-out\run.txt" "%P%\lane-out\exe.txt" >nul
if errorlevel 1 (echo %N%: the executable and lane run print different output & exit /b 1)
if not "%RC1%"=="%RC2%" (echo %N%: the executable exits with %RC2%, lane run with %RC1% & exit /b 1)
echo exe: %N% prints what lane run prints, exit code %RC2%%LABEL%
exit /b 0

rem tests\exe\files uses std.fs and std.os: run with arguments (one not ASCII) and an
rem environment variable, the executable and lane run must print the same.
:args_check
rem UTF-8 for the arguments (restored after: the code page outlives the script)
for /f "tokens=2 delims=:." %%c in ('chcp') do set "OLDCP=%%c"
chcp 65001 >nul
set "P=%ROOT%tests\exe\files"
"%ROOT%bin\lane.exe" build %BUILD% "%P%" >nul
if errorlevel 1 (echo lane build %P% failed & exit /b 1)
set "LANE_FILES_TEST=from the environment"
"%P%\lane-out\files\files.exe" "%P%\lane-out" alpha βeta gamma > "%P%\lane-out\exe.txt" 2>&1
set "RC2=%ERRORLEVEL%"
"%ROOT%bin\lane.exe" run "%P%" -- "%P%\lane-out" alpha βeta gamma > "%P%\lane-out\run.txt" 2>&1
set "RC1=%ERRORLEVEL%"
set "LANE_FILES_TEST="
set "NAMED=yes"
if not exist "%P%\lane-out\wörds.txt" set "NAMED=no"
chcp %OLDCP% >nul
if "%NAMED%"=="no" (echo files: no file named words.txt with an o-umlaut: UTF-8 names are not converted & exit /b 1)
fc /b "%P%\lane-out\run.txt" "%P%\lane-out\exe.txt" >nul
if errorlevel 1 (echo files: the executable and lane run print different output & exit /b 1)
if not "%RC1%"=="0" (echo files: exit code %RC1% & exit /b 1)
if not "%RC2%"=="0" (echo files: the executable exits with %RC2% & exit /b 1)
findstr /c:"same as written: yes" "%P%\lane-out\exe.txt" >nul || (echo files: the file did not read back as written & exit /b 1)
echo exe: files reads and writes files, with arguments, as lane run does%LABEL%
exit /b 0

rem examples\raytracer renders a small image as an executable and with lane run:
rem the two files must be the same, byte for byte.
:image_check
set "P=%ROOT%examples\raytracer"
"%ROOT%bin\lane.exe" build %BUILD% "%P%" >nul
if errorlevel 1 (echo lane build %P% failed & exit /b 1)
"%P%\lane-out\raytracer\raytracer.exe" "%P%\scenes\spheres.scene" "%P%\lane-out\exe.ppm" 64 36 2 >nul
if errorlevel 1 (echo raytracer: the executable failed & exit /b 1)
"%ROOT%bin\lane.exe" run "%P%" -- "%P%\scenes\spheres.scene" "%P%\lane-out\run.ppm" 64 36 2 >nul
if errorlevel 1 (echo raytracer: lane run failed & exit /b 1)
fc /b "%P%\lane-out\exe.ppm" "%P%\lane-out\run.ppm" >nul
if errorlevel 1 (echo raytracer: the executable and lane run render different images & exit /b 1)
echo exe: raytracer renders the same image as lane run%LABEL%
exit /b 0

rem tests\exe\overflow recurses until its stack overflows: the executable must
rem report it with a backtrace of Lane functions and lines (debug info).
:crash_check
set "P=%ROOT%tests\exe\overflow"
"%ROOT%bin\lane.exe" build %BUILD% "%P%" >nul
if errorlevel 1 (echo lane build %P% failed & exit /b 1)
"%P%\lane-out\overflow\overflow.exe" > "%P%\lane-out\exe.txt" 2>&1
if not "%ERRORLEVEL%"=="101" (echo overflow: the executable should exit with 101 & exit /b 1)
findstr /c:"error: stack overflow" "%P%\lane-out\exe.txt" >nul || (echo overflow: no stack overflow report & exit /b 1)
rem (A release build inlines descend into depth.)
set "FRAME=at overflow\.descend (.*main\.lane:15)"
if defined BUILD set "FRAME=at overflow\.de[a-z]* (.*main\.lane:1[05])"
findstr /r /c:"%FRAME%" "%P%\lane-out\exe.txt" >nul || (echo overflow: no Lane frame with its line & exit /b 1)
findstr /r /c:"at overflow\.main (.*main\.lane:21)" "%P%\lane-out\exe.txt" >nul || (echo overflow: main is not at the bottom of the backtrace & exit /b 1)
echo exe: overflow reports a stack overflow with a Lane backtrace%LABEL%
exit /b 0

rem lane fmt: each tests\fmt\*.in formats to the .lane file of its name, and that file
rem formats to itself.
:handles_check
rem Texture handles of lanes that are off (tests\spirv\texture_handles.lane), read in the SPIR-V: a
rem GPU that gets a bad one resets, so no test draws with one.
where spirv-dis >nul 2>nul || (echo texture handles: spirv-dis not found, not checked & exit /b 0)
for %%S in (implicit explicit loaded passed gathered returned read_before unproven uniform whole) do spirv-dis --no-color "%SPV%\handle_%%S.spv" > "%SPV%\handle_%%S.txt" || exit /b 1
for %%S in (implicit passed gathered returned) do findstr "OpGroupNonUniformBroadcast" "%SPV%\handle_%%S.txt" >nul || (echo texture handles: sample takes the handle of a lane that is off in handle_%%S & exit /b 1)
findstr "OpBranchConditional" "%SPV%\handle_explicit.txt" >nul || (echo texture handles: sample_lod runs on lanes that are off & exit /b 1)
rem handle_loaded: as branches the read and the sample are inside the one if; under masks (LANE_GPU_MASKED) each has a guard.
powershell -NoProfile -Command "if (([regex]::Matches((Get-Content -Raw '%SPV%\handle_loaded.txt'), 'OpBranchConditional')).Count -ne 1) { exit 1 }" || (echo texture handles: a handle read inside an if is not used there alone & exit /b 1)
set "LANE_GPU_MASKED=1"
"%ROOT%bin\lane.exe" spirv --lanes 64 -o "%SPV%\masked" "%ROOT%tests\spirv\texture_handles.lane" >nul || exit /b 1
set "LANE_GPU_MASKED="
spirv-dis --no-color "%SPV%\masked\handle_loaded.spv" > "%SPV%\masked\handle_loaded.txt" || exit /b 1
powershell -NoProfile -Command "if (([regex]::Matches((Get-Content -Raw '%SPV%\masked\handle_loaded.txt'), 'OpBranchConditional')).Count -ne 2) { exit 1 }" || (echo texture handles: a handle read under a mask is used on lanes that are off & exit /b 1)
spirv-dis --no-color "%SPV%\masked\handle_unproven.spv" > "%SPV%\masked\handle_unproven.txt" || exit /b 1
powershell -NoProfile -Command "if (([regex]::Matches((Get-Content -Raw '%SPV%\masked\handle_unproven.txt'), 'OpBranchConditional')).Count -ne 5) { exit 1 }" || (echo texture handles: a load that may be invalid is made by lanes that are off & exit /b 1)
for %%S in (read_before uniform whole) do findstr "OpBranchConditional OpGroupNonUniform" "%SPV%\handle_%%S.txt" >nul && (echo texture handles: a guard that is not needed in handle_%%S & exit /b 1)
echo texture handles: lanes that are off use none of their own, and nothing else is guarded
exit /b 0

:fmt_check
if not exist "%ROOT%lane-out" mkdir "%ROOT%lane-out"
for %%F in ("%ROOT%tests\fmt\*.in") do (
    "%ROOT%bin\lane.exe" fmt --stdout "%%F" > "%ROOT%lane-out\fmt.txt" || (echo lane fmt failed on %%~nxF & exit /b 1)
    fc /b "%ROOT%lane-out\fmt.txt" "%%~dpnF.lane" >nul || (echo lane fmt: %%~nxF does not format as %%~nF.lane & exit /b 1)
    "%ROOT%bin\lane.exe" fmt --check "%%~dpnF.lane" >nul || (echo lane fmt: formatting %%~nF.lane changes it & exit /b 1)
)
echo lane fmt: tests\fmt formats as expected, and the expected text is stable
exit /b 0

rem The features executable's PDB names fib and describes its parameter n.
:pdb_check
set "D=%ROOT%tests\exe\features\lane-out"
"%PDBUTIL%" dump -symbols "%D%\features\features.pdb" > "%D%\pdb.txt"
if errorlevel 1 (echo debug info: llvm-pdbutil could not read features.pdb & exit /b 1)
findstr /c:"`features.fib`" "%D%\pdb.txt" >nul || (echo debug info: no symbol for features.fib & exit /b 1)
"%PDBUTIL%" dump -l "%D%\features\features.pdb" | findstr /c:"features\main.lane" >nul || (echo debug info: features.pdb has no lines for main.lane & exit /b 1)
rem Locals: lane build --debug (a plain build describes functions and lines only).
"%ROOT%bin\lane.exe" build --debug "%ROOT%tests\exe\features" >nul || exit /b 1
"%PDBUTIL%" dump -symbols "%D%\features\features.pdb" > "%D%\pdb.txt"
powershell -NoProfile -Command "if ((Get-Content '%D%\pdb.txt' -Raw) -notmatch '(?s)`features\.fib`.{0,800}?S_LOCAL \[size = \d+\] `n`.{0,200}?S_DEFRANGE_REGISTER') { exit 1 }" || (echo debug info: features.fib has no local n with a location & exit /b 1)
echo debug info: features.pdb has functions and lines, and locals with --debug
exit /b 0

rem A release build's PDB (from LLVM's CodeView) also names fib and has main.lane's lines.
:pdb_check_release
set "D=%ROOT%tests\exe\features\lane-out"
"%PDBUTIL%" dump -symbols "%D%\features\features.pdb" > "%D%\pdb.txt"
if errorlevel 1 (echo debug info: llvm-pdbutil could not read the release features.pdb & exit /b 1)
findstr /c:"`features.fib`" "%D%\pdb.txt" >nul || (echo debug info: no symbol for features.fib in the release PDB & exit /b 1)
"%PDBUTIL%" dump -l "%D%\features\features.pdb" | findstr /c:"features\main.lane" >nul || (echo debug info: the release features.pdb has no lines for main.lane & exit /b 1)
echo debug info: the release features.pdb has functions and lines
exit /b 0
