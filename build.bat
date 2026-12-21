@echo off
rem Builds the Lane bootstrap compiler: one translation unit, one compiler call.
rem   build.bat           debug build   -> bin\lane.exe
rem   build.bat release   optimized build
setlocal

set "MODE=%~1"
if "%MODE%"=="" set "MODE=debug"

set "ROOT=%~dp0"
set "CC="

rem Prefer clang-cl: on PATH, else the default LLVM install location.
where clang-cl >nul 2>nul && set "CC=clang-cl"
if not defined CC if exist "%ProgramFiles%\LLVM\bin\clang-cl.exe" set "CC=%ProgramFiles%\LLVM\bin\clang-cl.exe"
if not defined CC where cl >nul 2>nul && set "CC=cl"
if not defined CC (
    echo error: neither clang-cl nor cl was found.
    echo Install LLVM, or run this from a Visual Studio developer prompt.
    exit /b 1
)

if not exist "%ROOT%bin" mkdir "%ROOT%bin"
if not exist "%ROOT%obj" mkdir "%ROOT%obj"

set "COMMON=/nologo /std:c11 /W4 /WX /D_CRT_SECURE_NO_WARNINGS /Fo"%ROOT%obj\\" /Fd"%ROOT%obj\\" /Fe"%ROOT%bin\lane.exe""
if /i "%MODE%"=="release" (
    set "FLAGS=/O2 /DNDEBUG /Zi"
) else (
    set "FLAGS=/Od /Zi /DLANE_DEBUG=1"
)

rem The GPU runtime needs the Vulkan headers (from the Vulkan SDK); without them
rem lane.exe builds without GPU support. vulkan-1.dll is loaded at run time.
set "VK="
if defined VULKAN_SDK if exist "%VULKAN_SDK%\Include\vulkan\vulkan.h" set VK=/I"%VULKAN_SDK%\Include" /DLANE_HAVE_VULKAN

set "EXTRA="
echo %CC% | findstr /i "clang-cl" >nul && set "EXTRA=-fuse-ld=lld -Wno-unused-function"

"%CC%" %COMMON% %FLAGS% %EXTRA% %VK% "%ROOT%compiler\main.c" /link /DEBUG /INCREMENTAL:NO /STACK:0x4000000 /NODEFAULTLIB:libucrt.lib ucrt.lib
if errorlevel 1 exit /b 1
rem The CPU runtime Lane executables link against (lane build): optimized; static vcruntime, and the
rem Universal CRT from Windows (ucrtbase.dll) for lane.exe and the executables alike (the same math).
"%CC%" /nologo /std:c11 /W4 /WX /D_CRT_SECURE_NO_WARNINGS /c /MT /O2 /Z7 %EXTRA% "%ROOT%runtime\cpu\lane_cpu.c" /Fo"%ROOT%bin\lane_cpu.obj"
if errorlevel 1 exit /b 1
echo built bin\lane.exe (%MODE%)
