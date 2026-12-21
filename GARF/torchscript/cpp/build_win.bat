@echo off
rem GARF C++ 예제 Windows 빌드 (T-018). 사용: build_win.bat <LibTorch 경로> [빌드 폴더]
rem   LibTorch 경로: 공식 libtorch-win-shared-with-deps-2.8.0+cu128 압축을 푼 폴더, 또는 torch 2.8.0+cu128 wheel의 site-packages\torch
setlocal
if "%~1"=="" (echo usage: build_win.bat ^<libtorch_dir^> [build_dir] & exit /b 1)
set TORCH_DIR=%~1
set BUILD_DIR=%~2
if "%BUILD_DIR%"=="" set BUILD_DIR=%~dp0build
set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat
if not exist "%VCVARS%" set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
call "%VCVARS%" >nul || exit /b 1
cmake -S "%~dp0." -B "%BUILD_DIR%" -G "Visual Studio 17 2022" -A x64 -DCMAKE_PREFIX_PATH="%TORCH_DIR%" || exit /b 1
cmake --build "%BUILD_DIR%" --config Release || exit /b 1
echo built %BUILD_DIR%\Release\garf_infer.exe
