@echo off
setlocal
chcp 65001 >nul

cd /d "%~dp0"
echo ============================================================
echo   ZZZ Arcade - build the Windows installer
echo ============================================================
echo.

set "PY_CMD="
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.12"
    if not defined PY_CMD (
        py -3 -c "import sys; assert sys.version_info >= (3, 12)" >nul 2>nul && set "PY_CMD=py -3"
    )
)
if not defined PY_CMD (
    where python >nul 2>nul
    if not errorlevel 1 (
        python -c "import sys; assert sys.version_info >= (3, 12)" >nul 2>nul && set "PY_CMD=python"
    )
)

if not defined PY_CMD (
    echo [Error] Python 3.12+ not found. Install Python 3.12 and try again.
    pause
    exit /b 1
)

for %%T in (node.exe npm.cmd) do (
    where %%T >nul 2>nul
    if errorlevel 1 (
        echo [Error] %%T not found. Install Node.js and npm and make sure they are in PATH.
        pause
        exit /b 1
    )
)

echo [1/4] Using interpreter: %PY_CMD%
if not exist ".venv-build\Scripts\python.exe" (
    echo [2/4] Creating the build environment .venv-build ...
    %PY_CMD% -m venv .venv-build
    if errorlevel 1 (
        echo [Error] Could not create the virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/4] Reusing the existing build environment .venv-build
)

echo [3/4] Installing runtime and build dependencies...
".venv-build\Scripts\python.exe" -m pip install --upgrade pip
".venv-build\Scripts\python.exe" -m pip install -e ".[windows,build]"
if errorlevel 1 (
    echo [Error] Installing dependencies failed. Check the network and the Python version.
    pause
    exit /b 1
)

echo [4/4] Running tests and building the Windows installer...
".venv-build\Scripts\python.exe" packaging\build_exe.py
if errorlevel 1 (
    echo [Error] Build failed. See the errors above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Build finished. The installer is in the dist directory.
echo ============================================================
explorer "%cd%\dist"
pause
