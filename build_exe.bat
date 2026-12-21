@echo off
setlocal
chcp 65001 >nul

cd /d "%~dp0"
echo ============================================================
echo   绝区零电玩店 - Windows 桌面客户端安装包构建脚本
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
    echo [错误] 未检测到 Python 3.12+。请先安装 Python 3.12 后重试。
    pause
    exit /b 1
)

for %%T in (node.exe npm.cmd) do (
    where %%T >nul 2>nul
    if errorlevel 1 (
        echo [错误] 未检测到 %%T。请安装 Node.js 和 npm，并确认已加入 PATH。
        pause
        exit /b 1
    )
)

echo [1/4] 使用解释器: %PY_CMD%
if not exist ".venv-build\Scripts\python.exe" (
    echo [2/4] 创建打包虚拟环境 .venv-build ...
    %PY_CMD% -m venv .venv-build
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败。
        pause
        exit /b 1
    )
) else (
    echo [2/4] 复用已有打包虚拟环境 .venv-build
)

echo [3/4] 安装运行与打包依赖...
".venv-build\Scripts\python.exe" -m pip install --upgrade pip
".venv-build\Scripts\python.exe" -m pip install -e ".[windows,build]"
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络与 Python 版本。
    pause
    exit /b 1
)

echo [4/4] 执行测试并构建 Windows 安装包...
".venv-build\Scripts\python.exe" packaging\build_exe.py
if errorlevel 1 (
    echo [错误] 打包失败，请查看上方报错信息。
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   打包成功！安装包已输出至 dist 目录。
echo ============================================================
explorer "%cd%\dist"
pause
