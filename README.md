# 绝区零电玩店

极简纯白浅色风 Windows TUI 自动化工具，使用原生 Win32 `SendInput` 与 DXGI（`dxcam`）抓帧、内置本地 PP-OCRv6 模型，安装即用，无需外部一条龙 MCP。

## 已内置功能

- **25 马赫**：全成就自动游玩（5 辆车 30 项成就），内置 23 段赛道片段表与透视跟踪，自动扫描成就页、排局选车、避障拾取并领取「25 马赫」成就奖励。

## 使用方法

1. 在 Windows 10/11 运行 `绝区零电玩店-Setup-0.1.0.exe` 安装。
2. 启动「绝区零电玩店」（因国服《绝区零》以管理员权限运行，程序启动时会请求 UAC 管理员权限）。
3. 将国服《绝区零》完整放在主屏（16:9，至少 1280×720），停在 25 马赫电玩店卡带页、开始游戏页、选车页、成就页或结算页。
4. 在 TUI 中按 `Enter` 启动待命，切回游戏窗口后按 **F9** 开始；按 **F10** 或切离游戏窗口会立即安全停止。

> 自动游玩会接管键鼠并领取 25 马赫成就奖励，请留意游戏账号风险。

## Windows 构建安装包

需安装 Python 3.12+ 与 [Inno Setup 6](https://jrsoftware.org/isinfo.php)（`winget install -e --id JRSoftware.InnoSetup`），然后在仓库根目录双击运行 `build_exe.bat`，或在管理员 PowerShell 中执行：

```powershell
.\.venv-build\Scripts\python.exe -B packaging\build_exe.py
```

输出安装包位于 `dist\绝区零电玩店-Setup-0.1.0.exe`。

## 扩展新电玩小游戏

1. 在 `src/zzz_arcade/games/<game_id>/` 下实现 `ArcadeGame` 子类（定义 `meta` 与 `run(ctx, rounds, reader)`）。
2. 在 `src/zzz_arcade/games/registry.py` 的 `get_games()` 中追加注册，TUI 左侧导航栏会自动显示。
