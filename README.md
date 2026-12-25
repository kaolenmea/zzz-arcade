# 绝区零电玩店

简体中文 | [English](README.en.md)

极简纯白浅色风 Windows 桌面自动化工具：Electron 客户端负责界面，Python 后台使用原生 Win32 `SendInput` 与 DXGI（`dxcam`）抓帧、内置本地 PP-OCRv6 模型，安装即用。

## 已内置功能

- **25 马赫**：全成就自动游玩（5 辆车 30 项成就），内置 23 段赛道片段表与透视跟踪，自动扫描成就页、排局选车、避障拾取并领取「25 马赫」成就奖励。
- **蛇对蛇**：全成就自动游玩（30 项成就），实时识别棋盘、敌蛇与道具，按未完成成就调度常规 / 加速 / 缩短模式对局，并自动扫描领取「蛇对蛇」成就奖励。其中「世界之蛇」（单局 3000 万分）通常要打多局。
- **怪奇旅伴**：自动游玩并领取成就（63 项，实机完成 61 项），按未完成成就选主角和难度，战斗中自动躲避、捡取，波次之间自动看货、买旅伴和道具、刷新，并自动扫描领取「怪奇旅伴」成就奖励；快倒下时会退出读档，从上一家商店重来。盒壳、滑滑的难度 5 目前还没有打通过。其中「冥府再临」要用主角咬咬，得先在《噬魂犬3》里跑到 1000 米解锁，可以让程序的噬魂犬3 模块去跑。开新局时会放弃上次没打完的存档，想留着的话先自己打完。
- **噬魂犬3**：自动游玩并领取成就（30 项，实机完成 29 项），实时识别方块、刺、激光、石榴和道具，边推演边往下挖，并自动扫描领取「噬魂犬3」成就奖励。每局深浅差别很大，实机最深 1147 米，「回归冥府」（1000 米）和「地狱漫步」（600 米不死）通常要打多局。「冥卫特权」（同时持有 6 条命）目前还没有打成过。

## 使用方法

1. 从 [GitHub Releases](https://github.com/kaolenmea/zzz-arcade/releases/latest) 下载 `ZZZ-Arcade-Setup-<版本>.exe`，在 Windows 10/11 上运行安装。蛇对蛇、怪奇旅伴和噬魂犬3 需要 CPU 支持 AVX2（Intel 第 4 代酷睿、AMD Ryzen 及以后）。
2. 启动「绝区零电玩店」（因国服《绝区零》以管理员权限运行，程序启动时会请求 UAC 管理员权限）。
3. 在客户端页头选择要游玩的小游戏，将国服《绝区零》完整放在主屏（16:9，至少 1280×720），停在对应游戏支持的起始页面：
   - **25 马赫**：电玩店卡带页、开始游戏页、选车页、成就页或结算页。
   - **蛇对蛇**：电玩店卡带页、开始游戏页、成就页、对局页或结算页。
   - **怪奇旅伴**：电玩店卡带页、开始游戏页、选角页、难度页、成就页、对局页或结算页。
   - **噬魂犬3**：电玩店卡带页、开始游戏页、成就页、对局页或结算页。
4. 右侧「准备情况」三项（管理员权限、OCR 模型、游戏窗口）全部通过后，「开始」按钮才可用；没通过的项会在主卡片里写明怎么解决。游戏窗口每 2 秒自动重新检测。
5. 设好局数上限（默认 80 局，成就全部完成会提前结束），点「开始」进入待命，切回游戏后按 **F9** 开始；按 **F10** 或把游戏切到后台会立即安全停止，也可以在客户端点「停止」或按 `Esc`。
6. 运行中主卡片显示成就与局数进度和当前局信息；底部「运行记录」可展开查看详细日志，「打开日志目录」里有本次会话的 `session.log`。

> 自动游玩会接管键鼠并领取对应小游戏的成就奖励，请留意游戏账号风险。

## 界面语言

界面支持简体中文、English、日本語和한국어。首次启动跟随系统语言，之后可以在页头右侧切换，选择会记住；待命、运行和安装更新时不能切换。

只翻译程序自己的文字，车辆、角色、道具和成就的名字保留中文，方便和游戏画面对照。程序靠识别简体中文画面运行，换界面语言不会让它支持其他语言或其他服务器的游戏客户端。

## 客户端更新

程序启动时在后台检查一次更新，页头右侧显示结果（点击可重新检查）。检查和下载都直接访问 GitHub，不需要登录，会沿用系统代理设置。

页头下方出现「发现新版本 vX.Y.Z」横幅时点「立即更新」：程序下载安装包并核对大小与 SHA-256，然后关闭自身，静默安装完成后自动重新启动（会再次请求 UAC）。运行中不能更新。

一键更新仅支持从安装目录运行的正式安装版；源码运行时只提示有新版本。

## Windows 构建安装包

需安装 Python 3.12+、Node.js 22.12+（`winget install -e --id OpenJS.NodeJS.LTS`）与 [Inno Setup 6](https://jrsoftware.org/isinfo.php)（`winget install -e --id JRSoftware.InnoSetup`），然后在仓库根目录双击运行 `build_exe.bat`，或在 PowerShell 中执行：

```powershell
.\.venv-build\Scripts\python.exe -B packaging\build_exe.py
```

构建依次执行编译蛇对蛇、怪奇旅伴和噬魂犬3 的 C++ 推演库（用 `ziglang` 自带的编译器，无需另装 Visual Studio）、Python 单元测试、客户端 `npm ci` 与 `npm test`、PyInstaller 打包后台并 `--check` 冒烟、electron-builder 打包客户端，最后由 Inno Setup 生成安装包，输出位于 `dist\ZZZ-Arcade-Setup-<版本>.exe`。各产物的目录布局见 [docs/protocol.md](docs/protocol.md)。

## 本地开发

- 架构：`client/` 是 Electron 客户端（electron-vite + React + TypeScript），`src/zzz_arcade/` 是 Python 后台，两者通过 stdin/stdout 上的 JSON Lines 通信，协议见 [docs/protocol.md](docs/protocol.md)。
- 运行客户端：`cd client && npm ci && npm run dev`。开发模式会用 `python -m zzz_arcade.backend` 启动源码后台，可用环境变量 `ZZZ_ARCADE_PYTHON` 指定解释器（例如 `.venv-build\Scripts\python.exe`）。
- 蛇对蛇的决策、怪奇旅伴的走位和噬魂犬3 的下挖由 C++ 推演库完成（源码在 `src/zzz_arcade/games/` 下 `snake`、`brigade`、`hound` 各自的 `native/`，编译产物不入库）。首次运行后台或 Python 测试前，以及改动 C++ 源码后，执行 `pip install ziglang && python packaging/build_native.py`。
- Python 测试：`PYTHONPATH=src python -B -m unittest discover -s tests`。图像识别相关的测试要读 `tests/testdata/` 里的游戏截图；截图带账号信息，不入库，缺少时这些测试会报错，`build_exe.bat` 也会停在测试这一步。
- 客户端测试：`npm test`（单元）与 `npm run test:e2e`（Playwright 驱动 Electron + 假后台，会把各状态截图保存到 `client/test-results/screens/`；Linux 无显示环境用 `xvfb-run -a npm run test:e2e`）。

## 发布新版本

1. 同时修改 `pyproject.toml` 的 `version`、`src/zzz_arcade/__init__.py` 的 `__version__` 与 `client/package.json` 的 `version`（测试会校验三处一致）。
2. 在 Windows 上构建安装包（见上一节，会先跑完整单元测试）。
3. 推送 `main` 后创建 Release，标签为 `vX.Y.Z`，附件必须命名为 `ZZZ-Arcade-Setup-X.Y.Z.exe`：

   ```bash
   gh release create vX.Y.Z dist/ZZZ-Arcade-Setup-X.Y.Z.exe --repo kaolenmea/zzz-arcade --title vX.Y.Z --notes-file <说明文件>
   ```

客户端按标签比较版本，并按上述附件名查找安装包、核对 GitHub 生成的 `sha256` 摘要；草稿与预发布版本不会推送给客户端。

## 扩展新电玩小游戏

1. 在 `src/zzz_arcade/games/<game_id>/` 下实现 `ArcadeGame` 子类（定义 `meta` 与 `run(ctx, rounds, reader)`）。
2. 在 `src/zzz_arcade/games/registry.py` 的 `get_games()` 中追加注册，客户端页头会自动出现游戏切换。
3. 运行中用 `ctx.set_status(state, 文本)` 更新状态，用 `ctx.set_progress(标签, 已完成, 总数)` 上报进度，客户端会为每个标签显示一条进度条。
4. 显示给用户的文字写成 `tr("第 {n} 局", n=1)`，并在 `src/zzz_arcade/messages.py` 里补上英、日、韩译文（`tests/test_i18n.py` 会检查有没有遗漏）。客户端自己的文字在 `client/src/shared/strings.ts`。

## 许可证

代码以 [MIT](LICENSE) 许可证发布。`assets/model/` 中的 PP-OCRv6 识别模型来自 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)（Apache-2.0）。《绝区零》的游戏素材版权归米哈游所有，不在 MIT 授权范围内；本项目与米哈游无关。
