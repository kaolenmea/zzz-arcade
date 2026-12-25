# 客户端 ↔ 后台进程协议（v1）

客户端是 Electron 应用（`client/`），自动化后台是 Python 进程（`src/zzz_arcade/backend/`）。
Electron 主进程启动后台子进程，双方用 **JSON Lines** 通信：每行一个 JSON 对象，`\n` 结尾。

## 进程与通道

| 通道 | 方向 | 内容 |
| --- | --- | --- |
| stdin | 客户端 → 后台 | 命令，UTF-8 JSON Lines |
| stdout | 后台 → 客户端 | 事件，JSON Lines，`ensure_ascii=True`（线上只有 ASCII） |
| stderr | 后台 → 客户端 | 诊断文本（UTF-8）。客户端保留最后 200 行，后台异常退出时展示 |

后台进程启动后，`sys.stdout` 只用于协议；任何 `print` 必须落到 stderr。

### 启动命令

所有方式都会在末尾追加：

- `--client-pid <Electron 主进程 PID>`：更新安装时要等它退出。
- `--language <zh|en|ja|ko>`：后台发出的所有文字（游戏名、检测结果、状态、日志、更新消息）使用的语言，默认 `zh`。启动后不能更改；用户切换语言时，客户端先 `shutdown` 旧后台，再用新语言启动一个。

| 场景 | 命令 |
| --- | --- |
| 安装版 / 打包版 | `<process.resourcesPath>/backend/zzz-arcade-backend.exe` |
| 源码开发 | `<python> -m zzz_arcade.backend`，cwd 为仓库根目录，环境变量 `PYTHONPATH=<仓库>/src`；`<python>` 取 `ZZZ_ARCADE_PYTHON`，未设置时 Windows 用 `python`，其他系统用 `python3` |
| 测试覆盖 | 环境变量 `ZZZ_ARCADE_BACKEND` 为 JSON 字符串数组（完整 argv），优先级最高；E2E 测试用它接入假后台 |

后台另有两个非交互参数：`--version`（打印版本退出）、`--check`（预检模型/片段表/推演库/窗口探测，打印结果退出，构建冒烟用）。

### 退出码

| 退出码 | 含义 |
| --- | --- |
| 0 | 正常退出（收到 `shutdown` 或 stdin EOF） |
| 1 | 未捕获异常：traceback 写到 stderr 和 `<logDir>/crash.log` |
| 2 | 协议错误（非法 JSON、未知命令、字段类型错误）：说明写到 stderr。这是客户端 bug，不做容错 |

客户端在**未发送 shutdown** 时发现后台退出，即视为后台崩溃：显示错误页（退出码 + stderr 尾部 + 日志目录），提供「重新启动」（`app.relaunch()` 后退出）。

## 事件（后台 → 客户端）

每个事件都有 `type` 字段。

### `hello`（第一行，只发一次）

```json
{"type": "hello", "protocol": 1, "version": "0.2.0", "logDir": "C:\\Users\\me\\AppData\\Local\\zzz-arcade",
 "games": [{"id": "mach25", "name": "25 马赫", "subtitle": "全成就自动游玩 · 5 车 30 项成就",
            "description": "…", "supportedPages": "电玩店卡带 / 开始游戏 / 选车 / 成就 / 结算页",
            "defaultRounds": 80, "minRounds": 1, "maxRounds": 200}]}
```

### `checks`（完整快照）

```json
{"type": "checks",
 "admin":  {"state": "ok",      "text": "已获取"},
 "ocr":    {"state": "loading", "text": "加载中"},
 "window": {"state": "fail",    "text": "未检测到国服《绝区零》窗口"}}
```

- `state` 取值 `ok` / `fail` / `loading`（`loading` 只出现在 `ocr`）。
- 紧跟 `hello` 发送一次；之后任何一项变化就发完整快照。游戏窗口每 2 秒探测一次，**只在变化时**发送。
- OCR 在启动时后台预加载；加载失败为 `fail`，`text` 带原因。

### `run`（运行状态）

```json
{"type": "run", "state": "armed", "gameId": "mach25", "summary": "等待切入《绝区零》前台后按 F9 开始（F10 取消）"}
```

- `state` 取值：`idle` / `armed` / `running` / `done` / `stopped` / `error`。
- 启动时紧跟 `checks` 发送 `{"state": "idle", "gameId": null, "summary": "等待启动"}`。
- `armed` / `running` 表示忙碌；`idle` / `done` / `stopped` / `error` 表示空闲。
- **保证**：后台只在自动化线程真正结束后才发送 `done` / `stopped` / `error`。客户端收到这三种状态后就可以再次 `start`。
  游戏代码在线程内报告的终态先暂存，线程结束时再发出。

### `progress_reset` / `progress`

```json
{"type": "progress_reset"}
{"type": "progress", "label": "成就", "done": 12, "total": 30}
```

- 每次 `start` 时先发 `progress_reset`，客户端清空进度条。
- `progress` 按 `label` 更新；客户端按标签首次出现的顺序显示进度条。

### `log`

```json
{"type": "log", "time": "12:59:38", "level": "info", "message": "本地 OCR 模型加载完成。"}
```

- `level` 取值 `info` / `warn` / `error`。
- 后台同时把每条日志追加写入 `<logDir>/session.log`（每次启动后台时清空重写），供「打开日志目录」排查。

### `update`（客户端更新）

```json
{"type": "update", "state": "available", "version": "0.3.0", "canInstall": true, "message": "发现新版本 v0.3.0"}
```

| state | 含义 | version | canInstall |
| --- | --- | --- | --- |
| `checking` | 正在检查 | null | false |
| `latest` | 已是最新 | null | false |
| `available` | 有新版本 | 新版本号 | 安装版为 true；源码运行为 false |
| `downloading` | 正在下载并校验 SHA-256 | 新版本号 | false |
| `installing` | 安装包已校验并已拉起安装进程 | 新版本号 | false |
| `failed` | 检查或下载失败，`message` 为简短原因，详情另发 `log` | 可能为 null | false |

- 启动后自动检查一次。
- 收到 `installing` 后，客户端立即发送 `shutdown` 并退出整个应用；安装进程会等 `--client-pid` 和后台进程都退出后再静默安装，完成后自动重新启动客户端。

## 命令（客户端 → 后台）

| 命令 | 何时有效 | 后台行为 |
| --- | --- | --- |
| `{"type": "start", "gameId": "mach25", "rounds": 80}` | 空闲 | `progress_reset` → `run armed` → 开始自动化线程。`gameId` 必须存在，`rounds` 必须是 `[minRounds, maxRounds]` 内的整数，否则按协议错误处理 |
| `{"type": "stop"}` | 忙碌 | 请求协作式停止，并发一条 `log`：「已请求停止，等待当前操作安全结束…」 |
| `{"type": "check_update"}` | 空闲且没有进行中的更新任务 | 重新检查更新 |
| `{"type": "install_update"}` | 空闲、无更新任务，且最近一次 `update` 为 `available` 且 `canInstall` | 下载 → 校验 → 拉起安装进程 → 发送 `installing` |
| `{"type": "shutdown"}` | 任意 | 请求停止自动化，最多等待 1.5 秒，退出码 0 |

- 命令在当前状态下无效时（客户端状态和后台之间可能存在竞态），后台**不报错**：忽略该命令，并发一条 `level: "warn"` 的 `log` 说明原因（`stop` 在空闲时静默忽略）。
- stdin EOF 等同于 `shutdown`。

## 版本一致性

`pyproject.toml` 的 `version`、`src/zzz_arcade/__init__.py` 的 `__version__`、`client/package.json` 的 `version` 必须一致（Python 测试校验）。

## 构建产物布局（Windows）

```
build/bundle/zzz-arcade-backend/          PyInstaller 后台目录（zzz-arcade-backend.exe，无 UAC 清单）
build/client/win-unpacked/                electron-builder --dir 输出，Inno Setup 打包这个目录
├── zzz-arcade.exe                        Electron 主程序（UAC requireAdministrator）
└── resources/backend/                    extraResources：复制自 build/bundle/zzz-arcade-backend
    └── zzz-arcade-backend.exe
dist/ZZZ-Arcade-Setup-<版本>.exe           Inno Setup 安装包（AppId 不变，兼容旧版一键更新）
```
