# Client ↔ backend protocol (v1)

The client is an Electron app (`client/`) and the automation backend is a Python process (`src/zzz_arcade/backend/`).
The Electron main process starts the backend as a child process, and the two exchange **JSON Lines**: one JSON object per line, ending with `\n`.

## Processes and channels

| Channel | Direction | Content |
| --- | --- | --- |
| stdin | client → backend | Commands, UTF-8 JSON Lines |
| stdout | backend → client | Events, JSON Lines, `ensure_ascii=True` (only ASCII on the wire) |
| stderr | backend → client | Diagnostic text (UTF-8). The client keeps the last 200 lines and shows them if the backend exits abnormally |

Once the backend has started, `sys.stdout` is used only for the protocol; every `print` must go to stderr.

### Start command

These arguments are always appended:

- `--client-pid <PID of the Electron main process>`: installing an update waits for it to exit.
- `--language <zh|en|ja|ko>`: the language of all text the backend sends (game names, check results, states, logs, update messages), `zh` by default. It cannot change after the start: when the user switches languages, the client sends `shutdown` to the old backend and starts one with the new language.

| Situation | Command |
| --- | --- |
| Installed / packaged | `<process.resourcesPath>/backend/zzz-arcade-backend.exe` |
| Development from source | `<python> -m zzz_arcade.backend` with the repository root as cwd and `PYTHONPATH=<repository>/src`; `<python>` is `ZZZ_ARCADE_PYTHON`, or if unset `python` on Windows and `python3` elsewhere |
| Override for tests | The environment variable `ZZZ_ARCADE_BACKEND` holds a JSON array of strings (the complete argv) and has the highest priority; the E2E tests use it to connect a fake backend |

The backend also has two non-interactive arguments: `--version` prints the version and exits, and `--check` checks the model, segment table, rollout libraries and window detection, prints the results and exits (used for the smoke test of the build).

### Exit codes

| Exit code | Meaning |
| --- | --- |
| 0 | Normal exit (received `shutdown` or EOF on stdin) |
| 1 | Uncaught exception: the traceback is written to stderr and `<logDir>/crash.log` |
| 2 | Protocol error (invalid JSON, unknown command, wrong field type): an explanation is written to stderr. This is a bug in the client and is not tolerated |

If the backend exits when the client has **not sent shutdown**, the client treats it as a crash: it shows an error page (exit code, end of stderr and log directory) with a restart button (`app.relaunch()`, then exit).

## Events (backend → client)

Every event has a `type` field.

### `hello` (first line, sent once)

```json
{"type": "hello", "protocol": 1, "version": "0.2.0", "logDir": "C:\\Users\\me\\AppData\\Local\\zzz-arcade",
 "games": [{"id": "mach25", "name": "Mach 25", "subtitle": "Plays for every achievement · 5 cars, 30 achievements",
            "description": "…", "supportedPages": "…",
            "defaultRounds": 80, "minRounds": 1, "maxRounds": 200}]}
```

### `checks` (complete snapshot)

```json
{"type": "checks",
 "admin":  {"state": "ok",      "text": "…"},
 "ocr":    {"state": "loading", "text": "…"},
 "window": {"state": "fail",    "text": "…"}}
```

- `state` is `ok`, `fail` or `loading` (`loading` only for `ocr`).
- Sent once right after `hello`, and as a complete snapshot whenever any item changes. The game window is checked every 2 seconds, but an event is sent **only on changes**.
- OCR is preloaded in the background at startup; if that fails, the state is `fail` and `text` gives the reason.

### `run` (run state)

```json
{"type": "run", "state": "armed", "gameId": "mach25", "summary": "…"}
```

- `state` is one of `idle` / `armed` / `running` / `done` / `stopped` / `error`.
- At startup, `state` `idle` with `gameId` `null` is sent right after `checks`.
- `armed` / `running` mean busy; `idle` / `done` / `stopped` / `error` mean free.
- **Guarantee**: the backend sends `done` / `stopped` / `error` only after the automation thread has really ended. Once the client receives one of them it can `start` again.
  A final state that game code reports from within the thread is held back until the thread ends.

### `progress_reset` / `progress`

```json
{"type": "progress_reset"}
{"type": "progress", "label": "Achievements", "done": 12, "total": 30}
```

- Every `start` first sends `progress_reset`, and the client clears its progress bars.
- `progress` updates by `label`; the client shows the bars in the order in which their labels first appeared.

### `log`

```json
{"type": "log", "time": "12:59:38", "level": "info", "message": "…"}
```

- `level` is `info` / `warn` / `error`.
- The backend also appends every entry to `<logDir>/session.log` (cleared at each start of the backend), which the user can find through the button that opens the log folder.

### `update` (client updates)

```json
{"type": "update", "state": "available", "version": "0.3.0", "canInstall": true, "message": "…"}
```

| state | Meaning | version | canInstall |
| --- | --- | --- | --- |
| `checking` | Checking | null | false |
| `latest` | Up to date | null | false |
| `available` | A new version exists | new version | true if installed, false when run from source |
| `downloading` | Downloading and verifying SHA-256 | new version | false |
| `installing` | The installer is verified and the install process has started | new version | false |
| `failed` | Checking or downloading failed; `message` is a short reason, with details in a separate `log` | may be null | false |

- Checked once automatically after startup.
- On `installing`, the client immediately sends `shutdown` and exits the whole app. The install process waits for both `--client-pid` and the backend to exit, installs silently and then restarts the client.

## Commands (client → backend)

| Command | Valid when | What the backend does |
| --- | --- | --- |
| `{"type": "start", "gameId": "mach25", "rounds": 80}` | free | `progress_reset` → `run armed` → starts the automation thread. `gameId` must exist and `rounds` must be an integer within `[minRounds, maxRounds]`; anything else is a protocol error |
| `{"type": "stop"}` | busy | Requests a cooperative stop and sends a `log` saying so |
| `{"type": "check_update"}` | free with no update task running | Checks for updates again |
| `{"type": "install_update"}` | free with no update task, and the last `update` was `available` with `canInstall` | Download → verify → start the install process → send `installing` |
| `{"type": "shutdown"}` | always | Requests the automation to stop, waits at most 1.5 seconds and exits with code 0 |

- If a command is not valid in the current state (the client's state can race with the backend's), the backend does **not** fail: it ignores the command and sends a `log` with `level: "warn"` explaining why (`stop` while free is ignored silently).
- EOF on stdin is the same as `shutdown`.

## Matching versions

`version` in `pyproject.toml`, `__version__` in `src/zzz_arcade/__init__.py` and `version` in `client/package.json` must match (checked by the Python tests).

## Build output layout (Windows)

```
build/bundle/zzz-arcade-backend/          PyInstaller backend directory (zzz-arcade-backend.exe, no UAC manifest)
build/client/win-unpacked/                Output of electron-builder --dir, packaged by Inno Setup
├── zzz-arcade.exe                        Electron main program (UAC requireAdministrator)
└── resources/backend/                    extraResources: copied from build/bundle/zzz-arcade-backend
    └── zzz-arcade-backend.exe
dist/ZZZ-Arcade-Setup-<version>.exe       Inno Setup installer (fixed AppId, compatible with one-click updates of older versions)
```
