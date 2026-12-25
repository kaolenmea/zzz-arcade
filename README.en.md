# ZZZ Arcade

[简体中文](README.md) | English

A lightweight Windows desktop tool that plays the arcade minigames in Zenless Zone Zero for you. An Electron client provides the interface, and a Python backend handles native Win32 `SendInput` input, DXGI (`dxcam`) screen capture and a bundled local PP-OCRv6 model. Install it and it is ready to use.

> **It only works with the Simplified Chinese client on the mainland China server.** The program finds its way around by reading Simplified Chinese text on screen. The interface can be shown in other languages, but that does not make it work with other game languages or servers.

## Supported minigames

The names in parentheses are what you see in the Chinese client.

- **Mach 25** (25 马赫): plays for all 30 achievements across 5 cars. It uses a built-in table of 23 track segments and perspective tracking, scans the achievement page, picks cars for each round, dodges obstacles, collects items and claims the achievement rewards.
- **Snake Duel** (蛇对蛇): plays for all 30 achievements. It reads the board, enemy snakes and items in real time, chooses standard, boost or shorten rounds for the achievements still open, and claims the rewards. World Devourer (世界之蛇, 30 million points in one round) usually takes many rounds.
- **Bizarre Brigade** (怪奇旅伴): plays and claims achievements (63 in total, 61 completed on a real machine). It picks a character and difficulty for the achievements still open, dodges and collects pickups in combat, and between waves looks over the shop, buys companions and items, and refreshes the stock. When it is about to go down, it exits and reloads from the last shop. Difficulty 5 has not been cleared yet with Box Shell (盒壳) or Slippy (滑滑). Hades Return (冥府再临) needs the character Omnom (咬咬), which you unlock by reaching 1000 m in Soul Hounds III; the Soul Hounds III module can do that for you. Starting a new round abandons any unfinished save, so finish it yourself first if you want to keep it.
- **Soul Hounds III** (噬魂犬3): plays and claims achievements (30 in total, 29 completed on a real machine). It recognizes blocks, spikes, lasers, pomegranates and items in real time and plans ahead as it digs down. Depth varies a lot between rounds. The deepest run so far is 1147 m, and Return to Hades (回归冥府, 1000 m) and Strolling in Tartarus (地狱漫步, 600 m without dying) usually take many rounds. Hades' Watcher Privilege (冥卫特权, holding 6 lives at once) has not been achieved yet.

## How to use

1. Download `ZZZ-Arcade-Setup-<version>.exe` from [GitHub Releases](https://github.com/kaolenmea/zzz-arcade/releases/latest) and install it on Windows 10 or 11. Snake Duel, Bizarre Brigade and Soul Hounds III need a CPU with AVX2 (4th-generation Intel Core, AMD Ryzen, or later).
2. Start ZZZ Arcade. It asks for administrator rights through UAC, because the game itself runs as administrator.
3. Choose a minigame at the top of the window. Put the whole game window on the main display (16:9, at least 1280×720) and leave it on one of the supported starting pages:
   - **Mach 25**: arcade cartridge, start, car select, achievements or results.
   - **Snake Duel**: arcade cartridge, start, achievements, in game or results.
   - **Bizarre Brigade**: arcade cartridge, start, character select, difficulty, achievements, in game or results.
   - **Soul Hounds III**: arcade cartridge, start, achievements, in game or results.
4. The Start button becomes available once all three items under Readiness pass: administrator rights, OCR model and game window. The main card explains how to fix anything that does not pass. The game window is checked again every 2 seconds.
5. Set the round limit (80 by default; it ends early once every achievement is done) and click Start to stand by. Switch back to the game and press **F9** to begin. Pressing **F10** or switching away from the game stops it safely right away. You can also click Stop in the client or press `Esc`.
6. While it runs, the main card shows achievement and round progress and details of the current round. Expand the activity log at the bottom for the full log. Open log folder takes you to `session.log` for the current session.

> The program takes over your keyboard and mouse and claims achievement rewards for the minigame. Automation may put your game account at risk.

## Interface language

The interface is available in Simplified Chinese, English, Japanese and Korean. It follows your system language on first launch. You can change it at the top right, and the choice is remembered. It cannot be changed while standing by, running or installing an update.

Only the program's own text is translated. Cars, characters, items and achievements keep their Chinese names so you can match them with the game screen.

## Updates

The program checks for updates once at startup and shows the result at the top right; click it to check again. Checks and downloads go straight to GitHub, need no sign-in and use your system proxy settings.

When a banner announces a new version, click Update now. The program downloads the installer, verifies its size and SHA-256, closes, installs silently and restarts (UAC asks again). You cannot update while a game is running.

One-click updates only work in the installed app. When running from source, the program only tells you that a new version exists.

## Building the installer on Windows

You need Python 3.12+, Node.js 22.12+ (`winget install -e --id OpenJS.NodeJS.LTS`) and [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`winget install -e --id JRSoftware.InnoSetup`). Then double-click `build_exe.bat` in the repository root, or run this in PowerShell:

```powershell
.\.venv-build\Scripts\python.exe -B packaging\build_exe.py
```

The build runs these steps in order:

1. Compile the C++ search libraries for Snake Duel, Bizarre Brigade and Soul Hounds III, using the compiler that ships with `ziglang` (Visual Studio is not needed).
2. Run the Python unit tests.
3. Run `npm ci` and `npm test` for the client.
4. Package the backend with PyInstaller and smoke-test it with `--check`.
5. Package the client with electron-builder.
6. Create the installer with Inno Setup at `dist\ZZZ-Arcade-Setup-<version>.exe`.

The layout of each build output is described in [docs/protocol.md](docs/protocol.md) (in Chinese).

## Local development

- Architecture: `client/` is the Electron client (electron-vite, React and TypeScript) and `src/zzz_arcade/` is the Python backend. They exchange JSON Lines over stdin and stdout; see [docs/protocol.md](docs/protocol.md) (in Chinese).
- Run the client with `cd client && npm ci && npm run dev`. Development mode starts the backend from source with `python -m zzz_arcade.backend`. Set `ZZZ_ARCADE_PYTHON` to use a specific interpreter, such as `.venv-build\Scripts\python.exe`.
- Snake Duel decisions, Bizarre Brigade movement and Soul Hounds III digging run in C++ search libraries. Their source is in the `native/` folder of `snake`, `brigade` and `hound` under `src/zzz_arcade/games/`, and compiled files are not committed. Run `pip install ziglang && python packaging/build_native.py` before you first run the backend or the Python tests, and after changing the C++ source.
- Python tests: `PYTHONPATH=src python -B -m unittest discover -s tests`. The image recognition tests read game screenshots from `tests/testdata/`. Those contain account information and are not in the repository. Without them these tests fail with errors, and `build_exe.bat` stops at the test step.
- Client tests: `npm test` for unit tests and `npm run test:e2e` for Playwright driving Electron with a fake backend. The latter saves a screenshot of each state to `client/test-results/screens/`. On Linux without a display, use `xvfb-run -a npm run test:e2e`.

## Publishing a release

1. Update `version` in `pyproject.toml`, `__version__` in `src/zzz_arcade/__init__.py` and `version` in `client/package.json` together. A test checks that they match.
2. Build the installer on Windows as described above. This runs the full unit tests first.
3. Push `main`, then create a release tagged `vX.Y.Z`. The attached file must be named `ZZZ-Arcade-Setup-X.Y.Z.exe`:

   ```bash
   gh release create vX.Y.Z dist/ZZZ-Arcade-Setup-X.Y.Z.exe --repo kaolenmea/zzz-arcade --title vX.Y.Z --notes-file <notes file>
   ```

The client compares versions by tag, finds the installer by that file name and checks it against the `sha256` digest generated by GitHub. Drafts and pre-releases are not offered to clients.

## Adding a minigame

1. Implement an `ArcadeGame` subclass in `src/zzz_arcade/games/<game_id>/`, with `meta` and `run(ctx, rounds, reader)`.
2. Register it in `get_games()` in `src/zzz_arcade/games/registry.py`. It then appears in the game switcher automatically.
3. While running, call `ctx.set_status(state, text)` to update the status and `ctx.set_progress(label, done, total)` to report progress. The client shows one progress bar per label.
4. Write text shown to the user as `tr("第 {n} 局", n=1)` and add the English, Japanese and Korean translations to `src/zzz_arcade/messages.py`; `tests/test_i18n.py` checks that none are missing. The client's own text is in `client/src/shared/strings.ts`.

## License

The code is released under the [MIT](LICENSE) license. The PP-OCRv6 recognition model in `assets/model/` comes from [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache-2.0). Zenless Zone Zero game assets belong to miHoYo and are not covered by the MIT license. This project is not affiliated with miHoYo.
