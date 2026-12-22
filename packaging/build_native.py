"""用 ziglang 自带的 C++ 编译器构建蛇对蛇的前向推演库，产物放在 planner.py 旁边。"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

SNAKE_DIR = Path(__file__).resolve().parent.parent / "src" / "zzz_arcade" / "games" / "snake"
LIBRARY = SNAKE_DIR / ("rollout.dll" if sys.platform == "win32" else "rollout.so")


def main() -> int:
    subprocess.run(
        [
            sys.executable, "-m", "ziglang", "c++", "-std=c++20", "-O3", "-mcpu=x86_64_v3",
            "-shared", "-s", "-o", str(LIBRARY), str(SNAKE_DIR / "native" / "api.cpp"),
        ],
        check=True,
    )
    # Windows 上链接器会顺带生成用不到的导入库
    for name in ("api.lib", "rollout.lib", "rollout.pdb"):
        (SNAKE_DIR / name).unlink(missing_ok=True)
    print(f"已生成 {LIBRARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
