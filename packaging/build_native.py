"""用 ziglang 自带的 C++ 编译器构建蛇对蛇的前向推演库、怪奇旅伴的走位推演库和噬魂犬3的下挖推演库，产物放在用它们的 Python 模块旁边。"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

GAMES_DIR = Path(__file__).resolve().parent.parent / "src" / "zzz_arcade" / "games"
# 源码、产物名和各自另加的参数，产物放在源码的上一层
LIBRARIES = (
    (GAMES_DIR / "snake" / "native" / "api.cpp", "rollout", ()),
    # 每帧都要推演，浮点运算不许打乱顺序的话会慢一倍多
    (GAMES_DIR / "brigade" / "native" / "beam.cpp", "beam", ("-ffast-math",)),
    (GAMES_DIR / "hound" / "native" / "dig.cpp", "dig", ()),
)


def main() -> int:
    for source, name, extra in LIBRARIES:
        library = source.parent.parent / (f"{name}.dll" if sys.platform == "win32" else f"{name}.so")
        subprocess.run(
            [sys.executable, "-m", "ziglang", "c++", "-std=c++20", "-O3", "-mcpu=x86_64_v3", *extra, "-shared", "-s", "-o", str(library), str(source)],
            check=True,
        )
        # Windows 上链接器会顺带生成用不到的导入库
        for left in (f"{source.stem}.lib", f"{name}.lib", f"{name}.pdb"):
            library.with_name(left).unlink(missing_ok=True)
        print(f"已生成 {library}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
