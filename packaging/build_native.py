"""Build the native rollout libraries with the C++ compiler bundled in ziglang: Snake Duel rollouts,
Bizarre Brigade steering and Soul Hounds III digging. Each library is placed next to the Python
module that uses it.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

GAMES_DIR = Path(__file__).resolve().parent.parent / "src" / "zzz_arcade" / "games"
# Source, library name and extra arguments of each; the library goes one level above its source
LIBRARIES = (
    (GAMES_DIR / "snake" / "native" / "api.cpp", "rollout", ()),
    # Rollouts run every frame; without permission to reorder floating-point math they take over
    # twice as long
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
        # On Windows the linker also produces an import library that nothing uses
        for left in (f"{source.stem}.lib", f"{name}.lib", f"{name}.pdb"):
            library.with_name(left).unlink(missing_ok=True)
        print(f"Built {library}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
