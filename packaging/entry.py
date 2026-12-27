"""PyInstaller entry point of the frozen backend; reuses the backend's diagnostics and crash.log
handling.
"""

import multiprocessing

from zzz_arcade.backend import main


def configure_comtypes() -> None:
    # The install directory may be read-only, so keep comtypes from writing its cache into the
    # package directory.
    import comtypes.client

    comtypes.client.gen_dir = None


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main(configure=configure_comtypes))
