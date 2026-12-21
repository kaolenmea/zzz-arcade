"""PyInstaller 冻结后台入口，沿用后台的诊断输出与 crash.log 处理。"""

import multiprocessing

from zzz_arcade.backend import main


def configure_comtypes() -> None:
    # 安装目录可能只读，禁止 comtypes 向包目录写缓存。
    import comtypes.client

    comtypes.client.gen_dir = None


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main(configure=configure_comtypes))
