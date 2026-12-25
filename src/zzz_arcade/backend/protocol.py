"""客户端 JSON Lines 命令解析和事件输出。"""

from __future__ import annotations

import json
import threading
from typing import BinaryIO

from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.i18n import tr


class ProtocolError(Exception):
    """客户端发送了不符合协议的命令。"""


def game_info(meta: GameMeta) -> dict:
    return {
        "id": meta.id,
        "name": tr(meta.name),
        "subtitle": tr(meta.subtitle),
        "description": tr(meta.description),
        "supportedPages": tr(meta.supported_pages),
        "defaultRounds": meta.default_rounds,
        "minRounds": meta.min_rounds,
        "maxRounds": meta.max_rounds,
    }


def _invalid_number(value: str) -> None:
    # Python 的 json 默认接受 JSON 规范以外的 NaN、Infinity 和 -Infinity。
    raise ProtocolError(f"无效的 JSON 数值：{value}")


def parse_command(line: bytes, games: dict[str, ArcadeGame]) -> dict:
    try:
        command = json.loads(line.decode("utf-8"), parse_constant=_invalid_number)
    except (ValueError, RecursionError) as exc:
        raise ProtocolError(f"无效的 UTF-8 JSON：{exc}") from exc
    if not isinstance(command, dict) or not isinstance(command.get("type"), str):
        raise ProtocolError("命令必须是带有字符串 type 字段的 JSON 对象")
    kind = command["type"]
    if kind == "start":
        game_id = command.get("gameId")
        if not isinstance(game_id, str) or game_id not in games:
            raise ProtocolError(f"无效的 gameId：{game_id!r}")
        meta = games[game_id].meta
        rounds = command.get("rounds")
        if type(rounds) is not int or not meta.min_rounds <= rounds <= meta.max_rounds:
            raise ProtocolError(f"rounds 必须是 {meta.min_rounds} 到 {meta.max_rounds} 之间的整数")
    elif kind not in ("stop", "check_update", "install_update", "shutdown"):
        raise ProtocolError(f"未知命令：{kind!r}")
    return command


class EventWriter:
    def __init__(self, output: BinaryIO):
        self._output = output
        self._lock = threading.Lock()

    def send(self, kind: str, **fields) -> None:
        line = json.dumps({"type": kind, **fields}, ensure_ascii=True, allow_nan=False)
        with self._lock:
            self._output.write((line + "\n").encode("ascii"))
            self._output.flush()
