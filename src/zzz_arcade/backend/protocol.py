"""Parses JSON Lines commands from the client and writes events."""

from __future__ import annotations

import json
import threading
from typing import BinaryIO

from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.i18n import tr


class ProtocolError(Exception):
    """The client sent a command that does not follow the protocol."""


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
    # Python's json accepts NaN, Infinity and -Infinity by default, which are not part of the JSON
    # specification.
    raise ProtocolError(f"invalid JSON number: {value}")


def parse_command(line: bytes, games: dict[str, ArcadeGame]) -> dict:
    try:
        command = json.loads(line.decode("utf-8"), parse_constant=_invalid_number)
    except (ValueError, RecursionError) as exc:
        raise ProtocolError(f"invalid UTF-8 JSON: {exc}") from exc
    if not isinstance(command, dict) or not isinstance(command.get("type"), str):
        raise ProtocolError("a command must be a JSON object with a string field named type")
    kind = command["type"]
    if kind == "start":
        game_id = command.get("gameId")
        if not isinstance(game_id, str) or game_id not in games:
            raise ProtocolError(f"invalid gameId: {game_id!r}")
        meta = games[game_id].meta
        rounds = command.get("rounds")
        if type(rounds) is not int or not meta.min_rounds <= rounds <= meta.max_rounds:
            raise ProtocolError(f"rounds must be an integer from {meta.min_rounds} to {meta.max_rounds}")
    elif kind not in ("stop", "check_update", "install_update", "shutdown"):
        raise ProtocolError(f"unknown command: {kind!r}")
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
