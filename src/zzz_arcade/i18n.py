"""界面语言。代码里直接写中文原文，其他语言到 messages.py 查译文。"""

from __future__ import annotations

from zzz_arcade.messages import MESSAGES

# 中文以外的顺序和 messages.py 里每条译文的顺序一致
LANGUAGES = ("zh", "en", "ja", "ko")
_language = "zh"


def set_language(language: str) -> None:
    global _language
    _language = language


def tr(text: str, /, **values) -> str:
    """把中文原文换成当前语言，再填入 values。"""
    if _language != "zh":
        text = MESSAGES[text][LANGUAGES.index(_language) - 1]
    return text.format(**values)
