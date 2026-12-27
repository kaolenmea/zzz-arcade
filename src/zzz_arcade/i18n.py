"""Interface language. The code contains the Chinese source text; other languages are looked up in
messages.py.
"""

from __future__ import annotations

from zzz_arcade.messages import MESSAGES

# The languages other than Chinese, in the same order as the translations in messages.py
LANGUAGES = ("zh", "en", "ja", "ko")
_language = "zh"


def set_language(language: str) -> None:
    global _language
    _language = language


def tr(text: str, /, **values) -> str:
    """Replace the Chinese source text with the current language, then fill in values."""
    if _language != "zh":
        text = MESSAGES[text][LANGUAGES.index(_language) - 1]
    return text.format(**values)
