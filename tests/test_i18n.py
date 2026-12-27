import ast
from pathlib import Path
import re
from string import Formatter
import unittest

from zzz_arcade import i18n
from zzz_arcade.backend.protocol import game_info
from zzz_arcade.games.brigade.builds import BUILDS
from zzz_arcade.games.brigade.shop import CURRENCIES, PANEL_FIRST, PANEL_LAST
from zzz_arcade.games.registry import get_games
from zzz_arcade.i18n import LANGUAGES, tr
from zzz_arcade.messages import MESSAGES

SOURCE = Path(i18n.__file__).parent


def calls(*names: str, within: str = "."):
    """Calls of these functions in the source code."""
    for path in sorted((SOURCE / within).rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in names:
                yield path, node


def texts(nodes) -> set[str]:
    return {node.value for node in nodes if isinstance(node, ast.Constant) and isinstance(node.value, str)}


def fields(template: str) -> list[tuple]:
    return sorted((name, spec, conversion or "") for _, name, spec, conversion in Formatter().parse(template) if name)


class TranslationTests(unittest.TestCase):
    def tearDown(self):
        i18n.set_language("zh")

    def test_every_message_shown_to_the_user_is_in_the_table(self):
        written = set()
        for path, call in calls("tr"):
            written |= texts(ast.walk(call.args[0]))
            for text in texts(call.args[:1]):
                with self.subTest(path=path.name, text=text):
                    self.assertEqual({name for name, *_ in fields(text)}, {keyword.arg for keyword in call.keywords})
        # Text passed to tr through variables
        metas = {text for game in get_games() for text in (game.meta.name, game.meta.subtitle, game.meta.description, game.meta.supported_pages)}
        screens = {text for _, call in calls("expect", "expect_frame", "expect_screen", "expect_fn") for text in texts(call.args)}
        modes = {text for game in ("mach25", "snake") for _, call in calls("Plan", within=f"games/{game}") for text in texts(call.args)}
        shop = {*CURRENCIES, *PANEL_FIRST, *PANEL_LAST, *(name for kinds in CURRENCIES.values() for name in kinds)}
        styles = {build.style for build in BUILDS.values()}
        self.assertEqual(written | metas | screens | modes | shop | styles, set(MESSAGES))

    def test_translations_keep_placeholders_and_are_complete(self):
        for text, translations in MESSAGES.items():
            with self.subTest(text=text):
                self.assertEqual(len(translations), len(LANGUAGES) - 1)
                for translation in translations:
                    self.assertTrue(translation)
                    self.assertEqual(fields(translation), fields(text))

    def test_language_switches_games_and_messages(self):
        mach25 = get_games()[0].meta
        for language, name, line in (
            ("zh", "25 马赫", "第 3 局 · 竞速"),
            ("en", "Mach 25", "Round 3 · Race"),
            ("ja", "マッハ25", "ラウンド 3 · レース"),
            ("ko", "25마하", "3라운드 · 레이스"),
        ):
            with self.subTest(language=language):
                i18n.set_language(language)
                self.assertEqual(game_info(mach25)["name"], name)
                self.assertEqual(tr("第 {n} 局 · {mode}", n=3, mode=tr("竞速")), line)

    def test_no_chinese_message_bypasses_the_table(self):
        chinese = re.compile("[\u4e00-\u9fff]")
        for path, call in calls("Stop", "UpdateError", "log", "emit"):
            for node in call.args:
                with self.subTest(path=path.name, line=call.lineno):
                    self.assertFalse(isinstance(node, (ast.Constant, ast.JoinedStr)) and chinese.search(ast.unparse(node)))


if __name__ == "__main__":
    unittest.main()
