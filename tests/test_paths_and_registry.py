from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from zzz_arcade.core.ocr import Reader
from zzz_arcade.games.registry import get_games
from zzz_arcade.paths import model_dir, resource_root


class PathsAndRegistryTest(unittest.TestCase):
    def test_dev_and_frozen_resource_paths(self):
        root = resource_root()
        self.assertTrue((root / "model" / "rec.onnx").is_file())
        self.assertTrue((root / "model" / "ppocrv6_dict.txt").is_file())
        self.assertEqual(model_dir(), root / "model")

        fake_meipass = "/tmp/fake_meipass_bundle"
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "_MEIPASS", fake_meipass, create=True):
            self.assertEqual(resource_root(), Path(fake_meipass))
            self.assertEqual(model_dir(), Path(fake_meipass) / "model")

    def test_registry_contains_all_games(self):
        games = get_games()
        self.assertEqual([g.meta.id for g in games], ["mach25", "snake", "brigade", "hound"])
        self.assertEqual([g.meta.name for g in games], ["25 马赫", "蛇对蛇", "怪奇旅伴", "噬魂犬3"])

    def test_local_ocr_model_loads_and_runs(self):
        reader = Reader()
        self.assertGreater(len(reader.alphabet), 1000)
        blank = np.full((120, 300, 3), 255, dtype=np.uint8)
        text = reader.line(blank, (10, 10, 200, 60))
        self.assertIsInstance(text, str)


if __name__ == "__main__":
    unittest.main()
