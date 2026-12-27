"""Recognizes single lines of Chinese and digits in known regions with the bundled local PP-OCRv6
model.
"""

from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np
import onnxruntime as ort

from zzz_arcade.paths import model_dir


class Reader:
    def __init__(self, root: Path | None = None):
        base = root or model_dir()
        model_path = base / "rec.onnx"
        dict_path = base / "ppocrv6_dict.txt"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.net = ort.InferenceSession(
            str(model_path),
            options,
            providers=["CPUExecutionProvider"],
        )
        self.key = self.net.get_inputs()[0].name
        self.alphabet = [""] + dict_path.read_text("utf8").splitlines() + [" "]

        self.digits = np.array([0] + [self.alphabet.index(ch) for ch in "0123456789"])

    def line(self, img, box: tuple[int, int, int, int]) -> str:
        prob = self._prob(img, box)
        return re.sub(r"\s", "", self._decode(prob.argmax(axis=1)))

    def number(self, img, box: tuple[int, int, int, int]) -> int | None:
        """Choose among digits only, for pure numbers such as prices and coins; return None if there
        are no digits.
        """
        prob = self._prob(img, box)[:, self.digits]
        text = self._decode(self.digits[prob.argmax(axis=1)])
        return int(text) if text else None

    def _prob(self, img, box: tuple[int, int, int, int]):
        x, y, right, bottom = box
        crop = img[y:bottom, x:right, :3]
        width = round(48 * crop.shape[1] / crop.shape[0])
        data = cv2.resize(crop, (width, 48)).transpose(2, 0, 1)
        tensor = np.zeros((1, 3, 48, (width + 31) // 32 * 32), np.float32)
        tensor[0, :, :, :width] = data.astype(np.float32) / 127.5 - 1
        return self.net.run(None, {self.key: tensor})[0][0]

    def _decode(self, labels) -> str:
        ids = labels[(labels != 0) & (np.r_[True, labels[1:] != labels[:-1]])]
        return "".join(self.alphabet[i] for i in ids)
