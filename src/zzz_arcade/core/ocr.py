"""在已知区域识别单行中文和数字，使用内置本地 PP-OCRv6 模型。"""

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

    def line(self, img, box: tuple[int, int, int, int]) -> str:
        x, y, right, bottom = box
        crop = img[y:bottom, x:right, :3]
        width = round(48 * crop.shape[1] / crop.shape[0])
        data = cv2.resize(crop, (width, 48)).transpose(2, 0, 1)
        tensor = np.zeros((1, 3, 48, (width + 31) // 32 * 32), np.float32)
        tensor[0, :, :, :width] = data.astype(np.float32) / 127.5 - 1
        prob = self.net.run(None, {self.key: tensor})[0][0]
        labels = prob.argmax(axis=1)
        ids = labels[(labels != 0) & (np.r_[True, labels[1:] != labels[:-1]])]
        return re.sub(r"\s", "", "".join(self.alphabet[i] for i in ids))
