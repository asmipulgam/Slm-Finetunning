"""Runs the compressed model for the public website: needs about half the memory and no PyTorch."""
import hashlib
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from base import BaseClassifier, Prediction
from common import LABELS, clean_text

WEIGHTS = "model.onnx.data"


def download_weights(folder, url, sha256):
    """Fetch the large weights file once, and refuse it if it isn't exactly the expected file."""
    target = Path(folder) / WEIGHTS
    if target.exists():
        return
    part = target.with_suffix(".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as out:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        part.unlink()
        raise ValueError("The downloaded model file is not the expected one.")
    os.replace(part, target)


class Classifier(BaseClassifier):
    def __init__(self, path):
        self._load_settings(path)
        self.tokenizer = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
        self.tokenizer.no_padding()  # the saved file pads every text to 256 tokens
        self.tokenizer.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2  # the free host has at most 2 cores
        options.enable_cpu_mem_arena = False  # give memory back after each text
        self.session = ort.InferenceSession(str(Path(path) / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def _ids(self, text, special=True):
        return self.tokenizer.encode(text, add_special_tokens=special).ids

    def _run(self, output, ids):
        return self.session.run([output], {"input_ids": np.array([ids], dtype=np.int64)})[0]

    def classify(self, text):
        post = clean_text(text)
        if not post:
            raise ValueError("There is no text to classify.")
        start = time.perf_counter()
        ids, _, truncated = self._fit(post)
        logits = self._run("scores", ids)[0].astype(np.float64)
        if not np.isfinite(logits).all():
            raise RuntimeError("The model returned invalid scores.")
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        latency = (time.perf_counter() - start) * 1000
        return Prediction(LABELS[int(probs.argmax())],
                          {l: float(p) for l, p in zip(LABELS, probs)}, latency, truncated,
                          self.settings["review_from"], self.settings["hate_from"])

    def word_attention(self, text):
        """Share of last-layer attention each word gets at the point where the model answers."""
        _, post, _ = self._fit(clean_text(text))
        enc = self.tokenizer.encode(self._prompt(post))
        return self._share_per_word(post, self._run("attention", enc.ids).tolist(), enc.offsets)
