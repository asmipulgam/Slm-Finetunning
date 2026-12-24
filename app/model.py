"""Runs the fine-tuned model locally. Never stores, prints or sends the text."""
import os

os.environ["HF_HUB_OFFLINE"] = "1"  # must be set before transformers is imported
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from base import BaseClassifier, Prediction
from common import LABELS, clean_text

MODEL_DIR = Path(__file__).parent / "model"


def model_ready(path=MODEL_DIR):
    path = Path(path)
    return ((path / "config.json").exists()
            and (path / "tokenizer_config.json").exists()
            and any(path.glob("*.safetensors")))


class Classifier(BaseClassifier):
    def __init__(self, path=MODEL_DIR):
        self._load_settings(path)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if self.device == "mps" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, local_files_only=True).to(self.device).eval()
        self.label_ids = self._first_label_tokens()

    def _ids(self, text, special=True):
        return self.tokenizer(text, add_special_tokens=special)["input_ids"]

    def _first_label_tokens(self):
        """Token the model should produce right after the prompt, for each label."""
        prompt = self._prompt("x")
        base = self.tokenizer(prompt)["input_ids"]
        ids = []
        for label in LABELS:
            full = self.tokenizer(f"{prompt} {label}")["input_ids"]
            if full[:len(base)] != base:
                raise ValueError("This tokenizer does not split labels from the prompt cleanly.")
            ids.append(full[len(base)])
        if len(set(ids)) != len(LABELS):
            raise ValueError("Two labels start with the same token, so they can't be told apart.")
        return ids

    @torch.inference_mode()
    def classify(self, text):
        post = clean_text(text)
        if not post:
            raise ValueError("There is no text to classify.")
        start = time.perf_counter()
        ids, _, truncated = self._fit(post)
        logits = self.model(input_ids=torch.tensor([ids], device=self.device),
                            logits_to_keep=1).logits[0, -1, self.label_ids]
        probs = torch.softmax(logits.float().cpu(), dim=-1)
        if not torch.isfinite(probs).all():
            raise RuntimeError("The model returned invalid scores.")
        latency = (time.perf_counter() - start) * 1000
        return Prediction(LABELS[int(probs.argmax())],
                          {l: float(p) for l, p in zip(LABELS, probs)}, latency, truncated,
                          self.settings["review_from"], self.settings["hate_from"])

    @torch.inference_mode()
    def word_attention(self, text):
        """Share of last-layer attention each word gets at the point where the model answers."""
        _, post, _ = self._fit(clean_text(text))
        enc = self.tokenizer(self._prompt(post), return_offsets_mapping=True)
        usual = self.model.config._attn_implementation
        self.model.set_attn_implementation("eager")  # the faster default can't return attention
        try:
            out = self.model(input_ids=torch.tensor([enc["input_ids"]], device=self.device),
                             output_attentions=True, logits_to_keep=1)
        finally:
            self.model.set_attn_implementation(usual)
        attention = out.attentions[-1][0].float().mean(dim=0)[-1].tolist()
        return self._share_per_word(post, attention, enc["offset_mapping"])
