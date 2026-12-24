"""Parts shared by the full model (model.py) and the compressed one (model_lite.py)."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

from common import MAX_TOKENS, build_prompt

# Used when a model folder has no app_settings.json: the notebook's prompt, no "not sure" range.
DEFAULTS = {"prompt": build_prompt("{post}"), "max_tokens": MAX_TOKENS,
            "review_from": None, "hate_from": None}


@dataclass
class Prediction:
    label: str
    scores: dict
    latency_ms: float
    truncated: bool
    review_from: float | None
    hate_from: float | None

    @property
    def verdict(self):
        """Hate, Unsure, Offensive or Normal, based on how high the hate score is."""
        if self.hate_from is None:
            return self.label
        hate = self.scores["Hate"]
        if hate >= self.hate_from:
            return "Hate"
        if hate >= self.review_from:
            return "Unsure"
        return max(("Normal", "Offensive"), key=self.scores.get)


class BaseClassifier:
    """Needs _ids(text, special=True), which turns text into token numbers."""

    def _load_settings(self, path):
        settings = Path(path) / "app_settings.json"
        self.settings = {**DEFAULTS, **(json.loads(settings.read_text()) if settings.exists() else {})}

    def _prompt(self, post):
        return self.settings["prompt"].replace("{post}", post)

    def _fit(self, post):
        """Shorten the post, never the prompt, so the question always reaches the model."""
        truncated, limit = False, self.settings["max_tokens"]
        while True:
            ids = self._ids(self._prompt(post))
            if len(ids) <= limit or not post:
                return ids, post, truncated
            truncated = True
            room = limit - len(self._ids(self._prompt("")))
            used = len(self._ids(post, special=False))
            keep = min(len(post) - 1, int(len(post) * room / max(used, 1)))
            post = post[:max(keep, 0)].rstrip()

    def _share_per_word(self, post, attention, offsets):
        """Add up token attention for each word of the post, as shares that total 1."""
        start = self.settings["prompt"].index("{post}")
        words, weights = [], []
        for m in re.finditer(r"\S+", post):
            a, b = start + m.start(), start + m.end()
            words.append(m.group())
            weights.append(sum(w for w, (s, e) in zip(attention, offsets)
                               if e > a and s < b and e > s))
        total = sum(weights) or 1
        return words, [w / total for w in weights]
