"""Text cleaning and prompt shared by the app and the evaluation script.

The prompt must stay identical to format_instruction() in SLM.ipynb, because
the model was trained on it. tests/test_app.py checks that.
"""
import re

# Same order as the numeric labels in the notebook: 0, 1, 2.
LABELS = ("Hate", "Normal", "Offensive")
MAX_TOKENS = 256

_CONTRACTIONS = [
    (r"\bcan't\b", "can not"), (r"\bwon't\b", "will not"), (r"\bshan't\b", "shall not"),
    (r"n't\b", " not"), (r"\bi'm\b", "i am"), (r"'re\b", " are"),
    (r"'ve\b", " have"), (r"'ll\b", " will"),
]


def clean_text(text):
    """Make typed text look like HateXplain: lowercase, placeholders, no punctuation."""
    t = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"\S+@\S+\.\w+", " <email> ", t)
    t = re.sub(r"@\w+", " <user> ", t)
    for pattern, replacement in _CONTRACTIONS:
        t = re.sub(pattern, replacement, t)
    # Drop punctuation but keep <placeholders>, letters of any language and emoji.
    parts = re.split(r"(<[a-z]+>)", t)
    parts = [p if re.fullmatch(r"<[a-z]+>", p)
             else re.sub(r"[!-)+-/:-@\[-`{-~\u201c\u201d\u2026\u2013\u2014]", " ", p.replace("'", ""))
             for p in parts]
    t = re.sub(r"(?<!\w)\*|\*(?!\w)", " ", " ".join(parts))  # keep the * in "f*ck"
    t = re.sub(r"(?<!\S)\d+(?!\S)", "<number>", t)
    return " ".join(t.split())


def build_prompt(post):
    return f"""Analyze the following social media post step-by-step to classify it as Hate Speech, Normal, or Offensive.

Instructions:
1. Identify the TARGET: Who or what group is being discussed?
2. Check for DISPARAGING LANGUAGE: Are there insults, slurs, or derogatory terms?
3. Consider CONTEXT: Is this sarcasm, satire, or a joke? Does negation change the meaning?
4. Determine INTENT: Does it attack protected attributes (race, religion, gender, etc.)?

Post: {post}

Step-by-step analysis:
1. Target:
2. Language:
3. Context:
4. Intent:

Final Classification:"""
