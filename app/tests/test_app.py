"""Uses a tiny randomly initialised model: this tests the app, not accuracy."""
import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parent.parent
sys.path.insert(0, str(APP))
from common import LABELS, MAX_TOKENS, build_prompt, clean_text  # noqa: E402
from evaluate import save, summarize  # noqa: E402
from model import Classifier, Prediction, model_ready  # noqa: E402


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    text = [build_prompt("hello you people") + " " + l for l in LABELS] * 3
    tok.train_from_iterator(text, trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>", "</s>"]))
    path = tmp_path_factory.mktemp("model")
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="</s>").save_pretrained(path)
    LlamaForCausalLM(LlamaConfig(vocab_size=400, hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=1, num_attention_heads=2)).save_pretrained(path)
    return path


def test_prompt_matches_training_notebook():
    nb = json.loads((APP.parent / "SLM.ipynb").read_text())
    src = next("".join(c["source"]) for c in nb["cells"] if "def format_instruction" in "".join(c["source"]))
    ns = {}
    exec(src.split("# Convert datasets")[0], ns)
    assert build_prompt("some post") == ns["format_instruction"]("some post")
    assert ns["format_instruction"]("p", 0)["text"] == build_prompt("p") + " Hate"


@pytest.mark.parametrize("raw,expected", [
    ("I DON'T think you're bad!", "i do not think you are bad"),
    ("@bob see https://x.co/a now", "<user> see now"),
    ("I have 20 cats \U0001F602", "i have <number> cats \U0001F602"),
    ("<user> hi", "<user> hi"),
    ("!!! ...", ""),
    ("*wow* f*ck", "wow f*ck"),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_classifier_scores_and_long_text(tiny_model):
    assert model_ready(tiny_model)
    clf = Classifier(tiny_model)
    r = clf.classify("hello")
    assert set(r.scores) == set(LABELS) and abs(sum(r.scores.values()) - 1) < 1e-4
    assert r.label == max(r.scores, key=r.scores.get)
    for long in ("hello you " * 600, "x" * 5000):
        ids, _, cut = clf._fit(clean_text(long))
        assert cut == (len(clf.tokenizer(build_prompt(clean_text(long)))["input_ids"]) > MAX_TOKENS)


def test_summary_and_save(tmp_path):
    r = summarize("a", [0, 1, 2, 2], [0, 1, 1, 2], [5, 6, 7, 8], 10, "cpu")
    assert r["accuracy"] == 0.75 and r["confusion_matrix"][2] == [0, 1, 1]
    out = tmp_path / "r.json"
    save(r, out); save(r, out); save({**r, "name": "b"}, out)
    assert [m["name"] for m in json.loads(out.read_text())["models"]] == ["a", "b"]


def run(monkeypatch, model, results):
    monkeypatch.setenv("SLM_MODEL_DIR", str(model))
    monkeypatch.setenv("SLM_RESULTS", str(results))
    return AppTest.from_file(str(APP / "app.py"), default_timeout=60).run()


def button(at, label):
    return next(b for b in at.button if label in b.label)


def test_app_without_model_or_results(monkeypatch, tmp_path):
    at = run(monkeypatch, tmp_path, tmp_path / "none.json")
    assert not at.exception and button(at, "Classify").disabled
    shown = " ".join(i.value for i in at.info)
    assert "No model installed" in shown and "Not evaluated yet" in shown


def test_app_classifies_and_shows_results(monkeypatch, tmp_path, tiny_model):
    out = tmp_path / "r.json"
    r = summarize("a", [0, 1, 2, 2], [0, 1, 1, 2], [5, 6, 7, 8], 10, "cpu")
    save(r, out); save({**r, "name": "b"}, out)
    at = run(monkeypatch, tiny_model, out)
    assert not at.exception and any("75.0%" in m.value for m in at.markdown)
    button(at, "Classify").click().run()
    assert "enter some text" in at.warning[0].value
    at.text_area[0].set_value("hello you").run()
    button(at, "Classify").click().run()
    assert not at.exception and not at.error
    assert any("**Saved**: nothing" in m.value for m in at.markdown)
    button(at, "Clear").click().run()
    assert at.text_area[0].value == "" and not any("**Saved**" in m.value for m in at.markdown)


@pytest.mark.parametrize("hate,normal,offensive,verdict", [
    (0.6, 0.4, 0.0, "Hate"), (0.59, 0.41, 0.0, "Unsure"), (0.2, 0.8, 0.0, "Unsure"),
    (0.19, 0.5, 0.31, "Normal"), (0.1, 0.3, 0.6, "Offensive")])
def test_verdict(hate, normal, offensive, verdict):
    scores = {"Hate": hate, "Normal": normal, "Offensive": offensive}
    assert Prediction("", scores, 1, False, 0.2, 0.6).verdict == verdict


def test_model_settings_change_the_prompt(tiny_model, tmp_path):
    import shutil
    path = shutil.copytree(tiny_model, tmp_path / "m")
    (path / "app_settings.json").write_text(json.dumps({"prompt": "Post: {post}\nFinal Classification:"}))
    clf = Classifier(path)
    assert clf._prompt("hi") == "Post: hi\nFinal Classification:"
    assert clf.settings["max_tokens"] == MAX_TOKENS and clf.classify("hello").scores
    assert clf.classify("hello").verdict == clf.classify("hello").label  # no limits set


def test_gradio_app(monkeypatch, tmp_path, tiny_model):
    import importlib
    out = tmp_path / "r.json"
    monkeypatch.setenv("SLM_MODEL_DIR", str(tiny_model))
    monkeypatch.setenv("SLM_RESULTS", str(out))
    import app_gradio as app
    app = importlib.reload(app)
    app.build()  # works before any results exist
    save(summarize("a", [0, 1, 2, 2], [0, 1, 1, 2], [5, 6, 7, 8], 10, "cpu"), out)
    app.build()
    assert "75.0%" in app.performance("a")[0]
    assert "enter some text" in app.classify("  ")[0]
    card, scores, *_, highlighted, details = app.classify("hello <b>you</b>")
    assert abs(sum(scores.values()) - 1) < 1e-4 and "<b>" not in highlighted
    words, weights = app.classifier().word_attention("hello you people")
    assert words == ["hello", "you", "people"] and abs(sum(weights) - 1) < 1e-4


def test_save_keeps_hatecheck(tmp_path):
    r, out = summarize("a", [0, 1], [0, 1], [5, 6], 10, "cpu"), tmp_path / "r.json"
    save({**r, "hatecheck": {"x": 1}}, out, baselines={"b": 0.5})
    save(r, out)
    data = json.loads(out.read_text())
    assert data["models"][0]["hatecheck"] == {"x": 1} and data["baselines"] == {"b": 0.5}


def test_download_weights_checks_the_file(tmp_path):
    import hashlib
    from model_lite import WEIGHTS, download_weights
    source = tmp_path / "source"
    source.write_bytes(b"weights")
    folder = tmp_path / "model"
    folder.mkdir()
    with pytest.raises(ValueError):
        download_weights(folder, source.as_uri(), "wrong")
    assert not list(folder.iterdir())
    download_weights(folder, source.as_uri(), hashlib.sha256(b"weights").hexdigest())
    assert (folder / WEIGHTS).read_bytes() == b"weights"
    download_weights(folder, "file:///missing", "")  # already there, so nothing is fetched
