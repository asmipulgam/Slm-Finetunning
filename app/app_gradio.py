"""Gradio dashboard. Runs only on this computer; every number comes from results.json."""
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # must be set before gradio is imported

import html

import gradio as gr

from common import LABELS, clean_text
from dashboard import (ABOUT, ASSURANCE, DISPLAY, architecture, attention_chart,
                       details_md, highlighted_words, load_results, model_dir, performance,
                       scores_chart, settings_md, verdict_card)
from model import Classifier, model_ready

MODEL_DIR = model_dir()
_classifier = None


def classifier():
    global _classifier
    if _classifier is None:
        _classifier = Classifier(MODEL_DIR)
        _classifier.classify("warm up")  # the first run is slower
    return _classifier


def message(text):
    return f"<p>{html.escape(text)}</p>", None, None, None, "", ""


def classify(text):
    if not model_ready(MODEL_DIR):
        return message("No model installed yet. See the app's README.")
    if not clean_text(text or ""):
        return message("⚠️ Please enter some text.")
    result = classifier().classify(text)
    words, weights = classifier().word_attention(text)
    return (verdict_card(result.verdict), {DISPLAY[l]: result.scores[l] for l in LABELS},
            scores_chart(result.scores), attention_chart(words, weights),
            highlighted_words(words, weights), details_md(result))


def build():
    names = [m["name"] for m in load_results()["models"]]
    with gr.Blocks(title="Hate Speech Detection Dashboard") as demo:
        gr.Markdown("# 🛡️ Hate Speech Detection with a Small Language Model\n"
                    "TinyLlama-1.1B fine-tuned with LoRA, running entirely on this computer")
        with gr.Tab("🔍 Live Classifier"):
            with gr.Row():
                with gr.Column():
                    text = gr.Textbox(label="📝 Enter text to classify", lines=6, max_length=5000,
                                      placeholder="Type or paste text in English...")
                    with gr.Row():
                        button = gr.Button("🔍 Classify & Explain", variant="primary")
                        clear = gr.Button("🗑️ Clear")
                with gr.Column():
                    card = gr.HTML()
                    label = gr.Label(label="📊 Model scores", num_top_classes=3)
            scores = gr.Plot(label="Scores")
            gr.Markdown("### 🔬 Where the model looked\n"
                        "Attention is a clue to what the model focused on, not proof of why it decided.")
            with gr.Row():
                attention = gr.Plot(label="Attention by word")
                highlighted = gr.HTML()
            details = gr.Markdown()
            outputs = [card, label, scores, attention, highlighted, details]
            button.click(classify, text, outputs)
            clear.click(lambda: ("", "", None, None, None, "", ""), None, [text, *outputs])
        with gr.Tab("⚙️ Settings"):
            if names:
                pick = gr.Dropdown(names, value=names[-1], label="Model")
                table_md = gr.Markdown(settings_md(names[-1]))
                pick.change(settings_md, pick, table_md)
            gr.HTML(architecture())
        with gr.Tab("📊 Model Performance"):
            if names:
                main, plot, detail = performance(names[-1])
                pick2 = gr.Dropdown(names, value=names[-1], label="Model")
                with gr.Row():
                    with gr.Column():
                        main_md = gr.Markdown(main)
                    with gr.Column():
                        matrix = gr.Plot(plot)
                detail_md = gr.Markdown(detail)
                pick2.change(performance, pick2, [main_md, matrix, detail_md])
            else:
                gr.Markdown("**Not evaluated yet.** Results appear here after you run `evaluate.py`.")
        with gr.Tab("🔐 Information Assurance"):
            gr.Markdown(ASSURANCE)
        with gr.Tab("ℹ️ About"):
            gr.Markdown(ABOUT)
    return demo


if __name__ == "__main__":
    if model_ready(MODEL_DIR):
        print("Loading the model...", flush=True)
        classifier()
    # Built-in fonts, because Gradio's defaults are downloaded from Google.
    theme = gr.themes.Soft(primary_hue="blue", secondary_hue="purple",
                           font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"])
    build().launch(server_name="127.0.0.1", share=False, theme=theme,
                   inbrowser="SLM_NO_BROWSER" not in os.environ)
