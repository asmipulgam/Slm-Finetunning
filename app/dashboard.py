"""Text, tables and charts shared by the Streamlit and Gradio versions of the dashboard."""
import html
import json
import os
from pathlib import Path

import plotly.graph_objects as go

from common import LABELS

HERE = Path(__file__).parent
HOSTED = os.environ.get("SLM_HOSTED") == "1"  # set by cloud/streamlit_app.py
DISPLAY = {"Hate": "Hate Speech", "Normal": "Normal", "Offensive": "Offensive"}
COLORS = {"Hate": "#d62728", "Normal": "#2ca02c", "Offensive": "#e08214", "Unsure": "#7a5cc0"}
VERDICTS = {
    "Hate": ("🚨 Hate Speech", "The model reads this as an attack on a protected group."),
    "Unsure": ("🤔 Not sure, needs review", "This may be hate speech. A person should check it."),
    "Offensive": ("⚠️ Offensive, not hate speech",
                  "Rude, insulting or threatening, without attacking a protected group."),
    "Normal": ("✅ No hate speech detected", "The text may still be unkind to someone."),
}


def model_dir():
    return Path(os.environ.get("SLM_MODEL_DIR", HERE / "model"))


def results_path():
    return Path(os.environ.get("SLM_RESULTS", HERE / "results.json"))


def verdict_card(verdict):
    title, explanation = VERDICTS[verdict]
    color = COLORS[verdict]
    return (f"<div style='padding:24px; border-radius:16px; border:3px solid {color}; text-align:center;'>"
            f"<div style='color:{color}; font-size:2em; font-weight:bold; line-height:1.3;'>{title}</div>"
            f"<div style='margin-top:8px;'>{explanation}</div></div>")


def scores_chart(scores_by_class):
    order = sorted(LABELS, key=scores_by_class.get)
    fig = go.Figure(go.Bar(
        x=[scores_by_class[l] for l in order], y=[DISPLAY[l] for l in order], orientation="h",
        marker_color=[COLORS[l] for l in order],
        text=[f"{scores_by_class[l]:.1%}" for l in order], textposition="auto"))
    fig.update_layout(title="Model score for each class", height=260,
                      xaxis=dict(range=[0, 1], tickformat=".0%"), margin=dict(l=20, r=20, t=50, b=20))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def attention_chart(words, weights):
    top = sorted(range(len(words)), key=weights.__getitem__)[-15:]
    fig = go.Figure(go.Bar(
        x=[weights[i] for i in top], y=list(range(len(top))), orientation="h", marker_color="#d62728",
        text=[f"{weights[i]:.1%}" for i in top], textposition="auto"))
    fig.update_layout(
        title="Words with the most attention", height=max(260, 28 * len(top) + 120),
        xaxis=dict(title="Share of attention on the post", tickformat=".0%"),
        yaxis=dict(tickvals=list(range(len(top))), ticktext=[html.escape(words[i][:25]) for i in top]),
        margin=dict(l=20, r=20, t=50, b=20))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def highlighted_words(words, weights):
    peak = max(weights) or 1
    spans = " ".join(
        f"<span style='background:rgba(255,68,68,{0.75 * w / peak:.2f}); color:#111; padding:3px 6px; "
        f"border-radius:5px; display:inline-block; margin:2px;'>{html.escape(word)}</span>"
        for word, w in zip(words, weights))
    return f"<div style='padding:16px; background:#f8f9fa; border-radius:10px;'>{spans}</div>"


def details_md(result):
    text = f"- **Time**: {result.latency_ms:.0f} ms on {'the server' if HOSTED else 'this computer'}\n- **Saved**: nothing"
    if result.truncated:
        text += "\n- **Too long**: only the beginning of this text was checked"
    return text


def load_results():
    try:
        return json.loads(results_path().read_text())
    except (OSError, ValueError):
        return {"models": []}


def table(rows, header):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def confusion_plot(m):
    names = [DISPLAY[l] for l in LABELS]
    fig = go.Figure(go.Heatmap(
        z=m["confusion_matrix"], x=names, y=names, colorscale="Blues", texttemplate="%{z}",
        textfont={"size": 18}, hovertemplate="People said: %{y}<br>Model said: %{x}<br>Posts: %{z}<extra></extra>"))
    fig.update_layout(title="Confusion matrix (test set)", xaxis_title="Model said",
                      yaxis=dict(title="People said", autorange="reversed"), height=450)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def performance(name):
    data = load_results()
    m = next(m for m in data["models"] if m["name"] == name)
    main = f"### 🎯 Test results ({m['test_samples']:,} posts)\n\n" + table([
        ["**Accuracy**", f"{m['accuracy']:.1%}"], ["**Macro F1**", f"{m['macro_f1']:.3f}"],
        ["**Typical speed**", f"{m['latency_ms']:.0f} ms"],
        ["**Model size**", f"{m['model_size_mb'] / 1000:.1f} GB"]], ["Metric", "Value"])
    if "hatecheck" in m:
        h = m["hatecheck"]
        main += "\n\n### 🔎 HateCheck: hate without rude words\n\n" + table([
            ["Hateful sentences flagged", f"{h['hateful_flagged']:.1%}"],
            ["Hateful sentences marked not sure", f"{h['hateful_unsure']:.1%}"],
            ["Harmless sentences wrongly flagged", f"{h['harmless_flagged']:.1%}"]], ["Measure", "Value"])
    compare = [[n, f"{a:.1%}", "Not tested"] for n, a in data.get("baselines", {}).items()]
    compare += [[f"**{x['name']}**", f"{x['accuracy']:.1%}",
                 f"{x['hatecheck']['hateful_flagged']:.1%}" if "hatecheck" in x else "Not tested"]
                for x in data["models"]]
    detail = "### Compared on the same tests\n\n" + table(compare, ["Method", "Accuracy", "HateCheck hate flagged"])
    detail += "\n\n### Results by class\n\n" + table(
        [[DISPLAY[l], f"{c['precision']:.1%}", f"{c['recall']:.1%}", f"{c['f1']:.1%}", f"{c['samples']:,}"]
         for l, c in m["per_class"].items()], ["Class", "Precision", "Recall", "F1", "Posts"])
    if "agreement" in m:
        detail += ("\n\n### Results by annotator agreement\n\nThree people labeled each post. "
                   "This shows how accuracy changes when they disagreed.\n\n") + table(
            [[a["name"], f"{a['samples']:,}", f"{a['accuracy']:.1%}"] for a in m["agreement"]],
            ["Annotators", "Posts", "Accuracy"])
    return main, confusion_plot(m), detail


def settings_md(name):
    m = next(m for m in load_results()["models"] if m["name"] == name)
    return table([[f"**{k}**", v] for k, v in m.get("training", {}).items()], ["Setting", "Value"])


def architecture():
    steps = [("1. Input post", "“Having a great day at the beach!”"),
             ("2. Cleaning", "Lowercase, no punctuation, like the training posts"),
             ("3. Prompt + tokenization", "The post is placed in the prompt and split into tokens"),
             ("4. TinyLlama + LoRA", "22 transformer layers, with the trained LoRA weights merged in"),
             ("5. Next-word prediction", "How likely is “Hate”, “Normal” or “Offensive” as the next word?"),
             ("6. Verdict", "Hate, not sure, offensive, or no hate speech detected")]
    boxes = "<div style='text-align:center; font-size:1.4em;'>⬇️</div>".join(
        f"<div style='background:rgba(255,255,255,0.15); padding:12px; border-radius:10px; text-align:center;'>"
        f"<b style='color:white !important;'>{t}</b><br/><span style='color:white !important;'>{d}</span></div>"
        for t, d in steps)
    return (f"<div style='background:linear-gradient(135deg,#4c5fc0,#6a3f95); padding:24px; "
            f"border-radius:15px; color:white;'>{boxes}</div>")


ASSURANCE = """## Information assurance

| Principle | What this app does | Limits |
|---|---|---|
| **Confidentiality** | The model runs on this computer, and only this computer can open the app | Anyone using this computer can open it |
| **Integrity** | Results come from saved test runs, not typed-in numbers | Retraining may give slightly different results |
| **Availability** | Works without internet on a laptop | Needs about 2.2 GB for the model |
| **Accountability** | Shows class scores and attention for each decision | Attention shows where the model looked, not why it decided |

### Responsible use
- The model makes mistakes, so a person should review important decisions.
- It often wrongly flags people who quote hate speech in order to criticize it.
- The training labels are subjective: annotators often disagreed with each other.
- This app doesn't save the text you enter.
"""

if HOSTED:
    for local, public in [
        ("The model runs on this computer, and only this computer can open the app | Anyone using this computer can open it",
         "Text is sent over HTTPS to the server that runs this website, and to no other AI service "
         "| It does leave your device, so don't enter private information"),
        ("Works without internet on a laptop | Needs about 2.2 GB for the model",
         "Anyone with the link can use it | It sleeps when unused and can take a few minutes to wake")]:
        ASSURANCE = ASSURANCE.replace(local, public)

ABOUT = """## About this project

**Course**: CSE 543 - Information Assurance and Security
**Topic**: Hate speech detection using small language models

### Approach
1. **Small language model**: TinyLlama (1.1B parameters)
2. **LoRA fine-tuning**: trains only 0.41% of the parameters (4.5M)
3. **More varied data**: examples of hate written without rude words
4. **Explainability**: class scores and attention for each prediction

### Data
- **HateXplain**: posts from Twitter and Gab
- **Dynamically Generated Hate Speech Dataset** (CC-BY 4.0)
- **Civil Comments** (CC0)
- **HateCheck**: used only for testing

### Limitations
- Trained on English only.
- Scores aren't calibrated, so 90% doesn't mean the model is right 90% of the time.

### 👥 Team
- Venkatesh Medasani (Leader)
- Asmi Pulgam (Deputy Leader)
- Additional team members...

---
**Disclaimer**: For research and education only. Use with human oversight.
"""
