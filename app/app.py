"""Streamlit dashboard, used on this computer and by the public website; every number comes from results.json."""
import html

import streamlit as st
from PIL import Image

from common import LABELS, clean_text
from dashboard import (ABOUT, ASSURANCE, DISPLAY, HOSTED, architecture, attention_chart,
                       details_md, highlighted_words, load_results, model_dir, performance,
                       scores_chart, settings_md, verdict_card)

# A local image: Streamlit would download a named icon from Google.
st.set_page_config(page_title="Hate Speech Detection Dashboard", layout="wide",
                   page_icon=Image.new("RGB", (32, 32), "#3b82f6"))

st.html("""<style>
.stMainBlockContainer {max-width: 1040px; padding-top: 2rem; padding-bottom: 3rem;}
h1 {font-size: 1.65rem !important; padding: 0 !important;}
h2 {font-size: 1.35rem !important;}
h3 {font-size: 1.05rem !important; padding: .4rem 0 !important;}
/* white cards with a soft shadow */
[class*="st-key-card"] {background: #fff; border-radius: 8px; padding: 12px;
                        box-shadow: 0 1px 4px rgba(15, 23, 42, .08);}
/* blue label tags */
.tag, [data-testid="stWidgetLabel"] {background: #dbeafe; color: #1d4ed8; font-weight: 600;
    border-radius: 6px; padding: 3px 8px; font-size: .88rem; width: fit-content;}
[data-testid="stWidgetLabel"] p {font-weight: 600; font-size: .88rem;}
.stButton button {border-radius: 6px; font-weight: 600;}
[data-testid="stMarkdownContainer"] table {width: auto; background: #fff;}
[data-testid="stMarkdownContainer"] :is(th, td) {border: 1px solid #cbd5e1 !important; padding: 9px 14px;
                                                 color: #1f2937 !important;}
.score {display: flex; justify-content: space-between; font-family: ui-monospace, monospace; font-size: .88rem;}
.bar {height: 4px; border-radius: 2px; background: #93c5fd; margin: 10px 0 4px;}
</style>""")


@st.cache_resource(show_spinner="Loading the model...")
def load_classifier(path, _modified):
    if HOSTED:
        from model_lite import Classifier
    else:
        from model import Classifier
    classifier = Classifier(path)
    classifier.classify("warm up")  # the first run is slower
    return classifier


def tag(text):
    st.html(f"<div class='tag'>{text}</div>")


def chart(figure, key):
    st.plotly_chart(figure, key=key, theme=None, width="stretch", config={"displayModeBar": False})


def score_list(scores):
    order = sorted(LABELS, key=scores.get, reverse=True)
    rows = "".join(f"<div class='bar' style='width:{max(scores[l], .004):.1%}'></div><div class='score'>"
                   f"<span>{DISPLAY[l]}</span><span>{scores[l]:.0%}</span></div>" for l in order)
    st.html(f"<div style='text-align:center; font-size:1.6rem; font-weight:700;'>{DISPLAY[order[0]]}</div>{rows}")


def clear():
    st.session_state["text"] = ""
    st.session_state.pop("result", None)


def run_check():
    """Classify the text and keep the result only in this browser session's memory."""
    st.session_state.pop("result", None)
    text = st.session_state["text"]
    if not clean_text(text):
        st.warning("Please enter some text.")
        return
    folder = model_dir()
    try:
        classifier = load_classifier(str(folder), max(f.stat().st_mtime for f in folder.iterdir()))
        st.session_state["result"] = (classifier.classify(text), *classifier.word_attention(text))
    except Exception as e:  # show the kind of failure without echoing the user's text
        st.error(f"The model couldn't check this text ({html.escape(type(e).__name__)}). "
                 "Check that the files in the model folder are complete.")


def classifier_tab():
    if HOSTED:
        ready = True  # cloud/streamlit_app.py has already downloaded it
    else:
        from model import model_ready
        ready = model_ready(model_dir())
    if not ready:
        st.info("**No model installed yet.** The steps are in the app's README.")
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(key="card_input"):
            st.text_area("📝 Enter text to classify", key="text", height=150, max_chars=5000,
                         placeholder="Type or paste text in English...")
        a, b = st.columns(2)
        clicked = a.button("🔍 Classify & Explain", type="primary", width="stretch", disabled=not ready)
        b.button("🗑️ Clear", width="stretch", on_click=clear)
    with right:
        if clicked:
            run_check()
        if "result" in st.session_state:
            result, words, weights = st.session_state["result"]
            st.html(verdict_card(result.verdict))
            with st.container(key="card_scores"):
                tag("📊 Model scores")
                score_list(result.scores)
        else:
            with st.container(key="card_empty"):
                tag("📊 Result")
                st.caption("The result will appear here.")
    if "result" not in st.session_state:
        return
    with st.container(key="card_chart"):
        chart(scores_chart(result.scores), "scores")
    st.markdown("### 🔬 Where the model looked\n"
                "Attention is a clue to what the model focused on, not proof of why it decided.")
    left, right = st.columns(2, gap="medium")
    with left.container(key="card_attention"):
        chart(attention_chart(words, weights), "attention")
    right.html(highlighted_words(words, weights))
    st.markdown(details_md(result))


def settings_tab(names):
    if names:
        with st.container(key="card_pick1"):
            name = st.selectbox("Model", names, index=len(names) - 1, key="settings_model")
        st.markdown(settings_md(name))
    st.html(architecture())


def performance_tab(names):
    if not names:
        st.info("**Not evaluated yet.** Results appear here after you run `evaluate.py`.")
        return
    with st.container(key="card_pick2"):
        name = st.selectbox("Model", names, index=len(names) - 1, key="results_model")
    main, matrix, detail = performance(name)
    left, right = st.columns(2, gap="medium")
    left.markdown(main)
    with right.container(key="card_matrix"):
        chart(matrix, "matrix")
    st.markdown(detail)


st.session_state.setdefault("text", "")
st.markdown("# 🛡️ Hate Speech Detection with a Small Language Model\nTinyLlama-1.1B fine-tuned with LoRA, "
            + ("compressed to run on a small server" if HOSTED else "running entirely on this computer"))
model_names = [m["name"] for m in load_results()["models"]]
tabs = st.tabs(["🔍 Live Classifier", "⚙️ Settings", "📊 Model Performance",
                "🔐 Information Assurance", "ℹ️ About"])
with tabs[0]:
    classifier_tab()
with tabs[1]:
    settings_tab(model_names)
with tabs[2]:
    performance_tab(model_names)
tabs[3].markdown(ASSURANCE)
tabs[4].markdown(ABOUT)
