"""Public website version, for Streamlit Community Cloud. Shows the same dashboard as app/app.py."""
import os
import runpy
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
APP = HERE.parent / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
os.environ["SLM_HOSTED"] = "1"
os.environ["SLM_MODEL_DIR"] = str(HERE / "model")
os.environ["SLM_RESULTS"] = str(HERE / "results.json")

# The weights are too large for Git, so they are attached to a GitHub release.
WEIGHTS_URL = "https://github.com/asmipulgam/Slm-Finetunning/releases/download/website-model/model.onnx.data"
WEIGHTS_SHA256 = "392bf2efe3da654bcb0931ad5a4136160215565bdcce71fe510b14497bbe4612"


@st.cache_resource(show_spinner="Starting up: downloading the model. This can take a few minutes...")
def prepare():
    """Runs once per server start, even when several visitors arrive together."""
    from model_lite import download_weights
    download_weights(HERE / "model", WEIGHTS_URL, WEIGHTS_SHA256)


try:
    prepare()
except Exception as e:
    st.error(f"The model couldn't be downloaded ({type(e).__name__}). Please try again later.")
    st.stop()
runpy.run_path(str(APP / "app.py"), run_name="__main__")
