#!/bin/sh
# Starts the Streamlit dashboard. Use "./run.sh gradio" for the Gradio version.
cd "$(dirname "$0")" || exit 1
if [ "$1" = "gradio" ]; then
    exec .venv/bin/python app_gradio.py
fi
exec .venv/bin/python -m streamlit run app.py "$@"
