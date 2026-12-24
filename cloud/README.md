# Public website

The same Streamlit dashboard as `app/`, set up for Streamlit Community Cloud (free). It uses a 4-bit
copy of the model (0.9 GB instead of 2.2 GB) so it fits the free memory limit, and doesn't need PyTorch.

## Deploy

1. Push this repository to GitHub.
2. On GitHub, create a release with the tag `website-model` and attach `cloud/model/model.onnx.data`.
   The file is too large for Git, so the website downloads it from the release when it starts.
3. On https://share.streamlit.io, sign in with GitHub and create an app:
   branch `main`, main file `cloud/streamlit_app.py`, Python 3.12.

The app sleeps after 12 hours without visitors. A visitor can wake it with a button.

## Try it on this computer

```bash
cd cloud
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

## Files

| File | Purpose |
|---|---|
| `streamlit_app.py` | Downloads the model once, checks it, then runs `app/app.py` |
| `model/` | The compressed model, without the large weights file |
| `results.json` | Test results, including the compressed model's own |
| `build_model.py` | Makes the compressed model again after retraining |
