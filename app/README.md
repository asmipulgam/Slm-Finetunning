# Hate speech detector app

A Streamlit dashboard that checks text with the fine-tuned TinyLlama model, entirely on your Mac.

- **Live Classifier:** the verdict, the scores for each class and the words the model looked at.
- **Settings** and **Model Performance:** training settings and test results, read from `results.json`.
- **Information Assurance** and **About:** privacy, limits, data sources and team.

The models are too large for Git, so they aren't committed. `model` is the current one, retrained with
more data (see `training/README.md`). `model_v1` is the original Kaggle model, kept as a backup.

## 1. Install (once)

```bash
cd app
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## 2. Train and export the original model on Kaggle

Skip this if you already have the `model` folder.

Run cells 0-13 of `SLM.ipynb` with a GPU and internet on. Skip cell 14, the old dashboard.
Then run this in a new cell:

```python
import shutil, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

folder = config.OUTPUT_DIR
base = AutoModelForCausalLM.from_pretrained(config.MODEL_NAME, torch_dtype=torch.float32)
merged = PeftModel.from_pretrained(base, folder).merge_and_unload().half()
merged.save_pretrained("export/model", safe_serialization=True)
AutoTokenizer.from_pretrained(folder).save_pretrained("export/model")
shutil.copytree("data", "export/data", dirs_exist_ok=True)
shutil.make_archive("slm_export", "zip", "export")
```

Download `slm_export.zip` and unzip it. Copy its `model` and `data` folders into this `app` folder.

## 3. Measure the results

```bash
.venv/bin/python evaluate.py --name "My model"
```

Add `--hatecheck <test_suite_cases.csv>` to also run HateCheck.

This tests the model on `data/test.csv` and writes `results.json`. Use a different `--name` for
each model version and the app compares them.

## 4. Start the app

```bash
./run.sh
```

It opens at http://localhost:8501. Press Control-C to stop it. `./run.sh gradio` opens the same dashboard
built with Gradio, at http://127.0.0.1:7860.

## Privacy

This is about the app on your Mac. The public website in `../cloud` runs on a server instead.

The app accepts connections only from this computer, loads the model from disk, and doesn't save or
log the text. Usage statistics and public links are turned off. Start the app with `run.sh` so
the settings in `.streamlit/config.toml` apply.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard |
| `app_gradio.py` | The same dashboard in Gradio |
| `dashboard.py` | Text, tables and charts used by both |
| `model.py` | Loads the model and scores text |
| `model_lite.py` | Does the same with the compressed model, for the public website |
| `base.py` | Code shared by `model.py` and `model_lite.py` |
| `common.py` | Text cleaning and the training prompt |
| `evaluate.py` | Measures the model and writes `results.json` |
| `training/` | Scripts that made the current model |
| `tests/` | Run with `.venv/bin/python -m pytest tests` (install `pytest` first) |
