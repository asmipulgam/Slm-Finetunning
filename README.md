# Hate Speech Detection Using a Small Language Model

A hate speech classifier built on TinyLlama (1.1 billion parameters), small enough to run on a laptop or
a free web server. You type a sentence, and a dashboard shows the verdict, the score for each class and
the words the model focused on.

> For research and education only. The model makes mistakes, so a person should review its decisions.

## How it works

```
Text you enter
   ↓
Cleaning (lowercase, no punctuation, like the training posts)
   ↓
Prompt and tokenization
   ↓
TinyLlama, fine-tuned with LoRA
   ↓
Scores for Hate, Normal and Offensive
   ↓
Verdict: hate speech, not sure, offensive, or no hate speech detected
```

- **LoRA fine-tuning:** the original model stays frozen and only small added matrices are trained:
  4.5 million parameters, or 0.41% of the model.
- **"Not sure" verdict:** a hate score of 0.6 or more counts as hate speech. From 0.2 up to 0.6, the app
  asks for a person to review the text.
- **4-bit quantization:** the website uses a compressed model of 0.9 GB instead of 2.2 GB, so it
  fits on a free server without a GPU.

## Results

| Model | Accuracy | Macro F1 | Hateful sentences flagged | Harmless sentences wrongly flagged |
|---|---|---|---|---|
| 1. First model, trained on HateXplain | **67.5%** | **0.654** | 22.4% | **3.3%** |
| 2. Retrained with more varied data | 64.5% | 0.617 | 96.6% | 7.6% |
| 3. Model 2 compressed to 4 bits (website) | 62.8% | 0.610 | **97.0%** | 9.9% |
| TF-IDF + logistic regression, for comparison | 63.6% | – | – | – |

Accuracy and macro F1 come from 2,015 HateXplain test posts. The last two columns come from
[HateCheck](https://github.com/paul-rottger/hatecheck-data): 3,728 test sentences that weren't used for
training, many of them hateful without using rude words.

The first model was better on HateXplain but missed most HateCheck hate, such as insults about a group
written in polite words. Retraining fixed most of that, at the cost of some accuracy and more false alarms.

## Run it on your computer

This starts the website version. It downloads the compressed model (0.9 GB) the first time. You need
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/asmipulgam/Slm-Finetunning.git
cd Slm-Finetunning/cloud
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

To run the full-size model instead, follow [app/README.md](app/README.md). That model is too large for Git, so
you need to train and export it first.

## Project structure

| Path | Contents |
|---|---|
| [`SLM.ipynb`](SLM.ipynb) | Trains and tests the first model on a free Kaggle GPU |
| [`app/`](app) | The Streamlit dashboard, evaluation script and tests |
| [`app/training/`](app/training) | Scripts used to retrain the model with more data |
| [`cloud/`](cloud) | The public website version and the script that compresses the model |

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Model | TinyLlama-1.1B-Chat, LoRA |
| Training | PyTorch, Hugging Face Transformers, PEFT, Datasets and Accelerate |
| Training hardware | Kaggle T4 GPU (first model), Apple M5 Mac (retraining) |
| Data and evaluation | pandas, NumPy, scikit-learn; Matplotlib and Seaborn in the notebook |
| Compression | ONNX, ONNX Runtime (4-bit weights) |
| Front end | Streamlit, Plotly, custom CSS; an optional Gradio version |
| Running the model | PyTorch on a Mac, ONNX Runtime and Hugging Face Tokenizers on the website |
| Deployment | Streamlit Community Cloud (website), GitHub (code), GitHub Releases (model file) |
| Testing and setup | pytest, uv |

There is no separate API or database: Streamlit runs the model directly, and the text isn't saved.

## Data

| Dataset | Used for |
|---|---|
| [HateXplain](https://github.com/hate-alert/HateXplain) | Training and testing |
| [Dynamically Generated Hate Speech](https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset) (CC-BY 4.0) | Retraining |
| [Civil Comments](https://huggingface.co/datasets/google/civil_comments) (CC0) | Retraining |
| [HateCheck](https://github.com/paul-rottger/hatecheck-data) | Testing only |

## Privacy

The app doesn't save the text you enter. On your own computer, the text never leaves it. On the public
website, the text is sent to the server that runs the site, so don't enter private information.

## Limitations

- It was trained on English only.
- It often wrongly flags people who quote hate speech in order to criticize it.
- People often disagree about what counts as hate speech, and the training labels reflect that.
- The scores aren't calibrated: 90% doesn't mean the model is right 90% of the time.

## Future work

Knowledge distillation, with a larger model such as Qwen teaching TinyLlama, was part of the original plan
but isn't implemented yet.
