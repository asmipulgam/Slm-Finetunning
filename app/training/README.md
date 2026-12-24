# How the second model was trained

It continues from the Kaggle model (`model_v1`) with 64,155 examples. The run took about an hour on an M5 Mac.

Put these files in a work folder:

| File | Source | License |
|---|---|---|
| `hatexplain.json` | HateXplain `Data/dataset.json` (github.com/hate-alert/HateXplain) | see repository |
| `dyna.csv` | Dynamically Generated Hate Speech v0.2.3 (github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset) | CC-BY 4.0 |
| `civil.parquet` | First training file of `google/civil_comments` (Hugging Face) | CC0 |
| `hatecheck.csv` | `test_suite_cases.csv` (github.com/paul-rottger/hatecheck-data), testing only | see repository |

Then, with the app's requirements plus `peft>=0.17,<0.19` and `pyarrow` installed:

```bash
python prepare_data.py <app folder> <work folder>
python train.py <work folder> <app folder>/model_v1
python merge.py <app folder>/model_v1 <work folder>/adapter <new model folder>
```

Copy `app_settings.json` from the current `model` folder into the new one. It holds the prompt and
the score limits: Hate from 0.6, "not sure" from 0.2. Those were chosen on validation data, not on
the test sets. Training text that also appears in a test set is removed.
