"""Test the model in model/ and save the measured results for the app.

    .venv/bin/python evaluate.py --name "TinyLlama + LoRA"

Needs data/test.csv from the notebook (columns: text, label with 0/1/2).
Only totals are written to results.json, never the posts themselves.
"""
import argparse
import json
import os
import statistics
from datetime import date
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from common import LABELS
from model import MODEL_DIR, Classifier

HERE = Path(__file__).parent


def summarize(name, true, predicted, latencies, size_mb, device):
    ids = list(range(len(LABELS)))
    p, r, f, n = precision_recall_fscore_support(
        true, predicted, labels=ids, average=None, zero_division=0)
    return {
        "name": name,
        "test_samples": len(true),
        "accuracy": float(accuracy_score(true, predicted)),
        "macro_f1": float(f.mean()),
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "samples": int(n[i])}
                      for i, l in enumerate(LABELS)},
        "confusion_matrix": confusion_matrix(true, predicted, labels=ids).tolist(),
        "latency_ms": float(statistics.median(latencies)),
        "model_size_mb": size_mb,
        "device": device,
        "date": date.today().isoformat(),
    }


def hatecheck(clf, path):
    """HateCheck: short test sentences, including hate written without rude words."""
    df = pd.read_csv(path)
    verdicts = pd.Series([clf.classify(t).verdict for t in df["test_case"]])
    hateful = df["label_gold"] == "hateful"
    return {"hateful_samples": int(hateful.sum()), "harmless_samples": int((~hateful).sum()),
            "hateful_flagged": float((verdicts[hateful] == "Hate").mean()),
            "hateful_unsure": float((verdicts[hateful] == "Unsure").mean()),
            "harmless_flagged": float((verdicts[~hateful] == "Hate").mean()),
            "harmless_unsure": float((verdicts[~hateful] == "Unsure").mean())}


def by_agreement(post_ids, true, predicted, raw_path):
    """Accuracy split by how many of the three annotators agreed."""
    raw = json.loads(Path(raw_path).read_text())
    different = [len({a["label"] for a in raw[p]["annotators"]}) for p in post_ids]
    rows = []
    for n, name in [(1, "All 3 agreed"), (2, "2 of 3 agreed"), (3, "All 3 differed")]:
        hits = [t == p for t, p, d in zip(true, predicted, different) if d == n]
        if hits:
            rows.append({"name": name, "samples": len(hits), "accuracy": sum(hits) / len(hits)})
    return rows


def baselines(train_path, test):
    """Two simple methods to compare against, scored on the same test posts."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    train = pd.read_csv(train_path).dropna(subset=["text", "label"])
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(C=1, max_iter=2000).fit(vec.fit_transform(train["text"]), train["label"])
    return {"Always guess the most common class": float((test["label"] == train["label"].mode()[0]).mean()),
            "TF-IDF + logistic regression": float(clf.score(vec.transform(test["text"]), test["label"]))}


def save(result, path, **extra):
    """Add the result, replacing an earlier one with the same name."""
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {"models": []}
    old = next((m for m in data["models"] if m["name"] == result["name"]), {})
    # Keep details that this run didn't measure again, such as HateCheck or training settings.
    kept = {k: old[k] for k in ("hatecheck", "training") if k in old}
    data["models"] = [m for m in data["models"] if m["name"] != result["name"]] + [{**kept, **result}]
    data.update(extra)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="name shown in the app")
    ap.add_argument("--model", default=MODEL_DIR, type=Path)
    ap.add_argument("--data", default=HERE / "data" / "test.csv", type=Path)
    ap.add_argument("--out", default=HERE / "results.json", type=Path)
    ap.add_argument("--hatecheck", type=Path, help="test_suite_cases.csv from HateCheck (optional)")
    args = ap.parse_args()

    df = pd.read_csv(args.data).dropna(subset=["text", "label"])
    clf = Classifier(args.model)
    clf.classify("warm up")  # the first call is slower and would skew the timing
    true, predicted, latencies = [], [], []
    for i, (text, label) in enumerate(zip(df["text"], df["label"]), 1):
        result = clf.classify(str(text))
        true.append(int(label))
        predicted.append(LABELS.index(result.label))
        latencies.append(result.latency_ms)
        if i % 100 == 0 or i == len(df):
            print(f"{i}/{len(df)}", flush=True)
    size = sum(f.stat().st_size for f in Path(args.model).glob("*.safetensors")) / 1e6
    out = summarize(args.name, true, predicted, latencies, size, clf.device)
    if args.hatecheck:
        print("running HateCheck...", flush=True)
        out["hatecheck"] = hatecheck(clf, args.hatecheck)
    raw, train = args.data.parent / "hatexplain_raw.json", args.data.parent / "train.csv"
    if raw.exists() and "post_id" in df:
        out["agreement"] = by_agreement(df["post_id"], true, predicted, raw)
    save(out, args.out, **({"baselines": baselines(train, df)} if train.exists() else {}))
    print(f"accuracy {out['accuracy']:.4f}, macro-F1 {out['macro_f1']:.4f}, saved to {args.out}")


if __name__ == "__main__":
    main()
