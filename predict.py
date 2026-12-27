#!/usr/bin/env python3
"""Predict research-abstract categories with the tuned Logistic Regression model."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "saved" / "tuned_logistic_regression.pkl"


def ensure_nltk_resources() -> None:
    """Ensure the NLTK corpora used by training-time preprocessing exist."""
    checks = (
        ("stopwords", lambda: stopwords.words("english")),
        ("wordnet", lambda: WordNetLemmatizer().lemmatize("papers")),
    )
    for package, check in checks:
        try:
            check()
        except LookupError:
            downloaded = nltk.download(package, quiet=True)
            if not downloaded:
                raise RuntimeError(
                    f"NLTK resource '{package}' is missing and could not be downloaded. "
                    "Connect to the internet, then run: "
                    f"python -c \"import nltk; nltk.download('{package}')\""
                )
            try:
                check()
            except LookupError as exc:
                raise RuntimeError(
                    f"NLTK resource '{package}' is still unavailable after download."
                ) from exc


ensure_nltk_resources()
STOP_WORDS = set(stopwords.words("english")) | {
    "study", "research", "finding", "result", "analysis", "article", "paper"
}
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Apply the same NLTK text normalization used by the notebook."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    words = [LEMMATIZER.lemmatize(w) for w in words]
    return " ".join(words)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def predict_one(model, abstract: str) -> str:
    if not isinstance(abstract, str) or not abstract.strip():
        raise ValueError("Abstract must be a non-empty string.")
    cleaned = clean_text(abstract)
    if not cleaned.strip():
        raise ValueError("Abstract is empty after text preprocessing.")
    return str(model.predict([cleaned])[0])


def predict_csv(model, input_path: Path, column: str, output_path: Path) -> None:
    frame = pd.read_csv(input_path)
    if column not in frame.columns:
        raise ValueError(
            f"Column '{column}' not found. Available columns: {list(frame.columns)}"
        )

    predictions = []
    statuses = []
    for value in frame[column]:
        if pd.isna(value) or not str(value).strip():
            predictions.append(None)
            statuses.append("Missing abstract")
            continue
        cleaned = clean_text(str(value))
        if not cleaned.strip():
            predictions.append(None)
            statuses.append("Empty after preprocessing")
            continue
        predictions.append(str(model.predict([cleaned])[0]))
        statuses.append("Predicted")

    frame["predicted_label"] = predictions
    frame["prediction_status"] = statuses
    frame.to_csv(output_path, index=False)
    print(f"Saved {len(frame)} rows to {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="A single research abstract to classify.")
    group.add_argument("--input-csv", type=Path, help="CSV containing abstracts.")
    parser.add_argument("--column", default="abstract", help="Abstract column name in input CSV (default: abstract).")
    parser.add_argument("--output-csv", type=Path, default=Path("predictions.csv"), help="Output CSV path (default: predictions.csv).")
    args = parser.parse_args()

    try:
        model = load_model()
        if args.text is not None:
            print("Predicted class:", predict_one(model, args.text))
        else:
            predict_csv(model, args.input_csv, args.column, args.output_csv)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
