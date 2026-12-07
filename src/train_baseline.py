#!/usr/bin/env python3
"""Reproducible baseline for calf digestive-system disease classification."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/hazm_tizimi.csv")
    parser.add_argument("--target", default="Kasallik_Nomi")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    args = parser.parse_args()

    data_path = Path(args.data)
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. See data/README.md for instructions."
        )

    df = pd.read_csv(data_path)
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' is missing.")

    y = df[args.target]
    X = df.drop(columns=[args.target])

    # This first version expects numeric measurements. Non-numeric columns
    # are converted to missing values and median-imputed; review this choice
    # if categorical clinical variables are present.
    X = X.apply(pd.to_numeric, errors="coerce")
    if X.isna().all(axis=0).any():
        all_missing = X.columns[X.isna().all()].tolist()
        raise ValueError(f"Entirely non-numeric/empty feature columns: {all_missing}")

    counts = y.value_counts()
    if counts.min() < 2:
        raise ValueError("Each class needs at least two observations for stratified splitting.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=400, random_state=args.seed,
            class_weight="balanced_subsample", n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "n_records": int(len(df)),
        "n_features": int(X.shape[1]),
        "n_classes": int(y.nunique()),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "random_seed": args.seed,
        "test_size": args.test_size,
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "class_counts": {str(k): int(v) for k, v in counts.sort_index().items()}
    }
    (out_dir / "baseline_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = classification_report(y_test, pred, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, ax=ax, xticks_rotation="vertical", colorbar=False
    )
    ax.set_title("Random Forest — stratified hold-out test")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nSaved results to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
