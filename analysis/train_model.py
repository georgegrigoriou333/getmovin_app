#!/usr/bin/env python3
"""
Train a Random Forest classifier on getMovin trip data.

Loads all labeled trip JSON files, extracts the 41-feature vector per sample,
trains with stratified k-fold cross-validation, prints metrics,
shows feature importance, and exports the trained model.

Usage:
  python train_model.py ../trip_data/
  python train_model.py ../trip_data/ --save model.joblib
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from tabulate import tabulate


ACTIVITIES = ["Standing", "Walking", "Running", "Cycling", "Vehicle"]


def strip_emoji(label: str) -> str:
    parts = label.strip().split(" ", 1)
    return parts[-1] if len(parts) > 1 else parts[0]


def load_samples(data_dir: Path) -> pd.DataFrame:
    """Load all samples from labeled trip JSONs into a single DataFrame."""
    rows = []
    for f in sorted(data_dir.glob("trip_*.json")):
        with open(f) as fh:
            trip = json.load(fh)

        gt = trip["metadata"].get("ground_truth")
        if not gt:
            continue

        for s in trip.get("samples", []):
            row = {"label": gt}
            # Numeric features
            row["speed_kmh"] = s.get("speed_kmh", 0)
            for k, v in s.items():
                if k.startswith(("accel_", "gyro_")) and isinstance(v, (int, float)):
                    row[k] = v
            rows.append(row)

    return pd.DataFrame(rows)


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return all numeric feature column names (everything except label)."""
    return [c for c in df.columns if c != "label"]


def main():
    parser = argparse.ArgumentParser(description="Train Random Forest on trip data")
    parser.add_argument("data_dir", help="Directory with trip_*.json files")
    parser.add_argument("--save", help="Save trained model to this path (joblib)", default=None)
    parser.add_argument("--trees", type=int, default=100, help="Number of trees (default: 100)")
    parser.add_argument("--folds", type=int, default=5, help="CV folds (default: 5)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    df = load_samples(data_dir)

    if df.empty:
        print("No labeled samples found. Set ground_truth in the app before recording.")
        sys.exit(1)

    feature_cols = get_feature_cols(df)
    X = df[feature_cols].values
    y = df["label"].values

    print(f"Loaded {len(df)} samples, {len(feature_cols)} features")
    print(f"Classes: {dict(pd.Series(y).value_counts().sort_index())}")
    print(f"Features: {feature_cols}\n")

    # ── Train with stratified k-fold CV ──
    clf = RandomForestClassifier(
        n_estimators=args.trees,
        max_depth=20,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )

    print(f"Training Random Forest ({args.trees} trees, {args.folds}-fold CV)...\n")

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, X, y, cv=skf)

    # ── Results ──
    present = sorted(set(y), key=lambda x: ACTIVITIES.index(x) if x in ACTIVITIES else 99)

    # Confusion matrix
    cm = confusion_matrix(y, y_pred, labels=present)
    cm_df = pd.DataFrame(cm, index=present, columns=present)
    print("=" * 60)
    print(" Confusion Matrix (cross-validated)")
    print("=" * 60)
    print(" Rows = Actual | Columns = Predicted\n")
    print(tabulate(cm_df, headers="keys", tablefmt="simple", showindex=True))

    # Classification report
    print("\n" + "-" * 60)
    print(" Per-Class Metrics")
    print("-" * 60)
    print(classification_report(y, y_pred, labels=present, zero_division=0))

    # Overall accuracy
    acc = (y_pred == y).sum() / len(y)
    print(f"Overall accuracy: {acc:.1%}  ({(y_pred == y).sum()}/{len(y)})")

    # ── Feature importance ──
    print("\n" + "=" * 60)
    print(" Feature Importance (top 15)")
    print("=" * 60)

    # Fit on full data for feature importance
    clf.fit(X, y)
    importances = clf.feature_importances_
    fi = sorted(zip(feature_cols, importances), key=lambda x: -x[1])

    rows = []
    for name, imp in fi[:15]:
        bar = "#" * int(imp * 200)
        rows.append([name, f"{imp:.4f}", bar])
    print(tabulate(rows, headers=["Feature", "Importance", ""], tablefmt="simple"))

    # ── Per-class FPR ──
    print("\n" + "-" * 60)
    print(" Per-Class False Positive Rate")
    print("-" * 60)
    fpr_rows = []
    for label in present:
        fp = sum(1 for yt, yp in zip(y, y_pred) if yp == label and yt != label)
        neg = sum(1 for yt in y if yt != label)
        fpr = fp / neg if neg > 0 else 0
        fpr_rows.append([label, fp, neg, f"{fpr:.2%}"])
    print(tabulate(fpr_rows, headers=["Class", "FP", "Negatives", "FPR"], tablefmt="simple"))

    # ── Fraud detection (Vehicle = fraud) ──
    print("\n" + "=" * 60)
    print(" Fraud Detection (Vehicle = Fraud)")
    print("=" * 60)
    actual_v = y == "Vehicle"
    pred_v = y_pred == "Vehicle"
    tp = (pred_v & actual_v).sum()
    fp = (pred_v & ~actual_v).sum()
    tn = (~pred_v & ~actual_v).sum()
    fn = (~pred_v & actual_v).sum()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    fpr_v = fp / (fp + tn) if (fp + tn) > 0 else 0

    fraud_rows = [
        ["Precision", f"{prec:.1%}"],
        ["Recall", f"{rec:.1%}"],
        ["F1", f"{f1:.1%}"],
        ["False Positive Rate", f"{fpr_v:.2%}"],
    ]
    print(tabulate(fraud_rows, tablefmt="plain"))

    # ── Save model ──
    if args.save:
        import joblib
        model_data = {
            "model": clf,
            "feature_cols": feature_cols,
            "classes": list(clf.classes_),
        }
        joblib.dump(model_data, args.save)
        print(f"\nModel saved to {args.save}")
        print(f"  Features: {len(feature_cols)}")
        print(f"  Classes: {list(clf.classes_)}")

    print()


if __name__ == "__main__":
    main()
