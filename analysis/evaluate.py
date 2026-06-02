#!/usr/bin/env python3
"""
getMovin Trip Evaluation Script

Reads exported trip JSON files and computes:
  - Trip-level confusion matrix (predicted vs ground truth)
  - Sample-level confusion matrix (live_activity vs ground truth)
  - Per-class precision / recall / F1
  - Fraud detection accuracy
  - False positive rates

Usage:
  pip install -r requirements.txt
  python evaluate.py ./trip_data/
  python evaluate.py ./trip_data/ --csv report.csv
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tabulate import tabulate

ACTIVITIES = ["Standing", "Walking", "Running", "Cycling", "Vehicle"]


def strip_emoji(label: str) -> str:
    """Extract activity name, stripping any leading emoji."""
    parts = label.strip().split(" ", 1)
    return parts[-1] if len(parts) > 1 else parts[0]


def load_trips(data_dir: Path) -> list[dict]:
    """Load all trip JSON files from a directory."""
    trips = []
    for f in sorted(data_dir.glob("trip_*.json")):
        with open(f) as fh:
            trip = json.load(fh)
            trip["_file"] = f.name
            trips.append(trip)
    return trips


def build_trip_level_df(trips: list[dict]) -> pd.DataFrame:
    """Build a DataFrame with one row per trip."""
    rows = []
    for t in trips:
        meta = t["metadata"]
        trust = t.get("trust", {})
        rows.append({
            "file": t["_file"],
            "predicted": strip_emoji(meta["final_activity"]),
            "ground_truth": meta.get("ground_truth") or None,
            "confidence": meta.get("confidence", 0),
            "distance_km": meta.get("distance_km", 0),
            "avg_speed_kmh": meta.get("avg_speed_kmh", 0),
            "duration_s": meta.get("duration_seconds", 0),
            "sample_count": meta.get("sample_count", 0),
            "fraud_risk": trust.get("fraud_risk", None),
            "trip_quality": trust.get("quality", None),
        })
    return pd.DataFrame(rows)


def build_sample_level_df(trips: list[dict]) -> pd.DataFrame:
    """Build a DataFrame with one row per sample across all labeled trips."""
    rows = []
    for t in trips:
        gt = t["metadata"].get("ground_truth")
        if not gt:
            continue
        for s in t.get("samples", []):
            row = {
                "ground_truth": gt,
                "live_activity": strip_emoji(s["live_activity"]),
                "speed_kmh": s.get("speed_kmh", 0),
            }
            # Include all sensor features (new schema: accel_*, gyro_*)
            for k, v in s.items():
                if k.startswith(("accel_", "gyro_")) and isinstance(v, (int, float)):
                    row[k] = v
            rows.append(row)
    return pd.DataFrame(rows)


def print_confusion_matrix(y_true, y_pred, labels, title):
    """Print a formatted confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")
    print(f" Rows = Actual | Columns = Predicted\n")
    print(tabulate(cm_df, headers="keys", tablefmt="simple", showindex=True))
    print()
    return cm


def print_classification_metrics(y_true, y_pred, labels, title):
    """Print precision, recall, F1 per class."""
    print(f"\n{'-'*60}")
    print(f" {title}")
    print(f"{'-'*60}")
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=labels, zero_division=0
    )
    print(report)


def print_fraud_metrics(df: pd.DataFrame):
    """Analyze fraud detection: Vehicle = fraud, everything else = legit."""
    print(f"\n{'='*60}")
    print(f" Fraud Detection (Vehicle = Fraud)")
    print(f"{'='*60}")

    df = df.dropna(subset=["ground_truth"])
    if df.empty:
        print(" No labeled trips available.\n")
        return

    # Binary: is it a vehicle?
    actual_fraud = df["ground_truth"] == "Vehicle"
    predicted_fraud = df["predicted"] == "Vehicle"

    tp = ((predicted_fraud) & (actual_fraud)).sum()
    fp = ((predicted_fraud) & (~actual_fraud)).sum()
    tn = ((~predicted_fraud) & (~actual_fraud)).sum()
    fn = ((~predicted_fraud) & (actual_fraud)).sum()

    total = len(df)
    accuracy = (tp + tn) / total if total > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    rows = [
        ["True Positives (caught vehicles)", tp],
        ["False Positives (legit flagged as vehicle)", fp],
        ["True Negatives (legit passed)", tn],
        ["False Negatives (vehicles missed)", fn],
        ["", ""],
        ["Accuracy", f"{accuracy:.1%}"],
        ["False Positive Rate", f"{fpr:.1%}"],
        ["False Negative Rate", f"{fnr:.1%}"],
        ["Precision", f"{precision:.1%}"],
        ["Recall", f"{recall:.1%}"],
        ["F1 Score", f"{f1:.1%}"],
    ]
    print(tabulate(rows, tablefmt="plain"))
    print()


def print_per_class_fpr(y_true, y_pred, labels):
    """Print false positive rate for each activity class."""
    print(f"\n{'-'*60}")
    print(f" Per-Class False Positive Rate")
    print(f"{'-'*60}")

    rows = []
    for label in labels:
        # FP: predicted as this class but actually something else
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yp == label and yt != label)
        # TN + FP: all samples that are NOT this class
        not_this = sum(1 for yt in y_true if yt != label)
        fpr = fp / not_this if not_this > 0 else 0
        rows.append([label, fp, not_this, f"{fpr:.1%}"])

    print(tabulate(rows, headers=["Class", "FP", "Not-Class", "FPR"], tablefmt="simple"))
    print()


def export_csv(trip_df: pd.DataFrame, sample_df: pd.DataFrame, path: str):
    """Export results to CSV files."""
    base = Path(path).stem
    d = Path(path).parent

    trip_path = d / f"{base}_trips.csv"
    trip_df.to_csv(trip_path, index=False)
    print(f"Exported trip-level data to: {trip_path}")

    if not sample_df.empty:
        sample_path = d / f"{base}_samples.csv"
        sample_df.to_csv(sample_path, index=False)
        print(f"Exported sample-level data to: {sample_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate getMovin trip data")
    parser.add_argument("data_dir", help="Directory containing trip_*.json files")
    parser.add_argument("--csv", help="Export results to CSV file", default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: {data_dir} does not exist")
        sys.exit(1)

    trips = load_trips(data_dir)
    if not trips:
        print(f"No trip_*.json files found in {data_dir}")
        sys.exit(1)

    print(f"\nLoaded {len(trips)} trip(s) from {data_dir}\n")

    # ── Trip-level analysis ──
    trip_df = build_trip_level_df(trips)
    labeled = trip_df.dropna(subset=["ground_truth"])
    unlabeled_count = len(trip_df) - len(labeled)

    print(f"Labeled trips:   {len(labeled)}")
    print(f"Unlabeled trips: {unlabeled_count}")

    if len(labeled) > 0:
        # Filter to known activities
        known = labeled[
            labeled["ground_truth"].isin(ACTIVITIES) & labeled["predicted"].isin(ACTIVITIES)
        ]

        if len(known) > 0:
            present_labels = sorted(
                set(known["ground_truth"]) | set(known["predicted"]),
                key=lambda x: ACTIVITIES.index(x) if x in ACTIVITIES else 99,
            )

            print_confusion_matrix(
                known["ground_truth"], known["predicted"],
                present_labels, "Trip-Level Confusion Matrix",
            )
            print_classification_metrics(
                known["ground_truth"], known["predicted"],
                present_labels, "Trip-Level Precision / Recall / F1",
            )
            print_per_class_fpr(
                known["ground_truth"].tolist(), known["predicted"].tolist(),
                present_labels,
            )
            print_fraud_metrics(known)
        else:
            print("\nNo trips with recognized activity labels.")
    else:
        print("\nNo labeled trips found. Set ground truth in the app before recording trips.")
        print("Showing summary of all trips:\n")
        print(tabulate(
            trip_df[["file", "predicted", "confidence", "distance_km", "duration_s"]],
            headers="keys", tablefmt="simple", showindex=False,
        ))

    # ── Sample-level analysis ──
    sample_df = build_sample_level_df(trips)

    if len(sample_df) > 0:
        known_samples = sample_df[
            sample_df["ground_truth"].isin(ACTIVITIES) & sample_df["live_activity"].isin(ACTIVITIES)
        ]

        if len(known_samples) > 0:
            present_labels = sorted(
                set(known_samples["ground_truth"]) | set(known_samples["live_activity"]),
                key=lambda x: ACTIVITIES.index(x) if x in ACTIVITIES else 99,
            )

            print(f"\nTotal labeled samples: {len(known_samples)}")
            print_confusion_matrix(
                known_samples["ground_truth"], known_samples["live_activity"],
                present_labels, "Sample-Level Confusion Matrix",
            )
            print_classification_metrics(
                known_samples["ground_truth"], known_samples["live_activity"],
                present_labels, "Sample-Level Precision / Recall / F1",
            )
            print_per_class_fpr(
                known_samples["ground_truth"].tolist(),
                known_samples["live_activity"].tolist(),
                present_labels,
            )

    # ── CSV export ──
    if args.csv:
        export_csv(trip_df, sample_df, args.csv)

    # ── Summary stats ──
    print(f"\n{'='*60}")
    print(f" Summary")
    print(f"{'='*60}")
    if "fraud_risk" in trip_df.columns and trip_df["fraud_risk"].notna().any():
        print(f" Avg fraud risk:   {trip_df['fraud_risk'].mean():.1f}%")
    if len(labeled) > 0:
        correct = (labeled["predicted"] == labeled["ground_truth"]).sum()
        print(f" Trip accuracy:    {correct}/{len(labeled)} ({correct/len(labeled):.1%})")
    if len(sample_df) > 0:
        correct_s = (sample_df["live_activity"] == sample_df["ground_truth"]).sum()
        print(f" Sample accuracy:  {correct_s}/{len(sample_df)} ({correct_s/len(sample_df):.1%})")
    print()


if __name__ == "__main__":
    main()
